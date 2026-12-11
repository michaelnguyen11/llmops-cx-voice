"""R.8 kernel parity check for the Qwen3.5 Gated DeltaNet fast path (fla + causal_conv1d).

Runs INSIDE the swift image, through ``cxv queue submit --image swift -- python <this file>``;
host code never imports torch/transformers. Each check prints one ``PARITY {json}`` line:

* ``fast_path``: which implementation transformers resolved for each Gated DeltaNet op (the two
  training ops and the two decode ops). The
  ``use_kernel_func_from_hub_with_fallback`` wrapper (integrations/hub_kernels.py:822) imports the
  package (fla, causal_conv1d) at import time and falls back to the torch function without it.
* ``ops``: fla ``chunk_gated_delta_rule`` and ``causal_conv1d_fn`` against the unwrapped torch
  bodies in modeling_qwen3_5.py, forward and backward, plus a behavioural check that the
  transformers wrapper returns exactly the package's output. Needs both packages.
  With ``--require``, the script exits 1 unless every op resolves to its package and every
  relative error is finite and below ``--max-rel`` (``scripts/gb10/install-ms-swift.sh`` uses it).
* ``model``: a bf16 sdpa forward of the base model over the first N rows of a JSONL file; writes
  per-token log-probs of the reference tokens and the top-1 ids to ``--out``. Run it once per image,
  then ``--compare a.pt b.pt`` reports max/mean |dlogprob| and top-1 agreement.

The script logs nothing itself: record the ``PARITY`` lines in an MLflow run (experiment cx-voice)
as metrics, with this file as an artifact, as R.8 did (gb10-notes.md).
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from pathlib import Path
from typing import Any


def emit(kind: str, **fields: Any) -> None:
    print("PARITY " + json.dumps({"check": kind, **fields}, sort_keys=True), flush=True)


QWEN35_4B_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"  # gb10-notes.md pins

# transformers-wrapped op -> (package it should resolve to when installed)
WRAPPED_OPS = {
    "torch_chunk_gated_delta_rule": "fla",
    "torch_recurrent_gated_delta_rule": "fla",
    "causal_conv1d_fn": "causal_conv1d",
    "causal_conv1d_update": "causal_conv1d",
}


def _impl_modules(fn: Any, depth: int = 4) -> set[str]:
    """Modules of the functions a wrapper closes over (the resolved ``implementation``).

    Matches ``use_kernel_func_from_hub_with_fallback`` in transformers 5.16.1
    (integrations/hub_kernels.py:822-862). A heuristic: ``check_ops`` confirms the two training
    ops by behaviour (wrapper output bit-identical to the package's).
    """
    found: set[str] = set()
    todo = [(fn, 0)]
    while todo:
        f, d = todo.pop()
        found.add(getattr(f, "__module__", "") or "")
        for cell in getattr(f, "__closure__", None) or ():
            try:
                v = cell.cell_contents
            except ValueError:
                continue
            if callable(v) and d < depth:
                todo.append((v, d + 1))
    return found


def _resolves_to(fn: Any, pkg: str) -> bool:
    return any(mod.split(".")[0] == pkg for mod in _impl_modules(fn))


def torch_reference(fn: Any, pkg: str) -> Any:
    """The pure-torch body under a transformers wrapper; refuses anything else."""
    ref = inspect.unwrap(fn)
    if ref is fn or hasattr(ref, "__wrapped__") or ref.__closure__ or _resolves_to(ref, pkg):
        raise SystemExit(f"cannot isolate the torch body of {fn.__name__}")
    return ref


def fast_path_state() -> dict[str, bool]:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    return {name: _resolves_to(getattr(m, name), pkg) for name, pkg in WRAPPED_OPS.items()}


def check_ops(seed: int) -> dict[str, Any]:
    """Training ops, fwd + bwd, bf16 inputs as in the model: package vs unwrapped torch body."""
    import torch
    import torch.nn.functional as F
    from causal_conv1d import causal_conv1d_fn
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    torch_gdn = torch_reference(m.torch_chunk_gated_delta_rule, "fla")
    torch_conv = torch_reference(m.causal_conv1d_fn, "causal_conv1d")
    torch.manual_seed(seed)
    dev, dt = "cuda", torch.bfloat16
    b, t, h, dk, dv = 2, 512, 16, 128, 128

    def leaf(*shape: int, dtype: Any = dt, scale: float = 1.0) -> torch.Tensor:
        x = torch.randn(*shape, device=dev, dtype=torch.float32) * scale
        return x.to(dtype).requires_grad_()

    def rel(a: torch.Tensor, b_: torch.Tensor) -> float:
        return float((a - b_).norm() / b_.norm().clamp_min(1e-12))

    def fwd_bwd(fn: Any, inputs: tuple[torch.Tensor, ...], call: Any) -> tuple[Any, list[Any]]:
        for x in inputs:
            x.grad = None
        out = call(fn)
        out.float().pow(2).mean().backward()
        grads = [x.grad.detach().float().clone() for x in inputs]  # type: ignore[union-attr]
        return out.detach().float(), grads

    # Gated delta rule; g in fp32 and beta in bf16, as Qwen3_5GatedDeltaNet.forward computes them.
    q, k, v = leaf(b, t, h, dk), leaf(b, t, h, dk), leaf(b, t, h, dv)
    g = (-F.softplus(torch.randn(b, t, h, device=dev))).requires_grad_()
    beta = torch.sigmoid(torch.randn(b, t, h, device=dev)).to(dt).requires_grad_()
    gdn_in = (q, k, v, g, beta)

    def gdn(fn: Any) -> Any:
        return fn(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)[0]

    ref_o, ref_g = fwd_bwd(torch_gdn, gdn_in, gdn)
    fla_o, fla_g = fwd_bwd(chunk_gated_delta_rule, gdn_in, gdn)
    wrap_o, _ = fwd_bwd(m.torch_chunk_gated_delta_rule, gdn_in, gdn)

    # Short causal conv (silu), fwd + bwd.
    dim, kw = 1024, 4
    x, w, bias = leaf(b, dim, t), leaf(dim, kw, scale=0.2), leaf(dim, scale=0.1)
    conv_in = (x, w, bias)

    def conv(fn: Any) -> Any:
        return fn(x, w, bias, activation="silu")

    cref_o, cref_g = fwd_bwd(torch_conv, conv_in, conv)
    ck_o, ck_g = fwd_bwd(causal_conv1d_fn, conv_in, conv)
    cwrap_o, _ = fwd_bwd(m.causal_conv1d_fn, conv_in, conv)

    def worst(a: list[Any], b_: list[Any]) -> float:
        vals = [rel(x_, y_) for x_, y_ in zip(a, b_, strict=True)]
        return float("nan") if any(v != v for v in vals) else max(vals)

    return {
        "gdn_out_rel": rel(fla_o, ref_o),
        "gdn_grad_rel_max": worst(fla_g, ref_g),
        "conv_out_rel": rel(ck_o, cref_o),
        "conv_grad_rel_max": worst(ck_g, cref_g),
        "gdn_wrapper_is_fla": bool(torch.equal(wrap_o, fla_o)),
        "conv_wrapper_is_kernel": bool(torch.equal(cwrap_o, ck_o)),
    }


def verdict(fast_path: dict[str, bool], ops: dict[str, Any] | None, max_rel: float) -> list[str]:
    """Problems that fail the check (empty list: pass). NaN and inf always fail."""
    bad = [f"fast path not resolved: {k}" for k, ok in fast_path.items() if not ok]
    if ops is not None:
        for k, v in sorted(ops.items()):
            if isinstance(v, bool):
                if not v:
                    bad.append(f"{k} is false")
            elif not (math.isfinite(v) and v < max_rel):
                bad.append(f"{k}={v} (limit {max_rel})")
    return bad


def check_model(
    model_id: str, revision: str, rows: Path, n: int, out: Path, dtype: str
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=getattr(torch, dtype), attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    lines = [json.loads(s) for s in rows.read_text().splitlines()[:n]]
    saved: list[dict[str, Any]] = []
    with torch.no_grad():
        for row in lines:
            ids = tok.apply_chat_template(
                row["messages"],
                tokenize=True,
                return_tensors="pt",
                enable_thinking=False,
                return_dict=True,
            )["input_ids"].cuda()
            logits = model(input_ids=ids).logits[0, :-1].float()
            lp = torch.log_softmax(logits, -1)
            tgt = ids[0, 1:]
            saved.append(
                {
                    "id": row.get("id"),
                    "logprob": lp.gather(-1, tgt[:, None])[:, 0].cpu(),
                    "top1": logits.argmax(-1).cpu(),
                }
            )
    torch.save({"rows": saved, "fast_path": fast_path_state(), "dtype": dtype}, out)
    return {"rows": len(saved), "tokens": sum(len(r["top1"]) for r in saved), "out": str(out)}


def compare(a: Path, b: Path) -> dict[str, Any]:
    import torch

    ra, rb = torch.load(a)["rows"], torch.load(b)["rows"]
    if [r["id"] for r in ra] != [r["id"] for r in rb]:
        raise SystemExit("row ids differ between the two runs")
    d = torch.cat([(x["logprob"] - y["logprob"]).abs() for x, y in zip(ra, rb, strict=True)])
    agree = torch.cat([(x["top1"] == y["top1"]).float() for x, y in zip(ra, rb, strict=True)])
    return {
        "tokens": int(d.numel()),
        "max_abs_dlogprob": float(d.max()),
        "mean_abs_dlogprob": float(d.mean()),
        "p99_abs_dlogprob": float(d.quantile(0.99)),
        "top1_agreement": float(agree.mean()),
        "fast_path_a": torch.load(a)["fast_path"],
        "fast_path_b": torch.load(b)["fast_path"],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ops", action="store_true", help="op-level check (needs fla + causal_conv1d)")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--revision", default=QWEN35_4B_REVISION)
    p.add_argument("--rows", type=Path, help="JSONL with `messages` for the model-level forward")
    p.add_argument("-n", type=int, default=32)
    p.add_argument("--out", type=Path, help="where to save model-level log-probs (.pt)")
    p.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--require", action="store_true", help="exit 1 unless the fast path passes")
    p.add_argument("--max-rel", type=float, default=0.03)
    a = p.parse_args(argv)
    if a.compare:
        emit("compare", **compare(*a.compare))
        return 0
    fast = fast_path_state()
    emit("fast_path", **fast)
    ops = check_ops(a.seed) if a.ops else None
    if ops is not None:
        emit("ops", **ops)
    if a.require:
        bad = verdict(fast, ops, a.max_rel)
        if bad:
            print("FAIL: " + "; ".join(bad), file=sys.stderr)
            return 1
        print("Gated DeltaNet fast path: ok", flush=True)
    if a.rows:
        if not a.out:
            p.error("--rows needs --out")
        emit("model", **check_model(a.model, a.revision, a.rows, a.n, a.out, a.dtype))
    return 0


if __name__ == "__main__":
    sys.exit(main())
