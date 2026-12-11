"""R.8 kernel parity check for the Qwen3.5 Gated DeltaNet fast path (fla + causal_conv1d).

Runs INSIDE the swift image, through ``cxv queue submit --image swift -- python <this file>``;
host code never imports torch/transformers. Two checks, each printed as one ``PARITY {json}`` line:

* ``fast_path``: which implementation transformers resolved for each Gated DeltaNet op. The
  ``use_kernel_func_from_hub_with_fallback`` wrapper (integrations/hub_kernels.py:822) imports the
  package (fla, causal_conv1d) at import time and falls back to the torch function without it.
* ``ops``: fla ``chunk_gated_delta_rule`` and ``causal_conv1d_fn`` against the unwrapped torch
  functions in modeling_qwen3_5.py, on random bf16 inputs, forward and backward. Needs both
  packages.
* ``model``: a bf16 sdpa forward of the base model over the first N rows of a JSONL file; writes
  per-token log-probs of the reference tokens and the top-1 ids to ``--out``. Run it once per image,
  then ``--compare a.pt b.pt`` reports max/mean |dlogprob| and top-1 agreement.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any


def emit(kind: str, **fields: Any) -> None:
    print("PARITY " + json.dumps({"check": kind, **fields}, sort_keys=True), flush=True)


def check_ops(seed: int) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from causal_conv1d import causal_conv1d_fn
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    torch_gdn = inspect.unwrap(m.torch_chunk_gated_delta_rule)  # the pure-torch body
    if torch_gdn.__module__ != m.__name__:
        raise SystemExit(f"unwrapped reference is {torch_gdn.__module__}, not the torch function")

    torch.manual_seed(seed)
    dev, dt = "cuda", torch.bfloat16
    b, t, h, dk, dv = 2, 512, 16, 128, 128

    def leaf(*shape: int, scale: float = 1.0) -> torch.Tensor:
        x = torch.randn(*shape, device=dev, dtype=torch.float32) * scale
        return x.to(dt).requires_grad_()

    q, k, v = leaf(b, t, h, dk), leaf(b, t, h, dk), leaf(b, t, h, dv)
    g = (-F.softplus(torch.randn(b, t, h, device=dev))).to(dt).requires_grad_()
    beta = torch.sigmoid(torch.randn(b, t, h, device=dev)).to(dt).requires_grad_()
    inputs = (q, k, v, g, beta)

    def run(fn: Any) -> tuple[torch.Tensor, list[torch.Tensor]]:
        for x in inputs:
            x.grad = None
        out, _ = fn(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
        out.float().pow(2).mean().backward()
        return out.detach().float(), [x.grad.detach().float().clone() for x in inputs]  # type: ignore[union-attr]

    ref_o, ref_g = run(torch_gdn)
    fla_o, fla_g = run(chunk_gated_delta_rule)

    def rel(a: torch.Tensor, b_: torch.Tensor) -> float:
        return float((a - b_).norm() / b_.norm().clamp_min(1e-12))

    dim, kw = 1024, 4
    x = torch.randn(b, dim, t, device=dev, dtype=dt)
    w = torch.randn(dim, kw, device=dev, dtype=dt) * 0.2
    bias = torch.randn(dim, device=dev, dtype=dt) * 0.1
    full = F.conv1d(x.float(), w.float().unsqueeze(1), bias.float(), padding=kw - 1, groups=dim)
    conv_ref = F.silu(full[..., :t])
    conv_k = causal_conv1d_fn(x, w, bias, activation="silu").float()
    return {
        "gdn_out_rel": rel(fla_o, ref_o),
        "gdn_grad_rel_max": max(rel(a, b_) for a, b_ in zip(fla_g, ref_g, strict=True)),
        "conv_rel": rel(conv_k, conv_ref),
    }


def _impl_modules(fn: Any, depth: int = 4) -> set[str]:
    """Modules of the functions a wrapper closes over (the resolved ``implementation``)."""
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


def fast_path_state() -> dict[str, bool]:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    ops = {
        "chunk_gated_delta_rule": (m.torch_chunk_gated_delta_rule, "fla"),
        "causal_conv1d_fn": (m.causal_conv1d_fn, "causal_conv1d"),
    }
    return {
        name: any(mod.split(".")[0] == pkg for mod in _impl_modules(fn))
        for name, (fn, pkg) in ops.items()
    }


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
    p.add_argument("--revision", default=None)
    p.add_argument("--rows", type=Path, help="JSONL with `messages` for the model-level forward")
    p.add_argument("-n", type=int, default=32)
    p.add_argument("--out", type=Path, help="where to save model-level log-probs (.pt)")
    p.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    a = p.parse_args(argv)
    if a.compare:
        emit("compare", **compare(*a.compare))
        return 0
    emit("fast_path", **fast_path_state())
    if a.ops:
        emit("ops", **check_ops(a.seed))
    if a.rows:
        if not a.out:
            p.error("--rows needs --out")
        emit("model", **check_model(a.model, a.revision, a.rows, a.n, a.out, a.dtype))
    return 0


if __name__ == "__main__":
    sys.exit(main())
