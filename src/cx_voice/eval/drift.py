"""Tool and policy drift check: L1 on the base model, the SFT checkpoint and every OPSD
checkpoint, with deltas against the first ``--replies`` (by policy ``base``) (task 3.7).

Roadmap step 1, item 3. Three steps, ``python -m cx_voice.eval.drift <step>``:

``prepare --eval <eval-vE.jsonl> --out <dir>``
    Writes ``<dir>/drift-input.jsonl`` (ms-swift ``messages`` + ``tools`` rows for ``swift infer
    --val_dataset``) and ``<dir>/drift-items.json`` (item ids in file order, the eval file's sha256,
    counts by kind). Items: every ``tool`` item (xLAM held-out) and every ``policy`` item, sorted by
    id. ``eval-v1`` has no ``policy`` items (no builder emits that kind yet), so today the check is
    tool-only and the report says so.

``plan --input <dir> --sft-adapter <path> --run-dir <opsd run dir>``
    ``--base`` adds the base model first (name ``base``, no adapter), as the baseline.
    Prints one ``cxv queue submit --image swift -- swift infer ...`` per model: the SFT adapter
    (name ``sft``) and every ``<run-dir>/output/**/checkpoint-<N>`` (name ``opsd-<N>``), greedy,
    thinking off, no vision tower, with the run's base model and revision from
    ``<run-dir>/resolved.yaml``; refuses a step that appears twice (a resumed run). It writes
    ``<dir>/drift-plan.json`` (each name's adapter path, the run dir and its ``resolved.yaml``
    sha256), which ``score`` copies into the report and the MLflow run as lineage. It
    submits nothing: GPU jobs need the owner's go-ahead and go through ``cxv queue``. vLLM gets
    half the unified memory, ``max_model_len`` 8192 and ``max_lora_rank`` from the run's
    ``lora_rank``.

``score --input <dir> --replies name=path [--replies ...] --name <report>``
    The first ``--replies`` is the baseline; every later name must be ``opsd-<N>``, except
    ``sft`` right after a ``base`` baseline. MLflow: ``base`` logs ``base.tool.<metric>`` at step
    0 (``sft`` keeps ``tool.<metric>`` there), plus params ``model`` / ``model_revision``.
    Reads each ``swift infer`` result file (a ``response`` per row, in input order), runs
    :func:`cx_voice.eval.tool_l1.check_tool_item` on the tool items, and writes
    ``reports/eval/drift-<report>.md`` / ``.json``: per model the rates of ``parsed``,
    ``schema_valid``, ``name_match`` and ``exact_match`` with Wilson 95% intervals, and per model
    after the first (the baseline: normally ``base``) the paired delta with a paired bootstrap 95%
    interval (2,000 resamples, seeded) plus the items that broke (baseline right, model wrong) and
    the ones fixed. It also logs an MLflow run ``drift-<report>`` in the configured experiment (tags
    ``cxv.kind=eval_drift`` and the ``CXV_SESSION`` / ``CXV_TASK`` / ``CXV_PR`` context): for a
    model named ``opsd-<N>``, metrics ``tool.<metric>`` and ``tool.<metric>_delta`` at step ``N``;
    the baseline's at step 0. ``--no-mlflow`` skips it (tests, dry runs).

Host code: no swift, vllm, trl or unsloth imports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from cx_voice.eval.grounded_compare import bootstrap_delta
from cx_voice.eval.grounded_l1 import wilson
from cx_voice.eval.tool_l1 import METRICS, ToolCheck, check_tool_item

REPO_ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = REPO_ROOT / "reports" / "eval"
INPUT_FILE = "drift-input.jsonl"
ITEMS_FILE = "drift-items.json"
PLAN_FILE = "drift-plan.json"
KINDS = ("tool", "policy")
MAX_NEW_TOKENS = 512
# vLLM in `swift infer` (swift/rlhf_trainers/args_mixin.py:37-81 at 93e0f54; InferArguments
# inherits VllmArguments, swift/arguments/infer_args.py:128). The default memory share is 0.9: too
# much on the GB10's unified memory. A LoRA adapter goes to vLLM as a LoRA request
# (swift/pipelines/infer/infer.py:30-31), so max_lora_rank must cover the adapter's rank
# (default 16; our configs use 64).
VLLM_GPU_MEMORY_UTILIZATION = 0.5
VLLM_MAX_MODEL_LEN = 8192
# No vision tower: Qwen3.5 is multimodal, and with every limit 0 vLLM neither builds nor profiles
# the vision encoder (its Conv3d is the sm_121 cuDNN problem; docs/runbooks/gb10-notes.md), as in
# the OPSD configs (args_mixin.py:45).
VLLM_LIMIT_MM = '{"image": 0, "video": 0}'
_CKPT = re.compile(r"checkpoint-(\d+)$")
_OPSD_NAME = re.compile(r"^opsd-(\d+)$")
_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class DriftError(ValueError):
    """Unusable inputs (exit 3)."""


# --- prepare ------------------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def prepare(eval_path: Path, out_dir: Path) -> dict[str, Any]:
    items = sorted(
        (r for r in _read_jsonl(eval_path) if r.get("kind") in KINDS), key=lambda r: str(r["id"])
    )
    if not any(r["kind"] == "tool" for r in items):
        raise DriftError(f"{eval_path} has no tool items")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / INPUT_FILE).open("w", encoding="utf-8") as fh:
        for r in items:
            row: dict[str, Any] = {"messages": r["context"]}
            if r.get("tools"):
                row["tools"] = r["tools"]
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = {
        "eval_file": eval_path.name,
        "eval_sha256": hashlib.sha256(eval_path.read_bytes()).hexdigest(),
        "counts": {k: sum(r["kind"] == k for r in items) for k in KINDS},
        "items": [{"id": r["id"], "kind": r["kind"]} for r in items],
    }
    (out_dir / ITEMS_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


# --- plan ---------------------------------------------------------------------------------------


def checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    """``(step, path)`` of every ``checkpoint-<N>`` directory under ``<run_dir>/output``."""
    found = sorted(
        (int(m.group(1)), p)
        for p in (run_dir / "output").rglob("checkpoint-*")
        if p.is_dir() and (m := _CKPT.search(p.name))
    )
    steps = [n for n, _ in found]
    if len(set(steps)) != len(steps):  # a resumed run: checkpoint-N in two vX-* folders
        dup = sorted({n for n in steps if steps.count(n) > 1})
        raise DriftError(f"checkpoint steps {dup} appear more than once under {run_dir / 'output'}")
    return found


def infer_command(
    model: str,
    revision: str,
    adapter: Path | None,
    input_path: Path,
    result: Path,
    lora_rank: int = 64,
    *,
    temperature: float = 0.0,
    top_p: float | None = None,
    seed: int | None = None,
) -> list[str]:
    """One ``swift infer`` job; ``adapter=None`` is the base model (no LoRA). The default is greedy
    (``temperature 0``); ``top_p`` and ``seed`` (``--seed``, the vLLM engine seed) are passed only
    when set, so the greedy argv is unchanged."""
    sampling = (["--top_p", f"{top_p:g}"] if top_p is not None else []) + (
        ["--seed", str(seed)] if seed is not None else []
    )
    lora = (
        ["--adapters", str(adapter)] + ["--vllm_max_lora_rank", str(max(16, lora_rank))]
        if adapter is not None
        else []
    )
    return [
        "cxv", "queue", "submit", "--image", "swift", "--",
        "swift", "infer",
        "--model", model,
        "--model_revision", revision,
        "--use_hf", "true",
        *lora,
        "--val_dataset", str(input_path),
        "--infer_backend", "vllm",
        "--vllm_gpu_memory_utilization", str(VLLM_GPU_MEMORY_UTILIZATION),
        "--vllm_max_model_len", str(VLLM_MAX_MODEL_LEN),
        "--vllm_limit_mm_per_prompt", VLLM_LIMIT_MM,
        "--temperature", f"{temperature:g}",
        *sampling,
        "--max_new_tokens", str(MAX_NEW_TOKENS),
        "--enable_thinking", "false",
        "--result_path", str(result),
        "--external_plugins", "plugins/gb10_conv3d_no_cudnn.py",
    ]  # fmt: skip


def plan(input_dir: Path, sft_adapter: Path, run_dir: Path, base: bool = False) -> list[list[str]]:
    """Commands for ``sft`` and every ``opsd-<N>``; ``base``: first the base model, no adapter.

    With ``base`` the base model is the baseline of the drift deltas: a voice-only SFT start
    point can already sit at the floor of tool calling (pilot A: 0.1% parsed vs 93.2% for the
    base model), so OPSD-vs-SFT deltas alone cannot show the loss.
    """
    resolved = yaml.safe_load((run_dir / "resolved.yaml").read_text())
    model, revision = str(resolved["model"]), str(resolved["model_revision"])
    rank = int(resolved.get("lora_rank", 64))  # OPSD resumes the SFT LoRA: same rank
    inp = input_dir / INPUT_FILE
    if not inp.is_file():
        raise DriftError(f"{inp} missing: run `prepare` first")
    models: list[tuple[str, Path | None]] = [("base", None)] if base else []
    models += [("sft", sft_adapter)] + [(f"opsd-{n}", p) for n, p in checkpoints(run_dir)]
    if len(models) == 1:
        raise DriftError(f"no checkpoint-<N> under {run_dir / 'output'} (or pass --base)")
    resolved_bytes = (run_dir / "resolved.yaml").read_bytes()
    record = {
        "model": model,
        "model_revision": revision,
        "opsd_run_dir": str(run_dir),
        "opsd_resolved_sha256": hashlib.sha256(resolved_bytes).hexdigest(),
        "adapters": {name: None if path is None else str(path) for name, path in models},
    }
    (input_dir / PLAN_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return [
        infer_command(model, revision, path, inp, input_dir / "replies" / f"{name}.jsonl", rank)
        for name, path in models
    ]


# --- score --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Rate:
    k: int
    n: int
    rate: float | None
    lo: float | None
    hi: float | None


def _rate(checks: Sequence[ToolCheck], metric: str) -> Rate:
    n = len(checks)
    k = sum(bool(getattr(c, metric)) for c in checks)
    ci = wilson(k, n)
    return Rate(k, n, k / n if n else None, ci[0] if ci else None, ci[1] if ci else None)


def _responses(path: Path, n: int) -> list[str]:
    rows = _read_jsonl(path)
    if len(rows) != n:
        raise DriftError(f"{path}: {len(rows)} rows, expected {n} (one per input row, in order)")
    out = []
    for i, row in enumerate(rows):
        resp = row.get("response")
        if not isinstance(resp, str):
            raise DriftError(f"{path}: row {i + 1} has no string `response`")
        out.append(resp)
    return out


def _check_order(path: Path, eval_items: Sequence[Mapping[str, Any]]) -> None:
    """When the result rows carry ``messages``, their prompt must be the input's."""
    for i, (row, item) in enumerate(zip(_read_jsonl(path), eval_items, strict=True)):
        msgs = row.get("messages")
        if isinstance(msgs, list) and msgs:
            users = [m.get("content") for m in msgs if m.get("role") == "user"]
            want = [m["content"] for m in item["context"] if m["role"] == "user"]
            if users[: len(want)] != want:
                raise DriftError(f"{path}: row {i + 1} is not the prompt of {item['id']}")


def score(input_dir: Path, eval_path: Path, replies: Sequence[tuple[str, Path]]) -> dict[str, Any]:
    meta = json.loads((input_dir / ITEMS_FILE).read_text())
    if hashlib.sha256(eval_path.read_bytes()).hexdigest() != meta["eval_sha256"]:
        raise DriftError(f"{eval_path} is not the eval file {input_dir / ITEMS_FILE} was made from")
    by_id = {str(r["id"]): r for r in _read_jsonl(eval_path)}
    items = [by_id[str(it["id"])] for it in meta["items"]]
    tool_pos = [i for i, it in enumerate(items) if it["kind"] == "tool"]
    if not replies:
        raise DriftError("no --replies")
    names = [n for n, _ in replies]
    if len(set(names)) != len(names) or not all(_NAME.match(n) for n in names):
        raise DriftError(f"replies names must be unique, lower case [a-z0-9._-]: {names}")
    later = names[2:] if names[:2] == ["base", "sft"] else names[1:]
    if not all(_OPSD_NAME.match(n) for n in later):
        raise DriftError(
            "after the baseline (and `sft` after `base`), every --replies name must be "
            f"opsd-<N>: {names}"
        )
    plan_path = input_dir / PLAN_FILE
    planned = json.loads(plan_path.read_text()) if plan_path.is_file() else None
    if planned is None:
        print(f"warning: {plan_path} missing: no adapter lineage in the report", file=sys.stderr)
    elif unplanned := [n for n in names if n not in planned["adapters"]]:
        raise DriftError(f"{plan_path} has no adapter for {unplanned}: re-run `plan` or rename")
    checks: dict[str, list[ToolCheck]] = {}
    for name, path in replies:
        resp = _responses(path, len(items))
        _check_order(path, items)
        checks[name] = [check_tool_item(items[i], resp[i]) for i in tool_pos]
    base_name = names[0]
    models: dict[str, Any] = {}
    for name in names:
        entry: dict[str, Any] = {m: asdict(_rate(checks[name], m)) for m in METRICS}
        if name != base_name:
            pairs_by = {
                m: [
                    (float(getattr(a, m)), float(getattr(b, m)))
                    for a, b in zip(checks[base_name], checks[name], strict=True)
                ]
                for m in METRICS
            }
            entry["delta"] = {
                m: asdict(bootstrap_delta(pairs_by[m], seed=f"drift:{name}:{m}")) for m in METRICS
            }
            entry["broke"] = {m: sum(a == 1 and b == 0 for a, b in pairs_by[m]) for m in METRICS}
            entry["fixed"] = {m: sum(a == 0 and b == 1 for a, b in pairs_by[m]) for m in METRICS}
        models[name] = entry
    for name, path in replies:  # lineage: which file, and which adapter made it (from `plan`)
        models[name]["replies_file"] = str(path)
        models[name]["replies_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        if planned:
            models[name]["adapter"] = planned["adapters"].get(name)
    return {
        "eval_file": meta["eval_file"],
        "eval_sha256": meta["eval_sha256"],
        "counts": meta["counts"],
        "baseline": base_name,
        "models": models,
        "plan": planned,
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _pp(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:+.1f} pp"


def _planned_base(report: Mapping[str, Any]) -> bool:
    """Baseline is ``base`` and the plan records it with no adapter (not just the name)."""
    plan_rec = report.get("plan") or {}
    adapters = plan_rec.get("adapters") or {}
    return report["baseline"] == "base" and "base" in adapters and adapters["base"] is None


def render(report: Mapping[str, Any], name: str) -> str:
    counts = report["counts"]
    lines = [
        f"# Tool and policy drift: {name}",
        "",
        f"L1 tool-call validity on `{report['eval_file']}` "
        f"(sha256 `{report['eval_sha256'][:16]}…`): "
        f"{counts['tool']} xLAM held-out tool items. Baseline: `{report['baseline']}`"
        + (" (the base model, no adapter)." if _planned_base(report) else "."),
        "",
    ]
    if counts.get("policy", 0) == 0:
        lines += [
            "Policy items: none in this eval file (no builder emits `kind: policy` yet), so "
            "policy drift is not measured here. Policy is an L2 judge score (spec 5).",
            "",
        ]
    else:
        lines += [
            f"Policy items: {counts['policy']} (replies generated; L1 has no policy check, "
            "they are scored by the L2 judge).",
            "",
        ]
    lines += [
        "| Model | parsed | schema valid | name match | exact match |",
        "|---|---|---|---|---|",
    ]
    for model, entry in report["models"].items():
        cells = [
            f"{_pct(entry[m]['rate'])} [{_pct(entry[m]['lo'])}, {_pct(entry[m]['hi'])}]"
            for m in METRICS
        ]
        lines.append(f"| `{model}` | " + " | ".join(cells) + " |")
    deltas = [(m, e) for m, e in report["models"].items() if "delta" in e]
    if deltas:
        lines += [
            "",
            f"Paired delta vs `{report['baseline']}` "
            "(bootstrap 95% interval; broke / fixed items):",
            "",
            "| Model | parsed | schema valid | name match | exact match |",
            "|---|---|---|---|---|",
        ]
        for model, e in deltas:
            cells = [
                f"{_pp(e['delta'][m]['delta'])} [{_pp(e['delta'][m]['lo'])}, "
                f"{_pp(e['delta'][m]['hi'])}]; {e['broke'][m]} / {e['fixed'][m]}"
                for m in METRICS
            ]
            lines.append(f"| `{model}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def log_mlflow(report: Mapping[str, Any], name: str, tracker: Any = None) -> str:
    """Log the report as MLflow run ``drift-<name>``; ``tracker``: a ``Tracker`` (tests: a fake)."""
    if tracker is None:
        from cx_voice.common.env import load_settings
        from cx_voice.common.tracking import Tracker

        tracker = Tracker(load_settings())
    tracker.check_server()
    with tracker.run(
        f"drift-{name}", {"report": name}, config_hash=report["eval_sha256"][:12]
    ) as rid:
        tags = {"cxv.kind": "eval_drift", "cxv.eval_file": report["eval_file"]}
        plan_rec = report.get("plan") or {}
        if plan_rec:
            tags["cxv.drift.opsd_run_dir"] = plan_rec["opsd_run_dir"]
            tags["cxv.drift.opsd_resolved_sha256"] = plan_rec["opsd_resolved_sha256"]
        tracker.set_tags(rid, tags)
        params = {"eval_sha256": report["eval_sha256"], "baseline": report["baseline"]}
        if plan_rec:  # the base model every adapter sits on (and the `base` reference itself)
            params["model"] = plan_rec["model"]
            params["model_revision"] = plan_rec["model_revision"]
        for model, entry in report["models"].items():
            params[f"{model}.replies_sha256"] = entry["replies_sha256"]
            if entry.get("adapter"):
                params[f"{model}.adapter"] = entry["adapter"]
        tracker.log_params(rid, params)
        for model, entry in report["models"].items():
            found = _OPSD_NAME.match(model)
            step = int(found.group(1)) if found else 0
            key = "base.tool" if model == "base" else "tool"  # base and sft share step 0
            metrics = {
                f"{key}.{m}": entry[m]["rate"] for m in METRICS if entry[m]["rate"] is not None
            }
            for m in METRICS:
                d = entry.get("delta", {}).get(m, {}).get("delta")
                if d is not None:
                    metrics[f"tool.{m}_delta"] = d
            tracker.log_metrics(rid, metrics, step=step)
        tracker.log_dict(rid, dict(report), f"drift-{name}.json")
        return str(rid)


# --- CLI ----------------------------------------------------------------------------------------


def _pair(text: str) -> tuple[str, Path]:
    name, sep, path = text.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f"expected name=path, got {text!r}")
    return name, Path(path)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cx_voice.eval.drift", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--eval", type=Path, required=True, dest="eval_path")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("plan")
    p.add_argument("--input", type=Path, required=True, dest="input_dir")
    p.add_argument("--sft-adapter", type=Path, required=True)
    p.add_argument("--base", action="store_true", help="also run the base model (no adapter)")
    p.add_argument("--run-dir", type=Path, required=True)
    p = sub.add_parser("score")
    p.add_argument("--input", type=Path, required=True, dest="input_dir")
    p.add_argument("--eval", type=Path, required=True, dest="eval_path")
    p.add_argument("--replies", type=_pair, action="append", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out-dir", type=Path, default=REPORT_DIR)
    p.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "prepare":
            meta = prepare(args.eval_path, args.out)
            print(json.dumps({"counts": meta["counts"], "eval_sha256": meta["eval_sha256"]}))
        elif args.cmd == "plan":
            for cmd in plan(args.input_dir, args.sft_adapter, args.run_dir, base=args.base):
                print(shlex.join(cmd))
        else:
            if not _NAME.match(args.name):
                raise DriftError(f"--name must be lower case [a-z0-9._-], got {args.name!r}")
            report = score(args.input_dir, args.eval_path, args.replies)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            md = args.out_dir / f"drift-{args.name}.md"
            md.write_text(render(report, args.name), encoding="utf-8")
            (args.out_dir / f"drift-{args.name}.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            out: dict[str, Any] = {"report": str(md)}
            if not args.no_mlflow:
                out["mlflow_run_id"] = log_mlflow(report, args.name)
            print(json.dumps(out))
    except (DriftError, OSError, KeyError) as exc:
        print(json.dumps({"status": "refused", "error": str(exc)}), file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
