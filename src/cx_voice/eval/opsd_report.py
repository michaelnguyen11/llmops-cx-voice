"""Fill ``reports/train/opsd-metrics.md`` from an OPSD run's MLflow history (task 3.8).

Roadmap step 1, item 4. Reads the run's tags and metric histories (the ``cxv/`` metrics of the
``cxv_opsd_metrics`` callback, task 3.5; the persona tags, task 3.6; ms-swift's own ``loss`` /
``grad_norm`` / ``learning_rate``) and, when given, a drift report JSON from
``python -m cx_voice.eval.drift score`` (task 3.7), and renders
``reports/train/opsd-metrics.template.md``::

    uv run python -m cx_voice.eval.opsd_report --run-id <mlflow run id> \\
        [--drift reports/eval/drift-<name>.json] [--out reports/train/opsd-metrics.md]

It only reads MLflow. The "Reading" section states the measured changes (first to last logged
value, the last checkpoint's drift delta); there are no thresholds here: gates live in
``configs/gates/thresholds.yaml``.

Host code: no swift, vllm, trl or unsloth imports.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from string import Template
from typing import Any, Protocol

REPO_ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = REPO_ROOT / "reports" / "train" / "opsd-metrics.template.md"
DEFAULT_OUT = REPO_ROOT / "reports" / "train" / "opsd-metrics.md"

COMPLETION = "cxv/completion_"
COMPLETION_KEYS = (
    ("len_mean", "mean length", "tok"),
    ("len_p50", "p50 length", "tok"),
    ("len_p90", "p90 length", "tok"),
    ("truncated_share", "truncated share", "%"),
    ("markdown_share", "markdown share", "%"),
    ("slop_share", "slop share", "%"),
    ("slop_per_100", "slop phrases per 100 replies", ""),
)
PROBE_KEYS = ("cxv/probe_kl", "cxv/probe_kl_seq", "cxv/probe_len_mean")
STEP0_SUFFIX = "_step0"  # the plugin logs the start-of-training probe as <key>_step0 at step 0
TRAIN_KEYS = ("loss", "grad_norm", "learning_rate")
RUN_TAGS = (
    ("cxv.session", "session"),
    ("cxv.task", "task"),
    ("cxv.pr", "PR"),
    ("mlflow.parentRunId", "parent run (cxv train run)"),
    ("cxv.train.run_id", "cxv train run id"),
    ("cxv.dataset_version", "dataset version"),
    ("cxv.dataset_repo", "dataset repo"),
    ("cxv.dataset_config_hash", "dataset config hash"),
    ("config_hash", "run config hash"),
    ("cxv.base_model", "base model"),
    ("cxv.base_revision", "base revision"),
    ("cxv.start_adapter_ref", "start adapter (KL reference)"),
    ("cxv.max_steps", "max steps"),
    ("cxv.experiment_only", "experiment only"),
    ("cxv.dataset_partial", "dataset partial"),
    ("cxv.persona_version", "persona version"),
    ("cxv.persona_sha256", "persona sha256"),
    ("cxv.probe_sha256", "probe sha256"),
    ("cxv.probe_n", "probe prompts"),
    ("cxv.opsd_metrics_config_sha256", "metrics settings sha256"),
)
MAX_STEP_ROWS = 12
_OPSD = re.compile(r"^opsd-(\d+)$")  # drift model names, as in cx_voice.eval.drift
DRIFT_METRICS = ("parsed", "schema_valid", "name_match", "exact_match")


class ReportError(ValueError):
    """Unusable inputs (exit 3)."""


class Client(Protocol):
    """The part of ``mlflow.MlflowClient`` this module uses."""

    def get_run(self, run_id: str) -> Any: ...

    def get_metric_history(
        self, run_id: str, key: str
    ) -> Sequence[Any]: ...  # mlflow Metric: .step, .value

    def get_experiment(self, experiment_id: str) -> Any: ...

    def search_runs(self, experiment_ids: list[str], filter_string: str = "") -> Sequence[Any]: ...


Series = list[tuple[int, float]]


@dataclass
class RunData:
    run_id: str
    run_name: str
    experiment: str
    status: str
    started: str
    tags: dict[str, str]
    series: dict[str, Series] = field(default_factory=dict)


def _series(client: Client, run_id: str, key: str) -> Series:
    by_step: dict[int, float] = {}
    for m in client.get_metric_history(run_id, key):
        by_step[int(m.step)] = float(m.value)  # a re-logged step keeps its last value
    return sorted(by_step.items())


def _swift_child(client: Client, run: Any) -> Any:
    """The ``train.swift`` child of a ``cxv train run`` parent: ms-swift logs there."""
    pid = run.info.run_id
    found = [
        r
        for r in client.search_runs(
            [run.info.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{pid}'"
        )
        if r.data.tags.get("cxv.kind") == "train.swift"
    ]
    if len(found) != 1:
        raise ReportError(f"run {pid}: expected one train.swift child run, found {len(found)}")
    return found[0]


def collect(client: Client, run_id: str) -> RunData:
    """Tags and metric histories of an OPSD run.

    ``run_id`` is the ``cxv train run`` parent (``cxv.kind=train``) or its ``train.swift`` child,
    where ms-swift and the callback log. Either way both are read: metrics from the child, the
    parent's tags (lineage, ``config_hash``) under the child's, the parent's name.
    """
    run = client.get_run(run_id)
    kind = run.data.tags.get("cxv.kind")
    if kind == "train":
        parent, run = run, _swift_child(client, run)
    elif kind == "train.swift":
        pid = run.data.tags.get("mlflow.parentRunId")
        if not pid:
            raise ReportError(f"run {run_id}: train.swift run without a parent run")
        parent = client.get_run(pid)
    else:
        raise ReportError(f"run {run_id} is a {kind!r} run, not a cxv train run")
    tags = {**parent.data.tags, **run.data.tags}
    name = str(parent.info.run_name or parent.info.run_id)
    run_id = run.info.run_id
    started = datetime.fromtimestamp(run.info.start_time / 1000, tz=UTC)
    keys = [COMPLETION + k for k, _, _ in COMPLETION_KEYS] + [*PROBE_KEYS, *TRAIN_KEYS]
    data = RunData(
        run_id=run_id,
        run_name=name,
        experiment=str(client.get_experiment(run.info.experiment_id).name),
        status=str(run.info.status),
        started=started.strftime("%Y-%m-%d %H:%M UTC"),
        tags=tags,
    )
    for key in keys:
        points = _series(client, run_id, key)
        if points:
            data.series[key] = points
    for key in PROBE_KEYS:  # the step-0 probe is a separate key: fold it in as step 0
        step0 = _series(client, run_id, key + STEP0_SUFFIX)
        if step0:
            rest = [p for p in data.series.get(key, []) if p[0] != 0]
            data.series[key] = [(0, step0[-1][1]), *rest]
    if not any(k.startswith(COMPLETION) for k in data.series):
        raise ReportError(
            f"run {run_id} has no {COMPLETION}* metrics: not an OPSD run with the "
            "cxv_opsd_metrics callback (task 3.5)"
        )
    return data


# --- rendering ----------------------------------------------------------------------------------


def _fmt(value: float | None, unit: str) -> str:
    if value is None:
        return "n/a"
    if unit == "%":
        return f"{100 * value:.1f}%"
    if unit == "tok":
        return f"{value:.0f}"
    return f"{value:.4g}"


def _change(first: float, last: float, unit: str) -> str:
    if unit == "%":
        return f"{100 * (last - first):+.1f} pp"
    if first == 0:
        return f"{last - first:+.4g}"
    return f"{100 * (last - first) / abs(first):+.0f}%"


def pick_steps(steps: Sequence[int], limit: int = MAX_STEP_ROWS) -> list[int]:
    """Up to ``limit`` steps spread evenly, always keeping the first and the last."""
    if len(steps) <= limit:
        return list(steps)
    picked = {steps[round(i * (len(steps) - 1) / (limit - 1))] for i in range(limit)}
    return sorted(picked)


def _completion_summary(data: RunData) -> str:
    rows = []
    for key, label, unit in COMPLETION_KEYS:
        s = data.series.get(COMPLETION + key)
        if not s:
            continue
        (s0, v0), (s1, v1) = s[0], s[-1]
        values = [v for _, v in s]
        rows.append(
            f"| {label} | {_fmt(v0, unit)} ({s0}) | {_fmt(v1, unit)} ({s1}) | "
            f"{_change(v0, v1, unit)} | {_fmt(min(values), unit)} | {_fmt(max(values), unit)} |"
        )
    return "\n".join(rows)


def _step_table(data: RunData, keys: Sequence[tuple[str, str, str]], title: str) -> str:
    present = [(k, label, unit) for k, label, unit in keys if k in data.series]
    if not present:
        return ""
    values = {k: dict(data.series[k]) for k, _, _ in present}
    steps = pick_steps(sorted({s for k, _, _ in present for s, _ in data.series[k]}))
    head = "| Step | " + " | ".join(label for _, label, _ in present) + " |"
    lines = [title, "", head, "|---" * (len(present) + 1) + "|"]
    for step in steps:
        cells = [_fmt(values[k].get(step), unit) for k, _, unit in present]
        lines.append(f"| {step} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _probe_table(data: RunData) -> str:
    keys = [
        ("cxv/probe_kl", "KL per token", ""),
        ("cxv/probe_kl_seq", "KL per completion", ""),
        ("cxv/probe_len_mean", "probe mean length", "tok"),
    ]
    if not any(k in data.series for k, _, _ in keys):
        return "Not logged: the KL probe was off (`kl_every: 0`, a resumed run, or no probe rows)."
    has0 = any(s == 0 for k, _, _ in keys for s, _ in data.series.get(k, []))
    title = (
        "Step 0 is the start weights themselves, a set-up check: KL should be ≈ 0."
        if has0
        else "No step-0 row: the start-of-training probe was not logged."
    )
    return _step_table(data, keys, title)


def reference(tags: Mapping[str, str]) -> str:
    """What the probe KL is measured against: the start weights of the run."""
    ref = tags.get("cxv.start_adapter_ref")
    if ref:
        return f"the start adapter `{ref}` (the voice SFT LoRA the run resumed)"
    return "the base model (the run had no `--adapter`)"


def _drift_section(drift: Mapping[str, Any] | None) -> str:
    if drift is None:
        return (
            "Not run for this report. See `docs/runbooks/drift-check.md` (task 3.7) and pass "
            "`--drift reports/eval/drift-<name>.json`."
        )
    counts = drift.get("counts", {})
    lines = [
        f"L1 tool-call validity on `{drift.get('eval_file')}`: {counts.get('tool', 0)} tool items, "
        f"{counts.get('policy', 0)} policy items. Baseline `{drift.get('baseline')}`. Rate "
        "[Wilson 95% interval]; then the delta vs baseline [paired bootstrap 95% interval].",
        "",
        "| Model | " + " | ".join(m.replace("_", " ") for m in DRIFT_METRICS) + " |",
        "|---" * (len(DRIFT_METRICS) + 1) + "|",
    ]
    for model, entry in drift.get("models", {}).items():
        cells = []
        for m in DRIFT_METRICS:
            r = entry[m]
            cell = f"{_fmt(r['rate'], '%')} [{_fmt(r.get('lo'), '%')}, {_fmt(r.get('hi'), '%')}]"
            d = entry.get("delta", {}).get(m)
            if d and d.get("delta") is not None:
                cell += (
                    f" ({100 * d['delta']:+.1f} pp [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}])"
                )
            cells.append(cell)
        lines.append(f"| `{model}` | " + " | ".join(cells) + " |")
    if not counts.get("policy"):
        lines += ["", "Policy drift: not measured (the eval file has no `policy` items)."]
    return "\n".join(lines)


def reading(data: RunData, drift: Mapping[str, Any] | None) -> list[str]:
    """Measured changes, first to last logged value. Statements only, no thresholds."""
    out = []
    for key, label, unit in COMPLETION_KEYS:
        if key in ("len_p50", "slop_per_100"):
            continue
        s = data.series.get(COMPLETION + key)
        if s and len(s) > 1:
            (s0, v0), (s1, v1) = s[0], s[-1]
            out.append(
                f"Completion {label}: {_fmt(v0, unit)} at step {s0} → {_fmt(v1, unit)} at step "
                f"{s1} ({_change(v0, v1, unit)})."
            )
    kl = data.series.get("cxv/probe_kl")
    if kl:
        step, value = kl[-1]
        peak_step, peak = max(kl, key=lambda p: p[1])
        out.append(
            f"Probe KL per token: {value:.4g} at step {step} (highest {peak:.4g} at step "
            f"{peak_step})."
        )
    if drift:
        models = list(drift.get("models", {}).items())
        last = sorted(
            ((m, e) for m, e in models if "delta" in e and _OPSD.match(m)),
            key=lambda me: int(_OPSD.match(me[0]).group(1)),  # type: ignore[union-attr]
        )
        if last:
            name, entry = last[-1]
            d = entry["delta"]["exact_match"]
            if d.get("delta") is not None:
                side = (
                    "below"
                    if d["hi"] < 0
                    else "above"
                    if d["lo"] > 0
                    else "not distinguishable from"
                )
                out.append(
                    f"Tool exact match, `{name}` vs `{drift.get('baseline')}`: "
                    f"{100 * d['delta']:+.1f} pp [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}], "
                    f"{side} the baseline; {entry['broke']['exact_match']} items broke, "
                    f"{entry['fixed']['exact_match']} fixed."
                )
    if not out:
        out.append("Fewer than two logged points: nothing to compare.")
    return [f"- {line}" for line in out] + [
        "",
        "Owner notes: _to be written after reading the run._",
    ]


def _run_table(data: RunData) -> str:
    rows = [(label, data.tags.get(tag)) for tag, label in RUN_TAGS]
    train = []
    for key in TRAIN_KEYS:
        s = data.series.get(key)
        if s:
            train.append(
                (f"{key} first → last", f"{s[0][1]:.4g} → {s[-1][1]:.4g} (step {s[-1][0]})")
            )
    lines = [f"| {label} | `{value}` |" for label, value in rows if value]
    lines += [f"| {label} | {value} |" for label, value in train]
    if data.tags.get("cxv.persona_version") in (None, "unrecorded"):
        lines.append("| persona | not recorded on this run (task 3.6) |")
    return "\n".join(lines)


def render(
    data: RunData,
    drift: Mapping[str, Any] | None = None,
    template: Path = TEMPLATE,
    now: datetime | None = None,
) -> str:
    stamp = (now or datetime.now(UTC)).strftime("%Y-%m-%d %H:%M UTC")
    keys = [(COMPLETION + k, label, unit) for k, label, unit in COMPLETION_KEYS]
    text = Template(template.read_text(encoding="utf-8")).substitute(
        run_name=data.run_name,
        run_id=data.run_id,
        experiment=data.experiment,
        status=data.status,
        started=data.started,
        generated=stamp,
        run_table=_run_table(data),
        completion_summary=_completion_summary(data),
        completion_steps=_step_table(data, keys, "By step (up to 12 logged steps, evenly spread):"),
        reference=reference(data.tags),
        probe_n=data.tags.get("cxv.probe_n", "n/a"),
        probe_sha=data.tags.get("cxv.probe_sha256", "n/a")[:16],
        probe_table=_probe_table(data),
        drift_section=_drift_section(drift),
        reading="\n".join(reading(data, drift)),
    )
    return text.rstrip() + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cx_voice.eval.opsd_report", description=__doc__)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--drift", type=Path, help="drift-<name>.json from cx_voice.eval.drift score")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    try:
        from cx_voice.common.env import load_settings
        from cx_voice.common.tracking import Tracker

        tracker = Tracker(load_settings())
        tracker.check_server()
        drift = json.loads(args.drift.read_text()) if args.drift else None
        text = render(collect(tracker.client, args.run_id), drift)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    except (ReportError, OSError, ValueError, RuntimeError) as exc:  # TrackingError too
        print(json.dumps({"status": "refused", "error": str(exc)}), file=sys.stderr)
        return 3
    print(json.dumps({"report": str(args.out), "run_id": args.run_id}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
