"""OPSD metrics report: fill the template from a synthetic MLflow run [3.8]."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cx_voice.eval import opsd_report as rep

PARENT, CHILD = "p" * 32, "c" * 32
NOW = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)


def _run(run_id: str, tags: dict[str, str], name: str) -> Any:
    info = SimpleNamespace(
        run_id=run_id, run_name=name, experiment_id="7", status="FINISHED", start_time=0
    )
    return SimpleNamespace(info=info, data=SimpleNamespace(tags=tags, params={}))


class FakeClient:
    def __init__(self, metrics: dict[str, list[tuple[int, float]]], *, children: int = 1) -> None:
        self.metrics = metrics
        self.runs = {
            PARENT: _run(
                PARENT,
                {
                    "cxv.kind": "train",
                    "cxv.persona_version": "p1",
                    "cxv.persona_sha256": "255d3239" * 8,
                    "cxv.task": "3.5",
                },
                "opsd-run",
            ),  # fmt: skip
            CHILD: _run(
                CHILD,
                {
                    "cxv.kind": "train.swift",
                    "mlflow.parentRunId": PARENT,
                    "cxv.probe_sha256": "ab" * 32,
                    "cxv.probe_n": "200",
                },
                "swift-rlhf-x",
            ),  # fmt: skip
        }
        self.children = children

    def get_run(self, run_id: str) -> Any:
        return self.runs[run_id]

    def get_experiment(self, experiment_id: str) -> Any:
        return SimpleNamespace(name="cx-voice")

    def get_metric_history(self, run_id: str, key: str) -> list[Any]:
        assert run_id == CHILD  # metrics are read from the swift child
        return [SimpleNamespace(step=s, value=v) for s, v in self.metrics.get(key, [])]

    def search_runs(self, experiment_ids: list[str], filter_string: str = "") -> list[Any]:
        assert experiment_ids == ["7"] and PARENT in filter_string
        return [self.runs[CHILD]] * self.children


def _metrics() -> dict[str, list[tuple[int, float]]]:
    steps = range(5, 305, 5)  # 60 logged steps
    return {
        "cxv/completion_len_mean": [(s, 120 + s / 2) for s in steps],
        "cxv/completion_len_p90": [(s, 200 + s) for s in steps],
        "cxv/completion_markdown_share": [(s, 0.10 + s / 1000) for s in steps],
        "cxv/completion_slop_share": [(s, 0.05) for s in steps],
        "cxv/probe_kl": [(0, 0.0), (50, 0.02), (100, 0.05), (150, 0.04)],
        "cxv/probe_len_mean": [(0, 90.0), (50, 95.0), (100, 101.0), (150, 99.0)],
        "loss": [(5, 1.2), (300, 0.6)],
        "loss_dup": [],
    }


DRIFT = {
    "eval_file": "eval-v1.jsonl",
    "baseline": "sft",
    "counts": {"tool": 3039, "policy": 0},
    "models": {
        "sft": {m: {"rate": 0.9, "lo": 0.89, "hi": 0.91} for m in rep.DRIFT_METRICS},
        "opsd-150": {
            **{m: {"rate": 0.85, "lo": 0.84, "hi": 0.86} for m in rep.DRIFT_METRICS},
            "delta": {m: {"delta": -0.05, "lo": -0.07, "hi": -0.03} for m in rep.DRIFT_METRICS},
            "broke": {m: 170 for m in rep.DRIFT_METRICS},
            "fixed": {m: 18 for m in rep.DRIFT_METRICS},
        },
    },
}


def test_fills_every_placeholder_from_parent_id() -> None:
    data = rep.collect(FakeClient(_metrics()), PARENT)
    assert data.run_id == CHILD and data.tags["cxv.persona_version"] == "p1"
    text = rep.render(data, DRIFT, now=NOW)
    assert "$" not in text  # no unfilled placeholder
    assert text.startswith("# OPSD training metrics: opsd-run\n")
    assert "| persona version | `p1` |" in text
    assert "| mean length | 122 (5) | 270 (300) | +120% |" in text
    assert "| markdown share | 10.5% (5) | 40.0% (300) | +29.5 pp |" in text
    assert "200 probe prompts (sha256 `abababababababab`)" in text
    assert "| 100 | 0.05 |" in text
    assert "| `opsd-150` | 85.0% (-5.0 pp [-7.0, -3.0])" in text
    assert "Policy drift: not measured" in text
    assert "below the baseline; 170 items broke, 18 fixed" in text
    assert "Probe KL per token: 0.04 at step 150 (highest 0.05 at step 100)" in text
    assert "loss first → last | 1.2 → 0.6 (step 300)" in text
    by_step = text.split("By step")[1].split("##")[0]
    assert by_step.count("\n| ") - 1 == rep.MAX_STEP_ROWS  # rows, minus the header row


def test_child_id_works_and_missing_parts_say_so(tmp_path: Path) -> None:
    metrics = {"cxv/completion_len_mean": [(5, 100.0)]}
    text = rep.render(rep.collect(FakeClient(metrics), CHILD), None, now=NOW)
    assert "Not logged: the KL probe was off" in text
    assert "Not run for this report" in text
    assert "Fewer than two logged points" in text
    assert "not recorded on this run" in text  # child alone carries no persona tags


def test_refuses_runs_without_callback_metrics() -> None:
    with pytest.raises(rep.ReportError, match="cxv_opsd_metrics"):
        rep.collect(FakeClient({"loss": [(1, 1.0)]}), PARENT)


def test_refuses_other_kinds_and_ambiguous_children() -> None:
    client = FakeClient(_metrics())
    client.runs["e"] = _run("e", {"cxv.kind": "eval_drift"}, "drift-x")
    with pytest.raises(rep.ReportError, match="not a cxv train run"):
        rep.collect(client, "e")
    with pytest.raises(rep.ReportError, match="found 2"):
        rep.collect(FakeClient(_metrics(), children=2), PARENT)


@pytest.mark.parametrize(
    ("n", "want"),
    [(3, [1, 2, 3]), (12, list(range(1, 13))), (100, None)],
)
def test_pick_steps_keeps_ends(n: int, want: list[int] | None) -> None:
    got = rep.pick_steps(list(range(1, n + 1)))
    if want is not None:
        assert got == want
    else:
        assert got[0] == 1 and got[-1] == n and len(got) == rep.MAX_STEP_ROWS


def test_template_placeholders_match_render() -> None:
    import string

    names = {
        m.group("named") or m.group("braced")
        for m in string.Template.pattern.finditer(rep.TEMPLATE.read_text())
        if m.group("named") or m.group("braced")
    }
    assert names == {
        "run_name", "run_id", "experiment", "status", "started", "generated", "run_table",
        "completion_summary", "completion_steps", "probe_n", "probe_sha", "probe_table",
        "drift_section", "reading",
    }  # fmt: skip
