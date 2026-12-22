"""Acceptance checks for the full G.3 label run (``cxv data build --label-all``).

They read a finished build; they never start one. Skipped unless ``CXV_ACCEPT_BUILD_DIR`` points
at the build folder (the one holding ``manifest.json``). With ``CXV_ACCEPT_RUN_ID`` set as well,
the MLflow run of that build is checked too (reads ``MLFLOW_TRACKING_URI`` and its credentials
from the environment).

Done means (owner, 2026-12-22):
1. every eligible turn (train, and the test / eval turns the config resplits from it) was
   sent, and each one is labelled or counted under a failure reason;
2. failures stay at or under ``MAX_FAILURE_SHARE`` (the 300-turn pilot had 0);
3. ``build.grounded.label`` is in the manifest, and the MLflow run carries the ``label.*``
   metrics and the ``cxv.session`` / ``cxv.task`` / ``cxv.pr`` tags;
4. nothing was published: the run was a ``--no-publish`` build (Hub and aliases are checked by
   the owner; the deny rules block the commands);
5. a full-run report sits next to the pilot report and quotes this run's numbers.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

MAX_FAILURE_SHARE = 0.01
REPORT = Path(__file__).resolve().parents[2] / "reports" / "data" / "grounded-label-full.md"
RUN_CONTEXT_TAGS = ("cxv.session", "cxv.task", "cxv.pr")
LABEL_SPLITS = ["train", "test", "eval"]

BUILD_DIR = os.environ.get("CXV_ACCEPT_BUILD_DIR")
pytestmark = pytest.mark.skipif(
    not BUILD_DIR, reason="set CXV_ACCEPT_BUILD_DIR to a finished --label-all build"
)


@pytest.fixture(scope="module")
def manifest() -> dict[str, Any]:
    assert BUILD_DIR is not None
    path = Path(BUILD_DIR) / "manifest.json"
    assert path.is_file(), f"no manifest.json in {BUILD_DIR}: the build did not finish"
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="module")
def label(manifest: dict[str, Any]) -> dict[str, Any]:
    grounded = manifest.get("build", {}).get("grounded")
    assert grounded is not None, "manifest has no build.grounded: not a grounded build"
    section = grounded.get("label")
    assert section is not None, "manifest has no build.grounded.label: the label stage did not run"
    out: dict[str, Any] = section
    return out


def test_full_run_not_a_pilot(label: dict[str, Any]) -> None:
    assert label["label_limit"] is None, "a --label-limit pilot, not the --label-all run"
    # grounded-pilot.yaml resplits train into test / eval, so the build labels all three.
    assert label["label_splits"] == LABEL_SPLITS
    assert label["cache_only"] is False, "a --label-cache-only rebuild, not a labelling run"


def test_every_eligible_turn_accounted_for(label: dict[str, Any]) -> None:
    assert label["pool"] > 0
    assert label["sent"] == label["pool"], "some eligible turns were never sent"
    failed = sum(label["failures"].values())
    assert label["labelled"] + failed == label["sent"], "turns lost without a failure reason"
    by_split = label["by_split"]
    for split in LABEL_SPLITS:
        s = by_split[split]
        assert s["pool"] > 0, f"no eligible {split} turns"
        assert s["sent"] == s["pool"], f"some eligible {split} turns were never sent"
        assert s["labelled"] <= s["sent"]
    for key in ("pool", "sent", "labelled"):
        assert sum(by_split[s][key] for s in LABEL_SPLITS) == label[key], f"{key} split sums"


def test_failures_under_threshold(label: dict[str, Any]) -> None:
    failed = sum(label["failures"].values())
    share = failed / label["sent"]
    assert share <= MAX_FAILURE_SHARE, (
        f"{failed} of {label['sent']} turns failed ({share:.2%}), by reason {label['failures']}"
    )


def test_judge_recorded(label: dict[str, Any]) -> None:
    assert label["backend"] and label["model"] and label["judge_digest"]
    assert label["chunk_labels"], "no chunk labels counted"


def test_grounded_rows_written(manifest: dict[str, Any]) -> None:
    variants = manifest["build"]["grounded"].get("variants")
    assert variants is not None, "the variants stage (G.4) did not run on the labels"
    assert variants["rows"], "no grounded rows written"


def test_report_quotes_this_run(label: dict[str, Any]) -> None:
    assert REPORT.is_file(), f"missing {REPORT.relative_to(REPORT.parents[2])}"
    text = REPORT.read_text(encoding="utf-8")
    assert label["judge_digest"] in text, "report does not name this run's judge digest"
    assert f"{label['labelled']:,}" in text or str(label["labelled"]) in text, (
        "report does not quote this run's labelled count"
    )


@pytest.mark.skipif(not os.environ.get("CXV_ACCEPT_RUN_ID"), reason="set CXV_ACCEPT_RUN_ID")
def test_mlflow_run(label: dict[str, Any]) -> None:
    from mlflow.tracking import MlflowClient

    run = MlflowClient().get_run(os.environ["CXV_ACCEPT_RUN_ID"])
    for tag in RUN_CONTEXT_TAGS:
        assert run.data.tags.get(tag), f"run has no {tag} tag"
    assert run.data.tags["cxv.task"] == "G.3"
    metrics = run.data.metrics
    assert metrics.get("label.labelled") == label["labelled"]
    assert metrics.get("label.sent") == label["sent"]
    assert metrics.get("label.failed") == sum(label["failures"].values())
