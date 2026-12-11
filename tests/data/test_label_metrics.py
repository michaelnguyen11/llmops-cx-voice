"""The label report as MLflow metrics and a JSON artifact (task G.3).

Real MLflow on a temporary sqlite file (the ``tracker`` fixture), no network, no ``claude``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from build_helpers import build_result, make_cfg, patch_loaders
from test_attempts_tracking import LABEL_STATS  # type: ignore[import-not-found]
from test_build_tracking import runs  # type: ignore[import-not-found]

from cx_voice.common.env import Settings
from cx_voice.common.tracking import Tracker
from cx_voice.data.build_tracking import (
    LABEL_REPORT,
    BuildRecorder,
    label_report_of,
    skipped_label_metrics,
)
from cx_voice.data.format import data_config_hash
from cx_voice.data.label import LABEL_SPLITS, TRAIN_SPLIT, LabelReport

GIT = ("b" * 40, False)
SRC = Path(__file__).parents[2] / "src/cx_voice/data"


@pytest.fixture(autouse=True)
def _loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_loaders(monkeypatch)


def report() -> LabelReport:
    rep = LabelReport(splits=[TRAIN_SPLIT, LABEL_SPLITS[1]], pool=9, sent=6, labelled=5)
    rep.pool_by_split.update({LABEL_SPLITS[0]: 6, LABEL_SPLITS[1]: 3})
    rep.sent_by_split.update({LABEL_SPLITS[0]: 4, LABEL_SPLITS[1]: 2})
    rep.labelled_by_split.update({LABEL_SPLITS[0]: 3, LABEL_SPLITS[1]: 2})
    rep.failures["schema_invalid"] += 1
    rep.chunk_labels.update({"supports": 4, "irrelevant": 2})
    rep.calls, rep.stats = 4, LABEL_STATS
    return rep


def logged_run(
    settings: Settings, tracker: Tracker, tmp_path: Path, grounded: dict[str, Any], metrics: Any
) -> Any:
    rec = BuildRecorder(lambda m: None, system_metrics=False)
    cfg = make_cfg()
    rec.begin(settings, tracker, cfg, data_config_hash(cfg), {}, GIT, publish=False)
    result = build_result(tmp_path / "o", None)
    result.manifest["build"]["grounded"] = grounded
    result.metrics.update(metrics)
    rec.after_build(result)
    rec.finish(0, {"status": "built_local"})
    rec.close()
    (run,) = runs(tracker)
    return run


def artifact(tracker: Tracker, run_id: str) -> dict[str, Any]:
    local = tracker.client.download_artifacts(run_id, LABEL_REPORT)
    return json.loads(Path(local).read_text())  # type: ignore[no-any-return]


def test_metrics_and_artifact_of_a_label_report(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    rep = report()
    run = logged_run(settings, tracker, tmp_path, {"label": rep.as_dict()}, rep.as_metrics())
    m = run.data.metrics
    assert (m["label.pool"], m["label.sent"], m["label.labelled"]) == (9.0, 6.0, 5.0)
    assert m["label.calls"] == 4.0 and m["label.failed"] == 1.0 and m["label.skipped"] == 0.0
    assert m["label.failure.schema_invalid"] == 1.0 and m["label.chunk.supports"] == 4.0
    assert m["label.split.train.pool"] == 6.0 and m["label.split.test.labelled"] == 2.0
    assert f"label.split.{LABEL_SPLITS[2]}.pool" not in m  # only the labelled splits
    assert artifact(tracker, run.info.run_id)["by_split"]["test"] == {
        "pool": 3,
        "sent": 2,
        "labelled": 2,
    }


def test_cache_only_logs_zero_calls() -> None:
    m = LabelReport(cache_only=True, store_hits=7, sent=7, labelled=7).as_metrics()
    assert m["label.cache_only"] == 1.0 and m["label.store_hits"] == 7.0
    assert m["label.calls"] == 0.0 and m["label.cli.calls"] == 0.0 and m["label.skipped"] == 0.0


def test_skipped_label_stage_logs_what_is_true(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    run = logged_run(settings, tracker, tmp_path, {}, {})
    m = run.data.metrics
    assert m["label.skipped"] == 1.0 and m["label.calls"] == 0.0 and m["label.cache_only"] == 0.0
    assert artifact(tracker, run.info.run_id) == {"skipped": True}


def test_plain_build_logs_no_label_metrics() -> None:
    manifest: dict[str, Any] = {"build": {}}
    assert label_report_of(manifest) is None and skipped_label_metrics(manifest) == {}


def test_split_metric_names_come_from_the_constants() -> None:
    names = {n for n in LabelReport(splits=list(LABEL_SPLITS)).as_metrics() if ".split." in n}
    assert names == {
        f"label.split.{s}.{k}" for s in LABEL_SPLITS for k in ("pool", "sent", "labelled")
    }


def test_no_hard_coded_split_name_in_a_label_metric_name() -> None:
    for mod in ("label.py", "build_tracking.py"):
        text = (SRC / mod).read_text()
        assert not re.search(r"label\.split\.(train|test|eval|dev)\b", text), mod
