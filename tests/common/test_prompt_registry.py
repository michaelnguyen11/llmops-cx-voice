"""Prompt Registry sync (task 1.7): content-addressed, idempotent, aliased. Real MLflow, sqlite."""

from __future__ import annotations

from pathlib import Path

import pytest
from mlflow.exceptions import MlflowException

from cx_voice.common import prompt_registry as pr
from cx_voice.common.env import Settings
from cx_voice.common.judge_trace import JudgeObserver, sampled
from cx_voice.common.tracking import Tracker


@pytest.fixture
def tracker(tmp_path: Path) -> Tracker:
    s = Settings.model_validate(
        {
            "hf_token": "x",
            "hf_org": "acme",
            "mlflow_tracking_uri": f"sqlite:///{tmp_path}/mlflow.db",
        }
    )
    return Tracker(s, artifact_location=str(tmp_path / "artifacts"))


def test_same_text_gives_no_new_version_and_changed_text_does(tracker: Tracker) -> None:
    a = pr.PromptDef("p-one", "You are Ozzy.")
    first = pr.sync_prompts(tracker, ("g1", False), [a])["p-one"]
    again = pr.sync_prompts(tracker, ("g2", False), [a])["p-one"]
    assert (first.version, first.created) == (1, True)
    assert (again.version, again.created) == (1, False)
    changed = pr.sync_prompts(
        tracker, ("g3", True), [pr.PromptDef("p-one", "You are Ozzy. Be brief.")]
    )
    assert (changed["p-one"].version, changed["p-one"].created) == (2, True)
    v2 = tracker.client.get_prompt_version("p-one", 2)
    assert v2 is not None
    assert v2.tags["sha256"] == pr.PromptDef("p-one", "You are Ozzy. Be brief.").sha256
    assert v2.tags["git_sha"] == "g3" and v2.tags["git_dirty"] == "true"
    assert v2.commit_message == f"sha256 {v2.tags['sha256'][:12]}"
    assert v2.template == "You are Ozzy. Be brief."


def test_in_use_alias_moves_only_when_asked(tracker: Tracker) -> None:
    g = ("g", False)
    pr.sync_prompts(tracker, g, [pr.PromptDef("p-two", "one")], move_alias=False)
    with pytest.raises(MlflowException):
        tracker.client.get_prompt_version_by_alias("p-two", "in-use")
    pr.sync_prompts(tracker, g, [pr.PromptDef("p-two", "one")])
    pr.sync_prompts(tracker, g, [pr.PromptDef("p-two", "two")])
    assert tracker.client.get_prompt_version_by_alias("p-two", "in-use").version == 2


def test_alias_rule_and_dirty_skip(tracker: Tracker) -> None:
    assert pr.alias_allowed(("g", False), publish=True)
    assert not pr.alias_allowed(("g", True), publish=True)
    assert not pr.alias_allowed(("g", False), publish=False)
    d = pr.PromptDef("p-four", "text")
    skipped = pr.sync_prompts(tracker, ("g", True), [d], create=False, move_alias=False)
    assert skipped["p-four"].version is None
    assert tracker.client.get_prompt("p-four") is None  # nothing was registered
    assert pr.prompt_tags(skipped) == {"cxv.prompt.p-four": "unregistered"}
    pr.sync_prompts(tracker, ("g", False), [d])
    reused = pr.sync_prompts(tracker, ("g", True), [d], create=False, move_alias=False)
    assert reused["p-four"].version == 1 and not reused["p-four"].created


def test_code_prompts_are_the_texts_the_code_loads() -> None:
    from cx_voice.common.prompts import brand_template, serving_system, student_system
    from cx_voice.data.score import load_rubric

    by_name = {d.name: d.text for d in pr.code_prompts()}
    assert by_name[pr.STUDENT_SYSTEM] == student_system()
    assert by_name[pr.JUDGE_TURN_SCORE] == load_rubric()
    assert "<!--" not in by_name[pr.TEACHER_PERSONA]
    assert by_name[pr.STUDENT_SYSTEM_BRAND] == brand_template()
    assert by_name[pr.SERVING_SYSTEM] == serving_system()
    assert set(by_name) == {
        pr.STUDENT_SYSTEM,
        pr.STUDENT_SYSTEM_BRAND,
        pr.SERVING_SYSTEM,
        pr.JUDGE_TURN_SCORE,
        pr.TEACHER_PERSONA,
    }


def test_sampling_is_deterministic_and_proportional() -> None:
    ids = [f"t{i}" for i in range(4000)]
    assert [sampled(i, 0.02) for i in ids] == [sampled(i, 0.02) for i in ids]
    share = sum(sampled(i, 0.1) for i in ids) / len(ids)
    assert 0.07 < share < 0.13 and sampled("x", 1.0) and not sampled("x", 0.0)


def test_observer_percentiles() -> None:
    obs = JudgeObserver("m", "claude_cli", "r")
    obs.latencies_s = [float(i) for i in range(1, 101)]
    m = obs.metrics()
    assert m["judge.latency_p50_s"] == 51.0 and m["judge.latency_p95_s"] == 96.0


def test_prompt_is_linked_to_the_experiment_not_to_default(tracker: Tracker) -> None:
    exp = tracker.experiment_id()
    pr.sync_prompts(tracker, ("g", False), [pr.PromptDef("p-three", "text")])
    pr.sync_prompts(tracker, ("g", False), [pr.PromptDef("p-three", "text")])
    info = tracker.client.get_prompt("p-three")
    assert info is not None and info.tags["_mlflow_experiment_ids"] == f",{exp},"
