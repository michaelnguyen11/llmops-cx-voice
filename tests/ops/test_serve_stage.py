"""`cxv serve set-stage` (task 5.2): refusals, champion, the uat order, rollback, serve.env."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest
from stage_fakes import (
    OLD_SHA,
    REPLY,
    SHA,
    Clock,
    Events,
    StageHttp,
    StageHub,
    StageQueue,
    StageServe,
    StageTracker,
)

from cx_voice.common.env import Settings
from cx_voice.eval import output_filter
from cx_voice.ops import serve_stage as ss
from cx_voice.ops.queue import RUNNING

OLD_ENV = "CXV_SERVE_MODEL=acme/cx-voice-qwen35-4b:merged\nCXV_SERVE_REVISION=" + OLD_SHA + "\n"


class Rig:
    def __init__(self, settings: Settings) -> None:
        self.ev = Events()
        self.tracker = StageTracker(self.ev)
        self.hub = StageHub()
        self.queue = StageQueue(self.ev)
        self.serve = StageServe(self.ev)
        self.http = StageHttp(self.ev)
        self.clock = Clock()
        self.settings = settings
        smoke = ss.SmokeConfig("system", (("a", "q1"), ("b", "q2")))
        self.deps = ss.StageDeps(
            settings=settings, hub=self.hub, tracker=self.tracker, queue=self.queue,
            serve=self.serve, smoke=smoke, base_name="qwen35-4b",
            environ={"CXV_SESSION": "s1", "CXV_PR": "9"}, http=self.http,
            sleep=self.clock.sleep, clock=self.clock, ready_timeout_s=30.0, poll_s=1.0,
            hf_home=settings.cxv_cache_dir / "hf",
        )  # fmt: skip

    @property
    def env_path(self) -> Path:
        return self.deps.serve_env_path

    def run(self, stage: str = "uat", tag: str = "v2") -> tuple[int, dict[str, object]]:
        return ss.run_set_stage(self.deps, stage, tag)


@pytest.fixture
def rig(settings: Settings) -> Rig:
    r = Rig(settings)
    r.env_path.parent.mkdir(parents=True)
    r.env_path.write_text(OLD_ENV)
    return r


def refused(rig: Rig, stage: str = "uat", tag: str = "v2") -> str:
    code, out = rig.run(stage, tag)
    assert code == 3, out
    assert rig.env_path.read_text() == OLD_ENV
    assert "stop" not in rig.ev.log and "alias:uat" not in rig.ev.log
    return str(out["error"])


# --- refusals ---


def test_no_version(rig: Rig) -> None:
    assert "no registry version" in refused(rig, tag="v9")


def test_two_versions(rig: Rig) -> None:
    rig.tracker.versions["6"].tags["hub_tag"] = "v2"
    assert "2 registry versions" in refused(rig)


def test_not_promotable(rig: Rig) -> None:
    from cx_voice.common.tracking import PromotionRefused  # noqa: F401

    rig.tracker.refuse = "experiment-only"
    assert "experiment-only" in refused(rig)
    assert rig.ev.log == ["check"]


def test_mlflow_down(rig: Rig) -> None:
    rig.tracker.server_ok = False
    refused(rig)
    assert rig.ev.log == []


GONE = ["README.md", "merged/config.json", "merged/model-00001.safetensors"]


@pytest.mark.parametrize("gone", GONE)
def test_missing_card_files(rig: Rig, gone: str) -> None:
    rig.hub.files.remove(gone)
    assert "no model card" in refused(rig)


def test_hub_tag_sha_mismatch(rig: Rig) -> None:
    rig.hub.tags["v2"] = "f" * 40
    assert "Hub tag v2" in refused(rig)


def test_job_running(rig: Rig) -> None:
    rig.queue.add(RUNNING)
    assert "RUNNING" in refused(rig)
    assert rig.ev.log == ["check", "lock", "unlock"]


@pytest.mark.parametrize("value", [None, "", "7", "of-x", "of-"])
def test_filter_missing_or_malformed(rig: Rig, value: str | None) -> None:
    tags = rig.tracker.versions["7"].tags
    tags.pop("cxv.filter_version")
    if value is not None:
        tags["cxv.filter_version"] = value
    assert "re-score G1/G2" in refused(rig)


def test_filter_below_floor(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    rig.tracker.versions["7"].tags["cxv.filter_version"] = "of-6"
    assert "below the minimum" in refused(rig)


def test_filter_equal_floor_ok(rig: Rig) -> None:
    assert rig.run()[0] == 0


def test_filter_above_floor_with_current_equal(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(output_filter, "FILTER_VERSION", "of-8")
    rig.tracker.versions["7"].tags["cxv.filter_version"] = "of-8"
    code, out = rig.run()
    assert code == 0 and out["filter_version"] == "of-8" and out["gate_filter_version"] == "of-8"
    assert "CXV_SERVE_FILTER_VERSION=of-8\n" in rig.env_path.read_text()


def test_current_filter_older_than_gate(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    rig.tracker.versions["7"].tags["cxv.filter_version"] = "of-9"
    assert "older than the gate's" in refused(rig)


def test_filter_not_required_for_champion(rig: Rig) -> None:
    rig.tracker.versions["7"].tags.pop("cxv.filter_version")
    assert rig.run("champion")[0] == 0


# --- champion ---


def test_champion_moves_alias_only(rig: Rig) -> None:
    code, out = rig.run("champion")
    assert code == 0 and rig.tracker.aliases["champion"] == "7"
    assert rig.ev.log == ["check", "alias:champion"]
    assert rig.env_path.read_text() == OLD_ENV
    run = rig.tracker.runs[str(out["run_id"])]
    assert run["name"] == "serve-set-stage-champion-v2" and run["status"] == "FINISHED"


# --- uat ---


def test_uat_happy_path_order(rig: Rig) -> None:
    code, out = rig.run()
    assert code == 0, out
    assert rig.ev.log == [
        "check", "lock", "stop", "start", "ready", "smoke", "smoke", "alias:uat", "unlock",
    ]  # fmt: skip
    assert rig.tracker.aliases["uat"] == "7"
    assert out["previous"] == {"tag": "v1", "version": "6"}
    assert out["smoke"]["passed"] == 2  # type: ignore[index]
    assert out["filter_version"] == output_filter.FILTER_VERSION
    assert out["tag"] == "v2" and out["version"] == "7" and "duration_s" in out
    assert out["cold_download"] is True


def test_serve_env_content_atomic_and_mode(rig: Rig) -> None:
    rig.run()
    text = rig.env_path.read_text()
    assert text.splitlines() == [
        "CXV_SERVE_MODEL=acme/cx-voice-qwen35-4b:merged",
        f"CXV_SERVE_REVISION={SHA}",
        "CXV_SERVE_TAG=v2",
        f"CXV_SERVE_FILTER_VERSION={output_filter.FILTER_VERSION}",
    ]
    assert stat.S_IMODE(rig.env_path.stat().st_mode) == 0o600
    assert not list(rig.env_path.parent.glob("*.tmp"))


def test_write_serve_env_replaces_atomically(tmp_path: Path) -> None:
    path = tmp_path / "d" / "serve.env"
    ss.write_serve_env(path, "A=1\n")
    ss.write_serve_env(path, "A=2\n")
    assert path.read_text() == "A=2\n" and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [p.name for p in path.parent.iterdir()] == ["serve.env"]


def test_ready_waits(rig: Rig) -> None:
    rig.http.not_ready_polls = 3
    code, out = rig.run()
    assert code == 0 and rig.http.polls == 4 and out["ready_s"] >= 3  # type: ignore[operator]


def test_readiness_timeout_rolls_back(rig: Rig) -> None:
    rig.http.never_ready = True
    code, out = rig.run()
    assert code == 1 and out["rolled_back"] is True and out["status"] == "failed"
    assert "not ready" in str(out["error"])
    assert rig.tracker.aliases["uat"] == "6"
    assert rig.env_path.read_text() == OLD_ENV
    assert rig.ev.log.count("start") == 2 and rig.ev.log[-2:] == ["start", "unlock"]
    run = rig.tracker.runs[str(out["run_id"])]
    assert run["status"] == "FAILED" and run["params"]["rolled_back"] == "true"


@pytest.mark.parametrize(
    ("reply", "status", "reason"),
    [
        ("", 200, "empty"),
        ("<think>hmm</think> Fine.", 200, "think_tag"),
        ("I am a real human agent and happy to help.", 200, "claims_human"),
        (REPLY, 500, "http_status"),
        (None, 200, "malformed"),
    ],
)
def test_smoke_failure_rolls_back(rig: Rig, reply: str | None, status: int, reason: str) -> None:
    rig.http.reply, rig.http.status = reply, status
    code, out = rig.run()
    assert code == 1 and out["rolled_back"] is True
    assert reason in str(out["error"])
    assert rig.tracker.aliases["uat"] == "6" and "alias:uat" not in rig.ev.log
    assert rig.env_path.read_text() == OLD_ENV
    assert rig.serve.starts == 2


def test_alias_failure_rolls_back(rig: Rig) -> None:
    rig.tracker.fail_alias = RuntimeError("mlflow gone")
    code, out = rig.run()
    assert code == 1 and out["rolled_back"] is True
    assert rig.tracker.aliases["uat"] == "6" and rig.env_path.read_text() == OLD_ENV


def test_failure_without_previous_removes_env_and_stops(settings: Settings) -> None:
    rig = Rig(settings)
    rig.tracker.aliases.pop("uat")
    rig.http.never_ready = True
    code, out = rig.run()
    assert code == 1 and out["rolled_back"] is True
    assert not rig.env_path.exists()
    assert rig.serve.starts == 1 and rig.ev.log[-2:] == ["stop", "unlock"]
    assert out["previous"] == {"tag": None, "version": None}


def test_rollback_failure_is_loud(rig: Rig) -> None:
    rig.http.never_ready = True
    rig.serve.fail_start_at = 2
    code, out = rig.run()
    assert code == 4 and out["status"] == "rollback_failed" and out["rolled_back"] is False
    assert "ctl.sh up failed" in str(out["rollback_error"])


def test_start_failure_rolls_back(rig: Rig) -> None:
    rig.serve.fail_start_at = 1
    code, out = rig.run()
    assert code == 1 and out["rolled_back"] is True


def test_no_reply_text_in_output_or_mlflow(rig: Rig) -> None:
    rig.http.reply = "Call me at +1 415 555 0199 or see https://evil.example/x for MetaDefender."
    code, out = rig.run()
    blob = json.dumps(out) + json.dumps(rig.tracker.runs)
    assert code == 0
    assert "MetaDefender" not in blob and "evil.example" not in blob and "555" not in blob
    assert out["smoke"]["filter_counts"]  # type: ignore[index]


def test_smoke_request_shape(rig: Rig) -> None:
    rig.run()
    body = rig.http.posts[0]
    assert body["model"] == "cx-voice-uat" and body["temperature"] == 0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"][0] == {"role": "system", "content": "system"}


def test_mlflow_run_record(rig: Rig) -> None:
    _, out = rig.run()
    run = rig.tracker.runs[str(out["run_id"])]
    assert run["name"] == "serve-set-stage-uat-v2" and run["status"] == "FINISHED"
    assert run["tags"]["cxv.task"] == "5.2" and run["tags"]["cxv.session"] == "s1"
    p = run["params"]
    assert p["stage"] == "uat" and p["tag"] == "v2" and p["previous_tag"] == "v1"
    assert p["filter_version"] == output_filter.FILTER_VERSION
    assert p["gate_filter_version"] == "of-7" and p["revision"] == SHA
    assert {"duration_s", "ready_s", "smoke.passed"} <= set(run["metrics"])


def test_cold_download_false_when_cached(rig: Rig) -> None:
    cfg = (rig.deps.cache_root() / "hub" / "models--acme--cx-voice-qwen35-4b" / "snapshots" / SHA
           / "merged" / "config.json")  # fmt: skip
    cfg.parent.mkdir(parents=True)
    cfg.write_text("{}")
    assert rig.run()[1]["cold_download"] is False


def test_parse_filter_version() -> None:
    assert ss.parse_filter_version("of-12") == 12
    assert ss.parse_filter_version("of-1x") is None and ss.parse_filter_version(None) is None


def test_load_smoke_file() -> None:
    cfg = ss.load_smoke(Path(__file__).resolve().parents[2] / ss.SMOKE_PATH, "sys")
    assert 3 <= len(cfg.prompts) <= 5 and cfg.temperature == 0 and cfg.max_tokens == 256


def test_queue_lock_timeout_is_a_refusal(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    from cx_voice.ops.queue import QueueLockTimeout

    def busy() -> None:
        raise QueueLockTimeout("queue lock still held by serve set-stage (pid 1)")

    monkeypatch.setattr(rig.queue, "hold_claims", busy)
    assert "queue lock still held" in refused(rig)
