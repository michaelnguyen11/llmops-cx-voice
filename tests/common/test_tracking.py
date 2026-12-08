from unittest.mock import MagicMock

import pytest

from cx_voice.common.config import LoraConfig, config_hash
from cx_voice.common.env import load_settings
from cx_voice.common.lineage import LineageRecord
from cx_voice.common.tracking import Tracker, TrackingError


def make(monkeypatch: pytest.MonkeyPatch, mode: str = "online") -> tuple[Tracker, MagicMock]:
    monkeypatch.setenv("WANDB_MODE", mode)
    s = load_settings(
        environ={"HF_TOKEN": "t", "HF_ORG": "acme", "WANDB_API_KEY": "k", "WANDB_ENTITY": "team"}
    )
    w = MagicMock()
    return Tracker(s, wandb_module=w), w


def test_start_run_logs_config_and_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    tr, w = make(monkeypatch)
    cfg = LoraConfig()
    lin = LineageRecord(
        dataset_repo="a/d",
        dataset_revision="r",
        base_model="m",
        base_revision="x",
        config_hash="h",
        seed=1,
    )
    tr.start_run("sft", {"lora": cfg}, lineage=lin)
    w.login.assert_called_once_with(key="k")
    kw = w.init.call_args.kwargs
    assert kw["job_type"] == "sft"
    assert kw["project"] == "cx-voice" and kw["entity"] == "team"
    assert kw["config"]["config_hash"] == config_hash(cfg)
    assert kw["config"]["lora"]["r"] == 64
    assert kw["config"]["lineage"]["dataset_repo"] == "a/d"


@pytest.mark.parametrize("mode", ["offline", "disabled"])
def test_offline_modes_skip_login_and_pass_mode(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    tr, w = make(monkeypatch, mode)
    tr.start_run("eval", {"lora": LoraConfig()})
    w.login.assert_not_called()
    assert w.init.call_args.kwargs["mode"] == mode


def test_reference_artifact_has_no_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    tr, w = make(monkeypatch)
    run = MagicMock()
    tr.log_reference_artifact(run, "dataset", "dataset", "acme/cx-voice-data", "dataset", "sha1")
    art = w.Artifact.return_value
    assert w.Artifact.call_args.args == ("dataset",)
    assert w.Artifact.call_args.kwargs["metadata"]["revision"] == "sha1"
    art.add_reference.assert_called_once_with(
        "hf://datasets/acme/cx-voice-data@sha1", name="hub", checksum=False
    )
    art.add_file.assert_not_called()
    art.add_dir.assert_not_called()
    run.log_artifact.assert_called_once_with(art, aliases=[])


def test_reference_artifact_rejects_unknown_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    tr, _ = make(monkeypatch)
    with pytest.raises(ValueError):
        tr.log_reference_artifact(MagicMock(), "m", "model", "a/m", "model", "s", aliases=("prod",))


def test_set_alias_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    tr, w = make(monkeypatch)
    art = w.Api.return_value.artifact.return_value
    art.aliases = ["v2"]
    tr.set_alias("model", "v2", "champion")
    w.Api.return_value.artifact.assert_called_once_with("team/cx-voice/model:v2")
    assert "champion" in art.aliases
    art.save.assert_called_once()


def test_set_alias_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    tr, w = make(monkeypatch)
    art = w.Api.return_value.artifact.return_value
    art.aliases = ["uat"]
    tr.set_alias("model", "v2", "uat")
    art.save.assert_not_called()


def test_set_alias_validation_and_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    tr, _ = make(monkeypatch)
    with pytest.raises(ValueError):
        tr.set_alias("model", "v1", "latest")
    tr, w = make(monkeypatch, "offline")
    with pytest.raises(TrackingError):
        tr.set_alias("model", "v1", "candidate")
    w.Api.assert_not_called()
