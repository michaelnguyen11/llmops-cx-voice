"""CLI wiring of parallel redaction and the stage cache (task 1.7)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from build_helpers import patch_loaders, write_config

from cx_voice.common.env import Settings, load_settings
from cx_voice.data import cli_ops


def test_settings_read_redact_workers() -> None:
    env = {"CXV_JOB_ID": "j", "HF_TOKEN": "t", "HF_ORG": "o", "MLFLOW_TRACKING_URI": "http://h"}
    assert load_settings(environ=env).cxv_redact_workers is None
    assert load_settings(environ={**env, "CXV_REDACT_WORKERS": "3"}).cxv_redact_workers == 3
    assert load_settings(environ={**env, "CXV_REDACT_WORKERS": ""}).cxv_redact_workers is None


def test_workers_option_beats_env_beats_default(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Mem:
        available = 100 * 1024**3

    monkeypatch.setattr(cli_ops.psutil, "virtual_memory", lambda: Mem())
    log: list[str] = []
    cfg = Path("x.yaml")
    assert (
        cli_ops.redact_workers(settings, cli_ops.BuildOptions(cfg, redact_workers=2), log.append)
        == 2
    )
    env_set = settings.model_copy(update={"cxv_redact_workers": 3})
    assert cli_ops.redact_workers(env_set, cli_ops.BuildOptions(cfg), log.append) == 3
    assert (
        cli_ops.redact_workers(env_set, cli_ops.BuildOptions(cfg, redact_workers=1), log.append)
        == 1
    )
    assert cli_ops.redact_workers(settings, cli_ops.BuildOptions(cfg), log.append) >= 1


def test_workers_are_capped_by_memory_above_the_floor(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Mem:
        available = (settings.cxv_mem_floor_gb + 5) * 1024**3

    monkeypatch.setattr(cli_ops.psutil, "virtual_memory", lambda: Mem())
    log: list[str] = []
    opts = cli_ops.BuildOptions(Path("x.yaml"), redact_workers=8)
    assert cli_ops.redact_workers(settings, opts, log.append) == 2
    assert any("8 workers requested, 2 fit" in m for m in log)
    Mem.available = 1 * 1024**3  # below the floor: still one worker, never zero
    assert cli_ops.redact_workers(settings, opts, log.append) == 1


def test_bad_workers_refused(settings: Settings, tmp_path: Path) -> None:
    opts = cli_ops.BuildOptions(write_config(tmp_path), no_publish=True, redact_workers=0)
    code, out = cli_ops.run_build(settings, opts, lambda m: None)
    assert code == 3 and "--redact-workers" in out["error"]


def test_run_build_logs_cached_stages_and_no_stage_cache(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_loaders(monkeypatch)
    cfg = write_config(tmp_path)
    out_dir = tmp_path / "build"

    def go(**kw: Any) -> list[str]:
        logs: list[str] = []
        opts = cli_ops.BuildOptions(
            cfg, no_publish=True, no_score=True, out_dir=out_dir, redact_workers=1, **kw
        )
        # an injected analyzer has no id, so redact (and with it clean) is not cached; demacro is
        code, payload = cli_ops.run_build(settings, opts, logs.append, analyzer=lambda t: [])
        assert code == 0, payload
        (out_dir / "eval" / "eval-v1.jsonl").unlink(missing_ok=True)
        return logs

    first = go()
    assert any(m.startswith("clean: ") and m.endswith(" conversations") for m in first)
    assert any(
        m.startswith("redact: ") and "/" in m and m.endswith(" conversations") for m in first
    )
    again = go()
    assert "stage: clean (cached)" not in again  # redact is not cached: clean reruns in memory
    assert "stage: demacro (cached)" in again
    assert "stage: redact" in again and "stage: redact (cached)" not in again
    forced = go(no_stage_cache=True)
    assert not any("(cached)" in m for m in forced)
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["build"]["stages"]


def test_empty_base_source_fails_with_exit_1(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cx_voice.common.schemas import Conversation
    from cx_voice.data import build as build_mod

    patch_loaders(monkeypatch)
    real = build_mod.load_source

    def no_xlam(name: str, src: Any, limit: int | None = None) -> list[Conversation]:
        return [] if name == "xlam" else real(name, src, limit)

    monkeypatch.setattr(build_mod, "load_source", no_xlam)
    opts = cli_ops.BuildOptions(
        write_config(tmp_path),
        no_publish=True,
        no_score=True,
        out_dir=tmp_path / "b",
        redact_workers=1,
    )
    code, payload = cli_ops.run_build(settings, opts, lambda m: None, analyzer=lambda t: [])
    assert code == 1 and "base" in payload["error"] and "no rows" in payload["error"]


def _hide(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda n, *a, **k: None if n in names else real(n, *a, **k)
    )


def test_missing_data_extra_refuses_before_any_stage(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_loaders(monkeypatch)
    _hide(monkeypatch, "presidio_analyzer")
    out_dir = tmp_path / "build"
    logs: list[str] = []
    opts = cli_ops.BuildOptions(
        write_config(tmp_path), no_publish=True, no_score=True, out_dir=out_dir
    )
    code, out = cli_ops.run_build(settings, opts, logs.append)  # no analyzer: the real path
    assert code == 3 and out["status"] == "refused"
    assert (
        "presidio_analyzer" in out["error"] and "uv sync --extra dev --extra data" in out["error"]
    )
    assert not any(m.startswith("stage:") for m in logs)
    assert not out_dir.exists()


def test_extra_guard_passes_when_modules_present_or_analyzer_injected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from build_helpers import make_cfg

    cfg = make_cfg()
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a, **k: object())
    assert cli_ops.extra_guard(cfg, analyzer_injected=False) is None
    monkeypatch.undo()
    _hide(monkeypatch, "presidio_analyzer", "en_core_web_lg")
    assert cli_ops.extra_guard(cfg, analyzer_injected=True) is None  # fake analyzer: no presidio
    assert cli_ops.missing_modules(cfg, analyzer_injected=False) == [
        "presidio_analyzer",
        "en_core_web_lg",
    ]
