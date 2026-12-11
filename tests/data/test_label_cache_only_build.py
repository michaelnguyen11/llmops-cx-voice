"""``cxv data build --label-cache-only`` end to end: no claude, no API client, no process [G.9]."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from build_helpers import DATA, patch_loaders
from test_grounded import data_dir  # noqa: F401
from test_label import FakeJudge

from cx_voice.common import judge, judge_cli
from cx_voice.common.config import load_data_config
from cx_voice.common.env import Settings
from cx_voice.data import cli_ops
from cx_voice.data import label as lb


def grounded_config(tmp_path: Path) -> Path:
    raw = json.loads(json.dumps(DATA))
    raw["sources"]["multidoc2dial"] = {
        "role": "grounded",
        "url": "https://example.com/md2d",
        "license": "Apache-2.0",
    }
    raw["grounded"] = {
        "docs_source": "multidoc2dial",
        "retriever": {"backend": "multidoc2dial", "top_k": 3},
        "filler_source": "abcd",
    }
    path = tmp_path / "grounded.yaml"
    path.write_text(yaml.safe_dump({"data": raw}), encoding="utf-8")
    return path


def options(path: Path, tmp_path: Path, **kw: Any) -> cli_ops.BuildOptions:
    base: dict[str, Any] = {
        "no_publish": True,
        "no_score": True,
        "label_limit": 50,
        "label_splits": ("train", "test", "eval"),
        "out_dir": tmp_path / "out",
    }
    return cli_ops.BuildOptions(path, **{**base, **kw})


def test_cache_only_without_no_score_is_refused_exit_3(settings: Settings, tmp_path: Path) -> None:
    opts = options(grounded_config(tmp_path), tmp_path, no_score=False, label_cache_only=True)
    code, out = cli_ops.run_build(settings, opts, print)
    assert code == cli_ops.EXIT_REFUSED == 3 and "--no-score" in out["error"]


def test_cache_only_build_runs_end_to_end_without_claude(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,  # noqa: F811
) -> None:
    patch_loaders(monkeypatch)
    path = grounded_config(tmp_path)
    cfg = load_data_config(path, env=cli_ops.config_env(settings, no_score=True))
    # 1. fill the label store the ordinary way (a fake judge; this is the earlier full label run)
    first = options(path, tmp_path, out_dir=tmp_path / "first")
    run_dir = settings.cxv_runs_dir / "label" / lb.label_run_name(cfg.score)
    store_judge = _StoreWriter(run_dir, cfg)
    code, out = cli_ops.run_build(
        settings, first, print, analyzer=lambda t: [], label_judge=store_judge
    )
    assert code == 0 and store_judge.written > 0, out
    before = (run_dir / "verdicts.jsonl").stat()

    # 2. the cache-only build: anything that could reach claude or the API raises
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("claude, a process or an API client was reached")

    monkeypatch.setattr(judge_cli.ClaudeCliJudge, "check_ready", boom)
    monkeypatch.setattr(judge_cli.ClaudeCliJudge, "run", boom)
    real_popen = subprocess.Popen

    def guarded_popen(args: Any, *a: Any, **k: Any) -> Any:
        if "claude" in " ".join(map(str, args if isinstance(args, (list, tuple)) else [args])):
            raise AssertionError("a claude process was started")
        return real_popen(args, *a, **k)  # git, system metrics: not a judge

    monkeypatch.setattr(subprocess, "Popen", guarded_popen)
    monkeypatch.setattr(cli_ops, "git_state", lambda _repo: ("abc1234", False))
    monkeypatch.setattr(judge, "make_client", boom)
    monkeypatch.setattr(cli_ops, "make_client", boom)
    monkeypatch.setattr(lb, "make_client", boom)
    second = options(path, tmp_path, out_dir=tmp_path / "second", label_cache_only=True)
    logs: list[str] = []
    code, out = cli_ops.run_build(settings, second, logs.append, analyzer=lambda t: [])
    assert code == 0 and out["status"] == "built_local", out
    assert any("read from the label store only" in m for m in logs)
    assert (run_dir / "verdicts.jsonl").stat().st_mtime_ns == before.st_mtime_ns
    assert (run_dir / "verdicts.jsonl").stat().st_size == before.st_size
    man = json.loads((tmp_path / "second" / "grounded" / "manifest.json").read_text())
    assert man["scored"] is False  # the ABCD filler turns were not scored
    plain = json.loads((tmp_path / "second" / "manifest.json").read_text())
    lab = plain["build"]["grounded"]["label"]
    assert lab["cache_only"] is True and lab["store_hits"] == lab["sent"] > 0
    assert lab["thinking_tokens"] == 0


def test_cache_only_with_an_empty_store_fails_before_the_pipeline(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,  # noqa: F811
) -> None:
    patch_loaders(monkeypatch)
    opts = options(grounded_config(tmp_path), tmp_path, label_cache_only=True)
    seen: list[str] = []
    code, out = cli_ops.run_build(settings, opts, seen.append, analyzer=lambda t: [])
    assert code == 1 and "missing or empty" in out["error"]
    assert not any(m.startswith("stage:") for m in seen)  # nothing ran
    assert not (settings.cxv_runs_dir / "label").exists()  # and no store was created


class _StoreWriter(FakeJudge):
    """FakeJudge that also writes every verdict to the label store, like a real judge run."""

    def __init__(self, run_dir: Path, cfg: Any) -> None:
        super().__init__()
        self.written = 0
        self.store = judge.JudgeStore(run_dir, lb.build_label_spec(cfg.score))

    def run(self, items: Any, *, mode: str = "batch") -> dict[str, judge.Verdict]:
        out = super().run(items)
        for it in items:
            self.store.put(it.content_sha, out[it.custom_id])
            self.written += 1
        return out
