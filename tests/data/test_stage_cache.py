"""Stage checkpoints of `cxv data build` (task 1.7): reuse, invalidation, atomic files."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from build_helpers import DATA, PERSONA, no_pii, patch_loaders

from cx_voice.common.config import DataConfig
from cx_voice.data import stage_cache as sc
from cx_voice.data.build import BuildResult, build_dataset
from cx_voice.data.clean import CleanReport
from cx_voice.data.demacro import DemacroReport
from cx_voice.data.redact import RedactReport


@pytest.fixture(autouse=True)
def _fake_loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_loaders(monkeypatch)


def cfg_with(**sections: Any) -> DataConfig:
    data = copy.deepcopy(DATA)
    data.update(sections)
    return DataConfig.model_validate(data)


def run(out: Path, notes: list[str], cfg: DataConfig | None = None, **kw: Any) -> BuildResult:
    kw.setdefault("analyzer", no_pii)
    kw.setdefault("analyzer_id", "no-pii")
    return build_dataset(
        cfg or cfg_with(),
        out,
        eval_version=1,
        persona_path=PERSONA,
        on_stage=notes.append,
        **kw,
    )


def reset_outputs(out: Path) -> None:
    """Drop the written dataset (eval files are frozen) but keep the stage checkpoints."""
    for p in out.iterdir():
        if p.name != ".stages":
            shutil.rmtree(p) if p.is_dir() else p.unlink()


def cached(notes: list[str]) -> set[str]:
    return {n.split(" ")[0] for n in notes if n.endswith("(cached)")}


def test_second_run_reuses_every_stage_and_matches(tmp_path: Path) -> None:
    out = tmp_path / "out"
    first_notes: list[str] = []
    first = run(out, first_notes)
    assert cached(first_notes) == set()
    for stage in ("clean", "redact", "demacro"):
        assert (out / ".stages" / f"{stage}.jsonl").is_file()
        assert (out / ".stages" / f"{stage}.meta.json").is_file()
    second_notes: list[str] = []
    second = run(out, second_notes)
    assert cached(second_notes) == {"clean", "redact", "demacro"}
    assert "redact (cached)" in second_notes
    assert second.manifest["files"] == first.manifest["files"]
    assert second.metrics == first.metrics
    assert second.drops == first.drops


def test_cached_run_equals_cold_run(tmp_path: Path) -> None:
    warm_dir, cold_dir = tmp_path / "warm", tmp_path / "cold"
    run(warm_dir, [])
    warm = run(warm_dir, [])
    cold = run(cold_dir, [])
    assert warm.manifest["files"] == cold.manifest["files"]
    assert warm.metrics == cold.metrics


def test_redact_config_change_misses_redact(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run(out, [])
    notes: list[str] = []
    run(out, notes, cfg_with(redact={"surrogates": False}))
    # the no-PII analyzer leaves the text unchanged, so the demacro input hash is the same
    assert cached(notes) == {"clean", "demacro"}


def test_demacro_config_change_only_misses_demacro(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run(out, [])
    reset_outputs(out)
    notes: list[str] = []
    run(out, notes, cfg_with(demacro={"minhash_threshold": 0.5}))
    assert cached(notes) == {"clean", "redact"}


def test_input_change_misses(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run(out, [])
    reset_outputs(out)
    notes: list[str] = []
    run(out, notes, limit=1)
    assert cached(notes) == set()


def test_seed_change_misses_redact(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run(out, [])
    reset_outputs(out)
    notes: list[str] = []
    run(out, notes, cfg_with(split={"dev": 0.3, "eval": 0.3, "seed": 7}))
    assert "redact" not in cached(notes) and "clean" in cached(notes)


def test_analyzer_id_change_misses_redact(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run(out, [])
    notes: list[str] = []
    run(out, notes, analyzer_id="other")
    assert "redact" not in cached(notes) and "clean" in cached(notes)


def test_no_stage_cache_recomputes_and_refreshes(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run(out, [])
    notes: list[str] = []
    run(out, notes, stage_cache=False)
    assert cached(notes) == set()
    again: list[str] = []
    run(out, again)
    assert cached(again) == {"clean", "redact", "demacro"}


def test_injected_analyzer_without_id_is_never_cached(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run(out, [], analyzer_id=None)
    notes: list[str] = []
    run(out, notes, analyzer_id=None)
    assert "redact" not in cached(notes) and "clean" in cached(notes)
    assert not (out / ".stages" / "redact.jsonl").exists()


def test_corrupt_or_tampered_file_is_a_miss(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run(out, [])
    path = out / ".stages" / "redact.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    notes: list[str] = []
    run(out, notes)
    assert "redact" not in cached(notes)
    (out / ".stages" / "clean.meta.json").write_text("{not json")
    notes = []
    run(out, notes)
    assert "clean" not in cached(notes)


def test_no_tmp_files_left_behind(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run(out, [])
    names = sorted(p.name for p in (out / ".stages").iterdir())
    assert all(".tmp" not in n for n in names)
    assert len(names) == 6


def test_stage_files_use_default_output_permissions(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run(out, [])
    stage_mode = (out / ".stages" / "redact.jsonl").stat().st_mode & 0o777
    out_mode = (out / "manifest.json").stat().st_mode & 0o777
    assert stage_mode == out_mode


def test_code_change_changes_the_key() -> None:
    from cx_voice.data import redact

    a = sc.stage_key("in", {"x": 1}, sc.code_version([redact]))
    b = sc.stage_key("in", {"x": 1}, {**sc.code_version([redact]), "files": {"redact": "edit"}})
    c = sc.stage_key("in", {"x": 2}, sc.code_version([redact]))
    d = sc.stage_key("other", {"x": 1}, sc.code_version([redact]))
    assert len({a, b, c, d}) == 4


def test_reports_round_trip() -> None:
    red = RedactReport(seen=3, touched=2, agent_self_name=1)
    red.entities[("abcd", "PERSON")] += 4
    red.sweep[("twitter", "PHONE_NUMBER")] += 1
    back = sc.report_from_json(RedactReport, json.loads(json.dumps(sc.report_to_json(red))))
    assert back == red
    dem = DemacroReport(seen=5, kept=4, dup_clusters=1)
    dem.dropped["x"] += 2
    dem.top_templates = [("hello", 9)]
    assert sc.report_from_json(DemacroReport, json.loads(json.dumps(sc.report_to_json(dem)))) == dem
    cl = CleanReport(seen=2, kept=1)
    cl.dropped["short"] += 1
    assert sc.report_from_json(CleanReport, json.loads(json.dumps(sc.report_to_json(cl)))) == cl
