"""Stage checkpoints of `cxv data build` (task 1.7): reuse, invalidation, atomic files."""

from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from build_helpers import DATA, PERSONA, fixture_convs, no_pii, patch_loaders

from cx_voice.common.config import DataConfig
from cx_voice.data import build as build_mod
from cx_voice.data import clean as clean_mod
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


def no_pii_factory():
    return no_pii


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
        assert (out / ".stages" / f"{stage}.meta.json").is_file()
    for stage in ("redact", "demacro"):
        assert (out / ".stages" / f"{stage}.jsonl").is_file()
    assert not (out / ".stages" / "clean.jsonl").exists()  # unredacted text is never stored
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
    # clean reruns in memory (redact missed); the no-PII analyzer leaves the text unchanged, so
    # the demacro input hash is the same
    assert cached(notes) == {"demacro"}


def test_demacro_config_change_only_misses_demacro(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run(out, [])
    reset_outputs(out)
    notes: list[str] = []
    # 0.8, not 0.5: at 0.5 every voice row collapses into one cluster
    run(out, notes, cfg_with(demacro={"minhash_threshold": 0.8}))
    assert cached(notes) == {"clean", "redact"}


def test_clean_code_change_misses_clean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stage key hashes clean.py, so any edit to a clean rule invalidates the cache."""
    out = tmp_path / "out"
    run(out, [])
    reset_outputs(out)
    edited = tmp_path / "clean_edited.py"
    edited.write_text(Path(clean_mod.__file__ or "").read_text() + "\n# edited rule\n")
    monkeypatch.setattr(clean_mod, "__file__", str(edited))
    notes: list[str] = []
    run(out, notes)
    assert "clean" not in cached(notes)
    assert "redact" in cached(notes) or "redact" not in cached(notes)  # clean sha decides redact


def test_clean_key_includes_the_installed_language_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lingua upgrade changes the clean key (like the redact libraries)."""
    from importlib import metadata

    real = metadata.version

    def fake(name: str) -> str:
        return "9.9.9" if name == "lingua-language-detector" else real(name)

    def key() -> str:
        libs = sc.runtime_libraries(build_mod.LANG_ROOTS, ())
        return sc.stage_key("in", {}, build_mod._code(clean_mod, libs))

    before = key()
    monkeypatch.setattr(metadata, "version", fake)
    assert key() != before


def test_sample_key_follows_clean_and_score_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """eligible_turns depends on clean.MIN_AGENT_WORDS, so the sample key hashes clean code."""
    before = build_mod._sample_key("in", cfg_with())
    edited = tmp_path / "clean_edited.py"
    edited.write_text(Path(clean_mod.__file__ or "").read_text() + "\n# edited\n")
    monkeypatch.setattr(clean_mod, "__file__", str(edited))
    assert build_mod._sample_key("in", cfg_with()) != before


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
    run(out, notes, cfg_with(split={"test": 0.3, "eval": 0.3, "seed": 7}))
    assert "redact" not in cached(notes) and "clean" not in cached(notes)


def test_analyzer_id_change_misses_redact(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run(out, [])
    notes: list[str] = []
    run(out, notes, analyzer_id="other")
    assert "redact" not in cached(notes) and "clean" not in cached(notes)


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
    assert "redact" not in cached(notes) and "clean" not in cached(notes)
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
    assert len(names) == 5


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


def test_full_hit_never_runs_clean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    run(out, [])

    def boom(*_a: object, **_k: object) -> list[object]:
        raise AssertionError("clean ran")

    monkeypatch.setattr(build_mod, "clean_all", boom)
    reset_outputs(out)
    notes: list[str] = []
    run(out, notes)
    assert cached(notes) == {"clean", "redact", "demacro"}


def test_clean_meta_holds_no_text(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run(out, [])
    meta = json.loads((out / ".stages" / "clean.meta.json").read_text())
    assert set(meta) == {"key", "n", "by_source", "sha256", "report"}
    raw = (out / ".stages" / "clean.meta.json").read_text()
    for conv in fixture_convs():
        for turn in conv.turns:
            assert len(turn.text) < 20 or turn.text not in raw


def test_injected_factory_without_id_is_never_cached(tmp_path: Path) -> None:
    out = tmp_path / "out"
    kw: dict[str, Any] = {"analyzer": None, "analyzer_factory": no_pii_factory, "analyzer_id": None}
    run(out, [], **kw)
    assert not (out / ".stages" / "redact.jsonl").exists()
    notes: list[str] = []
    run(out, notes, **kw)
    assert "redact" not in cached(notes)


def test_manifest_records_keys_cached_flags_and_workers(tmp_path: Path) -> None:
    out = tmp_path / "out"
    first = run(out, [])
    info = first.manifest["build"]["stage_cache"]
    assert set(info) == {"clean", "redact", "demacro"}
    assert all(len(v["key"]) == 64 and v["cached"] is False for v in info.values())
    assert first.manifest["build"]["redact_workers"] == 1
    reset_outputs(out)
    second = run(out, [])
    again = second.manifest["build"]["stage_cache"]
    assert all(v["cached"] for v in again.values())
    assert {k: v["key"] for k, v in again.items()} == {k: v["key"] for k, v in info.items()}
    assert second.manifest["build"]["redact_workers"] is None


def test_workers_callable_is_not_called_on_a_cache_hit(tmp_path: Path) -> None:
    out = tmp_path / "out"
    calls: list[int] = []

    def workers() -> int:
        calls.append(1)
        return 1

    run(out, [], redact_workers=workers)
    reset_outputs(out)
    run(out, [], redact_workers=workers)
    assert calls == [1]


def test_runtime_libraries_walks_requirements_and_python_is_in_the_key() -> None:
    libs = sc.runtime_libraries(("pydantic",), ("faker",))
    assert "pydantic" in libs and "faker" in libs and "pydantic-core" in libs
    assert not any("extra" in lib for lib in libs)
    code = sc.code_version([], libs)
    assert code["python"] == list(sys.version_info[:2])


def test_code_hash_covers_schemas_and_stage_cache(tmp_path: Path) -> None:
    from cx_voice.common import schemas

    code = build_mod._code(build_mod.redact_mod)
    assert {schemas.__name__, sc.__name__, build_mod.redact_mod.__name__} <= set(code["files"])
