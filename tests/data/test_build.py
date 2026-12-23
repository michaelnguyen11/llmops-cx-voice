"""Pipeline tests for `cxv data build` (task 1.7): stage order, counts, scoring. Offline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from build_helpers import StubJudge, fixture_convs, make_cfg, no_pii, patch_loaders

from cx_voice.common.config import SourceConfig
from cx_voice.common.schemas import Conversation
from cx_voice.data import build as build_mod
from cx_voice.data.build import STAGES, BuildResult, build_dataset
from cx_voice.data.format import MixError
from cx_voice.data.loaders import base as loaders_base

ENV = {"HF_ORG": "acme", "CXV_JUDGE_MODEL": "claude-judge"}
PERSONA = Path(__file__).resolve().parents[2] / "resources" / "persona.md"


@pytest.fixture(autouse=True)
def _fake_loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_loaders(monkeypatch)


def run(tmp_path: Path, scorer: Any = None, **kw: Any) -> BuildResult:
    return build_dataset(
        make_cfg(),
        tmp_path / "out",
        eval_version=1,
        scorer=scorer,
        analyzer=no_pii,
        persona_path=PERSONA,
        **kw,
    )


def test_stages_run_in_order_with_counts_propagating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    for name, fn in (
        ("clean", "clean_all"),
        ("redact", "redact_all"),
        ("demacro", "demacro_all"),
        ("score", "score_conversations"),
        ("format", "format_dataset"),
    ):
        orig = getattr(build_mod, fn)

        def wrapped(*a: Any, _o: Any = orig, _n: str = name, **k: Any) -> Any:
            order.append(_n)
            return _o(*a, **k)

        monkeypatch.setattr(build_mod, fn, wrapped)
    seen: list[str] = []
    res = run(tmp_path, StubJudge(), on_stage=seen.append)
    assert order == ["clean", "redact", "demacro", "score", "format"]
    assert seen == ["load", "clean", "redact", "demacro", "score", "format", "write"]
    assert [s.stage for s in res.stages] == list(STAGES)
    for prev, cur in zip(res.stages, res.stages[1:], strict=False):
        assert cur.n_in == prev.n_out  # each stage starts from what the last one produced
    assert res.stages[0].n_out == len(fixture_convs())
    assert res.stages[1].n_out <= res.stages[0].n_out
    assert res.manifest["build"]["stages"][0]["by_source"]["abcd"] > 0


def test_reset_drops_at_start(tmp_path: Path) -> None:
    loaders_base.drop("xlam", "stale_from_earlier_build")
    res = run(tmp_path, StubJudge())
    assert not any("stale_from_earlier_build" in k for k in res.drops)


def test_load_drops_are_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    convs = fixture_convs()

    def counting_load(name: str, src: SourceConfig, limit: int | None = None) -> list[Conversation]:
        loaders_base.drop(name, "bad_json")
        return [c for c in convs if c.source == name]

    monkeypatch.setattr(build_mod, "load_source", counting_load)
    res = run(tmp_path, StubJudge())
    assert res.drops["load.xlam.bad_json"] == 1
    assert res.metrics["load.drop.xlam.bad_json"] == 1


def test_counts_in_manifest_and_metrics(tmp_path: Path) -> None:
    res = run(tmp_path, StubJudge())
    build = res.manifest["build"]
    assert build["drops"] == res.drops and build["limit"] is None
    assert res.metrics["stage.load.out"] == len(fixture_convs())
    for key in ("clean.seen", "redact.seen", "demacro.seen", "format.seen", "score.scored"):
        assert key in res.metrics


def test_probe_exclusion_reaches_build_drops_and_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cx_voice.data import format as format_mod

    plain = run(tmp_path / "a")
    # test-split voice conversations of the fixture (train rows must remain for the OPSD mix)
    listed = {"abcd:3005", "abcd:3006", "ubuntu:test-0", "ubuntu:test-1"}
    voice = [c for c in fixture_convs() if c.conversation_id in listed]
    ids = frozenset(listed)
    monkeypatch.setattr(format_mod, "probe_excluded_ids", lambda path=None: ids)
    res = run(tmp_path / "b")
    assert 0 < res.metrics["format.probe_listed_seen"] <= len(voice)  # clean may drop some
    assert plain.metrics["format.probe_listed_seen"] == 0
    excluded = res.metrics["format.skipped.probe_excluded_conversations"]
    assert excluded == res.drops["format.skipped.probe_excluded_conversations"] > 0
    assert res.drops["format.skipped.probe_excluded"] > 0
    assert "format.skipped.probe_excluded" not in plain.drops


def test_without_scores_keeps_all_targets_and_is_marked(tmp_path: Path) -> None:
    scored = run(tmp_path / "a", StubJudge())
    unscored = run(tmp_path / "b")
    assert unscored.scored is False and unscored.manifest["build"]["scored"] is False
    assert unscored.manifest["build"]["score_model"] is None
    assert unscored.stages[4].stage == "score_skipped"
    assert "score.scored" not in unscored.metrics
    rows = unscored.dataset.sft_train + unscored.dataset.sft_test
    assert rows and all(r.score is None for r in rows)
    assert len(rows) >= len(scored.dataset.sft_train + scored.dataset.sft_test)
    assert scored.scored and scored.manifest["build"]["score_model"] == "claude-test"
    assert all(r.score == 0.9 for r in scored.dataset.sft_train)


def test_limit_is_recorded(tmp_path: Path) -> None:
    res = run(tmp_path, limit=1)
    assert res.manifest["build"]["limit"] == 1
    assert max(res.stages[0].by_source.values()) == 1


# --- OPD mix guard: strict for full builds, a warning for samples ----------------------------


def _drop_sources(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    real = build_mod.load_source

    def load(src_name: str, src: SourceConfig, limit: int | None = None) -> list[Conversation]:
        return [] if src_name in names else real(src_name, src, limit)

    monkeypatch.setattr(build_mod, "load_source", load)


class ExplodingJudge:
    def run(self, *a: Any, **k: Any) -> Any:
        raise AssertionError("the judge must not be called")


def test_sample_build_with_an_empty_opd_source_warns_and_records_it(tmp_path: Path) -> None:
    notes: list[str] = []
    res = run(tmp_path, limit=1, on_note=notes.append)
    assert res.manifest["mix"]["empty_sources"] == ["voice"]
    assert any(n.startswith("WARNING: opsd mix") and "raise --limit" in n for n in notes)


def test_full_build_with_an_empty_opd_source_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _drop_sources(monkeypatch, "abcd", "twitter", "ubuntu")
    with pytest.raises(MixError, match=r"\['voice'\]"):
        run(tmp_path)


def test_missing_base_source_fails_before_the_judge_is_called(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _drop_sources(monkeypatch, "xlam")
    with pytest.raises(MixError, match=r"base source\(s\) \['xlam'\]"):
        run(tmp_path, ExplodingJudge())


def test_missing_base_source_in_a_sample_build_only_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _drop_sources(monkeypatch, "xlam")
    notes: list[str] = []
    run(tmp_path, limit=5, on_note=notes.append)
    assert any("WARNING: base source(s) ['xlam']" in n for n in notes)


def test_base_source_with_weight_zero_is_skipped_by_the_early_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _drop_sources(monkeypatch, "xlam")
    cfg = make_cfg()
    cfg.sources["xlam"].weight = 0.0
    with pytest.raises(MixError, match="opsd mix") as exc:  # format still refuses, not the check
        build_dataset(
            cfg,
            tmp_path / "o",
            eval_version=1,
            scorer=StubJudge(),
            analyzer=no_pii,
            persona_path=PERSONA,
        )
    assert "base source(s)" not in str(exc.value)


def _context_yaml(tmp_path: Path, names: list[str]) -> Path:
    entries = "".join(f"  {n}:\n    brand: Acme\n    channel: web chat\n" for n in names)
    path = tmp_path / "context.yaml"
    path.write_text(f"serving:\n  brand: Acme\n  channel: web chat\nsources:\n{entries}")
    return path


def test_unknown_context_source_warns_once_per_name(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    ctx = _context_yaml(tmp_path, ["abcd", "twiter", "multidoc2dial"])
    with caplog.at_level("WARNING", logger="cx_voice.data.build"):
        unknown = build_mod.unknown_context_sources(make_cfg(), ctx)
    assert unknown == ["multidoc2dial", "twiter"]
    msgs = [r.getMessage() for r in caplog.records if "source_context" in r.getMessage()]
    assert len(msgs) == 2 and "'twiter'" in msgs[1]


def test_shipped_context_extras_are_only_the_removed_sources() -> None:
    """The context keeps the removed sources for published rows; any other extra is a typo."""
    from cx_voice.common.config import load_data_config

    root = Path(__file__).resolve().parents[2]
    for name in ("b2b-support", "b2b-grounded"):
        cfg = load_data_config(root / f"configs/data/{name}.yaml", env=ENV)
        assert build_mod.unknown_context_sources(cfg) == ["abcd", "twitter", "ubuntu"], name


def test_build_records_unknown_sources_and_leaves_rows_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = run(tmp_path / "a")
    ctx = _context_yaml(tmp_path, ["abcd", "twiter"])
    real = build_mod.unknown_context_sources
    monkeypatch.setattr(build_mod, "unknown_context_sources", lambda cfg: real(cfg, ctx))
    other = run(tmp_path / "b")
    assert other.unknown_context_sources == ["twiter"]
    a = (tmp_path / "a/out/sft/train.jsonl").read_bytes()
    assert a == (tmp_path / "b/out/sft/train.jsonl").read_bytes()
    assert base.manifest["student_system_sha256"] == other.manifest["student_system_sha256"]


def test_retrieve_key_hashes_split_code_not_format_or_build() -> None:
    """``grounded._code`` hashes the small ``splits`` module, not format.py or build.py."""
    from cx_voice.data import format as format_mod
    from cx_voice.data import grounded as g
    from cx_voice.data import splits as splits_mod

    files = g._code()["files"]
    assert splits_mod.__name__ in files
    assert format_mod.__name__ not in files
    assert build_mod.__name__ not in files


def test_split_of_unchanged_and_reexported() -> None:
    """Moving the split code must not move any conversation (pinned over a fixed id set)."""
    import hashlib

    from cx_voice.common.config import SplitConfig
    from cx_voice.common.schemas import Conversation
    from cx_voice.data import format as format_mod
    from cx_voice.data import splits as splits_mod

    assert format_mod.split_of is splits_mod.split_of
    assert format_mod.split_key is splits_mod.split_key
    cfg = SplitConfig(seed=7, eval=0.2, test=0.2)
    out = []
    for i in range(200):
        conv = Conversation.model_construct(
            conversation_id=f"x:{i}", source="x", meta={"dialogue_key": i // 3} if i % 2 else {}
        )
        out.append(format_mod.split_of(conv, cfg))
    assert hashlib.sha256(",".join(out).encode()).hexdigest() == (
        "bc1ac740d624bac88b11920fa9eb2e0bdce4b90e1bd8a24d4fc5fdccc4065f80"
    )
