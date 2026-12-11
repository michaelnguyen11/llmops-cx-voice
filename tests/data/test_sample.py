"""Scoring-budget sample (task 1.7, FR-D5; ADR-017). Offline, CPU only."""

from __future__ import annotations

import json
import os
import random
import shutil
import string
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from build_helpers import DATA, PERSONA, StubJudge, fixture_convs, no_pii

from cx_voice.common.config import DataConfig, SourceConfig
from cx_voice.common.judge import JudgeItem, Verdict
from cx_voice.common.schemas import Conversation, Turn
from cx_voice.data import build as build_mod
from cx_voice.data import clean as clean_mod
from cx_voice.data import cli_ops
from cx_voice.data import publish as pub
from cx_voice.data import score as score_mod
from cx_voice.data.build import STAGES, BuildResult, build_dataset
from cx_voice.data.format import SFT_TEST, SFT_TRAIN, data_config_hash, split_key
from cx_voice.data.sample import (
    BudgetError,
    SampleReport,
    allocate,
    sample_for_scoring,
    score_pass_rates,
)
from cx_voice.data.score import custom_id_for, eligible_turns

LICENSES = {"abcd": "MIT", "twitter": "CC-BY-NC-SA-4.0", "ubuntu": "unknown"}


@pytest.fixture(autouse=True)
def _english(monkeypatch: pytest.MonkeyPatch) -> None:
    """The synthetic corpus is random letters, not a language: skip the language rule."""
    monkeypatch.setattr(clean_mod, "is_english", lambda *_a, **_k: True)


def _words(rng: random.Random, n: int = 7) -> str:
    """Unique-ish lowercase words: no digits (de-macro maps them to 0), no near-duplicates."""
    return " ".join("".join(rng.choices(string.ascii_lowercase, k=7)) for _ in range(n))


def conv(source: str, i: int, agent_turns: int, *, dialogue: str | None = None) -> Conversation:
    rng = random.Random(f"{source}:{i}")
    turns: list[Turn] = []
    for _ in range(agent_turns):
        turns.append(Turn(role="customer", text=_words(rng).capitalize() + "?"))
        turns.append(Turn(role="agent", text=_words(rng).capitalize() + "."))
    return Conversation(
        conversation_id=f"{source}:{i}",
        source=source,  # type: ignore[arg-type]
        license=LICENSES[source],
        turns=turns,
        language="en",
        meta={"dialogue_key": dialogue} if dialogue is not None else None,
    )


def corpus() -> list[Conversation]:
    """abcd: 6 conversations; twitter and ubuntu: 60 each, 2-5 agent turns."""
    out = [conv("abcd", i, 2 + i % 3) for i in range(6)]
    for source in ("twitter", "ubuntu"):
        out += [conv(source, i, 2 + i % 4) for i in range(60)]
    return out


def cfg_with(max_turns: int | None, *, seed: int = 42, **sample: bool) -> DataConfig:
    data: dict[str, Any] = json.loads(json.dumps(DATA))
    data["sources"]["twitter"]["weight"] = 0.5
    data["sources"]["ubuntu"]["weight"] = 0.2
    for name, flag in sample.items():
        data["sources"][name]["sample"] = flag
    data["score"]["max_turns"] = max_turns
    data["split"]["seed"] = seed
    return DataConfig.model_validate(data)


def budget_cfg(max_turns: int = 120, seed: int = 42) -> DataConfig:
    return cfg_with(max_turns, seed=seed, twitter=True, ubuntu=True)


def turns_of(convs: list[Conversation]) -> int:
    """Agent turns the scorer is sent: voice sources only."""
    return sum(len(eligible_turns(c)[0]) for c in convs if c.source in LICENSES)


def ids(convs: list[Conversation]) -> set[str]:
    return {c.conversation_id for c in convs}


# --- allocation ------------------------------------------------------------------------------


def test_allocate_by_weight_with_water_filling() -> None:
    assert allocate({"a": 1000, "b": 1000}, {"a": 0.5, "b": 0.2}, 70) == {"a": 50, "b": 20}
    # b has fewer turns than its share: it is taken whole and a gets the rest
    assert allocate({"a": 1000, "b": 5}, {"a": 0.5, "b": 0.2}, 70) == {"a": 65, "b": 5}
    # everything fits: everyone whole
    assert allocate({"a": 3, "b": 4}, {"a": 1.0, "b": 1.0}, 100) == {"a": 3, "b": 4}
    assert allocate({"a": 10, "b": 10}, {"a": 0.0, "b": 1.0}, 8) == {"a": 0, "b": 8}
    assert allocate({"a": 10}, {"a": 1.0}, 0) == {"a": 0}


def test_allocate_never_exceeds_and_ignores_order() -> None:
    turns = {"x": 97, "y": 13, "z": 51}
    weights = {"x": 0.3, "y": 0.9, "z": 0.45}
    for budget in range(0, 200, 7):
        a = allocate(turns, weights, budget)
        b = allocate(dict(reversed(turns.items())), dict(reversed(weights.items())), budget)
        assert a == b
        assert sum(a.values()) <= budget
        assert all(a[k] <= turns[k] for k in turns)


# --- sample_for_scoring ----------------------------------------------------------------------


def test_budget_is_respected_within_one_conversation() -> None:
    convs = corpus()
    for budget in (40, 80, 120, 200):
        rep = SampleReport()
        out = sample_for_scoring(convs, budget_cfg(budget), rep)
        assert turns_of(out) == rep.turns_to_score <= budget
        for name in ("twitter", "ubuntu"):
            s = rep.by_source[name]
            assert s.turns_quota is not None and s.turns_to_score <= s.turns_quota
            biggest = max(turns_of([c]) for c in convs if c.source == name)
            assert s.turns_quota - s.turns_to_score < biggest  # under by less than one conversation


def test_abcd_is_kept_whole_and_other_roles_pass_through() -> None:
    convs = corpus() + fixture_convs()
    out = sample_for_scoring(convs, budget_cfg(60), SampleReport())
    for source in ("abcd", "xlam", "bitext"):
        assert ids([c for c in out if c.source == source]) == ids(
            [c for c in convs if c.source == source]
        )
    assert [c.conversation_id for c in out] == [c.conversation_id for c in convs if c in out]


def test_deterministic_across_runs_and_input_and_source_order() -> None:
    convs = corpus()
    first = ids(sample_for_scoring(convs, budget_cfg(), SampleReport()))
    assert first == ids(sample_for_scoring(convs, budget_cfg(), SampleReport()))
    shuffled = list(convs)
    random.Random(7).shuffle(shuffled)
    data: dict[str, Any] = budget_cfg().model_dump(mode="json")
    data["sources"] = dict(reversed(list(data["sources"].items())))
    reordered = DataConfig.model_validate(data)
    assert list(reordered.sources) != list(budget_cfg().sources)
    assert ids(sample_for_scoring(shuffled, reordered, SampleReport())) == first


def test_different_seed_gives_a_different_sample() -> None:
    convs = corpus()
    a = ids(sample_for_scoring(convs, budget_cfg(seed=42), SampleReport()))
    b = ids(sample_for_scoring(convs, budget_cfg(seed=43), SampleReport()))
    assert a != b


def test_larger_budget_gives_a_superset() -> None:
    convs = corpus()
    small = ids(sample_for_scoring(convs, budget_cfg(60), SampleReport()))
    large = ids(sample_for_scoring(convs, budget_cfg(150), SampleReport()))
    assert small < large


def test_no_budget_returns_the_input_unchanged() -> None:
    convs = corpus()
    rep = SampleReport()
    assert sample_for_scoring(convs, cfg_with(None), rep) == convs
    assert rep.by_source == {}


def test_budget_without_sampled_sources_is_a_ceiling() -> None:
    convs = corpus()
    total = turns_of(convs)
    assert sample_for_scoring(convs, cfg_with(total), SampleReport()) == convs
    with pytest.raises(BudgetError, match="kept whole need"):
        sample_for_scoring(convs, cfg_with(total - 1), SampleReport())


def test_whole_sources_over_budget_fail_loudly() -> None:
    convs = corpus()
    abcd = turns_of([c for c in convs if c.source == "abcd"])
    with pytest.raises(BudgetError, match=f"abcd {abcd}"):
        sample_for_scoring(convs, budget_cfg(abcd - 1), SampleReport())
    rep = SampleReport()  # exactly the whole sources: the sampled ones get nothing
    out = sample_for_scoring(convs, budget_cfg(abcd), rep)
    assert {c.source for c in out} == {"abcd"} and rep.turns_to_score == abcd


def test_dialogue_windows_are_sampled_together() -> None:
    convs = corpus()
    group = [conv("twitter", 1000 + i, 2, dialogue="d1") for i in range(3)]
    keys = {split_key(c) for c in group}
    assert len(keys) == 1
    for budget in range(20, 200, 10):
        out = ids(sample_for_scoring(convs + group, budget_cfg(budget), SampleReport()))
        kept = ids(group) & out
        assert kept in (set(), ids(group))


def test_report_counts() -> None:
    convs = corpus()
    rep = SampleReport()
    out = sample_for_scoring(convs, budget_cfg(100), rep)
    d = rep.as_dict()
    assert d["max_turns"] == 100 and d["seed"] == 42
    abcd = d["by_source"]["abcd"]
    assert abcd["mode"] == "whole" and abcd["turns_quota"] is None
    assert abcd["conversations_available"] == abcd["conversations_sampled"] == 6
    assert d["whole_turns"] == abcd["turns_eligible"] == abcd["turns_to_score"]
    for name in ("twitter", "ubuntu"):
        s = d["by_source"][name]
        mine = [c for c in out if c.source == name]
        assert s["mode"] == "sampled" and s["conversations_available"] == 60
        assert s["conversations_sampled"] == len(mine)
        assert s["turns_to_score"] == turns_of(mine)
        assert s["turns_eligible"] == turns_of([c for c in convs if c.source == name])
    # weights 0.5 : 0.2 over the remainder
    rest = 100 - d["whole_turns"]
    assert d["by_source"]["twitter"]["turns_quota"] == rest * 5 // 7
    assert d["by_source"]["ubuntu"]["turns_quota"] == rest * 2 // 7
    m = rep.as_metrics()
    assert m["sample.turns_to_score"] == d["turns_to_score"]
    assert m["sample.twitter.turns_quota"] == d["by_source"]["twitter"]["turns_quota"]
    assert "sample.abcd.turns_quota" not in m


# --- score store name ------------------------------------------------------------------------


def _with(cfg: DataConfig, **patch: Any) -> DataConfig:
    """``cfg`` with ``a__b__c=value`` paths set, re-validated."""
    data: dict[str, Any] = cfg.model_dump(mode="json")
    for path, value in patch.items():
        *parents, leaf = path.split("__")
        node = data
        for key in parents:
            node = node[key]
        node[leaf] = value
    return DataConfig.model_validate(data)


def test_store_name_is_the_judge_identity_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = budget_cfg(120)
    name = cli_ops.score_run_name(cfg)
    assert name == "judge-" + score_mod.build_spec(cfg.score).digest()
    same = [
        _with(cfg, sources__twitter__weight=0.9),
        _with(cfg, split__seed=7),
        _with(cfg, split__eval=0.2),
        _with(cfg, score__max_turns=75_000),
        _with(cfg, sources__ubuntu__sample=False),
        cfg_with(None),
        _with(cfg, clean__min_agent_turns=3, clean__drop_promo=False),
        _with(cfg, demacro__minhash_threshold=0.9),
        _with(cfg, redact__surrogates=False),
        _with(cfg, score__min_score=0.1),  # filters after the verdict, never changes it
        _with(cfg, output_repo="other/repo"),
        cli_ops.with_backend(cfg, "claude_cli"),  # a run can switch backend
    ]
    for other in same:
        assert cli_ops.score_run_name(other) == name
    # the dataset config hash (lineage) still sees those changes
    assert len({data_config_hash(c) for c in same}) == len(same)
    assert cli_ops.score_run_name(_with(cfg, score__judge__model="other-model")) != name
    rubric = tmp_path / "rubric.md"
    rubric.write_text(score_mod.load_rubric() + "\nOne more rule.\n", encoding="utf-8")
    monkeypatch.setattr(score_mod, "RUBRIC_PATH", rubric)
    assert cli_ops.score_run_name(cfg) != name


def _legacy_store(root: Path, cfg: DataConfig, digest: str) -> Path:
    old = root / cli_ops.legacy_score_run_name(cfg)
    old.mkdir(parents=True)
    (old / "meta.json").write_text(json.dumps({"spec_digest": digest}), encoding="utf-8")
    (old / "verdicts.jsonl").write_text('{"id": "t1"}\n', encoding="utf-8")
    return old


def test_legacy_store_is_copied_once(tmp_path: Path) -> None:
    cfg = budget_cfg(120)
    old = _legacy_store(tmp_path, cfg, score_mod.build_spec(cfg.score).digest())
    logs: list[str] = []
    assert cli_ops.migrate_score_store(tmp_path, cfg, logs.append)
    new = tmp_path / cli_ops.score_run_name(cfg)
    assert (new / "verdicts.jsonl").read_text() == '{"id": "t1"}\n'
    assert old.is_dir()  # copied, not moved
    assert logs == [f"judge store: copied legacy {old.name} to {new.name} (verdicts reused)"]
    (new / "verdicts.jsonl").write_text("newer\n", encoding="utf-8")
    assert not cli_ops.migrate_score_store(tmp_path, cfg, logs.append)  # once only
    assert (new / "verdicts.jsonl").read_text() == "newer\n"
    assert len(logs) == 1


def test_legacy_store_of_another_judge_is_not_reused(tmp_path: Path) -> None:
    cfg = budget_cfg(120)
    _legacy_store(tmp_path, cfg, "0000000000000000")
    logs: list[str] = []
    assert not cli_ops.migrate_score_store(tmp_path, cfg, logs.append)
    assert not (tmp_path / cli_ops.score_run_name(cfg)).exists()
    assert len(logs) == 1 and "not reused" in logs[0]
    assert not cli_ops.migrate_score_store(tmp_path / "missing", cfg)


def test_interrupted_migration_leaves_no_store_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = budget_cfg(120)
    _legacy_store(tmp_path, cfg, score_mod.build_spec(cfg.score).digest())
    new = tmp_path / cli_ops.score_run_name(cfg)
    real_copytree = shutil.copytree

    def torn_copy(src: Path, dst: Path, **kw: Any) -> Any:
        Path(dst).mkdir()
        (Path(dst) / "verdicts.jsonl").write_text('{"id": "t', encoding="utf-8")  # half a line
        raise KeyboardInterrupt  # Ctrl-C (or a kill) during the copy

    monkeypatch.setattr(cli_ops.shutil, "copytree", torn_copy)
    with pytest.raises(KeyboardInterrupt):
        cli_ops.migrate_score_store(tmp_path, cfg)
    assert not new.exists()  # no torn store under the real name
    assert not list(tmp_path.glob(f"{new.name}.tmp-*"))  # temp copy removed
    # a SIGKILL cannot clean up: a stale temp dir of this pid is replaced, never used
    stale = new.with_name(f"{new.name}.tmp-{os.getpid()}")
    stale.mkdir()
    (stale / "verdicts.jsonl").write_text("torn", encoding="utf-8")
    monkeypatch.setattr(cli_ops.shutil, "copytree", real_copytree)
    assert cli_ops.migrate_score_store(tmp_path, cfg)
    assert (new / "verdicts.jsonl").read_text() == '{"id": "t1"}\n'
    assert not stale.exists()


def test_migration_uses_a_store_that_appeared_during_the_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = budget_cfg(120)
    _legacy_store(tmp_path, cfg, score_mod.build_spec(cfg.score).digest())
    new = tmp_path / cli_ops.score_run_name(cfg)
    real_copytree = shutil.copytree

    def racing_copy(src: Path, dst: Path, **kw: Any) -> Any:
        out = real_copytree(src, dst, **kw)
        new.mkdir()  # another build finished its migration and started writing
        (new / "verdicts.jsonl").write_text("theirs\n", encoding="utf-8")
        return out

    monkeypatch.setattr(cli_ops.shutil, "copytree", racing_copy)
    logs: list[str] = []
    assert not cli_ops.migrate_score_store(tmp_path, cfg, logs.append)
    assert (new / "verdicts.jsonl").read_text() == "theirs\n"  # the existing store is kept
    assert not list(tmp_path.glob(f"{new.name}.tmp-*"))  # the temp copy is deleted
    assert logs == [f"judge store: {new.name} appeared during the copy; using the existing store"]


def test_legacy_name_ignores_backend_and_budget_keys() -> None:
    """The pilot store (``f21d819be0bf``) was named this way; the migration must recompute it."""
    plain = cfg_with(None)
    legacy = cli_ops.legacy_score_run_name(plain)
    assert legacy == cli_ops.legacy_score_run_name(budget_cfg(120))  # only budget keys differ
    assert legacy == cli_ops.legacy_score_run_name(cli_ops.with_backend(plain, "claude_cli"))
    assert legacy != cli_ops.score_run_name(plain)


# --- the build -------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _synthetic_loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    convs = corpus() + [c for c in fixture_convs() if c.source in ("xlam", "bitext")]

    def fake_load(name: str, src: SourceConfig, limit: int | None = None) -> list[Conversation]:
        rows = [c for c in convs if c.source == name]
        return rows if limit is None else rows[:limit]

    monkeypatch.setattr(build_mod, "load_source", fake_load)


def build(cfg: DataConfig, out: Path, scorer: Any = None, eval_version: int = 1) -> BuildResult:
    return build_dataset(
        cfg,
        out,
        eval_version=eval_version,
        scorer=scorer,
        analyzer=no_pii,
        analyzer_id="no-pii",  # named, so the redact stage is cached too
        persona_path=PERSONA,
    )


def _output_conversations(res: BuildResult) -> set[str]:
    """Conversation ids behind every row of every output file."""
    ds = res.dataset
    rows: list[Any] = [*ds.sft_train, *ds.sft_test, *ds.opsd_voice, *ds.opsd_base, *ds.eval_items]
    return {r.id.split("#", 1)[0] for r in rows}


def test_unsampled_conversations_reach_no_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[Conversation]] = []
    orig = build_mod.score_conversations

    def spy(convs: Any, *a: Any, **k: Any) -> Any:
        seen.append(list(convs))
        return orig(convs, *a, **k)

    monkeypatch.setattr(build_mod, "score_conversations", spy)
    res = build(budget_cfg(80), tmp_path / "out", StubJudge())
    kept = ids(seen[0])
    dropped = {f"{s}:{i}" for s in ("twitter", "ubuntu") for i in range(60)} - kept
    assert dropped and kept
    out = _output_conversations(res)
    assert out and not (out & dropped)
    assert {c for c in out if c.startswith(("twitter:", "ubuntu:"))} <= kept
    # eval is drawn from the sample like sft and opsd
    assert any(i.id.startswith(("twitter:", "ubuntu:")) for i in res.dataset.eval_items)
    assert turns_of(seen[0]) <= 80


def test_manifest_stage_and_metrics(tmp_path: Path) -> None:
    res = build(budget_cfg(80), tmp_path / "out", StubJudge())
    names = [s.stage for s in res.stages]
    assert names == ["load", "clean", "redact", "demacro", "sample", "score", "format"]
    for prev, cur in zip(res.stages, res.stages[1:], strict=False):
        assert cur.n_in == prev.n_out
    sample = res.manifest["build"]["sample"]
    assert sample["max_turns"] == 80 and sample["turns_to_score"] <= 80
    assert sample["by_source"]["abcd"]["mode"] == "whole"
    on_disk = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert on_disk["build"]["sample"] == sample
    assert res.metrics["sample.turns_to_score"] == sample["turns_to_score"]
    assert res.metrics["score.eligible_turns"] == sample["turns_to_score"]  # what was sent
    assert res.stage_info["sample"]["cached"] is False
    stage = res.stages[names.index("sample")]
    assert stage.by_source["abcd"] == 6
    assert stage.by_source["twitter"] == sample["by_source"]["twitter"]["conversations_sampled"]


def test_no_budget_build_is_unchanged(tmp_path: Path) -> None:
    plain = build(cfg_with(None), tmp_path / "plain", StubJudge())
    assert [s.stage for s in plain.stages] == list(STAGES)
    assert "sample" not in plain.manifest["build"] and "sample" not in plain.stage_info
    assert not any(k.startswith("sample.") for k in plain.metrics)
    # a budget that covers everything keeps everything: the same files
    everything = budget_cfg(10_000)
    full = build(everything, tmp_path / "full", StubJudge())
    kept = full.manifest["build"]["sample"]["by_source"]
    assert all(s["conversations_sampled"] == s["conversations_available"] for s in kept.values())
    files = (SFT_TRAIN, SFT_TEST, "opsd/voice.jsonl", "opsd/base.jsonl", "eval/eval-v1.jsonl")
    for name in files:
        a = (tmp_path / "plain" / name).read_bytes()
        assert a == (tmp_path / "full" / name).read_bytes(), name


def test_cap_change_reruns_the_sample_not_the_cached_stages(tmp_path: Path) -> None:
    out = tmp_path / "out"
    first = build(budget_cfg(80), out)
    second = build(budget_cfg(60), out, eval_version=2)  # a new sample changes eval: new E
    for name in ("clean", "redact", "demacro"):
        assert first.stage_info[name]["key"] == second.stage_info[name]["key"]
        assert second.stage_info[name]["cached"] is True
    assert first.stage_info["sample"]["key"] != second.stage_info["sample"]["key"]
    a = first.manifest["build"]["sample"]["turns_to_score"]
    b = second.manifest["build"]["sample"]["turns_to_score"]
    assert b <= 60 < 80 and a != b
    # weights and the sampled-source set are part of the key too
    reweighted = budget_cfg(80)
    reweighted.sources["ubuntu"] = reweighted.sources["ubuntu"].model_copy(update={"weight": 0.9})
    third = build(reweighted, out, eval_version=3)
    assert third.stage_info["sample"]["key"] != first.stage_info["sample"]["key"]


def test_whole_sources_over_budget_stop_the_build(tmp_path: Path) -> None:
    with pytest.raises(BudgetError):
        build(budget_cfg(5), tmp_path / "out")


def test_sampled_source_counts_by_split_follow_the_sample(tmp_path: Path) -> None:
    res = build(budget_cfg(80), tmp_path / "out")
    by_split = res.manifest["conversations"]["by_split_source"]
    total: Counter[str] = Counter()
    for per_source in by_split.values():
        total.update(per_source)
    sample = res.manifest["build"]["sample"]["by_source"]
    for name in ("abcd", "twitter", "ubuntu"):
        assert total[name] == sample[name]["conversations_sampled"]


# --- pass rate per source --------------------------------------------------------------------


def _scored(source: str, i: int, scores: dict[str, float], hard: list[int]) -> Conversation:
    c = conv(source, i, 4)  # agent turns at 1, 3, 5, 7
    return c.model_copy(update={"meta": {"turn_scores": scores, "hard_flag_turns": hard}})


def test_pass_rate_counts_scored_and_passed_turns() -> None:
    convs = [
        # 3 scored (one hard-flagged, never a pass even at 0.95), 1 passes at min_score 0.6
        _scored("abcd", 0, {"1": 0.9, "3": 0.5}, [5]),
        _scored("abcd", 1, {"1": 0.6, "7": 0.59}, []),  # 0.6 passes, 0.59 does not
        _scored("twitter", 0, {"1": 0.1}, []),
        conv("ubuntu", 0, 3),  # not scored (no score meta)
    ] + fixture_convs()  # xlam/bitext never count
    rep = score_pass_rates(convs, budget_cfg(75))
    d = rep.as_dict()
    assert d["min_score"] == 0.6 and d["budget_turns"] == 75
    assert d["by_source"]["abcd"] == {"turns_scored": 5, "turns_passed": 2, "pass_rate": 0.4}
    assert d["by_source"]["twitter"] == {"turns_scored": 1, "turns_passed": 0, "pass_rate": 0.0}
    assert d["by_source"]["ubuntu"] == {"turns_scored": 0, "turns_passed": 0, "pass_rate": None}
    assert set(d["by_source"]) == {"abcd", "twitter", "ubuntu"}
    assert (d["turns_scored"], d["turns_passed"], d["pass_rate"]) == (6, 2, 0.3333)
    m = rep.as_metrics()
    assert m["score.budget_turns"] == 75
    assert m["score.pass_rate.abcd"] == pytest.approx(0.4)
    assert m["score.pass_rate.twitter"] == 0.0
    assert "score.pass_rate.ubuntu" not in m  # 0/0 is not a rate
    assert m["score.turns_scored.ubuntu"] == 0
    assert m["score.pass_rate"] == pytest.approx(2 / 6)
    assert "score.budget_turns" not in score_pass_rates(convs, cfg_with(None)).as_metrics()


class SourceJudge:
    """abcd scores 0.8, twitter 0.3, ubuntu 0.9 with its first turn flagged claims_human and
    its second one failing (no verdict payload)."""

    def __init__(self) -> None:
        self.source: dict[str, str] = {}
        for c in corpus():
            for t in eligible_turns(c)[0]:
                self.source[custom_id_for(c.conversation_id, t)] = c.source
        self.sent: Counter[str] = Counter()

    def run(self, items: Any, *, mode: str = "batch") -> dict[str, Verdict]:
        out: dict[str, Verdict] = {}
        for it in items:
            assert isinstance(it, JudgeItem)
            src = self.source[it.custom_id]
            self.sent[src] += 1
            payload: dict[str, Any] | None = {
                "score": {"abcd": 0.8, "twitter": 0.3, "ubuntu": 0.9}[src],
                "reasons": "r",
                "flags": [],
            }
            if src == "ubuntu" and self.sent[src] == 1:
                payload = {**(payload or {}), "flags": ["claims_human"]}
            elif src == "ubuntu" and self.sent[src] == 2:
                payload = None
            out[it.custom_id] = Verdict(it.custom_id, payload, None if payload else "api_error")
        return out


def test_build_records_pass_rate_in_manifest_and_metrics(tmp_path: Path) -> None:
    judge = SourceJudge()
    res = build(budget_cfg(80), tmp_path / "out", judge)
    sp = res.manifest["build"]["score_pass"]
    sample = res.manifest["build"]["sample"]["by_source"]
    assert sp["budget_turns"] == 80 and sp["min_score"] == 0.6
    for name in ("abcd", "twitter"):
        assert sp["by_source"][name]["turns_scored"] == sample[name]["turns_to_score"]
        assert judge.sent[name] == sample[name]["turns_to_score"]
    assert sp["by_source"]["abcd"]["pass_rate"] == 1.0
    assert sp["by_source"]["twitter"]["pass_rate"] == 0.0
    ub = sp["by_source"]["ubuntu"]
    n = sample["ubuntu"]["turns_to_score"]
    assert n >= 2
    assert ub["turns_scored"] == n - 1  # the failed call is not scored
    assert ub["turns_passed"] == n - 2  # the hard-flagged one is scored but never passes
    assert res.metrics["score.pass_rate.twitter"] == 0.0
    assert res.metrics["score.pass_rate.ubuntu"] == pytest.approx((n - 2) / (n - 1))
    assert res.metrics["score.budget_turns"] == 80
    on_disk = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert on_disk["build"]["score_pass"] == sp
    # no twitter row survives the filter: the set is what passes, never topped up
    assert not any(r.source == "twitter" for r in res.dataset.sft_train + res.dataset.sft_test)


def test_unscored_build_has_no_pass_rate(tmp_path: Path) -> None:
    res = build(budget_cfg(80), tmp_path / "out")
    assert "score_pass" not in res.manifest["build"]
    assert not any(k.startswith(("score.pass_rate", "score.budget_turns")) for k in res.metrics)


def test_card_shows_budget_and_pass_rate(tmp_path: Path) -> None:
    cfg = budget_cfg(80)
    res = build(cfg, tmp_path / "out", SourceJudge())
    card = pub.render_card(cfg, res, "v1", git_commit="abc", git_dirty=False)
    sample = res.manifest["build"]["sample"]
    sp = res.manifest["build"]["score_pass"]
    assert "at most 80 agent turns sent to the judge" in card
    assert f"{sample['turns_to_score']} were selected" in card
    assert "Kept whole: abcd. Sampled by whole conversation: twitter, ubuntu." in card
    assert "not topped up" in card
    assert "| Source | Budget | Turns to score | Scored | Passed (>= 0.6) | Pass rate |" in card
    a = sp["by_source"]["abcd"]
    assert (
        f"| abcd | whole | {sample['by_source']['abcd']['turns_to_score']} | "
        f"{a['turns_scored']} | {a['turns_passed']} | 100.0% |"
    ) in card
    t = sp["by_source"]["twitter"]
    assert f"| twitter | sampled | {sample['by_source']['twitter']['turns_to_score']} | " in card
    assert f"| {t['turns_scored']} | 0 | 0.0% |" in card
    assert "| **all** |" in card and "Pass rate = turns scored >= `min_score`" in card
    # the section sits under Scoring, before Files
    assert card.index("## Scoring") < card.index("Scoring budget") < card.index("## Files")


def test_card_without_budget_or_scores_has_no_budget_section(tmp_path: Path) -> None:
    cfg = cfg_with(None)
    unscored = build(cfg, tmp_path / "a")
    card = pub.render_card(cfg, unscored, "v1", git_commit="abc", git_dirty=False)
    assert "Scoring budget" not in card and "Pass rate" not in card
    assert pub.budget_lines(unscored.manifest["build"]) == []
    assert "\n\n\n" not in card
    scored = build(cfg, tmp_path / "b", StubJudge())  # scored, no budget: rates, no budget line
    card = pub.render_card(cfg, scored, "v1", git_commit="abc", git_dirty=False)
    assert "Scoring budget" not in card
    assert "| twitter | no budget | n/a |" in card and "100.0%" in card


# --- weight 0 and empty sampled sources ------------------------------------------------------


def test_sampled_source_with_weight_zero_is_rejected() -> None:
    with pytest.raises(ValueError, match="weight 0"):
        _with(budget_cfg(120), sources__twitter__weight=0.0)
    with pytest.raises(ValueError, match="weight 0"):
        SourceConfig(role="voice", hf_id="a/b", weight=0.0, sample=True)
    # weight 0 stays fine on a whole source
    assert _with(budget_cfg(120), sources__abcd__weight=0.0).sources["abcd"].weight == 0.0


def test_empty_sampled_source_is_warned(tmp_path: Path) -> None:
    abcd = turns_of([c for c in corpus() if c.source == "abcd"])
    notes: list[str] = []
    res = build_dataset(
        budget_cfg(abcd),  # exactly the whole sources: nothing left for twitter and ubuntu
        tmp_path / "empty",
        eval_version=1,
        analyzer=no_pii,
        persona_path=PERSONA,
        on_note=notes.append,
    )
    warned = [n for n in notes if n.startswith("WARNING: sample:")]
    assert len(warned) == 2
    assert "'twitter' ends with 0 conversations" in warned[0]
    assert "'ubuntu' ends with 0 conversations" in warned[1]
    assert res.manifest["build"]["sample"]["by_source"]["twitter"]["conversations_sampled"] == 0
    notes.clear()
    build_dataset(
        budget_cfg(80),
        tmp_path / "ok",
        eval_version=1,
        analyzer=no_pii,
        persona_path=PERSONA,
        on_note=notes.append,
    )
    assert not any(n.startswith("WARNING: sample:") for n in notes)


def test_short_agent_turns_cost_no_budget() -> None:
    """Short turns are never scored (clean.is_short_target), so the sampler does not count them."""
    shortened: list[Conversation] = []
    for c in corpus():
        agents = 0
        turns = []
        for t in c.turns:
            if t.role == "agent":
                agents += 1
                if agents % 2 == 0:
                    t = t.model_copy(update={"text": "Okay."})
            turns.append(t)
        shortened.append(c.model_copy(update={"turns": turns}))
    all_agent = sum(
        1 for c in shortened if c.source in LICENSES for t in c.turns if t.role == "agent"
    )
    rep = SampleReport()
    out = sample_for_scoring(shortened, budget_cfg(10_000), rep)
    assert rep.turns_to_score == turns_of(out) < all_agent
    for c in out:
        scored = eligible_turns(c)[0]
        assert all(i not in scored for i, t in enumerate(c.turns) if t.text == "Okay.")
