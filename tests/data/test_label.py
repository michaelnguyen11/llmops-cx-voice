"""Label stage: candidates, verdict checks, stratified order, meta, guard, spec digest [G.3]."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from cx_voice.common.config import ScoreConfig
from cx_voice.common.judge import JudgeError, JudgeItem, Usage, Verdict
from cx_voice.common.schemas import Conversation, RagChunk, Turn
from cx_voice.data import cli_ops
from cx_voice.data import label as lb

SCORE = ScoreConfig.model_validate({"judge": {"backend": "claude_cli", "model": "claude-test"}})


def chunk(cid: str) -> RagChunk:
    return RagChunk(id=cid, title=f"T {cid}", content=f"content of {cid} <b>")


def conv(
    cid: str,
    *,
    split: str = "train",
    domain: str = "ssa",
    das: Sequence[str] = ("respond_solution",),
    retrieved: Sequence[str] = ("c1", "c2", "c3"),
    gold: Sequence[str] = ("c2",),
) -> Conversation:
    turns: list[Turn] = []
    grounding: dict[str, Any] = {}
    retrieval: dict[str, Any] = {}
    for da in das:
        turns.append(Turn(role="customer", text="How do I apply?"))
        grounding[str(len(turns))] = {"da": da, "gold_sections": list(gold)}
        retrieval[str(len(turns))] = {"chunk_ids": list(retrieved), "gold_sections": list(gold)}
        turns.append(Turn(role="agent", text="You can apply online."))
    return Conversation(
        conversation_id=f"multidoc2dial:{cid}",
        source="multidoc2dial",
        license="Apache-2.0",
        language="en",
        intent=domain,
        turns=turns,
        meta={
            "domain": domain,
            "assigned_split": split,
            "grounding": grounding,
            "retrieval": retrieval,
        },
    )


CHUNKS = {c: chunk(c) for c in ("c1", "c2", "c3", "g1", "g2", "r1", "r2", "r3", "r4", "r5")}


class FakeJudge:
    """Labels chunk 1 ``supports`` and the rest ``irrelevant``; ``bad`` customises the payload."""

    backend = "claude_cli"
    concurrency = 4

    def __init__(self, bad: dict[int, dict[str, Any]] | None = None) -> None:
        self.bad = bad or {}
        self.seen: list[JudgeItem] = []

    def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
        self.seen = list(items)
        out: dict[str, Verdict] = {}
        for k, it in enumerate(items):
            n = sum(1 for ln in it.user_text.split("<chunks>")[1].splitlines() if ln[:1] == "[")
            payload: dict[str, Any] = {
                "chunks": [
                    {"n": i, "label": "supports" if i == 1 else "irrelevant"}
                    for i in range(1, n + 1)
                ],
                "has_factual_claims": True,
                "all_claims_supported": True,
                "unsupported_claims": [],
            }
            payload = self.bad.get(k, payload)
            out[it.custom_id] = Verdict(
                it.custom_id, payload, None, Usage(input_tokens=10, output_tokens=5), False
            )
        return out


def test_candidates_gold_first_dedupe_cap() -> None:
    c = conv("a", retrieved=["c1", "c2", "c3"], gold=["g1", "c2", "g2"])
    assert lb.candidates(c, 1) == ["g1", "c2", "g2", "c1", "c3"]
    big = conv("b", retrieved=["r1", "r2", "r3", "r4", "r5"], gold=["g1", "g2", "r5"])
    got = lb.candidates(big, 1)
    assert got == ["g1", "g2", "r5", "r1", "r2", "r3"] and len(got) == lb.MAX_CANDIDATES
    many_gold = conv("d", retrieved=["r1"], gold=[f"g{i}" for i in range(8)])
    assert lb.candidates(many_gold, 1) == [f"g{i}" for i in range(6)]
    assert lb.candidates(conv("c", retrieved=[], gold=[]), 1) == []


def test_display_order_is_seeded_and_keeps_members() -> None:
    ids = ["g1", "c1", "c2", "c3", "r1", "r2"]
    a = lb.display_order(ids, 42, "multidoc2dial:a", 1)
    assert a == lb.display_order(ids, 42, "multidoc2dial:a", 1) and sorted(a) == sorted(ids)
    shuffled = {tuple(lb.display_order(ids, 42, f"multidoc2dial:{i}", 1)) for i in range(20)}
    assert len(shuffled) > 5  # the order varies with the conversation
    assert ids == ["g1", "c1", "c2", "c3", "r1", "r2"]  # input untouched


def good(n: int) -> lb.LabelVerdict:
    return lb.LabelVerdict.model_validate(
        {
            "chunks": [{"n": i, "label": "partial"} for i in range(1, n + 1)],
            "has_factual_claims": False,
            "all_claims_supported": True,
            "unsupported_claims": [],
        }
    )


def test_check_verdict_requires_each_candidate_once() -> None:
    assert lb.check_verdict(good(3), 3) == {1: "partial", 2: "partial", 3: "partial"}
    with pytest.raises(lb.LabelFailure) as e:
        lb.check_verdict(good(2), 3)
    assert e.value.reason == "missing_or_unknown_n"
    with pytest.raises(lb.LabelFailure) as e:
        lb.check_verdict(good(4), 3)
    assert e.value.reason == "missing_or_unknown_n"
    dup = good(3).model_copy(update={"chunks": [lb.ChunkLabel(n=1, label="partial")] * 3})
    with pytest.raises(lb.LabelFailure) as e:
        lb.check_verdict(dup, 3)
    assert e.value.reason == "duplicate_n"


def verdict(labels: list[str], has: bool, all_ok: bool, unsupported: list[str]) -> lb.LabelVerdict:
    return lb.LabelVerdict.model_validate(
        {
            "chunks": [{"n": i, "label": x} for i, x in enumerate(labels, 1)],
            "has_factual_claims": has,
            "all_claims_supported": all_ok,
            "unsupported_claims": unsupported,
        }
    )


@pytest.mark.parametrize(
    ("labels", "has", "all_ok", "unsupported"),
    [
        (["supports"], True, True, ["x"]),  # all supported, yet unsupported claims listed
        (["supports"], True, False, []),  # not all supported, none listed
        (["supports"], False, True, []),  # no claims but a supports chunk
        (["partial"], False, True, ["x"]),  # no claims but unsupported claims
        (["partial"], False, False, []),  # no claims yet not all supported
        (["partial"], True, True, []),  # claims all backed, no supports chunk
    ],
)
def test_check_verdict_inconsistent(
    labels: list[str], has: bool, all_ok: bool, unsupported: list[str]
) -> None:
    with pytest.raises(lb.LabelFailure) as e:
        lb.check_verdict(verdict(labels, has, all_ok, unsupported), len(labels))
    assert e.value.reason == "inconsistent"


@pytest.mark.parametrize(
    ("labels", "has", "all_ok", "unsupported"),
    [
        (["supports", "partial"], True, True, []),
        (["partial", "irrelevant"], True, False, ["fee is $25"]),
        (["partial"], False, True, []),
    ],
)
def test_check_verdict_coherent(
    labels: list[str], has: bool, all_ok: bool, unsupported: list[str]
) -> None:
    out = lb.check_verdict(verdict(labels, has, all_ok, unsupported), len(labels))
    assert list(out.values()) == labels


def test_output_model_is_strict() -> None:
    from pydantic import ValidationError

    base = good(1).model_dump()
    with pytest.raises(ValidationError):
        lb.LabelVerdict.model_validate({**base, "extra": 1})
    with pytest.raises(ValidationError):
        lb.LabelVerdict.model_validate({**base, "chunks": [{"n": 1, "label": "maybe"}]})
    with pytest.raises(ValidationError):
        lb.LabelVerdict.model_validate({k: v for k, v in base.items() if k != "chunks"})
    with pytest.raises(ValidationError):  # strict: no coercion of "true" / "1"
        lb.LabelVerdict.model_validate({**base, "has_factual_claims": "true"})
    with pytest.raises(ValidationError):
        lb.LabelVerdict.model_validate({**base, "chunks": [{"n": "1", "label": "partial"}]})


def pool_convs() -> list[Conversation]:
    out: list[Conversation] = []
    for d, n in (("ssa", 12), ("va", 6), ("dmv", 4), ("studentaid", 2)):
        for i in range(n):
            out.append(conv(f"{d}{i}", domain=d, das=["respond_solution", "query_condition"]))
    out.append(conv("ev", split="eval", domain="ssa"))
    out.append(conv("empty", retrieved=[], gold=[]))
    return out


def test_eligible_train_only_with_candidates() -> None:
    targets = lb.eligible_targets(pool_convs())
    assert len(targets) == 24 * 2
    assert {t.act for t in targets} == {"respond_solution", "query_condition"}


def test_act_group() -> None:
    assert lb.act_group("respond_solution_partial") == "respond_solution"
    assert lb.act_group("query_condition") == "query_condition"
    assert lb.act_group("respond_no") == "other"
    assert lb.act_group(None) == "other"


def test_ordered_pool_deterministic_and_prefix_proportional() -> None:
    targets = lb.eligible_targets(pool_convs())
    a = lb.ordered_pool(targets, 42)
    assert a == lb.ordered_pool(targets, 42)
    assert a != lb.ordered_pool(targets, 7)
    assert sorted(a, key=lambda t: (t.conv, t.turn)) == sorted(
        targets, key=lambda t: (t.conv, t.turn)
    )
    head = Counter(t.domain for t in a[:24])  # half of 48: ssa 24/48, va 12, dmv 8, sa 4 -> half
    assert head == {"ssa": 12, "va": 6, "dmv": 4, "studentaid": 2}
    by_act = Counter(t.act for t in a[:10])
    assert by_act["respond_solution"] == by_act["query_condition"] == 5


def test_user_text_numbers_chunks_and_escapes() -> None:
    c = conv("a")
    text = lb.build_user_text(c, 1, [CHUNKS["c1"], CHUNKS["c2"]])
    assert text.startswith("<context>\n[customer] How do I apply?\n</context>")
    assert "<agent_reply>\nYou can apply online.\n</agent_reply>" in text
    assert "[1] T c1\ncontent of c1 &lt;b>" in text and "[2] T c2" in text


def test_user_text_window_marks_omitted() -> None:
    c = conv("a", das=["other"] * 6)  # 12 turns; last agent turn index 11
    text = lb.build_user_text(c, 11, [CHUNKS["c1"]])
    assert text.count("\n[customer]") + text.count("\n[agent]") <= lb.CONTEXT_TURNS + 1
    assert "[earlier turns omitted: 5]" in text


def test_label_conversations_stores_meta_and_counts() -> None:
    convs = pool_convs()
    judge = FakeJudge()
    plans: list[str] = []
    out, rep = lb.label_conversations(
        convs, CHUNKS, SCORE, judge, seed=42, limit=10, on_plan=plans.append
    )
    assert len(out) == len(convs) and len(judge.seen) == 10
    assert rep.sent == 10 and rep.labelled == 10 and not rep.failures and rep.pool == 48
    assert "10 calls" in plans[0] and "4-way" in plans[0]
    labelled = [
        (c, k, v) for c in out for k, v in ((c.meta or {}).get("grounding_labels") or {}).items()
    ]
    assert len(labelled) == 10
    _, k, v = labelled[0]
    assert set(v) == {"chunks", "has_factual_claims", "all_claims_supported", "unsupported_claims"}
    assert set(v["chunks"]) == {"c1", "c2", "c3"}  # gold c2 first, then retrieved, shuffled
    assert sorted(v["chunks"].values()) == ["irrelevant", "irrelevant", "supports"]
    assert rep.chunk_labels == {"supports": 10, "irrelevant": 20}
    assert sum(rep.gold_labels.values()) == 10  # gold is c2: one per turn
    assert rep.gold_labels + rep.retrieved_only_labels == rep.chunk_labels
    assert sum(rep.retrieved_only_labels.values()) == 20
    assert rep.usage.input_tokens == 100 and rep.usage.output_tokens == 50
    assert rep.judge_digest == lb.build_label_spec(SCORE).digest()
    assert all(
        "grounding_labels" not in (c.meta or {}) for c in out if c.conversation_id.endswith("ev")
    )


def test_failures_are_counted_and_unlabelled() -> None:
    convs = [conv("a"), conv("b"), conv("c"), conv("d")]
    short = {
        "chunks": [{"n": 1, "label": "supports"}],
        "has_factual_claims": True,
        "all_claims_supported": True,
        "unsupported_claims": [],
    }
    dup = {**short, "chunks": [{"n": 1, "label": "supports"}] * 3}
    junk = {"nope": 1}
    judge = FakeJudge(bad={0: short, 1: dup, 2: junk})
    out, rep = lb.label_conversations(convs, CHUNKS, SCORE, judge, seed=1, limit=4)
    assert rep.labelled == 1 and rep.sent == 4
    assert rep.failures == {"missing_or_unknown_n": 1, "duplicate_n": 1, "schema_invalid": 1}
    assert sum(1 for c in out if "grounding_labels" in (c.meta or {})) == 1


def test_full_run_needs_label_all() -> None:
    with pytest.raises(JudgeError, match="label_all"):
        lb.label_conversations([conv("a")], CHUNKS, SCORE, FakeJudge(), seed=1)
    out, rep = lb.label_conversations(
        [conv("a")], CHUNKS, SCORE, FakeJudge(), seed=1, label_all=True
    )
    assert rep.labelled == 1 and rep.label_limit is None


def test_rubric_is_part_of_the_spec_digest() -> None:
    base = lb.build_label_spec(SCORE).digest()
    assert base == lb.build_label_spec(SCORE, lb.load_rubric()).digest()
    assert base != lb.build_label_spec(SCORE, lb.load_rubric() + "\nExtra rule.").digest()
    assert lb.label_run_name(SCORE) == f"judge-{base}"
    assert "supports" in lb.load_rubric() and "partial" in lb.load_rubric()


GROUNDED = Path(__file__).resolve().parents[2] / "configs" / "data" / "grounded-pilot.yaml"


def test_cli_guard_refuses_unlabelled_grounded_build(settings: Any, tmp_path: Path) -> None:
    code, out = cli_ops.run_build(settings, cli_ops.BuildOptions(GROUNDED, no_publish=True), print)
    assert code == cli_ops.EXIT_REFUSED and "--label-all" in out["error"]
    opts = cli_ops.BuildOptions(GROUNDED, label_limit=5)  # pilot without --no-publish
    code, out = cli_ops.run_build(settings, opts, print)
    assert code == cli_ops.EXIT_REFUSED and "--no-publish" in out["error"]
    both = cli_ops.BuildOptions(GROUNDED, no_publish=True, label_limit=5, label_all=True)
    assert cli_ops.run_build(settings, both, print)[0] == cli_ops.EXIT_REFUSED


def test_cli_refuses_to_publish_a_grounded_build_before_link_targets(
    settings: Any, tmp_path: Path
) -> None:
    """Review N6: prompt v2 asks for {{link:n}} but rule 3 is not built yet [G.10]."""
    opts = cli_ops.BuildOptions(GROUNDED, label_all=True, label_splits=lb.LABEL_SPLITS)
    code, out = cli_ops.run_build(settings, opts, print)
    assert code == cli_ops.EXIT_REFUSED
    assert "link target building" in out["error"] and "--no-publish" in out["error"]


class _PastTheGuard(Exception):
    """Raised by the first step after the link-target guard: the guard did not fire."""


def test_link_target_guard_does_not_fire_for_plain_or_no_publish(
    settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-review: the plain vN still publishes from a plain config or a --no-label grounded run,
    and any grounded run builds with --no-publish [G.10]."""

    def past(*_: Any, **__: Any) -> None:
        raise _PastTheGuard

    monkeypatch.setattr(cli_ops, "_preflight", past)  # publish path: right after the guard
    monkeypatch.setattr(cli_ops, "git_state", past)  # --no-publish path
    plain = Path(__file__).resolve().parents[2] / "configs" / "data" / "phase-minus-1.yaml"
    runs = [
        cli_ops.BuildOptions(plain, no_score=True),  # publishes the plain vN
        cli_ops.BuildOptions(GROUNDED, no_score=True, no_label=True),  # plain only
        cli_ops.BuildOptions(
            GROUNDED, no_publish=True, no_score=True, label_all=True, label_splits=lb.LABEL_SPLITS
        ),
    ]
    for opts in runs:
        with pytest.raises(_PastTheGuard):
            cli_ops.run_build(settings, opts, print, hub=object(), tracker=object())  # type: ignore[arg-type]


def test_build_dataset_hook_labels_grounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from build_helpers import PERSONA, StubJudge, no_pii, patch_loaders
    from test_grounded import data_dir, make_cfg  # noqa: F401

    from cx_voice.data.build import build_dataset

    patch_loaders(monkeypatch)
    cfg = make_cfg()
    judge = FakeJudge()
    res = build_dataset(
        cfg,
        tmp_path / "out",
        eval_version=1,
        scorer=StubJudge(),
        analyzer=no_pii,
        persona_path=PERSONA,
        label_judge=judge,
        label_limit=2,
    )
    assert res.grounded is not None and res.grounded.label is not None
    assert res.grounded.label.sent <= 2 and res.metrics["label.sent"] == res.grounded.label.sent
    # G.4: the variants stage runs after labelling and writes the grounded files
    from cx_voice.common.rag_prompt import template_info
    from cx_voice.data import variants as vm

    v = res.manifest["build"]["grounded"]["variants"]
    assert v["template"] == template_info() and v["top_k"] == 3
    assert set(v["files"]) == {
        vm.GROUNDED_SFT_TRAIN,
        vm.GROUNDED_SFT_DEV,
        vm.GROUNDED_OPSD_VOICE,
        vm.grounded_eval_path(1),
    }
    assert (tmp_path / "out" / vm.GROUNDED_MANIFEST).exists()
    assert "variants.grounded_share" in res.metrics


def test_gold_chunks_outside_the_store_come_from_the_docs(monkeypatch: pytest.MonkeyPatch) -> None:
    from cx_voice.data.loaders import multidoc2dial as md

    monkeypatch.setattr(md, "load_docs", lambda *a, **k: ([chunk("g1"), chunk("c2")], {}))
    c = conv("a", retrieved=["c1"], gold=["g1"])
    got = lb.with_gold_chunks({"c1": chunk("c1")}, [c])
    assert set(got) == {"c1", "g1"}
    with pytest.raises(JudgeError, match="no store"):
        lb.with_gold_chunks({}, [conv("b", retrieved=["zz"], gold=[])])


def test_stored_labels_follow_the_display_mapping() -> None:
    c = conv("a", retrieved=["c1", "c2", "c3"], gold=["g1"])
    judge = FakeJudge()  # chunk number 1 gets `supports`
    out, _ = lb.label_conversations([c], CHUNKS, SCORE, judge, seed=5, label_all=True)
    order = lb.display_order(lb.candidates(c, 1), 5, c.conversation_id, 1)
    stored = (out[0].meta or {})["grounding_labels"]["1"]["chunks"]
    assert [k for k, v in stored.items() if v == "supports"] == [order[0]]
    assert list(stored) == order
    shown = [
        ln for ln in judge.seen[0].user_text.split("<chunks>")[1].splitlines() if ln[:1] == "["
    ]
    assert [ln.split("] ", 1)[1] for ln in shown] == [f"T {i}" for i in order]


def test_rubric_limit_matches_constant_and_mentions_markers() -> None:
    text = lb.load_rubric()
    assert f"at most {lb.MAX_CLAIM_CHARS} characters" in text
    assert "`[1]` or `[10]`" in text and "ignore them" in text


def test_metrics_include_gold_split_and_thinking() -> None:
    _, rep = lb.label_conversations([conv("a")], CHUNKS, SCORE, FakeJudge(), seed=1, label_all=True)
    m = rep.as_metrics()
    assert m["label.gold.irrelevant"] + m.get("label.gold.supports", 0) == 1
    assert "label.cli.thinking_tokens" in m
    d = rep.as_dict()
    assert sum(d["gold_labels"].values()) == 1 and "retrieved_only_labels" in d


def test_cli_label_flag_rules(settings: Any, tmp_path: Path) -> None:
    plain = Path(__file__).resolve().parents[2] / "configs" / "data" / "phase-minus-1.yaml"
    code, out = cli_ops.run_build(
        settings, cli_ops.BuildOptions(plain, no_publish=True, label_limit=5), print
    )
    assert code == cli_ops.EXIT_REFUSED and "grounded block" in out["error"]
    none = settings.model_copy(update={"cxv_judge_model": None})
    opts = cli_ops.BuildOptions(GROUNDED, no_publish=True, no_score=True, label_limit=5)
    code, out = cli_ops.run_build(none, opts, print)
    assert code == cli_ops.EXIT_REFUSED and "CXV_JUDGE_MODEL" in out["error"]
    assert cli_ops._check_options(opts) is None  # --no-score with labelling is allowed


def test_label_splits_widen_the_pool_without_reordering_train() -> None:
    convs = pool_convs()
    convs.append(conv("dv", split="dev", domain="ssa"))
    train = lb.ordered_pool(lb.eligible_targets(convs), 42)
    both = lb.ordered_pool(lb.eligible_targets(convs, ("train", "dev", "eval")), 42)
    assert {t.split for t in both} == {"train", "dev", "eval"}
    assert [t for t in both if t.split == "train"] == train  # cached train verdicts stay valid
    with pytest.raises(ValueError, match="label split"):
        lb.eligible_targets(convs, ("test",))
    _, rep = lb.label_conversations(
        convs, CHUNKS, SCORE, FakeJudge(), seed=42, limit=60, splits=("dev", "train")
    )
    assert rep.splits == ["train", "dev"] and rep.as_dict()["label_splits"] == ["train", "dev"]
    assert rep.pool == 48 + 1


# --- --label-cache-only: the store is read, a judge is never started ----------------------------


def _store_with(tmp_path: Path, items: Sequence[JudgeItem], score: ScoreConfig = SCORE) -> Path:
    from cx_voice.common.judge import JudgeStore

    run_dir = tmp_path / "label" / lb.label_run_name(score)
    store = JudgeStore(run_dir, lb.build_label_spec(score))
    for it in items:
        payload = {
            "chunks": [{"n": 1, "label": "supports"}],
            "has_factual_claims": True,
            "all_claims_supported": True,
            "unsupported_claims": [],
        }
        store.put(it.content_sha, Verdict(it.custom_id, payload, None, Usage(1, 1), False))
    return run_dir


def test_cache_only_judge_returns_hits_and_fails_on_a_miss(tmp_path: Path) -> None:
    a, b = JudgeItem("t1", "text a"), JudgeItem("t2", "text b")
    run_dir = _store_with(tmp_path, [a])
    judge = lb.make_cache_only_judge(SCORE, run_dir)
    assert set(judge.run([a])) == {"t1"} and (judge.hits, judge.misses) == (1, 0)
    with pytest.raises(lb.LabelCacheMiss, match="1 of 2 labels are not in the label store"):
        judge.run([a, b])
    assert (judge.hits, judge.misses) == (1, 1)
    changed = JudgeItem("t1", "text a, other prompt")  # same id, different prompt: a miss
    with pytest.raises(lb.LabelCacheMiss):
        judge.run([changed])


def test_cache_only_label_stage_reads_the_store(tmp_path: Path) -> None:
    c = conv("a")
    from cx_voice.common.judge import JudgeItem as JI

    seen = FakeJudge()
    lb.label_conversations([c], CHUNKS, SCORE, seen, seed=42, label_all=True)
    items: list[JI] = seen.seen
    from cx_voice.common.judge import JudgeStore

    run_dir = tmp_path / "label" / lb.label_run_name(SCORE)
    store = JudgeStore(run_dir, lb.build_label_spec(SCORE))
    for it, v in zip(items, seen.run(items).values(), strict=True):
        store.put(it.content_sha, v)
    judge = lb.make_cache_only_judge(SCORE, run_dir)
    out, rep = lb.label_conversations([c], CHUNKS, SCORE, judge, seed=42, label_all=True)
    assert rep.sent == 1 and judge.misses == 0 and "grounding_labels" in (out[0].meta or {})
    assert rep.cache_only and rep.store_hits == 1  # lineage: read, not called
    assert rep.calls == 0 and rep.thinking_tokens == 0 and rep.usage == Usage()
    d = rep.as_dict()
    assert d["cache_only"] is True and d["store_hits"] == 1 and d["thinking_tokens"] == 0
    missing = tmp_path / "other" / lb.label_run_name(SCORE)
    with pytest.raises(lb.LabelCacheMiss, match="missing or empty"):
        lb.make_cache_only_judge(SCORE, missing)
    assert not missing.exists()  # fail fast, and no store was created
    missing.mkdir(parents=True)
    (missing / "verdicts.jsonl").write_text("")
    with pytest.raises(lb.LabelCacheMiss, match="missing or empty"):
        lb.make_cache_only_judge(SCORE, missing)
    assert not (missing / "meta.json").exists()


def test_make_labeller_cache_only_starts_no_claude(
    settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from cx_voice.common import judge_cli
    from cx_voice.common.config import load_data_config

    def boom(*a: Any, **k: Any) -> None:
        raise AssertionError("a process was started")

    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(judge_cli.ClaudeCliJudge, "check_ready", boom)
    cfg = load_data_config(GROUNDED, env=cli_ops.config_env(settings))
    run_dir = settings.cxv_runs_dir / "label" / lb.label_run_name(cfg.score)
    with pytest.raises(lb.LabelCacheMiss, match="missing or empty"):
        cli_ops.make_labeller(cfg, settings, None, print, cache_only=True)  # before any pipeline
    assert not run_dir.exists()
    monkeypatch.undo()  # the store is written by ordinary code
    _store_with(settings.cxv_runs_dir, [JudgeItem("t1", "text")], cfg.score)
    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(judge_cli.ClaudeCliJudge, "check_ready", boom)
    judge = cli_ops.make_labeller(cfg, settings, None, print, cache_only=True)
    assert isinstance(judge, lb.CacheOnlyJudge) and judge.backend == cfg.score.judge.backend


def test_label_cache_only_flag_rules() -> None:
    p = Path("x.yaml")
    check, opts = cli_ops._check_options, cli_ops.BuildOptions
    no_score = {"no_publish": True, "no_score": True, "label_cache_only": True}
    assert "--label-all" in (check(opts(p, **no_score)) or "")
    assert check(opts(p, label_all=True, **no_score)) is None
    # without --no-score the score stage would start claude: refused (exit 3)
    scored = check(opts(p, no_publish=True, label_all=True, label_cache_only=True)) or ""
    assert "--no-score" in scored
    plain = Path(__file__).resolve().parents[2] / "configs" / "data" / "phase-minus-1.yaml"
    from cx_voice.common.config import load_data_config

    cfg = load_data_config(plain, env={"HF_ORG": "o", "CXV_JUDGE_MODEL": "m"})
    assert "grounded block" in (cli_ops.label_guard(cfg, opts(p, label_cache_only=True)) or "")


def test_make_labeller_refuses_cache_only_with_an_injected_judge(settings: Any) -> None:
    from cx_voice.common.config import load_data_config

    cfg = load_data_config(GROUNDED, env=cli_ops.config_env(settings))
    with pytest.raises(ValueError, match="exclusive"):
        cli_ops.make_labeller(cfg, settings, None, print, FakeJudge(), cache_only=True)
