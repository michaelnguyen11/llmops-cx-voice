"""Option C re-split of the grounded corpus: plan, retrieve stage, labels, frozen eval [G.9]."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from test_label import CHUNKS, SCORE, FakeJudge
from test_label import conv as label_conv
from test_variants import GOOD, abcd_pool, build, free_nc, make_cfg, md_conv

from cx_voice.common.config import ConfigModel, DataConfig, ResplitConfig
from cx_voice.common.schemas import Conversation, Turn
from cx_voice.data import label as lb
from cx_voice.data.format import FrozenEvalError, split_key, split_of
from cx_voice.data.grounded import RetrieveReport, retrieve_all
from cx_voice.data.resplit import EVAL, TEST, TRAIN, plan_resplit
from cx_voice.data.score import custom_id_for
from cx_voice.data.variants import write_variants

DOMAINS = ("dmv", "ssa", "studentaid", "va")


def corpus(n: int = 400) -> list[Conversation]:
    """``n`` one-question conversations over four domains, paired into same-domain dialogues."""
    out = []
    for k in range(n):
        c = label_conv(f"c{k}", domain=DOMAINS[k % 4])
        meta = dict(c.meta or {})
        meta["dialogue_key"] = f"d{k // 8}-{k % 4}"  # k and k + 4: same domain
        out.append(c.model_copy(update={"meta": meta}))
    return out


def cfg(test: float = 0.05, eval_: float = 0.05, seed: int = 42) -> DataConfig:
    base = make_cfg(test=0.2, eval_=0.2)  # the corpus's own split: 20% test, 20% eval
    raw = base.model_dump(mode="json", by_alias=True)
    raw["grounded"]["resplit"] = {"from": "train", "test": test, "eval": eval_, "seed": seed}
    return DataConfig.model_validate(raw)


def test_config_accepts_from_and_validates() -> None:
    c = cfg()
    assert c.grounded is not None and c.grounded.resplit == ResplitConfig(
        **{"from": "train", "test": 0.05, "eval": 0.05, "seed": 42}
    )
    assert issubclass(ResplitConfig, ConfigModel)
    for bad in ({"from": "test"}, {"test": 0.0}, {"test": 0.3, "eval": 0.3}, {"x": 1}):
        with pytest.raises(ValueError):
            ResplitConfig.model_validate(bad)
    assert make_cfg().grounded is not None and make_cfg().grounded.resplit is None


def test_no_resplit_is_an_empty_plan() -> None:
    plan = plan_resplit(corpus(40), make_cfg(test=0.2, eval_=0.2))
    assert not plan.assign and not plan.unused


def test_plan_is_deterministic_and_order_independent() -> None:
    cs, c = corpus(), cfg()
    a = plan_resplit(cs, c)
    assert a.assign == plan_resplit(cs, c).assign
    assert a.assign == plan_resplit(list(reversed(cs)), c).assign
    assert a.assign != plan_resplit(cs, cfg(seed=7)).assign


def test_moves_whole_conversations_from_train_only() -> None:
    cs, c = corpus(), cfg()
    plan = plan_resplit(cs, c)
    by_id = {x.conversation_id: x for x in cs}
    assert plan.assign and set(plan.assign.values()) == {TEST, EVAL}
    for cid in plan.assign:
        assert split_of(by_id[cid], c.split) == TRAIN  # only train conversations move
    groups: dict[str, set[str]] = {}
    for x in cs:  # a dialogue is moved together or not at all
        if split_of(x, c.split) == TRAIN:
            groups.setdefault(str((x.meta or {})["dialogue_key"]), set()).add(
                str(plan.assign.get(x.conversation_id))
            )
    assert all(len(v) == 1 for v in groups.values())


def test_no_overlap_between_train_and_dev_eval() -> None:
    cs, c = corpus(), cfg()
    plan = plan_resplit(cs, c)
    final: dict[str, set[str]] = {TRAIN: set(), TEST: set(), EVAL: set()}
    for x in cs:
        if x.conversation_id not in plan.unused:
            final[plan.split_of(x, c)].add(x.conversation_id)
    assert not (final[TRAIN] & final[TEST]) and not (final[TRAIN] & final[EVAL])
    assert not (final[TEST] & final[EVAL])
    assert not any(plan.unused & s for s in final.values())  # old test / eval are out
    assert plan.unused == {x.conversation_id for x in cs if split_of(x, c.split) != TRAIN}
    assert sum(len(s) for s in final.values()) + len(plan.unused) == len(cs)


def test_per_domain_proportions() -> None:
    cs, c = corpus(), cfg(test=0.1, eval_=0.1)
    plan = plan_resplit(cs, c)
    n_train = Counter(str((x.meta or {})["domain"]) for x in cs if split_of(x, c.split) == TRAIN)
    for d in DOMAINS:
        for split in (TEST, EVAL):
            got = plan.moved[(d, split)]
            assert abs(got - 0.1 * n_train[d]) <= 2  # whole dialogues of 2 may overshoot by one


def test_retrieve_stage_drops_unused_and_counts() -> None:
    cs, c = corpus(120), cfg()

    class R:
        backend, index_version, index_name, access_mode = "multidoc2dial", "x", None, None
        filled_fields: list[str] = []
        drops: Counter[str] = Counter()
        chunk_ids = None

        def search(self, query: str, *, top_k: int, filters: Any = None) -> list[Any]:
            return []

    out, _, rep = retrieve_all(cs, c, R(), clock=lambda: "2026-12-10T10:00:00+00:00")  # type: ignore[arg-type]
    plan = plan_resplit(cs, c)
    assert {x.conversation_id for x in out} == {x.conversation_id for x in cs} - plan.unused
    for x in out:
        assert (x.meta or {})["assigned_split"] == plan.split_of(x, c)
    assert isinstance(rep, RetrieveReport) and rep.resplit_unused == plan.unused_by_split
    d = rep.as_dict()["resplit"]
    assert d["unused_by_original_split"] and d["moved"]


def test_moved_conversation_keeps_its_label_request() -> None:
    """The label prompt and custom_id do not depend on the split, so the store is hit."""
    cs, c = corpus(60), cfg(test=0.2, eval_=0.2)
    plan = plan_resplit(cs, c)
    moved_id = next(iter(plan.assign))
    before = next(x for x in cs if x.conversation_id == moved_id)
    after = before.model_copy(
        update={"meta": {**(before.meta or {}), "assigned_split": plan.assign[moved_id]}}
    )
    texts = {}
    for name, conv_, splits in (("train", before, ("train",)), ("moved", after, lb.LABEL_SPLITS)):
        judge = FakeJudge()
        lb.label_conversations(
            [conv_], CHUNKS, SCORE, judge, seed=42, label_all=True, splits=splits
        )
        texts[name] = [(i.custom_id, i.user_text) for i in judge.seen]
    assert texts["train"] and texts["train"] == texts["moved"]
    assert texts["moved"][0][0] == custom_id_for(moved_id, 1)
    # --label-splits train alone would skip the moved conversation: it must name test / eval
    judge = FakeJudge()
    _, rep = lb.label_conversations(
        [after], CHUNKS, SCORE, judge, seed=42, label_all=True, splits=("train",)
    )
    assert rep.sent == 0 and not judge.seen


def test_label_split_metrics_of_a_resplit_corpus() -> None:
    """Per-split counts sum to the totals, and a moved turn counts under its new split."""
    cs, c = corpus(120), cfg(test=0.2, eval_=0.2)
    plan = plan_resplit(cs, c)
    assert plan.assign
    moved = [
        x.model_copy(
            update={"meta": {**(x.meta or {}), "assigned_split": plan.assign[x.conversation_id]}}
        )
        if x.conversation_id in plan.assign
        else x
        for x in cs
    ]
    _, rep = lb.label_conversations(
        moved, CHUNKS, SCORE, FakeJudge(), seed=42, limit=40, splits=lb.LABEL_SPLITS
    )
    m = rep.as_metrics()

    def total(name: str) -> float:
        return sum(m[f"label.split.{s}.{name}"] for s in lb.LABEL_SPLITS)

    assert (total("pool"), total("sent"), total("labelled")) == (rep.pool, rep.sent, rep.labelled)
    assert rep.sent == 40 and rep.labelled == 40
    # one eligible turn per conversation: a moved conversation counts under plan.assign[id]
    expected = Counter(plan.assign.get(x.conversation_id, TRAIN) for x in cs)
    for s in lb.LABEL_SPLITS:
        assert m[f"label.split.{s}.pool"] == float(expected[s])
    assert m[f"label.split.{TEST}.pool"] > 0 and m[f"label.split.{EVAL}.pool"] > 0


def test_answer_in_context_and_conversion_apply_per_split() -> None:
    """Moved conversations are ordinary test / eval conversations for the variants stage."""
    c = make_cfg(eval_=0.999)
    abcd = [x for x in abcd_pool(8, 20) if split_of(x, c.split) == EVAL]
    md = [md_conv(f"g{k}", GOOD, split=EVAL) for k in range(12)] + free_nc(3, split=EVAL)
    res = build(md, abcd, c)
    assert res.eval_items and not res.sft_train
    assert {i.expected_behavior for i in res.eval_items} >= {"answer", "abstain"}


def test_eval_file_is_frozen(tmp_path: Path) -> None:
    c = make_cfg(eval_=0.999)
    abcd = [x for x in abcd_pool(8, 20) if split_of(x, c.split) == EVAL]
    md = [md_conv(f"g{k}", GOOD, split=EVAL) for k in range(12)] + free_nc(3, split=EVAL)
    res = build(md, abcd, c)
    write_variants(res, tmp_path, 1, pilot=False)
    path = tmp_path / "grounded" / "eval" / "eval-grounded-v1.jsonl"
    first = path.read_bytes()
    write_variants(build(md, abcd, c), tmp_path, 1, pilot=False)  # identical rebuild
    assert path.read_bytes() == first
    changed = build([*md, md_conv("extra", GOOD, split=EVAL)], abcd, c)
    with pytest.raises(FrozenEvalError):
        write_variants(changed, tmp_path, 1, pilot=False)
    assert path.read_bytes() == first
    json.loads(first.splitlines()[0])


def test_label_guard_requires_dev_and_eval_with_a_resplit() -> None:
    from cx_voice.data import cli_ops

    opts, p = cli_ops.BuildOptions, Path("x.yaml")
    c = cfg()
    for splits in (("train",), ("train", "test"), ("train", "eval")):
        msg = cli_ops.label_guard(c, opts(p, label_all=True, label_splits=splits)) or ""
        assert "--label-splits train,test,eval" in msg and "resplit" in msg
    assert cli_ops.label_guard(c, opts(p, label_all=True, label_splits=lb.LABEL_SPLITS)) is None
    assert cli_ops.label_guard(c, opts(p, label_limit=5, label_splits=("eval", "test"))) is None
    # no resplit: train only stays valid; --no-label is not a labelling run
    assert cli_ops.label_guard(make_cfg(), opts(p, label_all=True)) is None
    assert cli_ops.label_guard(c, opts(p, no_label=True)) is None


def test_exit_code_of_the_guard_is_refused() -> None:
    from cx_voice.data import cli_ops

    assert cli_ops.EXIT_REFUSED == 3


def _conv_in(cid: str, domain: str, key: str, *, agent: bool = True) -> Conversation:
    c = label_conv(cid, domain=domain)
    if not agent:
        c = c.model_copy(update={"turns": [Turn(role="customer", text="hi")]})
    return c.model_copy(update={"meta": {**(c.meta or {}), "dialogue_key": key}})


def test_a_dialogue_key_moves_whole_across_domains_and_without_agent_turns() -> None:
    c = cfg(test=0.2, eval_=0.2)
    train_keys = [f"k{k}" for k in range(200) if True]
    cs: list[Conversation] = []
    for n, key in enumerate(train_keys):
        cs.append(_conv_in(f"{key}a", DOMAINS[n % 4], key))
        cs.append(_conv_in(f"{key}b", DOMAINS[(n + 1) % 4], key))  # another domain, same key
        cs.append(_conv_in(f"{key}c", DOMAINS[n % 4], key, agent=False))  # no agent turn
    plan = plan_resplit(cs, c)
    seen: dict[str, set[str]] = {}
    for x in cs:
        if x.conversation_id in plan.unused:
            continue
        seen.setdefault(split_key(x), set()).add(plan.split_of(x, c))
    assert plan.assign and all(len(v) == 1 for v in seen.values())
    moved_convs = len(plan.assign)
    assert sum(plan.moved.values()) == moved_convs  # each unit counted once, in one domain


def test_freeze_ignores_retrieval_called_at(tmp_path: Path) -> None:
    from cx_voice.data.variants import freeze_digest

    c = make_cfg(eval_=0.999)
    abcd = [x for x in abcd_pool(8, 20) if split_of(x, c.split) == EVAL]
    md = [md_conv(f"g{k}", GOOD, split=EVAL) for k in range(12)] + free_nc(3, split=EVAL)
    res = build(md, abcd, c)
    write_variants(res, tmp_path, 1, pilot=False)
    path = tmp_path / "grounded" / "eval" / "eval-grounded-v1.jsonl"
    first = path.read_bytes()
    assert b"called_at" in first and b"2026-12-09T10:00:00" in first  # the timestamp is in the file
    # a rebuild after a re-run of retrieval: the same items with new call times
    later = first.replace(b"2026-12-09T10:00:00", b"2027-01-01T00:00:00")
    assert later != first and freeze_digest(later) == freeze_digest(first)
    for item in res.eval_items:
        if item.retrieval is not None:
            item.retrieval = item.retrieval.model_copy(
                update={"called_at": "2027-01-01T00:00:00+00:00"}
            )
    man = write_variants(res, tmp_path, 1, pilot=False)  # no FrozenEvalError
    assert path.read_bytes() == first  # the frozen bytes stay
    assert man["files"]["grounded/eval/eval-grounded-v1.jsonl"]["sha256"] == (
        __import__("hashlib").sha256(first).hexdigest()
    )
    # a content change is still refused, whatever the time stamps
    res.eval_items[0].reference = res.eval_items[0].reference + " changed"
    with pytest.raises(FrozenEvalError):
        write_variants(res, tmp_path, 1, pilot=False)


def _eval_build(tmp_path: Path) -> tuple[Any, Path]:
    c = make_cfg(eval_=0.999)
    abcd = [x for x in abcd_pool(8, 20) if split_of(x, c.split) == EVAL]
    md = [md_conv(f"g{k}", GOOD, split=EVAL) for k in range(12)] + free_nc(3, split=EVAL)
    res = build(md, abcd, c)
    write_variants(res, tmp_path, 1, pilot=False)
    return res, tmp_path / "grounded" / "eval" / "eval-grounded-v1.jsonl"


def test_freeze_refuses_a_change_of_retrieval_content(tmp_path: Path) -> None:
    res, path = _eval_build(tmp_path)
    first = path.read_bytes()
    n = next(k for k, i in enumerate(res.eval_items) if i.retrieval is not None)
    item = res.eval_items[n]
    assert item.retrieval is not None
    for field, value in (("retrieved_ids", ["other#1"]), ("index_version", "changed")):
        changed = item.retrieval.model_copy(update={field: value})
        res.eval_items[n] = item.model_copy(update={"retrieval": changed})
        with pytest.raises(FrozenEvalError):
            write_variants(res, tmp_path, 1, pilot=False)
    res.eval_items[n] = item
    assert path.read_bytes() == first


def test_freeze_with_a_damaged_frozen_file_is_a_frozen_error(tmp_path: Path) -> None:
    res, path = _eval_build(tmp_path)
    for junk in (b"not json\n", b"[1, 2]\n", b"\xff\xfe\n"):
        path.write_bytes(junk)
        with pytest.raises(FrozenEvalError, match="cannot be read"):
            write_variants(res, tmp_path, 1, pilot=False)


def test_manifest_records_scored(tmp_path: Path) -> None:
    res, _ = _eval_build(tmp_path)
    for scored in (True, False, None):
        man = write_variants(res, tmp_path, 1, pilot=False, scored=scored)
        assert man["scored"] is scored
        assert json.loads((tmp_path / "grounded" / "manifest.json").read_text())["scored"] is scored
