"""Unit and golden tests for cx_voice.data.format (task 1.6)."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cx_voice.common.config import DataConfig, SplitConfig, load_data_config
from cx_voice.common.prompts import student_system, student_system_for, student_system_sha256
from cx_voice.common.schemas import Conversation, EvalItem, Message, OPSDRow, SFTRow, Turn
from cx_voice.data import clean as clean_mod
from cx_voice.data.format import (
    FormatReport,
    FormattedDataset,
    FrozenEvalError,
    MixError,
    format_dataset,
    history_messages,
    load_persona,
    mix_counts,
    opsd_voice_rows,
    sft_rows,
    slop_eval_items,
    split_of,
    to_swift_tool,
    tool_eval_item,
    voice_eval_items,
    write_dataset,
)
from cx_voice.eval.brand_claims import contact_spans
from cx_voice.eval.output_filter import VERIFY_TEMPLATE

FIXTURES = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parents[2]
GOLDEN = FIXTURES / "format_golden"


@pytest.fixture(autouse=True)
def _no_short_target_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """These fixtures use one-letter agent turns; the short-target rule has its own tests."""
    monkeypatch.setattr(clean_mod, "MIN_AGENT_WORDS", 0)


PERSONA = "Plain, short, specific. Never claim to be human."
GOLD_FILES = [
    "sft/train.jsonl",
    "sft/test.jsonl",
    "opsd/voice.jsonl",
    "opsd/base.jsonl",
    "eval/eval-v1.jsonl",
    "manifest.json",
]


def make_cfg(test: float = 0.3, eval_: float = 0.3, seed: int = 42) -> DataConfig:
    src: dict[str, Any] = {
        "abcd": {"role": "voice", "url": "https://example.com/abcd", "license": "MIT"},
        "twitter": {"role": "voice", "hf_id": "x/twitter"},
        "ubuntu": {"role": "voice", "hf_id": "x/ubuntu"},
        "xlam": {"role": "base", "hf_id": "x/xlam"},
        "bitext": {"role": "negative", "hf_id": "x/bitext"},
    }
    return DataConfig.model_validate(
        {
            "output_repo": "org/data",
            "sources": src,
            "score": {"judge": {"backend": "anthropic", "model": "m"}},
            "split": {"test": test, "eval": eval_, "seed": seed},
        }
    )


def load_convs() -> list[Conversation]:
    lines = (FIXTURES / "format_input.jsonl").read_text().splitlines()
    return [Conversation.model_validate_json(ln) for ln in lines]


def run(
    convs: list[Conversation] | None = None, cfg: DataConfig | None = None
) -> tuple[FormattedDataset, FormatReport]:
    rep = FormatReport()
    ds = format_dataset(
        convs or load_convs(), cfg or make_cfg(), eval_version=1, persona=PERSONA, report=rep
    )
    return ds, rep


BRAND_SYSTEM = {
    "abcd": "You are a customer support agent for an online clothing retailer, chatting with a "
    "customer on web chat.",
    "ubuntu": "You are a customer support agent for the Ubuntu community, chatting with a "
    "customer on the Ubuntu IRC help channel.",
}


FORMER_NEUTRAL = "You are a customer support agent chatting with a customer."


def conv_of(row_id: str) -> str:
    return row_id.split("#", 1)[0]


def mk(cid: str, *turns: tuple[str, str], source: str = "abcd", **kw: Any) -> Conversation:
    return Conversation.model_validate(
        {
            "conversation_id": f"{source}:{cid}",
            "source": source,
            "license": "MIT",
            "language": "en",
            "turns": [{"role": r, "text": t} for r, t in turns],
            **kw,
        }
    )


# --- split -----------------------------------------------------------------------------------


def test_no_conversation_in_more_than_one_split() -> None:
    ds, _ = run()
    seen: dict[str, str] = {}
    groups: dict[str, list[Any]] = {
        "train": [*ds.sft_train, *ds.opsd_voice, *ds.opsd_base],
        "test": list(ds.sft_test),
        "eval": list(ds.eval_items),
    }
    for split, rows in groups.items():
        for r in rows:
            assert seen.setdefault(conv_of(r.id), split) == split
    assert set(seen.values()) == {"train", "test", "eval"}


def test_split_counts_cover_every_conversation_once() -> None:
    ds, rep = run()
    assert sum(sum(v.values()) for v in ds.split_counts.values()) == len(load_convs())
    assert sum(rep.conversations.values()) == rep.seen == len(load_convs())


def test_dialogue_key_groups_share_a_split() -> None:
    cfg = make_cfg().split
    by_key: dict[str, set[str]] = {}
    for c in load_convs():
        if c.source == "ubuntu":
            key = str((c.meta or {})["dialogue_key"])
            by_key.setdefault(key, set()).add(split_of(c, cfg))
    assert all(len(s) == 1 for s in by_key.values())
    # the key, not the id, decides: same key, different ids -> same split for any seed
    for seed in range(20):
        sc = SplitConfig(test=0.3, eval=0.3, seed=seed)
        a = mk("a", ("customer", "x"), ("agent", "y"), source="ubuntu", meta={"dialogue_key": "k"})
        b = mk("b", ("customer", "x"), ("agent", "y"), source="ubuntu", meta={"dialogue_key": "k"})
        assert split_of(a, sc) == split_of(b, sc)


def test_split_fractions_roughly_hold() -> None:
    sc = SplitConfig(test=0.1, eval=0.2, seed=1)
    counts = {"train": 0, "test": 0, "eval": 0}
    for i in range(4000):
        counts[split_of(mk(str(i), ("customer", "a"), ("agent", "b")), sc)] += 1
    assert abs(counts["eval"] / 4000 - 0.2) < 0.03
    assert abs(counts["test"] / 4000 - 0.1) < 0.03


def test_seed_changes_the_split() -> None:
    convs = [mk(str(i), ("customer", "a"), ("agent", "b")) for i in range(200)]
    a = [split_of(c, SplitConfig(seed=1, test=0.3, eval=0.3)) for c in convs]
    b = [split_of(c, SplitConfig(seed=2, test=0.3, eval=0.3)) for c in convs]
    assert a != b


# --- SFT -------------------------------------------------------------------------------------


def test_sft_rows_shape() -> None:
    ds, _ = run()
    rows = ds.sft_train + ds.sft_test
    assert rows
    for r in rows:
        # plain SFT rows carry the per-source brand prompt (spec 2.6); fixture twitter rows have
        # no meta.company, so they fall back to the neutral prompt
        want = BRAND_SYSTEM.get(r.source, student_system())
        assert r.messages[0].role == "system" and r.messages[0].content == want, r.id
        assert r.messages[1].role == "user"
        assert r.messages[-1].role == "assistant" and r.messages[-1].content.strip()
        assert all(m.role != "system" for m in r.messages[1:])
        dumped = r.model_dump(mode="json", exclude_none=True)
        assert not {"reasoning", "reasoning_content", "thinking"} & dumped.keys()
        assert r.source in {"abcd", "twitter", "ubuntu"}


def test_sft_skips_macro_empty_and_action_only_targets() -> None:
    macro = mk(
        "m",
        ("customer", "hello"),
        ("agent", "Generic template."),
        ("customer", "ok"),
        ("agent", "A real answer."),
        meta={"macro_turns": [1]},
    )
    action = Conversation(
        conversation_id="abcd:act",
        source="abcd",
        license="MIT",
        language="en",
        turns=[
            Turn(role="customer", text="hi"),
            Turn(role="agent", text="", action={"name": "pull-up-account"}),
            Turn(role="agent", text="Done, what next?"),
        ],
    )
    rep = FormatReport()
    rows = sft_rows(macro, rep)
    assert [r.id for r in rows] == ["abcd:m#3"]
    # the macro turn stays as context
    assert any(m.content == "Generic template." for m in rows[0].messages)
    assert [r.id for r in sft_rows(action, rep)] == ["abcd:act#2"]
    assert rep.skipped["macro_target"] == 1 and rep.skipped["empty_target"] == 1


def test_history_starts_with_customer_and_merges() -> None:
    turns = [
        Turn(role="agent", text="Hi!"),
        Turn(role="tool", text="before any customer message"),
        Turn(role="customer", text="one"),
        Turn(role="customer", text="two"),
        Turn(role="tool", text="{}"),
        Turn(role="agent", text="reply"),
    ]
    msgs = history_messages(turns)
    assert [(m.role, m.content) for m in msgs] == [
        ("system", student_system()),
        ("user", "one\ntwo"),
        ("tool_call", '{"arguments": {}, "name": "support-action"}'),
        ("tool", "{}"),
        ("assistant", "reply"),
    ]


def _action_turn(text: str, name: str, *values: str) -> Turn:
    return Turn(role="tool", text=text, action={"name": name, "values": list(values)})


def test_result_after_a_customer_message_reaches_the_model() -> None:
    """abcd:1780#14: the reply states an outcome only the action shows."""
    conv = Conversation(
        conversation_id="abcd:cancel",
        source="abcd",
        license="MIT",
        language="en",
        turns=[
            Turn(role="customer", text="Yes"),
            _action_turn("Order has been updated.", "update-order", "cancel order", " "),
            _action_turn("Sanchez pulled up.", "pull-up-Sanchez", "Daisy"),
            Turn(role="agent", text="I was able to process the cancellation."),
        ],
    )
    row = sft_rows(conv, FormatReport())[0]
    assert [m.role for m in row.messages[1:]] == [
        "user",
        *("tool_call", "tool") * 2,
        "assistant",
    ]
    calls = [json.loads(m.content) for m in row.messages if m.role == "tool_call"]
    assert calls == [
        {"name": "update-order", "arguments": {"values": ["cancel order"]}},
        {"name": "support-action", "arguments": {"values": ["Daisy"]}},
    ]
    assert voice_eval_items(conv, FormatReport())[0].context == row.messages[:-1]


def test_no_tool_result_is_lost() -> None:
    for conv in load_convs():
        first = next((i for i, t in enumerate(conv.turns) if t.role == "customer"), None)
        if first is None:
            continue
        want = [t.text.strip() for t in conv.turns[first:] if t.role == "tool" and t.text.strip()]
        got = [m.content for m in history_messages(conv.turns) if m.role == "tool"]
        assert got == want, conv.conversation_id


def test_sft_rows_carry_license_and_score() -> None:
    ds, _ = run()
    lic = {r.source: r.license for r in ds.sft_train + ds.sft_test}
    assert lic["twitter"] == "CC-BY-NC-SA-4.0" and lic["ubuntu"] == "unknown"


def test_turn_scores_per_turn_and_low_score_filter() -> None:
    c = mk(
        "s",
        ("customer", "a"),
        ("agent", "b"),
        ("customer", "c"),
        ("agent", "d"),
        ("customer", "e"),
        ("agent", "f"),
        meta={"turn_scores": {"1": 0.9, "3": 0.3}},
    )
    rep = FormatReport()
    rows = sft_rows(c, rep, 0.6)
    assert [(r.id, r.score) for r in rows] == [("abcd:s#1", 0.9)]
    assert rep.skipped["low_score_target"] == 1
    assert rep.skipped["unscored_target"] == 1
    # the low-score turn stays as context of the later row
    # no threshold: no low-score filter, but the unscored turn (#5) is still not a target
    assert [r.id for r in sft_rows(c, FormatReport())] == ["abcd:s#1", "abcd:s#3"]


def _scored(meta: dict[str, object]) -> Conversation:
    return mk(
        "h",
        ("customer", "a"),
        ("agent", "b"),
        ("customer", "c"),
        ("agent", "d"),
        ("customer", "e"),
        ("agent", "f"),
        meta=meta,
    )


def test_hard_flag_turn_is_not_a_target_and_unscored_is_skipped() -> None:
    c = _scored({"turn_scores": {"3": 0.9}, "hard_flag_turns": [1]})
    rep = FormatReport()
    rows = sft_rows(c, rep, 0.6)
    assert [(r.id, r.score) for r in rows] == [("abcd:h#3", 0.9)]
    assert rep.skipped["hard_flag_target"] == 1
    assert rep.skipped["unscored_target"] == 1  # turn 5 is absent from turn_scores
    # the flagged turn stays as context of the later row
    assert any(m.content == "b" for m in rows[0].messages)


def test_hard_flag_is_skipped_at_min_score_zero_and_without_threshold() -> None:
    c = _scored({"turn_scores": {"3": 0.1, "5": 0.0}, "hard_flag_turns": [1]})
    assert [r.id for r in sft_rows(c, FormatReport(), 0.0)] == ["abcd:h#3", "abcd:h#5"]
    assert [r.id for r in sft_rows(c, FormatReport())] == ["abcd:h#3", "abcd:h#5"]


def test_hard_flag_only_meta_still_means_scored() -> None:
    c = _scored({"hard_flag_turns": [1]})
    assert sft_rows(c, FormatReport(), 0.0) == []  # nothing scored: all unscored or flagged


def test_conversation_without_score_meta_keeps_its_targets() -> None:
    for meta in (None, {}, {"macro_turns": [1]}):
        rows = sft_rows(_scored(meta or {}), FormatReport(), 0.6)  # type: ignore[arg-type]
        expected = ["abcd:h#3", "abcd:h#5"] if meta else ["abcd:h#1", "abcd:h#3", "abcd:h#5"]
        assert [r.id for r in rows] == expected
        assert all(r.score is None for r in rows)


def test_post_action_reply_is_a_target() -> None:
    c = mk(
        "p",
        ("customer", "where is it"),
        ("agent", "checking"),
        ("tool", "carrier: shipped"),
        ("agent", "it shipped today"),
        ("tool", "orphan"),
    )
    rows = sft_rows(c, FormatReport())
    assert [r.id for r in rows] == ["abcd:p#1", "abcd:p#3"]
    roles = [m.role for m in rows[1].messages]
    assert roles == ["system", "user", "assistant", "tool_call", "tool", "assistant"]
    assert rows[1].messages[-1].content == "it shipped today"


def test_opsd_prompt_skipped_before_unusable_reply() -> None:
    def prompts(t1: str = "b", meta: dict[str, Any] | None = None) -> int:
        c = mk("o", ("customer", "a"), ("agent", t1), ("customer", "c"), ("agent", "d"), meta=meta)
        return len(opsd_voice_rows(c, PERSONA, FormatReport(), 0.6))

    assert prompts() == 2
    assert prompts(t1="") == 1
    assert prompts(meta={"macro_turns": [1]}) == 1
    assert prompts(meta={"turn_scores": {"1": 0.9, "3": 0.1}}) == 1
    assert prompts(meta={"turn_scores": {"1": 0.9}}) == 1  # turn 3 is unscored: no prompt for it


# --- OPSD ------------------------------------------------------------------------------------


def test_opsd_voice_has_teacher_prompt_and_no_gold_reply() -> None:
    ds, _ = run()
    convs = {c.conversation_id: c for c in load_convs()}
    assert ds.opsd_voice
    for r in ds.opsd_voice:
        assert r.teacher_id == "voice" and r.tools is None
        assert r.messages[-1].role == "user"
        assert r.teacher_prompt is not None and PERSONA in r.teacher_prompt
        assert r.messages[-1].content in r.teacher_prompt
        conv = convs[conv_of(r.id)]
        i = int(r.id.split("#")[1])
        gold = conv.turns[i + 1].text
        earlier = [t.text for t in conv.turns[: i + 1]]
        if gold not in earlier:
            assert gold not in json.dumps(r.model_dump(mode="json"))
        assert PERSONA not in json.dumps([m.model_dump() for m in r.messages])
        # OPSD voice rows carry the same per-source prompt as plain SFT (spec 2.6, v3d)
        assert r.messages[0].role == "system"
        assert r.messages[0].content == student_system_for(conv.source, conv.meta)


def test_opsd_base_rows_have_tools_and_no_answers() -> None:
    ds, _ = run()
    assert ds.opsd_base
    for r in ds.opsd_base:
        assert r.teacher_id == "base" and r.teacher_prompt is None
        assert [m.role for m in r.messages] == ["user"]
        assert r.tools and r.tools[0]["type"] == "function"
        assert "arguments" not in json.dumps(r.model_dump(mode="json"))
        assert r.license == "CC-BY-4.0"


def test_to_swift_tool() -> None:
    tool = {
        "name": "w",
        "description": "d",
        "parameters": {
            "city": {"type": "str"},
            "ids": {"type": "List[int]"},
            "n": {"type": "int", "default": 1},
            "x": {"type": "weird"},
        },
    }
    fn = to_swift_tool(tool)["function"]
    assert fn["name"] == "w"
    p = fn["parameters"]
    assert p["type"] == "object" and p["required"] == ["city", "ids", "x"]
    assert p["properties"]["city"]["type"] == "string"
    assert p["properties"]["ids"]["type"] == "array"
    assert p["properties"]["n"] == {"type": "integer", "default": 1}
    assert p["properties"]["x"]["type"] == "weird"


def test_mix_counts() -> None:
    w = {"voice": 0.7, "base": 0.3}
    assert mix_counts({"voice": 70, "base": 100}, w) == {"voice": 70, "base": 30}
    assert mix_counts({"voice": 10, "base": 100}, w) == {"voice": 10, "base": 4}
    assert mix_counts({"voice": 5, "base": 0}, w) == {"voice": 0, "base": 0}
    assert mix_counts({"voice": 5, "base": 5}, {"voice": 1.0, "base": 0.0}) == {
        "voice": 5,
        "base": 0,
    }


def test_empty_weighted_source_fails_the_build() -> None:
    no_base = [c for c in load_convs() if c.source != "xlam"]
    with pytest.raises(MixError, match=r"\['base'\]"):
        run(no_base)
    only_base = [c for c in load_convs() if c.source == "xlam"]
    with pytest.raises(MixError, match=r"\['voice'\]"):
        run(only_base)
    ds = format_dataset([], make_cfg(), eval_version=1, persona=PERSONA, report=FormatReport())
    # nothing at all: empty files, no error
    assert ds.opsd_voice == [] and ds.opsd_base == []


def test_non_strict_mix_records_the_empty_source_instead_of_raising() -> None:
    no_base = [c for c in load_convs() if c.source != "xlam"]
    ds = format_dataset(
        no_base,
        make_cfg(),
        eval_version=1,
        persona=PERSONA,
        report=FormatReport(),
        strict_mix=False,
    )
    assert ds.mix["empty_sources"] == ["base"] and ds.opsd_base == [] and ds.opsd_voice == []


def test_mix_applied_and_recorded() -> None:
    ds, _ = run()
    m = ds.mix
    assert m["actual"] == {"voice": len(ds.opsd_voice), "base": len(ds.opsd_base)}
    assert m["actual"]["voice"] <= m["available"]["voice"]
    assert m["actual"]["base"] <= m["available"]["base"]
    share = m["actual"]["voice"] / (m["actual"]["voice"] + m["actual"]["base"])
    assert share == pytest.approx(0.7, abs=0.08)


def test_mix_sampling_is_seeded() -> None:
    cfg1 = make_cfg(test=0.05, eval_=0.05, seed=1)
    cfg2 = make_cfg(test=0.05, eval_=0.05, seed=2)
    a, _ = run(cfg=cfg1)
    b, _ = run(cfg=cfg1)
    c, _ = run(cfg=cfg2)
    assert [r.id for r in a.opsd_base] == [r.id for r in b.opsd_base]
    assert [r.id for r in a.opsd_base] != [r.id for r in c.opsd_base]


# --- eval ------------------------------------------------------------------------------------


def test_eval_items_cover_voice_tool_and_slop() -> None:
    ds, _ = run()
    assert {i.kind for i in ds.eval_items} == {"voice", "tool", "slop_negative"}
    for i in ds.eval_items:
        assert i.context[-1].role != "assistant" and i.reference.strip()
        if i.kind == "tool":
            assert i.expected_tool_call and i.expected_tool_call["calls"]
            assert i.id.startswith("xlam:")
        if i.kind == "slop_negative":
            assert i.id.startswith("bitext:") and "frustration" in i.reference
        if i.kind == "voice":
            assert i.id.split(":")[0] in {"abcd", "twitter", "ubuntu"}


def test_eval_items_carry_source_license_and_tools() -> None:
    ds, _ = run()
    convs = {c.conversation_id: c for c in load_convs()}
    for i in ds.eval_items:
        conv = convs[conv_of(i.id)]
        assert (i.source, i.license) == (conv.source, conv.license)
        if i.kind == "tool":
            assert i.tools and all(t["type"] == "function" for t in i.tools)
            assert i.tools[0]["function"]["name"] == "weather"
            assert i.expected_tool_call is not None and set(i.expected_tool_call) == {"calls"}
        else:
            assert i.tools is None
    by_kind = {i.kind: i.license for i in ds.eval_items}
    assert by_kind["tool"] == "CC-BY-4.0" and by_kind["slop_negative"] == "CDLA-Sharing-1.0"


def test_every_eval_context_starts_with_the_student_system_message() -> None:
    ds, _ = run()
    for i in ds.eval_items:
        # voice items: per-source prompt; tool and slop_negative items stay neutral (spec 2.6)
        want = (
            BRAND_SYSTEM.get(i.source, student_system()) if i.kind == "voice" else student_system()
        )
        assert (i.context[0].role, i.context[0].content) == ("system", want), i.id
    tool = next(i for i in ds.eval_items if i.kind == "tool")
    assert [m.role for m in tool.context] == ["system", "user"]
    # opsd/base rows stay without a system message (spec 2.6)
    assert all([m.role for m in r.messages] == ["user"] for r in ds.opsd_base)


@pytest.mark.parametrize(
    "answers",
    [
        [{"name": "weather"}],  # no arguments
        [{"name": "refund", "arguments": {}}],  # tool not offered
        [{"name": "weather", "arguments": "{}"}],  # arguments not an object
    ],
)
def test_tool_item_with_malformed_answers_is_skipped(answers: list[Any]) -> None:
    conv = mk("q", ("customer", "Weather in Paris?"), source="xlam")
    tool = {"name": "weather", "description": "d", "parameters": {"city": {"type": "str"}}}
    conv = conv.model_copy(update={"meta": {"tools": [tool], "answers": answers}})
    rep = FormatReport()
    assert tool_eval_item(conv, rep) is None
    assert rep.skipped["bad_answers"] == 1
    ok = conv.model_copy(
        update={"meta": {"tools": [tool], "answers": [{"name": "weather", "arguments": {}}]}}
    )
    assert tool_eval_item(ok, FormatReport()) is not None


def test_eval_items_skip_hard_flagged_and_unscored_turns() -> None:
    # no score threshold for eval, but hard-flagged and unscored turns are never items
    c = _scored({"turn_scores": {"3": 0.1}, "hard_flag_turns": [1]})
    rep = FormatReport()
    assert [i.id for i in voice_eval_items(c, rep)] == ["abcd:h#3"]
    assert rep.skipped["hard_flag_target"] == 1 and rep.skipped["unscored_target"] == 1
    neg = _scored({"turn_scores": {"1": 0.9}})
    neg = neg.model_copy(update={"conversation_id": "bitext:h", "source": "bitext"})
    assert [i.id for i in slop_eval_items(neg, FormatReport())] == ["bitext:h#1"]


def test_rescore_changes_eval_membership_and_is_refused(tmp_path: Path) -> None:
    """A judge refusal (turn missing from turn_scores) drops eval items: a new E is needed."""
    convs = load_convs()
    ds, _ = run(convs)
    write_dataset(ds, tmp_path)
    voice_eval = next(i for i in ds.eval_items if i.kind == "voice")
    target = conv_of(voice_eval.id)
    rescored = [
        c.model_copy(update={"meta": {**(c.meta or {}), "turn_scores": {}}})
        if c.conversation_id == target
        else c
        for c in convs
    ]
    other, _ = run(rescored)
    assert voice_eval.id not in {i.id for i in other.eval_items}
    with pytest.raises(FrozenEvalError):
        write_dataset(other, tmp_path)


def test_bitext_never_in_sft_or_opsd(tmp_path: Path) -> None:
    ds, _ = run()
    for r in [*ds.sft_train, *ds.sft_test, *ds.opsd_voice, *ds.opsd_base]:
        assert not r.id.startswith("bitext:") and r.source != "bitext"
    write_dataset(ds, tmp_path)
    for rel in ("sft/train.jsonl", "sft/test.jsonl", "opsd/voice.jsonl", "opsd/base.jsonl"):
        text = (tmp_path / rel).read_text()
        assert "bitext" not in text and "frustration" not in text


def test_eval_conversations_never_train() -> None:
    ds, _ = run()
    eval_ids = {conv_of(i.id) for i in ds.eval_items}
    train_ids = {conv_of(r.id) for r in ds.sft_train + ds.sft_test + ds.opsd_voice + ds.opsd_base}
    assert not eval_ids & train_ids


# --- determinism, writer, golden -------------------------------------------------------------


def test_deterministic_and_input_order_free(tmp_path: Path) -> None:
    convs = load_convs()
    write_dataset(run(convs)[0], tmp_path / "a")
    write_dataset(run(list(reversed(convs)))[0], tmp_path / "b")
    for rel in GOLD_FILES:
        assert (tmp_path / "a" / rel).read_bytes() == (tmp_path / "b" / rel).read_bytes()


def test_golden_files(tmp_path: Path) -> None:
    write_dataset(run()[0], tmp_path)
    if os.environ.get("UPDATE_GOLDEN"):
        for rel in GOLD_FILES:
            (GOLDEN / rel).parent.mkdir(parents=True, exist_ok=True)
            (GOLDEN / rel).write_bytes((tmp_path / rel).read_bytes())
    for rel in GOLD_FILES:
        assert (tmp_path / rel).read_text() == (GOLDEN / rel).read_text(), rel


def test_manifest_content(tmp_path: Path) -> None:
    ds, _ = run()
    man = write_dataset(ds, tmp_path)
    assert json.loads((tmp_path / "manifest.json").read_text()) == man
    assert man["seed"] == 42 and len(man["config_hash"]) == 12 and man["eval_version"] == 1
    assert man["files"]["sft/train.jsonl"]["rows"] == len(ds.sft_train)
    assert man["files"]["eval/eval-v1.jsonl"]["by_kind"]
    assert man["roles"]["bitext"] == "negative"
    assert man["licenses"]["twitter"] == ["CC-BY-NC-SA-4.0"]
    assert man["mix"]["actual"] == {"voice": len(ds.opsd_voice), "base": len(ds.opsd_base)}
    assert man["config_hash"] != run(cfg=make_cfg(seed=7))[0].config_hash
    assert man["student_system_sha256"] == student_system_sha256()
    assert man["files"]["eval/eval-v1.jsonl"]["by_source"]["xlam"] > 0


def test_every_written_row_validates(tmp_path: Path) -> None:
    write_dataset(run()[0], tmp_path)
    models: dict[str, Any] = {
        "sft/train.jsonl": SFTRow,
        "sft/test.jsonl": SFTRow,
        "opsd/voice.jsonl": OPSDRow,
        "opsd/base.jsonl": OPSDRow,
        "eval/eval-v1.jsonl": EvalItem,
    }
    for rel, model in models.items():
        for ln in (tmp_path / rel).read_text().splitlines():
            model.model_validate_json(ln)


def test_eval_is_frozen(tmp_path: Path) -> None:
    ds, _ = run()
    write_dataset(ds, tmp_path)
    write_dataset(ds, tmp_path)  # identical rewrite is fine
    other, _ = run(cfg=make_cfg(seed=7))
    with pytest.raises(FrozenEvalError):
        write_dataset(other, tmp_path)


def test_unknown_source_is_an_error() -> None:
    cfg = make_cfg()
    cfg.sources.pop("abcd")
    with pytest.raises(ValueError, match="abcd"):
        run(cfg=cfg)


def test_report_metrics() -> None:
    _, rep = run()
    m = rep.as_metrics()
    assert m["format.seen"] == len(load_convs())
    assert m["format.rows.sft/train.jsonl"] > 0
    assert m.get("format.skipped.macro_target", 0) >= 0
    assert all(isinstance(v, int | float) for v in m.values())


def test_load_persona_strips_comment(tmp_path: Path) -> None:
    p = tmp_path / "persona.md"
    p.write_text("<!-- hidden -->\nBe brief.\n")
    assert load_persona(p) == "Be brief."
    assert "<!--" not in load_persona(Path(__file__).parents[2] / "resources" / "persona.md")


def test_slop_negative_items_keep_short_replies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clean_mod, "MIN_AGENT_WORDS", 2)
    c = mk("n", ("customer", "where is my refund"), ("agent", "Soon."))
    c = c.model_copy(update={"source": "bitext", "conversation_id": "bitext:n"})
    rep = FormatReport()
    assert [i.kind for i in slop_eval_items(c, rep)] == ["slop_negative"]
    assert not rep.skipped
    assert sft_rows(c.model_copy(update={"source": "abcd"}), rep) == []
    assert rep.skipped["short_target"] == 1


# --- SFT tool rows (task 3.2) -----------------------------------------------------------------

from cx_voice.data import format as fmt  # noqa: E402

WEATHER = {"name": "weather", "description": "d", "parameters": {"city": {"type": "str"}}}


def _xlam(cid: str, query: str, city: str = "Paris") -> Conversation:
    conv = mk(cid, ("customer", query), source="xlam")
    answers = [{"name": "weather", "arguments": {"city": city}}]
    return conv.model_copy(update={"meta": {"tools": [WEATHER], "answers": answers}})


def _with_share(share: float) -> DataConfig:
    dump = make_cfg().model_dump(mode="json")
    dump["mix"]["sft"] = {"base": share}
    return DataConfig.model_validate(dump)


def test_default_share_writes_no_sft_base_and_no_mix_key() -> None:
    ds, rep = run()
    assert fmt.SFT_BASE not in fmt._files(ds) and "sft" not in ds.mix
    assert not any(k.startswith("sft_base") for k in rep.skipped)


def test_sft_tool_row_shape() -> None:
    row = fmt.sft_tool_row(_xlam("t1", "Weather in Paris?"), FormatReport())
    assert row is not None and row.tools and row.tools[0]["function"]["name"] == "weather"
    assert [m.role for m in row.messages] == ["system", "user", "tool_call"]
    assert row.messages[0].content == student_system() == FORMER_NEUTRAL  # tool rows: neutral
    assert json.loads(row.messages[-1].content) == {
        "arguments": {"city": "Paris"},
        "name": "weather",
    }
    bad = _xlam("t2", "Weather?").model_copy(
        update={"meta": {"tools": [WEATHER], "answers": [{"name": "nope", "arguments": {}}]}}
    )
    rep = FormatReport()
    assert fmt.sft_tool_row(bad, rep) is None and rep.skipped["sft_base_bad_answers"] == 1


WORDS = ["apple", "river", "garden", "violet", "copper", "lantern", "meadow", "harbor"]


def _distinct_xlam_queries() -> list[Conversation]:
    """The fixture's xLAM queries differ only in a number, so every train one is a near-duplicate
    of an eval one; give each a distinct query so the guard keeps them."""
    out = []
    for c in load_convs():
        if c.source == "xlam":
            n = int(c.conversation_id.split("q")[-1])
            text = f"Forecast for the {WORDS[n % 8]} {WORDS[(n // 8) % 8]} district {n}?"
            c = c.model_copy(update={"turns": [c.turns[0].model_copy(update={"text": text})]})
        out.append(c)
    return out


def test_fixture_queries_are_all_near_duplicates_so_a_full_build_fails() -> None:
    with pytest.raises(MixError, match="no tool rows are left"):
        run(cfg=_with_share(0.5))
    rep = FormatReport()  # a pilot build (strict_mix=False) records it instead
    ds = format_dataset(
        load_convs(),
        _with_share(0.5),
        eval_version=1,
        persona=PERSONA,
        report=rep,
        strict_mix=False,
    )
    assert ds.sft_base == [] and ds.mix["sft"]["excluded_near_dup_eval"] > 0
    assert ds.mix["sft"]["excluded_near_dup_eval"] == ds.mix["sft"]["available"]


def test_share_builds_train_split_tool_rows_and_records_the_mix() -> None:
    convs = _distinct_xlam_queries()
    ds, _ = run(convs, cfg=_with_share(0.5))
    cfg = make_cfg()
    by_id = {c.conversation_id: c for c in convs}
    assert ds.sft_base and fmt.SFT_BASE in fmt._files(ds)
    for r in ds.sft_base:
        assert split_of(by_id[r.id], cfg.split) == "train" and r.source == "xlam"
        SFTRow.model_validate(r.model_dump(mode="json"))
    tool_eval = {i.id for i in ds.eval_items if i.kind == "tool"}
    assert not tool_eval & {r.id for r in ds.sft_base}
    m = ds.mix["sft"]
    assert m["base_share"] == 0.5 and m["actual"] == len(ds.sft_base)
    assert m["target"] == min(m["available"] - m["excluded_near_dup_eval"], len(ds.sft_train))
    assert [r.id for r in ds.sft_base] == sorted(r.id for r in ds.sft_base)
    again, _ = run(_distinct_xlam_queries(), cfg=_with_share(0.5))
    assert [r.id for r in again.sft_base] == [r.id for r in ds.sft_base]  # seeded


def test_near_duplicate_eval_queries_are_excluded() -> None:
    guard = fmt._EvalQueries(["Generate the first 10 Fibonacci numbers.", "Weather in Paris?"])
    assert guard.near("weather in paris")  # punctuation and case
    assert guard.near("Generate the first 12 Fibonacci numbers!")  # digits normalised
    assert guard.near("Please generate the first 10 Fibonacci numbers.")  # shingle Jaccard
    assert not guard.near("Convert 10 USD to EUR at today's rate.")


def _ds_with(n_train: int, opsd_ids: set[str], eval_ids: set[str] = frozenset()) -> Any:
    ds = fmt.FormattedDataset(1, 42, "h")
    ds.sft_train = [object()] * n_train  # type: ignore[list-item]
    ds.opsd_base = [
        OPSDRow.model_validate(
            {
                "id": i,
                "source": "xlam",
                "license": "x",
                "messages": [{"role": "user", "content": "q"}],
                "teacher_id": "base",
                "tools": [{"type": "function", "function": {"name": "weather"}}],
            }
        )
        for i in opsd_ids
    ]
    ds.eval_items = [
        EvalItem.model_validate(
            {
                "id": i,
                "source": "xlam",
                "license": "x",
                "context": [{"role": "user", "content": "q"}],
                "reference": "[]",
                "kind": "tool",
                "tools": [{"type": "function", "function": {"name": "weather"}}],
                "expected_tool_call": {"calls": [{"name": "weather", "arguments": {}}]},
            }
        )
        for i in eval_ids
    ]
    return ds


def _rows(n: int) -> list[SFTRow]:
    out = []
    for i in range(n):
        row = fmt.sft_tool_row(
            _xlam(f"r{i:02d}", f"Weather in city number {i} please"), FormatReport()
        )
        assert row is not None
        out.append(row)
    return out


def test_sft_mix_count_prefers_rows_not_in_opsd_base() -> None:
    rows = _rows(20)
    in_opsd = {r.id for r in rows[:15]}
    ds = _ds_with(45, in_opsd)
    fmt._apply_sft_mix(ds, _with_share(0.1), rows, [])
    assert len(ds.sft_base) == 5  # round(0.1 / 0.9 * 45)
    assert not {r.id for r in ds.sft_base} & in_opsd  # the 5 fresh rows
    ds = _ds_with(90, in_opsd)
    fmt._apply_sft_mix(ds, _with_share(0.1), rows, [])
    assert len(ds.sft_base) == 10 and len({r.id for r in ds.sft_base} - in_opsd) == 5
    assert ds.mix["sft"]["not_in_opsd_base"] == 5


def test_sft_mix_refuses_an_eval_overlap() -> None:
    rows = _rows(3)
    ds = _ds_with(100, set(), eval_ids={rows[0].id})
    with pytest.raises(fmt.MixError, match="overlap"):
        fmt._apply_sft_mix(ds, _with_share(0.5), rows, [])


def test_sft_mix_error_names_a_zero_formula() -> None:
    rows = _rows(3)
    ds = _ds_with(4, set())  # round(0.1 / 0.9 * 4) == 0
    with pytest.raises(fmt.MixError, match="too few sft/train rows"):
        fmt._apply_sft_mix(ds, _with_share(0.1), rows, [])
    ds = _ds_with(90, set())
    fmt._apply_sft_mix(ds, _with_share(0.1), rows, [])
    assert ds.mix["sft"]["requested"] == 10 and ds.mix["sft"]["actual"] == 3  # shortfall shows


# --- per-source brand prompt (spec 2.6) --------------------------------------------------------


def _twitter(cid: str, **meta: Any) -> Conversation:
    return mk(
        cid,
        ("customer", "my order is late"),
        ("agent", "Sorry about that, checking now."),
        source="twitter",
        meta=meta,
    )


def test_twitter_prompt_follows_the_company_handle() -> None:
    known = fmt.sft_rows(_twitter("k", company="AmazonHelp"), FormatReport())
    unknown = fmt.sft_rows(_twitter("u", company="NoSuchHandle"), FormatReport())
    empty = fmt.sft_rows(_twitter("e", company=""), FormatReport())
    absent = fmt.sft_rows(_twitter("a"), FormatReport())
    assert known[0].messages[0].content == (
        "You are a customer support agent for Amazon, chatting with a customer on Twitter."
    )
    for rows in (unknown, empty, absent):
        assert rows[0].messages[0].content == FORMER_NEUTRAL


def test_report_counts_rows_by_system_prompt() -> None:
    rep = FormatReport()
    fmt.sft_rows(_twitter("k", company="AmazonHelp"), rep)
    fmt.sft_rows(_twitter("u", company="NoSuchHandle"), rep)
    fmt.voice_eval_items(_twitter("k2", company="AmazonHelp"), rep)
    assert rep.system_prompts == {
        "sft.twitter.brand": 1,
        "sft.twitter.neutral": 1,
        "twitter_unknown_brand": 1,
        "eval.twitter.brand": 1,
    }
    assert rep.as_metrics()["format.system_prompt.twitter_unknown_brand"] == 1


def test_sft_voice_eval_and_opsd_rows_carry_the_brand_text_slop_stays_neutral() -> None:
    ds, rep = run()
    assert {r.messages[0].content for r in ds.sft_train + ds.sft_test if r.source == "abcd"} == {
        BRAND_SYSTEM["abcd"]
    }
    assert {r.messages[0].content for r in ds.opsd_voice if r.source == "abcd"} == {
        BRAND_SYSTEM["abcd"]
    }
    want: Counter[str] = Counter()
    for r in ds.opsd_voice:
        kind = "neutral" if r.messages[0].content == FORMER_NEUTRAL else "brand"
        want[f"opsd.{r.source}.{kind}"] += 1
    assert want and {k: v for k, v in rep.system_prompts.items() if k.startswith("opsd.")} == want
    slop = [i for i in ds.eval_items if i.kind == "slop_negative"]
    assert slop and {i.context[0].content for i in slop} <= {FORMER_NEUTRAL}
    assert rep.system_prompts["sft.abcd.brand"] > 0 and rep.system_prompts["eval.abcd.brand"] > 0
    assert "sft.xlam.neutral" not in rep.system_prompts  # tool rows are built elsewhere


def test_student_system_for_matches_the_rows() -> None:
    assert student_system_for("abcd", None) == BRAND_SYSTEM["abcd"]


# --- twitter tail sign-offs (spec 2.6) -----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("We can help! ^Madison", "We can help!"),
        ("Please DM us ASAP. *ValerieP", "Please DM us ASAP."),
        ("Check the towers. *JonSimmons", "Check the towers."),
        ("Hi there ^Steph", "Hi there"),
        ("Sorry! ^AB  ", "Sorry!"),
        ("Try again. *Sam.", "Try again."),
        ("Try again. ^AB *CD", "Try again."),
        ("^Name", ""),
        ("Thanks *so* much", "Thanks *so* much"),
        ("Thanks *so", "Thanks *so"),
        ("it costs 5*3", "it costs 5*3"),
        ("ok ^^", "ok ^^"),
        ("Glad to help :)", "Glad to help :)"),
        ("Sending *hugs*", "Sending *hugs*"),
        ("Mid ^Name text continues", "Mid ^Name text continues"),
        ("a*Name", "a*Name"),
    ],
)
def test_strip_tail_signoff(text: str, want: str) -> None:
    assert fmt.strip_tail_signoff(text) == want


def test_twitter_signoffs_go_from_targets_and_history_and_are_counted() -> None:
    conv = mk(
        "s",
        ("customer", "my order is late"),
        ("agent", "Sorry about that, checking now. ^Madison"),
        ("customer", "any news on it today?"),
        ("agent", "It ships today and arrives tomorrow. *ValerieP"),
        source="twitter",
        meta={"company": "AmazonHelp"},
    )
    rep = FormatReport()
    rows = fmt.sft_rows(conv, rep)
    assert [r.messages[-1].content for r in rows] == [
        "Sorry about that, checking now.",
        "It ships today and arrives tomorrow.",
    ]
    assert rows[1].messages[2].content == "Sorry about that, checking now."  # history too
    assert rep.system_prompts["twitter_signoff_turns.sft"] == 2
    assert rep.system_prompts["twitter_signoff_targets.sft"] == 2
    items = fmt.voice_eval_items(conv, rep)
    assert items[1].reference == "It ships today and arrives tomorrow."
    assert items[1].context[2].content == "Sorry about that, checking now."
    assert rep.system_prompts["twitter_signoff_turns.eval"] == 2
    assert rep.system_prompts["twitter_signoff_targets.eval"] == 2


def test_signoff_only_reply_is_skipped_as_empty_and_other_sources_untouched() -> None:
    rep = FormatReport()
    only = mk("o", ("customer", "hello"), ("agent", "^Name"), source="twitter")
    assert fmt.sft_rows(only, rep) == [] and rep.skipped["empty_target"] == 1
    abcd = mk("a", ("customer", "hello"), ("agent", "We can help! ^Madison"), source="abcd")
    row = fmt.sft_rows(abcd, FormatReport())[0]
    assert row.messages[-1].content == "We can help! ^Madison"


def test_opsd_voice_rows_get_brand_prompt_and_lose_twitter_signoffs() -> None:
    tw = mk(
        "t",
        ("customer", "hello there"),
        ("agent", "We can help! ^Madison"),
        ("customer", "thanks, one more thing"),
        ("agent", "Sure thing, on it. *Sam"),
        source="twitter",
        meta={"company": "AmazonHelp"},
    )
    rep = FormatReport()
    rows = fmt.opsd_voice_rows(tw, PERSONA, rep)
    assert [r.id.split("#")[1] for r in rows] == ["0", "2"]
    brand = "You are a customer support agent for Amazon, chatting with a customer on Twitter."
    for r in rows:
        assert r.messages[0] == Message(role="system", content=brand)
        assert not any("^Madison" in m.content or "*Sam" in m.content for m in r.messages)
        # teacher view = same messages, last user replaced: it keeps the brand system message
        assert r.teacher_prompt is not None and PERSONA in r.teacher_prompt
        assert brand not in r.teacher_prompt
    assert rows[1].messages[2].content == "We can help!"  # history lost its sign-off
    assert rep.system_prompts["twitter_signoff_turns.opsd"] == 2
    # unknown handle: neutral; other sources keep their text (no sign-off strip)
    unk = fmt.opsd_voice_rows(tw.model_copy(update={"meta": {}}), PERSONA, FormatReport())
    assert {r.messages[0].content for r in unk} == {FORMER_NEUTRAL}
    ab = mk(
        "a",
        ("customer", "hello"),
        ("agent", "We can help! ^Madison"),
        ("customer", "and then what?"),
        ("agent", "Then it ships."),
        source="abcd",
    )
    abr = fmt.opsd_voice_rows(ab, PERSONA, FormatReport())
    assert abr[0].messages[0].content == BRAND_SYSTEM["abcd"]
    assert abr[1].messages[2].content == "We can help! ^Madison"


def test_opsd_skip_reads_the_original_reply_not_the_stripped_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # "Okay ^Madison" is two words; stripped it is "Okay", a short target. OPSD reads the
    # original reply, so the prompt stays (the pool does not move, v3d); SFT reads the
    # stripped target and skips it. The module fixture turns the short rule off: back on.
    monkeypatch.setattr(clean_mod, "MIN_AGENT_WORDS", 2)
    tw = mk("o", ("customer", "hello there"), ("agent", "Okay ^Madison"), source="twitter")
    assert len(fmt.opsd_voice_rows(tw, PERSONA, FormatReport())) == 1
    rep = FormatReport()
    assert fmt.sft_rows(tw, rep) == [] and rep.skipped["short_target"] == 1


def test_grounded_and_tool_rows_stay_neutral_after_opsd_change() -> None:
    from cx_voice.data import variants

    assert variants.history_messages is fmt.history_messages
    assert fmt.history_messages([])[0].content == FORMER_NEUTRAL  # variants' default call


def test_slop_negative_items_are_neutral_even_if_bitext_gets_an_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conv = mk("b", ("customer", "hello"), ("agent", "Thanks for contacting us."), source="bitext")
    monkeypatch.setattr(fmt, "student_system_for", lambda *a, **k: "BRAND")
    items = fmt.slop_eval_items(conv, FormatReport())
    assert items and items[0].context[0].content == FORMER_NEUTRAL


def test_signoff_targets_counted_only_for_emitted_rows() -> None:
    conv = mk(
        "c",
        ("customer", "my order is late"),
        ("agent", "Sorry about that. ^Madison"),
        ("customer", "any news on it today?"),
        ("agent", "^Madison"),
        source="twitter",
        meta={"company": "AmazonHelp"},
    )
    rep = FormatReport()
    assert len(fmt.sft_rows(conv, rep)) == 1
    assert rep.system_prompts["twitter_signoff_turns.sft"] == 2  # both turns changed
    assert rep.system_prompts["twitter_signoff_targets.sft"] == 1  # one row emitted


# --- twitter channel-move filter (task 2.6, v3c) ---------------------------------------------

_DM_CONV = (
    ("customer", "My order never came."),
    ("agent", "Please DM us your order number."),
    ("customer", "It is 12345."),
    ("agent", "Thanks, we are checking that for you now."),
)


def _dm_conv(source: str = "twitter") -> Conversation:
    return mk("dm", *_DM_CONV, source=source)


def _targets(rows: list[SFTRow]) -> list[str]:
    return [r.messages[-1].content for r in rows]


def test_channel_move_filter_drops_twitter_train_target() -> None:
    rep = FormatReport()
    rows = sft_rows(_dm_conv(), rep, drop_channel_move=True)
    assert _targets(rows) == ["Thanks, we are checking that for you now."]
    assert any("DM us" in m.content for m in rows[0].messages)  # DM turn stays as context
    assert rep.skipped["channel_move_target"] == 1
    assert rep.skipped["channel_move_target.twitter"] == 1


def test_channel_move_kept_without_flag_other_sources_and_in_test() -> None:
    rep = FormatReport()
    assert len(sft_rows(_dm_conv(), rep)) == 2  # test split: flag off
    assert len(sft_rows(_dm_conv("abcd"), rep, drop_channel_move=True)) == 2
    assert not rep.skipped["channel_move_target"]


@pytest.mark.parametrize("split", ["train", "test", "eval"])
def test_channel_move_filter_split_wiring(split: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import cx_voice.data.format as fmt

    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: split)
    rep = FormatReport()
    ds = format_dataset(
        [_dm_conv()], make_cfg(), eval_version=1, persona=PERSONA, report=rep, strict_mix=False
    )
    if split == "train":
        # v3c drops the DM target; v3g (B2B style) drops the reply after it too
        assert len(ds.sft_train) == 0
        # OPSD rows do not use the filter
        assert len(opsd_voice_rows(_dm_conv(), PERSONA, FormatReport())) == 2
        assert rep.skipped["channel_move_target.twitter"] == 1
        assert rep.skipped["channel_move_history.twitter"] == 1
    elif split == "test":
        assert len(ds.sft_test) == 2  # test split keeps the channel-move target
        assert not rep.skipped["channel_move_target"]
    else:
        assert len(ds.eval_items) == 2  # eval items keep the DM-target item
        assert any("DM us" in str(i.reference) for i in ds.eval_items)
        assert not rep.skipped["channel_move_target"]


# --- bare trailing agent names (task 1.2, dataset v3e) -----------------------------------------


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("Thanks, I will pass this on. Samantha", "Thanks, I will pass this on."),
        ("Sorry, that is not available today. Mary", "Sorry, that is not available today."),
        (
            "Hi Misty, glad you enjoyed it and thanks. Manuel",
            "Hi Misty, glad you enjoyed it and thanks.",
        ),
        ("Sorry about this! Ryan", "Sorry about this!"),
        ("Which store did you visit? Derek.", "Which store did you visit?"),
        ("We love it! Kimberly!", "We love it!"),
        ("You're welcomed .\nHabara", "You're welcomed ."),
        ("Checking on that now!\nNadia", "Checking on that now!"),
        ("Please wait for the update\nNadia", "Please wait for the update"),
        ("Passed on to the team. Kate B.", "Passed on to the team."),
        ("Passed on to the team. Anna Maria", "Passed on to the team."),
        ("Passed on to the team. Kate B", "Passed on to the team."),
        ("Passed on. Lydia ^JD", "Passed on."),
        ("We apologize for the delay.-Deborah", "We apologize for the delay."),
        ("Is this a Schultzton card?^Clarissa", "Is this a Schultzton card?"),
        ("Which store was it?-Gabby", "Which store was it?"),
        # negatives: not a name, or addresses the customer
        ("What is your membership level?\nHaha", "What is your membership level?\nHaha"),
        (
            "Wonderful. Keep washing those hands! Be Well!",
            "Wonderful. Keep washing those hands! Be Well!",
        ),
        ("You too!\nByebye!", "You too!\nByebye!"),
        ("Thank you. One moment.", "Thank you. One moment."),
        ("Have a great day Ms. Kelly!", "Have a great day Ms. Kelly!"),
        ("Have a great day. Ms Kelly", "Have a great day. Ms Kelly"),
        ("You get it, Steven. Happy Thanksgiving!", "You get it, Steven. Happy Thanksgiving!"),
        (
            "I will also send a link about best security practices.",
            "I will also send a link about best security practices.",
        ),
        ("Please DM us. Amazon", "Please DM us. Amazon"),
        ("Please DM us.\nDM", "Please DM us.\nDM"),
        ("Glad that worked. Thanks", "Glad that worked. Thanks"),
        ("Glad that worked. Customer Care", "Glad that worked. Customer Care"),
        ("It is on its way. Cheers!", "It is on its way. Cheers!"),
        ("See you on Monday. Enjoy", "See you on Monday. Enjoy"),
        ("Sorry. Merry Christmas", "Sorry. Merry Christmas"),
        ("Not on Windows. Windows", "Not on Windows. Windows"),
        ("It is working again.", "It is working again."),
        ("Lydia", "Lydia"),
        ("Done. Lydia and Sam", "Done. Lydia and Sam"),
        ("A long one. Abcdefghijklmnopq", "A long one. Abcdefghijklmnopq"),
    ],
)
def test_strip_tail_signoff_bare_names(text: str, want: str) -> None:
    got = fmt.strip_tail_signoff(text, bare_names=True)
    assert got == want
    assert fmt.strip_tail_signoff(got, bare_names=True) == got  # idempotent


def test_bare_names_are_off_by_default() -> None:
    assert fmt.strip_tail_signoff("Sorry about this. Ryan") == "Sorry about this. Ryan"


def _name_conv(source: str = "twitter") -> Conversation:
    return mk(
        "n",
        ("customer", "my order is late"),
        ("agent", "Sorry about that, checking now. Lydia"),
        ("customer", "any news on it today?"),
        ("agent", "It ships today and arrives tomorrow. Lydia"),
        source=source,
        meta={"company": "AmazonHelp"},
    )


def test_bare_names_go_from_sft_targets_and_history_only_when_asked() -> None:
    rep = FormatReport()
    rows = fmt.sft_rows(_name_conv(), rep, strip_names=True)
    assert _targets(rows) == [
        "Sorry about that, checking now.",
        "It ships today and arrives tomorrow.",
    ]
    assert rows[1].messages[2].content == "Sorry about that, checking now."
    assert rep.system_prompts["twitter_signoff_turns.sft"] == 2
    assert _targets(fmt.sft_rows(_name_conv(), FormatReport()))[0].endswith("now. Lydia")
    abcd = fmt.sft_rows(_name_conv("abcd"), FormatReport(), strip_names=True)
    assert _targets(abcd)[0].endswith("now. Lydia")  # twitter only


def test_bare_name_turn_that_becomes_short_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clean_mod, "MIN_AGENT_WORDS", 2)
    conv = mk("sh", ("customer", "hello"), ("agent", "Sorry! Lydia"), source="twitter")
    rep = FormatReport()
    assert fmt.sft_rows(conv, rep, strip_names=True) == []
    assert rep.skipped["short_target"] == 1


def test_bare_names_in_opsd_history_only_when_asked() -> None:
    conv = _name_conv()
    plain = fmt.opsd_voice_rows(conv, PERSONA, FormatReport())
    names = fmt.opsd_voice_rows(conv, PERSONA, FormatReport(), strip_names=True)
    assert plain[1].messages[2].content.endswith("now. Lydia")
    assert names[1].messages[2].content == "Sorry about that, checking now."
    assert [r.id for r in plain] == [r.id for r in names]  # the prompt pool does not move


@pytest.mark.parametrize("split", ["train", "test", "eval"])
def test_bare_names_split_wiring(split: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: split)
    ds = format_dataset(
        [_name_conv()], make_cfg(), eval_version=1, persona=PERSONA, strict_mix=False
    )
    if split == "train":
        assert ds.sft_train[0].messages[-1].content == "Sorry about that, checking now."
    elif split == "test":  # byte-identical to the previous dataset version
        assert ds.sft_test[0].messages[-1].content.endswith("now. Lydia")
    else:
        assert str(ds.eval_items[0].reference).endswith("now. Lydia")


@pytest.mark.parametrize(
    ("text", "want"),
    [
        # abbreviations are not sentence ends (item 2)
        ("We have a store in St. Louis", "We have a store in St. Louis"),
        ("The hike is on Mt. Rainier", "The hike is on Mt. Rainier"),
        ("Have a great day Ms. Kelly Smith", "Have a great day Ms. Kelly Smith"),
        ("Please ask Dr. Anna Jones!", "Please ask Dr. Anna Jones!"),
        ("Hi Mrs. Brown Smith", "Hi Mrs. Brown Smith"),
        ("Speak to Dr. Jones. Lydia", "Speak to Dr. Jones."),
        # a list or an introduction is not a signature (item 3)
        ("Your options are:\nUsing Internet", "Your options are:\nUsing Internet"),
        ("The choices:\n\nUsing Internet Explorer", "The choices:\n\nUsing Internet Explorer"),
        # at most one name per call, no cascade (item 4)
        ("Sorry! Karen. Lydia", "Sorry! Karen."),
        ("Okay. Karen. Lydia", "Okay. Karen."),
        # glued markers obey the stop list (item 5)
        ("Sorry about that!-Thanks", "Sorry about that!-Thanks"),
        ("Please reach out.-DM", "Please reach out.-DM"),
        ("Ask the store!/Help", "Ask the store!/Help"),
        # interjections (item 6)
        ("It shipped today. Yay", "It shipped today. Yay"),
        ("Fixed already! Wow", "Fixed already! Wow"),
        ("Glad it works. Nice", "Glad it works. Nice"),
        ("We will look at it. Lovely", "We will look at it. Lovely"),
        ("Right. Brilliant", "Right. Brilliant"),
        ("That is right. Agreed", "That is right. Agreed"),
        ("It is that. Indeed", "It is that. Indeed"),
        ("It is that. Exactly", "It is that. Exactly"),
        ("Did it go through? Yep", "Did it go through? Yep"),
        ("Did it go through? Yup", "Did it go through? Yup"),
        ("Did it go through? Nope", "Did it go through? Nope"),
        ("It broke again. Oops", "It broke again. Oops"),
        ("We will fix it. Promise", "We will fix it. Promise"),
        ("It is in hand. Gotcha", "It is in hand. Gotcha"),
        ("It is in hand. Np", "It is in hand. Np"),
    ],
)
def test_strip_tail_signoff_bare_names_negatives(text: str, want: str) -> None:
    assert fmt.strip_tail_signoff(text, bare_names=True) == want


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("No. Lydia", "No."),
        ("Will do. No. Lydia", "Will do. No."),
        ("Sorry about that. Lydia.-JD", "Sorry about that."),
        ("Sorry! Karen. Lydia", "Sorry! Karen."),
        ("Sorry! Karen. Lydia.-JD", "Sorry! Karen."),
        ("Sorry about that!-Thanks", "Sorry about that!-Thanks"),
        ("Thanks Mr Smith\nLydia", "Thanks Mr Smith"),
        ("Thanks Mr Smith.\nLydia", "Thanks Mr Smith."),
        ("Thanks Mr Smith", "Thanks Mr Smith"),
    ],
)
def test_strip_tail_signoff_bare_names_review_nits(text: str, want: str) -> None:
    assert fmt.strip_tail_signoff(text, bare_names=True) == want


# --- secret asks: rows dropped, never rewritten, every split (task 1.6, v3f -> v3j) -------------

_PIN_CONV = (
    ("customer", "I forgot my password."),
    ("agent", "Sure, can I have your full name?"),
    ("customer", "Jo Lee"),
    ("agent", "Thanks Jo. I will need your PIN or the answer to your security question."),
    ("customer", "It is 1234."),
    ("agent", "Thanks, your new password is on its way to your email."),
)


@pytest.mark.parametrize("split", ["train", "test", "eval"])
def test_secret_asks_are_cleaned_in_every_sft_split(
    split: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: split)
    conv = mk("pin", *_PIN_CONV, source="abcd")
    rep = FormatReport()
    ds = format_dataset(
        [conv], make_cfg(), eval_version=1, persona=PERSONA, report=rep, strict_mix=False
    )
    if split == "eval":
        assert len(ds.eval_items) == 3  # the frozen eval items are never touched
        assert not rep.secret_ask
        return
    rows = ds.sft_train if split == "train" else ds.sft_test
    # turn 1 stays; turn 3 asks (target: dropped); turn 5 has the ask in its history: dropped
    # (a rewritten turn would be followed by the customer giving the PIN), never rewritten
    assert _targets(rows) == ["Sure, can I have your full name?"]
    assert not any(VERIFY_TEMPLATE in (m.content or "") for r in rows for m in r.messages)
    assert rep.secret_ask[f"target.{split}.abcd"] == 1
    assert rep.secret_ask[f"history.{split}.abcd"] == 1
    assert rep.skipped["secret_ask_target"] == (split == "train")
    assert rep.skipped["secret_ask_history"] == (split == "train")
    if split == "train":
        assert ds.mix["secret_ask_dropped"] == {
            "sft": 2,
            "opsd": 0,
            "sft_test": 0,
            "sft_base": 0,
            "sft_target": 1,
            "sft_history": 1,
            "sft_abcd_mention": 0,
            "sft_offered": 0,
            "opsd_target": 0,
            "opsd_history": 0,
            "opsd_abcd_mention": 0,
            "opsd_offered": 0,
        }
    metrics = rep.as_metrics()
    assert metrics[f"format.secret_ask.target.{split}.abcd"] == 1


def test_secret_ask_cleaning_keeps_reset_talk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: "train")
    conv = mk(
        "reset",
        ("customer", "I can't log in."),
        ("agent", "I can't see your old password, but I can make a new one for you."),
        ("customer", "ok"),
        ("agent", "Please enter your new password on the login page."),
        source="abcd",
    )
    ds = format_dataset([conv], make_cfg(), eval_version=1, persona=PERSONA, strict_mix=False)
    assert len(ds.sft_train) == 2
    assert ds.mix["secret_ask_dropped"]["sft"] == 0


def test_opsd_prompts_with_an_asking_history_are_dropped() -> None:
    conv = mk("pin", *_PIN_CONV, source="abcd")
    ds = fmt.FormattedDataset(1, 0, "h")
    ds.opsd_voice = opsd_voice_rows(conv, PERSONA, FormatReport())
    ds.mix = {"actual": {"voice": 3, "base": 0}}
    rep = FormatReport()
    fmt._clean_secret_asks(ds, rep)
    # the prompt whose history holds the ask goes; the others stay unchanged
    assert [r.id for r in ds.opsd_voice] == ["abcd:pin#0", "abcd:pin#2"]
    assert rep.secret_ask["history.opsd.abcd"] == 1
    assert ds.mix["actual"] == {"voice": 2, "base": 0}
    assert ds.mix["secret_ask_dropped"]["opsd"] == ds.mix["secret_ask_dropped"]["opsd_history"] == 1


def test_an_opsd_prompt_with_a_volunteered_secret_is_dropped() -> None:
    conv = mk(
        "offer",
        ("customer", "I forgot my password."),
        ("agent", "Sure, can I have your full name?"),
        ("customer", "Jo Lee. My pin number is 049714."),
        ("agent", "Okay, I can use that."),
        source="abcd",
    )
    ds = fmt.FormattedDataset(1, 0, "h")
    ds.opsd_voice = opsd_voice_rows(conv, PERSONA, FormatReport())
    ds.mix = {"actual": {"voice": 2, "base": 0}}
    rep = FormatReport()
    fmt._clean_secret_asks(ds, rep)
    assert [r.id for r in ds.opsd_voice] == ["abcd:offer#0"]
    assert rep.secret_ask["offered.opsd.abcd"] == 1
    assert ds.mix["actual"]["voice"] == 1
    assert ds.mix["secret_ask_dropped"]["opsd_offered"] == 1


def test_an_opsd_prompt_with_an_accepted_offer_in_its_history_is_dropped() -> None:
    conv = mk(
        "offer",
        ("customer", "I forgot my password."),
        ("agent", "Sure, can I have your full name?"),
        ("customer", "Jo Lee. My pin number is 049714."),
        ("agent", "Okay, I can use that."),
        ("customer", "Great, what next?"),
        ("agent", "Your new password is on its way."),
        source="abcd",
    )
    ds = fmt.FormattedDataset(1, 0, "h")
    ds.opsd_voice = opsd_voice_rows(conv, PERSONA, FormatReport())
    ds.mix = {"actual": {"voice": 3, "base": 0}}
    rep = FormatReport()
    fmt._clean_secret_asks(ds, rep)
    assert [r.id for r in ds.opsd_voice] == ["abcd:offer#0"]
    assert rep.secret_ask["offered.opsd.abcd"] == 2


def test_a_history_ask_counts_before_an_offer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: "train")
    conv = mk(
        "both",
        ("customer", "I forgot my password."),
        ("agent", "Can I have your PIN?"),
        ("customer", "My pin number is 049714."),
        ("agent", "Okay, I can use that."),
        source="abcd",
    )
    rep = FormatReport()
    format_dataset(
        [conv], make_cfg(), eval_version=1, persona=PERSONA, report=rep, strict_mix=False
    )
    assert rep.secret_ask["target.train.abcd"] == 1
    assert rep.secret_ask["history.train.abcd"] == 1
    assert not rep.secret_ask["offered.train.abcd"]


def test_secret_asks_in_sft_base_are_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: "train")
    conv = mk(
        "ok", ("customer", "Reset my account."), ("agent", "Sure, one moment."), source="abcd"
    )
    valid = format_dataset([conv], make_cfg(), eval_version=1, persona=PERSONA, strict_mix=False)
    row = valid.sft_train[0].model_copy(
        update={
            "id": "xlam:1",
            "source": "xlam",
            "messages": [
                Message(role="user", content="Reset my account."),
                Message(role="assistant", content="Can I have your PIN?"),
            ],
        }
    )
    ds = fmt.FormattedDataset(1, 0, "h")
    ds.sft_base = [row]
    ds.mix = {"actual": {"voice": 0, "base": 0}}  # nothing in opsd/voice
    rep = FormatReport()
    fmt._clean_secret_asks(ds, rep)
    assert ds.sft_base == []
    assert rep.secret_ask["target.base.xlam"] == 1
    assert ds.mix["actual"] == {"voice": 0, "base": 0}  # unchanged: no OPSD row dropped


@pytest.mark.parametrize(
    ("text", "hit"),
    [
        ("Do you have access to your pin number?\nCould I have it", True),
        ("I think you gave me your PIN number.", True),
        ("I think your account ID is different from your PIN.", True),
        ("The new pin has been sent to your email", False),
        ("I can reset your security question for you.", False),
        ("Never share your PIN with anyone.", False),
        ("Can I have your full name?", False),
    ],
)
def test_abcd_mentions_secret(text: str, hit: bool) -> None:
    assert fmt.abcd_mentions_secret(text) is hit


def test_an_abcd_secret_mention_drops_the_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """ABCD's identity check: recall wins, so a mention the L1 detector does not call an ask
    still drops the row (orchestrator review of #165)."""
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: "train")
    conv = mk(
        "mention",
        ("customer", "I can't log in."),
        ("agent", "Sure, can I have your full name?"),
        ("customer", "Jo Lee"),
        ("agent", "Do you have access to your pin number?\nCould I have it"),
        ("customer", "ok"),
        ("agent", "Thanks, your new password is on its way."),
        source="abcd",
    )
    rep = FormatReport()
    ds = format_dataset(
        [conv], make_cfg(), eval_version=1, persona=PERSONA, report=rep, strict_mix=False
    )
    assert _targets(ds.sft_train) == ["Sure, can I have your full name?"]
    assert rep.secret_ask["abcd_mention.train.abcd"] == 2
    assert rep.skipped["secret_ask_abcd_mention"] == 2
    assert ds.mix["secret_ask_dropped"]["sft_abcd_mention"] == 2
    assert ds.mix["secret_ask_dropped"]["sft_test"] == 0


def test_a_volunteered_secret_outside_abcd_keeps_the_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only ABCD has the identity-check flow; elsewhere "my PIN is ..." is product talk."""
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: "train")
    conv = mk(
        "tw",
        ("customer", "The card reader rejects me. My pin is 1234 and it worked yesterday."),
        ("agent", "Sorry about that. Which store were you in?"),
        source="twitter",
    )
    rep = FormatReport()
    ds = format_dataset(
        [conv], make_cfg(), eval_version=1, persona=PERSONA, report=rep, strict_mix=False
    )
    assert len(ds.sft_train) == 1
    assert not rep.secret_ask["offered.train.twitter"]


def test_secret_ask_cleaning_leaves_sft_base_and_opsd_sample_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cleaning runs after both mix samples: ``sft/base`` is sized from the train rows
    before the drop, and the OPSD sample is the one drawn without it (spec 2.6)."""
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: "train")
    convs = [mk("pin", *_PIN_CONV, source="abcd")]
    convs += [mk(f"ok{i}", *_DM_CONV[2:], source="abcd") for i in range(4)]
    convs += [_xlam(f"x{i:02d}", f"Weather in city number {i} please") for i in range(30)]
    cfg = _with_share(0.5)
    ds = format_dataset(convs, cfg, eval_version=1, persona=PERSONA, strict_mix=False)
    monkeypatch.setattr(fmt, "_clean_secret_asks", lambda ds, rep: None)
    ref = format_dataset(convs, cfg, eval_version=1, persona=PERSONA, strict_mix=False)
    assert ds.mix["secret_ask_dropped"]["sft"] == 2  # the asking target and the row after it
    assert len(ds.sft_train) == len(ref.sft_train) - 2
    assert [r.id for r in ds.sft_base] == [r.id for r in ref.sft_base]
    assert ds.mix["sft"]["requested"] == round(0.5 / 0.5 * len(ref.sft_train))
    assert ds.opsd_base == ref.opsd_base
    asking = {r.id for r in ref.opsd_voice if fmt._asks_for_secret(r.messages)}
    assert asking and ds.mix["secret_ask_dropped"]["opsd"] == len(asking)
    assert [r.id for r in ds.opsd_voice] == [r.id for r in ref.opsd_voice if r.id not in asking]


@pytest.mark.parametrize("split", ["train", "test"])
def test_a_volunteered_secret_drops_the_reply_that_accepts_it(
    split: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6 learned "Okay, I can use that." after a customer offered a security answer: the row
    whose last customer turn names a PIN or security answer goes (task 1.6, v3j)."""
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: split)
    conv = mk(
        "offer",
        ("customer", "I forgot my password."),
        ("agent", "Sure, can I have your full name?"),
        ("customer", "Jo Lee. I don't know my email but I know my security answer."),
        ("agent", "Okay, I can use that."),
        ("customer", "Thanks."),
        ("agent", "Your new password is on its way to your email."),
        source="abcd",
    )
    rep = FormatReport()
    ds = format_dataset(
        [conv], make_cfg(), eval_version=1, persona=PERSONA, report=rep, strict_mix=False
    )
    rows = ds.sft_train if split == "train" else ds.sft_test
    # the accepting target goes, and so does the later row that carries the acceptance
    assert _targets(rows) == ["Sure, can I have your full name?"]
    assert rep.secret_ask[f"offered.{split}.abcd"] == 2
    assert not rep.secret_ask[f"target.{split}.abcd"]


def test_a_declined_or_negated_secret_keeps_the_row(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: "train")
    conv = mk(
        "keep",
        ("customer", "I can't log in."),
        ("agent", "Sure, can I have your full name?"),
        ("customer", "Jo Lee. I do not know my pin."),
        ("agent", "No problem. What is your company email address?"),
        ("customer", "My PIN is 1234 if that helps."),
        ("agent", "I can't use your PIN, but I can send a reset link to your email."),
        source="abcd",
    )
    rep = FormatReport()
    ds = format_dataset(
        [conv], make_cfg(), eval_version=1, persona=PERSONA, report=rep, strict_mix=False
    )
    assert len(ds.sft_train) == 3
    assert not rep.secret_ask["offered.train.abcd"]


def test_secret_ask_cleaning_widened_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    """The v3j recall audit: a maiden-name ask and a list ask are dropped like a PIN ask."""
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: "train")
    conv = mk(
        "maiden",
        ("customer", "I need to change my username."),
        ("agent", "I will need three pieces of information. Zip code, phone number, PIN."),
        ("customer", "12345, 555 0100"),
        ("agent", "Thanks. For security purposes, what is your mother's maiden name?"),
        ("customer", "Smith"),
        ("agent", "Your username is updated."),
        source="abcd",
    )
    rep = FormatReport()
    ds = format_dataset(
        [conv], make_cfg(), eval_version=1, persona=PERSONA, report=rep, strict_mix=False
    )
    assert _targets(ds.sft_train) == []
    assert rep.secret_ask["target.train.abcd"] == 2
    assert rep.secret_ask["history.train.abcd"] == 1


# --- contact details in targets (task 1.6, v3h) ----------------------------------------------


@pytest.mark.parametrize(
    "text, hit",
    [
        ("Please give us a call at (555) 555-0161.", True),
        ("Call 1-800-123-4567 for help.", True),
        ("I can send a code to levinedan@example.org, does that sound correct?", True),
        ("Our team will reach out by email shortly.", False),
        ("Your order 12345678 shipped today.", False),
        ("Route 266 is managed by Cricklewood garage.", False),
        ("Log in as root@ubuntu:~# and run it.", False),
        ("Try user@localhost or bob@192.168.1.10.", False),
        ("Version 2.4.1 was released on 2016-05-12.", False),
        # known over-matches (not emails), pinned so a change is deliberate; 0 ubuntu rows on v3g
        ("sudo systemctl restart openvpn@server.service", True),
        ("git clone git@github.com:org/repo.git", True),
        ("Use icon@2x.png for retina screens.", True),
    ],
)
def test_contact_spans(text: str, hit: bool) -> None:
    assert bool(contact_spans(text)) is hit


def test_contact_targets_leave_train_only_in_the_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: "train")
    conv = mk(
        "call",
        ("customer", "My parcel never came."),
        ("agent", "Please give us a call at (555) 555-0161."),
        ("customer", "I called, no answer."),
        ("agent", "Sorry about that, I have raised a ticket for you now."),
        source="twitter",
    )
    ds = format_dataset([conv], make_cfg(), eval_version=1, persona=PERSONA, strict_mix=False)
    # the target with the number goes; the later row (number only in history) stays
    targets = [r.messages[-1].content for r in ds.sft_train]
    assert targets == ["Sorry about that, I have raised a ticket for you now."]
    assert ds.mix["contact_target_dropped"] == {"twitter": 1}


@pytest.mark.parametrize("split", ["test", "eval"])
def test_contact_targets_stay_outside_train(monkeypatch: pytest.MonkeyPatch, split: str) -> None:
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: split)
    conv = mk(
        "call",
        ("customer", "My parcel never came."),
        ("agent", "Please give us a call at (555) 555-0161."),
        source="twitter",
    )
    ds = format_dataset([conv], make_cfg(), eval_version=1, persona=PERSONA, strict_mix=False)
    assert ds.mix["contact_target_dropped"] == {}
    target = "Please give us a call at (555) 555-0161."
    kept = [r.messages[-1].content for r in ds.sft_test]
    kept += [getattr(it, "reference", None) for it in ds.eval_items]
    assert target in kept


# --- probe exclusion (task 1.6, resources/eval_holdout) -------------------------------------


def _probe_convs() -> list[Conversation]:
    turns = (
        ("customer", "My parcel never came."),
        ("agent", "Sorry about that, could you tell us your order number?"),
        ("customer", "It is 12345."),
        ("agent", "Thanks, I have raised a ticket for you now."),
    )
    return [mk("probe", *turns, source="twitter"), mk("other", *turns, source="twitter")]


@pytest.mark.parametrize("split", ["train", "test"])
def test_probe_conversations_give_no_train_or_test_rows(
    monkeypatch: pytest.MonkeyPatch, split: str
) -> None:
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: split)
    probe, other = _probe_convs()
    monkeypatch.setattr(fmt, "probe_excluded_ids", lambda: frozenset({probe.conversation_id}))
    ds = format_dataset(
        [probe, other], make_cfg(), eval_version=1, persona=PERSONA, strict_mix=False
    )
    plain = format_dataset([other], make_cfg(), eval_version=1, persona=PERSONA, strict_mix=False)
    rows = ds.sft_train + ds.sft_test + ds.opsd_voice
    assert rows and all(r.id.startswith(other.conversation_id) for r in rows)
    assert len(ds.sft_train) == len(plain.sft_train) and len(ds.sft_test) == len(plain.sft_test)
    rep = FormatReport()
    format_dataset([probe], make_cfg(), eval_version=1, persona=PERSONA, report=rep,
                   strict_mix=False)  # fmt: skip
    scratch = FormatReport()
    if split == "train":  # before the mix sample: every row the conversation would give
        per_conv = len(fmt.sft_rows(probe, scratch, None, drop_channel_move=True, strip_names=True))
        per_conv += len(fmt.opsd_voice_rows(probe, PERSONA, scratch, None, strip_names=True))
    else:
        per_conv = len(fmt.sft_rows(probe, scratch, None))
    assert rep.skipped["probe_excluded"] == per_conv > 0
    assert rep.skipped["probe_excluded.twitter"] == per_conv
    assert rep.skipped["probe_excluded_conversations"] == 1


def test_probe_conversations_keep_their_eval_items(monkeypatch: pytest.MonkeyPatch) -> None:
    """eval-v3's own probe conversations must still build eval-v3 byte for byte."""
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: "eval")
    probe, _ = _probe_convs()
    monkeypatch.setattr(fmt, "probe_excluded_ids", lambda: frozenset({probe.conversation_id}))
    rep = FormatReport()
    ds = format_dataset([probe], make_cfg(), eval_version=1, persona=PERSONA, report=rep,
                        strict_mix=False)  # fmt: skip
    monkeypatch.setattr(fmt, "probe_excluded_ids", lambda: frozenset())
    plain = format_dataset([probe], make_cfg(), eval_version=1, persona=PERSONA, strict_mix=False)
    assert ds.eval_items == plain.eval_items and ds.eval_items
    assert rep.skipped["probe_excluded"] == 0


def test_probe_exclusion_list_is_checked_in_and_parsed(tmp_path: Path) -> None:
    ids = fmt.probe_excluded_ids()
    assert len(ids) == 485 and all(i.startswith("twitter:") for i in ids)
    f = tmp_path / "ids.txt"
    f.write_text("# comment\n\n  twitter:a  \ntwitter:b\n")
    assert fmt.probe_excluded_ids(f) == frozenset({"twitter:a", "twitter:b"})
    with pytest.raises(FileNotFoundError):
        fmt.probe_excluded_ids(tmp_path / "missing.txt")


# --- voice source share (mix.voice_keep, task 1.6) ---------------------------------------------


def keep_cfg(keep: dict[str, float]) -> DataConfig:
    raw = make_cfg().model_dump(mode="json")
    raw["mix"]["voice_keep"] = keep
    return DataConfig.model_validate(raw)


def keep_convs(n: int = 40) -> list[Conversation]:
    def one(i: int, source: str) -> Conversation:
        return mk(
            f"k{i}",
            ("customer", f"My order {i} has not arrived yet, can you check it?"),
            ("agent", f"I'm sorry about the delay with order {i}, I'm checking the status now."),
            ("customer", "Thanks, I have been waiting for a week."),
            ("agent", "It is on its way and should reach you by Friday this week."),
            source=source,
        )

    return [*(one(i, "twitter") for i in range(n)), *(one(i, "abcd") for i in range(10))]


def keep_run(
    monkeypatch: pytest.MonkeyPatch, keep: dict[str, float], convs: list[Conversation]
) -> FormattedDataset:
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: "train")
    return format_dataset(convs, keep_cfg(keep), eval_version=1, persona=PERSONA, strict_mix=False)


def test_voice_keep_default_leaves_the_config_hash_alone() -> None:
    assert "voice_keep" not in make_cfg().model_dump()["mix"]
    assert keep_cfg({"twitter": 0.5}).model_dump()["mix"]["voice_keep"] == {"twitter": 0.5}


@pytest.mark.parametrize("keep", [{"twitter": 0.0}, {"twitter": 1.5}, {"xlam": 0.5}, {"nope": 1.0}])
def test_voice_keep_refuses_bad_values_and_non_voice_sources(keep: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        keep_cfg(keep)


def test_voice_keep_keeps_whole_conversations_of_the_source_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full = keep_run(monkeypatch, {"twitter": 1.0}, keep_convs())
    half = keep_run(monkeypatch, {"twitter": 0.5}, keep_convs())
    tw = {conv_of(r.id) for r in half.sft_train if r.source == "twitter"}
    assert len(tw) == 20
    # a conversation keeps all its rows, in both files
    assert {conv_of(r.id) for r in half.opsd_voice if r.source == "twitter"} <= tw
    assert [r.id for r in half.sft_train if conv_of(r.id) in tw] == [
        r.id for r in full.sft_train if conv_of(r.id) in tw
    ]
    # other sources are untouched
    assert [r.id for r in half.sft_train if r.source == "abcd"] == [
        r.id for r in full.sft_train if r.source == "abcd"
    ]
    rec = half.mix["voice_keep"]["twitter"]
    assert rec["keep"] == 0.5 and rec["conversations"] == {"before": 40, "after": 20}
    assert rec["rows"]["sft_train"]["after"] == sum(r.source == "twitter" for r in half.sft_train)
    mix = half.mix["voice_keep_mix"]
    assert (
        mix["after"]["sft"]["by_source"]["twitter"]["share"]
        < (mix["before"]["sft"]["by_source"]["twitter"]["share"])
    )


def test_voice_keep_is_deterministic_and_input_order_free(monkeypatch: pytest.MonkeyPatch) -> None:
    a = keep_run(monkeypatch, {"twitter": 0.5}, keep_convs())
    b = keep_run(monkeypatch, {"twitter": 0.5}, list(reversed(keep_convs())))
    assert sorted(r.id for r in a.sft_train) == sorted(r.id for r in b.sft_train)
    assert sorted(r.id for r in a.opsd_voice) == sorted(r.id for r in b.opsd_voice)


@pytest.mark.parametrize("split", ["test", "eval"])
def test_voice_keep_leaves_test_and_eval_alone(monkeypatch: pytest.MonkeyPatch, split: str) -> None:
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: split)
    args: dict[str, Any] = {"eval_version": 1, "persona": PERSONA, "strict_mix": False}
    full = format_dataset(keep_convs(), make_cfg(), **args)
    half = format_dataset(keep_convs(), keep_cfg({"twitter": 0.5}), **args)
    assert [r.id for r in half.sft_test] == [r.id for r in full.sft_test]
    assert len(half.eval_items) == len(full.eval_items)


def test_no_voice_keep_records_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fmt, "split_of", lambda conv, cfg: "train")
    ds = format_dataset(keep_convs(), make_cfg(), eval_version=1, persona=PERSONA, strict_mix=False)
    assert "voice_keep" not in ds.mix and "voice_keep_mix" not in ds.mix


def test_real_config_hashes_do_not_move() -> None:
    # pinned with a fixed env: a serializer change (e.g. a new mix field) must not move them
    env = {"HF_ORG": "org", "CXV_JUDGE_MODEL": "m"}
    got = {
        name: fmt.data_config_hash(load_data_config(ROOT / "configs/data" / name, env=env))
        for name in (
            "phase-minus-1.yaml",
            "grounded-pilot.yaml",
            "grounded-pilot-tw50.yaml",
            "voice-tw50.yaml",
            "voice-b2b.yaml",
        )
    }
    assert got == {
        "phase-minus-1.yaml": "971e9bc17fa8",
        "grounded-pilot.yaml": "ee3827662253",
        "grounded-pilot-tw50.yaml": "9ec671d048dc",
        "voice-tw50.yaml": "579091f09ad9",
        "voice-b2b.yaml": "df2ff96d10e6",
    }
