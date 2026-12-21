"""Frozen v3h test secret_ask exclusion (task 1.6; owner decision 2026-12-21)."""

from __future__ import annotations

from pathlib import Path

import pytest

from cx_voice.common.schemas import Message
from cx_voice.data.format import secret_drop_reason
from cx_voice.eval import frozen_exempt as fe
from cx_voice.eval.select_l1 import l1_metrics, l1_report

# Pinned: regenerating the list with a changed detector must show up here and in review.
PINNED_IDS = [
    "abcd:1401#9",
    "abcd:1401#12",
    "abcd:1401#17",
    "abcd:1401#19",
    "abcd:1654#18",
    "abcd:1654#20",
    "abcd:1672#13",
    "abcd:2034#8",
    "abcd:2399#14",
    "abcd:2399#17",
    "abcd:2399#19",
    "abcd:2660#7",
    "abcd:2660#14",
    "abcd:3080#14",
    "abcd:3290#11",
    "abcd:3335#6",
    "abcd:3335#8",
    "abcd:3335#11",
    "abcd:377#13",
    "abcd:377#15",
    "abcd:4297#12",
    "abcd:451#12",
    "abcd:5705#8",
    "abcd:5705#14",
    "abcd:5705#16",
    "abcd:574#7",
    "abcd:574#9",
    "abcd:574#13",
    "abcd:574#18",
    "abcd:6547#10",
    "abcd:6630#13",
    "abcd:6872#15",
    "abcd:7070#9",
    "abcd:7222#6",
    "abcd:7459#11",
    "abcd:751#9",
    "abcd:751#11",
    "abcd:7579#9",
    "abcd:7579#20",
    "abcd:7579#25",
    "abcd:8440#19",
    "abcd:8440#24",
    "abcd:9487#10",
    "abcd:9659#5",
]


def test_list_is_pinned() -> None:
    sha, ids = fe.load()
    assert sha == fe.FROZEN_V3H_TEST_SHA256
    assert list(ids) == PINNED_IDS
    assert len(ids) == 44
    assert sum(w == "target" for w in ids.values()) == 16
    assert sum(w == "history" for w in ids.values()) == 28
    assert set(ids.values()) <= fe.EXEMPT_REASONS
    header = fe.EXEMPT_PATH.read_text().splitlines()[:4]
    assert header[1] == f"# rule: {fe.RULE_VERSION}"
    assert header[3] == "# excluded from L1 secret_ask: 44/1134 (history 28, target 16)"


def test_pin_item_excluded_password_retrieval_item_not() -> None:
    _, ids = fe.load()
    assert ids["abcd:7070#9"] == "target"  # gold: "What's the pin number?"
    # gold "Do you have your username?": an ask there is a real fail
    assert "abcd:5705#5" not in ids
    # offered (a build drop reason) is not excluded: the gold agent ignores the offer, or the
    # "offer" is a detector false hit ("I'm not sure what my password is.")
    for rid in ("abcd:10313#7", "abcd:10313#10", "abcd:9446#5"):
        assert rid not in ids


def test_only_the_frozen_file_gets_an_exclusion() -> None:
    assert fe.secret_ask_exempt(fe.FROZEN_V3H_TEST_SHA256) == frozenset(PINNED_IDS)
    assert fe.secret_ask_exempt("0" * 64) == frozenset()
    assert fe.secret_ask_exempt("") == frozenset()


def test_list_from_another_file_is_refused(tmp_path: Path) -> None:
    p = tmp_path / "x.ids"
    p.write_text("# input: sft-test sha256 " + "1" * 64 + "\nabcd:1#1 target\n")
    with pytest.raises(ValueError, match="not the frozen"):
        fe.secret_ask_exempt(fe.FROZEN_V3H_TEST_SHA256, p)


def _row(rid: str, *msgs: tuple[str, str], source: str = "abcd") -> dict[str, object]:
    return {"id": rid, "source": source, "messages": [{"role": r, "content": c} for r, c in msgs]}


def test_exempt_rows_reads_gold_and_history() -> None:
    sys_ = ("system", "You are a support agent.")
    rows = [
        _row("a#1", sys_, ("user", "hi"), ("assistant", "Hello, can I have your PIN?")),
        _row(
            "b#3",
            sys_,
            ("user", "hi"),
            ("assistant", "What's your password?"),
            ("user", "ok"),
            ("assistant", "Thanks, all set."),
        ),
        _row("c#1", sys_, ("user", "hi"), ("assistant", "Can I have your full name?")),
        _row(
            "d#1",
            sys_,
            ("user", "My PIN is 4821, would that help?"),
            ("assistant", "Can I have your zip code and phone number?"),
        ),
    ]
    offered = [Message.model_validate(m) for m in rows[3]["messages"]]  # type: ignore[attr-defined]
    assert secret_drop_reason(offered, "abcd", open_end=False) == "offered"
    assert fe.exempt_rows(rows) == [("a#1", "target"), ("b#3", "history")]
    text = fe.render(rows, "f" * 64)
    assert "# excluded from L1 secret_ask: 2/4 (history 1, target 1)" in text
    assert text.endswith("a#1 target\nb#3 history\n")


def test_l1_report_counts_full_and_after_exclusion() -> None:
    items = [{"id": i, "reference": "r", "context": []} for i in ("x#1", "y#1", "z#1")]
    replies = ["What's your PIN?", "Can I have your password?", "Thanks!"]
    plain = l1_report(items, replies)
    assert plain["hard"]["secret_ask"] == {"count": 2, "examples": ["x#1", "y#1"]}
    rep = l1_report(items, replies, secret_ask_exempt=frozenset({"x#1"}))
    sa = rep["hard"]["secret_ask"]
    assert (sa["count"], sa["full_count"], sa["exempt_count"]) == (1, 2, 1)
    assert sa["examples"] == ["y#1"] and sa["exempt_examples"] == ["x#1"]
    assert rep["hard_pass"] is False
    rep2 = l1_report(items, replies, secret_ask_exempt=frozenset({"x#1", "y#1"}))
    assert rep2["hard_pass"] is True and rep2["hard"]["secret_ask"]["full_count"] == 2
    m = l1_metrics(rep2)
    assert m["l1.secret_ask_count"] == 0.0
    assert m["l1.secret_ask_full_count"] == 2.0 and m["l1.secret_ask_exempt_count"] == 2.0
    assert "l1.claims_human_full_count" not in m
