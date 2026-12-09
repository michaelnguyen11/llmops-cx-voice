"""Unit tests for cx_voice.data.demacro (task 1.4)."""

from __future__ import annotations

import random
from typing import Any

import pytest

from cx_voice.common.config import DemacroConfig, SourceRole
from cx_voice.common.schemas import Conversation, Turn
from cx_voice.data.demacro import (
    DemacroReport,
    _shingles,
    demacro_all,
    minhash_signature,
    normalise_template,
)

GOLDEN = (4184647963224365819, 12665708662505718288, 2076685955711690006, 9591230835080100479)

CFG = DemacroConfig()
ROLES: dict[str, SourceRole] = {
    "twitter": "voice",
    "ubuntu": "voice",
    "xlam": "base",
    "bitext": "negative",
}
LONG = (
    "my router keeps dropping the wifi connection every evening around eight and I have "
    "already restarted it twice and updated the firmware so please help me find the cause"
)


def conv(
    cid: str, *turns: tuple[str, str], source: str = "twitter", meta: dict[str, Any] | None = None
) -> Conversation:
    return Conversation(
        conversation_id=f"{source}:{cid}",
        source=source,  # type: ignore[arg-type]
        license="unknown",
        language="en",
        meta=meta,
        turns=[Turn(role=r, text=t) for r, t in turns],  # type: ignore[arg-type]
    )


def run(
    convs: list[Conversation], k: int = 2, rep: DemacroReport | None = None
) -> list[Conversation]:
    return demacro_all(convs, CFG, roles=ROLES, macro_min_count=k, report=rep)


def uniq(i: int, n: int = 20) -> str:
    """Pseudo-random words, distinct per i, so fixtures are not near-duplicates of each other."""
    rng = random.Random(i)
    letters = "abcdefghijklmnopqrstuvwxyz"
    return " ".join("".join(rng.choices(letters, k=6)) for _ in range(n))


def ids(convs: list[Conversation]) -> list[str]:
    return [c.conversation_id for c in convs]


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Hi John, your order 12345 has shipped.", "Hi Maria, your order 998 has shipped!"),
        ("Please DM us @acme_help https://x.co/a", "please dm us"),
        ("This is Ana, how can I help?", "This is Bob, how can I help"),
    ],
)
def test_normalise_template_merges_variants(a: str, b: str) -> None:
    assert normalise_template(a) == normalise_template(b)


def test_verbatim_and_near_verbatim_macro_marked_not_removed() -> None:
    reply = "Hi {n}, your order {o} has shipped. Thanks for contacting us."
    convs = [
        conv(
            str(i),
            ("customer", uniq(i)),
            ("agent", reply.format(n=n, o=100 + i)),
            ("customer", uniq(i + 100)),
            ("agent", uniq(i + 200)),
        )
        for i, n in enumerate(["John", "Maria", "Ana", "Bob"])
    ]
    rep = DemacroReport()
    out = run(convs, k=2, rep=rep)
    assert len(out) == 4
    assert all((c.meta or {}).get("macro_turns") == [1] for c in out)
    assert rep.macro_turns["twitter"] == 4
    assert rep.top_templates[0][1] == 4


def test_conversation_with_only_macro_agent_turns_is_dropped() -> None:
    convs = [conv(str(i), ("customer", f"q {i}"), ("agent", "Please hold.")) for i in range(4)]
    rep = DemacroReport()
    assert run(convs, k=2, rep=rep) == []
    assert rep.dropped["all_agent_turns_macro"] == 4


def test_short_genuine_reply_survives_until_repeated_more_than_k() -> None:
    def make(n: int) -> list[Conversation]:
        return [
            conv(
                str(i),
                ("customer", uniq(i)),
                ("agent", "Sure, done!"),
                ("customer", uniq(i + 100)),
                ("agent", uniq(i + 200)),
            )
            for i in range(n)
        ]

    assert all("macro_turns" not in (c.meta or {}) for c in run(make(2), k=2))
    assert all("macro_turns" in (c.meta or {}) for c in run(make(3), k=2))


def test_seed_phrase_marks_voice_but_not_bitext() -> None:
    slop = "Rest assured, I am here to guide you through this."
    v = conv("1", ("customer", "help"), ("agent", slop), ("customer", "ok"), ("agent", "Reset it."))
    b = conv("1", ("customer", "help"), ("agent", slop), source="bitext")
    out = {c.conversation_id: c for c in run([v, b])}
    assert out["twitter:1"].meta == {"macro_turns": [1]}
    assert out["bitext:1"] == b


def test_near_duplicate_kept_once_longest_wins() -> None:
    text = LONG + " " + LONG
    a = conv("a", ("customer", text), ("agent", "try resetting " + text))
    b = conv("b", ("customer", text), ("agent", "try resetting " + text + " thanks"))
    other = conv("c", ("customer", "a different topic about billing " * 6), ("agent", "ok"))
    rep = DemacroReport()
    out = run([a, b, other], rep=rep)
    assert ids(out) == ["twitter:b", "twitter:c"]
    assert rep.dup_clusters == 1
    assert rep.dropped["near_duplicate"] == 1


def test_dialogue_key_collapses_windows_keeping_longest() -> None:
    meta = {"dialogue_key": "d1"}
    short = conv("w1", ("customer", "hi there"), ("agent", "hello"), source="ubuntu", meta=meta)
    longer = conv(
        "w2",
        ("customer", "hi there"),
        ("agent", "hello"),
        ("customer", "my disk is full"),
        ("agent", "run df and clean apt cache"),
        source="ubuntu",
        meta=meta,
    )
    other = conv(
        "x", ("customer", "q"), ("agent", "a"), source="ubuntu", meta={"dialogue_key": "2"}
    )
    assert ids(run([short, longer, other])) == ["ubuntu:w2", "ubuntu:x"]


def test_bitext_untouched_even_when_duplicated_and_templated() -> None:
    slop = "We apologize for any inconvenience."
    convs = [
        conv(str(i), ("customer", "refund"), ("agent", slop), source="bitext") for i in range(5)
    ]
    assert run(convs) == convs


def test_base_role_exact_duplicates_only() -> None:
    reply = "We apologize for any inconvenience"
    a = conv("1", ("customer", "call tool"), ("agent", reply), source="xlam")
    b = conv("2", ("customer", "call tool"), ("agent", reply), source="xlam")
    c = conv("3", ("customer", "call tool now"), ("agent", reply), source="xlam")
    out = run([b, a, c])
    assert ids(out) == ["xlam:1", "xlam:3"] or ids(out) == ["xlam:3", "xlam:1"]
    assert all(x.meta is None for x in out)


def test_base_same_query_different_tools_is_not_a_duplicate() -> None:
    a = conv("1", ("customer", "call tool"), source="xlam")
    b = conv("2", ("customer", "call tool"), source="xlam")
    c = conv("3", ("customer", "call tool"), source="xlam")
    a.meta = {"tools": [{"name": "t1"}], "answers": [{"name": "t1", "arguments": {}}]}
    b.meta = {"tools": [{"name": "t2"}], "answers": [{"name": "t2", "arguments": {}}]}
    c.meta = dict(a.meta)
    assert sorted(ids(run([a, b, c]))) == ["xlam:1", "xlam:2"]


def test_deterministic_and_input_order_preserved() -> None:
    rng = random.Random(1)
    words = [
        "alpha",
        "beta",
        "gamma",
        "delta",
        "router",
        "wifi",
        "billing",
        "refund",
        "cable",
        "reset",
    ]
    convs = [
        conv(
            str(i),
            ("customer", " ".join(rng.choices(words, k=30))),
            ("agent", " ".join(rng.choices(words, k=20))),
        )
        for i in range(60)
    ]
    r1, r2 = DemacroReport(), DemacroReport()
    o1, o2 = run(convs, rep=r1), run(list(convs), rep=r2)
    assert o1 == o2
    assert r1.as_metrics() == r2.as_metrics()
    kept = set(ids(o1))
    assert ids(o1) == [i for i in ids(convs) if i in kept]


def test_metrics_are_flat_floats() -> None:
    rep = DemacroReport()
    run([conv("1", ("customer", "q"), ("agent", "Rest assured that all is fine."))], rep=rep)
    m = rep.as_metrics()
    assert m["demacro.seen"] == 1
    assert m["demacro.dropped.all_agent_turns_macro"] == 1


def test_normalise_keeps_product_names_distinct() -> None:
    assert normalise_template("Please restart Chrome") != normalise_template(
        "Please restart Firefox"
    )
    assert normalise_template("Contact Apple Support") == "contact apple support"


def _words(seed: int, n: int) -> list[str]:
    return uniq(seed, n).split()


def test_pair_below_threshold_both_kept() -> None:
    a_words = _words(1, 100)
    b_words = a_words[:80] + _words(2, 20)
    ja = _shingles_of(a_words)
    jb = _shingles_of(b_words)
    assert 0.6 <= len(ja & jb) / len(ja | jb) <= 0.7
    a = conv("a", ("customer", " ".join(a_words)), ("agent", "x"))
    b = conv("b", ("customer", " ".join(b_words)), ("agent", "x"))
    assert sorted(ids(run([a, b]))) == ["twitter:a", "twitter:b"]


def _shingles_of(words: list[str]) -> set[int]:
    return _shingles(words)


def test_short_texts_only_exact_matches_drop() -> None:
    assert (
        minhash_signature(["one", "two", "three", "four", "five", "six", "seven", "eight"]) is None
    )
    mk = lambda cid, t: conv(cid, ("customer", t), ("agent", "fine"))  # noqa: E731
    a = mk("a", "my wifi is down since this morning please help")
    b = mk("b", "my wifi is down since this morning please help")
    c = mk("c", "my wifi is down since this morning please advise")
    rep = DemacroReport()
    out = run([a, b, c], k=5, rep=rep)
    assert ids(out) == ["twitter:a", "twitter:c"]
    assert rep.dropped["exact_duplicate"] == 1
    assert rep.dropped["near_duplicate"] == 0


def test_identical_long_text_counts_as_exact_duplicate() -> None:
    text = uniq(7, 60)
    rep = DemacroReport()
    run(
        [
            conv("a", ("customer", text), ("agent", "x")),
            conv("b", ("customer", text), ("agent", "x")),
        ],
        rep=rep,
    )
    assert rep.dropped["exact_duplicate"] == 1


def test_minhash_signature_golden() -> None:
    sig = minhash_signature(uniq(3, 30).split())
    assert sig is not None
    assert len(sig) == 128
    assert (sig[0], sig[1], sig[64], sig[127]) == GOLDEN


def test_long_seed_hits_and_parameters_in_metrics() -> None:
    long_reply = "Rest assured that we will look into this. " + uniq(9, 45)
    rep = DemacroReport()
    run(
        [conv("1", ("customer", "q"), ("agent", long_reply), ("customer", "r"), ("agent", "ok"))],
        k=7,
        rep=rep,
    )
    m = rep.as_metrics()
    assert m["demacro.seed_hits_long"] == 1
    assert m["demacro.macro_min_count"] == 7
    assert m["demacro.minhash_threshold"] == 0.85
