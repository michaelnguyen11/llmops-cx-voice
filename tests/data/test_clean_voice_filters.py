"""Voice-only clean rules: language filter and short agent turns as non-targets (task 1.2, FR-D2).

These tests use the real lingua detector (extra ``data``, also in ``dev``).
"""

from __future__ import annotations

from importlib import metadata
from typing import Any

import pytest

from cx_voice.common.config import CleanConfig
from cx_voice.common.schemas import Conversation, Turn
from cx_voice.data import clean as clean_mod
from cx_voice.data.clean import (
    DROP_NO_USABLE_AGENT,
    DROP_NON_ENGLISH,
    CleanReport,
    clean_all,
    clean_conversation,
    has_usable_agent_turn,
    is_short_target,
    word_count,
)

CFG = CleanConfig()

EN = [
    ("customer", "Hi, my order has not arrived yet and it was supposed to be here on Monday."),
    (
        "agent",
        "I am sorry about that. Could you share the order number so I can check the carrier?",
    ),
    ("customer", "Sure, it is 12345. I paid for express shipping last week."),
    ("agent", "Thanks. I see the parcel is delayed, and I will send a replacement today."),
]
ES = [
    ("customer", "Hola, mi pedido no ha llegado todavía y debía llegar el lunes pasado."),
    ("agent", "Lamento mucho eso. ¿Puede darme el número de pedido para revisar el envío?"),
    ("customer", "Claro, es el 12345. Pagué el envío urgente la semana pasada."),
    ("agent", "Gracias. Veo que el paquete está retrasado y enviaré un reemplazo hoy mismo."),
]
FR = [
    ("customer", "Bonjour, ma commande n'est pas encore arrivée alors qu'elle devait venir lundi."),
    (
        "agent",
        "Je suis désolé. Pouvez-vous me donner le numéro de commande pour vérifier le colis ?",
    ),
    ("customer", "Bien sûr, c'est le 12345. J'ai payé la livraison express la semaine dernière."),
    ("agent", "Merci. Je vois que le colis est en retard et j'envoie un remplacement aujourd'hui."),
]
# a customer writing in Spanish and an agent answering in French: no English at all
MIXED_NON_EN = [ES[0], FR[1], ES[2], FR[3]]
# mostly Spanish with one English line
MIXED_MOSTLY_ES = [ES[0], ES[1], ("customer", "Thanks, I will wait for the parcel."), ES[3]]


def conv(
    turns: list[tuple[str, str]], source: str = "written", actions: dict[int, Any] | None = None
) -> Conversation:
    built = [
        Turn(role=r, text=t, action=(actions or {}).get(i))  # type: ignore[arg-type]
        for i, (r, t) in enumerate(turns)
    ]
    return Conversation(
        conversation_id=f"{source}:1",
        source=source,  # type: ignore[arg-type]
        license="unknown",
        language="en",
        turns=built,
    )


# --- language --------------------------------------------------------------------------------


def test_english_conversation_is_kept() -> None:
    rep = CleanReport()
    assert clean_conversation(conv(EN), CFG, report=rep) is not None
    assert not rep.dropped


@pytest.mark.parametrize(
    "turns", [ES, FR, MIXED_NON_EN, MIXED_MOSTLY_ES], ids=["es", "fr", "mix", "mix_es"]
)
def test_non_english_conversation_is_dropped_and_counted(turns: list[tuple[str, str]]) -> None:
    rep = CleanReport()
    assert clean_conversation(conv(turns, source="multidoc2dial"), CFG, report=rep) is None
    assert rep.dropped == {DROP_NON_ENGLISH: 1}
    assert rep.by_role["voice.dropped.non_english"] == 1
    assert rep.by_source["multidoc2dial.dropped.non_english"] == 1
    assert rep.by_source["multidoc2dial.seen"] == 1


def test_language_is_decided_after_stripping() -> None:
    # URLs and handles would dominate the text; stripped, the English remains
    turns = [("customer", f"@brand https://t.co/abc{i} " + t) for i, (r, t) in enumerate(EN[:1])]
    turns += EN[1:]
    assert clean_conversation(conv(turns), CFG) is not None


def test_english_with_foreign_name_is_kept() -> None:
    turns = [
        ("customer", "Hello, I booked the Château de Versailles tour for two people on Friday."),
        (
            "agent",
            "Great choice. I can confirm the booking for Friday, and both tickets are ready.",
        ),
        ("customer", "Perfect, can you also send me the receipt by email when you get a chance?"),
        ("agent", "Of course, the receipt is on its way and you should see it in a few minutes."),
    ]
    assert clean_conversation(conv(turns), CFG) is not None


def test_short_conversation_is_not_classified_and_kept() -> None:
    # with min_agent_turns=2 a voice conversation has at least 6 words, so this needs
    # min_agent_turns=1; under 6 words the detector is unreliable and the conversation is kept
    short = [("customer", "hola ayuda"), ("agent", "claro amigo")]
    rep = CleanReport()
    assert clean_conversation(conv(short), CleanConfig(min_agent_turns=1), report=rep) is not None
    assert rep.changed["lang_unclassified"] == 1


def test_function_word_fast_path_skips_the_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_text: str) -> float:
        raise AssertionError("detector must not run")

    monkeypatch.setattr(clean_mod, "english_confidence", boom)
    rep = CleanReport()
    assert clean_conversation(conv(EN), CFG, report=rep) is not None
    assert rep.changed["lang_fast_path"] == 1


def test_language_is_deterministic() -> None:
    first = [clean_conversation(conv(t), CFG) is None for t in (EN, ES, FR, MIXED_MOSTLY_ES)]
    again = [clean_conversation(conv(t), CFG) is None for t in (EN, ES, FR, MIXED_MOSTLY_ES)]
    assert first == again == [False, True, True, True]


def test_pinned_library_version_matches_installed() -> None:
    # the pin lives in clean.py so a library bump changes the module hash (stage-cache key)
    assert (
        f"lingua-language-detector=={metadata.version('lingua-language-detector')}"
        == clean_mod.LANG_ID_VERSION
    )


# --- short agent turns -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "words"),
    [("", 0), ("   ", 0), ("...", 0), ("ok", 1), ("Thanks!", 1), ("ok.", 1), ("ok thanks", 2),
     ("a - b", 2), ("😀", 1), ("  two   words ", 2)],
)  # fmt: skip
def test_word_count(text: str, words: int) -> None:
    # an emoji is one token without a letter or digit: not a word
    assert word_count(text) == (0 if text == "😀" else words)


def test_one_word_agent_turn_is_kept_as_context() -> None:
    turns = [*EN, ("customer", "Great, thank you for your help today."), ("agent", "Okay.")]
    rep = CleanReport()
    out = clean_conversation(conv(turns, source="multidoc2dial"), CFG, report=rep)
    assert out is not None and out.turns[-1].text == "Okay."
    assert not rep.dropped


def test_conversation_with_only_short_agent_turns_is_dropped() -> None:
    turns = [("customer", "Hello there, is anyone around?"), ("agent", "Yes."),
             ("customer", "Great, I need help with my order."), ("agent", "Sure.")]  # fmt: skip
    rep = CleanReport()
    assert clean_conversation(conv(turns, source="multidoc2dial"), CFG, report=rep) is None
    assert rep.dropped == {DROP_NO_USABLE_AGENT: 1}
    assert rep.by_role["voice.dropped.no_usable_agent_turn"] == 1
    assert rep.by_source["multidoc2dial.dropped.no_usable_agent_turn"] == 1


def test_is_short_target() -> None:
    assert is_short_target(Turn(role="agent", text="ok"))
    assert is_short_target(Turn(role="agent", text="😉"))
    assert not is_short_target(Turn(role="agent", text="Will do."))
    assert not is_short_target(Turn(role="customer", text="ok"))
    assert not is_short_target(Turn(role="agent", text="ok", action={"name": "refund"}))


def test_two_word_agent_turn_is_kept() -> None:
    turns = [*EN[:3], ("agent", "Will do.")]
    assert clean_conversation(conv(turns), CFG) is not None


def test_agent_turn_empty_after_stripping_is_removed_not_a_drop() -> None:
    # a handle-only agent turn has no content: removed, neighbours merged (spec 3.4)
    turns = [EN[0], ("agent", "@brand"), ("customer", "Hello? Anyone there?"), EN[1], EN[2], EN[3]]
    out = clean_conversation(conv(turns), CFG)
    assert out is not None
    assert [t.role for t in out.turns] == ["customer", "agent", "customer", "agent"]


def test_adjacent_agent_turns_merge_before_the_length_check() -> None:
    turns = [EN[0], ("agent", "Sure."), ("agent", "Let me look into it now."), *EN[2:]]
    assert clean_conversation(conv(turns), CFG) is not None


def test_agent_turn_with_action_is_exempt() -> None:
    turns = [*EN[:3], ("agent", "Done")]
    assert clean_conversation(conv(turns, actions={3: {"name": "refund"}}), CFG) is not None


def test_signoff_only_turn_counts_as_empty_not_short() -> None:
    turns = [EN[0], ("agent", "^JD"), ("customer", "Hello? Anyone there?"), *EN[1:]]
    assert clean_conversation(conv(turns), CFG) is not None


# --- scope -----------------------------------------------------------------------------------


def test_rules_do_not_apply_to_base_or_negative_rows() -> None:
    base = Conversation(
        conversation_id="xlam:1",
        source="xlam",
        license="CC-BY-4.0",
        language="en",
        turns=[Turn(role="customer", text="Weather en Paris?")],
        meta={"tools": [{"name": "w"}], "answers": [{"name": "w", "arguments": {}}]},
    )
    neg = conv([("customer", "Hola, necesito ayuda con mi pedido"), ("agent", "Claro")], "bitext")
    rep = CleanReport()
    out = clean_all([base, neg], CFG, roles={"xlam": "base", "bitext": "negative"}, report=rep)
    assert len(out) == 2
    assert not rep.dropped


def test_per_source_counters_in_metrics() -> None:
    rep = CleanReport()
    clean_all(
        [
            conv(EN, "jira"),
            conv(ES, "written"),
            conv([EN[0], ("agent", "ok"), EN[2], ("agent", "yes")], "multidoc2dial"),
        ],
        CFG,
        roles={"jira": "voice", "written": "voice", "multidoc2dial": "voice"},
        report=rep,
    )
    m = rep.as_metrics()
    assert m["clean.source.jira.kept"] == 1
    assert m["clean.source.written.dropped.non_english"] == 1
    assert m["clean.source.multidoc2dial.dropped.no_usable_agent_turn"] == 1
    assert m["clean.dropped.non_english"] == 1


# --- one predicate for scorer and format -----------------------------------------------------


def test_scorer_sft_opsd_and_eval_agree_on_short_targets() -> None:
    from cx_voice.data.format import (
        FormatReport,
        opsd_voice_rows,
        sft_rows,
        voice_eval_items,
    )
    from cx_voice.data.score import eligible_turns

    turns = [
        ("customer", "Hi, my order has not arrived yet and it was supposed to be here."),
        ("agent", "Okay."),  # 1: short, context only
        ("customer", "So can you check the carrier status for me please?"),
        ("agent", "Yes, I can check that now and will come back to you shortly."),  # 3: target
        ("customer", "Thanks, and can you send me the tracking number as well?"),
        ("agent", "Sure"),  # 5: short
    ]
    c = conv(turns, source="jira")
    idx, skipped = eligible_turns(c)
    assert idx == [3] and skipped["short_target"] == 2
    rep = FormatReport()
    rows = sft_rows(c, rep)
    assert [r.id.split("#")[1] for r in rows] == ["3"]
    # the short turn stays in the history of the later target
    assert [m.content for m in rows[0].messages if m.role == "assistant"][0] == "Okay."
    assert rep.skipped["short_target"] == 2 and rep.skipped["short_target.jira"] == 2
    assert [i.id.split("#")[1] for i in voice_eval_items(c, FormatReport())] == ["3"]
    prompts = opsd_voice_rows(c, "persona", FormatReport())
    assert [p.id.split("#")[1] for p in prompts] == ["2"]  # the prompt before the target only


def test_conversation_whose_only_long_agent_turns_carry_actions_is_dropped() -> None:
    # action turns are never targets, so they do not make a conversation usable (Jira)
    turns = [
        ("customer", "Hi, I need to reset the password on my account please."),
        ("agent", "Sure"),
        ("customer", "My email address is on the account already, can you look it up?"),
        ("agent", "Pulling up your account details right now"),
    ]
    c = conv(turns, source="jira", actions={3: {"name": "pull-up-account"}})
    rep = CleanReport()
    assert clean_conversation(c, CFG, report=rep) is None
    assert rep.dropped == {DROP_NO_USABLE_AGENT: 1}
    assert has_usable_agent_turn([Turn(role="agent", text="Pulling it up now please")])
    assert not has_usable_agent_turn([Turn(role="agent", text="ok")])
