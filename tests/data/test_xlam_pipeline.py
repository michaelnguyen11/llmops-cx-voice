"""xLAM (role base) rows through clean, redact, demacro and format (task 1.2, FR-D2)."""

from __future__ import annotations

from typing import Any

from build_helpers import fixture_convs as load_convs
from build_helpers import make_cfg

from cx_voice.common.config import DataConfig, RedactConfig
from cx_voice.common.schemas import Conversation
from cx_voice.data.clean import DEDUPE_KEY, CleanReport, clean_all, roles_by_source
from cx_voice.data.demacro import DemacroReport, demacro_all
from cx_voice.data.format import FormatReport, FormattedDataset, format_dataset
from cx_voice.data.redact import RedactReport, Span, redact_all


def no_spans(text: str) -> list[Span]:
    return []


def _xlam(convs: list[Conversation]) -> list[Conversation]:
    return [c for c in convs if c.source == "xlam"]


def test_xlam_rows_survive_every_stage_and_reach_opsd_base_and_eval() -> None:
    cfg = make_cfg()
    roles = roles_by_source(cfg.sources)
    raw = load_convs()
    n_xlam = len(_xlam(raw))
    assert n_xlam > 0

    crep = CleanReport()
    cleaned = clean_all(raw, cfg.clean, roles=roles, report=crep)
    assert len(_xlam(cleaned)) == n_xlam
    assert crep.by_role["base.kept"] == n_xlam and "no_agent_turn" not in crep.dropped

    redacted = redact_all(
        cleaned, RedactConfig(), report=RedactReport(), seed=42, analyzer=no_spans
    )
    assert len(_xlam(redacted)) == n_xlam

    demacroed = demacro_all(redacted, cfg.demacro, roles=roles, report=DemacroReport())
    assert len(_xlam(demacroed)) == n_xlam  # near-identical queries are not collapsed

    ds = format_dataset(
        demacroed, cfg, eval_version=1, persona="Plain and short.", report=FormatReport()
    )
    assert ds.opsd_base and all(r.tools for r in ds.opsd_base)
    tools = [i for i in ds.eval_items if i.kind == "tool"]
    assert tools
    for item in tools:
        assert item.tools and item.expected_tool_call and item.expected_tool_call["calls"]
        assert item.tools[0]["type"] == "function"  # ADR-015 shape: OpenAI function specs


def test_voice_rules_still_drop_voice_conversations() -> None:
    cfg = make_cfg()
    roles = roles_by_source(cfg.sources)
    raw = load_convs()
    voice = next(c for c in raw if roles[c.source] == "voice")
    short = voice.model_copy(update={"turns": voice.turns[:2]})  # one agent turn < min_agent_turns
    rep = CleanReport()
    out = clean_all([short, *_xlam(raw)], cfg.clean, roles=roles, report=rep)
    assert rep.by_role["voice.dropped.too_few_agent_turns"] == 1
    assert all(c.source == "xlam" for c in out) and len(out) == len(_xlam(raw))


NAME, EMAIL = "Maria Gonzalez", "maria.gonzalez@example.com"


def finder(found: dict[str, str]) -> Any:
    def analyze(text: str) -> list[Span]:
        out: list[Span] = []
        for value, ent in found.items():
            i = text.find(value)
            while i != -1:
                out.append(Span(ent, i, i + len(value), 0.9))
                i = text.find(value, i + 1)
        return out

    return analyze


ANALYZER = finder({NAME: "PERSON", EMAIL: "EMAIL_ADDRESS"})


def with_pii(c: Conversation) -> Conversation:
    """The query names a person and an email; the gold call repeats them as arguments."""
    assert c.meta is not None
    answers = [
        {**a, "arguments": {**a["arguments"], "who": NAME, "to": EMAIL}} for a in c.meta["answers"]
    ]
    turns = [t.model_copy(update={"text": f"{t.text} Ask {NAME}, mail {EMAIL}"}) for t in c.turns]
    return c.model_copy(update={"turns": turns, "meta": {**c.meta, "answers": answers}})


def pipeline(convs: list[Conversation], cfg: DataConfig) -> tuple[list[Conversation], Any]:
    roles = roles_by_source(cfg.sources)
    cleaned = clean_all(convs, cfg.clean, roles=roles)
    red = redact_all(cleaned, RedactConfig(), report=RedactReport(), seed=42, analyzer=ANALYZER)
    return red, roles


def test_pii_in_query_and_gold_arguments_is_redacted_consistently() -> None:
    cfg = make_cfg()
    raw = [with_pii(c) if c.source == "xlam" else c for c in load_convs()]
    red, roles = pipeline(raw, cfg)
    demacroed = demacro_all(red, cfg.demacro, roles=roles, report=DemacroReport())
    ds: FormattedDataset = format_dataset(
        demacroed, cfg, eval_version=1, persona="Plain and short.", report=FormatReport()
    )
    assert ds.opsd_base
    for row in ds.opsd_base:
        blob = str([m.model_dump() for m in row.messages])
        assert NAME not in blob and EMAIL not in blob
    tools = [i for i in ds.eval_items if i.kind == "tool"]
    assert tools
    for item in tools:
        blob = str(item.model_dump())
        assert NAME not in blob and EMAIL not in blob
        assert item.expected_tool_call is not None
        args = item.expected_tool_call["calls"][0]["arguments"]
        query = item.context[-1].content
        assert args["who"] in query and args["to"] in query  # same surrogate in query and call
        assert args["who"] != NAME and args["to"] != EMAIL


def test_duplicates_with_pii_are_caught_before_surrogates_diverge() -> None:
    cfg = make_cfg()
    first = with_pii(_xlam(load_convs())[0])
    twin = first.model_copy(update={"conversation_id": "xlam:twin"})
    red, roles = pipeline([first, twin], cfg)
    # surrogates depend on the conversation id, so the redacted twins are no longer identical
    assert red[0].turns != red[1].turns
    out = demacro_all(red, cfg.demacro, roles=roles, report=(rep := DemacroReport()))
    assert [c.conversation_id for c in out] == [first.conversation_id]
    assert rep.dropped["exact_duplicate"] == 1
    assert all(DEDUPE_KEY not in (c.meta or {}) for c in out)
