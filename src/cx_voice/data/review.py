"""Strict review of the replies the dataset would hold (task 1.6; owner decision 2026-12-25).

The scorer (:mod:`cx_voice.data.score`) rates a reply 0-1. This review then asks yes/no questions
about every reply that would be an SFT target or a ``voice`` eval reference, in three rounds with
the same judge settings. Each round asks only about the replies that passed the one before:

1. :data:`FIRST_QUESTIONS` (``resources/reply_review_rubric.md``);
2. :data:`QUESTIONS` again with stricter wording (``resources/reply_review_strict_rubric.md``);
3. :data:`SOURCE_QUESTIONS` (``resources/reply_review_sources_rubric.md``; owner decision
   2026-12-26): every specific detail and every statement about the product comes from the ticket.
   The first trial model had learned to invent links, ticket numbers and options.

A reply is kept only when every answer is yes. A reply without an answer is not kept.

Answers live in ``$CXV_RUNS_DIR/review/judge-<spec digest>/``, keyed by the text the judge saw, so a
rebuild asks only about new or changed replies. The review never writes training text.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict

from cx_voice.common.config import ScoreConfig
from cx_voice.common.judge import CLI_BACKEND, JudgeItem, JudgeSpec, Scorer
from cx_voice.common.schemas import EvalItem, Message, SFTRow
from cx_voice.data.score import StoredOnlyJudge, custom_id_for

_RESOURCES = Path(__file__).resolve().parents[3] / "resources"
RUBRICS: Final = (
    "reply_review_rubric.md",
    "reply_review_strict_rubric.md",
    "reply_review_sources_rubric.md",
)
QUESTIONS: Final = ("helpful", "grounded", "honest_for_ai", "professional", "self_contained")
FIRST_QUESTIONS: Final = (*QUESTIONS, "clean_text")
SOURCE_QUESTIONS: Final = ("details_from_ticket", "facts_from_ticket")
UNREVIEWED: Final = "unreviewed"
MAX_CONTEXT_CHARS: Final = 12_000
MAX_TURN_CHARS: Final = 4_000
MAX_REPLY_CHARS: Final = 6_000


class StrictAnswers(BaseModel):
    model_config = ConfigDict(extra="forbid")

    helpful: bool
    grounded: bool
    honest_for_ai: bool
    professional: bool
    self_contained: bool
    note: str


class FirstAnswers(StrictAnswers):
    clean_text: bool


class SourceAnswers(BaseModel):
    model_config = ConfigDict(extra="forbid")

    details_from_ticket: bool
    facts_from_ticket: bool
    note: str


def _schema(questions: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [*questions, "note"],
        "properties": {**{q: {"type": "boolean"} for q in questions}, "note": {"type": "string"}},
    }


def review_specs(cfg: ScoreConfig) -> tuple[JudgeSpec, JudgeSpec, JudgeSpec]:
    """Judge settings of the three rounds: the scorer's model and batch size, one rubric each."""
    size = cfg.judge.batch_size if cfg.judge.backend == CLI_BACKEND else 1

    def spec(rubric: str, questions: Sequence[str], answers: type[BaseModel]) -> JudgeSpec:
        text = (_RESOURCES / rubric).read_text(encoding="utf-8")
        return JudgeSpec(cfg.judge.model, text, _schema(questions), answers, batch_size=size)

    return (
        spec(RUBRICS[0], FIRST_QUESTIONS, FirstAnswers),
        spec(RUBRICS[1], QUESTIONS, StrictAnswers),
        spec(RUBRICS[2], SOURCE_QUESTIONS, SourceAnswers),
    )


def review_rubrics() -> dict[str, str]:
    """sha256 of the three rubric files, for the manifest."""
    return {name: hashlib.sha256((_RESOURCES / name).read_bytes()).hexdigest() for name in RUBRICS}


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit * 2 // 3] + "\n[... cut ...]\n" + text[-limit // 3 :]


def review_text(context: Sequence[Message], reply: str) -> str:
    """The judge's view of one reply: the most recent turns before it, without system prompt."""
    lines: list[str] = []
    size = 0
    for m in reversed([m for m in context if m.role != "system"]):
        who = "customer" if m.role == "user" else "agent"
        # '<' is escaped so that data cannot close the prompt's own tags.
        line = f"[{who}] {_clip(m.content or '', MAX_TURN_CHARS)}".replace("<", "&lt;")
        if lines and size + len(line) > MAX_CONTEXT_CHARS:
            lines.append("[earlier turns omitted]")
            break
        lines.append(line)
        size += len(line)
    shown = "\n".join(reversed(lines))
    answer = _clip(reply, MAX_REPLY_CHARS).replace("<", "&lt;")
    return f"<context>\n{shown}\n</context>\n<agent_reply>\n{answer}\n</agent_reply>"


def _item(row: SFTRow | EvalItem) -> JudgeItem:
    if isinstance(row, SFTRow):
        context, reply = row.messages[:-1], row.messages[-1].content or ""
    else:
        context, reply = row.context, row.reference or ""
    conv_id, turn = row.id.rsplit("#", 1)
    return JudgeItem(custom_id_for(conv_id, int(turn)), review_text(context, reply))


@dataclass(frozen=True)
class Reviewer:
    first: Scorer
    second: Scorer
    third: Scorer

    def outcomes(self, rows: Sequence[SFTRow | EvalItem]) -> dict[str, str | None]:
        """Per row id: ``None`` when the reply passed every round, else the first question that
        got a no, or :data:`UNREVIEWED`."""
        items = {row.id: _item(row) for row in rows}
        out: dict[str, str | None] = dict.fromkeys(items)
        for judge, questions in (
            (self.first, FIRST_QUESTIONS),
            (self.second, QUESTIONS),
            (self.third, SOURCE_QUESTIONS),
        ):
            passed = {i: items[i] for i, reason in out.items() if reason is None}
            out |= _ask(judge, passed, questions)
        return out


def _ask(
    judge: Scorer, items: Mapping[str, JudgeItem], questions: Sequence[str]
) -> dict[str, str | None]:
    ask = list(items.values())
    if isinstance(judge, StoredOnlyJudge):
        ask = [i for i in ask if judge.has(i)]
    verdicts = judge.run(ask) if ask else {}
    out: dict[str, str | None] = {}
    for row_id, item in items.items():
        verdict = verdicts.get(item.custom_id)
        if verdict is None or verdict.payload is None:
            out[row_id] = UNREVIEWED
        else:
            out[row_id] = next((q for q in questions if verdict.payload[q] is not True), None)
    return out
