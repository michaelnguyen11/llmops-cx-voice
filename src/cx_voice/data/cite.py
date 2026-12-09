"""Citation markers for grounded training targets (task G.5, ADR-018, spec 2.2 and 2.7).

A grounded target is a real human agent reply with ``[n]`` markers inserted after the sentences
whose claims a ``supports`` chunk backs. Claude never returns reply text: the reply is split
into sentences by code (:func:`split_sentences`, exact byte offsets), Claude returns only which
sentence cites which chunk, and code inserts the markers (:func:`insert_markers`). Removing the
markers with :func:`cx_voice.common.schemas.strip_citations` therefore gives the original back
byte for byte, by construction; the stage still re-checks it on every row.

Marker form: one space then ``[n]`` per chunk, placed at the end of the sentence's words, before
the closing punctuation run (``.``, ``!``, ``?`` and closing quotes or brackets) and before any
trailing whitespace: ``"You can apply online."`` cited for chunks 1 and 2 becomes
``"You can apply online [1][2]."``. ``strip_citations`` removes ``[n]`` plus one space before it,
so exactly the inserted text goes away.

Sentence splitter rules (:func:`split_sentences`):

* a sentence ends after a run of ``.``, ``!`` or ``?`` (plus closing quotes/brackets) that is
  followed by whitespace or the end of the text; ``2.0``, ``www.x.com`` and ``a.b`` never split
  (no whitespace follows the dot);
* a single ``.`` does not end a sentence after a dotted initialism (``U.S.``, ``e.g.``,
  ``a.m.``), a single capital initial (``J.``), an abbreviation in :data:`ABBREVIATIONS`
  (``Dr.``, ``St.``, ``No.``) or a bare number at the start of a sentence (list item ``1.``);
  ``!`` and ``?`` always end one;
* a line break (any whitespace run containing ``\\n``) always ends a sentence;
* spans exclude surrounding whitespace; runs of spaces and trailing whitespace stay outside the
  spans, so the text between spans is never touched.

The Claude call is a labelling-style judge (same backend and model as ``score.judge``, thinking
off). Rows that fail are dropped and counted by reason (:data:`DROP_REASONS`); the caller (G.4's
variant builder) keeps only rows with ``CiteResult.cited`` set. Eval references are not passed
through here: they keep the plain human reply.

For G.4: build a :class:`CiteItem` per grounded target (reply, the ``rag_context`` chunks in
their final order and the G.3 label of each chunk keyed by chunk id), make a judge with
:func:`make_cite_judge`, then call :func:`run_cite_stage` and use ``result.cited`` of each
:class:`CiteResult`.

**Order rule.** ``[n]`` is the position in ``rag_context``, so call cite AFTER the final shuffle
(supports plus distractors). Every result carries ``chunk_ids``, the ids in the order Claude saw
them; the caller must check each kept result with :func:`assert_matches` against the row's
``rag_context`` before writing the row. Verdicts are cached per prompt, so changing the
distractor seed or the chunk order changes the prompt and throws the cite cache away.

Known limitations of the splitter (accepted): a sentence ending in a single capital letter or
single-letter word (``Option A.``) is not split; full-width punctuation (``\u3002``,
``\uff01``) does not end a sentence; a closing punctuation run that sits inside brackets gets
the marker before it (``(see form [1].)``); a reply with no terminal punctuation takes the
marker at its end.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import anthropic
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cx_voice.common.config import ScoreConfig
from cx_voice.common.judge import (
    CLI_BACKEND,
    DEFAULT_EFFORT,
    Effort,
    Judge,
    JudgeError,
    JudgeItem,
    JudgeSpec,
    JudgeStore,
    Scorer,
    Usage,
    cli_usage,
    make_client,
    total_usage,
)
from cx_voice.common.judge_cli import (
    DEFAULT_CONCURRENCY,
    DEFAULT_TIMEOUT_S,
    ClaudeCliJudge,
    estimate_cli_run,
)
from cx_voice.common.schemas import CITATION_RE, URL_RE, RagChunk, citation_numbers, strip_citations

RUBRIC_PATH: Final = Path(__file__).resolve().parents[3] / "resources" / "citation_rubric.md"
CITE_MAX_TOKENS: Final = 512
MAX_CHUNK_CHARS: Final = 2000
MAX_SENTENCE_CHARS: Final = 1000
SUPPORTS: Final = "supports"

DROP_REASONS: Final[tuple[str, ...]] = (
    "preexisting_bracket",
    "has_url",
    "no_supports",
    "no_sentences",
    "schema_invalid",
    "bad_sentence",
    "bad_verdict",
    "chunk_out_of_range",
    "cites_unsupported",
    "no_citation",
    "marker_check_failed",
)
"""Counter keys of a dropped row; judge failures are keyed by the judge's own reason."""

CITE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sentence": {"type": "integer", "description": "Sentence number Si."},
                    "chunks": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "integer", "description": "Chunk number Cn."},
                    },
                },
                "required": ["sentence", "chunks"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["citations"],
    "additionalProperties": False,
}


class SentenceCitation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    sentence: int
    chunks: list[int] = Field(min_length=1)


class CiteVerdict(BaseModel):
    """Validated judge answer: which sentence (1-based) cites which chunks (1-based)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    citations: list[SentenceCitation]


class CiteFailure(ValueError):
    """The verdict cannot be used; ``reason`` is the counter key."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# --- sentence splitter -----------------------------------------------------------------------

ABBREVIATIONS: Final = frozenset(
    {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "inc", "ltd", "co", "dept"}
)
"""Words (lower case, without the dot) after which a single ``.`` is not a sentence end."""
_END: Final = re.compile(r"([.!?]+[\"'”’)\]]*)(?:(\s+)|$)|(\s*\n\s*)")
_WORD_BEFORE: Final = re.compile(r"(\S*?)$")
_INITIALISM: Final = re.compile(r"^(?:[A-Za-z]\.)+[A-Za-z]$|^[A-Za-z]$")
_TRAILING: Final = re.compile(r"[.!?]+[\"'”’)\]]*$")


@dataclass(frozen=True)
class Span:
    """``text[start:end]`` is one sentence (no surrounding whitespace)."""

    start: int
    end: int


def _not_a_boundary(text: str, start: int, punct_at: int, punct: str) -> bool:
    """A single ``.`` after an abbreviation, initial/initialism or a leading list number."""
    if not punct.startswith(".") or punct.rstrip("\"'”’)]") != ".":
        return False
    word = _WORD_BEFORE.search(text, start, punct_at)
    token = word.group(1) if word else ""
    token = token.lstrip("([\"'“‘")
    if token.lower() in ABBREVIATIONS or _INITIALISM.match(token):
        return True
    return token.isdigit() and text[start:punct_at].strip() == token


def split_sentences(text: str) -> list[Span]:
    """Sentence spans of ``text`` with exact offsets (rules in the module docstring)."""
    spans: list[Span] = []
    start = _skip_space(text, 0)
    for m in _END.finditer(text):
        if start >= len(text):
            break
        if m.group(1) is not None:
            end = m.end(1)
            gap = m.group(2) or ""
            if _not_a_boundary(text, start, m.start(1), m.group(1)) and "\n" not in gap:
                continue
            nxt = m.end()
        else:
            end, nxt = m.start(3), m.end(3)
            if end < start:
                continue
        if end > start:
            spans.append(Span(start, end))
        start = _skip_space(text, nxt)
    if start < len(text) and text[start:].strip():
        spans.append(Span(start, len(text.rstrip())))
    return spans


def _skip_space(text: str, pos: int) -> int:
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


# --- markers ---------------------------------------------------------------------------------


def marker_position(text: str, span: Span) -> int:
    """Where the markers of a sentence go: before its closing punctuation run, never before its
    first character."""
    m = _TRAILING.search(text, span.start, span.end)
    if m is None or m.start() <= span.start:
        return span.end
    return m.start()


def insert_markers(text: str, spans: Sequence[Span], citations: Mapping[int, Sequence[int]]) -> str:
    """``text`` with `` [n]`` markers inserted for ``citations`` (1-based sentence -> chunks).

    Chunk numbers are sorted and deduplicated; a sentence with no chunks gets none. Nothing else
    changes. A sentence index outside ``1..len(spans)`` raises ``ValueError``.
    """
    inserts: list[tuple[int, str]] = []
    for i, chunks in citations.items():
        if not 1 <= i <= len(spans):
            raise ValueError(f"sentence {i} out of range 1..{len(spans)}")
        marks = "".join(
            f" [{n}]" if k == 0 else f"[{n}]" for k, n in enumerate(sorted(set(chunks)))
        )
        if marks:
            inserts.append((marker_position(text, spans[i - 1]), marks))
    out = text
    for pos, marks in sorted(inserts, reverse=True):
        out = out[:pos] + marks + out[pos:]
    return out


# --- items, prompt ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CiteItem:
    """One grounded target to mark up.

    ``chunks`` is the row's ``rag_context`` in its FINAL order; ``labels`` maps every chunk id to
    its G.3 label (``supports`` / ``partial`` / ``irrelevant``). Chunk ids must be unique.
    """

    key: str
    reply: str
    chunks: Sequence[RagChunk]
    labels: Mapping[str, str]
    context: str = ""

    def __post_init__(self) -> None:
        ids = [c.id for c in self.chunks]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate chunk ids")
        if set(ids) != set(self.labels):
            raise ValueError("labels must have exactly one entry per chunk id")

    def chunk_ids(self) -> tuple[str, ...]:
        return tuple(c.id for c in self.chunks)

    def supported(self) -> set[int]:
        """1-based positions of the ``supports`` chunks."""
        return {n for n, c in enumerate(self.chunks, 1) if self.labels[c.id] == SUPPORTS}


def _esc(text: str, limit: int) -> str:
    clipped = text if len(text) <= limit else text[:limit] + " [clipped]"
    return clipped.replace("<", "&lt;")  # data cannot close the prompt's own tags


def _esc_tail(text: str, limit: int) -> str:
    """Like :func:`_esc` but keeps the END of the text (the latest turns)."""
    clipped = text if len(text) <= limit else "[clipped] " + text[-limit:]
    return clipped.replace("<", "&lt;")


def build_user_text(item: CiteItem, spans: Sequence[Span]) -> str:
    """Judge message: context, numbered sentences ``S<i>``, labelled chunks ``C<n>``."""
    sents = "\n".join(
        f"S{i}: {_esc(item.reply[s.start : s.end], MAX_SENTENCE_CHARS)}"
        for i, s in enumerate(spans, 1)
    )
    chunks = "\n\n".join(
        f"C{n} ({item.labels[c.id]}) {_esc(c.title, 200)}\n{_esc(c.content, MAX_CHUNK_CHARS)}"
        for n, c in enumerate(item.chunks, 1)
    )
    return (
        f"<context>\n{_esc_tail(item.context, 4000)}\n</context>\n"
        f"<sentences>\n{sents}\n</sentences>\n"
        f"<chunks>\n{chunks}\n</chunks>"
    )


# --- verdict -> text -------------------------------------------------------------------------


def check_verdict(
    v: CiteVerdict, n_spans: int, n_chunks: int, supported: set[int]
) -> dict[int, list[int]]:
    """``{sentence: sorted chunk numbers}`` or a :class:`CiteFailure` with the drop reason."""
    out: dict[int, set[int]] = {}
    if len({c.sentence for c in v.citations}) != len(v.citations):
        raise CiteFailure("bad_verdict")  # a sentence listed twice (the rubric forbids it)
    for c in v.citations:
        if not 1 <= c.sentence <= n_spans:
            raise CiteFailure("bad_sentence")
        if any(not 1 <= n <= n_chunks for n in c.chunks):
            raise CiteFailure("chunk_out_of_range")
        if any(n not in supported for n in c.chunks):
            raise CiteFailure("cites_unsupported")
        out.setdefault(c.sentence, set()).update(c.chunks)
    cited = {i: sorted(ns) for i, ns in out.items() if ns}
    if not cited:
        raise CiteFailure("no_citation")
    return cited


def final_checks(original: str, cited: str, n_chunks: int) -> bool:
    """Hard checks on the final text: markers strip back to the original; every ``n`` in range."""
    return strip_citations(cited) == original and all(
        1 <= n <= n_chunks for n in citation_numbers(cited)
    )


@dataclass(frozen=True)
class CiteResult:
    """Outcome for one item: ``cited`` is the marked text, or ``None`` with a drop ``reason``."""

    key: str
    original: str
    cited: str | None = None
    reason: str | None = None
    sentences: int = 0
    sentences_cited: int = 0
    markers: int = 0
    chunk_ids: tuple[str, ...] = ()
    """Ids of the chunks in the order Claude saw them: ``[n]`` is ``chunk_ids[n - 1]``."""

    @property
    def ok(self) -> bool:
        return self.cited is not None


def _drop(item: CiteItem, reason: str, sentences: int = 0) -> CiteResult:
    return CiteResult(item.key, item.reply, None, reason, sentences, chunk_ids=item.chunk_ids())


def _precheck(item: CiteItem) -> tuple[list[Span], str | None]:
    """Spans of the reply and the reason it cannot be sent to Claude (``None``: it can)."""
    if CITATION_RE.search(item.reply):
        return [], "preexisting_bracket"
    if URL_RE.search(item.reply):
        return [], "has_url"
    if not item.supported():
        return [], "no_supports"
    spans = split_sentences(item.reply)
    return spans, None if spans else "no_sentences"


def build_result(item: CiteItem, spans: Sequence[Span], payload: dict[str, Any]) -> CiteResult:
    """Validate a judge payload and insert the markers; any failure is a dropped result."""
    n = len(spans)
    try:
        verdict = CiteVerdict.model_validate(payload)
        cited_map = check_verdict(verdict, n, len(item.chunks), item.supported())
    except ValidationError:
        return _drop(item, "schema_invalid", n)
    except CiteFailure as exc:
        return _drop(item, exc.reason, n)
    text = insert_markers(item.reply, spans, cited_map)
    if not final_checks(item.reply, text, len(item.chunks)):
        return _drop(item, "marker_check_failed", n)
    return CiteResult(
        item.key,
        item.reply,
        text,
        None,
        n,
        len(cited_map),
        sum(len(v) for v in cited_map.values()),
        item.chunk_ids(),
    )


def assert_matches(result: CiteResult, rag_context: Sequence[RagChunk]) -> None:
    """Raise ``ValueError`` unless ``rag_context`` has the chunks Claude saw, in that order.

    Call it on every kept result before writing the row: ``[n]`` means ``rag_context[n - 1]``.
    """
    got = tuple(c.id for c in rag_context)
    if got != result.chunk_ids:
        raise ValueError(
            f"rag_context order differs from the order cited for {result.key}: "
            f"cited {result.chunk_ids}, row {got}"
        )


# --- report ----------------------------------------------------------------------------------


@dataclass
class CiteReport:
    model: str = ""
    backend: str = ""
    cli_version: str = ""
    judge_digest: str = ""
    items: int = 0
    sent: int = 0
    cited: int = 0
    dropped: Counter[str] = field(default_factory=Counter)
    markers_per_row: Counter[int] = field(default_factory=Counter)
    """Histogram over kept rows: number of markers -> rows."""
    sentences: int = 0
    """Sentences of the kept rows."""
    sentences_cited: int = 0
    usage: Usage = field(default_factory=Usage)
    calls: int = 0
    thinking_tokens: int = 0
    wall_seconds: float = 0.0

    def cited_share(self) -> float:
        """Share of sentences (kept rows) that carry a marker."""
        return self.sentences_cited / self.sentences if self.sentences else 0.0

    def as_metrics(self) -> dict[str, float]:
        out: dict[str, float] = {
            "cite.items": self.items,
            "cite.sent": self.sent,
            "cite.cited": self.cited,
            "cite.dropped": sum(self.dropped.values()),
            "cite.sentences_cited_share": self.cited_share(),
            "cite.cli.calls": self.calls,
            "cite.cli.thinking_tokens": self.thinking_tokens,
            "cite.tokens.input": self.usage.input_tokens,
            "cite.tokens.cache_read": self.usage.cache_read_tokens,
            "cite.tokens.cache_creation": self.usage.cache_creation_tokens,
            "cite.tokens.output": self.usage.output_tokens,
            "cite.wall_seconds": self.wall_seconds,
        }
        out.update({f"cite.drop.{k}": v for k, v in sorted(self.dropped.items())})
        return out

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "backend": self.backend,
            "cli_version": self.cli_version,
            "judge_digest": self.judge_digest,
            "items": self.items,
            "sent": self.sent,
            "cited": self.cited,
            "dropped": dict(sorted(self.dropped.items())),
            "markers_per_row": dict(sorted(self.markers_per_row.items())),
            "sentences": self.sentences,
            "sentences_cited": self.sentences_cited,
            "sentences_cited_share": round(self.cited_share(), 3),
            "thinking_tokens": self.thinking_tokens,
            "wall_seconds": round(self.wall_seconds, 1),
        }


# --- judge -----------------------------------------------------------------------------------


def load_rubric(path: Path | None = None) -> str:
    return (path or RUBRIC_PATH).read_text(encoding="utf-8")


def build_cite_spec(
    cfg: ScoreConfig, rubric: str | None = None, *, effort: Effort = DEFAULT_EFFORT
) -> JudgeSpec:
    """Same backend and model as the scorer; the rubric text is part of the spec digest."""
    if cfg.judge.backend not in ("anthropic", CLI_BACKEND):
        raise JudgeError("score.judge.backend must be 'claude_cli' or 'anthropic'")
    return JudgeSpec(
        model=cfg.judge.model,
        system=rubric if rubric is not None else load_rubric(),
        schema=CITE_SCHEMA,
        output_model=CiteVerdict,
        effort=effort,
        max_tokens=CITE_MAX_TOKENS,
    )


def cite_run_name(cfg: ScoreConfig) -> str:
    return "judge-" + build_cite_spec(cfg).digest()


def make_cite_judge(
    cfg: ScoreConfig,
    run_dir: Path,
    *,
    client: anthropic.Anthropic | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    claude: str = "claude",
) -> Scorer:
    """Judge with a resumable store at ``run_dir`` (``$CXV_RUNS_DIR/cite/judge-<digest>``)."""
    spec = build_cite_spec(cfg)
    store = JudgeStore(run_dir, spec)
    if cfg.judge.backend == CLI_BACKEND:
        return ClaudeCliJudge(
            spec, store=store, concurrency=concurrency, timeout_s=timeout_s, claude=claude
        )
    return Judge(client or make_client(), spec, store=store)


# --- stage -----------------------------------------------------------------------------------


def cite_targets(
    items: Sequence[CiteItem],
    judge: Scorer,
    *,
    report: CiteReport | None = None,
    on_plan: Callable[[str], None] | None = None,
) -> tuple[list[CiteResult], CiteReport]:
    """Insert citation markers into each item's reply; one result per item, in order.

    Items whose reply already matches ``CITATION_RE``, that have no ``supports`` chunk or no
    sentence are dropped before any call. Duplicate ``key`` values are an error (the key is the
    judge's cache id). Kept results carry ``cited``; dropped ones a reason from
    :data:`DROP_REASONS` or the judge's failure reason, and are counted in the report.
    """
    keys = [i.key for i in items]
    if len(set(keys)) != len(keys):
        raise JudgeError("duplicate CiteItem keys")
    rep = report if report is not None else CiteReport()
    rep.items = len(items)
    rep.backend = str(getattr(judge, "backend", "anthropic"))
    pending: list[tuple[CiteItem, list[Span]]] = []
    results: dict[str, CiteResult] = {}
    for item in items:
        spans, reason = _precheck(item)
        if reason is None:
            pending.append((item, spans))
        else:
            results[item.key] = _drop(item, reason, len(spans))
    rep.sent = len(pending)
    if on_plan is not None:
        on_plan(_plan_text(rep.backend, len(pending), judge))
    judge_items = [JudgeItem(i.key, build_user_text(i, sp)) for i, sp in pending]
    started = time.monotonic()
    verdicts = judge.run(judge_items, mode="sync") if judge_items else {}
    rep.wall_seconds = time.monotonic() - started
    sync, batch = total_usage(verdicts.values())
    cli, rep.calls, rep.thinking_tokens = cli_usage(verdicts.values())
    rep.usage = sync + batch + cli
    rep.cli_version = str(getattr(judge, "cli_version", lambda: "")())
    for item, spans in pending:
        v = verdicts[item.key]
        if v.payload is None:
            results[item.key] = _drop(item, (v.reason or "no_verdict").split(":", 1)[0], len(spans))
        else:
            results[item.key] = build_result(item, spans, v.payload)
    out = [results[k] for k in keys]
    _tally(rep, out)
    return out, rep


def _tally(rep: CiteReport, results: Sequence[CiteResult]) -> None:
    for r in results:
        if r.cited is None:
            rep.dropped[r.reason or "unknown"] += 1
            continue
        rep.cited += 1
        rep.markers_per_row[r.markers] += 1
        rep.sentences += r.sentences
        rep.sentences_cited += r.sentences_cited


def _plan_text(backend: str, n_calls: int, judge: Scorer) -> str:
    if backend == CLI_BACKEND:
        conc = int(getattr(judge, "concurrency", DEFAULT_CONCURRENCY))
        return "cite: " + estimate_cli_run(n_calls, conc).describe()
    return f"cite: {backend}: {n_calls} targets to mark up"


def run_cite_stage(
    items: Sequence[CiteItem],
    cfg: ScoreConfig,
    judge: Scorer,
    *,
    on_plan: Callable[[str], None] | None = None,
) -> tuple[list[CiteResult], CiteReport]:
    """Stage entry for the variant builder: :func:`cite_targets` plus the run identity.

    Build ``judge`` with :func:`make_cite_judge` at ``$CXV_RUNS_DIR/cite/<cite_run_name(cfg)>`` so
    verdicts are cached across runs (item key + rubric/model digest). Keep the results whose
    ``cited`` is not ``None`` as the row's target text; the report goes to MLflow via
    :meth:`CiteReport.as_metrics`.
    """
    rep = CiteReport(model=cfg.judge.model, judge_digest=build_cite_spec(cfg).digest())
    return cite_targets(items, judge, report=rep, on_plan=on_plan)


__all__ = [
    "CiteItem",
    "assert_matches",
    "CiteReport",
    "CiteResult",
    "CiteVerdict",
    "Span",
    "build_cite_spec",
    "cite_run_name",
    "cite_targets",
    "insert_markers",
    "make_cite_judge",
    "run_cite_stage",
    "split_sentences",
]
