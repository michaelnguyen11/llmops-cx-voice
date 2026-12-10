"""Mine real agent link phrases from the plain-voice chats (G.5, spec 2.2 target rule 3).

Rule 3 appends ONE closing line such as ``Here's the article: {{link:n}}`` to a grounded target
that has no link. The line must be a phrase real agents wrote, not one we invented. This module
reads the loader output (URLs are still in the text: the clean stage strips them) of the
plain-voice sources, takes the clause that leads into each URL, and keeps only the short, generic,
PII-free ones.

Pipeline per agent turn that holds a raw URL (:func:`~cx_voice.common.schemas.url_spans`), per URL:

1. the *clause* before it, from the last sentence end on the same line, and the few words after it
   (at most :data:`MAX_TAIL_WORDS`, only when the URL is followed by nothing else on its sentence);
2. :func:`candidate` normalises it: a leading interjection ("Sure,") is dropped, the text is
   lower-cased, the first letter capitalised, the URL becomes ``{{link:n}}``;
3. :func:`reject_reason` keeps it only when every word is in :data:`GENERIC_WORDS` (an allow-list
   of function words and generic link words: no brand, product, name, handle, number or e-mail can
   pass), it has 2 to :data:`MAX_WORDS` words, it is not a bare URL, and it is a whole line (it
   ends with a colon before the link or holds a :data:`LINK_NOUNS` word: "Check {{link:n}}" is a
   fragment).

Phrases seen at least ``min_count`` times become the curated list; selection per row is
deterministic (:func:`pick`). The result is ``resources/link_phrases.json`` with the source counts
and the number of candidates filtered out, per reason.

Re-run (needs the raw sources: ABCD json, the Twitter and Ubuntu HF datasets in the local cache)::

    uv run python -m cx_voice.data.link_mining --config configs/data/grounded-pilot.yaml \
        --out resources/link_phrases.json

Deterministic: same loader output, same file. Standard library plus the loaders only.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Final

from cx_voice.common.schemas import url_spans

PLACEHOLDER: Final = "{{link:n}}"
"""Where the position goes in a template; :func:`render_line` fills it."""
SOURCES: Final = ("abcd", "twitter", "ubuntu")
"""The plain-voice chats the phrases are mined from."""
MAX_WORDS: Final = 9
"""A phrase has at most this many words (the placeholder not counted)."""
MAX_TAIL_WORDS: Final = 4
MIN_COUNT: Final = 5
"""A phrase must be seen this often to be kept (a one-off is a person's habit, not a pattern)."""
MAX_PHRASES: Final = 12
RESOURCE: Final = Path(__file__).resolve().parents[3] / "resources" / "link_phrases.json"

GENERIC_WORDS: Final[frozenset[str]] = frozenset(
    [
        "a",
        "about",
        "all",
        "also",
        "an",
        "and",
        "answer",
        "answers",
        "any",
        "are",
        "article",
        "articles",
        "as",
        "at",
        "attached",
        "available",
        "be",
        "below",
        "by",
        "can",
        "check",
        "could",
        "details",
        "do",
        "docs",
        "documentation",
        "does",
        "find",
        "follow",
        "for",
        "from",
        "get",
        "give",
        "go",
        "good",
        "guide",
        "guides",
        "had",
        "has",
        "have",
        "help",
        "helpful",
        "helps",
        "here",
        "here's",
        "here",
        "is",
        "hope",
        "how",
        "i",
        "i'd",
        "i'll",
        "i'm",
        "i've",
        "if",
        "in",
        "info",
        "information",
        "instructions",
        "is",
        "it",
        "it's",
        "just",
        "let",
        "like",
        "link",
        "links",
        "look",
        "make",
        "may",
        "me",
        "more",
        "need",
        "on",
        "one",
        "or",
        "other",
        "out",
        "page",
        "pages",
        "please",
        "read",
        "refer",
        "relevant",
        "resource",
        "resources",
        "see",
        "should",
        "some",
        "steps",
        "take",
        "that",
        "that's",
        "the",
        "their",
        "them",
        "these",
        "this",
        "those",
        "to",
        "topic",
        "us",
        "use",
        "useful",
        "view",
        "visit",
        "want",
        "website",
        "we",
        "we'll",
        "we're",
        "what",
        "where",
        "will",
        "with",
        "would",
        "yes",
        "you",
        "you'll",
        "you're",
        "you've",
        "your",
    ]
)
"""Every word of a kept phrase is here: function words and generic link words. An allow-list, so a
brand, a product, a name, a handle, a number or an address can never pass; what it lets through is
audited by reading the curated file. Words that point at the conversation ("next", "above",
"previous") are left out: a closing line must stand alone."""

LINK_NOUNS: Final[frozenset[str]] = frozenset(
    [
        "article",
        "articles",
        "details",
        "docs",
        "documentation",
        "guide",
        "guides",
        "info",
        "information",
        "instructions",
        "link",
        "links",
        "page",
        "pages",
        "resource",
        "resources",
        "site",
        "steps",
        "topic",
        "website",
    ]
)
"""A phrase without a colon needs one of these, so "Check" and "Use" (a verb and a bare link) are
fragments, not link lines."""

_LEAD_INTERJECTION = re.compile(
    r"^(?:sure|yes|ok|okay|hi|hello|hey|thanks|thank you|great)\b[,.!]?\s*", re.I
)
_SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*\s+")
_WORD = re.compile(r"[A-Za-z][A-Za-z']*|[^\sA-Za-z]+")
_TAIL_CLOSING = ".!?)"


def clause_around(text: str, start: int, end: int) -> tuple[str, str]:
    """``(lead, tail)`` of the URL ``text[start:end]``: the clause before it on its line (from the
    last sentence end) and the rest of its sentence after it."""
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    line_end = len(text) if line_end < 0 else line_end
    left, right = text[line_start:start], text[end:line_end]
    cut = 0
    for m in _SENTENCE_END.finditer(left):
        cut = m.end()
    tail_m = _SENTENCE_END.search(right)
    tail = right[: tail_m.start()] if tail_m else right
    return left[cut:].strip(), tail.strip(_TAIL_CLOSING + " \t")


def candidate(lead: str, tail: str) -> str | None:
    """The normalised template of a clause, or ``None`` when nothing is left. The URL is
    :data:`PLACEHOLDER`; a trailing ``:`` is kept (it is part of how agents write the line)."""
    lead = _LEAD_INTERJECTION.sub("", lead.strip())
    lead = re.sub(r"\s+", " ", lead).strip().lower()
    tail = re.sub(r"\s+", " ", tail).strip().lower()
    if not lead and not tail:
        return None
    text = f"{lead} {PLACEHOLDER}".strip()
    if tail:
        text = f"{text} {tail}"
    text = text.replace("{{link:n}}", "\x00")
    text = re.sub(r"\bi\b", "I", text)
    text = text[:1].upper() + text[1:]
    return text.replace("\x00", PLACEHOLDER)


def reject_reason(template: str) -> str | None:
    """Why a template cannot be a closing link line; ``None`` when it can."""
    body = template.replace(PLACEHOLDER, " ")
    if "\n" in body:
        return "multi_line"
    words = re.findall(r"[A-Za-z][A-Za-z']*|\d+|[^\s\w:,.!?'-]", body)
    if any(not re.fullmatch(r"[A-Za-z][A-Za-z']*", w) for w in words):
        return "digits_or_symbols"
    n = len(words)
    if n == 0:
        return "no_words"
    if n > MAX_WORDS:
        return "too_long"
    unknown = [w for w in words if w.lower() not in GENERIC_WORDS]
    if unknown:
        return "non_generic_word"
    if template.count(PLACEHOLDER) != 1:
        return "placeholder_count"
    colon = template.split(PLACEHOLDER)[0].rstrip().endswith(":")
    if n < 2 or not (colon or any(w.lower() in LINK_NOUNS for w in words)):
        return "fragment"
    return None


def candidates(text: str) -> Iterable[tuple[str | None, str | None]]:
    """``(template, reason)`` per URL of one agent turn: a template to check with
    :func:`reject_reason`, or ``(None, reason)`` when the URL has no usable clause (``bare_url``)
    or is followed by more than :data:`MAX_TAIL_WORDS` words or another URL (``url_context``)."""
    spans = url_spans(text)
    for i, (s, e) in enumerate(spans):
        lead, tail = clause_around(text, s, e)
        nxt = spans[i + 1][0] if i + 1 < len(spans) else None
        if len(tail.split()) > MAX_TAIL_WORDS or (nxt is not None and nxt < e + len(tail) + 2):
            yield None, "url_context"
            continue
        out = candidate(lead, tail)
        yield (out, None) if out is not None else (None, "bare_url")


def mine(
    turns_by_source: Mapping[str, Iterable[str]], *, min_count: int = MIN_COUNT
) -> dict[str, Any]:
    """The resource document from ``source -> agent turn texts`` (loader output, URLs intact)."""
    counts: Counter[str] = Counter()
    by_source: dict[str, Counter[str]] = {}
    stats: dict[str, dict[str, int]] = {}
    filtered: Counter[str] = Counter()
    for source, texts in turns_by_source.items():
        c: Counter[str] = Counter()
        st = {"agent_turns": 0, "turns_with_url": 0, "urls": 0, "kept_candidates": 0}
        for text in texts:
            st["agent_turns"] += 1
            found = list(candidates(text)) if url_spans(text) else []
            st["turns_with_url"] += bool(found)
            st["urls"] += len(found)
            for cand, reason in found:
                if cand is not None:
                    reason = reject_reason(cand)
                if reason is not None or cand is None:
                    filtered[reason or "bare_url"] += 1
                    continue
                st["kept_candidates"] += 1
                c[cand] += 1
        by_source[source], stats[source] = c, st
        counts.update(c)
    seen_once = sum(1 for n in counts.values() if n < min_count)
    ranked = sorted(
        ((t, n) for t, n in counts.items() if n >= min_count), key=lambda x: (-x[1], x[0])
    )
    kept = ranked[:MAX_PHRASES]
    return {
        "version": 1,
        "placeholder": PLACEHOLDER,
        "miner": "cx_voice.data.link_mining",
        "params": {"min_count": min_count, "max_words": MAX_WORDS, "max_phrases": MAX_PHRASES},
        "sources": stats,
        "filtered": dict(sorted(filtered.items())),
        "distinct_generic_candidates": len(counts),
        "dropped_below_min_count": seen_once,
        "phrases": [
            {
                "template": t,
                "count": n,
                "by_source": {s: by_source[s][t] for s in by_source if by_source[s][t]},
            }
            for t, n in kept
        ],
    }


def load_phrases(path: Path = RESOURCE) -> list[str]:
    """The curated templates, in file order (each holds exactly one :data:`PLACEHOLDER`)."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    out = [str(p["template"]) for p in doc["phrases"]]
    if not out or any(t.count(PLACEHOLDER) != 1 for t in out):
        raise ValueError(f"{path}: every template needs exactly one {PLACEHOLDER}")
    return out


def render_line(template: str, n: int) -> str:
    """``template`` with ``{{link:n}}`` for ``n`` (1-based chunk position)."""
    return template.replace(PLACEHOLDER, "{{link:" + str(n) + "}}")


def _agent_turns(source: str, config: Path) -> Iterable[str]:
    from cx_voice.common.config import load_data_config
    from cx_voice.data.loaders import load_source

    cfg = load_data_config(config)
    for conv in load_source(source, cfg.sources[source]):
        for turn in conv.turns:
            if turn.role == "agent":
                yield turn.text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=RESOURCE)
    ap.add_argument("--min-count", type=int, default=MIN_COUNT)
    args = ap.parse_args(argv)
    doc = mine({s: _agent_turns(s, args.config) for s in SOURCES}, min_count=args.min_count)
    args.out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(doc['phrases'])} phrases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
