"""Gold-reply normalisation for ``cxv eval select --reference human`` (task 4.3, spec 5).

The judge is asked which reply a real agent wrote, so debris from the data pipeline in the gold
reply becomes a giveaway: on pilot B / D1 / D2 vs human, every gold reply carrying it was a loss
for the candidate, and the judge's rationales name it ("double-escaped ampersand", "the link
placeholder is broken where a URL was stripped out", agent sign-offs, @handles; 4.3 calibration,
MLflow run 504d553b654b45b0a9e06dc1e80f951c). ``v1`` removes that debris and keeps everything a
human agent really typed.

``v1`` rules, in order (each counted when it changes a reply):

- ``unescape``: HTML entities (``&amp;`` -> ``&``), left over from the scraped tweets.
- ``handle``: anonymised ``@handle`` tokens at the start of a line (``@513562 Thanks``).
- ``signoff`` (Twitter rows only): a trailing agent signature, ``-Rachel``, ``*HollyAdams``,
  ``^AB``, initials after a sentence (``... number. TT``), or one name after a sentence or after
  ``Thanks`` / ``Take care`` / ``Cheers`` / ``Regards`` (that word is kept).
- ``junk``: a trailing backslash or pipe.

Excluded from L2 (counted by reason; inserting a placeholder would be a new tell):

- ``stripped_link``: a stub where a URL was removed (``here:.``, a reply ending in ``:``, "link
  below" with no URL in the reply).
- ``redaction_false_positive``: a known redaction slip, ``Happy <First> <Last>`` at the end of a
  reply (a redacted "Happy hunting").
- ``empty``: nothing left after the rules.

Kept as they are: typos, casing, punctuation, self-corrections, line breaks, emoticons and the
redaction's place-name surrogates (consistent with the conversation, never cited by the judge).
"""

from __future__ import annotations

import html
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

VERSION: Final = "v1"
VERSIONS: Final = ("v1",)
OFF: Final = "off"

_HANDLE: Final = re.compile(r"^(?:[ \t]*@\w+[ \t]*)+", re.MULTILINE)
_SIGN_STOP: Final = frozenset(
    {
        "Thanks",
        "Thank",
        "You",
        "Help",
        "Hello",
        "Hi",
        "DM",
        "Yes",
        "No",
        "Ok",
        "Okay",
        "OK",
        "Sure",
        "Great",
        "Cheers",
        "Today",
        "Tomorrow",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        "Please",
        "Again",
        "Here",
        "There",
        "Bye",
        "Regards",
        "Soon",
        "Enjoy",
        "Welcome",
        "Thx",
        "Thanx",
        "Ty",
    }
)
_SIGN_MARK: Final = re.compile(
    r"\s*[-–~*^]\s*\*?(?P<name>[A-Z][a-z]+(?:[A-Z][a-z]+)?|[A-Z]{1,3})\s*$"
)
_SIGN_AFTER_WORD: Final = re.compile(
    r"(?P<keep>\b(?:Thanks|Thank you|Take care|Cheers|Regards)),?\s+(?P<name>[A-Z][a-z]+)\s*$"
)
_SIGN_AFTER_SENTENCE: Final = re.compile(r"(?P<keep>[.!?)])\s+(?P<name>[A-Z][a-z]+|[A-Z]{2,3})\s*$")
_JUNK: Final = re.compile(r"\s*[\\|]+\s*$")
_STUB: Final = re.compile(r"\w:\s*\.(?:\s|$)|:\s*$")
_LINK_WORDS: Final = re.compile(r"\blink (?:below|above)\b", re.IGNORECASE)
_URL: Final = re.compile(r"https?://|www\.", re.IGNORECASE)
_REDACTION_FP: Final = re.compile(r"\bHappy [A-Z][a-z]+ [A-Z][a-z]+\s*[.!]?\s*$")


def _signoff(text: str) -> str:
    m = _SIGN_MARK.search(text)
    if m and m.group("name") not in _SIGN_STOP:
        return text[: m.start()].rstrip()
    m = _SIGN_AFTER_WORD.search(text)
    if m and m.group("name") not in _SIGN_STOP:
        return text[: m.end("keep")].rstrip()
    m = _SIGN_AFTER_SENTENCE.search(text)
    if m and m.group("name") not in _SIGN_STOP:
        return text[: m.end("keep")].rstrip()
    return text


def exclusion(text: str) -> str | None:
    """Why a gold reply is left out of L2 under ``v1``, or ``None``."""
    if _STUB.search(text) or (_LINK_WORDS.search(text) and not _URL.search(text)):
        return "stripped_link"
    if _REDACTION_FP.search(text):
        return "redaction_false_positive"
    return None


def normalise(text: str, source: str) -> tuple[str, list[str]]:
    """``v1`` normalised text and the rules that changed it. ``source`` is the row's source
    (``twitter`` enables the sign-off rule)."""
    rules: list[str] = []
    out = text
    for rule, fn in (
        ("unescape", html.unescape),
        ("handle", lambda s: _HANDLE.sub("", s)),
        ("signoff", _signoff if source == "twitter" else (lambda s: s)),
        ("junk", lambda s: _JUNK.sub("", s)),
    ):
        new = fn(out)
        if new != out:
            rules.append(rule)
            out = new
    return out.strip() if rules else out, rules


@dataclass
class Normalised:
    """What :func:`apply` did: the replies to judge and the record for the report and MLflow."""

    version: str
    replies: list[str]
    """Normalised gold replies, aligned with the items (an excluded item keeps its raw reply)."""
    excluded: dict[str, str] = field(default_factory=dict)
    """Item id -> exclusion reason; these prompts are not judged."""
    changed: Counter[str] = field(default_factory=Counter)
    """Replies changed, per rule."""
    n_changed: int = 0

    def doc(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "changed": self.n_changed,
            "changed_by_rule": dict(sorted(self.changed.items())),
            "excluded": len(self.excluded),
            "excluded_by_reason": dict(sorted(Counter(self.excluded.values()).items())),
            "excluded_ids": sorted(self.excluded),
        }


def source_of(item: Mapping[str, Any]) -> str:
    """The row's source: ``source`` if the item has one, else the id prefix (``twitter:...``)."""
    return str(item.get("source") or str(item.get("id", "")).split(":", 1)[0])


def apply(items: Sequence[Mapping[str, Any]], gold: Sequence[str], version: str) -> Normalised:
    if version not in VERSIONS:
        raise ValueError(f"unknown gold normalisation {version!r} (known: {', '.join(VERSIONS)})")
    res = Normalised(version, [])
    for it, raw in zip(items, gold, strict=True):
        text, rules = normalise(raw, source_of(it))
        why = exclusion(text) or (None if text.strip() else "empty")
        if why:
            res.excluded[str(it["id"])] = why
            res.replies.append(raw)
            continue
        res.replies.append(text)
        if rules:
            res.n_changed += 1
            res.changed.update(rules)
    return res


__all__ = ["OFF", "VERSION", "VERSIONS", "Normalised", "apply", "exclusion", "normalise"]
