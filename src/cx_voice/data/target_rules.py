"""Two rules for replies the assistant must not learn, applied in the format stage (1.6, FR-D6).

They run after scoring, so the judge's stored verdicts stay valid: the verdict store is keyed by
the text the judge saw.

* :func:`strip_signature`: staff sign their comments ("Thanks,\\n\\nMichael"). The name is a
  redaction surrogate, and the assistant would learn to sign as a person.
* :func:`claims_change`: staff report their own work ("I've pushed a fix"). The assistant cannot
  change code, documentation or a customer's data, so the claim would be false.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Mapping, Sequence
from typing import Final

from cx_voice.common.config import SourceRole
from cx_voice.common.schemas import Conversation
from cx_voice.data.redact import TICKET_NAMES, known_names

_NAME_LINE = re.compile(r"[^\w`#|>*]{0,4}([^\W\d_]+)(?: [^\W\d_a-z][\w'-]*\.?)?[ .,!]*")
_TITLE_LINE = re.compile(
    r"(?i:\[?(?:[\w&]+ ){0,3}(?:atlassian|mongodb|sonatype|jfrog|bug ?(?:master|wrangler)|"
    r"developer|engineer|manager|support)(?:[ ,]+\w+){0,2}\]?\.?)"
)
_CLOSING_LINE = re.compile(
    r"(?i:(?:(?:thanks|thank you) (?:&|and) )?(?:(?:best|kind|warm|many) )?regards?"
    r"|cheers|all the best|best(?: wishes)?|sincerely|gratefully|yours)[ ,.!]*"
)
_THANKS_LINE = re.compile(r"(?i:(?:many )?(?:thanks|thank you)\b[^.?]{0,40})[,.!]*")
_LIST_ITEM = re.compile(r"[-\u2013]\s")
MAX_TITLE_LINES: Final = 2


@functools.cache
def _first_names() -> frozenset[str]:
    """Casefolded names a signature can hold: the surrogates redaction writes, and real names."""
    from faker.providers.person.en_US import Provider

    return known_names() | TICKET_NAMES | {n.casefold() for n in Provider.first_names}


def _is_name_line(line: str) -> bool:
    m = _NAME_LINE.fullmatch(line)
    return m is not None and m[1].casefold() in _first_names()


def _drop_signature(lines: list[str], at: int, end: int) -> list[str]:
    """Remove ``lines[at:end]`` (name and titles) and the closing word above them."""
    head = "\n".join(lines[:at]).rstrip().split("\n")
    if len(head) > 1 and _CLOSING_LINE.fullmatch(head[-1].strip()):
        head = "\n".join(head[:-1]).rstrip().split("\n")
    if head[-1].endswith(","):  # "Hope this helps,"
        head[-1] = head[-1][:-1] + "."
    return head + lines[end:]


def strip_signature(text: str) -> str:
    """Remove a signature: a name line, the job title under it and the closing word above it.

    The name stands on a line of its own below other text: on the last line, above a job title, or
    under a closing word with a footnote or postscript after it.
    """
    lines = text.rstrip().split("\n")
    for at in range(len(lines) - 1, 0, -1):
        line = lines[at].strip()
        if not _is_name_line(line):
            continue
        above = next((x.strip() for x in reversed(lines[:at]) if x.strip()), "")
        if _LIST_ITEM.match(line) and _LIST_ITEM.match(above):
            continue
        end = at + 1
        while end < min(len(lines), at + 1 + MAX_TITLE_LINES) and _TITLE_LINE.fullmatch(
            lines[end].strip()
        ):
            end += 1
        closed = _CLOSING_LINE.fullmatch(above) or _THANKS_LINE.fullmatch(above)
        if end == len(lines) or end > at + 1 or closed:
            return "\n".join(_drop_signature(lines, at, end))
    return text


def strip_signatures(
    convs: Sequence[Conversation], roles: Mapping[str, SourceRole]
) -> tuple[list[Conversation], int]:
    """Apply :func:`strip_signature` to every agent turn of the ``voice`` sources.

    Targets and history both change, so the assistant sees no signed reply. Returns the
    conversations (the input is not modified) and the number of changed turns.
    """
    out: list[Conversation] = []
    changed = 0
    for conv in convs:
        if roles[conv.source] == "voice":
            turns = [
                t.model_copy(update={"text": strip_signature(t.text)}) if t.role == "agent" else t
                for t in conv.turns
            ]
            n = sum(a.text != b.text for a, b in zip(turns, conv.turns, strict=True))
            if n:
                changed += n
                conv = conv.model_copy(update={"turns": turns})
        out.append(conv)
    return out, changed


_REST = r"(?:[^.!?\n]|[.!?](?=\S)){0,80}"  # up to 80 characters of the same sentence
_I = r"\bi(?:'ve| have)? "
_WE = r"\bwe(?:'ve| have)? "
_ADVERB = (
    r"(?:(?:just|also|now|already|recently|actually|since|manually|gone ahead and|"
    r"went ahead and) )*"
)
_NOT_PRODUCT = (  # the customer's code, a test, or the ticket itself
    r" my\b| your (?:code|quer|program|test|example|sample)"
    r"| (?:(?:the|this|that|an?)(?: [\w']+)? )?"
    r"(?:ticket|issue|bug|summary|title|subject|description|comment)\b"
    r"| (?-i:[A-Z]{2,}-\d)|" + _REST + r"\b(?:my test|test program|bugs to fix)\b"
)
_ON_TICKET = (
    r"(?!" + _REST + r"\b(?:attachments?|tickets?|issue|comments?|image|screenshot|zip|watcher|"
    r"link|locally)\b)"
)
_REPO = r"(?:the|your) (?:[\w']+ )?(?:repo(?:sitory)?(?:'s)?|account|parameter|state)\b"
_PRODUCT = (
    r"(?:fix(?:es)?|hotfix|patch|workaround|commit|pull request|pr|changes?|modifications?|"
    r"improvements?|code|class|script|config|defaults?|specs?|extension|check|handling|"
    r"try catch|logging|headers?|driver|imports|column|styling|entry|record|master|"
    r"next (?:update|version|release)|documentation|docs?|release notes|faq|kb|readme|"
    r"install guide|instructions)"
)
_CLAIMS = re.compile(
    # "I've fixed", "I just pushed": the verb alone says that the product or its data changed
    rf"{_I}{_ADVERB}(?:fixed|patched|pushed|committed|merged|deployed|rolled out|released|"
    rf"implemented|corrected|improved|bumped|reverted)\b"
    # "I've updated the docs": these verbs need an object of the product, not "your query"
    rf"|{_I}{_ADVERB}(?:added|changed|updated|made|put|removed|modified|rewrote|rewritten)\b"
    rf"(?!{_NOT_PRODUCT}){_REST}\b{_PRODUCT}\b"
    rf"|{_I}{_ADVERB}(?:opened|created|submitted) an? (?:[\w-]+ ){{0,3}}"
    r"(?:pull request|pr|fix|patch)\b"
    # a customer's data or a service: "I've deleted the repository", "we've reset your account"
    rf"|(?:{_I}|{_WE}){_ADVERB}(?:deleted|reset|cleared|rebuilt|re-?enabled|deactivated|"
    rf"cleaned (?:it|them|this) up)\b{_ON_TICKET}"
    rf"|(?:{_I}|{_WE}){_ADVERB}(?:changed|updated|set) {_REPO}"
    rf"|\bi(?:'ve| have) {_ADVERB}removed\b{_ON_TICKET}"
    # "we fixed this in 3.4" is a fact about a release and stays; work done just now is a claim
    rf"|{_WE}{_ADVERB}(?:pushed|committed|deployed|rolled out|put (?:out|in) a)\b"
    rf"|{_WE}(?:just|now) (?:fixed|merged|added|changed|updated(?! to))\b"
    # "Fixed, thanks", "added debugging": the same without a subject
    r"|\A(?:fixed(?! (?:in|by|as|due|with)\b)|added(?! (?-i:[A-Z]{2,}-\d))|pushed|committed|"
    r"merged|patched|removed|implemented|updated|released)\b"
    r"(?! \w+ (?:is|are|was|were|will|can)\b)",
    re.I,
)
_FENCE = re.compile(r"```.*?(?:```|\Z)|^>.*?$", re.S | re.M)


def claims_change(text: str) -> bool:
    """True when the reply says that its author changed code, documentation or stored data.

    Code blocks and quoted lines are ignored. Opened tickets ("I've filed SERVER-1") do not count.
    """
    return _CLAIMS.search(_FENCE.sub("", text).replace("\u2019", "'").strip()) is not None
