"""Reply generators and chunk setups for the render tests and ``render_diff.py`` (task G.10).

One place for the adversarial replies, so ``tests/common/test_links.py`` (property tests) and
``reports/eval/render_diff.py`` (main versus PR comparison) run the same set. CPU only, no I/O
except :func:`literals_of_test_file`.
"""

# ruff: noqa: E501

from __future__ import annotations

import ast
import json
from pathlib import Path

from cx_voice.common.schemas import RagChunk

ROOT = Path(__file__).resolve().parents[2]

URL1 = "https://docs.example.com/core/v5.2/install"
URL3 = "https://docs.example.com/core/fees"
WITH_URL = RagChunk(id="c1", title="Install", url=URL1, content="Run the installer.")
NO_URL = RagChunk(id="c2", title="Renew", content="Renew online.")  # not linkable
MD2D = RagChunk(id="c4", title="Renew", content="Renew online.", source_system="multidoc2dial")
WITH_URL_3 = RagChunk(id="c3", title="Fees", url=URL3, content="The fee is 25 dollars.")

SETUPS: dict[str, list[RagChunk]] = {
    # 1 url, 2 not linkable, 3 linkable without url (MultiDoc2Dial offline), 4+ unresolved
    "unrenderable": [WITH_URL, NO_URL, MD2D],
    # 1 url, 2 not linkable, 3 url
    "tests": [WITH_URL, NO_URL, WITH_URL_3],
    # every chunk linkable but url-less
    "no_url": [MD2D, MD2D, MD2D],
    # nothing shown: every placeholder is unresolved
    "no_chunks": [],
}
"""The chunk setups both scripts use: a url chunk, MultiDoc2Dial no-url, non-linkable, unresolved."""

CONTENT = [
    "Rates vary by state",
    "The fee is $25",
    "Your claim was approved",
    "Fill it out",
    "Print the page",
    "Print this page",
    "Fill out the form",
    "Install guide",
    "Renew online",
    "Call 555-1234",
    "It depends on the plan",
    "Turn it on",
]
LEAD_INS = ["See", "Here you go", "Check it out", "Details:", "Here's the link:", "More info here:"]
SEPS = [" ", ": ", " - ", " – ", ", ", ". ", "\n", ".\n\n"]
LINKS = ["{{link:2}}", "{{link:3}}", "{{link:4}}"]  # no linkable chunk / no url / no chunk
FOLLOWERS = ["Thanks", "Thanks!", "You need your ID.", "Let me know."]


def phrases(resource: Path | None = None) -> list[str]:
    """The templates of ``resources/link_phrases.json`` with ``{{link:2}}`` for the placeholder."""
    path = resource or ROOT / "resources" / "link_phrases.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return [p["template"].replace("{{link:n}}", "{{link:2}}") for p in data["phrases"]]


def content_replies() -> list[tuple[str, str]]:
    """``(reply, content)``: replies whose only text besides lead-ins is ``content`` (or the
    content and a follower), every link unrenderable under the ``unrenderable`` setup."""
    out: list[tuple[str, str]] = []
    for content in CONTENT:
        for link in LINKS:
            for sep in SEPS:
                out += [
                    (f"{content}{sep}{link}", content),
                    (f"{content}{sep}{link}.", content),
                    (f"{link}{sep}{content}", content),
                ]
                for lead in LEAD_INS:
                    out += [
                        (f"{content}{sep}{lead} {link}", content),
                        (f"{lead} {link}{sep}{content}", content),
                    ]
            out.append((f"{content}\n{link}", content))
            out.append((f"({link}) {content}", content))
    for template in phrases():
        for content in CONTENT:
            for sep in SEPS:
                out.append((f"{content}{sep}{template}", content))
                out.append((f"{template}{sep}{content}", content))
    return out


def followed_replies() -> list[tuple[str, str]]:
    """Content, an unrenderable link, then more text on the same line or the next lines: the
    content must survive although something follows (G.10 partial-content rule)."""
    out: list[tuple[str, str]] = []
    for content in CONTENT:
        for link in LINKS:
            for sep in (" ", ": ", " - ", ", "):
                for follower in FOLLOWERS:
                    for glue in ("\n", "\n\n", " ", ". "):
                        out.append((f"{content}{sep}{link}{glue}{follower}", content))
            for lead in LEAD_INS:
                for follower in FOLLOWERS:
                    out.append((f"{content}\n{lead} {link}\n{follower}", content))
                    out.append((f"{content}. {lead} {link} {follower}", content))
            for second in CONTENT[:4]:
                out.append((f"{content} {link}\n{second}", content))
                out.append((f"{content} {link}. {second} {link}", content))
    return out


CONTINUATIONS = [
    "ID and proof of address.",
    "SSA in Baltimore.",
    "Treasury Dept for processing.",
    "Form I-9.",
    "Mon-Fri 9-5.",
    "SS-5.",
    "John at ext 5.",
    "I can help too.",
    "25 dollars.",
]
"""Text that continues the sentence a content label started ("Bring this: {link} ID and proof of
address."): a capitalised proper noun, acronym, ``I``, a form name or a number."""
LABELS = ["Bring this", "Send it to", "Payments go to", "The form is called", "Office hours",
          "Form name", "Call", "Reach us at", "Fees"]  # fmt: skip


def continuation_replies() -> list[tuple[str, str, str]]:
    """``(reply, label, continuation)``: a content label ending in ``:`` or a dash, an
    unrenderable link, then text that continues the same sentence. Both the label and the
    continuation must survive (J1 of the #70 review)."""
    out: list[tuple[str, str, str]] = []
    for label in LABELS:
        for sep in (": ", " - ", " \u2013 "):
            for link in LINKS:
                for cont in CONTINUATIONS:
                    out.append((f"{label}{sep}{link} {cont}", label, cont))
                    out.append((f"Hi! {label}{sep}{link} {cont}", label, cont))
    return out


def literals_of_test_file(path: Path | None = None) -> list[str]:
    """Every string literal of ``tests/common/test_links.py`` that holds a placeholder, a URL
    or a look-alike: the replies the unit tests already use."""
    tree = ast.parse((path or ROOT / "tests" / "common" / "test_links.py").read_text("utf-8"))
    seen: dict[str, None] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            v = node.value
            if len(v) < 400 and ("{{" in v or "://" in v or ".gov" in v or "bit.ly" in v):
                seen.setdefault(v)
    return list(seen)


REVIEW_REPLIES = [
    # #60 / #68 review tables and the cases named in the reviews
    "Fill it out, see {{link:2}}",
    "Print the page, see {{link:2}}",
    "Read more, see {{link:2}}",
    "Before you go, check {{link:2}}",
    "Sure, here's the link: {{link:2}}",
    "Sure, here's the link: {{link:2}} You need your ID.",
    "Sure, here you go, here's the link: {{link:2}}",
    "Renew online, for more information, please visit {{link:2}}",
    "Thanks! So, for more info, check out: {{link:2}}",
    "See here - {{link:2}} - for rates.",
    "You can check here: {{link:2}} Thanks",
    "Turn it on {{link:2}}.",
    "Switch auto-pay on: {{link:2}}",
    "Where is this coming from {{link:2}}?",
    "Call us, or visit {{link:2}}",
    "It depends on {{link:2}}.",
    "Calls from {{link:2}}",
    "Fill it out {{link:2}}",
    "Fill it out {{link:2}}\nThanks",
    "Print the page {{link:2}}",
    "Print the page: {{link:2}}",
    "Rates vary by state - {{link:2}}",
    "The fee is $25 - {{link:2}}",
    "Your claim was approved: {{link:3}}",
    "Use {{link:2}}, {{link:1}} or call us.",
    "Apply online at {{link:2}}.",
    "Thanks!{{link:1}}",
    "Install guide: {{link:2}}",
    "{{link:2}}",
    "Here's the link: {{link:2}}",
    "Check it out {{link:2}}",
    "Here you go, check it out: {{link:2}}",
    "Short link: {{link:2}}",
    "Renewal article: {{link:2}}",
    "Please take a look here: {{link:2}}",
]


def all_replies() -> list[str]:
    """Every reply of the comparison, deduplicated, in a stable order."""
    seen: dict[str, None] = {}
    for r in REVIEW_REPLIES + literals_of_test_file():
        seen.setdefault(r)
    for r, _ in content_replies() + followed_replies():
        seen.setdefault(r)
    for r, _, _ in continuation_replies():
        seen.setdefault(r)
    for t in phrases():
        for prefix in ("", "Renew online. ", "Renew online.\n"):
            seen.setdefault(prefix + t)
    return list(seen)
