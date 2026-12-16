"""B2B style rules for voice training targets (task 1.2, dataset v3g; owner request 2026-12-16).

The assistant serves OPSWAT's B2B support: IT and security admins at companies. The public voice
sources are mostly consumer (B2C) support, so the format stage drops, **in the train split only**,
the plain SFT rows whose target shows B2C-only behaviour, and strips emoji from targets. The test
split and the eval items are untouched, so they stay byte-identical across versions. Rubric and
audit (v3e, rule-based): ``b2b-style-rubric.md`` in the session notes; precision figures come from
10 hand-checked samples per category.

Categories (each a pure function of one agent text, so the format stage, the eval slice and the
tests share one definition):

* :func:`b2c_retail`: consumer retail flows. Refunds and returns, promo codes and membership tiers,
  payment cards, home address or zip/postcode. Applied to abcd and twitter
  (:data:`RETAIL_FILTER_SOURCES`); the one ubuntu hit in v3e was "it will return the memory".
* :func:`social_tag`: an ``@handle`` or a brand hashtag (``#EveryLittleHelps``). Twitter only.
  A tag with a digit (``#SR12345``) is a reference number, not a brand tag, and is kept.
* :func:`irc_channel_move`: an Ubuntu IRC redirect to another channel ("move the topic to
  #ubuntu-offtopic", "could you post the errors in #flood?"). Owner Q3: a channel move. Ubuntu
  only; C preprocessor lines (``#include``) and shebangs are not channels.
* :func:`strip_emoji`: removes Unicode emoji and the emoticons ``:)`` ``;)`` ``:(`` ``:D`` ``:P``
  ``=)`` ``<3`` (owner Q4). Affection marks such as ``xx`` and casual words ("lol", "haha") are
  kept: the owner asked for counts first.

Not here: secret asks (PIN, security answer, password) are v3f's filter
(``cx_voice.eval.secret_ask``); channel moves are ``cx_voice.eval.brand_claims.channel_move``.
Host code: no swift, vllm, trl or unsloth imports.
"""

from __future__ import annotations

import re
from typing import Final, Literal

RetailKind = Literal["refund_return", "promo_loyalty", "payment_card", "address"]
RETAIL_KINDS: Final[tuple[RetailKind, ...]] = (
    "refund_return",
    "promo_loyalty",
    "payment_card",
    "address",
)

RETAIL_FILTER_SOURCES: Final = frozenset({"abcd", "twitter"})
"""Sources whose train targets are dropped when :func:`b2c_retail` hits."""
SOCIAL_TAG_FILTER_SOURCES: Final = frozenset({"twitter"})
"""Sources whose train targets are dropped when :func:`social_tag` hits."""
IRC_CHANNEL_FILTER_SOURCES: Final = frozenset({"ubuntu"})
"""Sources whose train targets are dropped when :func:`irc_channel_move` hits."""
EMOJI_STRIP_SOURCES: Final = frozenset({"abcd", "twitter", "ubuntu"})
"""Sources whose train targets lose emoji (:func:`strip_emoji`)."""
HISTORY_CHANNEL_MOVE_SOURCES: Final = frozenset({"twitter"})
"""Sources whose train rows are dropped when an earlier agent turn is a channel move."""

_I = re.IGNORECASE

_RETAIL: Final[dict[RetailKind, re.Pattern[str]]] = {
    "refund_return": re.compile(
        r"\brefund\w*\b"
        r"|\breturn\s+(?:it|the\s+(?:item|order|product|package|dress|shirt|jacket|shoes?"
        r"|boots?|jeans|pants|coat)s?|label|policy|window|request)\b"
        r"|\breturns?\s+(?:process|item)|\bexchange\s+(?:it|the)\b|\bmoney\s+back\b"
        r"|\breimburse\w*|\bsend\s+(?:it|the\s+item)\s+back\b",
        _I,
    ),
    "promo_loyalty": re.compile(
        r"\bpromo(?:tion(?:al)?)?\s*codes?\b|\bpromo\b|\bcoupons?\b|\bvouchers?\b"
        r"|\bloyalty\s+(?:program\w*|points?|cards?|scheme|department|team|tiers?|status|members?)\b"
        r"|\breward\s*points?\b"
        r"|\b(?:gold|silver|bronze|guest)\s+(?:member|status|level|tier)\w*"
        r"|\bmembership\s+(?:level|status|tier)\b|\bstore\s+credit\b|\bgift\s+cards?\b"
        r"|\bprice\s+match\w*|\bfree\s+shipping\b",
        _I,
    ),
    "payment_card": re.compile(
        r"\b(?:credit|debit|bank|visa|master\s?card|amex)\s+cards?\b"
        r"|\bcard\s+(?:number|details|on\s+file|ending)\b"
        r"|\bpayment\s+(?:method|info\w*|details)\b|\bbilling\s+(?:info\w*|details)\b|\bcvv\b"
        r"|\bpaypal\s+account\b|\bcharged\s+twice\b",
        _I,
    ),
    "address": re.compile(
        r"\b(?:home|shipping|mailing|billing|delivery|street)\s+address\b"
        r"|\byour\s+(?:full\s+)?address\b|\bzip\s*codes?\b|\bpost\s*codes?\b|\bpostal\s+codes?\b",
        _I,
    ),
}

_HANDLE: Final = re.compile(r"(?<![\w.@])@\w{2,}")
_HASHTAG: Final = re.compile(r"(?<![\w&#/])#([A-Za-z][A-Za-z0-9_]+)")
_NOT_CHANNEL: Final = frozenset(
    {"include", "define", "ifdef", "ifndef", "endif", "else", "elif", "if", "pragma", "undef"}
    # commented-out config or commands ("#deb cdrom:...", "#sudo apt-get update")
    | {"deb", "deb-src", "sudo", "apt", "apt-get", "echo", "export", "mount", "auto", "iface"}
    | {"exit", "nameserver", "options", "search", "domain"}
)
# "#name" or "##name" (unofficial freenode channels); channel names are lower case
_IRC_CHANNEL: Final = re.compile(r"(?<![\w&#/])##?([a-z][a-z0-9.+-]*[a-z0-9+])(?![\w=+-]|\.\w)")
# a root shell prompt ("#iptables -L -n", "# apt-get install x") is not a channel
_ROOT_PROMPT: Final = re.compile(r"(?m)^\s*#\s*[\w.-]+\s+(?:-|/|\w+\s+-)")
# "#name" followed by a config value or an argument ("#deb cdrom:/x", "#key /path") is not either
# (a URL or an emoticon after the name is not an argument: "try #ubuntu-server :)")
_ARGUMENT: Final = re.compile(r"\s*=|\s+(?!https?://)[\w./-]*\w[:/=]")

_EMOJI_CHARS: Final = (
    "\U0001f000-\U0001faff"  # pictographs, emoticons, transport, flags, supplemental symbols
    "\u2600-\u2604\u2607-\u2712\u2715-\u27bf"  # misc symbols, dingbats; not stars, check marks
    "\u2b50\u2b55\u2b1b\u2b1c\u2934\u2935\u3030\u303d"
    "\ufe0f\u200d\u20e3"  # variation selector, zero-width joiner, keycap
)
_EMOJI: Final = re.compile(
    rf"[{_EMOJI_CHARS}]+"
    # ":D" / ":P" before a lower-case word is a drive or a path ("the :D drive"), and "<3" before
    # a word or number is "less than 3" ("<3 GB")
    r"|(?<![\w/\\:;=<])(?:[:;=]-?[)(]|[:;=]-?[DPp](?![ \t]+[a-z])|<3(?![ \t]*\w))(?![\w/\\])"
)


_ONE_EMOJI: Final = rf"(?:{_EMOJI.pattern})"
_BETWEEN: Final = re.compile(rf"(?<=\w)[ \t]*{_ONE_EMOJI}(?:[ \t]*{_ONE_EMOJI})*[ \t]+(?=[A-Z])")


_SLANG: Final = re.compile(
    r"\b(?:lol|lmao|omg|haha+|hehe+|yay+|woo+h?o+|hun|babe|dude)\b|!!!+", re.IGNORECASE
)


def casual_slang(text: str) -> bool:
    """True for casual chat words ("lol", "haha", "yay", "hun") or ``!!!``. Counted, never filtered
    (owner Q4: counts and samples first)."""
    return bool(_SLANG.search(text))


def b2c_retail(text: str) -> list[RetailKind]:
    """The consumer retail kinds ``text`` shows, in :data:`RETAIL_KINDS` order (empty: none)."""
    return [k for k in RETAIL_KINDS if _RETAIL[k].search(text)]


def social_tag(text: str) -> bool:
    """True when ``text`` holds an ``@handle`` or a brand hashtag (a tag without digits)."""
    if _HANDLE.search(text):
        return True
    return any(not any(c.isdigit() for c in m.group(1)) for m in _HASHTAG.finditer(text))


def irc_channel_move(text: str) -> bool:
    """True when ``text`` names an IRC channel (``#ubuntu-offtopic``, ``##linux``): a move.

    Not a channel: an upper-case or ``_`` key (``#GRUB_TIMEOUT=0``, ``#PermitRootLogin no``), a name
    followed by ``=`` or an argument with ``:``/``/``/``=`` (``#net.ipv4.ip_forward=1``,
    ``#deb cdrom:...``), a commented-out command or C preprocessor word, a root shell prompt.
    """
    for m in _IRC_CHANNEL.finditer(text):
        if m.group(1) in _NOT_CHANNEL or _ARGUMENT.match(text, m.end()):
            continue
        line_start = text.rfind("\n", 0, m.start()) + 1
        if _ROOT_PROMPT.match(text, line_start):
            continue
        return True
    return False


def strip_emoji(text: str) -> str:
    """``text`` without emoji and emoticons. Only lines that held one are tidied (so indented
    command blocks keep their indentation); a line left empty is removed."""
    if not _EMOJI.search(text):
        return text
    lines: list[str] = []
    for line in text.split("\n"):
        if not _EMOJI.search(line):
            lines.append(line)
            continue
        # an emoji between two sentences ends the first one: "Have a good day :) Glad I could help!"
        out = _BETWEEN.sub(". ", line)
        out = _EMOJI.sub("", out)
        out = re.sub(r"[ \t]+([.,!?;:])", r"\1", out)  # "great :) !" -> "great!"
        out = re.sub(r"(?<=\S)[ \t]{2,}", " ", out).rstrip()
        if out.strip():
            lines.append(out)
    return "\n".join(lines).strip("\n").rstrip()


__all__ = [
    "EMOJI_STRIP_SOURCES",
    "HISTORY_CHANNEL_MOVE_SOURCES",
    "IRC_CHANNEL_FILTER_SOURCES",
    "RETAIL_FILTER_SOURCES",
    "RETAIL_KINDS",
    "SOCIAL_TAG_FILTER_SOURCES",
    "RetailKind",
    "b2c_retail",
    "casual_slang",
    "irc_channel_move",
    "social_tag",
    "strip_emoji",
]
