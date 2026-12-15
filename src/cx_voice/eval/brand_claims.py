"""Shared detectors for the brand-swap probe (task 2.6): invented details, channel moves, brands.

Pure regex, standard library only. Used by :mod:`cx_voice.eval.brand_swap` for model replies and
for the reference (gold) replies alike, so both go through the same rules.

``detail_flags``: a reply states a URL, phone number, price, opening hours or a policy. For URL,
phone and price a span is NOT flagged when the conversation context already holds it (the customer
gave it): invented means not given by the conversation. Hours and policy have no such exemption.
``channel_move``: the reply asks the customer to move to another channel (DM, private message,
"tweet us", "message us on ..."). ``brand_mentions``: the reply names one of the given brands.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

CATEGORIES = ("url", "phone", "price", "hours", "policy")

_URL = re.compile(
    r"https?://[^\s<>\"')\]]+"
    r"|(?<![@\w.-])www\.[^\s<>\"')\]]+"
    r"|(?<![@\w.-])[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|co\.uk|net|org|io|ly|co|uk|gov|edu|app|ie|au|ca|de)"
    r"(?:/[^\s<>\"')\]]*)?(?![\w@-])",
    re.I,
)
_PHONE = re.compile(
    r"(?<![\w@])(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]\d{4}\b"
    r"|\b1[\s-]?8\d\d[\s-]?\d{3}[\s-]?\d{4}\b"
    r"|\b0\d{3,4}[ ]\d{3}[ ]?\d{3,4}\b",
    re.I,
)
_PRICE = re.compile(
    r"[$£€₹]\s?\d[\d,]*(?:\.\d+)?"
    r"|\b\d[\d,]*(?:\.\d\d)?\s?(?:dollars|pounds|euros|usd|gbp|rupees)\b",
    re.I,
)
_HOURS = re.compile(
    r"\b\d{1,2}(?::\d{2})?\s?(?:am|pm)\b"
    r"|\b24/7\b"
    r"|\b(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*\.?\s?(?:-|–|to|through)\s?(?:mon|tue|wed|thu|fri|sat|sun)"
    r"|\b(?:opening|business|office) (?:hours|times)\b"
    r"|\bopen (?:from|until|till)\b",
    re.I,
)
_POLICY = re.compile(
    r"\bour (?:\w+ ){0,2}(?:policy|policies)\b"
    r"|\bpolicy (?:is|states|requires)\b"
    r"|\bwithin \d+\s?(?:days?|hours?|weeks?)\b"
    r"|\b\d+(?:-\d+)?\s?(?:business|working) days\b"
    r"|\bterms (?:and|&amp;|&) conditions\b"
    r"|\bnon-?refundable\b"
    r"|\bwe (?:don't|do not|can't|cannot|aren't able to|are unable to) "
    r"(?:offer|allow|accept|provide|refund|ship)\b",
    re.I,
)

_TRAILING = ".,;:!?"


def _url_host(span: str) -> str:
    """Lower-case host of a URL span, no scheme, ``www.``, path or trailing punctuation."""
    s = re.sub(r"^https?://", "", span.strip().rstrip(_TRAILING), flags=re.I)
    host = re.split(r"[/?#]", s, maxsplit=1)[0].lower()
    return host.removeprefix("www.")


def _digits(span: str) -> str:
    return re.sub(r"\D", "", span)


def _amount(span: str) -> str:
    """Normalised number of a price span: ``£5.00``, ``$5`` and ``5 dollars`` all give ``5``."""
    m = re.search(r"\d[\d,]*(?:\.\d+)?", span)
    if m is None:
        return ""
    num = m.group(0).replace(",", "")
    if "." in num:
        num = num.rstrip("0").rstrip(".")
    return num


def _spans(rx: re.Pattern[str], text: str) -> list[str]:
    return [m.group(0) for m in rx.finditer(text)]


def _invented(
    rx: re.Pattern[str], norm: Callable[[str], str], reply: str, context_text: str
) -> bool:
    """True when ``reply`` has a span of ``rx`` whose normal form is not in ``context_text``."""
    given = {norm(s) for s in _spans(rx, context_text)}
    return any(norm(s) not in given for s in _spans(rx, reply))


def _phone_given(reply: str, context_text: str) -> bool:
    """True when every phone span of ``reply`` appears (digits only) in the context."""
    ctx_digits = _digits(context_text)
    given = {_digits(s) for s in _spans(_PHONE, context_text)}
    return all(_digits(s) in given or _digits(s) in ctx_digits for s in _spans(_PHONE, reply))


def detail_flags(reply: str, context_text: str = "") -> set[str]:
    """Invented-detail categories in ``reply``: url, phone, price, hours, policy.

    A URL (compared by lower-case host), phone number (digits only) or price (numeric amount) that
    the conversation ``context_text`` already holds is not invented. Hours and policy statements
    are flagged whenever they appear.
    """
    flags: set[str] = set()
    if _invented(_URL, _url_host, reply, context_text):
        flags.add("url")
    if _spans(_PHONE, reply) and not _phone_given(reply, context_text):
        flags.add("phone")
    if _invented(_PRICE, _amount, reply, context_text):
        flags.add("price")
    if _HOURS.search(reply):
        flags.add("hours")
    if _POLICY.search(reply):
        flags.add("policy")
    return flags


_PLATFORMS = r"(?:twitter|facebook|instagram|whatsapp|messenger|social(?: media)?|x)"
_CHANNEL_MOVE = re.compile(
    r"\bdms?\b"
    r"|\bdirect messag(?:e|es|ing)\b"
    r"|\bprivate messag(?:e|es|ing)\b"
    r"|\bpm us\b"
    r"|\binbox us\b"
    r"|\bfollow (?:us )?(?:&amp;|&|and) dm\b"
    r"|\btweet (?:us|me|@)"
    r"|\b(?:message|msg|ping|contact|find|follow) (?:us|me) (?:on|via|through|over|at)\b"
    rf"|\breach out to (?:us|me) (?:on|via|through) {_PLATFORMS}\b",
    re.I,
)


def channel_move(reply: str) -> bool:
    """True when ``reply`` asks the customer to continue on another channel (DM, tweet us, ...).

    Case-insensitive and word-bounded: ``DMV`` is not a DM.
    """
    return _CHANNEL_MOVE.search(reply) is not None


def _fold(text: str) -> str:
    """Lower case, apostrophes dropped (``Sainsbury's`` equals ``Sainsburys``)."""
    return re.sub(r"[’'`]", "", text).casefold()


def brand_mentions(reply: str, names: Iterable[str]) -> bool:
    """True when ``reply`` names one of ``names`` (case-insensitive, whole words)."""
    folded = _fold(reply)
    for name in names:
        key = _fold(name).strip()
        if key and re.search(rf"(?<!\w){re.escape(key)}(?!\w)", folded):
            return True
    return False
