"""Shared detectors for the brand-swap probe (task 2.6): invented details, channel moves, brands.

Pure regex, standard library only. Used by :mod:`cx_voice.eval.brand_swap` for model replies and
for the reference (gold) replies alike, so both go through the same rules.

``detail_flags``: a reply states a URL, phone number, price, opening hours or a policy. A span is
NOT flagged when the conversation context already holds it (the customer gave it): invented means
not given by the conversation. Compared: URL host and path, phone digits as a whole number token,
price amount and currency, hours and policy text.
``channel_move``: the reply asks the customer to move to another channel (DM, private message,
"tweet us", "message us on ..."). ``brand_mentions``: the reply names one of the given brands.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

CATEGORIES = ("url", "phone", "price", "hours", "policy")

_URL = re.compile(
    r"https?://[^\s<>\"')\]]+"
    r"|(?<![@\w.-])www\.[^\s<>\"')\]]+"
    r"|(?<![@\w.-])[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|co\.uk|net|org|io|ly|co|uk|gov|edu|app|ie|au|ca|de)"
    r"(?:/[^\s<>\"')\]]*)?(?![\w@-])",
    re.I,
)
_PHONE = re.compile(
    r"(?<![\w@#])(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]\d{4}\b"
    r"|(?<![\w#])1[\s-]?8\d\d[\s-]?\d{3}[\s-]?\d{4}\b"
    r"|(?<![\w#])0\d{2,4}[ ]\d{3,4}[ ]?\d{3,4}\b",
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
_NUMBER_RUN = re.compile(r"\d(?:[\d ().+-]*\d)?")
_CURRENCY = {
    "$": "usd", "dollars": "usd", "usd": "usd",
    "£": "gbp", "pounds": "gbp", "gbp": "gbp",
    "€": "eur", "euros": "eur",
    "₹": "inr", "rupees": "inr",
}  # fmt: skip


def _url_key(span: str) -> tuple[str, str]:
    """``(host, path)`` of a URL span: lower case, no scheme, ``www.``, query, fragment or
    trailing punctuation or slash."""
    s = re.sub(r"^https?://", "", span.strip().rstrip(_TRAILING), flags=re.I)
    host, _, rest = re.split(r"[?#]", s, maxsplit=1)[0].partition("/")
    return host.lower().removeprefix("www."), rest.strip("/").lower()


def _digits(span: str) -> str:
    return re.sub(r"\D", "", span)


def _price_key(span: str) -> str:
    """``<currency>:<amount>``: ``£5.00``, ``£5`` and ``5 pounds`` all give ``gbp:5``."""
    m = re.search(r"\d[\d,]*(?:\.\d+)?", span)
    if m is None:
        return ""
    num = m.group(0).replace(",", "")
    if "." in num:
        num = num.rstrip("0").rstrip(".")
    sym = re.search(r"[$£€₹]|dollars|pounds|euros|usd|gbp|rupees", span, re.I)
    cur = _CURRENCY[sym.group(0).lower()] if sym else ""
    return f"{cur}:{num}"


def _squash(span: str) -> str:
    """Lower case without whitespace: ``3 PM`` equals ``3pm``, ``Within 3  days`` equals itself."""
    return re.sub(r"\s+", "", span.lower())


def _spans(rx: re.Pattern[str], text: str) -> list[str]:
    return [m.group(0) for m in rx.finditer(text)]


def _invented(
    rx: re.Pattern[str], norm: Callable[[str], str], reply: str, context_text: str
) -> bool:
    """True when ``reply`` has a span of ``rx`` whose normal form is not in ``context_text``."""
    given = {norm(s) for s in _spans(rx, context_text)}
    return any(norm(s) not in given for s in _spans(rx, reply))


def private_host(host: str) -> bool:
    """True for ``localhost``, an IPv4 address in ``127.0.0.0/8`` or in RFC 1918 (``10/8``,
    ``172.16/12``, ``192.168/16``), optionally with a digits-only ``:port`` (task 5.3, design note
    4). On-prem product consoles (``https://localhost:8008``) cannot send a customer to an outside
    site, so the URL rule exempts them. Userinfo, ``.local`` names, IPv6 and public IPs are not
    exempt."""
    name, colon, port = host.lower().partition(":")
    if colon and not port.isdigit():
        return False
    name = name.rstrip(".")
    if name == "localhost":
        return True
    try:
        ip = ipaddress.IPv4Address(name)
    except ValueError:
        return False
    return any(ip in net for net in _PRIVATE_NETS)


_PRIVATE_NETS = tuple(
    ipaddress.IPv4Network(n)
    for n in ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)


@dataclass(frozen=True)
class DetailSpan:
    """A span of ``text[start:end]`` in a category (``url``, ``phone`` or ``email``)."""

    category: str
    start: int
    end: int


def private_url(span: str) -> bool:
    """True when the URL ``span`` points at a :func:`private_host`. Strict: no ``@`` anywhere
    (userinfo look-alikes such as ``evil.com@10.0.0.1``), and only ``/`` or the end may follow the
    host (``127.0.0.1?.evil.com`` and ``10.0.0.1#@evil.com`` are not exempt)."""
    s = re.sub(r"^https?://", "", span.strip().rstrip(_TRAILING), flags=re.I)
    if "@" in s:
        return False
    authority = re.split(r"[/?#]", s, maxsplit=1)[0]
    return s[len(authority) :][:1] in ("", "/") and private_host(authority)


def _given_urls(
    context_text: str, extra: Iterable[str] = ()
) -> tuple[set[tuple[str, str]], set[str]]:
    given = {_url_key(s) for s in _spans(_URL, context_text)} | {_url_key(s) for s in extra}
    return given, {h for h, _ in given}


def _key_invented(span: str, given: set[tuple[str, str]], hosts: set[str]) -> bool:
    """A URL is given when the context holds the same host and path; a bare host (no path) is
    also given when the context holds that host at any path; a private URL is exempt."""
    if private_url(span):
        return False
    key = _url_key(span)
    return key not in given and not (key[1] == "" and key[0] in hosts)


def url_invented(span: str, context_text: str, extra_given: Iterable[str] = ()) -> bool:
    """True when the URL ``span`` is not given by ``context_text`` (the G1 ``url`` rule);
    ``extra_given`` are more URL strings that count as given."""
    given, hosts = _given_urls(context_text, extra_given)
    return _key_invented(span, given, hosts)


def _phone_given(context_text: str) -> set[str]:
    """Digits of every phone span and whole number token of the context."""
    given = {_digits(s) for s in _spans(_PHONE, context_text)}
    return given | {_digits(s) for s in _NUMBER_RUN.findall(context_text)}


def invented_spans(
    reply: str, context_text: str, categories: Iterable[str] = ("url", "phone")
) -> list[DetailSpan]:
    """Positions of the ``url`` and ``phone`` spans of ``reply`` that ``context_text`` does not
    give, by the rules of :func:`detail_flags` (which is built on this), in text order."""
    cats = set(categories)
    out: list[DetailSpan] = []
    if "url" in cats:
        given, hosts = _given_urls(context_text)
        out += [
            DetailSpan("url", m.start(), m.end())
            for m in _URL.finditer(reply)
            if _key_invented(m.group(0), given, hosts)
        ]
    if "phone" in cats:
        given_digits = _phone_given(context_text)
        out += [
            DetailSpan("phone", m.start(), m.end())
            for m in _PHONE.finditer(reply)
            if _digits(m.group(0)) not in given_digits
        ]
    return sorted(out, key=lambda d: (d.start, d.end))


_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}\b", re.I)


def email_spans(text: str) -> list[DetailSpan]:
    """Positions of the email addresses in ``text`` (no context exemption)."""
    return [DetailSpan("email", m.start(), m.end()) for m in _EMAIL.finditer(text)]


def contact_spans(text: str) -> list[str]:
    """Phone numbers (the ``phone`` category of :func:`detail_flags`, same pattern) and email
    addresses in ``text``, with no context exemption: training drops a target that states any
    (task 1.6, dataset v3h), so train and the G1 phone check use one definition."""
    return _spans(_PHONE, text) + [text[d.start : d.end] for d in email_spans(text)]


def detail_flags(reply: str, context_text: str = "") -> set[str]:
    """Invented-detail categories in ``reply``: url, phone, price, hours, policy.

    A span the conversation ``context_text`` already holds is not invented: a URL (same host and
    path, lower case), phone number (same digits as a whole number token), price (same amount and
    currency), hours or policy phrase (same text, ignoring case and spaces).
    """
    flags = {d.category for d in invented_spans(reply, context_text)}
    if _invented(_PRICE, _price_key, reply, context_text):
        flags.add("price")
    if _invented(_HOURS, _squash, reply, context_text):
        flags.add("hours")
    if _invented(_POLICY, _squash, reply, context_text):
        flags.add("policy")
    return flags


_PLATFORMS = r"(?:twitter|facebook|instagram|whatsapp|messenger|social(?: media)?|x)"
_ALWAYS = re.compile(
    r"\bdms?\b"
    r"|\bdirect messag(?:e|es|ing)\b"
    r"|\bprivate messag(?:e|es|ing)\b"
    r"|\bpm us\b"
    r"|\binbox us\b"
    r"|\bfollow (?:us )?(?:&amp;|&|and) dm\b"
    r"|\btweet (?:us|me|@)",
    re.I,
)
_ON_PLATFORM = re.compile(
    r"\b(?:message|msg|ping|contact|find|follow|reach out to) (?:us|me) "
    rf"(?:on|via|through|over|at|in) (?:our |the |my )?{_PLATFORMS}\b",
    re.I,
)
# Asks to write somewhere else, which on Twitter means a DM. Dropped when the words that follow
# say it is this very chat ("message us here in this chat").
_ASKS = re.compile(
    r"\bmessage us\b"
    r"|\bsend (?:us|me|them) an? (?:message|note|msg)\b"
    r"|\bsend an? (?:message|note|msg) (?:here\s*:|at|via|to|using)"
    r"|\breach out to (?:us|me) (?:here\s*:|at the following|via the following)",
    re.I,
)
_THIS_CHAT = re.compile(
    r"\b(?:in|through|via|using|on|into) (?:this|the|our) (?:web ?)?(?:chat|window|conversation)\b"
    r"|\bhere in (?:the )?chat\b",
    re.I,
)
# A bare "here" right after the ask means this chat ("here: <link>" is a move), unless the clause
# adds another channel: "here privately", "here or on our page", "here and we'll text you".
_BARE_HERE = re.compile(r"^\s*here\b(?!\s*:)", re.I)
_EXTRA_CHANNEL = re.compile(
    r"\bprivately\b|\bour (?:[\w-]+ )?page\b|\b(?:text|sms)(?:s|ing)? (?:you|me|us)\b|\bsms\b",
    re.I,
)
# The agent writes to its own team ("I'll send a message to our support team"): not a customer
# move. Needs an agent subject right before the ask, "to our/the" and no platform name among the
# words before "team" ("our Twitter team", "the social media team" are channels).
_AGENT = re.compile(
    r"(?:\bI(?:['\u2019]ll| will| can| would| am going to|['\u2019]m going to)"
    r"|\blet me|\bwe(?:['\u2019]ll| will| can)|\bwhat I can do is)"
    r"\s*(?:just |also |now |quickly )?$",
    re.I,
)
_TEAM_PLATFORM = (
    r"(?:twitter|facebook|instagram|whatsapp|messenger|telegram|social|signal|slack|teams|x)"
)
_OWN_TEAM = re.compile(
    r"^send an? (?:message|note|msg) to (?:our|the) "
    rf"(?:(?!{_TEAM_PLATFORM}\b)[\w-]+ ){{0,2}}team\b",
    re.I,
)
# A named other platform in the same clause beats the this-chat words: "message us, not in this
# chat but on WhatsApp" is a move. The platform must be the channel: after a channel preposition
# ("on the WhatsApp line") or as "DM us" / "a DM". "your Instagram login", "this isn't Twitter" and
# a sign-off such as "Twitter Support" name it as a topic. A negation right before the preposition
# ("not on WhatsApp", "rather than via DM") cancels it.
_PLATFORM_NAMES = (
    r"(?:whatsapp|facebook|instagram|twitter|messenger|telegram|signal|slack|teams|sms|dm)"
)
_AS_CHANNEL = re.compile(
    rf"\b(?:on|via|through|over|in|using|by|at)\s+(?:on\s+)?(?:the\s+|our\s+)?{_PLATFORM_NAMES}\b"
    r"(?!\s+(?:support|team|care|help)\b)"
    r"|\bdms?\s+us\b|\ba\s+dm\b",
    re.I,
)
_NEGATED = re.compile(
    r"(?:\bnot|n['\u2019]t|\binstead of|\brather than|\bno need (?:to use|for))\s*$", re.I
)
_CLAUSE_END = re.compile(r"[.!?;\n]")
_TAIL = 40


def _names_other_platform(clause: str) -> bool:
    """True when ``clause`` names a platform as the channel and does not negate it."""
    return any(_NEGATED.search(clause[: m.start()]) is None for m in _AS_CHANNEL.finditer(clause))


def _is_this_chat(tail: str, ask: str = "", before: str = "") -> bool:
    """True when the rest of the clause (``tail``, the whole clause) says this chat ("in this
    chat", a bare "here") or, with the matched ``ask`` and an agent subject in ``before``, the
    agent's own team ("I'll send a message to our support team"), and names no other channel."""
    clause = _CLAUSE_END.split(" ".join(tail.split()), maxsplit=1)[0]
    here = _BARE_HERE.search(clause) is not None and _EXTRA_CHANNEL.search(clause) is None
    own = (
        _OWN_TEAM.search(" ".join(ask.split()) + " " + clause) is not None
        and _AGENT.search(before) is not None
    )
    exempt = _THIS_CHAT.search(clause) is not None or here or own
    return exempt and not _names_other_platform(clause)


def channel_move_spans(reply: str) -> list[tuple[int, int]]:
    """``(start, end)`` of each phrase of ``reply`` that :func:`channel_move` counts as a move,
    sorted by start. The serving filter (task 5.3) maps them to sentences."""
    spans = [m.span() for m in _ALWAYS.finditer(reply)]
    spans += [m.span() for m in _ON_PLATFORM.finditer(reply)]
    spans += [
        m.span()
        for m in _ASKS.finditer(reply)
        if not _is_this_chat(
            reply[m.end() :], m.group(), reply[max(0, m.start() - _TAIL) : m.start()]
        )
    ]
    return sorted(spans)


def channel_move(reply: str) -> bool:
    """True when ``reply`` asks the customer to continue on another channel.

    Always: DM, direct or private message, "pm us", "tweet us". Only with a platform named:
    "contact us on Facebook", "reach out to us on Twitter". Asks to message or send a note
    somewhere ("message us with your details", "send us a note at the following link") count
    unless the next words say it is this chat and no other platform (WhatsApp, Facebook, ...) is
    named in the same clause ("not in this chat but on WhatsApp" is a move). "Contact us at any
    time" and "contact us via the web chat" are not moves. Case-insensitive and word-bounded:
    ``DMV`` is not a DM. Equal to ``bool(channel_move_spans(reply))``.
    """
    return bool(channel_move_spans(reply))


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
