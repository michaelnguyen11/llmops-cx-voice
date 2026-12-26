"""Public Jira Dataset (Zenodo 15719919, CC BY 4.0): customers and software-vendor staff.

One 5.8 GB zip (pinned by the md5 Zenodo publishes) is downloaded once into
``$HF_HOME/cx-voice/jira/<md5 prefix>``. It holds a gzip ``mongodump`` archive, one collection per
tracker. The tickets of :data:`PROJECTS` are written once to ``<tracker>.jsonl`` next to it; the
bodies stay unredacted there, as in the source.

- Authors are pseudonyms in the source (``<<|author_name|uuid|>>``), so roles come from behaviour:
  **staff** are assigned at least :data:`STAFF_MIN_ASSIGNED` commented tickets of a tracker; the
  **customer** is a reporter who is not staff and reported at most :data:`CUSTOMER_MAX_REPORTED`.
- The first turn is the summary and description, then the comments in order. A thread is kept up to
  the first comment that breaks the dialogue (:func:`_stop_reason`), so every kept turn follows the
  real one before it.
- Replies about running the tracker (closing, sending elsewhere, duplicates, code review) and a
  staff comment added well after the previous one are such breaks: they are not support answers.
- Names typed inside the text are **not** masked in the source. Greeting and sign-off names are
  removed here (:func:`strip_names`); redaction must handle the rest.
- Only support dialogues are kept: no product requests (:data:`REQUEST_TYPES`), and the customer
  must answer a staff reply at least once. Most one-reply tickets are tracker housekeeping.
- Jira wiki markup becomes Markdown (:func:`to_markdown`).
"""

from __future__ import annotations

import gzip
import hashlib
import html
import json
import os
import re
import shutil
import struct
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Final, Protocol

from cx_voice.common.config import SourceConfig
from cx_voice.common.schemas import Conversation, Turn, TurnRole
from cx_voice.data.loaders.base import LoaderError, build, drop

SOURCE: Final = "jira"
EXPECTED_MD5: Final = "02f85309d966092ea130ca0797aea795"
DUMP_SUFFIX: Final = "mongodump-JiraReposAnon.archive"
DUMP_MAGIC: Final = 0x8199E26D
END: Final = b"\xff\xff\xff\xff"
EXTRACT_VERSION: Final = 1

PROJECTS: Final[dict[str, frozenset[str]]] = {
    "MongoDB": frozenset((
        "SERVER", "TOOLS", "COMPASS", "MONGOSH", "SPARK", "KAFKA", "JAVA", "CSHARP", "NODE",
        "PYTHON", "MOTOR", "RUBY", "MONGOID", "GODRIVER", "CDRIVER", "CXX", "RUST", "PHPC",
        "PHPLIB",
    )),
    "Jira": frozenset((
        "JRASERVER", "JRACLOUD", "CONFSERVER", "CONFCLOUD", "BSERV", "BCLOUD", "BAM", "CRUC", "FE",
        "CWD", "CLOUD", "JSDSERVER", "JSDCLOUD", "JSWSERVER", "JSWCLOUD", "SRCTREE", "SRCTREEWIN",
    )),
    "JFrog": frozenset(("RTFACT", "HAP", "BAP", "GAP", "TCAP")),
    "Sonatype": frozenset(("NEXUS",)),
}  # fmt: skip
"""Tracker -> projects where vendor staff support a product. Left out: trackers that are mostly
developers talking to developers (Red Hat, Qt, Spring, Apache), games (Mojang) and Sonatype's
templated repository requests (``OSSRH``)."""

REQUEST_TYPES: Final = frozenset(("Suggestion", "New Feature", "Improvement", "Epic", "Story"))
"""Product requests: their replies are roadmap decisions, not support."""
STAFF_MIN_ASSIGNED: Final = 5
CUSTOMER_MAX_REPORTED: Final = 20
MAX_REPLY_GAP: Final = timedelta(days=90)
"""A staff comment later than this after the turn before it is housekeeping, not a reply."""
MAX_FOLLOW_UP: Final = timedelta(minutes=10)
"""Staff comments in a row are one reply when posted within this; a later one stands alone."""
MAX_CODE_LINES: Final = 30

_CODE = re.compile(r"\{(code|noformat)(?::[^}]*)?\}(.*?)\{\1\}", re.S)
_QUOTE = re.compile(r"\{quote\}(.*?)\{quote\}", re.S)
_IMAGE = re.compile(r"!([^!\s][^!\n]*\.(?:png|jpe?g|gif|bmp))(?:\|[^!\n]*)?!", re.I)
_LEAD_MENTION = re.compile(
    r"^(?:((?:hi|hello|hey|dear|thanks|thank you)\b)[\s,]*\[~[^\]\n]*\]"
    r"|[\s,]*\[~[^\]\n]*\][ ,:;.]*(?:- )?)",
    re.I,
)
_MARKUP: Final = (
    (re.compile(r"\{\{(.+?)\}\}"), r"`\1`"),
    (re.compile(r"\{(?:color|panel|anchor)(?::[^}]*)?\}"), ""),
    (re.compile(r"\[([^|\]\n]+)\|(https?://[^\]\s|]+)(?:\|[^\]]*)?\]"), r"\1 (\2)"),
    (re.compile(r"\[(https?://[^\]\s|]+)\]"), r"\1"),
    (re.compile(r"\[\^([^\]\n]+)\]"), r"\1"),
    (re.compile(r"[ \t]*\\\\[ \t]*(?:\n|$)"), "\n"),  # forced line break
    (re.compile(r"^h[1-6]\.\s*", re.M), ""),
)
_LIST_ITEM = re.compile(r"(#+) +(?=\S)")
_BOT = re.compile(
    r"^\W*(?:author:|\{?'?username|branch:|message:|commit\b|pull request\b)|githook"
    r"|this is a bulk update|\bbulk clos|(?:has not|have not|hasn't) been updated (?:for|in) "
    r"|automatically (?:closed|generated)|^\W*\{panel",
    re.I,
)
_TICKET_ADMIN = re.compile(  # closing, sending elsewhere, duplicates, code review
    r"\bclos(?:e|ed|ing) (?:off |out )?(?:this|the|your|it)\b"
    r"(?: (?:issue|ticket|bug|report|case|jira|one|out|off|as|for now|since|because|down)\b"
    r"|[.,!]|$)"
    r"|\bclosing(?: as\b|\.)"
    r"|\bresolv(?:e|ed|ing) (?:this|the|your) (?:ticket|bug|report|case|issue as)\b"
    r"|\bresolv(?:e|ed|ing) (?:this|it) as\b|\b(?:i'll|i will|i am|i'm) resolv(?:e|ing) this\b"
    r"|\b(?:issue|ticket|bug|this) (?:is|has been|was|will be|can be) (?:now )?"
    r"(?:closed|resolved as)\b"
    r"|\bmark(?:ing|ed)? (?:this|it)(?: \w+)? as\b|\bwon'?t ?fix\b"
    r"|\bi'?ll (?:go ahead and )?close\b"
    r"|\bre-?open(?:ing|ed)?\b"
    r"(?! (?:the )?(?:connection|file|browser|app|window)| issues?\W* permission)"
    r"|\b(?:project|tracker|system|jira|forum|place|site) is (?:\w+ )?"
    r"(?:for|intended|meant|reserved|only)\b"
    r"|\b(?:mongodb user|google|discussion) ?groups?\b|\bgroups\.google\b|\bmongodb-user\b"
    r"|\b(?:community|support|developer|our|user|the) forums?\b"
    r"|\b(?:on|to|at|in|or|try|via|visit|use)\W+(?:the )?stack ?(?:overflow|exchange)\b"
    r"|\bserver ?fault\b|\bmailing list\b|\batlassian answers\b|\banswers\.atl\w+"
    r"|\bcommunity\.\w+\.(?:com|org)\b|\bsupport\.(?:atlassian|mongodb|sonatype|jfrog)\b"
    r"|\b(?:support|sales)@"
    r"|\bsupport (?:ticket|request|case|team|engineer|channel|contract|portal|issue)s?\b"
    r"|\b(?:contact|email|ask) (?:our |the )?(?:\w+ )?support\b"
    r"|\bduplicat(?:e|es|ed|ing) (?:of|by|with|issue|ticket|to)\b|\bdup of\b"
    r"|\bduplicates \W?[A-Z]+-\d"
    r"|\b(?:a|is|likely|possible|as) (?:a )?(?:dup|dupe|duplicate)\b"
    r"(?! \w*(?:key|id|index|name|value))"
    r"|\b(?:watch|vote)\b[^.\n]{0,40}\b(?:issue|ticket|updates|[A-Z]+-\d+)\b"
    r"|\b(?:our|team'?s) backlog\b|\btriag"
    r"|\bcode ?review\b|\bgerrit|\bclosed (?:by|in|via) [0-9a-f]{7}",
    re.I,
)
_REFERENCE = re.compile(  # a user mention, or a link to one article or answer
    r"\[~[^\]\n]{0,100}\]|https?://[^\s\]|]{0,200}/(?:questions/\d|a/\d|hc/|entries/|articles?/|topic/|msg/|d/)"
    r"[^\s\]|]*",
    re.I,
)

_NAME = r"[^\W\d_a-z][\w'-]+(?: [^\W\d_a-z][\w'-]+)?"
_GREETING = re.compile(
    rf"^((?i:hi|hello|hey|dear|thanks|thank you|cheers|good (?:morning|day|afternoon)))"
    rf"[ ,]+(?!(?:There|All|Team|Everyone|Again|For|You|So|Very|Much|And|But|Guys|Folks)\b)"
    rf"@?({_NAME})(?=\s*(?:[,.!:;\n-]|$))",
    re.M,
)
_SIGNOFF = re.compile(
    r"\n[^\w`\n]*(?i:(?:(?:best|kind|warm|many)\s+)?"
    r"(?:regards|thanks|thank you|cheers|sincerely|best))"
    r"[,.! -]*(?:\n+[^\n?`]{1,40}){0,4}\s*$"
)
_DASH_NAME = re.compile(rf"(?:\s*\n\s*|(?<=[.!?)])\s+)[-~\u2013\u2014]+ ?{_NAME}\s*$")


# --- archive ----------------------------------------------------------------------------------


def cache_dir() -> Path:
    home = os.environ.get("HF_HOME") or str(Path("~/.cache/huggingface").expanduser())
    return Path(home) / "cx-voice" / SOURCE / EXPECTED_MD5[:12]


def download(url: str, dest: Path, md5: str = EXPECTED_MD5) -> Path:
    """Fetch ``url`` to ``dest`` unless cached; check its md5; never leave a ``.part`` file."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    digest = hashlib.md5(usedforsecurity=False)
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:  # noqa: S310
            while chunk := resp.read(1 << 20):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != md5:
            raise LoaderError(f"md5 mismatch for {url}: the pinned file changed")
        tmp.replace(dest)
    except OSError as e:
        raise LoaderError(f"cannot download {url}: {type(e).__name__}: {e}") from e
    finally:
        tmp.unlink(missing_ok=True)
    return dest


class _Reader(Protocol):
    def read(self, size: int, /) -> bytes: ...


def decode_bson(buf: bytes, pos: int = 0, *, array: bool = False) -> Any:
    """One BSON document. Only the types a dump of JSON data holds; others raise."""
    end = pos + struct.unpack_from("<i", buf, pos)[0] - 1
    pos += 4
    items: list[tuple[str, Any]] = []
    while pos < end:
        kind = buf[pos]
        stop = buf.index(0, pos + 1)
        key = buf[pos + 1 : stop].decode()
        pos = stop + 1
        value: Any = None
        if kind == 0x02:  # string
            size = struct.unpack_from("<i", buf, pos)[0]
            value = buf[pos + 4 : pos + 3 + size].decode("utf-8", "replace")
            pos += 4 + size
        elif kind in (0x03, 0x04):  # document, array
            if key != "changelog":  # large and unused
                value = decode_bson(buf, pos, array=kind == 0x04)
            pos += struct.unpack_from("<i", buf, pos)[0]
        elif kind == 0x07:  # object id
            value = buf[pos : pos + 12].hex()
            pos += 12
        elif kind == 0x08:  # bool
            value = bool(buf[pos])
            pos += 1
        elif kind == 0x10:  # int32
            value = struct.unpack_from("<i", buf, pos)[0]
            pos += 4
        elif kind in (0x01, 0x09, 0x12):  # double, date, int64
            value = struct.unpack_from("<d" if kind == 0x01 else "<q", buf, pos)[0]
            pos += 8
        elif kind != 0x0A:  # null
            raise LoaderError(f"unexpected BSON type {kind:#x} in the Jira dump")
        items.append((key, value))
    return [v for _, v in items] if array else dict(items)


def read_dump(stream: _Reader, wanted: frozenset[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """``(collection, document)`` for the ``wanted`` collections of a ``mongodump`` archive.

    Layout: a magic number, metadata documents up to a terminator, then blocks of one namespace
    document and its documents, each block closed by a terminator.
    """

    def take(n: int) -> bytes:
        data = stream.read(n)
        if len(data) != n:
            raise LoaderError("the Jira dump is truncated")
        return data

    def documents() -> Iterator[bytes]:
        while (head := take(4)) != END:
            yield head + take(struct.unpack("<i", head)[0] - 4)

    if struct.unpack("<I", take(4))[0] != DUMP_MAGIC:
        raise LoaderError("not a mongodump archive")
    for _ in documents():
        pass
    while head := stream.read(4):
        name = decode_bson(head + take(struct.unpack("<i", head)[0] - 4))["collection"]
        for raw in documents():
            if name in wanted:
                yield name, decode_bson(raw)


def _name(user: Any) -> str | None:
    return user.get("name") if isinstance(user, dict) else None


def slim(doc: dict[str, Any]) -> dict[str, Any]:
    """The fields the loader reads."""
    f = doc["fields"]
    return {
        "key": doc["key"],
        "type": (f.get("issuetype") or {}).get("name"),
        "created": f.get("created"),
        "reporter": _name(f.get("reporter")),
        "assignee": _name(f.get("assignee")),
        "summary": f.get("summary") or "",
        "description": f.get("description") or "",
        "comments": [
            {"author": _name(c.get("author")), "created": c["created"], "body": c.get("body") or ""}
            for c in f.get("comments") or []
        ],
    }


def extract(archive: Path, dest: Path) -> None:
    """Write ``<tracker>.jsonl`` (commented tickets of :data:`PROJECTS`) for every tracker.

    ``extracted.json`` marks finished files; bump :data:`EXTRACT_VERSION` when :func:`slim` or the
    parser changes, so old files are not reused.
    """
    done = dest / "extracted.json"
    projects = {name: sorted(keys) for name, keys in PROJECTS.items()}
    wanted = json.dumps({"version": EXTRACT_VERSION, "projects": projects})
    if done.exists() and done.read_text(encoding="utf-8") == wanted:
        return
    parts = {name: (dest / f"{name}.jsonl.part").open("w", encoding="utf-8") for name in PROJECTS}
    try:
        with zipfile.ZipFile(archive) as z:
            member = next((n for n in z.namelist() if n.endswith(DUMP_SUFFIX)), None)
            if member is None:
                raise LoaderError(f"{archive.name} has no {DUMP_SUFFIX}")
            with z.open(member) as packed, gzip.open(packed) as stream:
                for name, doc in read_dump(stream, frozenset(PROJECTS)):
                    if doc["key"].rsplit("-", 1)[0] in PROJECTS[name]:
                        row = slim(doc)
                        if row["comments"]:
                            parts[name].write(json.dumps(row) + "\n")
    finally:
        for f in parts.values():
            f.close()
    for name in PROJECTS:
        shutil.move(dest / f"{name}.jsonl.part", dest / f"{name}.jsonl")
    done.write_text(wanted, encoding="utf-8")


def tickets(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


# --- threads ----------------------------------------------------------------------------------


def _code_block(m: re.Match[str]) -> str:
    lines = m[2].strip("\n").splitlines()
    if len(lines) > MAX_CODE_LINES:
        lines = [*lines[:MAX_CODE_LINES], "..."]
    return "\n```\n" + "\n".join(lines) + "\n```\n"


def _number_items(piece: str, counts: list[int]) -> str:
    """Jira ``#`` items to ``1.``, ``2.``, ``3.`` and ``##`` items to ``1.1.``, ``1.2.`` (cleaning
    trims indentation). ``counts`` (the last number at each depth) carries a list on past a code
    block; text after a blank line ends the list."""
    out: list[str] = []
    blank = False
    for n, line in enumerate(piece.split("\n")):
        if m := _LIST_ITEM.match(line):
            depth = min(len(m[1]), len(counts) + 1)
            counts[depth - 1 :] = [counts[depth - 1] + 1 if depth <= len(counts) else 1]
            line = f"{'.'.join(map(str, counts))}. {line[m.end() :]}"
        elif blank and line.strip():
            counts.clear()
        blank = n > 0 and not line.strip()  # line 0 is the rest of a {code} line
        out.append(line)
    return "\n".join(out)


def to_markdown(text: str) -> str:
    """Jira wiki markup to Markdown; code blocks longer than :data:`MAX_CODE_LINES` are cut."""
    pieces = re.split(
        r"(\n```\n.*?\n```\n)",
        _CODE.sub(_code_block, html.unescape(text).replace("\r", "")),
        flags=re.S,
    )
    counts: list[int] = []
    for i in range(0, len(pieces), 2):  # outside code blocks only
        s = _LEAD_MENTION.sub(lambda m: m[1] or "", pieces[i])
        s = _IMAGE.sub("(screenshot)", s)
        s = _number_items(s, counts)  # before quotes, which add blank lines
        s = _QUOTE.sub(lambda m: "\n" + re.sub(r"^", "> ", m[1].strip(), flags=re.M) + "\n", s)
        for rx, new in _MARKUP:
            s = rx.sub(new, s)
        pieces[i] = s
    return re.sub(r"\n{3,}", "\n\n", "".join(pieces)).strip()


def strip_names(text: str, seen: set[str]) -> str:
    """Remove the names people greet and sign with (the rest is left to redaction).

    ``seen`` collects the greeted first names of a thread, so a later ``Nick, ...`` is caught too.
    """
    seen.update(m[2].split()[0] for m in _GREETING.finditer(text))
    out = _DASH_NAME.sub("", _SIGNOFF.sub("", _GREETING.sub(r"\1", text)))
    if seen:
        names = "|".join(map(re.escape, sorted(seen)))
        out = re.sub(rf"^@?(?:{names})\s*[,:-]\s*", "", out)
    return out.strip()


def _long_code(body: str) -> bool:
    return any(m[2].strip("\n").count("\n") >= MAX_CODE_LINES for m in _CODE.finditer(body))


def _stop_reason(
    comment: dict[str, Any], role: TurnRole | None, last: dict[str, Any] | None, since: str
) -> str | None:
    """Why the dialogue ends before ``comment``; ``None`` keeps it.

    ``last`` is the comment before it (``None`` right after the description), ``since`` its time.
    """
    if role is None:
        return "third_party"
    if role == "customer":
        return None
    body = comment["body"]
    if _BOT.search(body):
        return "housekeeping"
    if _TICKET_ADMIN.search(_REFERENCE.sub("", body)):
        return "ticket_admin"
    if last and last["role"] == "agent" and last["author"] != comment["author"]:
        return "staff_to_staff"
    gap = _when(comment["created"]) - _when(since)
    if gap > MAX_REPLY_GAP:
        return "late_reply"
    if last and last["role"] == "agent" and gap > MAX_FOLLOW_UP:
        return "staff_follow_up"
    if "[~" in _LEAD_MENTION.sub("", body, count=1):
        return "names_a_colleague"
    if _IMAGE.search(body) or _long_code(body):
        return "staff_attachment"
    return None


def _when(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp)


def to_conversation(
    row: dict[str, Any], cfg: SourceConfig, tracker: str, staff: frozenset[str]
) -> Conversation | None:
    names: set[str] = set()
    opening = strip_names(to_markdown(f"{row['summary']}\n\n{row['description']}"), names)
    turns = [Turn(role="customer", text=opening, ts=row["created"])]
    last: dict[str, Any] | None = None
    for c in row["comments"]:
        author = c["author"]
        role: TurnRole | None = (
            "customer" if author == row["reporter"] else "agent" if author in staff else None
        )
        reason = _stop_reason(c, role, last, last["created"] if last else row["created"])
        if reason is not None or role is None:
            drop(SOURCE, f"cut_{reason}")
            break
        text = strip_names(to_markdown(c["body"]), names)
        if not text:  # a bare mention or sign-off
            continue
        turns.append(Turn(role=role, text=text, ts=c["created"]))
        last = {**c, "role": role}
    roles = [t.role for t in turns]
    if "agent" not in roles or "customer" not in roles[roles.index("agent") :]:
        drop(SOURCE, "no_dialogue")
        return None
    return build(
        SOURCE,
        row["key"],
        cfg,
        turns,
        meta={
            "tracker": tracker,
            "project": row["key"].rsplit("-", 1)[0],
            "issue_type": row["type"],
            "archive_md5": EXPECTED_MD5,
        },
    )


def load_tracker(path: Path, tracker: str, cfg: SourceConfig) -> Iterator[Conversation]:
    assigned: Counter[str] = Counter()
    reported: Counter[str] = Counter()
    for row in tickets(path):
        assigned[row["assignee"]] += 1
        reported[row["reporter"]] += 1
    staff = frozenset(u for u, n in assigned.items() if u and n >= STAFF_MIN_ASSIGNED)
    done: set[str] = set()
    for row in tickets(path):
        if row["key"] in done:  # the dump repeats a few tickets
            drop(SOURCE, "duplicate_ticket")
            continue
        done.add(row["key"])
        reporter = row["reporter"]
        if not reporter or reporter in staff or reported[reporter] > CUSTOMER_MAX_REPORTED:
            drop(SOURCE, "reporter_not_customer")
            continue
        if row["type"] in REQUEST_TYPES:
            drop(SOURCE, "product_request")
            continue
        conv = to_conversation(row, cfg, tracker, staff)
        if conv is not None:
            yield conv


def load(cfg: SourceConfig) -> Iterator[Conversation]:
    if cfg.url is None:
        raise LoaderError("source 'jira' needs url in its config")
    root = cache_dir()
    extract(download(cfg.url, root / "public-jira.zip"), root)
    for tracker in PROJECTS:
        yield from load_tracker(root / f"{tracker}.jsonl", tracker, cfg)
