"""Jira loader: offline, against a tiny hand-built ``mongodump`` archive."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import struct
import zipfile
from pathlib import Path
from typing import Any

import pytest

from cx_voice.common.config import SourceConfig
from cx_voice.common.schemas import Conversation
from cx_voice.data.loaders import LoaderError, jira, load_source
from cx_voice.data.loaders.base import drop_counts, reset_drops

CFG = SourceConfig(role="voice", url="https://zenodo.org/x.zip", license="CC-BY-4.0")
STAFF = frozenset({"sam", "kim"})


@pytest.fixture(autouse=True)
def _reset() -> None:
    reset_drops()


def bson(doc: dict[str, Any]) -> bytes:
    out = b""
    for key, v in doc.items():
        name = key.encode() + b"\0"
        if v is None:
            out += b"\x0a" + name
        elif isinstance(v, bool):
            out += b"\x08" + name + bytes([v])
        elif isinstance(v, int):
            out += b"\x10" + name + struct.pack("<i", v)
        elif isinstance(v, float):
            out += b"\x01" + name + struct.pack("<d", v)
        elif isinstance(v, str):
            raw = v.encode() + b"\0"
            out += b"\x02" + name + struct.pack("<i", len(raw)) + raw
        elif isinstance(v, list):
            out += b"\x04" + name + bson({str(i): x for i, x in enumerate(v)})
        else:
            out += b"\x03" + name + bson(v)
    return struct.pack("<i", len(out) + 5) + out + b"\0"


def dump(blocks: list[tuple[str, list[dict[str, Any]]]]) -> bytes:
    out = struct.pack("<I", jira.DUMP_MAGIC) + bson({"version": "0.1"}) + jira.END
    for name, docs in blocks:
        out += bson({"db": "x", "collection": name, "EOF": False})
        out += b"".join(map(bson, docs)) + jira.END
    return out


def comment(author: str, body: str, day: int = 2) -> dict[str, Any]:
    created = f"2020-01-{day:02d}T10:00:00.000+0000"
    return {"author": author, "created": created, "body": body}


def ticket(*comments: dict[str, Any], **kw: Any) -> dict[str, Any]:
    base = {
        "key": "SERVER-1",
        "type": "Bug",
        "created": "2020-01-01T10:00:00.000+0000",
        "reporter": "cust",
        "assignee": "sam",
        "summary": "mongod exits",
        "description": "It stops after a minute.",
        "comments": list(comments),
    }
    return {**base, **kw}


def convert(*comments: dict[str, Any], **kw: Any) -> Conversation | None:
    return jira.to_conversation(ticket(*comments, **kw), CFG, "MongoDB", STAFF)


def test_dialogue() -> None:
    conv = convert(comment("sam", "Can you share the log?"), comment("cust", "Attached."))
    assert conv is not None
    assert conv.conversation_id == "jira:SERVER-1"
    assert [(t.role, t.text) for t in conv.turns] == [
        ("customer", "mongod exits\n\nIt stops after a minute."),
        ("agent", "Can you share the log?"),
        ("customer", "Attached."),
    ]
    assert conv.meta is not None
    assert (conv.meta["tracker"], conv.meta["project"]) == ("MongoDB", "SERVER")


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        (comment("other", "Same here"), "third_party"),
        (comment("kim", "I will take this one"), "staff_to_staff"),
        (comment("sam", "This is a bulk update to old tickets"), "housekeeping"),
        (comment("sam", "Agreed with [~kim] on this"), "names_a_colleague"),
        (comment("sam", "See !shot.png|thumbnail!"), "staff_attachment"),
        (comment("sam", "{code}" + "x\n" * 40 + "{code}"), "staff_attachment"),
        ({**comment("sam", "Any news?"), "created": "2021-01-01T10:00:00.000+0000"}, "late_reply"),
    ],
)
def test_thread_is_cut_where_the_dialogue_breaks(bad: dict[str, Any], reason: str) -> None:
    good = [comment("sam", "Which version?"), comment("cust", "4.2"), comment("sam", "Thanks.")]
    conv = convert(*good, bad, comment("cust", "never reached"))
    assert conv is not None
    assert [t.text for t in conv.turns[1:]] == ["Which version?", "4.2", "Thanks."]
    assert drop_counts() == {f"jira.cut_{reason}": 1}


def test_one_way_ticket_is_dropped() -> None:
    assert convert(comment("cust", "Any news?"), comment("sam", "Duplicate of SERVER-2.")) is None
    assert drop_counts() == {"jira.cut_ticket_admin": 1, "jira.no_dialogue": 1}


@pytest.mark.parametrize(
    "body",
    [
        "I'm closing this issue for now.",
        "Please reopen if it happens again.",
        "Please create a support ticket at https://support.atlassian.com.",
        "The SERVER project is for reporting bugs.",
        "This is a duplicate of SERVER-2.",
        "This issue duplicates SERVER-2.",
        "Closing as fixed.",
        "Please ask on [Stack Overflow|https://stackoverflow.com/questions/tagged/mongodb].",
        "I've added it to our backlog.",
        "In code review.",
        "Scope the query. Closed by 6591de929defcbef71ff5a9862338d2bd820eb05.",
    ],
)
def test_ticket_admin_ends_the_thread(body: str) -> None:
    conv = convert(comment("sam", "Which version?"), comment("cust", "4.2"), comment("sam", body))
    assert conv is not None and len(conv.turns) == 3
    assert drop_counts() == {"jira.cut_ticket_admin": 1}


@pytest.mark.parametrize(
    "body",
    [
        "We put out a fix this morning to resolve the issue.",
        "It throws a duplicate key error; close the cursor and reopen the connection.",
        "The cursor leaks because it was closed twice.",
        "This error is a stack overflow in the parser.",
        "Set the pool size, see https://stackoverflow.com/questions/123/pool for why.",
        "Raise the heap: https://support.sonatype.com/hc/en-us/articles/213464",
        "Grant the 'Reopen Issues' permission.",
        "Add them to the jira-users user group, then drag the story to the backlog.",
    ],
)
def test_technical_replies_are_not_ticket_admin(body: str) -> None:
    conv = convert(comment("sam", body), comment("cust", "Thanks"))
    assert conv is not None and conv.turns[1].text == body


def test_only_a_quick_follow_up_belongs_to_the_reply() -> None:
    def at(minute: int, author: str, body: str) -> dict[str, Any]:
        return {**comment(author, body), "created": f"2020-01-02T10:{minute:02d}:00.000+0000"}

    start = [at(0, "sam", "Which version?"), at(1, "cust", "4.2"), at(2, "sam", "Try 4.4.")]
    quick = convert(*start, at(12, "sam", "Or 4.6."))
    late = convert(*start, at(13, "sam", "Any news?"))
    assert quick is not None and quick.turns[-1].text == "Or 4.6."
    assert late is not None and late.turns[-1].text == "Try 4.4."
    assert drop_counts() == {"jira.cut_staff_follow_up": 1}


def test_bare_mention_is_not_a_turn() -> None:
    assert convert(comment("sam", "[~cust]"), comment("cust", "Yes?")) is None


@pytest.mark.parametrize(
    ("wiki", "markdown"),
    [
        ("run {{mongod}} now", "run `mongod` now"),
        ("{code:java}\nint a;\n{code}", "```\nint a;\n```"),
        ("{noformat}# not a list{noformat}", "```\n# not a list\n```"),
        ("[docs|https://a.b/c]", "docs (https://a.b/c)"),
        ("# one\n# two\n\n# three", "1. one\n2. two\n\n3. three"),
        ("# one\n## a\n## b\n# two\n## c", "1. one\n1.1. a\n1.2. b\n2. two\n2.1. c"),
        ("# one\nmore\n# two\n\nThen:\n# new", "1. one\nmore\n2. two\n\nThen:\n1. new"),
        (
            "# run\n{code}\n# a comment\n{code}\n# next",
            "1. run\n\n```\n# a comment\n```\n\n2. next",
        ),
        (
            "# run\n{code}x{code}\nThis prints x.\n# next",
            "1. run\n\n```\nx\n```\n\nThis prints x.\n2. next",
        ),
        ("# one\n{quote}x{quote}\n# two", "1. one\n\n> x\n\n2. two"),
        ("### START ###", "1. START ###"),
        ("h3. Steps", "Steps"),
        ("one\\\\\ntwo \\\\host\\x", "one\ntwo \\\\host\\x"),
        ("{quote}why?{quote}", "> why?"),
        ("!a b.png|width=3!", "(screenshot)"),
        ("we&#x27;re on it", "we're on it"),
        ("Hi [~acc123], sure", "Hi, sure"),
        ("[~acc123], can you share the log?", "can you share the log?"),
        ("[~acc123] - see below", "see below"),
        ("Hey! Now! It works!", "Hey! Now! It works!"),
    ],
)
def test_markdown(wiki: str, markdown: str) -> None:
    assert jira.to_markdown(wiki) == markdown


@pytest.mark.parametrize(
    ("text", "clean"),
    [
        ("Hi Nick,\n\nIt works.", "Hi,\n\nIt works."),
        ("Thanks Mary Ann. It works.", "Thanks. It works."),
        ("Hi there, it works.", "Hi there, it works."),
        ("Hi All, it works.", "Hi All, it works."),
        ("It works.\n\nRegards,\nNick Smith\nSupport", "It works."),
        ("It works.\n\n-Nick", "It works."),
        ("Try:\n```\nif (x) {\n}\n```\n\nThank you,\nNick", "Try:\n```\nif (x) {\n}\n```"),
        ("It works. - Nick", "It works."),
        ("Crash on start - Windows", "Crash on start - Windows"),
        ("Got it.\nThanks!\nWhich version?", "Got it.\nThanks!\nWhich version?"),
        ("Restart the server", "Restart the server"),
        ("Thanks for the log. It shows a crash.", "Thanks for the log. It shows a crash."),
    ],
)
def test_greeting_and_signoff_names(text: str, clean: str) -> None:
    assert jira.strip_names(text, set()) == clean


def test_greeted_name_is_remembered_in_the_thread() -> None:
    seen: set[str] = set()
    jira.strip_names("Hi Nick, any news?", seen)
    assert jira.strip_names("Nick, it still fails", seen) == "it still fails"


def raw_issue(key: str, comments: list[dict[str, Any]]) -> dict[str, Any]:
    fields = {
        "issuetype": {"name": "Bug"},
        "created": "2020-01-01T10:00:00.000+0000",
        "reporter": {"name": "cust"},
        "assignee": {"name": "sam"},
        "summary": "mongod exits",
        "description": None,
        "votes": 1.5,
        "comments": [{**c, "author": {"name": c["author"]}} for c in comments],
    }
    return {"key": key, "changelog": {"big": "x"}, "fields": fields}


def test_load_from_the_archive(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    talk = [comment("sam", "Which version?"), comment("cust", "4.2")]
    issues = [raw_issue(f"SERVER-{i}", talk) for i in range(jira.STAFF_MIN_ASSIGNED)]
    data = dump(
        [
            ("Apache", [raw_issue("HADOOP-1", talk)]),
            ("MongoDB", issues[:2]),
            ("Sonatype", [raw_issue("OSSRH-1", talk)]),
            ("MongoDB", [*issues[1:], raw_issue("DOCS-1", talk), raw_issue("SERVER-9", [])]),
        ]
    )
    monkeypatch.setattr(jira, "cache_dir", lambda: tmp_path)
    with zipfile.ZipFile(tmp_path / "public-jira.zip", "w") as z:
        z.writestr(f"d/{jira.DUMP_SUFFIX}", gzip.compress(data))
    convs = list(load_source("jira", CFG))
    assert [c.conversation_id for c in convs] == [f"jira:SERVER-{i}" for i in range(5)]
    assert list(load_source("jira", CFG)) == convs  # from the extracted files
    assert drop_counts()["jira.duplicate_ticket"] == 2  # SERVER-1, once per load


def test_truncated_dump_fails() -> None:
    data = dump([("MongoDB", [{"key": "SERVER-1"}])])
    with pytest.raises(LoaderError, match="truncated"):
        list(jira.read_dump(io.BytesIO(data[:-10]), frozenset({"MongoDB"})))


def test_download_checks_the_md5(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    body = json.dumps({}).encode()
    monkeypatch.setattr(jira.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(body))
    dest = tmp_path / "a.zip"
    with pytest.raises(LoaderError, match="md5 mismatch"):
        jira.download("https://a.b/c", dest)
    assert list(tmp_path.iterdir()) == []
    good = hashlib.md5(body, usedforsecurity=False).hexdigest()
    assert jira.download("https://a.b/c", dest, good).read_bytes() == body
