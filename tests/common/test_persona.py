"""Persona version ids and hashes (task 3.6)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from cx_voice.common.prompts import (
    PERSONA_PATH,
    load_prompt,
    persona_record,
    persona_version,
    prompt_sha256,
)

PERSONAS = PERSONA_PATH.parent / "personas"
P1_SHA = "255d323938ac26ad81144e30034fd79df289ac5e587ba4278ae7186e26388c23"  # up to v3c
P4_SHA = "3c8020c80154c1c754496a3a64ccfd253e56ad678b7cdfac46ec7f6a17e6048c"  # v3d on


def test_repo_persona_is_p4_and_brand_neutral() -> None:
    """p4 (v3d): p1 with a brand-neutral identity line; the brand comes from the student system
    message, which the teacher view keeps (spec 2.6). The version id sits in the comment."""
    assert persona_record() == {"version": "p4", "sha256": P4_SHA}
    text = load_prompt(PERSONA_PATH)
    assert prompt_sha256(text) == P4_SHA
    assert "OPSWAT" not in text
    assert text.splitlines()[0] == (
        "You are an experienced, friendly customer support agent chatting with a customer."
    )


def test_alternatives_have_distinct_versions_and_no_layout() -> None:
    files = sorted(PERSONAS.glob("*.md"))
    recs = {p.name: persona_record(p) for p in files if p.name != "README.md"}
    assert {r["version"] for r in recs.values()} == {"p2-soft", "p3-strict"}
    shas = {r["sha256"] for r in recs.values()} | {P1_SHA, P4_SHA}
    assert len(shas) == 4
    for name in recs:
        text = load_prompt(PERSONAS / name)
        assert not re.search(r"^\s*([-*]|\d+[.)])\s", text, re.MULTILINE), name


# p1's eight facts, one key phrase each (or more): every variant keeps all of them.
FACT_PHRASES = (
    "experienced, friendly",  # identity: p1 and the variants say "OPSWAT support agent",
    "support agent chatting with a customer",  # p4 "customer support agent" (brand-neutral)
    "texting at work",
    "short, plain, specific",
    "one idea per message",
    "ask before explaining",
    "lists or headings",
    "unless the customer asks for steps",
    "praise",
    'close with "let me know if..."',
    "Never claim to be human",
)
# Content p1 does not have (round 1 review of #84): a variant must not add it.
NOT_IN_P1 = ("bold", "unclear", "similar offer", "warm", "easygoing", "colleague")


@pytest.mark.parametrize(
    "path",
    [PERSONA_PATH, PERSONAS / "p2-soft.md", PERSONAS / "p3-strict.md"],
    ids=lambda p: p.stem,
)
def test_every_persona_states_the_same_facts(path: Path) -> None:
    text = load_prompt(path).lower()
    for phrase in FACT_PHRASES:
        assert phrase.lower() in text, (path.name, phrase)
    for phrase in NOT_IN_P1:
        assert phrase not in text, (path.name, phrase)


@pytest.mark.parametrize(
    ("head", "want"),
    [
        ("<!-- persona_version: p9. note -->\nText", "p9"),
        ("﻿<!--\n persona_version: a.b-c_1 -->\nText", "a.b-c_1"),
        ("<!-- persona_version: p1-->\nText", "p1"),
        ("<!--persona_version:p2-soft-->\nText", "p2-soft"),
    ],
)
def test_version_parsing(tmp_path: Path, head: str, want: str) -> None:
    f = tmp_path / "p.md"
    f.write_text(head, encoding="utf-8")
    assert persona_version(f) == want


@pytest.mark.parametrize(
    "head",
    [
        "Text\n<!-- persona_version: p9 -->",  # not the leading comment
        "<!-- no version -->\nText",
        "persona_version: p9\nText",
    ],
)
def test_version_missing(tmp_path: Path, head: str) -> None:
    f = tmp_path / "p.md"
    f.write_text(head, encoding="utf-8")
    with pytest.raises(ValueError, match="persona_version"):
        persona_version(f)
