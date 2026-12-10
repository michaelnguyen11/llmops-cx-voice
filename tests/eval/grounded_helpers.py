"""Grounded eval items and replies files for the G.7 tests."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cx_voice.common.prompts import student_system
from cx_voice.common.rag_prompt import render_messages
from cx_voice.common.schemas import EvalItem, Message, RagChunk, jsonl_dict

PRODUCT = {"dmv": "DMV", "ssa": "Social Security", "va": "Veterans Affairs"}


def chunk(n: int, url: str | None = None, *, public: bool = False) -> RagChunk:
    """``public`` marks a MultiDoc2Dial-style chunk: linkable without a stored url."""
    return RagChunk(
        id=f"c{n}",
        title=f"Doc {n}",
        url=url,
        content=f"Rule number {n} applies to renewals.",
        source_system="multidoc2dial" if public else None,
    )


def item(
    key: str,
    behavior: str = "answer",
    *,
    domain: str = "dmv",
    reference: str | None = None,
    n_chunks: int = 2,
    customer: str = "How do I renew my licence?",
    urls: Mapping[int, str] | None = None,
    public: Sequence[int] = (),
    distractors: Sequence[int] = (),
    retrieved: Sequence[int] | None = None,
) -> EvalItem:
    """A valid grounded eval item; ``domain`` ``abcd`` makes an ABCD item. A chunk is linkable
    when it has a url (``urls``) or is in ``public``; ``distractors`` are 1-based positions of
    shown non-supporting chunks, ``retrieved`` the positions in retrieval order."""
    source = "abcd" if domain == "abcd" else "multidoc2dial"
    docs = behavior != "small_talk"
    urls = urls or {}
    chunks = (
        [chunk(i, urls.get(i), public=i in public) for i in range(1, n_chunks + 1)] if docs else []
    )
    default_ref = {
        "answer": "You can renew online.",
        "abstain": "Let me check that for you, one moment.",
        "small_talk": "You're welcome, have a great day!",
    }[behavior]
    query = customer if domain == "abcd" else f"{customer} (product: {PRODUCT[domain]})"
    retrieval = (
        {
            "backend": "multidoc2dial",
            "index_version": "2026-12-09",
            "query": query,
            "top_k": 3,
            "called_at": "2026-12-09T10:00:00Z",
            "distractor_ids": [f"c{i}" for i in distractors],
            **({} if retrieved is None else {"retrieved_ids": [f"c{i}" for i in retrieved]}),
        }
        if docs
        else None
    )
    prompt = [
        Message(role="system", content=student_system()),
        Message(role="user", content=customer),
    ]
    return EvalItem(
        id=f"{source}:{key}#1",
        source=source,
        license="Apache-2.0",
        context=render_messages(prompt, chunks),
        reference=reference or default_ref,
        kind="voice",
        rag_context=chunks,
        retrieval=retrieval,
        expected_behavior=behavior,
    )


def write_eval(path: Path, items: Sequence[EvalItem]) -> Path:
    path.write_text("".join(json.dumps(jsonl_dict(i)) + "\n" for i in items), encoding="utf-8")
    return path


def write_replies(path: Path, replies: Mapping[str, str] | Sequence[dict[str, Any]]) -> Path:
    rows = (
        [{"id": k, "reply": v} for k, v in replies.items()]
        if isinstance(replies, Mapping)
        else list(replies)
    )
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path
