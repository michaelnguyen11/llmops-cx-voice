"""JSONL wire format of grounded rows: JSON-string columns, one key set (spec 2.2) [G.1].

ms-swift reads JSONL with the Hugging Face ``json`` builder (``swift/dataset/loader.py:59``),
which infers one schema from the first chunk of the file. Nested ``rag_context``/``retrieval``
objects whose keys vary from row to row would fail that cast, so they are written as strings.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cx_voice.common.rag_prompt import render_messages
from cx_voice.common.schemas import (
    GROUNDED_JSONL_KEYS,
    EvalItem,
    Message,
    OPSDRow,
    RagChunk,
    SFTRow,
    jsonl_dict,
)

SYSTEM = Message(
    role="system", content="You are a customer support agent chatting with a customer."
)
BARE = RagChunk(id="b", title="Fees", content="The fee is 25 dollars.")
RICH = RagChunk(
    id="r",
    doc_id="doc-1",
    chunk_index=2,
    title="Renew",
    url="https://gov.example/renew",
    content="Renew online at least 30 days early.",
    tags=["sensitivity:public"],
    last_updated="2026-11-30",
)


def _retrieval(i: int, rich: bool) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "backend": "multidoc2dial",
        "index_version": "2026-12-09",
        "query": f"q{i}",
        "top_k": 3,
        "called_at": "2026-12-09T10:00:00Z",
        "distractor_ids": [],
    }
    if rich:
        rec.update(filters={"knowledgeDomain": ["A", "B"]}, retrieved_ids=["r"], dropped={"x": 1})
    return rec


def _sft(i: int, variant: str, rich: bool = False) -> SFTRow:
    chunks = [] if variant == "small_talk" else ([RICH, BARE] if rich else [BARE])
    prompt = render_messages([SYSTEM, Message(role="user", content=f"question {i}")], chunks)
    target = {"grounded": "It is 25 dollars [1].", "not_covered": "Let me check."}.get(
        variant, "Doing well, thanks!"
    )
    return SFTRow(
        id=f"multidoc2dial:d{i}#1",
        source="multidoc2dial",
        license="Apache-2.0",
        messages=[*prompt, Message(role="assistant", content=target)],
        score=0.9,
        variant=variant,  # type: ignore[arg-type]
        rag_context=chunks,
        retrieval=None if variant == "small_talk" else _retrieval(i, rich),  # type: ignore[arg-type]
    )


def _opsd(i: int, variant: str, rich: bool = False) -> OPSDRow:
    sft = _sft(i, variant, rich)
    prompt = sft.messages[:-1]
    return OPSDRow(
        id=sft.id,
        source=sft.source,
        license=sft.license,
        messages=prompt,
        teacher_prompt="Persona notes\n\n" + prompt[-1].content,
        teacher_id="voice",
        variant=sft.variant,
        rag_context=sft.rag_context,
        retrieval=sft.retrieval,
    )


def _rows() -> list[SFTRow]:
    """small_talk rows first (rag_context []), then chunks with and without url/tags."""
    rows = [_sft(i, "small_talk") for i in range(40)]
    rows += [_sft(100 + i, "grounded", rich=False) for i in range(40)]
    rows += [_sft(200 + i, "not_covered", rich=True) for i in range(40)]
    rows += [_sft(300 + i, "grounded", rich=True) for i in range(40)]
    return rows


def test_columns_are_compact_sorted_json_strings() -> None:
    row = _sft(1, "grounded", rich=True)
    d = jsonl_dict(row)
    assert isinstance(d["rag_context"], str) and isinstance(d["retrieval"], str)
    assert d["rag_context"] == json.dumps(
        [c.model_dump(mode="json", exclude_none=True) for c in row.rag_context or []],
        sort_keys=True,
        separators=(",", ":"),
    )
    assert " " not in d["retrieval"].replace("2026-12-09T", "")  # compact separators
    assert SFTRow.model_validate(d) == row  # the string form is accepted on input
    assert SFTRow.model_validate_json(json.dumps(d)) == row
    # Python-mode dumps keep the typed structure
    assert isinstance(row.model_dump()["rag_context"], list)


def test_small_talk_columns() -> None:
    d = jsonl_dict(_sft(0, "small_talk"))
    assert d["rag_context"] == "[]" and d["retrieval"] == "null"
    assert SFTRow.model_validate(d).retrieval is None


@pytest.mark.parametrize("bad", ["[not json", "{}"])
def test_bad_json_string_is_rejected(bad: str) -> None:
    d = jsonl_dict(_sft(1, "grounded"))
    with pytest.raises(ValueError):
        SFTRow.model_validate({**d, "rag_context": bad})


def test_grounded_rows_share_one_key_set() -> None:
    sft = {frozenset(jsonl_dict(r)) for r in _rows()}
    assert len(sft) == 1 and set(GROUNDED_JSONL_KEYS[SFTRow]) <= next(iter(sft))
    opsd = {frozenset(jsonl_dict(_opsd(i, v))) for i, v in enumerate(["small_talk", "grounded"])}
    assert len(opsd) == 1 and "tools" not in next(iter(opsd))


def test_plain_rows_are_unchanged() -> None:
    plain = SFTRow(
        id="abcd:1#1",
        source="abcd",
        license="MIT",
        messages=[Message(role="user", content="hi"), Message(role="assistant", content="hey")],
    )
    assert jsonl_dict(plain) == plain.model_dump(mode="json", exclude_none=True)
    assert set(jsonl_dict(plain)) == {"id", "source", "license", "messages"}


def test_eval_item_columns() -> None:
    sft = _sft(5, "grounded")
    item = EvalItem(
        id=sft.id,
        source=sft.source,
        license=sft.license,
        context=sft.messages[:-1],
        reference="It is 25 dollars [1].",
        kind="voice",
        rag_context=sft.rag_context,
        retrieval=sft.retrieval,
        expected_behavior="answer",
    )
    d = jsonl_dict(item)
    assert isinstance(d["rag_context"], str) and d["expected_behavior"] == "answer"
    assert EvalItem.model_validate(d) == item


def _write(path: Path, rows: list[Any]) -> Path:
    path.write_text("".join(json.dumps(jsonl_dict(r)) + "\n" for r in rows), encoding="utf-8")
    return path


def test_heterogeneous_grounded_files_load_with_datasets(tmp_path: Path) -> None:
    """What ms-swift does: the HF json builder, schema from the first (tiny) chunk."""
    datasets = pytest.importorskip("datasets")
    files = {
        "sft": _write(tmp_path / "sft.jsonl", _rows()),
        "opsd": _write(
            tmp_path / "opsd.jsonl",
            [_opsd(i, "small_talk") for i in range(30)]
            + [_opsd(100 + i, "grounded", rich=i % 2 == 0) for i in range(30)],
        ),
    }
    for name, path in files.items():
        ds = datasets.load_dataset(
            "json",
            data_files=str(path),
            split="train",
            cache_dir=str(tmp_path / f"cache-{name}"),
            chunksize=1 << 10,
        )
        assert ds.features["rag_context"].dtype == "string"
        assert ds.features["retrieval"].dtype == "string"
        n = sum(1 for _ in path.open())
        assert len(ds) == n
        back = [json.loads(ln) for ln in path.read_text().splitlines()]
        model = SFTRow if name == "sft" else OPSDRow
        for i in (0, n - 1):
            assert model.model_validate(ds[i]) == model.model_validate(back[i])
