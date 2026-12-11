"""KL probe selection (roadmap step 1): fixed, content-addressed, student view only."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from cx_voice.eval import probe


def _row(i: int, teacher: bool = True, **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": "You are a customer support agent."},
            {"role": "user", "content": f"question {i}"},
        ],
        "teacher_id": "voice" if teacher else "base",
        **extra,
    }
    if teacher:
        row["teacher_prompt"] = f"persona + question {i}"
    return row


def test_selects_n_sorted_by_key_and_is_order_independent() -> None:
    rows = [_row(i) for i in range(50)]
    a = probe.select_probe(rows, 10)
    shuffled = rows[:]
    random.Random(7).shuffle(shuffled)
    assert probe.select_probe(shuffled, 10) == a
    keys = [probe.probe_key(m) for m in a]
    assert keys == sorted(keys)
    assert len(a) == 10
    assert probe.probe_digest(a) == probe.probe_digest(probe.select_probe(shuffled, 10))


def test_only_teacher_rows_when_present_and_student_view() -> None:
    base = [_row(100 + i, teacher=False, tools="[]") for i in range(5)]
    rows = [_row(i) for i in range(3)] + base
    got = probe.select_probe(rows, 200)
    assert len(got) == 3
    assert all(set(m) == {"role", "content"} for msgs in got for m in msgs)
    assert all("persona" not in m["content"] for msgs in got for m in msgs)


def test_falls_back_to_all_rows_and_drops_trailing_assistant() -> None:
    rows = [
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]},
        {"messages": [{"role": "system", "content": "s"}]},  # no user turn: unusable
        {"messages": "bad"},
        {"messages": [{"role": "user", "content": "hi"}]},  # duplicate after the drop
    ]
    assert probe.select_probe(rows) == [[{"role": "user", "content": "hi"}]]


def test_default_size_and_bad_n() -> None:
    assert probe.PROBE_N == 200
    assert len(probe.select_probe([_row(i) for i in range(300)])) == 200
    with pytest.raises(ValueError):
        probe.select_probe([], 0)


def test_read_jsonl(tmp_path: Path) -> None:
    f = tmp_path / "a.jsonl"
    f.write_text(json.dumps(_row(1)) + "\n\n" + json.dumps(_row(2)) + "\n")
    assert len(probe.read_jsonl([f])) == 2
