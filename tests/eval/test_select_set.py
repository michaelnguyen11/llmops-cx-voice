"""Sweep selection set (task 4.1)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from cx_voice.eval import select_set as ss


def _row(rid: str, source: str, reply: str = "Sure, one moment.") -> dict[str, Any]:
    return {
        "id": rid,
        "source": source,
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": f"hi {rid}"},
            {"role": "assistant", "content": reply},
        ],
    }


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _data(tmp_path: Path) -> Path:
    rows = [_row(f"jira:{c}#{t}", "jira") for c in range(80) for t in (3, 7)]
    rows += [_row(f"written:{c}#1", "written") for c in range(15)]
    rows += [_row(f"multidoc2dial:{c}#2", "multidoc2dial") for c in range(5)]
    rows += [_row("jira:999#1", "jira", reply="  ")]  # unusable: empty reference
    return _write(tmp_path / "v3" / "sft" / "test.jsonl", rows)


def test_allocate_proportional_with_floor_and_caps() -> None:
    assert ss.allocate({"a": 955, "t": 135, "u": 44}, 300) == {"a": 253, "t": 36, "u": 11}
    assert ss.allocate({"a": 100, "u": 1}, 10) == {"a": 9, "u": 1}
    assert ss.allocate({"a": 3, "b": 50}, 20) == {"a": 1, "b": 19}
    assert ss.allocate({"a": 1, "b": 2, "c": 10}, 12) == {"a": 1, "b": 2, "c": 9}  # caps
    assert sum(ss.allocate({"a": 7, "b": 7, "c": 7}, 20).values()) == 20
    with pytest.raises(ss.SelectionError, match="only 5"):
        ss.allocate({"a": 5}, 6)


def test_build_one_turn_per_conversation_stratified_deterministic(tmp_path: Path) -> None:
    src = _data(tmp_path)
    m1 = ss.build(src, tmp_path / "out", "v3", n=30, seed=42)
    rows, manifest = ss.load(tmp_path / "out" / m1["file"])
    assert manifest == m1 and m1["n"] == 30 == len(rows)
    assert m1["per_source"] == {"jira": 24, "written": 4, "multidoc2dial": 2}
    assert m1["conversations_available"] == {"jira": 80, "written": 15, "multidoc2dial": 5}
    convs = [ss.conversation_of(r["id"]) for r in rows]
    assert len(set(convs)) == len(convs)
    assert [r["id"] for r in rows] == sorted(r["id"] for r in rows)
    assert "jira:999#1" not in {r["id"] for r in rows}
    m2 = ss.build(src, tmp_path / "out2", "v3", n=30, seed=42)
    assert m2["sha256"] == m1["sha256"]
    m3 = ss.build(src, tmp_path / "out3", "v3", n=30, seed=7)
    assert m3["sha256"] != m1["sha256"]
    assert Counter(r["source"] for r in rows) == Counter(m1["per_source"])


def test_rows_are_verbatim(tmp_path: Path) -> None:
    src = _data(tmp_path)
    m = ss.build(src, tmp_path / "out", "v3", n=10)
    by_id = {json.loads(line)["id"]: json.loads(line) for line in src.read_text().splitlines()}
    rows, _ = ss.load(tmp_path / "out" / m["file"])
    assert all(r == by_id[r["id"]] for r in rows)


def test_refuses_eval_files_and_tampering(tmp_path: Path) -> None:
    ev = _write(tmp_path / "data" / "eval" / "eval-v1.jsonl", [_row("x:1#1", "jira")])
    with pytest.raises(ss.SelectionError, match="frozen eval"):
        ss.build(ev, tmp_path / "out", "v1", n=1)
    m = ss.build(_data(tmp_path), tmp_path / "out", "v3", n=5)
    path = tmp_path / "out" / m["file"]
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ss.SelectionError, match="does not match"):
        ss.load(path)


def test_ai_written_replies_only_on_request(tmp_path: Path) -> None:
    src = _write(
        tmp_path / "sft" / "test.jsonl", [_row("j:1#1", "jira"), _row("o:1#1", "opswat_docs")]
    )
    out = tmp_path / "out"
    assert ss.build(src, out, "v7", n=1)["per_source"] == {"jira": 1}
    both = ss.build(src, out, "v7", n=2, ai_written=True)
    assert both["per_source"] == {"jira": 1, "opswat_docs": 1}


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = _data(tmp_path)
    assert ss.main(["build", "--test", str(src), "--dataset", "v3", "--n", "5",
                    "--out", str(tmp_path / "o")]) == 0  # fmt: skip
    assert json.loads(capsys.readouterr().out)["n"] == 5
    assert ss.main(["build", "--test", str(src), "--dataset", "v3", "--n", "999",
                    "--out", str(tmp_path / "o")]) == ss.EXIT_REFUSED  # fmt: skip
