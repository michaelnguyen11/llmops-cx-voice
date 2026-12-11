"""Drift check CLI: prepare, plan and score on synthetic data [3.7]."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cx_voice.eval import drift

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            },
        },
    }
]


def _tool_item(i: int) -> dict[str, object]:
    return {
        "id": f"xlam:{i:03d}",
        "kind": "tool",
        "context": [{"role": "user", "content": f"find {i}"}],
        "tools": TOOLS,
        "expected_tool_call": {"calls": [{"name": "lookup", "arguments": {"q": str(i)}}]},
    }


def _call(q: str) -> str:
    return json.dumps({"name": "lookup", "arguments": {"q": q}})


@pytest.fixture()
def setup(tmp_path: Path) -> tuple[Path, Path, int]:
    n = 30
    rows: list[dict[str, object]] = [_tool_item(i) for i in range(n)]
    rows.append({"id": "chat:1", "kind": "voice", "context": [{"role": "user", "content": "hi"}]})
    eval_path = tmp_path / "eval-v1.jsonl"
    eval_path.write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
    inp = tmp_path / "drift"
    meta = drift.prepare(eval_path, inp)
    assert meta["counts"] == {"tool": n, "policy": 0}
    return eval_path, inp, n


def _write(path: Path, replies: list[str]) -> Path:
    path.write_text("".join(json.dumps({"response": r}) + "\n" for r in replies))
    return path


def test_prepare_writes_sorted_infer_rows(setup: tuple[Path, Path, int]) -> None:
    _, inp, n = setup
    rows = [json.loads(line) for line in (inp / drift.INPUT_FILE).read_text().splitlines()]
    assert len(rows) == n and rows[0]["messages"][0]["content"] == "find 0"
    assert rows[0]["tools"] == TOOLS
    meta = json.loads((inp / drift.ITEMS_FILE).read_text())
    assert [it["id"] for it in meta["items"]] == sorted(it["id"] for it in meta["items"])


def test_prepare_refuses_without_tool_items(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    path.write_text(json.dumps({"id": "a", "kind": "voice", "context": []}) + "\n")
    with pytest.raises(drift.DriftError):
        drift.prepare(path, tmp_path / "out")


def test_score_reports_paired_delta(setup: tuple[Path, Path, int], tmp_path: Path) -> None:
    eval_path, inp, n = setup
    sft = _write(tmp_path / "sft.jsonl", [_call(str(i)) for i in range(n)])
    # opsd-50 breaks 6 items (prose) and gets 2 arguments wrong.
    opsd = [_call(str(i)) for i in range(n)]
    for i in range(6):
        opsd[i] = "Let me look that up for you."
    opsd[10] = opsd[11] = _call("wrong")
    ckpt = _write(tmp_path / "opsd.jsonl", opsd)
    report = drift.score(inp, eval_path, [("sft", sft), ("opsd-50", ckpt)])
    assert report["baseline"] == "sft"
    assert report["models"]["sft"]["exact_match"]["rate"] == 1.0
    o = report["models"]["opsd-50"]
    assert o["parsed"]["k"] == n - 6 and o["exact_match"]["k"] == n - 8
    assert o["delta"]["exact_match"]["delta"] == pytest.approx(-8 / n)
    assert o["broke"]["exact_match"] == 8 and o["fixed"]["exact_match"] == 0
    md = drift.render(report, "unit")
    assert "Policy items: none" in md and "`opsd-50`" in md and "-26.7 pp" in md


def test_score_refuses_bad_inputs(setup: tuple[Path, Path, int], tmp_path: Path) -> None:
    eval_path, inp, n = setup
    short = _write(tmp_path / "short.jsonl", [_call("0")])
    with pytest.raises(drift.DriftError, match="expected"):
        drift.score(inp, eval_path, [("sft", short)])
    good = _write(tmp_path / "good.jsonl", [_call(str(i)) for i in range(n)])
    with pytest.raises(drift.DriftError, match="unique"):
        drift.score(inp, eval_path, [("sft", good), ("sft", good)])
    other = tmp_path / "other.jsonl"
    other.write_text(eval_path.read_text() + "\n")
    with pytest.raises(drift.DriftError, match="not the eval file"):
        drift.score(inp, other, [("sft", good)])
    swapped = tmp_path / "swapped.jsonl"
    swapped.write_text(
        "".join(
            json.dumps(
                {
                    "response": _call("0"),
                    "messages": [{"role": "user", "content": f"find {n - 1 - i}"}],
                }
            )
            + "\n"
            for i in range(n)
        )
    )
    with pytest.raises(drift.DriftError, match="not the prompt"):
        drift.score(inp, eval_path, [("sft", swapped)])


def test_plan_lists_sft_then_checkpoints(setup: tuple[Path, Path, int], tmp_path: Path) -> None:
    _, inp, _ = setup
    run = tmp_path / "run"
    for step in (100, 50):
        (run / "output" / "v0-x" / f"checkpoint-{step}").mkdir(parents=True)
    (run / "resolved.yaml").write_text(
        "model: Qwen/Qwen3.5-4B\nmodel_revision: abc123\nlora_rank: 64\n"
    )
    cmds = drift.plan(inp, tmp_path / "sft-adapter", run)
    assert [c[c.index("--result_path") + 1].rsplit("/", 1)[1] for c in cmds] == [
        "sft.jsonl", "opsd-50.jsonl", "opsd-100.jsonl",
    ]  # fmt: skip
    for c in cmds:
        assert c[:5] == ["cxv", "queue", "submit", "--image", "swift"]
        assert c[c.index("--enable_thinking") + 1] == "false"
        assert c[c.index("--temperature") + 1] == "0"
        assert c[c.index("--use_hf") + 1] == "true"
        assert c[c.index("--model_revision") + 1] == "abc123"
        assert c[c.index("--vllm_max_lora_rank") + 1] == "64"
        assert float(c[c.index("--vllm_gpu_memory_utilization") + 1]) <= 0.5


def test_plan_refuses_without_checkpoints(setup: tuple[Path, Path, int], tmp_path: Path) -> None:
    _, inp, _ = setup
    run = tmp_path / "run"
    (run / "output").mkdir(parents=True)
    (run / "resolved.yaml").write_text("model: m\nmodel_revision: r\n")
    with pytest.raises(drift.DriftError, match="no checkpoint"):
        drift.plan(inp, tmp_path / "a", run)


def test_cli_score_writes_report(setup: tuple[Path, Path, int], tmp_path: Path) -> None:
    eval_path, inp, n = setup
    sft = _write(tmp_path / "sft.jsonl", [_call(str(i)) for i in range(n)])
    out = tmp_path / "reports"
    argv = ["score", "--input", str(inp), "--eval", str(eval_path), "--replies", f"sft={sft}"]
    assert drift.main([*argv, "--name", "t", "--out-dir", str(out), "--no-mlflow"]) == 0
    assert (out / "drift-t.md").is_file() and (out / "drift-t.json").is_file()
    assert drift.main([*argv, "--name", "Bad Name", "--out-dir", str(out), "--no-mlflow"]) == 3
