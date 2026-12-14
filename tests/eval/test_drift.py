"""Drift check CLI: prepare, plan and score on synthetic data [3.7]."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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


# --- review of #86 ----------------------------------------------------------------------------


class FakeTracker:
    def __init__(self) -> None:
        self.tags: dict[str, str] = {}
        self.params: dict[str, str] = {}
        self.metrics: list[tuple[int, dict[str, float]]] = []

    def check_server(self) -> None:
        pass

    def run(self, name: str, params: object, config_hash: str) -> Any:
        import contextlib

        self.name = name
        return contextlib.nullcontext("run-1")

    def set_tags(self, rid: str, tags: dict[str, str]) -> None:
        self.tags.update(tags)

    def log_params(self, rid: str, params: dict[str, str]) -> None:
        self.params.update(params)

    def log_metrics(self, rid: str, metrics: dict[str, float], step: int = 0) -> None:
        self.metrics.append((step, dict(metrics)))

    def log_dict(self, rid: str, data: object, artifact_file: str) -> None:
        self.artifact = artifact_file


def _run_dir(tmp_path: Path, steps: Sequence[int], folder: str = "v0-x") -> Path:
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    for step in steps:
        (run / "output" / folder / f"checkpoint-{step}").mkdir(parents=True, exist_ok=True)
    (run / "resolved.yaml").write_text("model: m\nmodel_revision: r\nlora_rank: 64\n")
    return run


def test_plan_disables_vision_and_records_lineage(
    setup: tuple[Path, Path, int], tmp_path: Path
) -> None:
    _, inp, _ = setup
    run = _run_dir(tmp_path, [50])
    cmds = drift.plan(inp, tmp_path / "sft-adapter", run)
    assert all(json.loads(c[c.index("--vllm_limit_mm_per_prompt") + 1]) == {"image": 0, "video": 0}
               for c in cmds)  # fmt: skip
    rec = json.loads((inp / drift.PLAN_FILE).read_text())
    assert rec["adapters"] == {
        "sft": str(tmp_path / "sft-adapter"),
        "opsd-50": str(run / "output" / "v0-x" / "checkpoint-50"),
    }
    assert len(rec["opsd_resolved_sha256"]) == 64


def test_plan_refuses_duplicate_steps(setup: tuple[Path, Path, int], tmp_path: Path) -> None:
    _, inp, _ = setup
    run = _run_dir(tmp_path, [50])
    _run_dir(tmp_path, [50], folder="v1-y")  # resumed run
    with pytest.raises(drift.DriftError, match="more than once"):
        drift.plan(inp, tmp_path / "a", run)


def test_score_and_mlflow_carry_lineage_and_steps(
    setup: tuple[Path, Path, int], tmp_path: Path
) -> None:
    eval_path, inp, n = setup
    drift.plan(inp, tmp_path / "sft-adapter", _run_dir(tmp_path, [50, 100]))
    files = [
        ("sft", _write(tmp_path / "sft.jsonl", [_call(str(i)) for i in range(n)])),
        (
            "opsd-100",
            _write(tmp_path / "o100.jsonl", ["no"] * 3 + [_call(str(i)) for i in range(3, n)]),
        ),
        ("opsd-50", _write(tmp_path / "o50.jsonl", [_call(str(i)) for i in range(n)])),
    ]
    report = drift.score(inp, eval_path, files)
    assert report["models"]["opsd-50"]["adapter"].endswith("checkpoint-50")
    assert len(report["models"]["sft"]["replies_sha256"]) == 64
    fake = FakeTracker()
    assert drift.log_mlflow(report, "unit", tracker=fake) == "run-1"
    assert fake.name == "drift-unit" and fake.tags["cxv.kind"] == "eval_drift"
    assert fake.params["opsd-100.adapter"].endswith("checkpoint-100")
    assert fake.tags["cxv.drift.opsd_run_dir"] == str(tmp_path / "run")
    assert len(fake.tags["cxv.drift.opsd_resolved_sha256"]) == 64
    by_step = dict(fake.metrics)
    assert set(by_step) == {0, 50, 100}
    assert by_step[0]["tool.exact_match"] == 1.0 and "tool.exact_match_delta" not in by_step[0]
    assert by_step[100]["tool.parsed_delta"] == pytest.approx(-3 / n)


def test_score_refuses_names_that_are_not_checkpoints(
    setup: tuple[Path, Path, int], tmp_path: Path
) -> None:
    eval_path, inp, n = setup
    good = _write(tmp_path / "g.jsonl", [_call(str(i)) for i in range(n)])
    with pytest.raises(drift.DriftError, match="opsd-<N>"):
        drift.score(inp, eval_path, [("sft", good), ("other", good)])


def test_thinking_off_prefix_scores_like_bare(
    setup: tuple[Path, Path, int], tmp_path: Path
) -> None:
    eval_path, inp, n = setup
    pre = _write(
        tmp_path / "p.jsonl", ["<think>\n\n</think>\n\n" + _call(str(i)) for i in range(n)]
    )
    assert (
        drift.score(inp, eval_path, [("sft", pre)])["models"]["sft"]["exact_match"]["rate"] == 1.0
    )


def test_score_refuses_names_the_plan_does_not_know(
    setup: tuple[Path, Path, int], tmp_path: Path
) -> None:
    eval_path, inp, n = setup
    drift.plan(inp, tmp_path / "sft-adapter", _run_dir(tmp_path, [50]))
    good = _write(tmp_path / "g.jsonl", [_call(str(i)) for i in range(n)])
    with pytest.raises(drift.DriftError, match="no adapter for"):
        drift.score(inp, eval_path, [("sft", good), ("opsd-75", good)])


# --- base-model reference (owner decision 2026-12-11) -----------------------------------------


def test_plan_base_comes_first_without_adapter(
    setup: tuple[Path, Path, int], tmp_path: Path
) -> None:
    _, inp, _ = setup
    cmds = drift.plan(inp, tmp_path / "sft-adapter", _run_dir(tmp_path, [50]), base=True)
    names = [c[c.index("--result_path") + 1].rsplit("/", 1)[1] for c in cmds]
    assert names == ["base.jsonl", "sft.jsonl", "opsd-50.jsonl"]
    assert "--adapters" not in cmds[0] and "--vllm_max_lora_rank" not in cmds[0]
    assert "--adapters" in cmds[1]
    rec = json.loads((inp / drift.PLAN_FILE).read_text())
    assert rec["adapters"]["base"] is None and rec["model_revision"] == "r"


def test_plan_base_and_sft_alone_is_enough(setup: tuple[Path, Path, int], tmp_path: Path) -> None:
    _, inp, _ = setup
    cmds = drift.plan(inp, tmp_path / "sft-adapter", _run_dir(tmp_path, []), base=True)
    assert len(cmds) == 2


def test_score_base_baseline_logs_separately(setup: tuple[Path, Path, int], tmp_path: Path) -> None:
    eval_path, inp, n = setup
    drift.plan(inp, tmp_path / "sft-adapter", _run_dir(tmp_path, [50]), base=True)
    good = _write(tmp_path / "b.jsonl", [_call(str(i)) for i in range(n)])
    prose = _write(tmp_path / "s.jsonl", ["Let me check that for you."] * n)
    files = [("base", good), ("sft", prose), ("opsd-50", prose)]
    report = drift.score(inp, eval_path, files)
    assert report["models"]["sft"]["delta"]["parsed"]["delta"] == pytest.approx(-1.0)
    assert "(the base model, no adapter)" in drift.render(report, "unit")
    fake = FakeTracker()
    drift.log_mlflow(report, "unit", tracker=fake)
    step0 = [m for s, m in fake.metrics if s == 0]
    assert {"base.tool.parsed": 1.0}.items() <= step0[0].items()
    assert step0[1]["tool.parsed"] == 0.0 and step0[1]["tool.parsed_delta"] == pytest.approx(-1.0)
    assert fake.params["model_revision"] == "r" and "base.adapter" not in fake.params
    with pytest.raises(drift.DriftError, match="opsd-<N>"):
        drift.score(inp, eval_path, [("sft", good), ("base", good)])


def test_base_label_needs_the_plan(setup: tuple[Path, Path, int], tmp_path: Path) -> None:
    eval_path, inp, n = setup
    good = _write(tmp_path / "b.jsonl", [_call(str(i)) for i in range(n)])
    report = drift.score(inp, eval_path, [("base", good)])  # no drift-plan.json
    assert "(the base model, no adapter)" not in drift.render(report, "unit")


def test_plan_samples_all_but_base_and_extends_the_plan(
    setup: tuple[Path, Path, int], tmp_path: Path
) -> None:
    from cx_voice.eval.decoding import Decoding

    _, inp, _ = setup
    run = _run_dir(tmp_path, [50])
    drift.plan(inp, tmp_path / "sft-adapter", run, base=True)
    first = json.loads((inp / drift.PLAN_FILE).read_text())
    cmds = drift.plan(
        inp, tmp_path / "sft-adapter", run, base=True, decoding=Decoding(0.7, 0.9, 42),
        sft_only=True,
    )  # fmt: skip
    by_name = {c[c.index("--result_path") + 1].rsplit("/", 1)[1]: c for c in cmds}
    assert set(by_name) == {"base.jsonl", "sft-t0.7-p0.9-s42.jsonl"}
    base, sft = by_name["base.jsonl"], by_name["sft-t0.7-p0.9-s42.jsonl"]
    assert base[base.index("--temperature") + 1] == "0" and "--seed" not in base
    assert sft[sft.index("--temperature") + 1] == "0.7"
    assert sft[sft.index("--top_p") + 1] == "0.9" and sft[sft.index("--seed") + 1] == "42"
    rec = json.loads((inp / drift.PLAN_FILE).read_text())
    assert first["adapters"].items() <= rec["adapters"].items()  # greedy names kept
    assert rec["adapters"]["sft-t0.7-p0.9-s42"] == str(tmp_path / "sft-adapter")
    assert rec["decodings"] == {"sft-t0.7-p0.9-s42": {"temperature": 0.7, "top_p": 0.9, "seed": 42}}
    with pytest.raises(drift.DriftError, match="another adapter"):
        drift.plan(inp, tmp_path / "other", run, sft_only=True)
    other = tmp_path / "other-run"
    other.mkdir()
    (other / "resolved.yaml").write_text("model: m\nmodel_revision: r2\n")
    with pytest.raises(drift.DriftError, match="another run"):
        drift.plan(inp, tmp_path / "sft-adapter", other, sft_only=True)


def test_score_sampled_vs_base_and_vs_greedy(setup: tuple[Path, Path, int], tmp_path: Path) -> None:
    from cx_voice.eval.decoding import Decoding

    eval_path, inp, n = setup
    run = _run_dir(tmp_path, [])
    drift.plan(inp, tmp_path / "sft-adapter", run, base=True, sft_only=True)
    drift.plan(inp, tmp_path / "sft-adapter", run, decoding=Decoding(0.7, 0.9, 42), sft_only=True)
    good = [_call(str(i)) for i in range(n)]
    files = [
        ("base", _write(tmp_path / "b.jsonl", good)),
        ("sft", _write(tmp_path / "s.jsonl", good)),
        ("sft-t0.7-p0.9-s42", _write(tmp_path / "d.jsonl", ["no"] * 2 + good[2:])),
    ]
    report = drift.score(inp, eval_path, files)
    d1 = report["models"]["sft-t0.7-p0.9-s42"]
    assert d1["decoding"] == {"temperature": 0.7, "top_p": 0.9, "seed": 42}
    assert d1["delta"]["exact_match"]["delta"] == pytest.approx(-2 / n)
    assert "`sft-t0.7-p0.9-s42` sampled at temperature 0.7, top_p 0.9, seed 42" in drift.render(
        report, "unit"
    )
    fake = FakeTracker()
    drift.log_mlflow(report, "unit", tracker=fake)
    assert fake.tags["cxv.decoding"] == "t0.7-p0.9-s42"
    assert fake.params["sft-t0.7-p0.9-s42.decoding"] == "t0.7-p0.9-s42"
    step0: dict[str, float] = {}
    for step, m in fake.metrics:
        assert step == 0
        step0.update(m)
    assert step0["tool.exact_match"] == 1.0  # greedy sft keeps its keys
    assert step0["sampled/t0.7-p0.9-s42/tool.exact_match"] == pytest.approx(1 - 2 / n)
    assert step0["sampled/t0.7-p0.9-s42/tool.exact_match_delta"] == pytest.approx(-2 / n)
    # vs the greedy twin: score again with sft first
    vs_greedy = drift.score(inp, eval_path, files[1:])
    assert vs_greedy["baseline"] == "sft"
    assert vs_greedy["models"]["sft-t0.7-p0.9-s42"]["broke"]["exact_match"] == 2
    # a sampled baseline, a tag the plan does not record, or no plan at all, is refused
    with pytest.raises(drift.DriftError, match="baseline must be greedy"):
        drift.score(inp, eval_path, [files[2], files[1]])
    with pytest.raises(drift.DriftError, match="plan.json records"):
        drift.score(inp, eval_path, [files[0], ("sft-t1-p0.95-s42", files[2][1])])
    (inp / drift.PLAN_FILE).unlink()
    with pytest.raises(drift.DriftError, match="plan.json records"):
        drift.score(inp, eval_path, files)


def test_sampled_names_come_from_the_plan_not_a_pattern(
    setup: tuple[Path, Path, int], tmp_path: Path
) -> None:
    from cx_voice.eval.decoding import Decoding

    eval_path, inp, n = setup
    run = _run_dir(tmp_path, [50])
    d = Decoding(1e-05, None, 7)  # tag t1e-05-s7: no fixed pattern needed
    drift.plan(inp, tmp_path / "a", run, decoding=d)
    good = [_call(str(i)) for i in range(n)]
    files = [
        ("sft", _write(tmp_path / "s.jsonl", good)),
        ("opsd-50-t1e-05-s7", _write(tmp_path / "o.jsonl", good)),
    ]
    drift.plan(inp, tmp_path / "a", run)  # greedy twins too
    report = drift.score(inp, eval_path, files)
    fake = FakeTracker()
    drift.log_mlflow(report, "unit", tracker=fake)
    steps = {step: m for step, m in fake.metrics}
    assert steps[50]["sampled/t1e-05-s7/tool.exact_match"] == 1.0
    assert "tool.exact_match" not in steps[50]  # the greedy series is not touched
    with pytest.raises(drift.DriftError, match="not \\[a-z0-9"):
        drift.plan(inp, tmp_path / "a", run, decoding=Decoding(1e17, None, 1))


def test_cli_plan_refuses_greedy_with_sampling_flags(
    setup: tuple[Path, Path, int], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, inp, _ = setup
    run = _run_dir(tmp_path, [50])
    code = drift.main(
        ["plan", "--input", str(inp), "--sft-adapter", str(tmp_path / "a"), "--run-dir", str(run),
         "--seed", "42"]
    )  # fmt: skip
    assert code == 3 and "only to sampling" in capsys.readouterr().err
