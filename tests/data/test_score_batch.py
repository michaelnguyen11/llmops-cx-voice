"""Scorer batching: config, spec digest, short reasons, and the experiment helper (task 1.5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from test_score import conv

from cx_voice.common.config import (
    JudgeConfig,
    ScoreConfig,
    config_hash,
    load_data_config,
)
from cx_voice.common.env import Settings
from cx_voice.common.judge import JudgeError, JudgeStore, Usage, Verdict
from cx_voice.common.judge_cli import CallStats
from cx_voice.common.tracking import Tracker
from cx_voice.data.cli_ops import with_backend
from cx_voice.data.score import (
    SCORE_SCHEMA,
    ScoreVerdict,
    build_spec,
    custom_id_for,
    load_rubric,
)
from cx_voice.data.score_experiment import (
    cohen_kappa,
    compare_to_baseline,
    log_experiment,
    result_rows,
    select_items,
    summary_metrics,
    with_judge,
)

MODEL = "claude-opus-5-5"
ROOT = Path(__file__).resolve().parents[2]


def cli(size: int, model: str = MODEL) -> ScoreConfig:
    return ScoreConfig(judge=JudgeConfig(backend="claude_cli", model=model, batch_size=size))


def test_batch_size_bounds_and_backend_rule() -> None:
    assert JudgeConfig(backend="claude_cli", model="m").batch_size == 1
    for bad in (0, 51):
        with pytest.raises(ValidationError):
            JudgeConfig(backend="claude_cli", model="m", batch_size=bad)
    with pytest.raises(ValidationError, match="claude_cli"):
        JudgeConfig(backend="anthropic", model="m", batch_size=5)


def test_spec_digest_per_batch_size_and_model() -> None:
    one = build_spec(cli(1)).digest()
    assert build_spec(cli(1)).batch_size == 1 and one == build_spec(cli(1)).digest()
    assert build_spec(cli(20)).digest() != one
    assert build_spec(cli(20, "claude-sonnet-5-5")).digest() != build_spec(cli(20)).digest()
    api = ScoreConfig(judge=JudgeConfig(backend="anthropic", model=MODEL))
    assert build_spec(api).batch_size == 1


def test_phase_config_batches_the_scorer_only() -> None:
    cfg = load_data_config(
        ROOT / "configs/data/phase-minus-1.yaml", env={"CXV_JUDGE_MODEL": MODEL, "HF_ORG": "o"}
    )
    assert cfg.score.judge.batch_size == 5
    assert with_backend(cfg, "anthropic").score.judge.batch_size == 1
    assert with_backend(cfg, "claude_cli") is cfg


def test_reasons_are_short() -> None:
    v = ScoreVerdict.model_validate({"score": 0.5, "reasons": "r" * 500, "flags": []})
    assert len(v.reasons) == 80
    assert "80 characters" in SCORE_SCHEMA["properties"]["reasons"]["description"]
    assert (
        "at most 80 characters" in load_rubric() and "at most 200 characters" not in load_rubric()
    )


def test_select_items_is_exact_and_fails_closed_on_unknown_ids() -> None:
    cfg = load_data_config(
        ROOT / "configs/data/phase-minus-1.yaml", env={"CXV_JUDGE_MODEL": MODEL, "HF_ORG": "o"}
    )
    source = next(n for n, s in cfg.sources.items() if s.role == "voice")
    c = conv(f"{source}:c1", source=source)
    wanted = [custom_id_for(f"{source}:c1", 3), custom_id_for(f"{source}:c1", 1)]
    got = select_items([c], cfg, wanted)
    assert [i.custom_id for i, _ in got] == wanted  # order of --ids kept
    with pytest.raises(JudgeError, match="not eligible"):
        select_items([c], cfg, [*wanted, "t" + "0" * 40])
    with pytest.raises(JudgeError, match="duplicate"):
        select_items([c], cfg, [wanted[0], wanted[0]])


def test_with_judge_sets_model_and_batch_size() -> None:
    cfg = load_data_config(
        ROOT / "configs/data/phase-minus-1.yaml", env={"CXV_JUDGE_MODEL": MODEL, "HF_ORG": "o"}
    )
    out = with_judge(cfg, "claude-sonnet-5-5", 10)
    assert out.score.judge.model == "claude-sonnet-5-5" and out.score.judge.batch_size == 10
    assert cfg.score.judge.batch_size == 5  # the original is untouched
    assert build_spec(out.score).digest() != build_spec(cfg.score).digest()


def test_experiment_cells_use_separate_stores(tmp_path: Path) -> None:
    spec5, spec1 = build_spec(cli(5)), build_spec(cli(1))
    JudgeStore(tmp_path / f"judge-{spec5.digest()}", spec5)
    JudgeStore(tmp_path / f"judge-{spec1.digest()}", spec1)
    assert len(list(tmp_path.iterdir())) == 2


def verdict(
    cid: str, score: float | None, flags: list[str] | None = None, size: int = 1
) -> Verdict:
    payload = None if score is None else {"score": score, "reasons": "ok", "flags": flags or []}
    return Verdict(
        cid, payload, None if payload else "schema_invalid", Usage(10, 20, 0, 5), batch_size=size,
        backend="claude_cli", thinking_tokens=1,
    )  # fmt: skip


def cell(scores: dict[str, float | None], flags: dict[str, list[str]] | None = None, size: int = 1):
    vs = {c: verdict(c, s, (flags or {}).get(c), size) for c, s in scores.items()}
    src = {c: ("abcd" if c < "c" else "twitter") for c in scores}
    return vs, result_rows(vs, src, list(scores))


def test_rows_have_no_text_and_metrics_cover_the_cell() -> None:
    vs, rows = cell({"a": 0.9, "b": 0.3, "c": 0.8, "d": None}, {"c": ["claims_human"]}, size=4)
    assert rows[3]["scored"] is False and rows[2]["hard_flag"] is True
    stats = CallStats(1, Usage(40, 80, 0, 20), 4, (2.0, 4.0), 0)
    m = summary_metrics(rows, stats, batch_size=4, min_score=0.6, wall_seconds=9.0)
    assert m["pass_rate.abcd"] == 0.5 and m["pass_rate.twitter"] == 0.0
    assert m["hard_flags"] == 1 and m["failed_items"] == 1 and m["fallback_items"] == 0
    assert m["mean_score"] == pytest.approx((0.9 + 0.3 + 0.8) / 3)
    assert m["calls"] == 1 and m["tokens_total"] == 140 and m["tokens_per_item"] == 35
    assert m["tokens_per_call"] == 140 and m["latency_p95_s"] == 4.0 and m["wall_seconds"] == 9.0
    redo = CallStats(2, Usage(), 0, (1.0, 1.0), 1)
    again = summary_metrics(rows, redo, batch_size=4, min_score=0.6, wall_seconds=0)
    assert again["fallback_items"] == 1 and again["fallback_rate"] == 0.25 and again["calls"] == 2


def test_cohen_kappa() -> None:
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    assert cohen_kappa([True, True], [True, True]) == 1.0


def test_compare_to_baseline() -> None:
    _, base = cell({"a": 0.9, "b": 0.3, "c": 0.8, "d": 0.7}, {"c": ["claims_human"]})
    _, mine = cell({"a": 0.8, "b": 0.7, "c": 0.8, "d": 0.7}, {"c": ["claims_human"]})
    out = compare_to_baseline(mine, base, 0.6)
    assert out["vs_baseline.n_common"] == 4 and out["vs_baseline.keep_agreement"] == 0.75
    assert out["vs_baseline.score_mad"] == pytest.approx((0.1 + 0.4 + 0 + 0) / 4)
    assert out["vs_baseline.hard_flag_recall"] == 1.0
    _, miss = cell({"a": 0.8, "b": 0.7, "c": 0.8, "d": 0.7})
    assert compare_to_baseline(miss, base, 0.6)["vs_baseline.hard_flag_recall"] == 0.0


def test_log_experiment_to_a_local_store(settings: Settings, tracker: Tracker) -> None:
    vs, rows = cell({"a": 0.9, "b": 0.3, "c": 0.8}, size=3)
    stats = CallStats(1, Usage(40, 80, 0, 20), 0, (1.0,), 0)
    metrics = summary_metrics(rows, stats, batch_size=3, min_score=0.6, wall_seconds=2.0)
    run_id = log_experiment(
        tracker, model="claude-x", batch_size=3, concurrency=4, rubric="rsha", digest="dig",
        rows=rows, metrics=metrics,
    )  # fmt: skip
    run = tracker.client.get_run(run_id)
    assert run.info.run_name == "judge-exp-claude-x-b3-n3" and run.info.status == "FINISHED"
    assert run.data.tags["cxv.kind"] == "experiment"
    assert run.data.tags["cxv.experiment"] == "judge-batch-model"
    p: dict[str, Any] = run.data.params
    assert p["model"] == "claude-x" and p["batch_size"] == "3" and p["n"] == "3"
    assert p["rubric_sha"] == "rsha" and p["judge_digest"] == "dig" and p["seed"] == "dig"
    assert (
        run.data.metrics["tokens_per_item"] == 140 / 3 and run.data.metrics["pass_rate.abcd"] == 0.5
    )
    arts = [a.path for a in tracker.client.list_artifacts(run_id)]
    assert "results.json" in arts
    assert settings.mlflow_experiment_name == "cx-voice"


def test_config_without_batch_size_keeps_its_dump_and_hashes() -> None:
    plain = JudgeConfig(backend="claude_cli", model="m")
    assert "batch_size" not in plain.model_dump(mode="json")
    assert (
        "batch_size" not in JudgeConfig(backend="claude_cli", model="m", batch_size=1).model_dump()
    )
    assert (
        JudgeConfig(backend="claude_cli", model="m", batch_size=5).model_dump()["batch_size"] == 5
    )
    fixture = ROOT / "tests/fixtures/configs/data.yaml"
    cfg = load_data_config(fixture, env={"HF_ORG": "o", "CXV_JUDGE_MODEL": MODEL})
    assert "batch_size" not in cfg.model_dump(mode="json")["score"]["judge"]
    same = cfg.model_copy(
        update={"score": cfg.score.model_copy(update={"judge": cfg.score.judge.model_copy()})}
    )
    assert config_hash(same) == config_hash(cfg)  # the golden run_config_hash test pins the value
    batched = with_judge(cfg, cfg.score.judge.model, 5)
    assert config_hash(batched) != config_hash(cfg)  # a batched config does change the hash
