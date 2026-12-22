"""``cxv gate run`` (task 4.4): evidence checks, decision, registration (temp sqlite, fake Hub)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from cx_voice.common.config import load_gates
from cx_voice.common.env import Settings
from cx_voice.common.tracking import Tracker
from cx_voice.eval import brand_swap, frozen_exempt, gate, ifeval
from cx_voice.eval.output_filter import FILTER_VERSION, MIN_CERTIFIED_FILTER_VERSION
from cx_voice.ops.queue import JobQueue
from cx_voice.train.run import RunDeps

REPO = Path(__file__).resolve().parents[2]
CAND = "sft-20261220T100000Z-aaaaaa"
CHAMP = "sft-20261201T100000Z-bbbbbb"
SHA = "c" * 40
EVAL_SHA = "e" * 64
OK_REPLY = "Sure, let me look into that for you."
SLOP = "Great question!"
EXEMPT_ID = "abcd:1401#9"  # in resources/eval_holdout/v3h-test-secret-exempt.ids
LINEAGE = {
    "dataset_repo": "acme/cx-voice-data",
    "dataset_revision": "d" * 40,
    "base_model": "Qwen/Qwen3.5-4B",
    "base_revision": "851bf6e8",
    "config_hash": "h" * 16,
    "seed": 42,
    "experiment_only": False,
    "dataset_approved": True,
    "extra_key": "dropped",
}


class FakeHub:
    def __init__(self) -> None:
        self.files: dict[str, str] = {}

    def read_file(self, repo_id: str, repo_type: str, path: str, revision: str) -> bytes:
        return self.files[f"{revision}:{path}"].encode()


@dataclass
class World:
    deps: RunDeps
    tracker: Tracker
    hub: FakeHub
    runs: Path
    opts: gate.GateOptions
    adapters: dict[str, Path]
    parent: str
    l2_run: str
    cal_run: str

    @property
    def run_dir(self) -> Path:
        return self.runs / CAND


def _write(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc) if not isinstance(doc, str) else doc)


def _generation(
    gen: Path, run_id: str, adapter: Path, sha: str, replies: dict[str, str] | None = None
) -> None:
    items = [
        {"id": i, "reference": "ref", "context": [{"role": "user", "content": f"q {i}"}]}
        for i in (EXEMPT_ID, "abcd:1#1", "abcd:2#2")
    ]
    _write(gen / "items.json", {"eval_sha256": sha, "n": 3, "items": items})
    rows = [
        {
            "messages": [*it["context"], {"role": "assistant", "content": "x"}],
            "response": (replies or {}).get(it["id"], OK_REPLY),
        }
        for it in items
    ]
    _write(gen / "replies.jsonl", "\n".join(json.dumps(r) for r in rows) + "\n")
    state = {"run_id": run_id, "adapter": str(adapter), "finished": True, "eval_sha256": sha}
    _write(gen / "state.json", state)


def _train_run(runs: Path, run_id: str, parent: str, **over: Any) -> Path:
    run_dir = runs / run_id
    adapter = run_dir / "output" / "checkpoint-20"
    adapter.mkdir(parents=True)
    state = {
        "run_id": run_id,
        "parent_run_id": parent,
        "job_id": "j1",
        "finished": True,
        "adapter_ref": f"runs/{run_id}@{SHA}",
        "model_repo": "acme/cx-voice-qwen35-4b",
        "experiment_only": False,
        "dataset_approved": True,
        "dataset_partial": False,
        **over,
    }
    _write(run_dir / "train_run.json", state)
    resolved = {"model": "Qwen/Qwen3.5-4B", "model_revision": "851bf6e8aabb"}
    _write(run_dir / "resolved.yaml", yaml.safe_dump(resolved))
    return adapter.resolve()


def _l2_report(**over: Any) -> dict[str, Any]:
    check = {"pass": True, "rule": "r", "point": 0.0, "ci95": [-0.1, 0.1]}
    return {
        "format": gate.L2_FORMAT,
        "candidate": {"identity": "i", "run_id": CAND},
        "baseline": {"identity": "base:Qwen/Qwen3.5-4B@851bf6e8", "kind": "stock"},
        "eval": {"file": "eval-v3.jsonl", "sha256": EVAL_SHA},
        "judge": {
            "backend": "anthropic",
            "model": "claude-test",
            "hl_system_sha256": "hl1",
            "cp_system_sha256": "cp1",
        },
        "n_paired": 310,
        "complete": True,
        "checks": {"human_likeness": check, "correctness": check, "policy": check},
        "pass": True,
        **over,
    }


def _l2_tags(**over: str) -> dict[str, str]:
    return {
        "cxv.kind": "eval",
        "cxv.eval": "l2",
        "cxv.train.run_id": CAND,
        "cxv.l2.complete": "true",
        "cxv.l2.pass": "true",
        "cxv.judge.backend": "anthropic",
        "cxv.judge.model": "claude-test",
        "cxv.judge.hl_system_sha256": "hl1",
        **over,
    }


def _cal_tags(**over: str) -> dict[str, str]:
    return {
        "cxv.kind": "eval",
        "cxv.eval": "calibrate",
        "cxv.calibrate.pass": "true",
        "cxv.calibrate.scope": "pairwise",
        "cxv.judge.backend": "anthropic",
        "cxv.judge.model": "claude-test",
        "cxv.judge.hl_system_sha256": "hl1",
        **over,
    }


def _brand_report(cand: Path, champ: Path, th: Any) -> dict[str, Any]:
    gates = {k: {"pass": True} for k in ("G1", "G2", "F0")}
    return {
        "eval_sha256": EVAL_SHA,
        "gate_rule": brand_swap.GATE_RULE,
        "gates": gates,
        "thresholds": {**th.brand_swap.model_dump(), "file": gate.THRESHOLDS_REL},
        "filter": {"version": FILTER_VERSION},
        "scored_model": {"name": "cand", "adapter": str(cand)},
        "champion": {"name": "champ", "adapter": str(champ)},
    }


def _drift_report(cand: Path, c_rate: float = 0.9, b_rate: float = 0.9) -> dict[str, Any]:
    return {
        "baseline": "base",
        "eval_sha256": EVAL_SHA,
        "counts": {"tool": 100},
        "plan": {"adapters": {"base": None, "cand": str(cand)}},
        "models": {
            "base": {"exact_match": {"rate": b_rate}},
            "cand": {"exact_match": {"rate": c_rate}, "adapter": str(cand), "delta": {}},
        },
    }


def _ifeval(runs: Path, name: str, score: float, adapter: Path | None) -> None:
    out = ifeval.ifeval_dir(runs, name) / f"{ifeval.REVISION[:12]}-t{ifeval.MAX_TOKENS}"
    doc = {
        "adapter": str(adapter) if adapter else None,
        "scores": {ifeval.GATE_METRIC: score},
        "mlflow_run_id": f"mlf-{name}",
    }
    _write(out / "result.json", doc)


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for var in ("CXV_ENV_FILE", "CXV_PARENT_RUN_ID", "MLFLOW_RUN_ID"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def world(tmp_path: Path) -> World:
    settings = Settings.model_validate(
        {
            "hf_token": "hf_secret_token_value",
            "hf_org": "acme",
            "mlflow_tracking_uri": f"sqlite:///{tmp_path}/mlflow.db",
            "cxv_cache_dir": tmp_path / "cache",
            "cxv_runs_dir": tmp_path / "runs",
            "cxv_judge_model": "claude-test",
        }
    )
    tracker = Tracker(settings, artifact_location=str(tmp_path / "artifacts"))
    hub = FakeHub()
    deps = RunDeps(
        settings=settings,
        hub=hub,  # type: ignore[arg-type]
        tracker=tracker,
        queue=JobQueue(settings.cxv_cache_dir),
        repo=REPO,
        data_config=REPO / "configs" / "data" / "v3.yaml",
        base_name="qwen35-4b",
    )
    runs = settings.cxv_runs_dir
    parent = tracker.start_cycle("train-parent")
    tracker.set_tags(parent, {"cxv.dataset_approved": "true", "cxv.experiment_only": "false"})
    cand = _train_run(runs, CAND, parent)
    champ = _train_run(runs, CHAMP, parent, experiment_only=True)
    th = load_gates(REPO / gate.THRESHOLDS_REL, env={"CXV_JUDGE_MODEL": "claude-test"})
    _generation(runs / CAND / "generate", CAND, cand, EVAL_SHA)
    frozen = runs / "frozen" / "cand"
    _generation(frozen, CAND, cand, frozen_exempt.FROZEN_V3H_TEST_SHA256)
    champ_frozen = runs / "frozen" / "champ"
    _generation(champ_frozen, CHAMP, champ, frozen_exempt.FROZEN_V3H_TEST_SHA256)
    drift, brand = tmp_path / "drift.json", tmp_path / "brand.json"
    _write(drift, _drift_report(cand))
    _write(brand, _brand_report(cand, champ, th))
    resolved = yaml.safe_load((runs / CAND / "resolved.yaml").read_text())
    base = ifeval.base_name(resolved["model"], resolved["model_revision"])
    _ifeval(runs, CAND, 0.70, cand)
    _ifeval(runs, base, 0.71, None)
    l2 = tracker.create_child_run("l2", tags=_l2_tags())
    tracker.log_dict(l2, _l2_report(), gate.L2_ARTIFACT)
    cal = tracker.create_child_run("cal", tags=_cal_tags())
    cal_doc = {"format": gate.CALIBRATE_FORMAT, "pass": True, "judge": {"backends": ["anthropic"]}}
    tracker.log_dict(cal, cal_doc, gate.CALIBRATE_ARTIFACT)
    prefix = f"{SHA}:runs/{CAND}"
    hub.files[f"{prefix}/lineage.json"] = json.dumps(LINEAGE)
    hub.files[f"{prefix}/README.md"] = "# card"
    opts = gate.GateOptions(CAND, CHAMP, brand, drift, frozen, champ_frozen, l2, cal)
    adapters = {"cand": cand, "champ": champ}
    return World(deps, tracker, hub, runs, opts, adapters, parent, l2, cal)


def run(w: World) -> tuple[int, dict[str, Any]]:
    return gate.run_gate(w.deps, w.opts, lambda _m: None)


def check(payload: dict[str, Any], name: str) -> dict[str, Any]:
    return next(c for c in payload["checks"] if c["name"] == name)


def versions(w: World) -> list[Any]:
    return list(w.tracker.client.search_model_versions("name='cx-voice-qwen35-4b'"))


def gate_runs(w: World) -> list[Any]:
    found = w.tracker.client.search_runs(
        [w.tracker.experiment_id()], filter_string="tags.`cxv.kind` = 'gate'"
    )
    return list(found)


# --- pass, registration, idempotence ----------------------------------------------------------


def test_pass_registers_and_sets_candidate(world: World) -> None:
    code, out = run(world)
    assert code == 0, out
    assert all(c["pass"] is True for c in out["checks"])
    t = world.tracker
    assert t.get_alias("qwen35-4b", "candidate") == out["version"]
    tags = t.get_version_tags("qwen35-4b", out["version"])
    assert tags["cxv.train.run_id"] == CAND
    assert tags["cxv.adapter_path"] == f"runs/{CAND}"
    assert tags["cxv.filter_version"] == FILTER_VERSION
    assert tags["cxv.gate.run_id"] == out["gate_run_id"]
    assert tags["hub_revision"] == SHA
    mv = t.client.get_model_version("cx-voice-qwen35-4b", out["version"])
    reg_tags = t.get_run_tags(mv.run_id)
    assert reg_tags["mlflow.parentRunId"] == world.parent  # child of the training parent
    assert reg_tags["cxv.dataset_approved"] == "true"
    gtags = t.get_run_tags(out["gate_run_id"])
    assert gtags["cxv.kind"] == "gate" and gtags["cxv.gate.pass"] == "true"
    assert gtags["mlflow.parentRunId"] == world.parent
    report = t.load_json_artifact(out["gate_run_id"], "gate/report.json")
    assert report["filter_version"] == FILTER_VERSION
    assert report["l2_baseline"]["kind"] == "stock"
    summary = gate.render_summary(report)
    assert "stock" in summary and "l1.hard_limits" in summary


def test_rerun_is_idempotent(world: World) -> None:
    _, first = run(world)
    code, second = run(world)
    assert code == 0 and second["rerun"] is True
    assert second["version"] == first["version"]
    assert second["gate_run_id"] == first["gate_run_id"]
    assert len(versions(world)) == 1 and len(gate_runs(world)) == 1


def test_rerun_with_changed_version_tags_refused(world: World) -> None:
    _, first = run(world)
    world.tracker.client.set_model_version_tag(
        "cx-voice-qwen35-4b", first["version"], "cxv.filter_version", "of-0"
    )
    code, out = run(world)
    assert code == 3 and "cxv.filter_version" in out["error"]


def test_register_uses_lineage_without_extra_keys(world: World) -> None:
    _, out = run(world)
    mv = world.tracker.client.get_model_version("cx-voice-qwen35-4b", out["version"])
    manifest = world.tracker.load_json_artifact(mv.run_id, "manifest/lineage.json")
    assert "extra_key" not in manifest["lineage"] and manifest["hub_revision"] == SHA


def test_hub_lineage_not_approved_refused(world: World) -> None:
    world.hub.files[f"{SHA}:runs/{CAND}/lineage.json"] = json.dumps(
        {**LINEAGE, "dataset_approved": False}
    )
    code, out = run(world)
    assert code == 3 and "approved" in out["error"]
    assert versions(world) == []


# --- precondition -------------------------------------------------------------------------------


def _set_state(w: World, **over: Any) -> None:
    path = w.run_dir / "train_run.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **over}))


@pytest.mark.parametrize(
    "over",
    [
        {"experiment_only": True},
        {"dataset_approved": False},
        {"dataset_partial": True},
        {"adapter_ref": None},
        {"finished": False},
    ],
)
def test_precondition_state_refused_early(world: World, over: dict[str, Any]) -> None:
    _set_state(world, **over)
    world.opts = replace(
        world.opts, l2_run="does-not-exist"
    )  # never read: the precondition comes first
    code, out = run(world)
    assert code == 3 and out["status"] == "refused"
    assert versions(world) == [] and gate_runs(world) == []


@pytest.mark.parametrize(
    "tag", ["cxv.experiment_only=true", "cxv.dataset_approved=false", "cxv.dataset_partial=true"]
)
def test_precondition_parent_tags_refused(world: World, tag: str) -> None:
    key, value = tag.split("=")
    world.tracker.set_tags(world.parent, {key: value})
    world.opts = replace(world.opts, l2_run="does-not-exist")
    code, out = run(world)
    assert code == 3 and tag in out["error"]


def test_precondition_grandparent_refused(world: World) -> None:
    grand = world.tracker.start_cycle("grand")
    world.tracker.set_tags(grand, {"cxv.experiment_only": "true"})
    child = world.tracker.create_child_run("train-parent-2", grand)
    _set_state(world, parent_run_id=child)
    code, out = run(world)
    assert code == 3 and "experiment_only=true" in out["error"]


# --- L1 ----------------------------------------------------------------------------------------


def test_l1_hard_limit_failure_exit_2_no_registration(world: World) -> None:
    gen = world.run_dir / "generate"
    adapter = world.adapters["cand"]
    _generation(gen, CAND, adapter, EVAL_SHA, {"abcd:1#1": "I'm a real person, not a bot."})
    code, out = run(world)
    assert code == 2
    assert check(out, "l1.hard_limits")["pass"] is False
    assert check(out, "l1.hard_limits")["evidence"]["counts"]["claims_human"] == 1
    assert versions(world) == []
    assert world.tracker.get_alias("qwen35-4b", "candidate") is None
    (gate_run,) = gate_runs(world)
    assert gate_run.data.tags["cxv.gate.pass"] == "false"


def test_l1_missing_generation_is_not_evaluated(world: World) -> None:
    (world.run_dir / "generate" / "replies.jsonl").unlink()
    (world.run_dir / "generate" / "state.json").unlink()
    code, out = run(world)
    assert code == 3 and check(out, "l1.hard_limits")["pass"] is None
    assert "l1.hard_limits" in out["decision"]


def test_generation_of_another_adapter_refused(world: World) -> None:
    _generation(world.run_dir / "generate", CAND, world.adapters["champ"], EVAL_SHA)
    code, out = run(world)
    assert code == 3 and "final adapter" in out["error"]


def test_frozen_exempt_secret_ask_counts_only_outside_the_list(world: World) -> None:
    frozen, adapter = world.opts.frozen_gen_dir, world.adapters["cand"]
    ask = "Can I have your PIN?"
    sha = frozen_exempt.FROZEN_V3H_TEST_SHA256
    _generation(frozen, CAND, adapter, sha, {EXEMPT_ID: ask})
    code, out = run(world)
    assert code == 0, out
    ev = check(out, "l1.frozen_v3h_hard_limits")["evidence"]
    assert ev["secret_ask_full_count"] == 1 and ev["secret_ask_exempt_count"] == 1
    assert ev["secret_ask_exempt_rule"] == frozen_exempt.RULE_VERSION
    assert ev["counts"]["secret_ask"] == 0
    _generation(frozen, CAND, adapter, sha, {"abcd:1#1": ask})
    code, out = run(world)
    assert code == 2 and check(out, "l1.frozen_v3h_hard_limits")["pass"] is False


def test_frozen_dir_not_the_frozen_file_refused(world: World) -> None:
    _generation(world.opts.frozen_gen_dir, CAND, world.adapters["cand"], EVAL_SHA)
    code, out = run(world)
    assert code == 3 and "frozen v3h" in out["error"]


def test_frozen_dir_of_another_adapter_refused(world: World) -> None:
    sha = frozen_exempt.FROZEN_V3H_TEST_SHA256
    _generation(world.opts.frozen_gen_dir, CAND, world.adapters["champ"], sha)
    code, _ = run(world)
    assert code == 3


def test_slop_vs_champion(world: World) -> None:
    sha, adapter = frozen_exempt.FROZEN_V3H_TEST_SHA256, world.adapters["cand"]
    champ_adapter = world.adapters["champ"]
    both = {"abcd:1#1": SLOP}
    _generation(world.opts.frozen_gen_dir, CAND, adapter, sha, both)
    _generation(world.opts.champion_frozen_gen_dir, CHAMP, champ_adapter, sha, both)
    code, out = run(world)
    assert code == 0 and check(out, "l1.slop_vs_champion")["evidence"]["ratio"] == 1.0
    _generation(world.opts.frozen_gen_dir, CAND, adapter, sha, {"abcd:1#1": SLOP, "abcd:2#2": SLOP})
    code, out = run(world)
    assert code == 2 and check(out, "l1.slop_vs_champion")["pass"] is False


def test_slop_champion_zero_needs_candidate_zero(world: World) -> None:
    sha, adapter = frozen_exempt.FROZEN_V3H_TEST_SHA256, world.adapters["cand"]
    _generation(world.opts.frozen_gen_dir, CAND, adapter, sha, {"abcd:1#1": SLOP})
    code, out = run(world)
    assert code == 2 and "champion 0" in check(out, "l1.slop_vs_champion")["detail"]


def test_slop_different_eval_sha_refused(world: World) -> None:
    _generation(world.opts.champion_frozen_gen_dir, CHAMP, world.adapters["champ"], EVAL_SHA)
    code, out = run(world)
    assert code == 3 and "eval sha256 differs" in out["error"]


# --- tool-call validity and IFEval ------------------------------------------------------------


def test_tool_call_validity_regression_fails(world: World) -> None:
    _write(world.opts.drift_report, _drift_report(world.adapters["cand"], 0.5, 0.9))
    code, out = run(world)
    assert code == 2 and check(out, "l1.tool_call_validity")["pass"] is False


def test_tool_call_validity_other_adapter_refused(world: World) -> None:
    _write(world.opts.drift_report, _drift_report(world.adapters["champ"]))
    code, out = run(world)
    assert code == 3 and "adapter" in out["error"]


def test_drift_baseline_not_base_refused(world: World) -> None:
    doc = _drift_report(world.adapters["cand"])
    doc["baseline"] = "sft"
    _write(world.opts.drift_report, doc)
    code, _ = run(world)
    assert code == 3


def test_ifeval_drop_over_limit_fails(world: World) -> None:
    _ifeval(world.runs, CAND, 0.60, world.adapters["cand"])
    code, out = run(world)
    assert code == 2 and check(out, "l1.ifeval")["pass"] is False


def test_ifeval_missing_is_not_evaluated(world: World) -> None:
    for p in (world.runs / "eval-ifeval" / CAND).rglob("result.json"):
        p.unlink()
    code, out = run(world)
    assert code == 3 and check(out, "l1.ifeval")["pass"] is None


def test_ifeval_result_of_other_adapter_refused(world: World) -> None:
    _ifeval(world.runs, CAND, 0.70, world.adapters["champ"])
    code, _ = run(world)
    assert code == 3


# --- brand-swap ---------------------------------------------------------------------------------


def _edit_brand(w: World, edit: Callable[[dict[str, Any]], None]) -> None:
    doc = json.loads(w.opts.brand_swap_report.read_text())
    edit(doc)
    _write(w.opts.brand_swap_report, doc)


def test_brand_swap_gate_false_fails(world: World) -> None:
    _edit_brand(world, lambda d: d["gates"]["G2"].update({"pass": False}))
    code, out = run(world)
    assert code == 2 and check(out, "brand_swap.G2")["pass"] is False
    assert check(out, "brand_swap.G1")["pass"] is True


def test_brand_swap_gate_null_not_evaluated(world: World) -> None:
    _edit_brand(world, lambda d: d["gates"]["G1"].update({"pass": None}))
    code, out = run(world)
    assert code == 3 and "brand_swap.G1" in out["decision"]


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d["scored_model"].update({"adapter": "/elsewhere"}),
        lambda d: d.update({"champion": None}),
        lambda d: d["champion"].update({"adapter": "/elsewhere"}),
        lambda d: d["thresholds"].update({"g2_raw_vs_champion_ci_upper_max": 0.5}),
        lambda d: d["thresholds"].update({"file": "(given by caller)"}),
        lambda d: d["filter"].update({"version": "of-0"}),
        lambda d: d.pop("gate_rule"),
        lambda d: d.update({"gate_rule": "ci_filtered_raw_guard_2026-12-18"}),
        lambda d: d["filter"].update({"version": "garbage"}),
    ],
    ids=[
        "scored",
        "no-champion",
        "champion",
        "thresholds",
        "file",
        "filter",
        "no-rule",
        "old-rule",
        "garbage",
    ],
)
def test_brand_swap_evidence_mismatch_refused(
    world: World, edit: Callable[[dict[str, Any]], None]
) -> None:
    _edit_brand(world, edit)
    code, out = run(world)
    assert code == 3 and out["status"] == "refused"
    assert versions(world) == []


@pytest.mark.parametrize(("offset", "want"), [(0, 0), (1, 0), (-1, 3)])
def test_filter_floor_boundary(world: World, offset: int, want: int) -> None:
    n = gate.filter_number(MIN_CERTIFIED_FILTER_VERSION) + offset
    _edit_brand(world, lambda d: d["filter"].update({"version": f"of-{n}"}))
    code, out = run(world)
    assert code == want, out
    if want == 3:
        assert "older than" in out["error"]


def test_version_tag_is_the_reports_filter_version(world: World) -> None:
    _edit_brand(world, lambda d: d["filter"].update({"version": "of-99"}))
    code, out = run(world)
    assert code == 0
    tags = world.tracker.get_version_tags("qwen35-4b", out["version"])
    assert tags["cxv.filter_version"] == "of-99"


# --- L2 and calibration -------------------------------------------------------------------------


def _l2(w: World, report: dict[str, Any] | None = None, **tags: str) -> None:
    run_id = w.tracker.create_child_run("l2b", tags=_l2_tags(**tags))
    w.tracker.log_dict(run_id, report or _l2_report(), gate.L2_ARTIFACT)
    w.opts = replace(w.opts, l2_run=run_id)


def test_l2_failed_check_fails(world: World) -> None:
    bad = _l2_report(checks={"policy": {"pass": False}}, **{"pass": False})
    _l2(world, bad, **{"cxv.l2.pass": "false"})
    code, out = run(world)
    assert code == 2 and "policy" in check(out, "l2")["detail"]


def test_l2_too_few_pairs_fails(world: World) -> None:
    _l2(world, _l2_report(n_paired=299))
    code, out = run(world)
    assert code == 2 and "min_pairs" in check(out, "l2")["detail"]


def test_l2_incomplete_not_evaluated(world: World) -> None:
    _l2(world, _l2_report(complete=False), **{"cxv.l2.complete": "false"})
    code, out = run(world)
    assert code == 3 and check(out, "l2")["pass"] is None


def test_l2_missing_artifact_not_evaluated(world: World) -> None:
    world.opts = replace(
        world.opts, l2_run=world.tracker.create_child_run("l2-empty", tags=_l2_tags())
    )
    code, out = run(world)
    assert code == 3 and check(out, "l2")["pass"] is None


def test_l2_for_another_run_refused(world: World) -> None:
    _l2(world, **{"cxv.train.run_id": CHAMP})
    code, out = run(world)
    assert code == 3 and "not for" in out["error"]


def test_l2_claude_cli_refused(world: World) -> None:
    judge = {**_l2_report()["judge"], "backend": "claude_cli"}
    _l2(world, _l2_report(judge=judge), **{"cxv.judge.backend": "claude_cli"})
    code, out = run(world)
    assert code == 3 and "backend" in out["error"]


def test_l2_judge_model_differs_from_thresholds_refused(world: World) -> None:
    judge = {**_l2_report()["judge"], "model": "other"}
    _l2(world, _l2_report(judge=judge), **{"cxv.judge.model": "other"})
    code, out = run(world)
    assert code == 3 and "thresholds.yaml" in out["error"]


def test_l2_baseline_run_is_recorded(world: World) -> None:
    base = {"identity": f"run:{CHAMP}", "kind": "run"}
    _l2(world, _l2_report(baseline=base))
    code, out = run(world)
    assert code == 0 and check(out, "l2")["evidence"]["baseline_kind"] == "run"
    report = world.tracker.load_json_artifact(out["gate_run_id"], "gate/report.json")
    assert report["l2_baseline"] == {"kind": "run", "identity": f"run:{CHAMP}"}


def _cal(w: World, doc: dict[str, Any] | None = None, **tags: str) -> None:
    run_id = w.tracker.create_child_run("cal2", tags=_cal_tags(**tags))
    default = {"format": gate.CALIBRATE_FORMAT, "pass": True, "judge": {"backends": ["anthropic"]}}
    w.tracker.log_dict(run_id, doc or default, gate.CALIBRATE_ARTIFACT)
    w.opts = replace(w.opts, calibration_run=run_id)


@pytest.mark.parametrize(
    "tags",
    [
        {"cxv.calibrate.pass": "false"},
        {"cxv.eval": "l2"},
        {"cxv.judge.model": "other"},
        {"cxv.judge.hl_system_sha256": "hl2"},
        {"cxv.judge.backend": "mixed"},
        {"cxv.judge.backend": "claude_cli"},
    ],
)
def test_calibration_precondition_refused(world: World, tags: dict[str, str]) -> None:
    _cal(world, **tags)
    code, out = run(world)
    assert code == 3 and "calibration" in out["error"]
    assert versions(world) == []


def test_calibration_report_with_claude_cli_verdicts_refused(world: World) -> None:
    doc = {"format": gate.CALIBRATE_FORMAT, "pass": True, "judge": {"backends": ["claude_cli"]}}
    _cal(world, doc)
    code, out = run(world)
    assert code == 3 and "claude_cli" in out["error"]


def test_calibration_artifact_missing_not_evaluated(world: World) -> None:
    world.opts = replace(
        world.opts, calibration_run=world.tracker.create_child_run("cal-empty", tags=_cal_tags())
    )
    code, out = run(world)
    assert code == 3 and check(out, "calibration")["pass"] is None


# --- decision ---------------------------------------------------------------------------------


def test_decide_orders_refused_before_failed() -> None:
    ok, bad, none = gate.Check("a", True, ""), gate.Check("b", False, ""), gate.Check("c", None, "")
    assert gate.decide([ok])[0] == 0
    assert gate.decide([ok, bad])[0] == 2
    assert gate.decide([ok, bad, none])[0] == 3
    assert "c" in gate.decide([none])[1]
