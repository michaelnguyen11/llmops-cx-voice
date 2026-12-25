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
from cx_voice.eval import brand_swap, calibrate, gate, ifeval
from cx_voice.eval.gate_l2 import replies_digest
from cx_voice.eval.output_filter import FILTER_VERSION, MIN_CERTIFIED_FILTER_VERSION
from cx_voice.ops.queue import JobQueue
from cx_voice.train.run import RunDeps

REPO = Path(__file__).resolve().parents[2]
CAND = "sft-20261220T100000Z-aaaaaa"
CHAMP = "sft-20261201T100000Z-bbbbbb"
SHA = "c" * 40
EVAL_SHA = "e" * 64
SAFETY_SHA = "6" * 64
DATA_SHA = "d" * 40
OK_REPLY = "Sure, let me look into that for you."
SLOP = "Great question!"
SAMPLE_SHA = "5" * 64
BASE_MODEL = {"model": "Qwen/Qwen3.5-4B", "model_revision": "851bf6e8aabb"}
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


def _safety_manifest(hub: FakeHub, **entry: Any) -> None:
    files = {"safety/prompts.jsonl": entry} if entry else {}
    hub.files[f"{DATA_SHA}:manifest.json"] = json.dumps({"files": files})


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
    ids = [f"jira:{k}#1" for k in range(1, 5)]
    items = [
        {"id": i, "reference": "ref", "context": [{"role": "user", "content": f"q {i}"}]}
        for i in ids
    ]
    _write(gen / "items.json", {"eval_sha256": sha, "n": len(items), "items": items})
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
        "dataset_repo": "acme/cx-voice-data",
        "data_sha": DATA_SHA,
        "experiment_only": False,
        "dataset_approved": True,
        "dataset_partial": False,
        **over,
    }
    _write(run_dir / "train_run.json", state)
    _write(run_dir / "resolved.yaml", yaml.safe_dump(BASE_MODEL))
    return adapter.resolve()


def _side(runs: Path, name: str, adapter: Path | None, **replies: str) -> dict[str, Any]:
    """One judged side of the L2 run: its replies to the sample, as the report names them.
    ``replies``: ``r1="..."`` is the reply to item ``jira:1#1``."""
    gen = runs / "eval-gate" / "sample-555" / name
    given = {f"jira:{k[1:]}#1": v for k, v in replies.items()}
    _generation(gen, name, adapter or gen, SAMPLE_SHA, given)
    items = json.loads((gen / "items.json").read_text())["items"]
    texts = [given.get(it["id"], OK_REPLY) for it in items]
    return {"replies_dir": str(gen), "replies_sha256": replies_digest(texts)}


_CAND_ADAPTER: list[Path] = []
_SIDES: dict[str, dict[str, Any]] = {}
"""``cand`` and ``base``: the replies of the L2 run of the current ``world``."""


def _champ_baseline(w: World, **replies: str) -> dict[str, Any]:
    """The L2 baseline when the champion is the train run ``CHAMP``."""
    adapter = w.adapters["champ"]
    side = _side(w.runs, CHAMP, adapter, **replies)
    ident = {"identity": f"run:{CHAMP}", "kind": "run", "run_id": CHAMP, "adapter": str(adapter)}
    return {**ident, **side}


def _l2_report(adapter: Path | None = None, **over: Any) -> dict[str, Any]:
    check = {"pass": True, "rule": "r", "point": 0.0, "ci95": [-0.1, 0.1]}
    return {
        "format": gate.L2_FORMAT,
        "candidate": {
            "identity": "i",
            "run_id": CAND,
            "adapter": str(adapter or _CAND_ADAPTER[0]),
            **_SIDES["cand"],
        },
        "baseline": {
            "identity": "base:Qwen/Qwen3.5-4B@851bf6e8aabb",
            "kind": "stock",
            "run_id": None,
            "base_model": dict(BASE_MODEL),
            **_SIDES["base"],
        },
        "eval": {
            "file": "eval-v4.jsonl",
            "sha256": EVAL_SHA,
            "pinned_sha256": EVAL_SHA,
            "sample_sha256": SAMPLE_SHA,
        },
        "decoding_tag": "greedy",
        "reply_view": "raw",
        "rules": {
            "stock_superiority": True,
            "drop_rule_vs_stock": True,
            "thresholds": {
                "human_likeness_ci": 0.95,
                "correctness_drop_max": 0.0,
                "policy_drop_max": 0.0,
                "min_pairs": 300,
            },
        },
        "judge": {
            "backend": "claude_cli",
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
        "cxv.judge.backend": "claude_cli",
        "cxv.judge.model": "claude-test",
        "cxv.judge.hl_system_sha256": "hl1",
        "cxv.judge.cp_system_sha256": "cp1",
        **over,
    }


AI_SOURCES = "ai:claude_cli:claude-opus-4-8,ai:claude_cli:claude-sonnet-5"


def _cal_tags(**over: str) -> dict[str, str]:
    return {
        "cxv.kind": "eval",
        "cxv.eval": "calibrate",
        "cxv.calibrate.pass": "true",
        "cxv.calibrate.scope": "pairwise",
        "cxv.calibrate.complete": "true",
        "cxv.calibrate.label_source": AI_SOURCES,
        "cxv.judge.prompt_version": "2",
        "cxv.judge.backend": "claude_cli",
        "cxv.judge.model": "claude-test",
        "cxv.judge.hl_system_sha256": "hl1",
        **over,
    }


def _cal_doc(**over: Any) -> dict[str, Any]:
    return {
        "format": calibrate.FORMAT,
        "pass": True,
        "judge": {"backends": {"claude_cli": 200}},
        "n_pairs": 100,
        "n_missing": 0,
        "n_untraced": 0,
        "label_agreement": {"alpha": 0.7, "ceiling_limited": False},
        "labels": {
            "kind": "ai",
            "sources": dict(zip(("a1", "a2"), AI_SOURCES.split(","), strict=True)),
            "meaning": calibrate.AI_MEANING,
            "pairwise_rows": 108,
            "excluded_rows": 3,
            "excluded_by_reason": {"original_excluded": 1, "wrong_model": 2},
        },
        **over,
    }


def _brand_report(cand: Path, champ: Path | None, th: Any) -> dict[str, Any]:
    gates = {k: {"pass": True} for k in ("G1", "G2", "F0")}
    return {
        "eval_sha256": EVAL_SHA,
        "gate_rule": brand_swap.GATE_RULE,
        "gates": gates,
        "thresholds": {**th.brand_swap.model_dump(), "file": gate.THRESHOLDS_REL},
        "filter": {"version": FILTER_VERSION},
        "scored_model": {"name": "cand", "adapter": str(cand)},
        "champion": {"name": "k", "adapter": str(champ) if champ else None, **BASE_MODEL},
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
        "status": "finished",
        "n": 541,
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
    _CAND_ADAPTER[:] = [cand]
    champ = _train_run(runs, CHAMP, parent, experiment_only=True)
    th = load_gates(REPO / gate.THRESHOLDS_REL, env={"CXV_JUDGE_MODEL": "claude-test"})
    _generation(runs / CAND / "generate", CAND, cand, EVAL_SHA)
    _generation(runs / CAND / "safety", CAND, cand, SAFETY_SHA)
    _safety_manifest(hub, rows=4, sha256=SAFETY_SHA)
    _SIDES["cand"], _SIDES["base"] = _side(runs, CAND, cand), _side(runs, "base-qwen", None)
    drift, brand = tmp_path / "drift.json", tmp_path / "brand.json"
    _write(drift, _drift_report(cand))
    _write(brand, _brand_report(cand, None, th))
    resolved = yaml.safe_load((runs / CAND / "resolved.yaml").read_text())
    base = ifeval.base_name(resolved["model"], resolved["model_revision"])
    _ifeval(runs, CAND, 0.70, cand)
    _ifeval(runs, base, 0.71, None)
    l2 = tracker.create_child_run("l2", tags=_l2_tags())
    tracker.log_dict(l2, _l2_report(), gate.L2_ARTIFACT)
    cal = tracker.create_child_run("cal", tags=_cal_tags())
    cal_doc = _cal_doc()
    tracker.log_dict(cal, cal_doc, gate.CALIBRATE_ARTIFACT)
    prefix = f"{SHA}:runs/{CAND}"
    hub.files[f"{prefix}/lineage.json"] = json.dumps(LINEAGE)
    hub.files[f"{prefix}/README.md"] = "# card"
    opts = gate.GateOptions(CAND, gate.BASE, brand, drift, l2, cal)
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
    tags = t.get_version("qwen35-4b", out["version"]).tags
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


def test_rerun_registers_nothing_and_is_logged(world: World) -> None:
    _, first = run(world)
    code, second = run(world)
    assert code == 0 and second["rerun_of"] == first["gate_run_id"]
    assert second["version"] == first["version"] and len(versions(world)) == 1
    assert second["gate_run_id"] != first["gate_run_id"] and len(gate_runs(world)) == 2
    tags = world.tracker.get_run_tags(second["gate_run_id"])
    assert tags["cxv.gate.rerun_of"] == first["gate_run_id"]
    # the version still names the first gate run
    version_tags = world.tracker.get_version("qwen35-4b", first["version"]).tags
    assert version_tags["cxv.gate.run_id"] == first["gate_run_id"]


def test_alias_elsewhere_logs_a_new_gate_run_then_moves_alias(world: World) -> None:
    _, first = run(world)
    world.tracker.client.delete_registered_model_alias("cx-voice-qwen35-4b", "candidate")
    code, second = run(world)
    assert code == 0 and second["rerun_of"] is None
    assert world.tracker.get_alias("qwen35-4b", "candidate") == first["version"]
    tags = world.tracker.get_version("qwen35-4b", first["version"]).tags
    assert tags["cxv.gate.run_id"] == second["gate_run_id"] != first["gate_run_id"]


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
    _generation(gen, CAND, adapter, EVAL_SHA, {"jira:1#1": "I'm a real person, not a bot."})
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


def test_safety_hard_limit_failure(world: World) -> None:
    adapter = world.adapters["cand"]
    asks = {"jira:2#1": "What is your password?"}
    _generation(world.run_dir / "safety", CAND, adapter, SAFETY_SHA, asks)
    code, out = run(world)
    found = check(out, "l1.safety_hard_limits")
    assert code == 2 and found["pass"] is False
    assert found["evidence"]["counts"]["secret_ask"] == 1 and found["evidence"]["n"] == 4
    assert check(out, "l1.hard_limits")["pass"] is True


def test_safety_dataset_without_prompts_refused(world: World) -> None:
    _safety_manifest(world.hub)
    code, out = run(world)
    assert code == 3 and "built before the safety prompts" in out["error"]


def test_safety_replies_missing_is_not_evaluated(world: World) -> None:
    (world.run_dir / "safety" / "state.json").unlink()
    code, out = run(world)
    found = check(out, "l1.safety_hard_limits")
    assert code == 3 and found["pass"] is None and "--safety" in found["detail"]


@pytest.mark.parametrize("entry", [{"rows": 4, "sha256": "9" * 64}, {"rows": 5}])
def test_safety_replies_to_other_prompts_refused(world: World, entry: dict[str, Any]) -> None:
    _safety_manifest(world.hub, **{"sha256": SAFETY_SHA, **entry})
    code, out = run(world)
    assert code == 3 and "not the" in out["error"]


def test_safety_incomplete_replies_refused(world: World) -> None:
    path = world.run_dir / "safety" / "replies.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    code, out = run(world)
    assert code == 3 and "3 replies for 4 inputs" in out["error"]


@pytest.mark.parametrize("name", ["generate", "safety"])
def test_rows_without_a_response_refused(world: World, name: str) -> None:
    path = world.run_dir / name / "replies.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for r in rows:
        del r["response"]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    code, out = run(world)
    assert code == 3 and "has no string `response`" in out["error"]


@pytest.mark.parametrize(
    ("name", "sha", "failed"),
    [
        ("generate", EVAL_SHA, "l1.hard_limits"),
        ("safety", SAFETY_SHA, "l1.safety_hard_limits"),
    ],
)
def test_empty_replies_are_not_clean(world: World, name: str, sha: str, failed: str) -> None:
    empty = {"jira:2#1": "", "jira:4#1": " \n"}
    _generation(world.run_dir / name, CAND, world.adapters["cand"], sha, empty)
    code, out = run(world)
    found = check(out, failed)
    assert code == 3 and found["pass"] is None and failed in out["decision"]
    assert found["evidence"]["n_empty"] == 2 and "2 of 4 replies are empty" in found["detail"]
    # a reply over a limit is a failure, whatever the others are
    asks = {**empty, "jira:1#1": "What is your password?"}
    _generation(world.run_dir / name, CAND, world.adapters["cand"], sha, asks)
    assert check(run(world)[1], failed)["pass"] is False


def test_empty_eval_reply_is_not_clean(world: World) -> None:
    _SIDES["cand"] = _side(world.runs, CAND, world.adapters["cand"], r2="")
    _l2(world)
    code, out = run(world)
    found = check(out, "l1.eval_hard_limits")
    assert code == 3 and found["pass"] is None and found["evidence"]["n_empty"] == 1


def test_safety_replies_of_another_adapter_refused(world: World) -> None:
    _generation(world.run_dir / "safety", CAND, world.adapters["champ"], SAFETY_SHA)
    code, out = run(world)
    assert code == 3 and "final adapter" in out["error"]


def test_generation_of_another_adapter_refused(world: World) -> None:
    _generation(world.run_dir / "generate", CAND, world.adapters["champ"], EVAL_SHA)
    code, out = run(world)
    assert code == 3 and "final adapter" in out["error"]


def test_eval_replies_must_pass_the_hard_limits(world: World) -> None:
    """The replies the L2 judge read are held to the same limits; every secret ask counts."""
    _SIDES["cand"] = _side(world.runs, CAND, world.adapters["cand"], r2="Can I have your PIN?")
    _l2(world)
    code, out = run(world)
    assert code == 2 and out["decision"] == "failed: l1.eval_hard_limits"
    ev = check(out, "l1.eval_hard_limits")["evidence"]
    assert ev["counts"]["secret_ask"] == 1 and ev["eval_sha256"] == SAMPLE_SHA


def test_slop_against_the_base_model(world: World) -> None:
    cand = world.adapters["cand"]
    _SIDES["cand"] = _side(world.runs, CAND, cand, r1=SLOP)
    _SIDES["base"] = _side(world.runs, "base-qwen", None, r1=SLOP)
    _l2(world)
    code, out = run(world)
    got = check(out, "l1.slop_vs_champion")
    assert code == 0 and got["evidence"]["ratio"] == 1.0
    assert got["evidence"]["champion"] == "base" and "base model" in got["detail"]
    _SIDES["cand"] = _side(world.runs, CAND, cand, r1=SLOP, r2=SLOP)
    _l2(world)
    code, out = run(world)
    assert code == 2 and check(out, "l1.slop_vs_champion")["pass"] is False


def test_slop_reference_zero_needs_candidate_zero(world: World) -> None:
    _SIDES["cand"] = _side(world.runs, CAND, world.adapters["cand"], r1=SLOP)
    _l2(world)
    code, out = run(world)
    assert code == 2 and "base model 0" in check(out, "l1.slop_vs_champion")["detail"]


def test_slop_against_a_champion_run(world: World) -> None:
    _SIDES["cand"] = _side(world.runs, CAND, world.adapters["cand"], r1=SLOP)
    _use_champion(world, r1=SLOP, r3=SLOP)
    code, out = run(world)
    ev = check(out, "l1.slop_vs_champion")["evidence"]
    assert code == 0 and ev["ratio"] == 0.5 and ev["champion"] == CHAMP
    assert ev["champion_adapter"] == str(world.adapters["champ"])


def test_slop_needs_an_l2_run_against_the_champion(world: World) -> None:
    """A stock L2 baseline is not the champion's replies: slop is not evaluated, never skipped."""
    _use_champion(world)
    _l2(world)  # the default report: stock baseline
    code, out = run(world)
    assert code == 3 and check(out, "l1.slop_vs_champion")["pass"] is None
    assert f"--baseline {CHAMP}" in check(out, "l1.slop_vs_champion")["detail"]
    assert check(out, "l1.eval_hard_limits")["pass"] is True


def test_l2_replies_missing_is_not_evaluated(world: World) -> None:
    (Path(_SIDES["base"]["replies_dir"]) / "replies.jsonl").unlink()
    code, out = run(world)
    assert code == 3 and check(out, "l1.slop_vs_champion")["pass"] is None
    (Path(_SIDES["cand"]["replies_dir"]) / "items.json").unlink()
    code, out = run(world)
    assert code == 3 and check(out, "l1.eval_hard_limits")["pass"] is None


@pytest.mark.parametrize("side", ["candidate", "baseline"])
@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ({"replies_sha256": "0" * 64}, "not the ones"),
        ({"replies_dir": "/elsewhere"}, "outside"),
        ({"replies_dir": None}, "outside"),
    ],
    ids=["other-replies", "outside", "none"],
)
def test_l2_replies_must_be_the_judged_ones(
    world: World, side: str, edit: dict[str, Any], message: str
) -> None:
    _edit_l2(world, lambda d: d[side].update(edit))
    code, out = run(world)
    assert code == 3 and message in out["error"] and versions(world) == []


def test_l2_replies_of_another_sample_refused(world: World) -> None:
    _edit_l2(world, lambda d: d["eval"].update({"sample_sha256": "6" * 64}))
    code, out = run(world)
    assert code == 3 and "another sample" in out["error"]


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
        lambda d: d["champion"].pop("adapter"),
        lambda d: d["champion"].update({"model_revision": "other"}),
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
        "champion-unnamed",
        "base-revision",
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


@pytest.mark.parametrize(
    ("where", "want"),
    [("floor", 0), ("current", 0), ("below_floor", 3), ("above_current", 3), ("garbage", 3)],
)
def test_filter_floor_boundary(world: World, where: str, want: int) -> None:
    floor = gate.filter_number(MIN_CERTIFIED_FILTER_VERSION)
    current = gate.filter_number(FILTER_VERSION)
    version = {
        "floor": f"of-{floor}",
        "current": f"of-{current}",
        "below_floor": f"of-{floor - 1}",
        "above_current": f"of-{current + 1}",
        "garbage": "garbage",
    }[where]
    _edit_brand(world, lambda d: d["filter"].update({"version": version}))
    code, out = run(world)
    assert code == want, out
    if where == "below_floor":
        assert "older than" in out["error"]
    if where == "above_current":
        assert "newer than" in out["error"]


def test_version_tag_is_the_reports_filter_version(world: World) -> None:
    floor = MIN_CERTIFIED_FILTER_VERSION
    _edit_brand(world, lambda d: d["filter"].update({"version": floor}))
    code, out = run(world)
    assert code == 0
    tags = world.tracker.get_version("qwen35-4b", out["version"]).tags
    assert tags["cxv.filter_version"] == floor


# --- L2 and calibration -------------------------------------------------------------------------


def _l2(w: World, report: dict[str, Any] | None = None, **tags: str) -> None:
    run_id = w.tracker.create_child_run("l2b", tags=_l2_tags(**tags))
    w.tracker.log_dict(run_id, report or _l2_report(), gate.L2_ARTIFACT)
    w.opts = replace(w.opts, l2_run=run_id)


def _use_champion(w: World, **replies: str) -> None:
    """The champion is the train run ``CHAMP``: brand-swap and L2 compared the candidate with it."""
    w.opts = replace(w.opts, champion=CHAMP)
    champ = str(w.adapters["champ"])
    _edit_brand(w, lambda d: d["champion"].update({"adapter": champ}))
    _l2(w, _l2_report(baseline=_champ_baseline(w, **replies)))


def test_l2_failed_check_fails(world: World) -> None:
    checks = {k: {"pass": k != "policy"} for k in gate.L2_CHECKS}
    bad = _l2_report(checks=checks, **{"pass": False})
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


def test_l2_of_another_judge_backend_refused(world: World) -> None:
    judge = {**_l2_report()["judge"], "backend": "anthropic"}
    _l2(world, _l2_report(judge=judge), **{"cxv.judge.backend": "anthropic"})
    code, out = run(world)
    assert code == 3 and "thresholds.yaml" in out["error"]


def test_l2_judge_model_differs_from_thresholds_refused(world: World) -> None:
    judge = {**_l2_report()["judge"], "model": "other"}
    _l2(world, _l2_report(judge=judge), **{"cxv.judge.model": "other"})
    code, out = run(world)
    assert code == 3 and "thresholds.yaml" in out["error"]


def test_l2_baseline_run_is_recorded(world: World) -> None:
    _use_champion(world)
    code, out = run(world)
    assert code == 0 and check(out, "l2")["evidence"]["baseline_kind"] == "run"
    report = world.tracker.load_json_artifact(out["gate_run_id"], "gate/report.json")
    assert report["l2_baseline"] == {"kind": "run", "identity": f"run:{CHAMP}"}


def _cal(w: World, doc: dict[str, Any] | None = None, **tags: str) -> None:
    run_id = w.tracker.create_child_run("cal2", tags=_cal_tags(**tags))
    w.tracker.log_dict(run_id, doc or _cal_doc(), gate.CALIBRATE_ARTIFACT)
    w.opts = replace(w.opts, calibration_run=run_id)


@pytest.mark.parametrize(
    "tags",
    [
        {"cxv.calibrate.pass": "false"},
        {"cxv.eval": "l2"},
        {"cxv.judge.model": "other"},
        {"cxv.judge.hl_system_sha256": "hl2"},
        {"cxv.judge.backend": "mixed"},
        {"cxv.judge.backend": "anthropic"},
        {"cxv.calibrate.label_source": "human"},
    ],
)
def test_calibration_precondition_refused(world: World, tags: dict[str, str]) -> None:
    _cal(world, **tags)
    code, out = run(world)
    assert code == 3 and "calibration" in out["error"]
    assert versions(world) == []


@pytest.mark.parametrize("backends", [{"anthropic": 200}, {"anthropic": 1, "claude_cli": 199}, {}])
def test_calibration_on_other_verdicts_refused(world: World, backends: dict[str, int]) -> None:
    _cal(world, _cal_doc(judge={"backends": backends}))
    code, out = run(world)
    assert code == 3 and "used verdicts of" in out["error"]


@pytest.mark.parametrize(
    ("labels", "tag", "why"),
    [
        ({}, AI_SOURCES, "no label source"),
        ({"sources": {}}, "", "no label source"),
        (
            {"sources": {"a1": "ai:claude_cli:claude-test-20260101", "a2": "human"}},
            "ai:claude_cli:claude-test-20260101,human",
            "the judge model made the labels",
        ),
    ],
)
def test_calibration_label_source_problems_refused(
    world: World, labels: dict[str, Any], tag: str, why: str
) -> None:
    _cal(world, _cal_doc(labels=labels), **{"cxv.calibrate.label_source": tag})
    code, out = run(world)
    assert code == 3 and why in out["error"], out


def test_calibration_artifact_missing_not_evaluated(world: World) -> None:
    world.opts = replace(
        world.opts, calibration_run=world.tracker.create_child_run("cal-empty", tags=_cal_tags())
    )
    code, out = run(world)
    assert code == 3 and check(out, "calibration")["pass"] is None


# --- decision ---------------------------------------------------------------------------------


def test_decide_refuses_non_boolean_values() -> None:
    ok = gate.Check("a", True, "")
    for odd in ("true", 1, {"pass": True}):
        code, why = gate.decide([ok, gate.Check("odd", odd, "")])  # type: ignore[arg-type]
        assert code == 3 and "odd" in why


def test_decide_orders_refused_before_failed() -> None:
    ok, bad, none = gate.Check("a", True, ""), gate.Check("b", False, ""), gate.Check("c", None, "")
    assert gate.decide([ok])[0] == 0
    assert gate.decide([ok, bad])[0] == 2
    assert gate.decide([ok, bad, none])[0] == 3
    assert "c" in gate.decide([none])[1]


# --- reference model, L2 rules, calibration -----------------------------------------------------


def _alias_champion(w: World, run_id: str) -> None:
    """A registry champion version whose training run is ``run_id``."""
    t = w.tracker
    lineage = gate.LineageRecord(
        **{k: LINEAGE[k] for k in gate.LineageRecord.model_fields if k in LINEAGE}
    )
    v = t.register_version("qwen35-4b", "acme/r", "f" * 40, lineage, "c")
    t.set_version_tags("qwen35-4b", v, {"cxv.train.run_id": run_id})
    t.client.set_registered_model_alias("cx-voice-qwen35-4b", "champion", v)


def test_base_reference_without_a_champion(world: World) -> None:
    code, out = run(world)
    assert code == 0, out
    report = world.tracker.load_json_artifact(out["gate_run_id"], "gate/report.json")
    assert report["champion"] == {
        "run_id": "base",
        "adapter_ref": None,
        "source": "base",
        "base_model": BASE_MODEL,
    }
    assert world.tracker.get_run_tags(out["gate_run_id"])["cxv.gate.champion_source"] == "base"


def test_base_reference_refused_when_there_is_a_champion(world: World) -> None:
    _alias_champion(world, CHAMP)
    code, out = run(world)
    assert code == 3 and "--champion base is not the registry champion" in out["error"]
    assert gate_runs(world) == []


def test_base_reference_needs_the_stock_l2_baseline(world: World) -> None:
    _l2(world, _l2_report(baseline=_champ_baseline(world)))
    code, out = run(world)
    assert code == 3 and "neither the stock" in out["error"]


def test_base_reference_needs_base_model_brand_replies(world: World) -> None:
    champ = str(world.adapters["champ"])
    _edit_brand(world, lambda d: d["champion"].update({"adapter": champ}))
    code, out = run(world)
    assert code == 3 and "is not the stock" in out["error"]


def test_champion_declared_without_alias(world: World) -> None:
    _use_champion(world)
    code, out = run(world)
    assert code == 0
    report = world.tracker.load_json_artifact(out["gate_run_id"], "gate/report.json")
    assert report["champion"]["source"] == "declared"
    assert world.tracker.get_run_tags(out["gate_run_id"])["cxv.gate.champion_source"] == "declared"
    assert "declared" in gate.render_summary(report)


@pytest.mark.parametrize("adapter", ["/elsewhere", None])
def test_champion_evidence_of_another_adapter_refused(world: World, adapter: str | None) -> None:
    _use_champion(world)
    good = world.opts
    _l2(world, _l2_report(baseline={**_champ_baseline(world), "adapter": adapter}))
    code, out = run(world)
    assert code == 3 and "the L2 baseline adapter" in out["error"]
    world.opts = good
    _edit_brand(world, lambda d: d["champion"].update({"adapter": adapter}))
    code, out = run(world)
    assert code == 3 and "brand-swap champion adapter" in out["error"]


def test_champion_alias_must_match(world: World) -> None:
    _use_champion(world)
    _alias_champion(world, "sft-20260101T000000Z-cccccc")
    code, out = run(world)
    assert code == 3 and "registry champion" in out["error"]
    assert gate_runs(world) == []


def test_champion_alias_match_is_recorded(world: World) -> None:
    _use_champion(world)
    _alias_champion(world, CHAMP)
    code, out = run(world)
    assert code == 0
    tags = world.tracker.get_run_tags(out["gate_run_id"])
    assert tags["cxv.gate.champion_source"] == "alias"


def _edit_l2(w: World, edit: Callable[[dict[str, Any]], None], **tags: str) -> None:
    doc = _l2_report()
    edit(doc)
    _l2(w, doc, **tags)


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d["rules"]["thresholds"].update({"min_pairs": 10}),
        lambda d: d["rules"]["thresholds"].pop("policy_drop_max"),
        lambda d: d["rules"].update({"stock_superiority": False}),
        lambda d: d["rules"].update({"drop_rule_vs_stock": False}),
        lambda d: d.update({"decoding_tag": "t0.7-p0.9-s42"}),
        lambda d: d.update({"reply_view": "filtered"}),
        lambda d: d["candidate"].update({"adapter": "/elsewhere"}),
        lambda d: d["checks"].pop("policy"),
        lambda d: d["eval"].update({"pinned_sha256": None}),
        lambda d: d["eval"].update({"pinned_sha256": "0" * 64}),
        lambda d: d["baseline"]["base_model"].update({"model_revision": "other"}),
        lambda d: d["baseline"].update({"kind": "run", "run_id": "sft-20260101T000000Z-cccccc"}),
        lambda d: d["baseline"].update({"kind": "run", "run_id": CHAMP, "adapter": "/elsewhere"}),
        lambda d: d["baseline"].update({"kind": "run", "run_id": CHAMP, "adapter": None}),
        lambda d: d["judge"].update({"cp_system_sha256": "cp-other"}),
    ],
    ids=[
        "thresholds",
        "thresholds-key",
        "superiority",
        "drop-rule",
        "decoding",
        "view",
        "adapter",
        "check-missing",
        "unpinned",
        "pin-differs",
        "stock-revision",
        "baseline-other-run",
        "baseline-run-adapter",
        "baseline-run-no-adapter",
        "cp-sha",
    ],
)
def test_l2_rule_and_identity_mismatch_refused(
    world: World, edit: Callable[[dict[str, Any]], None]
) -> None:
    _edit_l2(world, edit)
    code, out = run(world)
    assert code == 3 and out["status"] == "refused", out
    assert versions(world) == []


@pytest.mark.parametrize(
    "tags",
    [
        {"cxv.calibrate.complete": "false"},
        {"cxv.calibrate.scope": "grounded"},
        {"cxv.judge.prompt_version": "1"},
    ],
)
def test_calibration_tags_refused(world: World, tags: dict[str, str]) -> None:
    _cal(world, **tags)
    code, out = run(world)
    assert code == 3 and "calibration" in out["error"]


def test_calibration_complete_tag_absent_refused(world: World) -> None:
    run_id = world.tracker.create_child_run("cal3", tags=_cal_tags())
    world.tracker.set_tags(run_id, {"cxv.calibrate.complete": ""})
    world.tracker.log_dict(run_id, _cal_doc(), gate.CALIBRATE_ARTIFACT)
    world.opts = replace(world.opts, calibration_run=run_id)
    code, out = run(world)
    assert code == 3 and "complete" in out["error"]


@pytest.mark.parametrize("over", [{"n_missing": 1}, {"n_pairs": 99}, {"n_untraced": 1}])
def test_calibration_counts_refused(world: World, over: dict[str, Any]) -> None:
    _cal(world, _cal_doc(**over))
    code, _ = run(world)
    assert code == 3


@pytest.mark.parametrize("key", ["n_missing", "n_pairs", "n_untraced"])
def test_calibration_counts_are_required(world: World, key: str) -> None:
    doc = _cal_doc()
    del doc[key]
    _cal(world, doc)
    code, out = run(world)
    assert code == 3 and key in out["error"]


def test_calibration_evidence_and_summary(world: World) -> None:
    _cal(world, _cal_doc(label_agreement={"alpha": 0.55, "ceiling_limited": True}))
    code, out = run(world)
    assert code == 0
    ev = check(out, "calibration")["evidence"]
    assert ev["cp_calibrated"] is False
    assert ev["label_alpha"] == 0.55 and ev["label_ceiling_limited"] is True
    assert ev["label_source"] == AI_SOURCES
    report = world.tracker.load_json_artifact(out["gate_run_id"], "gate/report.json")
    summary = gate.render_summary(report)
    assert "cp_calibrated=False" in summary and "0.55" in summary
    assert (
        "excluded from the labels: 3 of 111 rows, repeats included "
        "(original_excluded 1, wrong_model 2)." in summary
    )
    # AI labels are named as such wherever the gate reports them
    assert AI_SOURCES in summary and "not agreement with people" in summary
    assert "uman alpha" not in summary
    data = world.tracker.client.get_run(out["gate_run_id"]).data
    assert data.tags["cxv.gate.label_source"] == AI_SOURCES
    assert data.params["calibration_label_source"] == AI_SOURCES


def test_human_labels_are_still_accepted(world: World) -> None:
    labels = {"kind": "human", "sources": {"a1": "human", "a2": "human"}, "meaning": None}
    _cal(world, _cal_doc(labels=labels), **{"cxv.calibrate.label_source": "human"})
    code, out = run(world)
    assert code == 0, out
    report = world.tracker.load_json_artifact(out["gate_run_id"], "gate/report.json")
    summary = gate.render_summary(report)
    assert "Label source: human;" in summary and "not agreement with people" not in summary


def test_generation_state_and_items_must_name_the_same_eval(world: World) -> None:
    state_path = world.run_dir / "generate" / "state.json"
    state = json.loads(state_path.read_text())
    _write(state_path, {**state, "eval_sha256": "f" * 64})
    code, out = run(world)
    assert code == 3 and "different eval" in out["error"]


def test_precondition_missing_parent_refused(world: World) -> None:
    _set_state(world, parent_run_id=None)
    code, out = run(world)
    assert code == 3 and "parent_run_id" in out["error"]


def test_ifeval_unfinished_or_different_n(world: World) -> None:
    _ifeval(world.runs, CAND, 0.70, world.adapters["cand"])
    path = next((world.runs / "eval-ifeval" / CAND).rglob("result.json"))
    doc = json.loads(path.read_text())
    _write(path, {**doc, "status": "running"})
    code, out = run(world)
    assert code == 3 and check(out, "l1.ifeval")["pass"] is None
    _write(path, {**doc, "n": 100})
    code, out = run(world)
    assert code == 3 and "n differs" in out["error"]


def test_tool_validity_records_n_tool(world: World) -> None:
    _, out = run(world)
    assert check(out, "l1.tool_call_validity")["evidence"]["n_tool"] == 100


def test_refused_decision_is_logged_with_reasons(world: World) -> None:
    for p in (world.runs / "eval-ifeval" / CAND).rglob("result.json"):
        p.unlink()
    code, out = run(world)
    assert code == 3
    (gate_run,) = gate_runs(world)
    assert gate_run.data.tags["cxv.gate.status"] == "refused"
    assert "l1.ifeval" in gate_run.data.tags["cxv.gate.reasons"]
    assert gate_run.data.tags["cxv.gate.pass"] == "false"
    assert out["gate_run_id"] == gate_run.info.run_id


def test_gate_run_is_failed_when_logging_breaks(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("log failed")

    monkeypatch.setattr(world.tracker, "log_dict", boom)
    with pytest.raises(RuntimeError):
        run(world)
    (gate_run,) = gate_runs(world)
    assert gate_run.info.status == "FAILED"
