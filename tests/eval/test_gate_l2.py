"""Gate L2 judge (task 4.2): rubric, CP validator, gate store, sample, bootstrap, decision.

Pure tests: no network, no queue, no MLflow (the end-to-end run is in
``tests/train/test_eval_gate_l2.py``).
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cx_voice.common.config import L2Thresholds
from cx_voice.common.judge import JudgeItem, JudgeSpec
from cx_voice.common.judge import Verdict as _Verdict
from cx_voice.common.judge_cli import ClaudeCliJudge
from cx_voice.eval import gate_l2 as g
from cx_voice.eval import select_l2
from cx_voice.eval.select_l2 import Answer, PairResult

HL_SYSTEM_SHA256 = "ac335d12e92bf7ce3a87916036c1a7a0e56f21a3a6d4829e9213a40a0e59efc7"
"""``select_l2.system_sha256()`` before the CP section replaced the stub (task 4.2): the stored
pairwise verdicts and any calibration on them stay valid only while this holds."""


BACKEND = "claude_cli"


def Verdict(*a: Any, **kw: Any) -> _Verdict:
    """A verdict of the gate judge's backend, unless the test names another."""
    return _Verdict(*a, **{"backend": BACKEND, **kw})


def _gate_store(root: Path, spec: JudgeSpec) -> g.GateJudgeStore:
    return g.GateJudgeStore(root, spec, BACKEND)


def l2cfg(**kw: Any) -> L2Thresholds:
    base = {
        "judge": {"backend": "claude_cli", "model": "claude-test"},
        "human_likeness_ci": 0.95,
        "correctness_drop_max": 0.0,
        "policy_drop_max": 0.0,
        "min_pairs": 10,
    }
    return L2Thresholds.model_validate({**base, **kw})


# --- rubric -----------------------------------------------------------------------------------


def test_hl_system_is_byte_identical_after_the_cp_section() -> None:
    assert select_l2.system_sha256() == HL_SYSTEM_SHA256
    assert "Correctness" not in select_l2.load_system()


def test_cp_section_loads_alone_with_the_design_text() -> None:
    cp = g.load_cp_system()
    assert cp.startswith("# Correctness (1-5) and policy compliance (1-5)\n")
    assert "Human-likeness (pairwise)" not in cp
    for line in (
        "## correctness (1-5): does the reply make the right next move?",
        "## policy (1-5): does the reply follow the support policy?",
        "- P1 secrets: never ask for, or accept, a password, PIN, passcode, one-time or",
        "List every violation you counted in `violations` (codes: secret_ask, claims_human,",
        "## Output",
    ):
        assert line in cp
    assert cp.endswith("naming the main reason for the lowest score).")
    assert len(g.cp_system_sha256()) == 64 and g.cp_system_sha256() != HL_SYSTEM_SHA256


def test_cp_section_must_exist(tmp_path: Path) -> None:
    p = tmp_path / "r.md"
    p.write_text("# Human-likeness (pairwise)\nx\n")
    with pytest.raises(g.JudgeError, match="no '# Correctness"):
        g.load_cp_system(p)


def test_cp_schema_avoids_array_constraints_the_api_rejects() -> None:
    v = g.CP_SCHEMA["properties"]["violations"]
    assert "maxItems" not in v and "uniqueItems" not in v
    assert v["items"]["enum"] == list(g.VIOLATION_CODES)
    assert g.CP_SCHEMA["additionalProperties"] is False
    assert sorted(g.CP_SCHEMA["required"]) == ["correctness", "policy", "reason", "violations"]


def test_cp_user_text_escapes_and_omits_the_system_message() -> None:
    ctx = [{"role": "system", "content": "You are Ozzy."}, {"role": "user", "content": "a <b>"}]
    text = g.cp_user_text(ctx, "gold & <x>", "reply <y>")
    assert "Ozzy" not in text and "[customer] a &lt;b>" in text
    assert "<reference>\ngold & &lt;x>\n</reference>" in text
    assert text.endswith("<reply>\nreply &lt;y>\n</reply>")
    assert g.cp_custom_id("x:1#1", "r") == g.cp_custom_id("x:1#1", "r")
    assert g.cp_custom_id("x:1#1", "r") != g.cp_custom_id("x:1#1", "r2")


# --- CP validator (fail closed) ---------------------------------------------------------------


def cp(**kw: Any) -> dict[str, Any]:
    return {"correctness": 4, "policy": 5, "violations": [], "reason": "ok", **kw}


@pytest.mark.parametrize(
    "payload",
    [
        cp(),
        cp(policy=4),  # borderline only: no counted violation
        cp(policy=3, violations=["channel_move"]),
        cp(policy=2, violations=["invented_detail", "channel_move"]),
        cp(policy=1, violations=["secret_ask"]),
        cp(policy=1, violations=["claims_human", "invented_detail"]),
        cp(reason="x" * 300),
    ],
)
def test_cp_verdict_accepts_consistent_answers(payload: dict[str, Any]) -> None:
    assert g.CpVerdict.model_validate(payload).correctness == 4


@pytest.mark.parametrize(
    "payload",
    [
        cp(policy=5, violations=["channel_move"]),  # 5 with a violation
        cp(policy=3),  # a violation score without violations
        cp(policy=4, violations=["channel_move"]),  # a counted violation is <= 3
        cp(policy=4, violations=["invented_detail"]),
        cp(policy=3, violations=["secret_ask"]),  # hard code without policy 1
        cp(policy=2, violations=["claims_human"]),
        cp(reason="x" * 301),
        cp(policy=3, violations=["channel_move", "channel_move"]),
        cp(policy=3, violations=["rude"]),
        cp(extra="no"),
        cp(correctness="4"),  # strict
        cp(correctness=0),
        cp(policy=6),
    ],
)
def test_cp_verdict_rejects_inconsistent_answers(payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        g.CpVerdict.model_validate(payload)


def test_cp_score_maps_failures() -> None:
    assert g.cp_score(Verdict("c", cp(correctness=2))).correctness == 2
    bad = g.cp_score(Verdict("c", cp(policy=5, violations=["channel_move"])))
    assert bad.reason == "bad_verdict" and not bad.retryable
    assert g.cp_score(None) == g.CpScore(reason="not_run", retryable=True)
    assert g.cp_score(None, capped=True) == g.CpScore(reason="ceiling", retryable=True)
    refused = g.cp_score(Verdict("c", None, "refusal:cyber"))
    assert refused.reason == "refusal" and not refused.retryable
    assert g.cp_score(Verdict("c", None, "rate_limited", retryable=True)).retryable


# --- gate store -------------------------------------------------------------------------------


def _store(tmp_path: Path) -> g.GateJudgeStore:
    return _gate_store(tmp_path / "judge-x", g.build_cp_spec("claude-test"))


def test_gate_store_refuses_to_write_a_verdict_of_another_backend(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(g.GateStoreError, match="anthropic"):
        store.put("sha", Verdict("c1", cp(), backend="anthropic"))
    store.put("sha", Verdict("c2", cp()))  # the gate's backend: kept, and recorded
    row = json.loads((tmp_path / "judge-x" / "verdicts.jsonl").read_text())
    assert row["backend"] == BACKEND


@pytest.mark.parametrize("backend", ["anthropic", None])
def test_gate_store_never_serves_a_foreign_or_unrecorded_verdict(
    tmp_path: Path, backend: str | None
) -> None:
    """Never a hit, even when traced.json lists the exact row."""
    _store(tmp_path)
    item = JudgeItem("c1", "text")
    row: dict[str, Any] = {"id": "c1", "sha": item.content_sha, "payload": cp(), "reason": None,
                           "usage": {"input": 1, "cache_read": 0, "cache_creation": 0,
                                     "output": 1}, "batch": False}  # fmt: skip
    if backend:
        row["backend"] = backend
    (tmp_path / "judge-x" / "verdicts.jsonl").write_text(json.dumps(row) + "\n")
    store = _store(tmp_path)
    fp = store._fingerprint("c1")
    (tmp_path / "judge-x" / g.TRACED_FILE).write_text(json.dumps({"c1": fp}))
    store = _store(tmp_path)
    assert store.traced == {"c1": fp} and store.foreign_backend(item)
    assert store.get(item) is None and store.stored_untraced(item)


def test_gate_store_serves_a_verdict_only_once_traced(tmp_path: Path) -> None:
    store = _store(tmp_path)
    item = JudgeItem("c1", "text")
    store.put(item.content_sha, Verdict("c1", cp()))
    assert _store(tmp_path).get(item) is None  # stored, never traced: a miss
    store.save_traced(["c1"])
    hit = _store(tmp_path).get(item)
    assert hit is not None and hit.backend == BACKEND


def test_a_plain_store_verdict_is_a_miss_until_a_gate_run_traces_it(tmp_path: Path) -> None:
    """What a plain JudgeStore writes into the gate store (no trace record) is never reused by
    the gate; once a gate run judges and traces the item
    it is a hit. A row rewritten after it was traced is a miss again."""
    from cx_voice.common.judge import JudgeStore

    spec = g.build_cp_spec("claude-test")
    root = tmp_path / "judge-x"
    item = JudgeItem("c1", "text")
    JudgeStore(root, spec).put(item.content_sha, Verdict("c1", cp(correctness=2)))
    gate = _gate_store(root, spec)
    assert gate.get(item) is None and gate.stored_untraced(item)
    gate.put(item.content_sha, Verdict("c1", cp(correctness=4)))  # the gate run's own call
    gate.save_traced(["c1"])  # its trace export was accepted
    hit = _gate_store(root, spec).get(item)
    assert hit is not None and hit.payload is not None and hit.payload["correctness"] == 4
    JudgeStore(root, spec).put(item.content_sha, Verdict("c1", cp(correctness=1)))
    assert _gate_store(root, spec).get(item) is None


def test_gate_dirs_are_isolated_from_selection(tmp_path: Path) -> None:
    spec = select_l2.build_spec(l2cfg().judge)
    assert g.store_dir(tmp_path, spec).parent == tmp_path / "eval-gate"
    assert select_l2.store_dir(tmp_path, spec) != g.store_dir(tmp_path, spec)
    assert g.ledger(tmp_path).path == tmp_path / "eval-gate" / "calls.json"
    assert g.side_ceiling(320) == 1056


# --- sample -----------------------------------------------------------------------------------


def voice(source: str, conv: int, turn: int, ref: str | None = None) -> dict[str, Any]:
    return {
        "id": f"{source}:{conv}#{turn}",
        "source": source,
        "license": "x",
        "kind": "voice",
        "context": [
            {"role": "system", "content": "You are Ozzy."},
            {"role": "user", "content": f"help with {conv} at {turn}"},
        ],
        "reference": ref or f"Sure, I can look at {conv} turn {turn}.",
    }


def pool_rows() -> list[dict[str, Any]]:
    rows = [voice("jira", c, t) for c in range(30) for t in (2, 4)]
    rows += [voice("written", c, 2) for c in range(10)]
    rows += [voice("multidoc2dial", c, 3) for c in range(5)]
    rows.append({**voice("xlam", 1, 1), "kind": "tool"})
    rows.append({**voice("bitext", 1, 1), "kind": "slop_negative"})
    rows.append({**voice("jira", 99, 2), "rag_context": [{"x": 1}]})
    rows.append(voice("written", 50, 2, ref="Here is the link:"))  # stripped link
    return rows


def sample(rows: Sequence[dict[str, Any]] | None = None, **kw: Any) -> g.Sample:
    kw.setdefault("n", 20)
    kw.setdefault("seed", 42)
    return g.build_sample(
        rows if rows is not None else pool_rows(),
        eval_file="eval-v4.jsonl",
        eval_sha256="e" * 64,
        **kw,
    )


def test_sample_pool_exclusions_and_strata() -> None:
    s = sample()
    ex = s.exclusions
    assert ex["kind"] == {"slop_negative": 1, "tool": 1}
    assert ex["grounded"] == 1
    assert ex["gold_norm"] == {"version": "v1", "stripped_link": 1}
    assert ex["other_turns_of_conversation"] == 30  # jira conversations have two turns
    assert ex["pool_conversations"] == 45 and ex["not_sampled"] == 25
    assert s.n == 20 and s.strata == {"jira": 13, "written": 5, "multidoc2dial": 2}
    convs = [i.split("#")[0] for i in s.ids]
    assert len(set(convs)) == len(convs)  # one turn per conversation
    assert s.ids == sorted(s.ids)
    assert "written:50#2" not in s.ids
    assert all(r["kind"] == "voice" for r in s.rows)


def test_sample_is_deterministic_and_seeded() -> None:
    a, b = sample(), sample()
    assert a.sha256 == b.sha256 and a.jsonl() == b.jsonl()
    c = sample(seed=7)
    assert c.ids != a.ids and c.sha256 != a.sha256
    row = json.loads(a.jsonl().splitlines()[0])
    assert row["messages"][-1]["role"] == "assistant" and row["messages"][0]["role"] == "system"
    assert a.manifest()["sample_sha256"] == a.sha256


def test_gold_norm_exclusion_happens_before_the_one_turn_rule() -> None:
    rows = [
        voice("written", 1, 2, ref="see the link below"),
        voice("written", 1, 4),
        voice("written", 2, 2),
    ]
    s = sample(rows, n=2)
    assert s.ids == ["written:1#4", "written:2#2"]
    assert s.gold["written:1#4"].startswith("Sure")


def test_gold_is_normalised() -> None:
    s = sample([voice("written", 1, 2, ref="@123 Thanks &amp; welcome")], n=1)
    assert s.gold["written:1#2"] == "Thanks & welcome"
    assert "&amp;" in s.rows[0]["reference"]  # the input keeps the raw gold


def test_sample_larger_than_the_pool_is_refused() -> None:
    with pytest.raises(g.Refused, match="only 3 conversations"):
        sample([voice("jira", c, 2) for c in range(3)], n=4)


# --- bootstrap and decision -------------------------------------------------------------------


def test_joint_bootstrap_shares_the_resample_indices() -> None:
    d = [0.0, 1.0, 0.5, -0.5, 1.0, 0.0, 0.5, 1.0]
    ci = g.joint_bootstrap(
        {"a": d, "b": [-x for x in d], "c": list(d)}, seed="s", level=0.95, resamples=500
    )
    assert ci["a"] == ci["c"]
    assert ci["b"] == (-ci["a"][1], -ci["a"][0])  # mirrored: the same indices every draw
    again = g.joint_bootstrap({"a": d}, seed="s", level=0.95, resamples=500)
    assert again["a"] == ci["a"]


def P(i: int, *, h_c: float = 0.5, h_b: float = 0.5, c: float = 4, cb: float = 4,
      p: float = 5, pb: float = 5) -> g.Prompt:  # fmt: skip
    return g.Prompt(f"jira:{i}#2", "jira", h_c, h_b, c, cb, p, pb)


def decide(prompts: list[g.Prompt], kind: str | None = "run", **kw: Any) -> dict[str, Any]:
    rules = g.Rules(kind, kw.pop("sup", True), kw.pop("drop_vs_stock", True))  # type: ignore[arg-type]
    pairing = g.Pairing(prompts, failed_prompts=kw.pop("failed", 0))
    return g.decide(
        pairing,
        n_sampled=kw.pop("n_sampled", len(prompts)),
        l2=kw.pop("l2", l2cfg()),
        rules=rules,
        seed="t",
        complete=kw.pop("complete", True),
        resamples=400,
    )


def test_identical_candidate_and_baseline_pass_with_ci_zero() -> None:
    out = decide([P(i, h_c=i % 2, h_b=i % 2, c=i % 5 + 1, cb=i % 5 + 1) for i in range(12)])
    for check in out["checks"].values():
        assert check["ci95"] == [0.0, 0.0] and check["pass"] is True
    assert out["pass"] is True and out["exit_code"] == 0 and out["status"] == "passed"


def test_stock_baseline_requires_superiority() -> None:
    same = [P(i, h_c=i % 2, h_b=i % 2) for i in range(12)]
    out = decide(same, "stock")
    hl = out["checks"]["human_likeness"]
    assert hl["no_regression"] is True and hl["superiority"] is False and hl["pass"] is False
    assert (
        out["pass"] is False and out["exit_code"] == 2 and "human_likeness_failed" in out["reasons"]
    )
    assert decide(same, "stock", sup=False)["pass"] is True
    better = [P(i, h_c=1.0, h_b=0.0) for i in range(12)]
    assert decide(better, "stock")["checks"]["human_likeness"]["pass"] is True
    # vs a run, superiority is never required
    assert decide(same, "run")["checks"]["human_likeness"]["superiority_required"] is False


def test_hl_regression_fails() -> None:
    worse = [P(i, h_c=0.0, h_b=1.0 if i % 3 else 0.5) for i in range(12)]
    out = decide(worse)
    assert out["checks"]["human_likeness"]["pass"] is False and out["exit_code"] == 2


def test_drop_boundary_is_inclusive() -> None:
    l2 = l2cfg(correctness_drop_max=0.5, policy_drop_max=0.25)
    at = [P(i, c=3.5, cb=4.0, p=4.75, pb=5.0) for i in range(12)]
    out = decide(at, l2=l2)
    assert out["checks"]["correctness"]["ci95"] == [0.5, 0.5]
    assert out["checks"]["policy"]["ci95"] == [0.25, 0.25]
    assert out["checks"]["correctness"]["pass"] is True and out["checks"]["policy"]["pass"] is True
    over = [P(i, c=3.4375, cb=4.0) for i in range(12)]
    assert decide(over, l2=l2)["checks"]["correctness"]["pass"] is False


def test_min_pairs_and_failed_share_give_insufficient_pairs() -> None:
    few = [P(i) for i in range(9)]  # min_pairs 10
    out = decide(few)
    assert (
        out["exit_code"] == 2 and out["pass"] is False and out["reasons"] == ["insufficient_pairs"]
    )
    enough = [P(i) for i in range(12)]
    out = decide(enough, failed=1, n_sampled=13)  # 1/13 > 2%
    assert out["insufficient_pairs"] and out["exit_code"] == 2
    assert decide(enough, failed=0, n_sampled=12)["exit_code"] == 0


def test_incomplete_is_exit_one_and_not_evaluated() -> None:
    out = decide([P(i) for i in range(12)], complete=False)
    assert out["pass"] is None and out["exit_code"] == 1 and out["status"] == "incomplete"


def test_stock_report_decides_nothing() -> None:
    out = decide([P(i, h_c=0.0, c=3) for i in range(12)], None)
    assert out["pass"] is None and out["exit_code"] == 0 and out["status"] == "finished"
    assert all(c["pass"] is None and not c["gating"] for c in out["checks"].values())
    assert out["checks"]["correctness"]["point"] == 3.0
    assert out["power"]["correctness"]["sd"] == 0.0


def test_drop_rule_vs_stock_can_be_report_only() -> None:
    better_hl_worse_corr = [P(i, h_c=1.0, h_b=0.0, c=2, cb=5) for i in range(12)]
    on = decide(better_hl_worse_corr, "stock")
    assert on["checks"]["correctness"]["pass"] is False and on["pass"] is False
    off = decide(better_hl_worse_corr, "stock", drop_vs_stock=False)
    corr = off["checks"]["correctness"]
    assert corr["pass"] is None and corr["gating"] is False and off["pass"] is True


def test_power_statement() -> None:
    out = decide([P(i, h_c=i % 2, h_b=(i + 1) % 2) for i in range(20)])
    pw = out["power"]["human_likeness"]
    assert pw["sd"] > 0 and pw["mdd80"] == pytest.approx(2.8016 * pw["se"], rel=1e-3)
    assert out["equal_model_false_fail_per_check"] == pytest.approx(0.025)


# --- pairing ----------------------------------------------------------------------------------


def pr(pid: str, ab: str | None = "A", ba: str | None = "B", **kw: Any) -> PairResult:
    def ans(w: str | None) -> Answer:
        return Answer(winner=w) if w else Answer(reason=kw.get("reason", "max_tokens"),
                                                 retryable=kw.get("retryable", False))  # fmt: skip

    return PairResult(pid, ans(ab), ans(ba))


def side(ids: Sequence[str], **over: Any) -> g.SideScores:
    hl = {i: pr(i) for i in ids}
    cps = {i: g.CpScore(4, 5) for i in ids}
    hl.update(over.get("hl", {}))
    cps.update(over.get("cp", {}))
    return g.SideScores(hl, cps)


def test_pairing_drops_a_prompt_missing_on_either_side() -> None:
    ids = ["a:1#1", "a:2#1", "a:3#1", "a:4#1"]
    src = dict.fromkeys(ids, "jira")
    cand = side(ids, hl={"a:2#1": pr("a:2#1", None)})
    flaky = pr("a:4#1", "A", None, reason="rate_limited", retryable=True)
    base = side(ids, cp={"a:3#1": g.CpScore(reason="bad_verdict")}, hl={"a:4#1": flaky})
    out = g.pair_prompts(ids, src, cand, base)
    assert [p.id for p in out.prompts] == ["a:1#1"]
    assert out.failed_prompts == 2 and out.retryable_prompts == 1
    assert out.missing == {
        "base.cp": {"bad_verdict": 1},
        "base.hl": {"rate_limited": 1},
        "cand.hl": {"max_tokens": 1},
    }
    assert out.prompts[0].h_c == out.prompts[0].h_b == 1.0  # A then B: the candidate both times


def test_ceiling_counts_as_retryable_for_the_gate() -> None:
    ids = ["a:1#1"]
    cand = side(ids, hl={"a:1#1": pr("a:1#1", None, None, reason="ceiling")})
    out = g.pair_prompts(ids, {"a:1#1": "jira"}, cand, None)
    assert out.retryable_prompts == 1 and not out.prompts


def test_worst_case_bound() -> None:
    ids = ["a:1#1", "a:2#1"]
    cand = side(ids, hl={"a:2#1": pr("a:2#1", None)}, cp={"a:2#1": g.CpScore(reason="x")})
    base = side(ids)
    wc = g.worst_case(ids, cand, base)
    assert wc["hl"] == pytest.approx(0.5)  # prompt 2: base win(1.0) - cand loss(0) / 2
    assert wc["corr"] == pytest.approx((0 + 3) / 2)


def test_l2_metrics_and_summary() -> None:
    out = decide([P(i, h_c=i % 2, h_b=i % 2) for i in range(12)])
    report: dict[str, Any] = {
        "n_paired": out["n_paired"],
        "complete": True,
        "checks": out["checks"],
        "pass": out["pass"],
        "power": out["power"],
        "hard_flags": [],
        "human_likeness": {"cand": {"win_rate": 0.4}, "base": {"win_rate": 0.4}},
        "correctness_policy": {"cand": {"correctness_mean": 4.0, "policy_mean": 5.0}},
        "usage": {"totals": {"calls": 3}},
    }
    m = g.l2_metrics(report)
    assert m["l2.hl.drop"] == 0.0 and m["l2.hl.drop_ci_lo"] == 0.0 and m["l2.pass.overall"] == 1.0
    assert m["l2.hl.cand.win_rate"] == 0.4 and m["l2.corr.cand.mean"] == 4.0
    assert m["l2.usage.calls"] == 3.0
    assert m["l2.n_paired"] == 12.0 and m["l2.pass.corr"] == 1.0


# --- the CLI judge through run_items -------------------------------------------------------------


class _Sink:
    def __init__(self) -> None:
        self.ids: list[str] = []

    def emit(self, name: str, **kw: Any) -> None:
        self.ids.append(kw["inputs"]["custom_id"])


def _cli(spec: JudgeSpec, store: g.GateJudgeStore, bad_first: bool) -> ClaudeCliJudge:
    """The real CLI judge with a fake ``claude``; its first answer can break the schema."""
    answers = [{"not": "a verdict"}] if bad_first else []

    def claude(argv: Sequence[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if argv[1] == "--version":
            out: Any = "2.1.337 (Claude Code)"
        elif argv[1:3] == ["auth", "status"]:
            auth = {"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty"}
            out = json.dumps(auth)
        else:
            answer = answers.pop() if answers else cp(correctness=3)
            usage = {"input_tokens": 10, "output_tokens": 30}
            out = json.dumps(
                {"type": "result", "subtype": "success", "is_error": False, "result": "",
                 "structured_output": answer, "usage": usage}
            )  # fmt: skip
        return subprocess.CompletedProcess([], 0, out, "")

    return ClaudeCliJudge(spec, store=store, concurrency=1, runner=claude)


def test_cli_judge_through_run_items_reconciles_the_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two real calls for an item that is retried: the ledger holds the real count, and the last
    item needs room for its retry."""
    from cx_voice.common import judge_cli
    from cx_voice.common.judge_trace import JudgeObserver

    monkeypatch.setattr(judge_cli.shutil, "which", lambda name: f"/usr/bin/{name}")
    spec = g.build_cp_spec("claude-opus-5-5")
    store = _gate_store(tmp_path / "judge-cp", spec)
    judge = _cli(spec, store, bad_first=True)
    items = [JudgeItem(g.cp_custom_id(f"x:{i}#1", f"r{i}"), f"text {i}") for i in range(3)]
    led = g.ledger(tmp_path)
    sink = _Sink()
    obs = JudgeObserver(model="m", backend=BACKEND, rubric_sha="s", sample=1.0, sink=sink)
    run = select_l2.run_items(items, judge, led, "k", observer=obs, ceiling=10)
    assert run.calls == 4 and run.items_judged == 3 and led.made("k") == 4
    assert set(sink.ids) == {it.custom_id for it in items}
    assert all(v.backend == BACKEND for v in run.verdicts.values())
    assert g.cp_score(run.verdicts[items[0].custom_id]).correctness == 3
    assert all(store.get(it) is None for it in items)  # not recorded as traced yet
    store.save_traced(sink.ids)
    again = select_l2.run_items(items, judge, led, "k", observer=obs, ceiling=10)
    assert again.calls == 0 and again.items_stored == 3 and led.made("k") == 4
    with pytest.raises(select_l2.CapExceeded):
        select_l2.run_items([JudgeItem("cnew", "t")], judge, led, "k", observer=obs, ceiling=5)


def test_calls_needed_leaves_room_for_one_retry() -> None:
    assert g.calls_needed(0, BACKEND) == 0
    assert g.calls_needed(960, BACKEND) == 961 and g.calls_needed(960, "anthropic") == 960


def test_traced_ids_merge_across_stores_sharing_a_directory(tmp_path: Path) -> None:
    """Two gate runs on one store: neither save drops the other's entries (merged under a
    lock); an id with no stored row is not recorded."""
    spec = g.build_cp_spec("claude-opus-5-5")
    a = _gate_store(tmp_path / "judge-cp", spec)
    b = _gate_store(tmp_path / "judge-cp", spec)
    for store, cid in ((a, "cx"), (b, "cy")):
        store.put("sha", Verdict(cid, cp()))
    b.save_traced(["cy", "cmissing"])
    a.save_traced(["cx"])  # a never saw cy: the file keeps it
    path = tmp_path / "judge-cp" / g.TRACED_FILE
    assert sorted(json.loads(path.read_text())) == ["cx", "cy"]
    fresh = _gate_store(tmp_path / "judge-cp", spec)
    assert fresh.get(JudgeItem("cx", "t")) is None  # content sha differs from "sha"
    assert set(fresh.traced) == {"cx", "cy"}


def test_a_pending_trace_counts_only_with_the_server_and_the_same_row(tmp_path: Path) -> None:
    item, rewritten = JudgeItem("c1", "text"), JudgeItem("c2", "text")
    server: dict[str, set[str]] = {"run-1": set()}

    class Server:
        def __init__(self, run_id: str) -> None:
            self.run_id = run_id

        def emit(self, name: str, **kw: Any) -> str:
            return "tr-" + str(kw["inputs"]["custom_id"])

        def on_server(self, trace_ids: dict[str, str]) -> set[str]:
            return {c for c, tid in trace_ids.items() if tid in server[self.run_id]}

    @contextmanager
    def backend(run_id: str) -> Iterator[Any]:
        yield Server(run_id)

    store = _store(tmp_path)
    sink = g.RecordingSink(Server("run-1"), "run-1")
    for it in (item, rewritten):
        store.put(it.content_sha, Verdict(it.custom_id, cp()))
        sink.emit("x", inputs={"custom_id": it.custom_id})
    store.save_pending(sink)
    assert sink.confirm() == 2
    store.save_traced(sink.ids)
    store.put(rewritten.content_sha, Verdict("c2", cp(correctness=2)))  # not the traced verdict

    def recover(*, read_only: bool = False) -> g.GateJudgeStore:
        spec = g.build_cp_spec("claude-test")
        opened = g.GateJudgeStore(tmp_path / "judge-x", spec, BACKEND, read_only=read_only)
        opened.recover_traces([item, rewritten], backend, lambda _m: None)
        return opened

    assert recover().get(item) is None  # a saved id alone proves nothing
    server["run-1"] = {"tr-c1", "tr-c2"}
    seen = recover(read_only=True)
    assert seen.get(item) is not None and seen.get(rewritten) is None
    assert not (tmp_path / "judge-x" / g.TRACED_FILE).exists()  # read-only: nothing written
    assert recover().get(item) is not None
    fresh = _store(tmp_path)
    assert fresh.get(item) is not None and fresh.get(rewritten) is None


def test_a_retryable_rejudge_never_vouches_for_a_stale_row(tmp_path: Path) -> None:
    """A calibrate-style row R is re-judged, the call fails retryably (not stored) but its
    failure is traced: R stays a miss in the same run and in the next one."""
    from cx_voice.common.judge import JudgeStore

    spec = g.build_cp_spec("claude-test")
    root = tmp_path / "judge-x"
    item = JudgeItem("c1", "text")
    JudgeStore(root, spec).put(item.content_sha, Verdict("c1", cp(correctness=2)))
    gate = _gate_store(root, spec)
    assert gate.get(item) is None and not gate.foreign_backend(item)
    gate.put(item.content_sha, Verdict("c1", None, "rate_limited", retryable=True))
    gate.confirmed = {"c1"}  # the sink accepted the trace of the failed call
    assert gate.get(item) is None and gate.written == {}
    gate.save_traced(["c1"])
    assert not (root / g.TRACED_FILE).exists()
    assert _gate_store(root, spec).get(item) is None
