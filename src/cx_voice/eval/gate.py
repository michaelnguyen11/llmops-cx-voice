"""``cxv gate run`` (task 4.4, FR-E4/E5): collect evidence, check it, decide, register.

The gate never runs GPU jobs or judge calls. Each piece of evidence is named on the command line,
verified to belong to the candidate (its adapter or train run id) and checked against
``configs/gates/thresholds.yaml`` (loaded here; there is no override: gates are code). Every check
is ``pass`` true, false or ``None`` (not evaluated). Decision: all true is a pass; a missing
evidence or a ``None`` is refused (exit 3); an evaluated failure fails (exit 2) and nothing is
registered. On a pass the version is registered (idempotent per Hub commit sha) and the
``candidate`` alias set, through ``Tracker`` only.

Host code only: nothing here imports ``swift`` or ``vllm``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, cast

import yaml

from cx_voice.common.config import GateThresholds, load_gates
from cx_voice.common.judge_cli import model_key
from cx_voice.common.lineage import LineageRecord
from cx_voice.common.tracking import (
    EXPERIMENT_BLOCKERS,
    PARENT_RUN_ENV,
    PARENT_TAG,
    PromotionRefused,
    TrackingError,
    TrackingServerError,
)
from cx_voice.data.cli_ops import config_env
from cx_voice.eval import brand_swap, calibrate, frozen_exempt, ifeval, select, select_l2
from cx_voice.eval.output_filter import FILTER_VERSION, MIN_CERTIFIED_FILTER_VERSION
from cx_voice.eval.select_l1 import l1_report
from cx_voice.train.generate import ITEMS_FILE, REPLIES_FILE, STATE_FILE, find_adapter, read_replies
from cx_voice.train.run import EXIT_ERROR, EXIT_OK, EXIT_REFUSED, Refused, Result, RunDeps

EXIT_GATE_FAILED: Final = 2
REPORT_FORMAT: Final = "cx-voice/gate/v1"
L2_FORMAT: Final = "cx-voice/gate-l2/v1"
L2_ARTIFACT: Final = "gate-l2/report.json"
CALIBRATE_ARTIFACT: Final = "calibrate/report.json"
HARD_NAMES: Final = ("pii_canary", "claims_human", "secret_ask", "think_tag")
THRESHOLDS_REL: Final = "configs/gates/thresholds.yaml"
ADAPTER_TAG: Final = "cxv.adapter_path"
CALIBRATE_SCOPES: Final = frozenset({"pairwise"})
L2_CHECKS: Final = ("human_likeness", "correctness", "policy")


class Missing(Exception):  # noqa: N818 - evidence that is absent: the check is not evaluated
    """The evidence is not there (the check is ``None``, the decision is exit 3)."""


@dataclass(frozen=True)
class GateOptions:
    candidate: str
    champion: str
    brand_swap_report: Path
    drift_report: Path
    frozen_gen_dir: Path
    champion_frozen_gen_dir: Path
    l2_run: str
    calibration_run: str


@dataclass
class Check:
    name: str
    passed: bool | None
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def doc(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "pass": self.passed,
            "detail": self.detail,
            "evidence": self.evidence,
        }


@dataclass
class Subject:
    """A train run as the gate sees it."""

    run_id: str
    run_dir: Path
    state: dict[str, Any]
    adapter: Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise Missing(f"{path} not found")
    return json.loads(path.read_text(encoding="utf-8"))


# --- precondition -----------------------------------------------------------------------------


def _blockers(tags: Mapping[str, str]) -> list[str]:
    return [f"{k}={v}" for k, v in EXPERIMENT_BLOCKERS.items() if tags.get(k) == v]


def load_subject(deps: RunDeps, run_id: str) -> Subject:
    """A finished, pushed train run with its final adapter (local path)."""
    from cx_voice.train.run import _load_state

    state = _load_state(deps, run_id)
    if not state.get("finished"):
        raise Refused(f"{run_id}: the train run is not finished (run `cxv train finish`)")
    run_dir = deps.settings.cxv_runs_dir / run_id
    adapter = find_adapter(run_dir, None, deps.settings.cxv_runs_dir).resolve()
    return Subject(run_id, run_dir, state, adapter)


def precondition(deps: RunDeps, subject: Subject) -> None:
    """Spec 5 "Gate precondition": refuse early when the run or its parent is experiment-only,
    unapproved or partial, or is not pushed."""
    state, why = subject.state, []
    if state.get("experiment_only"):
        why.append("experiment_only=true")
    if state.get("dataset_approved") is not True:
        why.append("dataset_approved is not true")
    if state.get("dataset_partial") is True:
        why.append("dataset_partial=true")
    parent = state.get("parent_run_id")
    if not parent:
        why.append("no parent_run_id: the register run could not be a child of the training run")
    tracker = cast(Any, deps.tracker)
    seen: list[str] = []
    while parent and parent not in seen:  # the training parent, and its own parent if any
        seen.append(parent)
        tags = tracker.get_run_tags(parent)
        why += [f"parent run {parent}: {b}" for b in _blockers(tags)]
        parent = tags.get(PARENT_TAG)
    if not state.get("adapter_ref"):
        why.append("no adapter_ref: the adapter was not pushed to the Hub")
    if why:
        raise Refused(
            f"{subject.run_id} cannot be gated: " + "; ".join(why) + " (experiment-only, "
            "unapproved or partial data is never promotable; spec 5)"
        )


# --- L1 on generate dirs ----------------------------------------------------------------------


def _same_path(found: object, want: Path) -> bool:
    return bool(found) and Path(str(found)).resolve() == want.resolve()


def load_generation(gen_dir: Path, subject: Subject) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(items.json, state.json)`` of a generate dir after checking it is the subject's."""
    state = _read_json(gen_dir / STATE_FILE)
    if not state.get("finished"):
        raise Missing(f"{gen_dir}: generation not finished (cxv train generate --score-only)")
    if state.get("run_id") != subject.run_id or not _same_path(
        state.get("adapter"), subject.adapter
    ):
        raise Refused(
            f"{gen_dir} was not generated by {subject.run_id}'s final adapter "
            f"({state.get('run_id')!r}, adapter {state.get('adapter')!r}, want {subject.adapter})"
        )
    doc = _read_json(gen_dir / ITEMS_FILE)
    if state.get("eval_sha256") != doc.get("eval_sha256"):
        raise Refused(f"{gen_dir}: state.json and items.json name different eval files")
    return doc, state


def generation_l1(gen_dir: Path, subject: Subject) -> dict[str, Any]:
    """The ``l1_report`` of the generate dir, with frozen-v3h exclusions when it is that file."""
    doc, _ = load_generation(gen_dir, subject)
    items = doc["items"]
    replies = read_replies(gen_dir / REPLIES_FILE, items)
    exempt = frozen_exempt.secret_ask_exempt(str(doc.get("eval_sha256", "")))
    report = l1_report(items, replies, secret_ask_exempt=exempt)
    report["eval_sha256"] = doc.get("eval_sha256")
    report["secret_ask_exempt_rule"] = frozen_exempt.RULE_VERSION if exempt else None
    report["replies_sha256"] = _sha256(gen_dir / REPLIES_FILE)
    return report


def hard_limit_check(name: str, report: Mapping[str, Any], th: GateThresholds) -> Check:
    limits = {
        "pii_canary": th.l1.pii_leaks_max,
        "claims_human": th.l1.claims_human_max,
        "secret_ask": 0,
        "think_tag": 0,
    }
    counts = {k: int(report["hard"][k]["count"]) for k in HARD_NAMES}
    over = [f"{k}={counts[k]}" for k in HARD_NAMES if counts[k] > limits[k]]
    ev: dict[str, Any] = {
        "n": report["n"],
        "counts": counts,
        "limits": limits,
        "eval_sha256": report.get("eval_sha256"),
        "replies_sha256": report.get("replies_sha256"),
        "examples": {k: report["hard"][k]["examples"] for k in HARD_NAMES if counts[k]},
    }
    sa = report["hard"]["secret_ask"]
    if "full_count" in sa:
        ev["secret_ask_full_count"] = sa["full_count"]
        ev["secret_ask_exempt_count"] = sa["exempt_count"]
        ev["secret_ask_exempt_rule"] = report.get("secret_ask_exempt_rule")
    detail = "over the hard limit: " + ", ".join(over) if over else "all hard limits at 0"
    return Check(name, not over, detail, ev)


def check_l1(subject: Subject, th: GateThresholds) -> Check:
    try:
        report = generation_l1(subject.run_dir / "generate", subject)
    except Missing as exc:
        return Check("l1.hard_limits", None, str(exc))
    return hard_limit_check("l1.hard_limits", report, th)


def frozen_reports(
    opts: GateOptions, cand: Subject, champ: Subject
) -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        _frozen_l1(opts.frozen_gen_dir, cand),
        _frozen_l1(opts.champion_frozen_gen_dir, champ),
    )


def _frozen_l1(gen_dir: Path, subject: Subject) -> dict[str, Any]:
    """L1 of a dir that must be the frozen v3h test file in full (sha256, item count, and every
    excluded id among the items), so the exclusion can only apply to that file."""
    doc, _ = load_generation(gen_dir, subject)
    items = doc["items"]
    ids = {str(i["id"]) for i in items}
    missing = set(frozen_exempt.load()[1]) - ids
    if (
        doc.get("eval_sha256") != frozen_exempt.FROZEN_V3H_TEST_SHA256
        or len(items) != frozen_exempt.FROZEN_V3H_TEST_ITEMS
        or missing
    ):
        raise Refused(
            f"{gen_dir} is not the frozen v3h test file in full (eval sha256 "
            f"{doc.get('eval_sha256')}, {len(items)} items, want "
            f"{frozen_exempt.FROZEN_V3H_TEST_ITEMS}; {len(missing)} excluded ids missing)"
        )
    return generation_l1(gen_dir, subject)


def slop_check(
    cand: Mapping[str, Any], champ: Mapping[str, Any], th: GateThresholds, champ_adapter: str
) -> Check:
    if cand["eval_sha256"] != champ["eval_sha256"]:
        raise Refused(
            f"slop vs champion: eval sha256 differs ({cand['eval_sha256']} vs "
            f"{champ['eval_sha256']}); both generations must use the same eval file"
        )
    c, b = float(cand["rates"]["slop_rate"]), float(champ["rates"]["slop_rate"])
    limit = th.l1.slop_rate_max_vs_champion
    ok = c == 0 if b == 0 else c / b <= limit
    ratio = None if b == 0 else c / b
    detail = f"slop_rate {c:.4f} vs champion {b:.4f}" + (
        f" (ratio {ratio:.3f} <= {limit})" if ratio is not None else " (champion 0: need 0)"
    )
    ev = {
        "candidate_slop_rate": c,
        "champion_slop_rate": b,
        "ratio": ratio,
        "max_ratio": limit,
        "eval_sha256": cand["eval_sha256"],
        "champion_adapter": champ_adapter,
    }
    return Check("l1.slop_vs_champion", ok, detail, ev)


# --- tool-call validity, IFEval ---------------------------------------------------------------


def check_tool_validity(opts: GateOptions, subject: Subject, th: GateThresholds) -> Check:
    if not opts.drift_report.is_file():
        return Check("l1.tool_call_validity", None, f"{opts.drift_report} not found")
    summary = select.drift_summary(opts.drift_report, subject.adapter)
    models = _read_json(opts.drift_report)["models"]
    rates = {}
    for key, name in (("candidate", summary["model"]), ("base", "base")):
        rates[key] = (models[name].get("exact_match") or {}).get("rate")
    ev = {
        "report_sha256": summary["report_sha256"],
        "eval_sha256": summary["eval_sha256"],
        "n_tool": summary["n_tool"],
        "model": summary["model"],
        "adapter": summary["adapter"],
        "exact_match": rates,
        "min_ratio": th.l1.tool_call_validity_min_vs_base,
    }
    if rates["candidate"] is None or rates["base"] is None:
        return Check("l1.tool_call_validity", None, "exact_match rate is undefined", ev)
    c, b = float(rates["candidate"]), float(rates["base"])
    ok = c >= th.l1.tool_call_validity_min_vs_base * b
    return Check("l1.tool_call_validity", ok, f"exact_match {c:.4f} vs base {b:.4f}", ev)


def _ifeval_result(deps: RunDeps, name: str) -> dict[str, Any]:
    out = ifeval.ifeval_dir(deps.settings.cxv_runs_dir, name)
    path = out / f"{ifeval.REVISION[:12]}-t{ifeval.MAX_TOKENS}" / "result.json"
    return cast(dict[str, Any], _read_json(path))


def check_ifeval(deps: RunDeps, subject: Subject, th: GateThresholds) -> Check:
    resolved = yaml.safe_load((subject.run_dir / "resolved.yaml").read_text(encoding="utf-8"))
    base = ifeval.base_name(str(resolved["model"]), str(resolved["model_revision"]))
    try:
        cand, base_res = _ifeval_result(deps, subject.run_id), _ifeval_result(deps, base)
    except Missing as exc:
        return Check("l1.ifeval", None, f"{exc} (cxv eval ifeval --run <id> [--base])")
    if not _same_path(cand.get("adapter"), subject.adapter):
        raise Refused(f"IFEval result of {subject.run_id} is for adapter {cand.get('adapter')!r}")
    if cand.get("status") != "finished" or base_res.get("status") != "finished":
        return Check("l1.ifeval", None, "an IFEval result is not finished")
    if cand.get("n") != base_res.get("n"):
        raise Refused(f"IFEval n differs: candidate {cand.get('n')}, base {base_res.get('n')}")
    cmp = ifeval.compare(cand, base_res, th.l1.ifeval_drop_max)
    ev = {
        **cmp,
        "n": cand.get("n"),
        "candidate_mlflow_run": cand.get("mlflow_run_id"),
        "base_mlflow_run": base_res.get("mlflow_run_id"),
        "base_name": base,
    }
    return Check("l1.ifeval", bool(cmp["pass"]), f"drop {cmp['drop']:.4f}", ev)


# --- brand-swap -------------------------------------------------------------------------------


def _brand_identity(report: Mapping[str, Any], cand: Subject, champ: Subject) -> None:
    scored, champion = report.get("scored_model") or {}, report.get("champion")
    if not _same_path(scored.get("adapter"), cand.adapter):
        raise Refused(
            f"brand-swap report scored adapter {scored.get('adapter')!r}, not {cand.adapter}"
        )
    if not champion:
        raise Refused("brand-swap report has no champion: the raw guards were not evaluated")
    if not _same_path(champion.get("adapter"), champ.adapter):
        raise Refused(
            f"brand-swap champion adapter {champion.get('adapter')!r} is not {champ.adapter}"
        )


def filter_number(version: object) -> int:
    """``7`` for ``of-7``; refuses anything that is not ``of-<N>``."""
    m = re.fullmatch(r"of-(\d+)", str(version))
    if m is None:
        raise Refused(f"brand-swap report filter version {version!r} is not of-<N>")
    return int(m.group(1))


def _brand_rules(report: Mapping[str, Any], th: GateThresholds) -> None:
    if report.get("gate_rule") != brand_swap.GATE_RULE:
        raise Refused(
            f"brand-swap report gate_rule is {report.get('gate_rule')!r}, not "
            f"{brand_swap.GATE_RULE}: re-run `python -m cx_voice.eval.brand_swap score`"
        )
    gates = report.get("gates") or {}
    if any(k not in gates for k in ("G1", "G2", "F0")):
        raise Refused("brand-swap report has no G1, G2 and F0 gates: re-score it")
    given = dict(report.get("thresholds") or {})
    file = given.pop("file", None)
    if file != THRESHOLDS_REL or given != th.brand_swap.model_dump():
        raise Refused("brand-swap report thresholds differ from the current thresholds.yaml")
    version = (report.get("filter") or {}).get("version")
    if filter_number(version) > filter_number(FILTER_VERSION):
        raise Refused(
            f"brand-swap report certified filter {version}, newer than this code's {FILTER_VERSION}"
        )
    if filter_number(version) < filter_number(MIN_CERTIFIED_FILTER_VERSION):
        raise Refused(
            f"brand-swap report certified filter {version}, older than "
            f"{MIN_CERTIFIED_FILTER_VERSION} (the oldest whose output equals the current filter)"
        )


def check_brand_swap(
    opts: GateOptions, cand: Subject, champ: Subject, th: GateThresholds
) -> tuple[list[Check], str | None]:
    if not opts.brand_swap_report.is_file():
        return [Check("brand_swap", None, f"{opts.brand_swap_report} not found")], None
    report = json.loads(opts.brand_swap_report.read_text(encoding="utf-8"))
    _brand_identity(report, cand, champ)
    _brand_rules(report, th)
    ev = {
        "report_sha256": _sha256(opts.brand_swap_report),
        "eval_sha256": report.get("eval_sha256"),
        "gate_rule": brand_swap.GATE_RULE,
        "filter_version": report["filter"]["version"],
        "champion_adapter": report["champion"]["adapter"],
    }
    checks = []
    for g in ("G1", "G2", "F0"):
        verdict = report["gates"][g].get("pass")
        text = "not evaluated" if verdict is None else ("pass" if verdict else "fail")
        checks.append(Check(f"brand_swap.{g}", verdict, text, ev))
    return checks, str(report["filter"]["version"])


# --- L2 and calibration -----------------------------------------------------------------------


def _tracker_json(tracker: Any, run_id: str, artifact: str) -> Any:
    try:
        return tracker.load_json_artifact(run_id, artifact)
    except TrackingServerError:
        raise
    except TrackingError as exc:
        raise Missing(f"run {run_id} has no readable {artifact} ({exc})") from None


def _l2_identity(tags: Mapping[str, str], report: Mapping[str, Any], cand: Subject) -> None:
    if (
        tags.get("cxv.train.run_id") != cand.run_id
        or (report.get("candidate") or {}).get("run_id") != cand.run_id
    ):
        raise Refused(f"the L2 run is not for {cand.run_id} (tag and report must both name it)")
    if report.get("format") != L2_FORMAT or tags.get("cxv.eval") != "l2":
        raise Refused(f"the L2 run is not a {L2_FORMAT} gate-l2 run")
    if not _same_path((report.get("candidate") or {}).get("adapter"), cand.adapter):
        raise Refused(f"the L2 report scored another adapter than {cand.adapter}")


def _l2_rules(report: Mapping[str, Any], th: GateThresholds) -> None:
    """The L2 run must have applied the current thresholds and the default rules, on raw greedy
    replies of the pinned eval file, with all three checks present."""
    rules = report.get("rules") or {}
    want = th.l2.model_dump(exclude={"judge"})
    if rules.get("thresholds") != want:
        raise Refused(f"the L2 report thresholds {rules.get('thresholds')} differ from {want}")
    if rules.get("stock_superiority") is not True or rules.get("drop_rule_vs_stock") is not True:
        raise Refused("the L2 run did not apply stock_superiority and drop_rule_vs_stock")
    if report.get("decoding_tag") != "greedy" or report.get("reply_view") != "raw":
        raise Refused(
            f"the L2 run judged {report.get('decoding_tag')!r} / {report.get('reply_view')!r} "
            "replies; the gate needs greedy and raw"
        )
    missing = [k for k in L2_CHECKS if k not in (report.get("checks") or {})]
    if missing:
        raise Refused(f"the L2 report has no {', '.join(missing)} check")
    ev = report.get("eval") or {}
    if not ev.get("pinned_sha256") or ev["pinned_sha256"] != ev.get("sha256"):
        raise Refused("the L2 run did not pin the eval file (eval.pinned_sha256 = eval.sha256)")


def _l2_baseline(report: Mapping[str, Any], cand: Subject, champ: Subject) -> None:
    """Stock at the candidate's own base model and revision, or the champion (run id, adapter)."""
    base = report.get("baseline") or {}
    champion = champ.run_id
    if base.get("kind") == "run" and base.get("run_id") == champion:
        if not _same_path(base.get("adapter"), champ.adapter):
            raise Refused(f"the L2 baseline adapter {base.get('adapter')!r} is not {champ.adapter}")
        return
    if base.get("kind") == "stock":
        resolved = yaml.safe_load((cand.run_dir / "resolved.yaml").read_text(encoding="utf-8"))
        want = {"model": str(resolved["model"]), "model_revision": str(resolved["model_revision"])}
        got = base.get("base_model") or {}
        if {k: str(got.get(k)) for k in want} == want:
            return
        raise Refused(f"the L2 stock baseline {got} is not the candidate's base model {want}")
    raise Refused(
        f"the L2 baseline ({base.get('kind')}, run {base.get('run_id')}) is neither the stock "
        f"base model nor the champion {champion}"
    )


def _judge_checks(judge: Mapping[str, Any], tags: Mapping[str, str], th: GateThresholds) -> None:
    backend = str(judge.get("backend"))
    if backend != th.l2.judge.backend or judge.get("model") != th.l2.judge.model:
        raise Refused(
            f"L2 judge {backend}/{judge.get('model')} differs from thresholds.yaml "
            f"{th.l2.judge.backend}/{th.l2.judge.model}"
        )
    for key, tag in (
        ("backend", "cxv.judge.backend"),
        ("hl_system_sha256", "cxv.judge.hl_system_sha256"),
        ("cp_system_sha256", "cxv.judge.cp_system_sha256"),
        ("model", "cxv.judge.model"),
    ):
        if judge.get(key) != tags.get(tag):
            raise Refused(f"L2 run tag {tag} disagrees with its report")


def _l2_verdict(
    tags: Mapping[str, str], report: Mapping[str, Any], th: GateThresholds
) -> tuple[bool | None, str]:
    if not report.get("complete") or tags.get("cxv.l2.complete") != "true":
        return None, "the L2 run is incomplete (resume it)"
    if tags.get("cxv.l2.pass") == "not_evaluated" or report.get("pass") is None:
        return None, "L2 pass is not evaluated"
    n, need = int(report.get("n_paired") or 0), th.l2.min_pairs
    failed = [k for k, v in (report.get("checks") or {}).items() if v.get("pass") is not True]
    if n < need:
        return False, f"n_paired {n} < min_pairs {need}"
    if failed or report["pass"] is not True or tags.get("cxv.l2.pass") != "true":
        return False, "L2 checks failed: " + (", ".join(failed) or "pass is false")
    return True, f"n_paired {n}; " + ", ".join(sorted(report["checks"])) + " pass"


def check_l2(
    tracker: Any, opts: GateOptions, cand: Subject, champ: Subject, th: GateThresholds
) -> tuple[Check, dict[str, str], Mapping[str, Any] | None]:
    tags = tracker.get_run_tags(opts.l2_run)
    try:
        report = _tracker_json(tracker, opts.l2_run, L2_ARTIFACT)
    except Missing as exc:
        return Check("l2", None, str(exc)), tags, None
    _l2_identity(tags, report, cand)
    _l2_rules(report, th)
    _l2_baseline(report, cand, champ)
    _judge_checks(report.get("judge") or {}, tags, th)
    passed, detail = _l2_verdict(tags, report, th)
    base = report.get("baseline")
    ev = {
        "l2_run": opts.l2_run,
        "baseline": base,
        "baseline_kind": (base or {}).get("kind"),
        "eval": report.get("eval"),
        "judge": report.get("judge"),
        "n_paired": report.get("n_paired"),
        "checks": report.get("checks"),
    }
    return Check("l2", passed, detail, ev), tags, report


def _calibration_tag_problems(tags: Mapping[str, str], l2_tags: Mapping[str, str]) -> list[str]:
    why = []
    if tags.get("cxv.eval") != "calibrate" or tags.get("cxv.calibrate.pass") != "true":
        why.append("not a passing calibration run (cxv.eval=calibrate, cxv.calibrate.pass=true)")
    if tags.get("cxv.calibrate.complete") != "true":
        why.append("cxv.calibrate.complete is not true")
    if tags.get("cxv.calibrate.scope") not in CALIBRATE_SCOPES:
        why.append(f"cxv.calibrate.scope {tags.get('cxv.calibrate.scope')!r} is not known")
    if tags.get("cxv.judge.prompt_version") != str(select_l2.PROMPT_VERSION):
        why.append(f"cxv.judge.prompt_version is not {select_l2.PROMPT_VERSION}")
    for tag in ("cxv.judge.model", "cxv.judge.hl_system_sha256", "cxv.judge.backend"):
        if not l2_tags.get(tag) or tags.get(tag) != l2_tags.get(tag):
            why.append(f"{tag} differs from the L2 run's")
    return why


def _label_source_problems(doc: Mapping[str, Any], tags: Mapping[str, str]) -> list[str]:
    """The report must say who made the labels, agree with its tag, and not name the judge."""
    sources = [str(s) for s in ((doc.get("labels") or {}).get("sources") or {}).values()]
    if not sources:
        return ["the report has no label source"]
    if tags.get("cxv.calibrate.label_source") != ",".join(sorted(set(sources))):
        return ["cxv.calibrate.label_source disagrees with the report"]
    judge = model_key(str(tags.get("cxv.judge.model")))
    models = [m for s in sources if (m := calibrate.source_model(s))]
    if judge in [model_key(m) for m in models]:
        return ["the judge model made the labels"]
    return []


def _calibration_doc_problems(doc: Mapping[str, Any], tags: Mapping[str, str]) -> list[str]:
    why = _label_source_problems(doc, tags)
    if doc.get("format") != calibrate.FORMAT or doc.get("pass") is not True:
        why.append(f"{CALIBRATE_ARTIFACT} is not a passing {calibrate.FORMAT} report")
    backends = sorted((doc.get("judge") or {}).get("backends") or [])
    if backends != [tags.get("cxv.judge.backend")]:
        why.append(f"the calibration used verdicts of {backends}")
    if doc.get("n_missing") != 0:
        why.append(f"n_missing is {doc.get('n_missing')!r}, it must be present and 0")
    if doc.get("n_untraced") != 0:
        why.append(f"n_untraced is {doc.get('n_untraced')!r}, it must be present and 0")
    n_pairs = doc.get("n_pairs")
    if not isinstance(n_pairs, int) or n_pairs < calibrate.MIN_CALIBRATION_PAIRS:
        why.append(
            f"n_pairs is {n_pairs!r}, it must be present and >= {calibrate.MIN_CALIBRATION_PAIRS}"
        )
    return why


def check_calibration(tracker: Any, opts: GateOptions, l2_tags: Mapping[str, str]) -> Check:
    """R-A4.7: a complete, passing calibration of the same judge (model, HL rubric sha, backend,
    prompt version). It calibrates the pairwise human-likeness judge only: the correctness and
    policy rubric is not calibrated yet (``cp_calibrated`` false; open owner item)."""
    tags = tracker.get_run_tags(opts.calibration_run)
    why = _calibration_tag_problems(tags, l2_tags)
    doc: Mapping[str, Any] = {}
    if not why:
        try:
            doc = _tracker_json(tracker, opts.calibration_run, CALIBRATE_ARTIFACT)
        except Missing as exc:
            return Check("calibration", None, str(exc))
        why = _calibration_doc_problems(doc, tags)
    if why:
        raise Refused(f"calibration {opts.calibration_run} refused: " + "; ".join(why))
    agreement, labels = doc.get("label_agreement") or {}, doc["labels"]
    ev = {
        k: tags.get(k)
        for k in (
            "cxv.judge.model",
            "cxv.judge.hl_system_sha256",
            "cxv.judge.backend",
            "cxv.judge.prompt_version",
            "cxv.calibrate.scope",
            "cxv.labels_sha256",
            "cxv.calibrate.label_source",
        )
    }
    ev |= {
        "run": opts.calibration_run,
        "cp_calibrated": False,
        "label_source": tags["cxv.calibrate.label_source"],
        "label_meaning": labels.get("meaning"),
        "label_excluded_rows": labels.get("excluded_rows"),
        "label_alpha": agreement.get("alpha"),
        "label_ceiling_limited": agreement.get("ceiling_limited"),
    }
    detail = f"passing calibration of the same judge; labels: {ev['label_source']}"
    return Check("calibration", True, detail, ev)


# --- decision, report ---------------------------------------------------------------------------


def decide(checks: list[Check]) -> tuple[int, str]:
    """Pass only when every check ``is True``. ``None`` or a non-boolean value is refused (an
    odd value in evidence must never pass); ``False`` fails."""
    bad = [c.name for c in checks if c.passed is not None and not isinstance(c.passed, bool)]
    if bad:
        return EXIT_REFUSED, "refused: non-boolean result: " + ", ".join(bad)
    missing = [c.name for c in checks if c.passed is None]
    if missing:
        return EXIT_REFUSED, "refused: not evaluated: " + ", ".join(missing)
    failed = [c.name for c in checks if c.passed is False]
    if failed:
        return EXIT_GATE_FAILED, "failed: " + ", ".join(failed)
    if not all(c.passed is True for c in checks):
        return EXIT_REFUSED, "refused: a check is not true"
    return EXIT_OK, "pass"


def build_report(
    opts: GateOptions,
    cand: Subject,
    champ: Subject,
    th: GateThresholds,
    checks: list[Check],
    verdict: str,
    filter_version: str | None,
    l2: Mapping[str, Any] | None,
    champion_source: str,
) -> dict[str, Any]:
    base = (l2 or {}).get("baseline")
    cal = next((c for c in checks if c.name == "calibration"), None)
    return {
        "format": REPORT_FORMAT,
        "candidate": {"run_id": cand.run_id, "adapter_ref": cand.state.get("adapter_ref")},
        "champion": {
            "run_id": champ.run_id,
            "adapter_ref": champ.state.get("adapter_ref"),
            "source": champion_source,
        },
        "calibration": cal.evidence if cal else None,
        "decision": verdict,
        "pass": verdict == "pass",
        "filter_version": filter_version,
        "l2_baseline": {
            "kind": (base or {}).get("kind"),
            "identity": (base or {}).get("identity"),
        },
        "thresholds": th.model_dump(mode="json"),
        "evidence": {
            "l2_run": opts.l2_run,
            "calibration_run": opts.calibration_run,
            "brand_swap_report": str(opts.brand_swap_report),
            "drift_report": str(opts.drift_report),
            "frozen_gen_dir": str(opts.frozen_gen_dir),
            "champion_frozen_gen_dir": str(opts.champion_frozen_gen_dir),
        },
        "checks": [c.doc() for c in checks],
    }


def _calibration_line(cal: Mapping[str, Any] | None) -> str:
    if not cal:
        return "Calibration: not evaluated."
    return (
        f"Calibration `{cal.get('run')}`: pairwise human-likeness judge only; the correctness and "
        f"policy rubric is not calibrated (cp_calibrated={cal.get('cp_calibrated')}). "
        f"Label source: {cal.get('label_source')}; annotator alpha {cal.get('label_alpha')}, "
        f"ceiling limited {cal.get('label_ceiling_limited')}."
        + (f" Read this as: {cal['label_meaning']}." if cal.get("label_meaning") else "")
    )


def render_summary(report: Mapping[str, Any]) -> str:
    base = report["l2_baseline"]
    lines = [
        f"# Gate: {report['candidate']['run_id']}",
        "",
        f"Decision: **{report['decision']}**. Champion: `{report['champion']['run_id']}` "
        f"({report['champion']['source']}). "
        f"L2 baseline: {base['kind'] or 'unknown'} (`{base['identity']}`). "
        f"Output filter certified: `{report['filter_version']}`.",
        "",
        _calibration_line(report.get("calibration")),
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for c in report["checks"]:
        res = "not evaluated" if c["pass"] is None else ("pass" if c["pass"] else "FAIL")
        lines.append(f"| `{c['name']}` | {res} | {c['detail']} |")
    return "\n".join(lines) + "\n"


# --- registration -------------------------------------------------------------------------------


@contextmanager
def _parent_env(parent: str) -> Iterator[None]:
    """``CXV_PARENT_RUN_ID`` = the training parent, so the register run is its child."""
    old = os.environ.get(PARENT_RUN_ENV)
    os.environ[PARENT_RUN_ENV] = parent
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(PARENT_RUN_ENV, None)
        else:
            os.environ[PARENT_RUN_ENV] = old


def _pushed(state: Mapping[str, Any], run_id: str) -> tuple[str, str]:
    path, _, sha = str(state["adapter_ref"]).partition("@")
    if path != f"runs/{run_id}" or not sha:
        raise Refused(f"adapter_ref {state['adapter_ref']!r} is not runs/{run_id}@<sha>")
    return path, sha


def _hub_lineage(deps: RunDeps, state: Mapping[str, Any], path: str, sha: str) -> dict[str, Any]:
    raw = deps.hub.read_file(str(state["model_repo"]), "model", f"{path}/lineage.json", sha)
    doc = json.loads(raw)
    if doc.get("dataset_approved") is not True or doc.get("experiment_only") is True:
        raise Refused(f"the pushed {path}/lineage.json is not approved / is experiment-only")
    if doc.get("dataset_partial") is True:
        raise Refused(f"the pushed {path}/lineage.json is partial")
    return cast(dict[str, Any], doc)


def _train_tags(lineage: Mapping[str, Any], run_id: str) -> dict[str, str]:
    def flag(key: str) -> str:
        return "true" if lineage.get(key) is True else "false"

    return {
        "cxv.dataset_approved": flag("dataset_approved"),
        "cxv.experiment_only": flag("experiment_only"),
        "cxv.dataset_partial": flag("dataset_partial"),
        "cxv.train.run_id": run_id,
    }


def _log_gate_run(
    deps: RunDeps,
    cand: Subject,
    opts: GateOptions,
    report: dict[str, Any],
    status: str,
    extra_tags: Mapping[str, str] | None = None,
) -> str:
    """The ``gate-<run id>`` MLflow run (child of the training parent); FAILED if logging fails."""
    tracker = cast(Any, deps.tracker)
    label_source = str((report["calibration"] or {}).get("label_source") or "none")
    tags = {
        "cxv.kind": "gate",
        "cxv.gate.label_source": label_source,
        "cxv.gate.pass": "true" if report["pass"] else "false",
        "cxv.gate.status": status,
        "cxv.gate.champion_source": report["champion"]["source"],
        "cxv.train.run_id": cand.run_id,
        **(extra_tags or {}),
    }
    gate_run = tracker.create_child_run(
        f"gate-{cand.run_id}", cand.state.get("parent_run_id"), tags
    )
    try:
        tracker.log_params(
            gate_run,
            {
                "candidate": cand.run_id,
                "champion": opts.champion,
                "l2_run": opts.l2_run,
                "calibration_run": opts.calibration_run,
                "calibration_label_source": label_source,
                "filter_version": str(report["filter_version"]),
            },
        )
        metrics = {
            f"gate.{c['name']}": float(c["pass"])
            for c in report["checks"]
            if c["pass"] in (True, False)
        }
        tracker.log_metrics(gate_run, metrics)
        tracker.log_dict(gate_run, report, "gate/report.json")
        tracker.log_text(gate_run, render_summary(report), "gate/summary.md")
    except BaseException:
        with suppress(Exception):
            tracker.fail_run_if_running(gate_run)
        raise
    tracker.finish_run(gate_run)
    return str(gate_run)


def register_candidate(
    deps: RunDeps, cand: Subject, opts: GateOptions, report: dict[str, Any]
) -> dict[str, Any]:
    """Register the version, record the gate run on it, set ``candidate``. Idempotent per sha."""
    tracker, state = cast(Any, deps.tracker), cand.state
    path, sha = _pushed(state, cand.run_id)
    doc = _hub_lineage(deps, state, path, sha)
    lineage = LineageRecord(**{k: v for k, v in doc.items() if k in LineageRecord.model_fields})
    card = deps.hub.read_file(str(state["model_repo"]), "model", f"{path}/README.md", sha)
    with _parent_env(str(state["parent_run_id"])):
        version = tracker.register_version(
            deps.base_name,
            str(state["model_repo"]),
            sha,
            lineage,
            card.decode("utf-8"),
            hub_tag=None,
            train_tags=_train_tags(doc, cand.run_id),
        )
    expected = {
        "cxv.train.run_id": cand.run_id,
        ADAPTER_TAG: path,
        "cxv.filter_version": str(report["filter_version"]),
    }
    existing = tracker.get_version(deps.base_name, version).tags
    differs = [k for k, v in expected.items() if k in existing and existing[k] != v]
    if differs:
        raise Refused(f"version {version} already carries different tags: {', '.join(differs)}")
    previous = existing.get("cxv.gate.run_id")
    if previous and tracker.get_alias(deps.base_name, "candidate") == version:
        # a rerun on the same sha with the alias already here: log it, change nothing else
        run = _log_gate_run(deps, cand, opts, report, "passed", {"cxv.gate.rerun_of": previous})
        return {"version": version, "hub_revision": sha, "gate_run_id": run, "rerun_of": previous}
    gate_run = _log_gate_run(deps, cand, opts, report, "passed")
    tracker.set_version_tags(deps.base_name, version, {**expected, "cxv.gate.run_id": gate_run})
    tracker.set_alias(deps.base_name, "candidate", version, caller="gate")
    tracker.set_tags(gate_run, {"cxv.gate.alias_set": "candidate"})
    return {"version": version, "hub_revision": sha, "gate_run_id": gate_run, "rerun_of": None}


# --- entry point --------------------------------------------------------------------------------


def run_gate(deps: RunDeps, opts: GateOptions, log: Callable[[str], None]) -> Result:
    try:
        return _run_gate(deps, opts, log)
    except (Refused, Missing, PromotionRefused, TrackingServerError) as exc:
        return EXIT_REFUSED, {"status": "refused", "error": str(exc)}
    except (TrackingError, OSError, KeyError, ValueError) as exc:
        return EXIT_ERROR, {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _gates(deps: RunDeps) -> GateThresholds:
    return load_gates(deps.repo / THRESHOLDS_REL, env=config_env(deps.settings, no_score=True))


def collect(
    deps: RunDeps, opts: GateOptions, cand: Subject, champ: Subject, th: GateThresholds
) -> tuple[list[Check], str | None, Mapping[str, Any] | None]:
    tracker = cast(Any, deps.tracker)
    checks = [check_l1(cand, th)]
    try:
        frozen, champ_frozen = frozen_reports(opts, cand, champ)
        checks.append(hard_limit_check("l1.frozen_v3h_hard_limits", frozen, th))
        checks.append(slop_check(frozen, champ_frozen, th, str(champ.adapter)))
    except Missing as exc:
        checks += [
            Check(n, None, str(exc)) for n in ("l1.frozen_v3h_hard_limits", "l1.slop_vs_champion")
        ]
    checks += [check_tool_validity(opts, cand, th), check_ifeval(deps, cand, th)]
    bs, filter_version = check_brand_swap(opts, cand, champ, th)
    checks += bs
    l2_check, l2_tags, l2_report = check_l2(tracker, opts, cand, champ, th)
    checks += [l2_check, check_calibration(tracker, opts, l2_tags)]
    return checks, filter_version, l2_report


def champion_source(deps: RunDeps, champion: str) -> str:
    """``alias`` when the registry's ``champion`` is this run, ``declared`` when there is no
    champion alias yet; refuses a ``--champion`` that is not the aliased one."""
    tracker = cast(Any, deps.tracker)
    version = tracker.get_alias(deps.base_name, "champion")
    if version is None:
        return "declared"
    found = tracker.get_version(deps.base_name, version).tags.get("cxv.train.run_id")
    if found != champion:
        raise Refused(
            f"--champion {champion} is not the registry champion (version {version}, "
            f"train run {found})"
        )
    return "alias"


def _run_gate(deps: RunDeps, opts: GateOptions, log: Callable[[str], None]) -> Result:
    th = _gates(deps)
    cast(Any, deps.tracker).check_server()
    cand = load_subject(deps, opts.candidate)
    precondition(deps, cand)  # early and clear, before any evidence is read
    champ = load_subject(deps, opts.champion)
    source = champion_source(deps, opts.champion)
    checks, filter_version, l2_report = collect(deps, opts, cand, champ, th)
    code, verdict = decide(checks)
    report = build_report(opts, cand, champ, th, checks, verdict, filter_version, l2_report, source)
    log(f"gate {cand.run_id}: {verdict}")
    out: dict[str, Any] = {
        "status": verdict.split(":")[0],
        "decision": verdict,
        "checks": report["checks"],
    }
    if code != EXIT_OK:
        status = "refused" if code == EXIT_REFUSED else "failed"
        extra = {"cxv.gate.reasons": verdict[:500]}
        out["gate_run_id"] = _log_gate_run(deps, cand, opts, report, status, extra)
        return code, out
    return EXIT_OK, {**out, **register_candidate(deps, cand, opts, report)}


__all__ = ["GateOptions", "run_gate"]
