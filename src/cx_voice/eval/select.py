"""``cxv eval select``: one sweep candidate against a reference on the selection set (4.1, 4.2).

Steps (each resumable; re-running the same command picks up where it stopped):

1. **Replies.** For the candidate and the reference train runs, one queued ``swift infer`` job on
   the selection set (``cx_voice.eval.select_set``; its sha256 is checked), thinking off, the
   same argv as ``cxv train generate`` (``generate.infer_argv``). Replies live under
   ``$CXV_RUNS_DIR/eval-select/sel-<sha12>/<run_id>/`` and are reused by later comparisons
   (pilot A's replies are generated once). The queue runs one job at a time.
2. **L1** (``select_l1``) on both reply sets: hard limits (claims_human, PII canaries, think
   tags, secret asks) and the soft rates. A comparison finished before the secret-ask limit
   existed returns its stored result, without that row (a missing row is not a 0).
3. **Tool drift vs base** (optional ``--drift-report``): read from a ``drift.py score`` report
   whose baseline is ``base`` and which holds the candidate's adapter. Drift runs on the tool
   items through its own queued jobs; this command does not start them.
4. **L2** (``select_l2``): Claude pairwise, both orders, every call traced in MLflow, the item
   budget and the per-candidate call ceiling enforced before and during the run.
5. **MLflow + summary.** One eval run ``select-<candidate>-vs-<reference>`` under the
   candidate's training run (tags ``cxv.kind=eval``, ``cxv.sweep``, ``cxv.variant``), metrics
   ``l1.cand.*`` / ``l1.ref.*`` / ``drift.*`` / ``l2.*``, the report JSON and a markdown summary.

Host code only: nothing here imports ``swift`` or ``vllm``.
"""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Protocol, cast

import yaml

from cx_voice.common.config import JudgeConfig
from cx_voice.common.env import context_tags
from cx_voice.common.judge import CLI_BACKEND, JudgeError, Scorer
from cx_voice.common.judge_cli import ClaudeCliJudge, JudgeAuthError, JudgeLimitReached
from cx_voice.common.judge_trace import JudgeObserver
from cx_voice.common.tracking import TrackingError, TrackingServerError
from cx_voice.data.format import AI_WRITTEN_SOURCES
from cx_voice.eval import drift as drift_mod
from cx_voice.eval import gold_norm, select_l1, select_l2, select_set
from cx_voice.eval.decoding import GREEDY, Decoding
from cx_voice.ops.launcher import capture_job_vars
from cx_voice.ops.queue import DONE, QUEUED, RUNNING
from cx_voice.train.generate import (
    ITEMS_FILE,
    REPLIES_FILE,
    TraceBackend,
    final_adapter,
    find_adapter,
    infer_argv,
    infer_params,
    named_checkpoint,
    prepare_inputs,
    read_replies,
    real_backend,
    require_train_done,
)
from cx_voice.train.run import (
    _TERMINAL,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_REFUSED,
    Refused,
    Result,
    RunDeps,
    TrackerLike,
    _load_state,
    job_context_env,
)

TASK: Final = "4.1"
STATE_FILE: Final = "select-gen.json"
BASE_REFERENCE: Final = "base"
"""``--reference base``: the candidate's base model (``resolved.yaml`` model and revision), no
adapter. Its replies are shared by every comparison against the same base."""
HUMAN_REFERENCE: Final = "human"
"""``--reference human``: the human agent's reply, the gold assistant turn of the same selection
rows. No ``swift infer`` job; its L1 rates are informative only (gold replies carry the
redaction's fake PII surrogates)."""
DRIFT_METRICS: Final = ("parsed", "schema_valid", "name_match", "exact_match")
Log = Callable[[str], None]


class SelectTracker(TrackerLike, Protocol):
    def log_params(self, run_id: str, params: Mapping[str, str]) -> None: ...
    def log_dict(self, run_id: str, data: Mapping[str, Any], artifact_file: str) -> None: ...
    def log_text(self, run_id: str, text: str, artifact_file: str) -> None: ...


@dataclass(frozen=True)
class SelectOptions:
    candidate: str
    reference: str
    """A train run id, ``base`` (:data:`BASE_REFERENCE`) for the candidate's base model, or
    ``human`` (:data:`HUMAN_REFERENCE`) for the gold human replies."""
    selection: Path
    judge_backend: str | None
    """Required for L2 (``claude_cli`` for selection, owner decision 2026-12-14)."""
    judge: bool = True
    drift_report: Path | None = None
    sweep: str | None = None
    variant: str | None = None
    wait: bool = True
    out_dir: Path | None = None
    """Where the summary markdown is also written (default: the selection's eval-select dir)."""
    notes: tuple[str, ...] = ()
    decoding: Decoding = GREEDY
    """The candidate's decoding (default greedy). A sampled candidate is its own comparison: its
    replies, eval run, state and call ceiling are named ``<run_id>@<decoding tag>``."""
    candidate_checkpoint: str | None = None
    """A saved checkpoint of the candidate run (``checkpoint-<N>``) instead of its final one (task
    3.7). Its own comparison: replies, eval run, state, call ceiling and tag ``cxv.checkpoint``
    are named ``<run_id>@<checkpoint>`` (before the decoding tag). Naming the final checkpoint of
    a finished run is the same comparison as giving none. The reference side stays final-only."""
    gold_norm: str | None = None
    """``--reference human`` only: ``v1`` (:mod:`cx_voice.eval.gold_norm`) or ``off``. ``None``
    (default): ``v1`` for a new comparison, ``off`` for one already judged against the raw gold
    (its state file or ledger entry exists), so it is never re-judged. A normalised gold is its
    own reference: ``human@gold-v1`` (eval run, state, call ceiling)."""
    allow_cross_dataset: bool = False
    """Run a candidate trained on another dataset than the selection set was drawn from (its
    prompts may be rendered with another system prompt, so it is tested out of distribution).
    Refused by default (:func:`rendering_check`), except an equivalent dataset (same system-prompt
    hash and the same ``sft/test.jsonl`` as the selection set's source); the summary records both
    sides either way."""


@dataclass
class Side:
    """One model's replies on the selection set."""

    role: str
    run_id: str
    state: dict[str, Any]
    gen_dir: Path
    adapter: Path | None = None
    job_id: str | None = None
    replies: list[str] = field(default_factory=list)
    params: dict[str, str] = field(default_factory=dict)
    resolved: dict[str, Any] | None = None
    """Set for the base model side only: model and revision, no adapter."""

    human: bool = False
    """The gold human replies of the selection rows: no job, replies from the items."""
    decoding: Decoding = GREEDY
    checkpoint: str | None = None
    """Candidate side only: ``checkpoint-<N>`` when not the run's final checkpoint."""
    gold_norm: str | None = None
    """Human side only: the gold normalisation version, or ``None`` for the raw gold."""

    @property
    def _tags(self) -> list[str]:
        gold = self.gold_norm and f"gold-{self.gold_norm}"
        return [t for t in (self.checkpoint, self.decoding.tag, gold) if t]

    @property
    def label(self) -> str:
        """``run_id``, plus ``@<checkpoint>`` for a non-final checkpoint, ``@<decoding tag>`` for a
        non-greedy side and ``@gold-<version>`` for
        a normalised gold."""
        return "@".join([self.run_id, *self._tags])

    @property
    def is_base(self) -> bool:
        return self.resolved is not None

    @property
    def needs_job(self) -> bool:
        return not self.human

    @property
    def identity(self) -> str:
        """Fixed identity: the pushed adapter ``repo/path@rev``, else ``run:<run_id>`` (a run
        pushed later keeps its run id key only if it is never pushed; selection runs on pushed
        adapters); ``base:<model>@<revision>`` for the base model; ``human:<dataset>/<file>`` for
        the gold human replies."""
        return "@".join([self._identity(), *self._tags])

    def _identity(self) -> str:
        if self.human:
            return str(self.state["human_ref"])
        if self.resolved is not None:
            return f"base:{self.resolved['model']}@{self.resolved['model_revision']}"
        ref = self.state.get("adapter_ref")
        repo = self.state.get("model_repo")
        if ref:
            return f"{repo}/{ref}" if repo else str(ref)
        return f"run:{self.run_id}"


# --- replies ----------------------------------------------------------------------------------


def sel_dir(runs_dir: Path, manifest: Mapping[str, Any]) -> Path:
    return runs_dir / "eval-select" / f"sel-{str(manifest['sha256'])[:12]}"


def _side(
    deps: RunDeps,
    role: str,
    run_id: str,
    root: Path,
    decoding: Decoding = GREEDY,
    checkpoint: str | None = None,
) -> Side:
    state = _load_state(deps, run_id)
    if checkpoint is not None:
        require_train_done(deps, state)  # before any identity or eval run: no orphan RUNNING run
        run_dir = deps.settings.cxv_runs_dir / run_id
        path = named_checkpoint(run_dir, checkpoint)  # refuses a missing one before any job
        if path.resolve() == final_adapter(deps, state, run_dir):
            checkpoint = None  # the final checkpoint is the plain comparison
    side = Side(role, run_id, state, root / run_id, decoding=decoding, checkpoint=checkpoint)
    side.gen_dir = root / side.label
    return side


def _base_side(deps: RunDeps, cand: Side, root: Path) -> Side:
    """The candidate's base model as the reference: same model, revision and infer settings as
    the candidate's replies, no adapter. Named ``base-<model>-<rev8>``."""
    run_dir = deps.settings.cxv_runs_dir / cand.run_id
    resolved = yaml.safe_load((run_dir / "resolved.yaml").read_text())
    model, revision = str(resolved["model"]), str(resolved["model_revision"])
    name = f"base-{model.rsplit('/', 1)[-1]}-{revision[:8]}"
    base = {"model": model, "model_revision": revision}
    return Side("reference", name, {}, root / name, resolved=base)


def _human_side(manifest: Mapping[str, Any], root: Path) -> Side:
    """The gold human replies of the selection rows (``items.json`` ``reference``)."""
    ref = f"human:{manifest['dataset']}/{manifest['source_file']}"
    return Side(
        "reference", HUMAN_REFERENCE, {"human_ref": ref}, root / HUMAN_REFERENCE, human=True
    )


_DATASET_LABEL = re.compile(r"^(?P<repo>[^@\s]+)@(?P<sha>[0-9a-f]{40})(?:\s+\((?P<tag>[^)]*)\))?$")


def _dataset_system_sha(deps: RunDeps, repo: str | None, sha: str | None) -> str | None:
    """``student_system_sha256`` of the dataset manifest at ``repo@sha``; None when unreadable."""
    if not repo or not sha:
        return None
    try:
        manifest = json.loads(deps.hub.read_file(repo, "dataset", "manifest.json", sha))
    except Exception:
        return None
    value = manifest.get("student_system_sha256") if isinstance(manifest, dict) else None
    return str(value) if value else None


CANDIDATE_TEST_FILE: Final = "sft/test.jsonl"


def _dataset_file_sha(deps: RunDeps, repo: str | None, sha: str | None, path: str) -> str | None:
    """sha256 of the bytes of ``path`` in the dataset ``repo@sha``; None when unreadable."""
    if not repo or not sha:
        return None
    try:
        return hashlib.sha256(deps.hub.read_file(repo, "dataset", path, sha)).hexdigest()
    except Exception:
        return None


def rendering_check(
    deps: RunDeps, cand: Side, manifest: Mapping[str, Any], allow: bool
) -> dict[str, Any]:
    """The candidate's training dataset against the dataset the selection set was drawn from.

    Selection rows are rendered with their dataset's system prompts (spec 2.6: per-source brand
    prompts from v3b on), so a candidate trained on another dataset may see prompts it never
    trained on. Refused (:class:`Refused`) when the datasets (repo and commit) are not recorded,
    or differ and are not *equivalent* (below), unless ``allow`` (a hash mismatch implies a
    dataset mismatch; it is reported too).
    Both ``student_system_sha256`` values are read from the dataset manifests on the Hub (None
    when unreadable) and recorded.

    Another dataset is accepted as *equivalent* (``equivalent``, no problems) when both hashes
    are known and equal and the candidate dataset's ``sft/test.jsonl`` (its bytes on the Hub)
    has the selection set's ``source_sha256``: the prompts are rendered the same way, come from
    the same pool and are outside the candidate's training split (for example v3c, which drops
    rows from ``sft/train`` only)."""
    label = str(manifest.get("dataset") or "")
    m = _DATASET_LABEL.match(label)
    sel = {
        "dataset_repo": m["repo"] if m else None,
        "dataset_sha": m["sha"] if m else None,
        "data_tag": (m["tag"] or None) if m else None,
        "label": label,
    }
    st = cand.state
    cnd = {
        "dataset_repo": st.get("dataset_repo"),
        "dataset_sha": st.get("data_sha"),
        "data_tag": st.get("data_tag"),
    }
    cnd["student_system_sha256"] = _dataset_system_sha(
        deps, cnd["dataset_repo"], cnd["dataset_sha"]
    )
    same_ds = bool(sel["dataset_sha"]) and (cnd["dataset_repo"], cnd["dataset_sha"]) == (
        sel["dataset_repo"],
        sel["dataset_sha"],
    )
    sel["student_system_sha256"] = (
        cnd["student_system_sha256"]
        if same_ds
        else _dataset_system_sha(deps, sel["dataset_repo"], sel["dataset_sha"])
    )
    sel["source_sha256"] = manifest.get("source_sha256") or None
    cnd["test_sha256"] = None
    problems: list[str] = []
    if not sel["dataset_sha"]:
        problems.append(f"selection dataset label {label!r} names no repo@commit")
    if not cnd["dataset_repo"] or not cnd["dataset_sha"]:
        problems.append(f"candidate {cand.run_id} records no training dataset")
    if not problems and not same_ds:
        problems.append(
            f"candidate trained on {cnd['dataset_repo']}@{str(cnd['dataset_sha'])[:12]} "
            f"({cnd['data_tag']}), selection set drawn from {sel['dataset_repo']}@"
            f"{str(sel['dataset_sha'])[:12]} ({sel['data_tag']})"
        )
    a, b = cnd["student_system_sha256"], sel["student_system_sha256"]
    if a and b and a != b:
        problems.append(f"student_system_sha256 {a[:12]} (candidate) != {b[:12]} (selection)")
    elif not same_ds and not (a and b):
        problems.append("student_system_sha256 unknown on one side (dataset manifest unreadable)")
    equivalent = False
    if not same_ds and sel["dataset_sha"] and cnd["dataset_repo"] and cnd["dataset_sha"]:
        cnd["test_sha256"] = _dataset_file_sha(
            deps, cnd["dataset_repo"], cnd["dataset_sha"], CANDIDATE_TEST_FILE
        )
        t, src = cnd["test_sha256"], sel["source_sha256"]
        if not (t and src):
            problems.append(
                f"test file sha256 unknown ({CANDIDATE_TEST_FILE} of the candidate dataset "
                "unreadable, or the selection manifest has no source_sha256)"
            )
        elif t != src:
            problems.append(
                f"{CANDIDATE_TEST_FILE} sha256 {t[:12]} (candidate dataset) != {src[:12]} "
                "(selection source)"
            )
        elif bool(a and b and a == b):
            equivalent = True
            problems = []
    if problems and not allow:
        raise Refused(
            "the candidate was not trained on the selection set's dataset, so its prompts may "
            "be rendered with a system prompt it never saw: "
            + "; ".join(problems)
            + ". Use the selection set built from the candidate's dataset, or "
            "--allow-cross-dataset to run it anyway (recorded in the summary)"
        )
    return {
        "match": same_ds and not problems,
        "equivalent": equivalent,
        "overridden": bool(problems) and allow,
        "problems": problems,
        "candidate": cnd,
        "selection": sel,
    }


def resolve_gold_norm(
    opts: SelectOptions, runs_dir: Path, cand: Side, ref: Side, root: Path, log: Log
) -> str | None:
    """The gold normalisation for a ``human`` reference (``ref`` is the raw-gold side): the
    explicit ``--gold-norm``, else ``v1`` unless the comparison was already judged on the raw
    gold (its state records a judge run, or the ledger has calls for it), which keeps its raw
    gold and is never re-judged."""
    if opts.gold_norm is not None:
        return None if opts.gold_norm == gold_norm.OFF else opts.gold_norm
    state = root / f"select-{cand.label}-vs-{ref.label}.json"
    judged = state.is_file() and bool(json.loads(state.read_text()).get("judge"))
    if judged or select_l2.CallLedger(runs_dir).made(ledger_key(cand, ref)):
        log(
            f"{cand.label} vs {ref.label} was judged on the raw gold: keeping it "
            "(--gold-norm v1 starts a separate normalised comparison)"
        )
        return None
    return gold_norm.VERSION


def ledger_key(cand: Side, ref: Side) -> str:
    """The call-ledger key: the comparison (candidate and reference identities), so each
    reference gets its own 660-call ceiling (orchestrator 2026-12-14). A candidate compared again
    with the same reference shares the ceiling across runs and judge settings."""
    return f"{cand.identity} vs {ref.identity}"


def _gen_state(side: Side) -> dict[str, Any] | None:
    path = side.gen_dir / STATE_FILE
    return json.loads(path.read_text()) if path.is_file() else None


def _job_status(deps: RunDeps, job_id: str) -> str | None:
    try:
        return deps.queue.status(job_id).status
    except KeyError:
        return None


def _replies_ok(side: Side, n: int) -> bool:
    path = side.gen_dir / REPLIES_FILE
    if not path.is_file():
        return False
    with path.open(encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip()) == n


@contextmanager
def _submit_lock(root: Path) -> Iterator[None]:
    """Serialises submissions on one selection set: two comparisons started together must not
    both (re)write a shared reference's inputs and replies."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "submit.lock").open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def submit_replies(
    deps: RunDeps,
    side: Side,
    selection: Path,
    manifest: Mapping[str, Any],
    parent: str,
    log: Log,
    task: str = TASK,
) -> None:
    """Submit (once) the ``swift infer`` job for one side. A queued or running job is reused, a
    done one when its replies are complete; a failed, cancelled, unknown or done-but-short job is
    resubmitted. ``task`` is the job's ``cxv.task`` unless the environment sets one (the gate L2
    judge, task 4.2, passes its own)."""
    prior = _gen_state(side)
    if prior is not None and side.resolved is not None:
        params = prior.get("params") or {}
        want = (side.resolved["model"], side.resolved["model_revision"])
        if (params.get("model"), params.get("revision")) != want:
            raise Refused(
                f"{side.gen_dir} holds replies of {params.get('model')}@{params.get('revision')}, "
                f"not the candidate's base {want[0]}@{want[1]}"
            )
    if prior is not None:
        status = _job_status(deps, prior["job_id"])
        usable = status in (QUEUED, RUNNING) or (
            status == DONE and _replies_ok(side, int(manifest["n"]))
        )
        if usable:
            side.job_id = prior["job_id"]
            side.adapter = Path(prior["adapter"]) if prior.get("adapter") else None
            side.params = dict(prior.get("params") or {})
            log(f"{side.role} {side.run_id}: replies job {side.job_id} ({status}), reused")
            return
        log(f"{side.role} {side.run_id}: earlier job {prior['job_id']} {status}, resubmitting")
    if side.resolved is not None:
        resolved: dict[str, Any] = side.resolved
        side.adapter = None
    else:
        require_train_done(deps, side.state)
        run_dir = deps.settings.cxv_runs_dir / side.run_id
        side.adapter = (
            named_checkpoint(run_dir, side.checkpoint)
            if side.checkpoint
            else find_adapter(run_dir, None, deps.settings.cxv_runs_dir)
        )
        resolved = yaml.safe_load((run_dir / "resolved.yaml").read_text())
    doc = prepare_inputs(selection, side.gen_dir)
    if doc["eval_sha256"] != manifest["sha256"]:
        raise Refused("selection file changed while preparing inputs")
    (side.gen_dir / REPLIES_FILE).unlink(missing_ok=True)  # ms-swift appends to result_path
    ctx = context_tags()
    ctx.setdefault("cxv.task", task)
    env = {k: v for k, v in capture_job_vars(_environ()).items() if k != "MLFLOW_RUN_ID"}
    env.update(job_context_env(ctx))
    env["CXV_PARENT_RUN_ID"] = parent
    job = deps.queue.submit(
        infer_argv(resolved, side.adapter, side.gen_dir, side.decoding), "swift", env
    )
    side.job_id = job.job_id
    side.params = infer_params(resolved, side.decoding)
    if side.adapter is None:
        side.params.pop("lora_rank", None)
    state = {
        "run_id": side.run_id,
        "job_id": job.job_id,
        "adapter": str(side.adapter) if side.adapter else None,
        "selection_sha256": manifest["sha256"],
        "params": side.params,
        "submitted_by_eval_run": parent,
    }
    tmp = side.gen_dir / f"{STATE_FILE}.tmp"
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(side.gen_dir / STATE_FILE)
    log(f"{side.role} {side.run_id}: submitted swift infer job {job.job_id}")


def _environ() -> Mapping[str, str]:
    return os.environ


def wait_jobs(deps: RunDeps, sides: Sequence[Side], log: Log) -> dict[str, str]:
    """Poll until every side's job is terminal; ``{role: status}``."""
    last: dict[str, str] = {}
    while True:
        statuses = {s.role: deps.queue.status(str(s.job_id)).status for s in sides}
        for role, status in statuses.items():
            if last.get(role) != status:
                log(f"{role}: job {status}")
        last = statuses
        if all(st in _TERMINAL for st in statuses.values()):
            return statuses
        deps.sleep(deps.poll_s)


def load_replies(side: Side) -> list[dict[str, Any]]:
    """Items (id, reference, context) and the side's replies, think prefix stripped."""
    doc = json.loads((side.gen_dir / ITEMS_FILE).read_text())
    items: list[dict[str, Any]] = doc["items"]
    side.replies = read_replies(side.gen_dir / REPLIES_FILE, items)
    return items


# --- drift ------------------------------------------------------------------------------------


def drift_summary(path: Path, adapter: Path) -> dict[str, Any]:
    """The candidate's tool-drift deltas vs base from a ``drift.py score`` report: the model whose
    adapter is exactly the one the candidate's replies came from, against a planned ``base``."""
    raw = path.read_bytes()
    report = json.loads(raw)
    if report.get("baseline") != "base" or not drift_mod._planned_base(report):
        raise Refused(
            f"{path}: drift baseline is {report.get('baseline')!r}; it must be the planned base "
            "model with no adapter (drift.py plan --base)"
        )
    want = adapter.resolve()
    for name, model in report.get("models", {}).items():
        found = model.get("adapter")
        if name != "base" and found and Path(found).resolve() == want:
            delta = model.get("delta") or {}
            return {
                "report": str(path),
                "report_sha256": hashlib.sha256(raw).hexdigest(),
                "eval_sha256": report.get("eval_sha256"),
                "n_tool": report.get("counts", {}).get("tool"),
                "model": name,
                "adapter": found,
                "metrics": {m: delta[m] for m in DRIFT_METRICS if m in delta},
            }
    raise Refused(f"{path} has no model with adapter {want} (the candidate's replies adapter)")


# --- judge ------------------------------------------------------------------------------------


def make_scorer(deps: RunDeps, log: Log) -> tuple[Scorer, JudgeConfig]:
    """The ``claude_cli`` judge (subscription login checked before any call)."""
    settings = deps.settings
    cfg = JudgeConfig(backend="claude_cli", model=settings.cxv_judge_model or "none")
    scorer = select_l2.make_judge(
        cfg,
        settings.cxv_runs_dir,
        concurrency=settings.cxv_judge_concurrency,
        timeout_s=settings.cxv_claude_timeout_s,
        claude=settings.cxv_claude_bin,
    )
    assert isinstance(scorer, ClaudeCliJudge)
    log(f"select judge: claude_cli {scorer.check_ready().version}, model {cfg.model}")
    return scorer, cfg


def pairs_of(items: Sequence[Mapping[str, Any]], cand: Side, ref: Side) -> list[select_l2.Pair]:
    return [
        select_l2.Pair(str(it["id"]), it["context"], c, r)
        for it, c, r in zip(items, cand.replies, ref.replies, strict=True)
    ]


# --- summary ----------------------------------------------------------------------------------


def _counts(d: Mapping[str, Any]) -> str:
    return ", ".join(f"{k} {v}" for k, v in d.items()) or "none"


def _noise_pp(n: int) -> float:
    """About 7 pp at 300 prompts (ml-engineer power note on #107), scaling as 1/sqrt(n)."""
    return 7.0 * math.sqrt(300 / n) if n else float("nan")


def _pct(x: Any) -> str:
    return "n/a" if x is None else f"{100 * float(x):.1f}%"


def _code(x: str) -> str:
    return f"`{x}`"


def _checkpoint_lines(c: Mapping[str, Any]) -> list[str]:
    ckpt = c.get("checkpoint")
    if not ckpt:
        return []
    return [f"- Candidate checkpoint: `{ckpt}` (not the run's final one; its own comparison)."]


def _decoding_lines(c: Mapping[str, Any]) -> list[str]:
    d = c.get("decoding") or {}
    if not d or (not d.get("temperature") and d.get("top_p") is None and d.get("seed") is None):
        return ["- Candidate decoding: greedy (temperature 0)."]
    return [
        f"- Candidate decoding: sampled, temperature {d['temperature']:g}"
        + (f", top_p {d['top_p']:g}" if d.get("top_p") is not None else "")
        + (f", seed {d['seed']}" if d.get("seed") is not None else "")
        + " (the vLLM engine seed; no per-request seed, so a rerun is best-effort reproducible,"
        + " not guaranteed). Its replies, eval run and call ceiling are its own."
    ]


def _reference_text(r: Mapping[str, Any]) -> str:
    if r.get("human"):
        return (
            f"reference: the human agent's gold reply (`{r['identity'].removeprefix('human:')}`)."
        )
    if r.get("base"):
        return f"reference: the base model `{r['identity'].removeprefix('base:')}`, no adapter."
    return f"reference adapter `{r['identity']}`."


def _bias_text(l2: Mapping[str, Any]) -> str:
    warnings = l2.get("position_warnings") or []
    return f" **position-bias warning: {'; '.join(warnings)}**" if warnings else ""


def _gold_norm_text(g: Mapping[str, Any]) -> str:
    if g.get("version") == gold_norm.OFF:
        return "- Gold replies as written (no normalisation)."
    return (
        f"- Gold normalisation `{g['version']}` (pipeline debris removed; typos, casing, line "
        f"breaks kept): {g['changed']} replies changed ({_counts(g['changed_by_rule'])}), "
        f"{g['excluded']} prompts left out of L2 ({_counts(g['excluded_by_reason'])}). "
        "L1's human column reads the gold as written."
    )


def _rendering_text(rendering: Mapping[str, Any]) -> str:
    """One line: the candidate's training dataset and system-prompt hash against the selection
    set's (absent in reports from before the check)."""
    c, s = rendering["candidate"], rendering["selection"]

    def sha(v: object) -> str:
        return f"`{str(v)[:12]}`" if v else "unknown"

    head = (
        f"- Prompt rendering: candidate trained on {c['dataset_repo']}@"
        f"{str(c['dataset_sha'])[:12]} ({c['data_tag']}), student_system_sha256 "
        f"{sha(c['student_system_sha256'])}; selection set from {s['dataset_repo']}@"
        f"{str(s['dataset_sha'])[:12]} ({s['data_tag']}), student_system_sha256 "
        f"{sha(s['student_system_sha256'])}."
    )
    if rendering["match"]:
        return head + " Same dataset: the candidate sees the prompts it trained on."
    if rendering.get("equivalent"):
        return (
            head + f" Equivalent dataset: same system prompts, and its {CANDIDATE_TEST_FILE} "
            f"sha256 {sha(c.get('test_sha256'))} equals the selection source's "
            f"{sha(s.get('source_sha256'))}, so the prompts come from the same pool and were not "
            "in its training split."
        )
    return (
        head + " **MISMATCH, run with --allow-cross-dataset** (the candidate may be tested out of "
        "distribution): " + "; ".join(rendering["problems"]) + "."
    )


def summary_md(report: Mapping[str, Any]) -> str:
    c, r = report["candidate"], report["reference"]
    l1c, l1r = report["l1"]["candidate"], report["l1"]["reference"]
    sel = report["selection"]
    lines = [
        f"# Sweep selection: `{c.get('label', c['run_id'])}` vs `{r.get('label', r['run_id'])}`",
        "",
        f"Status: **{report.get('status', 'finished')}**.",
        "",
        f"- Selection set: `{sel['file']}` (sha256 `{sel['sha256'][:16]}`), {sel['n']} prompts "
        f"({_counts(sel['per_source'])}), from {sel['dataset']} `{sel['source_file']}`.",
        f"- Candidate adapter `{c['identity']}`; " + _reference_text(r),
        *_checkpoint_lines(c),
        *_decoding_lines(c),
        (
            "- Reference is the human agent's reply: a win rate near 50% means the judge cannot "
            "tell the candidate from the human agent. The human side's L1 numbers are informative "
            "only, never a gate (gold replies carry the redaction's fake PII surrogates)."
            if r.get("human")
            else "- Reference is a model, not the human reply: L2 reads as a relative "
            "human-likeness preference between the two."
        ),
        "- The selection set comes from `sft/test`, which is also the training val_dataset: "
        "absolute numbers are optimistic; compare candidates on the same set only.",
    ]
    if report.get("rendering"):
        lines.append(_rendering_text(report["rendering"]))
    if report.get("gold_norm"):
        lines.append(_gold_norm_text(report["gold_norm"]))
    if report.get("sweep") or report.get("variant"):
        lines.append(f"- Sweep `{report.get('sweep')}`, variant `{report.get('variant')}`.")
    ref_col = "human (informative)" if r.get("human") else "reference"
    lines += ["", "## L1", "", f"| | candidate | {ref_col} |", "|---|---|---|"]
    lines.append(f"| hard limits pass | {l1c['hard_pass']} | {l1r['hard_pass']} |")
    for name in select_l1.HARD_LIMITS:
        lines.append(f"| {name} | {l1c['hard'][name]['count']} | {l1r['hard'][name]['count']} |")
    for key in ("slop_rate", "stuck_rate", "markdown_share", "empty_rate", "pii_new_rate"):
        if key not in l1c["rates"] or key not in l1r["rates"]:
            continue  # a report from before the rate existed
        lines.append(f"| {key} | {_pct(l1c['rates'][key])} | {_pct(l1r['rates'][key])} |")
    for key in ("reply_chars_mean", "reply_chars_median", "reply_chars_p90"):
        if key in l1c["rates"] and key in l1r["rates"]:
            lines.append(f"| {key} | {l1c['rates'][key]:.0f} | {l1r['rates'][key]:.0f} |")
    lines += ["", "## Tool drift vs base", ""]
    d = report.get("drift")
    if not d:
        lines.append("Not provided (`--drift-report`).")
    else:
        lines.append(f"From `{Path(d['report']).name}` ({d['n_tool']} tool items):")
        if (c.get("decoding") or {}).get("temperature"):
            lines.append(
                "(The drift report was scored with greedy decoding, not this candidate's.)"
            )
        lines += ["", "| metric | base | candidate | delta [95% CI] |", "|---|---|---|---|"]
        for m, v in d["metrics"].items():
            lines.append(
                f"| {m} | {_pct(v['a'])} | {_pct(v['b'])} | "
                f"{100 * v['delta']:+.1f} pp [{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}] |"
            )
    lines += ["", "## L2 pairwise (candidate vs reference)", ""]
    l2 = report.get("l2")
    if not l2:
        lines.append("Not run (`--no-judge`).")
    else:
        ci = l2["win_rate_ci95"]
        ci_text = f"[{_pct(ci[0])}, {_pct(ci[1])}]" if ci else "n/a"
        u = l2.get("usage") or {}
        lines += [
            f"- Win rate **{_pct(l2['win_rate'])}** {ci_text} over {l2['n_scored']} scored "
            f"prompts (failed as loss {_pct(l2['win_rate_failed_as_loss'])}, as win "
            f"{_pct(l2['win_rate_failed_as_win'])}); sign test p = "
            f"{'n/a' if l2['sign_test_p'] is None else format(l2['sign_test_p'], '.3g')}.",
            f"- W / T / L: {l2['wins']} / {l2['ties']} / {l2['losses']}; ties: "
            f"{_counts(l2['tie_kinds'])}; identical replies "
            f"{l2['tie_kinds'].get('identical', 0)} of {l2['n_scored']}.",
            f"- Position flip rate {_pct(l2['position_flip_rate'])} (both A {l2['both_a']}, "
            f"both B {l2['both_b']}; slot A takes {_pct(l2.get('position_a_share'))} of decisive "
            f"answers){_bias_text(l2)}; longer reply wins "
            f"{_pct(l2['longer_reply_wins_share'])} of decisive prompts.",
            f"- Complete: {l2['complete']}; selection eligible: {l2['selection_eligible']}; "
            f"failed prompts {l2['failed_prompts']} {l2['failed_verdicts_by_reason']}.",
            f"- Judge: {report['judge']['backend']} `{report['judge']['model']}`, system sha256 "
            f"`{report['judge']['system_sha256'][:16]}`, judge prompt version "
            f"{(report.get('judge_prompt') or {}).get('version', 1)}. Calls this run "
            f"{u.get('calls')} "
            f"(retries {u.get('retries')}), items judged {u.get('items_judged')}, stored "
            f"{u.get('items_stored')}; comparison total {u.get('calls_total')} of "
            f"{select_l2.CALL_CEILING}.",
            f"- Traced in MLflow: {l2['traces']['traced']} of {l2['traces']['verdicts']} calls "
            f"this run (untraced in this comparison: {l2['traces'].get('untraced_total', 0)}); "
            "verdicts reused from the judge store were traced on the eval run that made them"
            + (
                f" (earlier eval runs: {', '.join(map(_code, report['previous_eval_runs']))})."
                if report.get("previous_eval_runs")
                else "."
            ),
            f"- With {l2['n_scored']} scored prompts, differences under about "
            f"{_noise_pp(l2['n_scored']):.0f} pp between candidates are within noise.",
        ]
    if report.get("notes"):
        lines += ["", "## Notes", ""] + [f"- {n}" for n in report["notes"]]
    if report.get("mlflow_run_id"):
        lines += ["", f"MLflow run `{report['mlflow_run_id']}`."]
    return "\n".join(lines) + "\n"


# --- run --------------------------------------------------------------------------------------


def run_select(
    deps: RunDeps,
    opts: SelectOptions,
    log: Log,
    *,
    scorer: Scorer | None = None,
    backend: TraceBackend | None = None,
) -> Result:
    try:
        return _run(deps, opts, log, scorer, backend)
    except (Refused, select_set.SelectionError, select_l2.CapExceeded, JudgeAuthError) as exc:
        return EXIT_REFUSED, {"status": "refused", "error": str(exc)}
    except TrackingServerError as exc:
        return EXIT_REFUSED, {"status": "refused", "error": str(exc)}
    except JudgeLimitReached as exc:
        return EXIT_ERROR, select_l2.paused(exc)
    except (JudgeError, TrackingError) as exc:
        return EXIT_ERROR, {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    except (OSError, ValueError, KeyError) as exc:
        return EXIT_ERROR, {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _request(opts: SelectOptions) -> dict[str, Any]:
    """What a finished comparison covered: a re-run with a different request starts afresh."""
    drift_sha = (
        hashlib.sha256(opts.drift_report.read_bytes()).hexdigest() if opts.drift_report else None
    )
    return {"judge": opts.judge, "drift_sha256": drift_sha}


def _create_eval_run(
    tracker: SelectTracker,
    opts: SelectOptions,
    cand: Side,
    ref: Side,
    manifest: Mapping[str, Any],
    prompt_version: int,
    rendering: Mapping[str, Any],
) -> str:
    tags = {
        **context_tags(),
        "cxv.kind": "eval",
        "cxv.eval": "select",
        "cxv.train.run_id": cand.run_id,
        "cxv.reference.run_id": ref.run_id,
        "cxv.selection_sha256": str(manifest["sha256"]),
    }
    tags.setdefault("cxv.task", TASK)
    tags["cxv.decoding"] = cand.decoding.tag or "greedy"
    if cand.checkpoint:
        tags["cxv.checkpoint"] = cand.checkpoint
    tags["cxv.judge_prompt"] = str(prompt_version)
    tags["cxv.rendering_match"] = _rendering_tag(rendering)
    if ref.human:
        tags["cxv.gold_norm"] = ref.gold_norm or gold_norm.OFF
    for tag, value in (("cxv.sweep", opts.sweep), ("cxv.variant", opts.variant)):
        if value:
            tags[tag] = value
    tracker.experiment_id()
    run = tracker.create_child_run(
        f"select-{cand.label}-vs-{ref.label}", str(cand.state["parent_run_id"]), tags
    )
    tracker.log_params(
        run,
        {
            "selection_file": str(manifest["file"]),
            "selection_sha256": str(manifest["sha256"]),
            "selection_n": str(manifest["n"]),
            "dataset": str(manifest["dataset"]),
            "reference_run": ref.run_id,
            "candidate_adapter": cand.identity,
            "reference_adapter": ref.identity,
            "candidate_decoding": cand.decoding.tag or "greedy",
            **({"candidate_checkpoint": cand.checkpoint} if cand.checkpoint else {}),
            "judge_prompt_version": str(prompt_version),
            **({"gold_norm": ref.gold_norm or gold_norm.OFF} if ref.human else {}),
            **_rendering_params(rendering),
        },
    )
    return run


def _rendering_tag(rendering: Mapping[str, Any]) -> str:
    """``true``, ``equivalent`` or ``overridden``: a mismatch without the flag is refused before
    any eval run."""
    if rendering["match"]:
        return "true"
    return "equivalent" if rendering.get("equivalent") else "overridden"


def _rendering_params(rendering: Mapping[str, Any]) -> dict[str, str]:
    """MLflow params of the check; a value nobody could read is ``unknown`` (as in the summary),
    and the candidate's test file is ``not checked (same dataset)`` when the datasets match."""
    c, s = rendering["candidate"], rendering["selection"]
    same = bool(s.get("dataset_sha")) and (c["dataset_repo"], c["dataset_sha"]) == (
        s.get("dataset_repo"),
        s.get("dataset_sha"),
    )
    test = c.get("test_sha256") or ("not checked (same dataset)" if same else "unknown")
    return {
        "candidate_dataset": f"{c['dataset_repo']}@{c['dataset_sha']} ({c['data_tag']})",
        "candidate_student_system_sha256": str(c["student_system_sha256"] or "unknown"),
        "selection_student_system_sha256": str(s["student_system_sha256"] or "unknown"),
        "candidate_test_sha256": str(test),
        "selection_source_sha256": str(s.get("source_sha256") or "unknown"),
    }


def _save_run_state(path: Path, data: Mapping[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def _judge(
    deps: RunDeps,
    opts: SelectOptions,
    log: Log,
    scorer: Scorer | None,
    backend: TraceBackend,
    eval_run: str,
    prior: Mapping[str, Any],
    items: Sequence[Mapping[str, Any]],
    sides: tuple[Side, Side],
    manifest: Mapping[str, Any],
    on_untraced: Callable[[int], None],
    prompt_version: int,
    skip: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """L2 on every pair but the ``skip`` item ids (gold items excluded by the normalisation)."""
    cand, ref = sides
    if scorer is None:
        scorer, cfg = make_scorer(deps, log)
    else:
        cfg = JudgeConfig(backend="claude_cli", model=deps.settings.cxv_judge_model or "none")
    meta = {
        "backend": cfg.backend,
        "model": cfg.model,
        "system_sha256": select_l2.system_sha256(),
    }
    if prior.get("judge") and prior["judge"] != meta:
        raise Refused(
            f"judge settings changed since this comparison started ({prior['judge']} -> {meta}); "
            "restore them, or remove the comparison's state file to start a new eval run"
        )
    with backend(eval_run) as sink:
        observer = JudgeObserver(
            model=cfg.model,
            backend=cfg.backend,
            rubric_sha=meta["system_sha256"],
            sample=1.0,
            sink=sink,
            prefix="l2",
        )
        try:
            judging = select_l2.judge_pairs(
                [p for p in pairs_of(items, cand, ref) if p.item_id not in skip],
                scorer,
                select_l2.CallLedger(deps.settings.cxv_runs_dir),
                ledger_key(cand, ref),
                observer=observer,
                prompt_version=prompt_version,
            )
        finally:  # also when the judge stops mid-run: its stored verdicts are reused untraced
            on_untraced(max(0, observer.calls - observer.traces))
    report = select_l2.l2_report(
        judging.results, seed=f"select:{manifest['sha256']}", usage=judging.usage()
    )
    report["traces"] = {"verdicts": observer.calls, "traced": observer.traces}
    for w in report["position_warnings"]:
        log(f"warning: position bias: {w}")
    return report, meta


def _run(
    deps: RunDeps,
    opts: SelectOptions,
    log: Log,
    scorer: Scorer | None,
    backend: TraceBackend | None,
) -> Result:
    if opts.candidate == opts.reference and opts.decoding.greedy and not opts.candidate_checkpoint:
        raise Refused("candidate and reference are the same run")
    if opts.gold_norm is not None:
        if opts.reference != HUMAN_REFERENCE:
            raise Refused("--gold-norm applies to --reference human only")
        if opts.gold_norm not in (gold_norm.OFF, *gold_norm.VERSIONS):
            raise Refused(
                f"--gold-norm {opts.gold_norm!r}: use {', '.join(gold_norm.VERSIONS)} or off"
            )
    if opts.judge and opts.judge_backend != CLI_BACKEND:
        raise Refused(
            "--judge-backend claude_cli is required for L2 (owner decision 2026-12-14: selection "
            "judges through the Claude subscription, never the paid API)"
        )
    rows, manifest = select_set.load(opts.selection)
    if opts.reference == HUMAN_REFERENCE:
        ai = sum(r.get("source") in AI_WRITTEN_SOURCES for r in rows)
        if ai:
            raise Refused(f"--reference human: Claude wrote {ai} of the selection's replies")
    root = sel_dir(deps.settings.cxv_runs_dir, manifest)
    cand = _side(deps, "candidate", opts.candidate, root, opts.decoding, opts.candidate_checkpoint)
    if opts.candidate == opts.reference and cand.checkpoint is None and opts.decoding.greedy:
        raise Refused("candidate and reference are the same run")  # checkpoint = the final one
    rendering = rendering_check(deps, cand, manifest, opts.allow_cross_dataset)
    if rendering["overridden"]:
        log("warning: --allow-cross-dataset: " + "; ".join(rendering["problems"]))
    if opts.reference == BASE_REFERENCE:
        ref = _base_side(deps, cand, root)
    elif opts.reference == HUMAN_REFERENCE:
        ref = _human_side(manifest, root)
        ref.gold_norm = resolve_gold_norm(opts, deps.settings.cxv_runs_dir, cand, ref, root, log)
    else:
        ref = _side(deps, "reference", opts.reference, root)
    job_sides = tuple(s for s in (cand, ref) if s.needs_job)
    tracker = cast(SelectTracker, deps.tracker)
    tracker.check_server()
    run_path = root / f"select-{cand.label}-vs-{ref.label}.json"
    prior: dict[str, Any] = json.loads(run_path.read_text()) if run_path.is_file() else {}
    # A comparison keeps the judge prompt it started with: state from before versioning is 1,
    # and so is one with ledger calls but no state (its verdicts were given under version 1).
    if prior:
        prompt_version = int(prior.get("judge_prompt", 1))
    elif select_l2.CallLedger(deps.settings.cxv_runs_dir).made(ledger_key(cand, ref)):
        prompt_version = 1
    else:
        prompt_version = select_l2.PROMPT_VERSION
    request = _request(opts)
    if prior.get("finished") and prior.get("request") == request:
        return EXIT_OK, {**prior["result"], "already_finished": True}
    if prior.get("mlflow_run_id") and prior.get("request") != request:
        # Another request (judge on/off, drift report): a new eval run. An unfinished one is
        # closed as KILLED so its partial L2 can never be read as complete. What belongs to the
        # pair, not the run, carries over: the untraced-call count (its verdicts stay in the
        # judge store and are reused without new traces) and the fixed judge settings.
        old = str(prior["mlflow_run_id"])
        log(f"eval run {old} covered another request: starting a new eval run")
        if not prior.get("finished"):
            try:
                tracker.set_tags(
                    old, {"cxv.select.complete": "false", "cxv.select.superseded": "true"}
                )
                tracker.kill_run_if_running(old)
            except Exception as exc:  # the state moves on; the old run needs a manual close
                log(f"warning: could not close superseded eval run {old}: {exc}")
        prior = {
            "untraced_calls": int(prior.get("untraced_calls", 0)),
            "previous_eval_runs": [*prior.get("previous_eval_runs", []), old],
            **({"judge": prior["judge"]} if prior.get("judge") else {}),
        }
    prior["judge_prompt"] = prompt_version
    eval_run = prior.get("mlflow_run_id")
    root.mkdir(parents=True, exist_ok=True)
    if not eval_run:
        eval_run = _create_eval_run(tracker, opts, cand, ref, manifest, prompt_version, rendering)
        prior = {**prior, "mlflow_run_id": eval_run, "request": request}
        _save_run_state(run_path, prior)
    with _submit_lock(root):
        for side in job_sides:
            submit_replies(deps, side, opts.selection, manifest, eval_run, log)
    jobs = {s.role: s.job_id for s in job_sides}
    if not opts.wait:
        pending = {s.role: _job_status(deps, str(s.job_id)) for s in job_sides}
        if any(st != DONE for st in pending.values()):
            return EXIT_OK, {
                "status": "submitted",
                "jobs": jobs,
                "mlflow_run_id": eval_run,
                "hint": "re-run the same command once the jobs are done",
            }
    statuses = wait_jobs(deps, job_sides, log)
    if any(st != DONE for st in statuses.values()):
        with suppress(Exception):
            tracker.set_tags(eval_run, {"cxv.failure": f"replies jobs {statuses}"[:500]})
        return EXIT_ERROR, {"status": "jobs_failed", "jobs": statuses, "mlflow_run_id": eval_run}
    items = load_replies(cand)
    norm: gold_norm.Normalised | None = None
    raw_ref: list[str] | None = None
    if ref.human:
        ref.replies = [str(it.get("reference") or "") for it in items]
        if not all(r.strip() for r in ref.replies):
            raise Refused("a selection row has no gold human reply to compare with")
        if ref.gold_norm:
            raw_ref = ref.replies
            norm = gold_norm.apply(items, raw_ref, ref.gold_norm)
            ref.replies = norm.replies
            log(
                f"gold normalisation {ref.gold_norm}: {norm.n_changed} replies changed, "
                f"{len(norm.excluded)} excluded from L2"
            )
    elif [it["id"] for it in load_replies(ref)] != [it["id"] for it in items]:
        raise Refused("reference replies do not match the selection items")
    l1_cand = select_l1.l1_report(items, cand.replies)
    l1_ref = select_l1.l1_report(items, raw_ref or ref.replies)  # the gold as written
    assert cand.adapter is not None
    drift = drift_summary(opts.drift_report, cand.adapter) if opts.drift_report else None
    l2_report: dict[str, Any] | None = None
    judge_meta: dict[str, Any] = {}
    if opts.judge:

        def on_untraced(n: int) -> None:
            prior["untraced_calls"] = int(prior.get("untraced_calls", 0)) + n
            _save_run_state(run_path, prior)

        l2_report, judge_meta = _judge(
            deps, opts, log, scorer, backend or real_backend(deps), eval_run, prior, items,
            (cand, ref), manifest, on_untraced, prompt_version,
            frozenset(norm.excluded) if norm else frozenset(),
        )  # fmt: skip
        prior["judge"] = judge_meta
        l2_report["traces"]["untraced_total"] = int(prior.get("untraced_calls", 0))
        _save_run_state(run_path, prior)
    report: dict[str, Any] = {
        "kind": "sweep_selection",
        "task": TASK,
        "selection": {k: manifest[k] for k in SELECTION_KEYS},
        "candidate": _side_doc(cand),
        "reference": _side_doc(ref),
        "sweep": opts.sweep,
        "variant": opts.variant,
        "l1": {"candidate": l1_cand, "reference": l1_ref},
        "drift": drift,
        "l2": l2_report,
        "judge": judge_meta,
        "judge_prompt": {"version": prompt_version},
        "rendering": rendering,
        "gold_norm": (norm.doc() if norm else {"version": gold_norm.OFF}) if ref.human else None,
        "notes": list(opts.notes),
        "mlflow_run_id": eval_run,
        "previous_eval_runs": list(prior.get("previous_eval_runs", [])),
    }
    traced_all = int(prior.get("untraced_calls", 0)) == 0
    done = l2_report is None or (l2_report["selection_eligible"] and traced_all)
    report["status"] = "finished" if done else "incomplete"
    metrics = {
        **select_l1.l1_metrics(l1_cand, "l1.cand."),
        **select_l1.l1_metrics(l1_ref, "l1.ref."),
        **(select_l2.l2_metrics(l2_report) if l2_report else {}),
    }
    if norm:
        metrics["l2.gold_norm.changed"] = float(norm.n_changed)
        metrics["l2.gold_norm.excluded"] = float(len(norm.excluded))
        for reason, count in norm.doc()["excluded_by_reason"].items():
            metrics[f"l2.gold_norm.excluded.{reason}"] = float(count)
    if l2_report:
        metrics["l2.traces.traced"] = float(l2_report["traces"]["traced"])
        metrics["l2.traces.verdicts"] = float(l2_report["traces"]["verdicts"])
    if drift:
        for m, v in drift["metrics"].items():
            metrics[f"drift.{m}.delta"] = float(v["delta"])
            metrics[f"drift.{m}.candidate"] = float(v["b"])
    md = summary_md(report)
    tracker.log_metrics(eval_run, metrics)
    tracker.log_dict(eval_run, report, "select/report.json")
    tracker.log_text(eval_run, md, "select/summary.md")
    out_dir = opts.out_dir or root
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"select-{cand.label}-vs-{ref.label}.md"
    md_path.write_text(md, encoding="utf-8")
    tags = {"cxv.select.complete": "true" if done else "false", "cxv.failure": "none"}
    tags |= {f"cxv.{s.role}.infer_job": str(s.job_id) for s in job_sides}
    if drift:
        tags["cxv.drift.report_sha256"] = drift["report_sha256"]
    if judge_meta:
        tags |= {f"cxv.judge.{k}": str(v) for k, v in judge_meta.items()}
    tags["cxv.rendering_match"] = _rendering_tag(rendering)
    # An eval run created before the rendering check (resumed now) lacks its params; MLflow
    # refuses to change a logged param, so a run that already has them keeps them. One call per
    # param: a conflict on one (an old value) does not drop the others.
    for key, value in _rendering_params(rendering).items():
        with suppress(Exception):
            tracker.log_params(eval_run, {key: value})
    if l2_report:
        tags["cxv.l2.position_warning"] = "; ".join(l2_report["position_warnings"]) or "none"
    tracker.set_tags(eval_run, tags)
    result: dict[str, Any] = {
        "status": report["status"],
        "summary": str(md_path),
        "mlflow_run_id": eval_run,
        "previous_eval_runs": report["previous_eval_runs"],
    }
    if not done:
        if not traced_all:
            result["error"] = (
                f"{prior['untraced_calls']} judge calls were not traced in MLflow (see the log): "
                "this comparison cannot be used for selection"
            )
        return EXIT_ERROR, result
    tracker.finish_run_if_running(eval_run)
    _save_run_state(run_path, {**prior, "finished": True, "request": request, "result": result})
    return EXIT_OK, result


SELECTION_KEYS: Final = (
    "file", "sha256", "n", "per_source", "dataset", "source_file", "source_sha256", "seed",
)  # fmt: skip


def _side_doc(side: Side) -> dict[str, Any]:
    return {
        "run_id": side.run_id,
        "label": side.label,
        "identity": side.identity,
        "decoding": dataclasses.asdict(side.decoding),
        "checkpoint": side.checkpoint,
        "adapter": str(side.adapter) if side.adapter else None,
        "base": side.is_base,
        "human": side.human,
        "gold_norm": side.gold_norm,
        "infer_job": side.job_id,
        "infer_params": side.params,
    }


__all__ = [
    "BASE_REFERENCE",
    "HUMAN_REFERENCE",
    "SelectOptions",
    "ledger_key",
    "drift_summary",
    "run_select",
    "sel_dir",
    "summary_md",
]
