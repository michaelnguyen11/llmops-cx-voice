"""`cxv publish` (task 5.1, FR-P1, FR-P2): merge the `candidate` adapter and push it as tag `vK`.

Flow: preconditions (exit 3), resolve the candidate, download its adapter at the exact train-push
commit, queue ``swift export --merge_lora`` (swift image), stage ``adapter/`` + ``merged/`` +
``README.md``, ONE Hub commit on the model repo plus tag ``vK``, then MLflow version tags
``hub_tag`` / ``hub_model_revision`` and a ``publish-vK`` run. Aliases are never set here.

ms-swift facts at the pinned commit 93e0f54 (read from the swift image's installed source):
``swift export`` takes ``--output_dir`` (``swift/arguments/export_args.py:54``), ``--merge_lora``
(:106, suffix ``-merged`` only without ``--output_dir``) and ``--exist_ok`` (:87, default False: an
existing ``output_dir`` raises ``FileExistsError`` :120-121, so a stale merged directory is removed
before a new export). ``--push_to_hub`` is never used: it uploads one directory to the repo root
without a tag and ``--hub_private_repo`` defaults to false (``export_args.py:80,83``; spec §1).
``--safe_serialization`` (default True) and ``--max_shard_size`` come from
``swift/arguments/merge_args.py:22-23``. The merge (``swift/pipelines/export/merge_lora.py:28-80``)
saves the weights and, through ``save_checkpoint`` (``swift/model/utils.py:297-336``), copies only
``args.json``, ``preprocessor_config.json`` and the ``additional_saved_files`` from the adapter
directory: ``lineage.json`` and ``resolved.yaml`` stay in ``adapter/`` and are not in ``merged/``.

Resume: a small ``state.json`` next to the work directory records the chosen tag, the export job,
the Hub commit and what is done, so a rerun continues where the last one stopped. The work
directory is under ``<CXV_CACHE_DIR>/container/publish/<version>/``: that is the host side of the
``/cx-cache`` mount of the swift image (``ops/launcher.py``), the only cache directory a job sees.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal, Protocol

import yaml

from cx_voice.common.env import CONTEXT_ENV, Settings, context_tags
from cx_voice.common.tracking import (
    PromotionRefused,
    TrackingError,
    TrackingServerError,
    VersionInfo,
)
from cx_voice.data.grounded_publish import check_approvable
from cx_voice.data.publish_errors import PublishRefused
from cx_voice.eval.output_filter import FILTER_VERSION, MIN_CERTIFIED_FILTER_VERSION
from cx_voice.ops.launcher import (
    CONTAINER_CACHE,
    HOST_CONTAINER_CACHE_SUBDIR,
    capture_job_vars,
    git_state,
)
from cx_voice.ops.queue import CANCELLED, DONE, FAILED, QUEUED, RUNNING, Job
from cx_voice.publish.card import CardInfo, render_card

EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 3
Result = tuple[int, dict[str, Any]]
RepoType = Literal["dataset", "model"]

DEFAULT_TASK = "5.1"
CANDIDATE = "candidate"
STATE_FILE = "state.json"
VERSION_TAG = re.compile(r"^v(\d+)$")  # model-repo version tags; v3b-like and *-approved ignored
BUILD_VERSION_TAG = "dataset_version"  # build-run tag `cxv data build` sets (publish.py)
PROVISIONAL_TAG = "cxv.eval_provisional"  # build-run tag of a provisional grounded eval
DATASET_REPO_TAG = "dataset_repo"  # optional build-run tag naming the dataset repo
TRAIN_RUN_TAG = "cxv.train.run_id"  # version tag (gate) and register-run tag (register_version)
ADAPTER_PATH_TAG = "cxv.adapter_path"  # version tag set by the gate: runs/<train_run_id>
FILTER_VERSION_TAG = "cxv.filter_version"  # version tag set by the gate: certified filter version
GATE_RUN_TAG = "cxv.gate.run_id"  # version tag set by the gate; report at gate/report.json
REPLACED_TOP_LEVEL = ("adapter/", "merged/", "README.md")  # a new vK replaces these, keeps runs/
SKIP_ADAPTER_FILES = frozenset({"README.md"})  # the train README is replaced by the model card
POLL_S = 5.0
FILTER_RE: Final = re.compile(r"of-(\d+)")
GATE_RUN_RE: Final = re.compile(r"[0-9A-Za-z][0-9A-Za-z_.-]*")


class Refused(Exception):
    """A precondition failed (exit 3). The message goes into the JSON output."""


class ExportError(Exception):
    """The export job or its output is unusable (exit 1)."""


class TrackerLike(Protocol):
    def check_server(self, timeout_s: int = 10) -> None: ...
    def get_alias(self, base: str, alias: str) -> str | None: ...
    def check_promotable(self, base: str, version: str, alias: str) -> None: ...
    def get_version(self, base: str, version: str) -> VersionInfo: ...
    def find_versions_by_tag(self, base: str, key: str, value: str) -> list[int]: ...
    def set_version_tags(self, base: str, version: str, tags: Mapping[str, str]) -> None: ...
    def get_run_tags(self, run_id: str) -> dict[str, str]: ...
    def find_run_by_tag(self, key: str, value: str) -> str | None: ...
    def experiment_id(self) -> str: ...
    def create_child_run(
        self, name: str, parent_run_id: str | None = None, tags: Mapping[str, str] | None = None
    ) -> str: ...
    def set_tags(self, run_id: str, tags: Mapping[str, str]) -> None: ...
    def log_params(self, run_id: str, params: Mapping[str, str]) -> None: ...
    def log_text(self, run_id: str, text: str, artifact_file: str) -> None: ...
    def log_dict(self, run_id: str, data: Mapping[str, Any], artifact_file: str) -> None: ...
    def finish_run_if_running(self, run_id: str) -> bool: ...
    def fail_run_if_running(self, run_id: str) -> bool: ...


class HubLike(Protocol):
    def repo_exists(self, repo_id: str, repo_type: RepoType) -> bool: ...
    def is_private(self, repo_id: str, repo_type: RepoType) -> bool: ...
    def commit_title(self, repo_id: str, repo_type: RepoType, revision: str) -> str: ...
    def list_tags(self, repo_id: str, repo_type: RepoType) -> list[str]: ...
    def list_files(self, repo_id: str, repo_type: RepoType, revision: str) -> list[str]: ...
    def resolve_revision(self, repo_id: str, repo_type: RepoType, revision: str) -> str: ...
    def read_file(self, repo_id: str, repo_type: RepoType, path: str, revision: str) -> bytes: ...
    def download_snapshot(
        self,
        repo_id: str,
        repo_type: RepoType,
        revision: str,
        local_dir: Path,
        allow_patterns: list[str] | None = None,
    ) -> Path: ...
    def commit_files(
        self,
        repo_id: str,
        repo_type: RepoType,
        folder: Path,
        add: list[str],
        delete: list[str],
        message: str,
        parent_commit: str | None = None,
    ) -> str: ...
    def create_tag(
        self, repo_id: str, repo_type: RepoType, tag: str, revision: str | None = None
    ) -> None: ...


class QueueLike(Protocol):
    def submit(
        self,
        command: list[str],
        image: str | None = None,
        env: Mapping[str, str] | None = None,
        max_seconds: float | None = None,
    ) -> Job: ...
    def status(self, job_id: str) -> Job: ...
    def cancel(self, job_id: str) -> Job: ...


@dataclass
class PublishDeps:
    settings: Settings
    hub: HubLike
    tracker: TrackerLike
    queue: QueueLike
    repo: Path
    base_name: str
    environ: Mapping[str, str]
    git: Callable[[Path], tuple[str, bool]] = git_state
    sleep: Callable[[float], None] = time.sleep
    now: Callable[[], datetime] = lambda: datetime.now(UTC)
    poll_s: float = POLL_S

    @property
    def model_repo(self) -> str:
        return f"{self.settings.hf_org}/cx-voice-{self.base_name}"

    def work_dir(self, version: str) -> Path:
        """Host work directory of a version; ``container_path`` maps it into the swift image."""
        return self.settings.cxv_cache_dir / HOST_CONTAINER_CACHE_SUBDIR / "publish" / version

    def container_path(self, host: Path) -> str:
        root = self.settings.cxv_cache_dir / HOST_CONTAINER_CACHE_SUBDIR
        return f"{CONTAINER_CACHE}/{host.relative_to(root).as_posix()}"


@dataclass(frozen=True)
class PublishOptions:
    wait: bool = True
    session: str | None = None
    task: str | None = None
    pr: str | None = None


@dataclass(frozen=True)
class Candidate:
    """The `candidate` version resolved to its adapter on the Hub.

    Shape confirmed by the gate session (task 4.4): version tags ``hub_repo``, ``hub_revision``
    (the train push commit), ``config_hash``, ``cxv.train.run_id``, ``cxv.adapter_path``
    (``runs/<train_run_id>``, read, never rebuilt), ``cxv.filter_version`` and ``cxv.gate.run_id``;
    no ``hub_tag`` before publish. The register run also carries ``cxv.train.run_id`` (fallback
    when the version tag is absent). ``resolve_candidate`` is the only place that reads this shape.
    """

    version: str
    hub_repo: str
    hub_revision: str
    train_run_id: str
    register_run_id: str | None
    adapter_path: str
    filter_version: str | None
    gate_run_id: str | None
    tags: Mapping[str, str]


@dataclass(frozen=True)
class DatasetInfo:
    repo: str
    revision: str
    tag: str | None
    approved: bool  # vN-approved exists AND resolves to ``revision``
    licenses: Mapping[str, Sequence[str]]
    manifest: Mapping[str, Any]
    lineage_clean: bool  # lineage.json: approved, not experiment-only, not partial


# --- entry point ------------------------------------------------------------------------------


def run_publish(
    deps: PublishDeps, opts: PublishOptions, log: Callable[[str], None] = lambda _m: None
) -> Result:
    """Publish the `candidate` version. Exit 0 published, already published or submitted
    (``--no-wait``); 1 error (export failed, Hub or MLflow error); 3 a precondition refused."""
    try:
        return _publish(deps, opts, log)
    except (Refused, PromotionRefused, TrackingServerError) as exc:
        return EXIT_REFUSED, {"status": "refused", "error": str(exc)}
    except TrackingError as exc:
        return EXIT_ERROR, {"status": "error", "error": str(exc)}
    except Exception as exc:  # Hub or disk failure: report without the token
        token = deps.settings.hf_token.get_secret_value()
        msg = str(exc).replace(token, "***") if token else str(exc)
        return EXIT_ERROR, {"status": "error", "error": f"{type(exc).__name__}: {msg}"[:500]}


def _publish(deps: PublishDeps, opts: PublishOptions, log: Callable[[str], None]) -> Result:
    base, tracker = deps.base_name, deps.tracker
    tracker.check_server()
    version = tracker.get_alias(base, CANDIDATE)
    if version is None:
        raise Refused(f"no '{CANDIDATE}' alias on cx-voice-{base}: run `cxv gate run` first")
    tracker.check_promotable(base, version, CANDIDATE)
    if not deps.hub.repo_exists(deps.model_repo, "model"):
        raise Refused(f"model repo {deps.model_repo} does not exist and cxv never creates it")
    if not deps.hub.is_private(deps.model_repo, "model"):
        raise Refused(
            f"model repo {deps.model_repo} is not private: cxv publishes only to a private repo"
        )
    hub_tags = deps.hub.list_tags(deps.model_repo, "model")
    info = tracker.get_version(base, version)
    done = already_published(deps, info, hub_tags)
    if done is not None:
        return EXIT_OK, done
    _, dirty = deps.git(deps.repo)
    if dirty:
        raise Refused("git tree is not clean: a release run needs a clean tree (commit or stash)")
    cand = resolve_candidate(deps, info)
    dataset = dataset_info(deps, cand)
    check_not_provisional(deps, dataset)
    check_dataset_approved(dataset)
    work = deps.work_dir(version)
    work.mkdir(parents=True, exist_ok=True)
    state = load_state(work)
    state["version"] = version
    choose_tag(deps, state, hub_tags)
    _check_tag_free(deps, version, str(state["tag"]))  # before any Hub write
    return _steps(deps, opts, log, cand, dataset, work, state)


def already_published(deps: PublishDeps, info: VersionInfo, hub_tags: Sequence[str]) -> Any:
    """``{"status": "already_published", ...}`` when the version has ``hub_tag``, that tag exists
    in the model repo and names ``hub_model_revision`` (refused when it names another commit);
    else ``None``."""
    tag = info.tags.get("hub_tag")
    if not tag or tag not in hub_tags:
        return None
    have = deps.hub.resolve_revision(deps.model_repo, "model", tag)
    recorded = info.tags.get("hub_model_revision")
    if have != recorded:
        raise Refused(
            f"Hub tag {tag} is on {have[:12]} but version {info.version} records "
            f"hub_model_revision={(recorded or 'none')[:12]}: not touching it "
            "(docs/runbooks/publish.md)"
        )
    return {
        "status": "already_published",
        "version": info.version,
        "tag": tag,
        "commit": info.tags.get("hub_model_revision"),
        "model_repo": deps.model_repo,
    }


# --- candidate ---------------------------------------------------------------------------------


def resolve_candidate(deps: PublishDeps, info: VersionInfo) -> Candidate:
    """Hub coordinates and train run of a registry version (see ``Candidate`` for the assumed
    tag shape). Refuses when a tag is missing or the version lives in another repo."""
    repo, revision = info.tags.get("hub_repo"), info.tags.get("hub_revision")
    if not repo or not revision:
        raise Refused(f"version {info.version} has no hub_repo / hub_revision tags")
    if repo != deps.model_repo:
        raise Refused(f"version {info.version} is in {repo}, not in {deps.model_repo}")
    train_run = info.tags.get(TRAIN_RUN_TAG)
    if not train_run and info.run_id:  # fallback: the register run's own tag
        train_run = deps.tracker.get_run_tags(info.run_id).get(TRAIN_RUN_TAG)
    if not train_run:
        raise Refused(f"version {info.version} has no {TRAIN_RUN_TAG} tag")
    adapter_path = info.tags.get(ADAPTER_PATH_TAG)
    if not adapter_path:
        raise Refused(f"version {info.version} has no {ADAPTER_PATH_TAG} tag (set by the gate)")
    gate_filter, gate_run = _gate_evidence(info)
    return Candidate(
        info.version,
        repo,
        revision,
        train_run,
        info.run_id,
        adapter_path,
        gate_filter,
        gate_run,
        dict(info.tags),
    )


def filter_number(version: str) -> int | None:
    """``of-7`` -> 7; ``None`` when not of that form."""
    m = FILTER_RE.fullmatch(version)
    return int(m[1]) if m else None


def _gate_evidence(info: VersionInfo) -> tuple[str, str]:
    """The gate's filter version and run id; refuses when one is missing or malformed, below the
    certified floor, or above the filter this code serves behind."""
    gate_filter = info.tags.get(FILTER_VERSION_TAG)
    gate_run = info.tags.get(GATE_RUN_TAG)
    if not gate_filter or filter_number(gate_filter) is None:
        raise Refused(
            f"version {info.version} has no valid {FILTER_VERSION_TAG} tag "
            f"(got {gate_filter!r}; expected of-<N>): it has no gate evidence"
        )
    if not gate_run or not GATE_RUN_RE.fullmatch(gate_run):
        raise Refused(f"version {info.version} has no valid {GATE_RUN_TAG} tag (got {gate_run!r})")
    certified, floor, current = (
        filter_number(gate_filter),
        filter_number(MIN_CERTIFIED_FILTER_VERSION),
        filter_number(FILTER_VERSION),
    )
    assert certified is not None and floor is not None and current is not None
    if certified < floor:
        raise Refused(
            f"gate certified with filter {gate_filter}, below the minimum "
            f"{MIN_CERTIFIED_FILTER_VERSION}: rerun `cxv gate run`"
        )
    if current < certified:
        raise Refused(
            f"gate certified with filter {gate_filter} but this code serves behind "
            f"{FILTER_VERSION} (older than certified)"
        )
    return gate_filter, gate_run


def dataset_info(deps: PublishDeps, cand: Candidate) -> DatasetInfo:
    """Dataset of the candidate from the adapter's ``lineage.json``: its ``vN`` tag, whether
    ``vN-approved`` names the same commit, the lineage approval flags and the dataset manifest
    (refused when unreadable: provisional status and licences come from it)."""
    raw = deps.hub.read_file(
        cand.hub_repo, "model", f"{cand.adapter_path}/lineage.json", cand.hub_revision
    )
    lineage = json.loads(raw)
    if not isinstance(lineage, dict):
        raise Refused(f"{cand.adapter_path}/lineage.json is not a JSON object")
    repo, revision = str(lineage["dataset_repo"]), str(lineage["dataset_revision"])
    tags = deps.hub.list_tags(repo, "dataset")
    same = [
        t
        for t in tags
        if VERSION_TAG.fullmatch(t) and deps.hub.resolve_revision(repo, "dataset", t) == revision
    ]
    tag = max(same, key=lambda t: int(t[1:])) if same else None
    approved = (
        tag is not None
        and f"{tag}-approved" in tags
        and deps.hub.resolve_revision(repo, "dataset", f"{tag}-approved") == revision
    )
    try:
        manifest = json.loads(deps.hub.read_file(repo, "dataset", "manifest.json", revision))
    except Exception as exc:
        raise Refused(
            f"cannot read manifest.json of {repo}@{revision[:12]}: provisional status unknown "
            f"({type(exc).__name__})"
        ) from None
    if not isinstance(manifest, dict):
        raise Refused(f"manifest.json of {repo}@{revision[:12]} is not a JSON object")
    licenses = manifest.get("licenses", {})
    return DatasetInfo(
        repo,
        revision,
        tag,
        approved,
        licenses if isinstance(licenses, dict) else {},
        manifest,
        lineage_clean(lineage),
    )


def lineage_clean(lineage: Mapping[str, Any]) -> bool:
    """Same rule as ``cx_voice.train.run._adapter_lineage_clean`` (not imported: it takes the
    training deps): approved data, not experiment-only, not partial."""
    return (
        lineage.get("dataset_approved") is True
        and lineage.get("experiment_only") is not True
        and lineage.get("dataset_partial") is not True
    )


def check_dataset_approved(dataset: DatasetInfo) -> None:
    """Refuse an adapter whose lineage is not clean or whose dataset commit has no ``vN-approved``
    tag on that very commit (an approval of another commit does not count)."""
    if not dataset.lineage_clean:
        raise Refused(
            "the adapter's lineage.json is not clean (needs dataset_approved true, and neither "
            "experiment_only nor dataset_partial)"
        )
    if not dataset.approved:
        raise Refused(
            f"dataset {dataset.repo}@{dataset.revision[:12]} is not approved: "
            f"{dataset.tag}-approved must exist and name that commit"
        )


def check_not_provisional(deps: PublishDeps, dataset: DatasetInfo) -> None:
    """Refuse a candidate whose dataset has no final grounded eval (spec §2.4 Grounded eval
    freeze): ``check_approvable`` on the Hub manifest and the tags of the build run, with no
    override. The build run is the one the manifest names (``build.mlflow_run_id``); without it,
    the newest run tagged with the dataset version must carry ``dataset_repo`` equal to the
    dataset's repo. Fail closed on any lookup that fails or does not match.
    """
    if dataset.tag is None:
        raise Refused(
            f"cannot tell whether the grounded eval is provisional: dataset commit "
            f"{dataset.revision[:12]} of {dataset.repo} has no vN tag"
        )
    run_id, run_tags = _build_run(deps, dataset, dataset.tag)
    if run_tags.get(PROVISIONAL_TAG) == "true":  # also for a manifest without build.grounded
        raise Refused(f"build run {run_id} has {PROVISIONAL_TAG}=true: a provisional eval")
    try:
        check_approvable(dataset.manifest, run_tags)
    except PublishRefused as exc:
        raise Refused(f"build run {run_id} of dataset {dataset.tag}: {exc}") from None


def _build_run(deps: PublishDeps, dataset: DatasetInfo, tag: str) -> tuple[str, dict[str, str]]:
    build = dataset.manifest.get("build")
    named = build.get("mlflow_run_id") if isinstance(build, dict) else None
    if isinstance(named, str) and named:
        tags = deps.tracker.get_run_tags(named)
        if tags.get(BUILD_VERSION_TAG) != tag:
            raise Refused(
                f"build run {named} named by the manifest is not tagged {BUILD_VERSION_TAG}={tag}"
            )
        return named, tags
    run_id = deps.tracker.find_run_by_tag(BUILD_VERSION_TAG, tag)
    if run_id is None:
        raise Refused(f"no MLflow build run tagged {BUILD_VERSION_TAG}={tag}")
    tags = deps.tracker.get_run_tags(run_id)
    if tags.get(DATASET_REPO_TAG) != dataset.repo:
        raise Refused(
            f"build run {run_id} ({BUILD_VERSION_TAG}={tag}) is not shown to belong to "
            f"{dataset.repo}: the manifest names no build run and the run has no matching "
            f"{DATASET_REPO_TAG} tag"
        )
    return run_id, tags


# --- state -------------------------------------------------------------------------------------


def load_state(work: Path) -> dict[str, Any]:
    path = work / STATE_FILE
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def save_state(work: Path, state: Mapping[str, Any]) -> None:
    tmp = work / f"{STATE_FILE}.tmp"
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, work / STATE_FILE)


def next_tag(tags: Sequence[str]) -> str:
    """Next integer ``v\\d+`` tag: ``v1`` when there is none; ``v3b`` and ``v3-approved`` do not
    count."""
    nums = [int(m[1]) for t in tags if (m := VERSION_TAG.fullmatch(t))]
    return f"v{max(nums, default=0) + 1}"


def choose_tag(deps: PublishDeps, state: dict[str, Any], hub_tags: Sequence[str]) -> None:
    """Keep the tag of an interrupted publish while it is still free (or already ours: its commit
    is recorded); otherwise take the next free one."""
    tag = state.get("tag")
    if tag and (state.get("commit") or tag not in hub_tags):
        return
    state["tag"] = next_tag(hub_tags)
    if state.get("run_id"):  # the run of the old tag ends FAILED, not RUNNING forever
        _note_failure(
            deps, str(state["run_id"]), f"tag {tag} is taken: publishing as {state['tag']}"
        )
    state.pop("run_id", None)
    save_state(deps.work_dir(str(state["version"])), state)


def _check_tag_free(deps: PublishDeps, version: str, tag: str) -> None:
    """Refuse before any Hub write when another registry version already carries ``hub_tag=tag``."""
    others = deps.tracker.find_versions_by_tag(deps.base_name, "hub_tag", tag)
    if any(str(v) != version for v in others):
        raise Refused(
            f"another registry version already carries hub_tag={tag} (docs/runbooks/publish.md, "
            "Tag taken by another version)"
        )


# --- steps -------------------------------------------------------------------------------------


def _steps(
    deps: PublishDeps,
    opts: PublishOptions,
    log: Callable[[str], None],
    cand: Candidate,
    dataset: DatasetInfo,
    work: Path,
    state: dict[str, Any],
) -> Result:
    tag = str(state["tag"])
    run_id = _ensure_run(deps, opts, work, state, cand)
    try:
        if not state.get("commit"):
            resolved = _ensure_adapter(deps, log, cand, work, state)
            if not _ensure_export(deps, opts, log, cand, resolved, work, state):
                return EXIT_OK, _ids(state, cand, "submitted")
            _commit(deps, log, cand, dataset, work, state)
        _ensure_hub_tag(deps, work, state)
        _record_mlflow(deps, cand, work, state)
    except ExportError as exc:
        _fail_run(deps, work, state, str(exc), drop_job=True)
        return EXIT_ERROR, {"status": "failed", "error": str(exc), **_ids(state, cand, "failed")}
    except KeyboardInterrupt:  # the job keeps running; the run stays open for the resume
        return EXIT_ERROR, {
            "status": "interrupted",
            "hint": "the export job keeps running; rerun `cxv publish` to resume",
            **_ids(state, cand, "interrupted"),
        }
    except BaseException as exc:
        _fail_run(deps, work, state, f"{type(exc).__name__}: {exc}", drop_job=False)
        raise
    deps.tracker.finish_run_if_running(run_id)
    return EXIT_OK, {**_ids(state, cand, "published"), "tag": tag}


def _ids(state: Mapping[str, Any], cand: Candidate, status: str) -> dict[str, Any]:
    return {
        "status": status,
        "version": cand.version,
        "tag": state.get("tag"),
        "commit": state.get("commit"),
        "run_id": state.get("run_id"),
        "job_id": state.get("export_job_id"),
    }


def _context(deps: PublishDeps, opts: PublishOptions) -> dict[str, str]:
    """``cxv.session`` / ``cxv.task`` / ``cxv.pr``: env, overridden by options; task default 5.1."""
    ctx = context_tags(deps.environ)
    for tag, value in (("cxv.session", opts.session), ("cxv.task", opts.task), ("cxv.pr", opts.pr)):
        if value:
            ctx[tag] = value
    ctx.setdefault("cxv.task", DEFAULT_TASK)
    return ctx


def _ensure_run(
    deps: PublishDeps, opts: PublishOptions, work: Path, state: dict[str, Any], cand: Candidate
) -> str:
    """The ``publish-<vK>`` run, created once and kept in ``state.json`` for a resume."""
    if state.get("run_id"):
        return str(state["run_id"])
    deps.tracker.experiment_id()  # the configured experiment, never Default
    tags = {
        **_context(deps, opts),
        "cxv.kind": "publish",
        "cxv.publish.version": cand.version,
        "cxv.publish.tag": str(state["tag"]),
    }
    state["run_id"] = deps.tracker.create_child_run(f"publish-{state['tag']}", None, tags)
    state["context"] = {k: v for k, v in tags.items() if k in CONTEXT_ENV.values()}
    save_state(work, state)
    return str(state["run_id"])


def _note_failure(deps: PublishDeps, run_id: str, why: str) -> None:
    for call in (
        lambda: deps.tracker.set_tags(run_id, {"cxv.failure": why[:500]}),
        lambda: deps.tracker.fail_run_if_running(run_id),
    ):
        with suppress(Exception):  # the original error matters more
            call()


def _fail_run(
    deps: PublishDeps, work: Path, state: dict[str, Any], why: str, *, drop_job: bool
) -> None:
    """End the run FAILED; the next run starts a new one. ``drop_job``: the export job is
    unusable, so the next run also submits a new one."""
    _note_failure(deps, str(state["run_id"]), why)
    state.pop("run_id", None)
    if drop_job:
        state.pop("export_job_id", None)
        state.pop("export_done", None)
    save_state(work, state)


def _ensure_adapter(
    deps: PublishDeps,
    log: Callable[[str], None],
    cand: Candidate,
    work: Path,
    state: dict[str, Any],
) -> dict[str, Any]:
    """Download ``runs/<id>/`` at the train-push commit to ``<work>/adapter``; return its
    ``resolved.yaml`` (the base ``model`` and ``model_revision``)."""
    adapter = work / "adapter"
    if state.get("adapter_revision") != cand.hub_revision or not adapter.is_dir():
        log(f"downloading {cand.adapter_path} at {cand.hub_revision[:12]}")
        shutil.rmtree(adapter, ignore_errors=True)
        dl = work / "download"
        shutil.rmtree(dl, ignore_errors=True)
        deps.hub.download_snapshot(
            cand.hub_repo, "model", cand.hub_revision, dl, [f"{cand.adapter_path}/*"]
        )
        src = dl / cand.adapter_path
        if not src.is_dir():
            raise Refused(f"no folder {cand.adapter_path} in {cand.hub_repo}@{cand.hub_revision}")
        shutil.move(str(src), str(adapter))
        shutil.rmtree(dl, ignore_errors=True)
        state["adapter_revision"] = cand.hub_revision
        save_state(work, state)
    return _read_resolved(adapter)


def _read_resolved(adapter: Path) -> dict[str, Any]:
    path = adapter / "resolved.yaml"
    if not path.is_file():
        raise Refused(f"adapter has no resolved.yaml: cannot tell its base model ({path})")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("model") or not data.get("model_revision"):
        raise Refused("resolved.yaml has no model / model_revision: cannot export the adapter")
    return data


def export_argv(adapter: str, model: str, revision: str, merged: str) -> list[str]:
    """The ``swift export`` argv (cited flags: module docstring). No ``--push_to_hub``."""
    return [
        "swift", "export",
        "--adapters", adapter,
        "--model", model,
        "--model_revision", revision,
        "--use_hf", "true",
        "--merge_lora", "true",
        "--output_dir", merged,
    ]  # fmt: skip


def merged_ok(merged: Path) -> bool:
    """A complete merge: ``config.json`` and at least one ``*.safetensors`` file; with a
    ``model.safetensors.index.json``, every shard its ``weight_map`` names."""
    if not (merged / "config.json").is_file() or not any(merged.glob("*.safetensors")):
        return False
    index = merged / "model.safetensors.index.json"
    if not index.is_file():
        return True
    try:
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        shards = {str(v) for v in weight_map.values()}
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return False
    return bool(shards) and all((merged / n).is_file() for n in shards)


def _ensure_export(
    deps: PublishDeps,
    opts: PublishOptions,
    log: Callable[[str], None],
    cand: Candidate,
    resolved: Mapping[str, Any],
    work: Path,
    state: dict[str, Any],
) -> bool:
    """True once ``<work>/merged`` is complete; False when the job was only submitted
    (``--no-wait``). A failed or cancelled earlier job is resubmitted."""
    merged = work / "merged"
    if state.get("export_done") and merged_ok(merged):
        return True
    job = _current_job(deps, state)
    if job is None:
        job = _submit_export(deps, log, resolved, work, state)
    if job.status in (QUEUED, RUNNING):
        if not opts.wait:
            return False
        job = _wait(deps, log, job.job_id)
    if job.status != DONE:
        raise ExportError(f"swift export job {job.job_id} ended {job.status}: {job.note}"[:500])
    if not merged_ok(merged):
        raise ExportError(
            f"swift export finished but {merged} has no config.json and *.safetensors"
        )
    state["export_done"] = True
    save_state(work, state)
    return True


def _current_job(deps: PublishDeps, state: Mapping[str, Any]) -> Job | None:
    """The recorded export job unless it failed or was cancelled (then: submit a new one)."""
    job_id = state.get("export_job_id")
    if not job_id:
        return None
    job = deps.queue.status(str(job_id))
    return None if job.status in (FAILED, CANCELLED) else job


def _submit_export(
    deps: PublishDeps,
    log: Callable[[str], None],
    resolved: Mapping[str, Any],
    work: Path,
    state: dict[str, Any],
) -> Job:
    merged = work / "merged"
    shutil.rmtree(merged, ignore_errors=True)  # exist_ok is False: a leftover would fail the job
    state.pop("export_done", None)
    argv = export_argv(
        deps.container_path(work / "adapter"),
        str(resolved["model"]),
        str(resolved["model_revision"]),
        deps.container_path(merged),
    )
    env = {k: v for k, v in capture_job_vars(deps.environ).items() if k != "MLFLOW_RUN_ID"}
    env.update({n: state["context"][t] for n, t in CONTEXT_ENV.items() if t in state["context"]})
    env["CXV_PARENT_RUN_ID"] = str(state["run_id"])  # the queue-<job> run nests under ours
    job = deps.queue.submit(argv, "swift", env)
    state["export_job_id"] = job.job_id
    save_state(work, state)
    log(f"queued swift export as job {job.job_id}")
    return job


def _wait(deps: PublishDeps, log: Callable[[str], None], job_id: str) -> Job:
    last = ""
    while True:
        job = deps.queue.status(job_id)
        if job.status != last:
            log(f"job {job_id}: {job.status}")
            last = job.status
        if job.status not in (QUEUED, RUNNING):
            return job
        deps.sleep(deps.poll_s)


def stage_tree(adapter: Path, merged: Path, card: str, stage: Path) -> list[str]:
    """``stage/adapter/*``, ``stage/merged/*`` (hardlinks, copy as fallback) and
    ``stage/README.md``; returns the sorted repo paths. The adapter's own README is left out and
    hidden files (``.cache``) never go up."""
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    paths: list[str] = []
    for top, src_dir in (("adapter", adapter), ("merged", merged)):
        for src in sorted(src_dir.rglob("*")):
            rel = src.relative_to(src_dir)
            if not src.is_file() or any(p.startswith(".") for p in rel.parts):
                continue
            if top == "adapter" and rel.as_posix() in SKIP_ADAPTER_FILES:
                continue
            dst = stage / top / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            paths.append(f"{top}/{rel.as_posix()}")
    (stage / "README.md").write_text(card, encoding="utf-8")
    return sorted([*paths, "README.md"])


def _card_info(
    deps: PublishDeps, cand: Candidate, dataset: DatasetInfo, state: Mapping[str, Any]
) -> CardInfo:
    resolved = _read_resolved(deps.work_dir(cand.version) / "adapter")
    return CardInfo(
        model_repo=deps.model_repo,
        tag=str(state["tag"]),
        mlflow_version=cand.version,
        base_model=str(resolved["model"]),
        base_revision=str(resolved["model_revision"]),
        train_run_id=cand.train_run_id,
        adapter_path=cand.adapter_path,
        adapter_revision=cand.hub_revision,
        dataset_repo=dataset.repo,
        dataset_revision=dataset.revision,
        dataset_tag=dataset.tag,
        dataset_approved=dataset.approved,
        licenses=dataset.licenses,
        candidate_register_run=cand.register_run_id,
        config_hash=cand.tags.get("config_hash"),
        filter_version=FILTER_VERSION,
        gate_filter_version=cand.filter_version,
        gate_run_id=cand.gate_run_id,
        export_job_id=state.get("export_job_id"),
        published_at=str(state["published_at"]),
    )


def _commit_message(cand: Candidate, state: Mapping[str, Any]) -> str:
    return f"{state['tag']}: cx-voice version {cand.version} ({cand.train_run_id}) [cxv publish]"


def _adopt_head(
    deps: PublishDeps, head: str, message: str, cand: Candidate, state: Mapping[str, Any]
) -> bool:
    """True when ``main``'s head is this publish's own commit whose response was lost: its title
    is our deterministic message, or its README.md names this tag and the MLflow version."""
    if deps.hub.commit_title(deps.model_repo, "model", head) == message:
        return True
    try:
        readme = deps.hub.read_file(deps.model_repo, "model", "README.md", head).decode()
    except Exception:
        return False
    return (
        f"| Model repo / tag | `{deps.model_repo}` / `{state['tag']}` |" in readme
        and f"| MLflow version | `{cand.version}` |" in readme
    )


def _commit(
    deps: PublishDeps,
    log: Callable[[str], None],
    cand: Candidate,
    dataset: DatasetInfo,
    work: Path,
    state: dict[str, Any],
) -> None:
    """One Hub commit: add the staged tree, delete the previous top-level ``adapter/``,
    ``merged/`` and ``README.md`` files that are not overwritten; keep ``runs/``. The parent is
    the current ``main`` so a moved ``main`` fails the commit. ``published_at`` is stored once so
    the card is the same on a retry; if ``main`` already holds this publish's commit (the response
    was lost), that sha is adopted and no second commit is made."""
    if "published_at" not in state:
        state["published_at"] = deps.now().isoformat(timespec="seconds")
        save_state(work, state)
    info = _card_info(deps, cand, dataset, state)
    card = render_card(info)
    add = stage_tree(work / "adapter", work / "merged", card, work / "stage")
    (work / "README.md").write_text(card, encoding="utf-8")
    parent = deps.hub.resolve_revision(deps.model_repo, "model", "main")
    message = _commit_message(cand, state)
    delete: list[str] = []
    if _adopt_head(deps, parent, message, cand, state):
        log(f"adopting {parent[:12]}: main already holds this publish's commit")
        state["commit"] = parent
    else:
        old = deps.hub.list_files(deps.model_repo, "model", parent)
        delete = sorted(f for f in old if f.startswith(REPLACED_TOP_LEVEL) and f not in add)
        log(f"committing {len(add)} files ({len(delete)} deleted) to {deps.model_repo}")
        state["commit"] = deps.hub.commit_files(
            deps.model_repo, "model", work / "stage", add, delete, message, parent_commit=parent
        )
    manifest = {
        "version": cand.version,
        "tag": state["tag"],
        "commit": state["commit"],
        "parent_commit": parent,
        "model_repo": deps.model_repo,
        "adapter": {"path": cand.adapter_path, "revision": cand.hub_revision},
        "base_model": {"model": info.base_model, "revision": info.base_revision},
        "dataset": {"repo": dataset.repo, "revision": dataset.revision, "tag": dataset.tag},
        "filter_version": FILTER_VERSION,
        FILTER_VERSION_TAG: cand.filter_version,
        GATE_RUN_TAG: cand.gate_run_id,
        "export_job_id": state.get("export_job_id"),
        "files": add,
        "deleted": delete,
        "published_at": info.published_at,
    }
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    save_state(work, state)


def _ensure_hub_tag(deps: PublishDeps, work: Path, state: dict[str, Any]) -> None:
    """Tag the commit; a tag that exists must already name it (else: refuse, never move a tag)."""
    tag, commit = str(state["tag"]), str(state["commit"])
    if tag in deps.hub.list_tags(deps.model_repo, "model"):
        have = deps.hub.resolve_revision(deps.model_repo, "model", tag)
        if have != commit:
            raise Refused(
                f"Hub tag {tag} exists on {have[:12]}, not on this publish ({commit[:12]})"
            )
    else:
        deps.hub.create_tag(deps.model_repo, "model", tag, revision=commit)
    state["tag_created"] = True
    save_state(work, state)


def _record_mlflow(
    deps: PublishDeps, cand: Candidate, work: Path, state: Mapping[str, Any]
) -> None:
    """Version tags (never an alias) and the ``publish-<vK>`` run's params and artifacts."""
    tag, commit, run_id = str(state["tag"]), str(state["commit"]), str(state["run_id"])
    others = deps.tracker.find_versions_by_tag(deps.base_name, "hub_tag", tag)
    if any(str(v) != cand.version for v in others):
        raise Refused(f"another registry version already carries hub_tag={tag}")
    deps.tracker.set_version_tags(
        deps.base_name, cand.version, {"hub_tag": tag, "hub_model_revision": commit}
    )
    deps.tracker.log_params(
        run_id,
        {
            "version": cand.version,
            "tag": tag,
            "commit": commit,
            "adapter_revision": cand.hub_revision,
            "adapter_path": cand.adapter_path,
            "filter_version": FILTER_VERSION,
            FILTER_VERSION_TAG: cand.filter_version or "",
            GATE_RUN_TAG: cand.gate_run_id or "",
            "export_job_id": str(state.get("export_job_id") or ""),
        },
    )
    deps.tracker.log_text(run_id, (work / "README.md").read_text(encoding="utf-8"), "MODEL_CARD.md")
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    deps.tracker.log_dict(run_id, manifest, "publish_manifest.json")
