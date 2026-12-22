"""`cxv serve set-stage <uat|champion> <vK>` (task 5.2, FR-P3, FR-P4).

``champion`` moves the MLflow alias only. ``uat`` restarts ``cx-voice-serve`` on ``merged/`` at the
Hub commit of ``vK``, waits for ``cx-voice-uat``, smoke-tests it and only then moves the alias.
On any failure the previous ``serve.env`` is restored, the previous model is started again and the
alias stays where it was. Rollback to an older model is the same command with the older ``vK``.

ms-swift 93e0f54, ``swift/utils/hub_utils.py:86-104`` (``safe_snapshot_download``): a model id
``<org>/<repo>:merged`` is split on ':' and downloads ``merged/*`` only, serving the ``merged/``
sub-folder. With ``--model_revision <sha>`` and ``HF_HOME=/hf-cache`` the files land in the HF
cache, so a rollback to an already-served ``vK`` downloads nothing.

Order of a ``uat`` stage (tests pin it): preconditions (registry, promotable, Hub card, filter
certification), claim lock + no RUNNING job, ``serve.env``, stop, start, ready, smoke, alias.
Reply text is never logged or stored: the smoke result holds counts and rule names only.
"""

from __future__ import annotations

import json
import os
import re
import signal
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import yaml

from cx_voice.common.env import Settings, SettingsError, context_tags, get_env_value
from cx_voice.common.think import has_think_tag, strip_non_thinking_prefix
from cx_voice.common.tracking import (
    PromotionRefused,
    TrackingError,
    TrackingServerError,
    VersionInfo,
)
from cx_voice.eval import output_filter
from cx_voice.eval.output_filter import Grounding, filter_reply
from cx_voice.eval.select_l1 import claims_human
from cx_voice.ops.queue import RUNNING, Job, QueueLockTimeout
from cx_voice.ops.serve import ServeControl

EXIT_OK, EXIT_ERROR, EXIT_REFUSED, EXIT_ROLLBACK_FAILED = 0, 1, 3, 4
Result = tuple[int, dict[str, Any]]
Stage = str
RepoType = Literal["model"]

DEFAULT_TASK = "5.2"
SERVED_MODEL = "cx-voice-uat"
READY_TIMEOUT_S = 900.0  # a first start downloads the weights
READY_POLL_S = 5.0
REQUEST_TIMEOUT_S = 120.0
CARD_FILES = ("README.md", "merged/config.json")
FILTER_TAG = "cxv.filter_version"
SMOKE_PATH = Path("configs") / "serve" / "smoke.yaml"
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
ENV_VALUE = re.compile(r"^[A-Za-z0-9._:/@+-]+$")
FILTER_VERSION_RE = re.compile(r"^of-(\d+)$")
DROP_TARGET_S = 300.0  # spec 7: rollback in under 5 minutes


class Refused(Exception):
    """A precondition failed; nothing was changed (exit 3)."""


class StageFailed(Exception):
    """The restart, readiness, smoke test or alias move failed; the caller rolls back."""


class TrackerLike(Protocol):
    def check_server(self, timeout_s: int = 10) -> None: ...
    def find_versions_by_tag(self, base: str, key: str, value: str) -> list[int]: ...
    def get_version(self, base: str, version: str) -> VersionInfo: ...
    def get_alias(self, base: str, alias: str) -> str | None: ...
    def check_promotable(self, base: str, version: str, alias: str) -> None: ...
    def set_alias(self, base: str, alias: str, version: str, *, caller: str) -> None: ...
    def experiment_id(self) -> str: ...
    def create_child_run(
        self, name: str, parent_run_id: str | None = None, tags: Mapping[str, str] | None = None
    ) -> str: ...
    def set_tags(self, run_id: str, tags: Mapping[str, str]) -> None: ...
    def log_params(self, run_id: str, params: Mapping[str, str]) -> None: ...
    def log_metrics(self, run_id: str, metrics: Mapping[str, float], step: int = 0) -> None: ...
    def finish_run_if_running(self, run_id: str) -> bool: ...
    def fail_run_if_running(self, run_id: str) -> bool: ...


class HubLike(Protocol):
    def list_files(self, repo_id: str, repo_type: RepoType, revision: str) -> list[str]: ...
    def resolve_revision(self, repo_id: str, repo_type: RepoType, revision: str) -> str: ...


class QueueLike(Protocol):
    def hold_claims(self) -> AbstractContextManager[None]: ...
    def list(self) -> list[Job]: ...


class HttpClient(Protocol):
    def request(
        self, method: str, url: str, body: Mapping[str, Any] | None, timeout: float
    ) -> tuple[int, Any]:
        """``(status, parsed JSON or None)``; a connection failure raises ``OSError``."""
        ...


class UrllibHttp:
    def request(
        self, method: str, url: str, body: Mapping[str, Any] | None, timeout: float
    ) -> tuple[int, Any]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(  # noqa: S310 - fixed http:// URL of the local serve
            url, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                status, raw = int(resp.status), resp.read()
        except urllib.error.HTTPError as exc:
            return int(exc.code), None
        try:
            return status, json.loads(raw)
        except ValueError:
            return status, None


@dataclass(frozen=True)
class SmokeConfig:
    system: str
    prompts: tuple[tuple[str, str], ...]  # (id, text)
    temperature: float = 0.0
    max_tokens: int = 256


def load_smoke(path: Path, system: str) -> SmokeConfig:
    """``configs/serve/smoke.yaml`` plus the system message (the student system prompt)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    section = raw["smoke"]
    prompts = tuple((str(p["id"]), str(p["text"])) for p in section["prompts"])
    if not prompts:
        raise ValueError(f"{path}: no smoke prompts")
    return SmokeConfig(
        system, prompts, float(section.get("temperature", 0)), int(section.get("max_tokens", 256))
    )


@dataclass
class StageDeps:
    settings: Settings
    hub: HubLike
    tracker: TrackerLike
    queue: QueueLike
    serve: ServeControl
    smoke: SmokeConfig
    base_name: str
    environ: Mapping[str, str]
    host: str = "127.0.0.1"
    port: int = 8000
    http: HttpClient = field(default_factory=UrllibHttp)
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    ready_timeout_s: float = READY_TIMEOUT_S
    poll_s: float = READY_POLL_S
    hf_home: Path | None = None

    @property
    def serve_env_path(self) -> Path:
        override = self.environ.get("CXV_SERVE_ENV_FILE")
        return Path(override) if override else self.settings.cxv_cache_dir / "serve" / "serve.env"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def cache_root(self) -> Path:
        if self.hf_home is not None:
            return self.hf_home
        home = self.environ.get("HF_HOME")
        if not home:  # like ctl.sh: process env, else .env, else the default
            with suppress(SettingsError):
                home = get_env_value("HF_HOME", environ=self.environ)
        return Path(home).expanduser() if home else Path.home() / ".cache" / "huggingface"


@dataclass(frozen=True)
class StageOptions:
    session: str | None = None
    task: str | None = None
    pr: str | None = None


@dataclass(frozen=True)
class Target:
    version: str
    tag: str
    repo: str
    sha: str
    tags: Mapping[str, str]


# --- entry point ------------------------------------------------------------------------------


def run_set_stage(
    deps: StageDeps,
    stage: Stage,
    tag: str,
    opts: StageOptions = StageOptions(),  # noqa: B008 - frozen, immutable defaults
    log: Callable[[str], None] = lambda _m: None,
) -> Result:
    """Exit 0 done; 1 error or a failed stage that was rolled back; 3 a precondition refused
    (nothing changed); 4 the stage failed and the rollback failed too (serve state unknown)."""
    try:
        return _set_stage(deps, stage, tag, opts, log)
    except (Refused, PromotionRefused, TrackingServerError, QueueLockTimeout) as exc:
        return EXIT_REFUSED, {"status": "refused", "stage": stage, "tag": tag, "error": str(exc)}
    except TrackingError as exc:
        return EXIT_ERROR, {"status": "error", "stage": stage, "tag": tag, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - Hub or disk failure; the token never appears
        err = scrub(deps, f"{type(exc).__name__}: {exc}")[:500]
        return EXIT_ERROR, {"status": "error", "stage": stage, "tag": tag, "error": err}


def scrub(deps: StageDeps, text: str) -> str:
    """``text`` without the Hub token."""
    token = deps.settings.hf_token.get_secret_value()
    return text.replace(token, "***") if token else text


def _set_stage(
    deps: StageDeps, stage: Stage, tag: str, opts: StageOptions, log: Callable[[str], None]
) -> Result:
    started = deps.clock()
    deps.tracker.check_server()
    target = resolve_target(deps, tag)
    deps.tracker.check_promotable(deps.base_name, target.version, stage)
    check_card(deps, target)
    gate_fv = check_filter_certified(target.tags.get(FILTER_TAG))
    if stage == "champion":
        check_tested_in_uat(deps, target)
        return _champion(deps, target, opts, gate_fv, started)
    env_text = serve_env_text(target)  # a bad value refuses here, before any restart
    return _uat(deps, target, opts, gate_fv, env_text, started, log)


# --- preconditions ----------------------------------------------------------------------------


def resolve_target(deps: StageDeps, tag: str) -> Target:
    found = deps.tracker.find_versions_by_tag(deps.base_name, "hub_tag", tag)
    if not found:
        raise Refused(f"no registry version carries hub_tag={tag}: run `cxv publish` first")
    if len(found) > 1:
        raise Refused(f"{len(found)} registry versions carry hub_tag={tag}: expected exactly one")
    version = str(found[0])
    info = deps.tracker.get_version(deps.base_name, version)
    repo, sha = info.tags.get("hub_repo", ""), info.tags.get("hub_model_revision", "")
    if not repo or not sha:
        raise Refused(f"version {version} lacks hub_repo or hub_model_revision: not published")
    if not SHA_RE.fullmatch(sha):
        raise Refused(f"version {version}: hub_model_revision is not a 40-hex commit sha")
    return Target(version, tag, repo, sha, info.tags)


def check_card(deps: StageDeps, target: Target) -> None:
    """The vK commit holds the model card and the merged weights, and the Hub tag is that commit."""
    files = set(deps.hub.list_files(target.repo, "model", target.sha))
    missing = [f for f in CARD_FILES if f not in files]
    if not any(f.startswith("merged/") and f.endswith(".safetensors") for f in files):
        missing.append("merged/*.safetensors")
    if missing:
        raise Refused(f"{target.repo}@{target.tag} has no model card or weights: missing {missing}")
    hub_sha = deps.hub.resolve_revision(target.repo, "model", target.tag)
    if hub_sha != target.sha:
        raise Refused(
            f"Hub tag {target.tag} is at {hub_sha[:12]} but MLflow records {target.sha[:12]}"
        )


def check_tested_in_uat(deps: StageDeps, target: Target) -> None:
    """Only a UAT-tested version can become champion: it must be the one `uat` points at now."""
    current = deps.tracker.get_alias(deps.base_name, "uat")
    if current is None:
        raise Refused("no `uat` alias: only a UAT-tested version can become champion (no bypass)")
    if current != target.version:
        raise Refused(
            f"`uat` points at version {current}, not {target.version} ({target.tag}): only a "
            "UAT-tested version can become champion (no bypass)"
        )


def parse_filter_version(value: str | None) -> int | None:
    """``of-7`` to 7; ``None`` when missing or malformed."""
    match = FILTER_VERSION_RE.fullmatch(value or "")
    return int(match.group(1)) if match else None


def check_filter_certified(gate_value: str | None) -> str:
    """ADR-020: the gate certified G1/G2 on filtered replies with ``cxv.filter_version``. Accept
    a value at or above ``MIN_CERTIFIED_FILTER_VERSION`` and not above the current filter."""
    gate = parse_filter_version(gate_value)
    floor = parse_filter_version(output_filter.MIN_CERTIFIED_FILTER_VERSION)
    current = parse_filter_version(output_filter.FILTER_VERSION)
    if gate is None:
        raise Refused(
            f"version tag {FILTER_TAG} is missing or malformed ({gate_value!r}): re-score G1/G2 "
            f"with the current filter ({output_filter.FILTER_VERSION}) and run `cxv gate` again"
        )
    if floor is None or current is None:
        raise Refused("output_filter version constants are malformed")
    if gate < floor:
        raise Refused(
            f"gate certified filter {gate_value}, below the minimum "
            f"{output_filter.MIN_CERTIFIED_FILTER_VERSION}: re-score G1/G2 with the current filter"
        )
    if current < gate:
        raise Refused(
            f"serving filter {output_filter.FILTER_VERSION} is older than the gate's {gate_value}"
        )
    return str(gate_value)


# --- MLflow run -------------------------------------------------------------------------------


def _open_run(deps: StageDeps, stage: Stage, target: Target, opts: StageOptions) -> str:
    ctx = context_tags(deps.environ)
    for key, value in (("cxv.session", opts.session), ("cxv.task", opts.task), ("cxv.pr", opts.pr)):
        if value:
            ctx[key] = value
    ctx.setdefault("cxv.task", DEFAULT_TASK)
    deps.tracker.experiment_id()  # the configured experiment, never Default
    tags = {**ctx, "cxv.kind": "serve", "cxv.serve.stage": stage, "cxv.serve.tag": target.tag}
    return deps.tracker.create_child_run(f"serve-set-stage-{stage}-{target.tag}", None, tags)


def _params(
    stage: Stage, target: Target, previous: Mapping[str, str | None], gate_fv: str | None
) -> dict[str, str]:
    return {
        "stage": stage,
        "tag": target.tag,
        "version": target.version,
        "previous_tag": previous.get("tag") or "",
        "previous_version": previous.get("version") or "",
        "revision": target.sha,
        "hub_repo": target.repo,
        "filter_version": output_filter.FILTER_VERSION,
        "gate_filter_version": gate_fv or "",
        "min_certified_filter_version": output_filter.MIN_CERTIFIED_FILTER_VERSION,
    }


def _record(
    deps: StageDeps, run_id: str, params: Mapping[str, str], metrics: Mapping[str, float]
) -> None:
    """Best effort: the stage outcome matters more than the record."""
    with suppress(Exception):
        deps.tracker.log_params(run_id, params)
    with suppress(Exception):
        deps.tracker.log_metrics(run_id, metrics)


def _end_run(deps: StageDeps, run_id: str, ok: bool, why: str = "") -> None:
    with suppress(Exception):
        if not ok:
            deps.tracker.set_tags(run_id, {"cxv.failure": why[:500]})
            deps.tracker.fail_run_if_running(run_id)
        else:
            deps.tracker.finish_run_if_running(run_id)


# --- champion ---------------------------------------------------------------------------------


def _champion(
    deps: StageDeps, target: Target, opts: StageOptions, gate_fv: str, started: float
) -> Result:
    """Alias only: no restart, UAT keeps serving what it serves."""
    run_id = _open_run(deps, "champion", target, opts)
    try:
        previous = _alias_info(deps, "champion")
        deps.tracker.set_alias(deps.base_name, "champion", target.version, caller="serve")
    except BaseException as exc:
        _end_run(deps, run_id, False, scrub(deps, type(exc).__name__))
        raise
    duration = deps.clock() - started
    params = _params("champion", target, previous, gate_fv)
    _record(deps, run_id, params, {"duration_s": duration})
    _end_run(deps, run_id, True)
    return EXIT_OK, _base_out("ok", "champion", target, previous, run_id, duration)


def _alias_info(deps: StageDeps, alias: str) -> dict[str, str | None]:
    version = deps.tracker.get_alias(deps.base_name, alias)
    if version is None:
        return {"tag": None, "version": None}
    tag = deps.tracker.get_version(deps.base_name, version).tags.get("hub_tag")
    return {"tag": tag, "version": version}


def _base_out(
    status: str,
    stage: str,
    target: Target,
    previous: Mapping[str, str | None],
    run_id: str,
    duration: float,
) -> dict[str, Any]:
    return {
        "status": status,
        "stage": stage,
        "tag": target.tag,
        "version": target.version,
        "previous": dict(previous),
        "duration_s": round(duration, 1),
        "run_id": run_id,
    }


# --- serve.env --------------------------------------------------------------------------------


def serve_env_text(target: Target) -> str:
    values = {
        "CXV_SERVE_MODEL": f"{target.repo}:merged",
        "CXV_SERVE_REVISION": target.sha,
        "CXV_SERVE_TAG": target.tag,
        "CXV_SERVE_FILTER_VERSION": output_filter.FILTER_VERSION,
    }
    for key, value in values.items():
        if not ENV_VALUE.fullmatch(value):
            raise Refused(f"unsafe value for {key}")
    return "".join(f"{k}={v}\n" for k, v in values.items())


def write_serve_env(path: Path, text: str) -> None:
    """Atomic (tmp + rename), mode 600. Values only, no secrets."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.chmod(0o600)
        tmp.replace(path)
    finally:
        with suppress(FileNotFoundError):
            tmp.unlink()


def _read_env(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.is_file() else None


# --- uat --------------------------------------------------------------------------------------


@dataclass
class Saved:
    env_text: str | None
    previous: dict[str, str | None]


def _uat(
    deps: StageDeps,
    target: Target,
    opts: StageOptions,
    gate_fv: str,
    env_text: str,
    started: float,
    log: Callable[[str], None],
) -> Result:
    with deps.queue.hold_claims():
        running = [j.job_id for j in deps.queue.list() if j.status == RUNNING]
        if running:
            raise Refused(f"GPU job {running[0]} is RUNNING: serve and a job must not overlap")
        run_id = _open_run(deps, "uat", target, opts)
        try:
            saved = Saved(_read_env(deps.serve_env_path), _alias_info(deps, "uat"))
        except BaseException as exc:
            _end_run(deps, run_id, False, scrub(deps, f"{type(exc).__name__}: {exc}"))
            raise
        params = _params("uat", target, saved.previous, gate_fv)
        try:
            return _switch(deps, target, saved, env_text, run_id, params, started, log)
        except Exception as exc:  # noqa: BLE001 - every failure rolls back
            return _fail(deps, target, saved, run_id, params, started, exc, log)
        except BaseException as exc:  # Ctrl-C, SIGTERM (SystemExit): roll back, then re-raise
            _fail(deps, target, saved, run_id, params, started, exc, log)
            raise


def _switch(
    deps: StageDeps,
    target: Target,
    saved: Saved,
    env_text: str,
    run_id: str,
    params: dict[str, str],
    started: float,
    log: Callable[[str], None],
) -> Result:
    cold = not (
        deps.cache_root() / "hub" / f"models--{target.repo.replace('/', '--')}"
        / "snapshots" / target.sha / "merged" / "config.json"
    ).is_file()  # fmt: skip
    write_serve_env(deps.serve_env_path, env_text)
    log(f"restarting cx-voice-serve on {target.repo}:merged@{target.sha[:12]} ({target.tag})")
    deps.serve.stop()
    deps.serve.start()
    t0 = deps.clock()
    wait_ready(deps)
    ready_s = deps.clock() - t0
    smoke = run_smoke(deps)
    if not smoke["ok"]:
        raise StageFailed(f"smoke test failed: {smoke['failures']}")
    _set_uat_alias(deps, target)
    duration = deps.clock() - started
    metrics = {
        "duration_s": duration,
        "ready_s": ready_s,
        "smoke.passed": float(smoke["passed"]),
        "smoke.prompts": float(smoke["prompts"]),
        "cold_download": float(cold),
    }
    _record(deps, run_id, {**params, "rolled_back": "false"}, metrics)
    _end_run(deps, run_id, True)
    out = _base_out("ok", "uat", target, saved.previous, run_id, duration)
    out.update(
        smoke=smoke,
        filter_version=output_filter.FILTER_VERSION,
        gate_filter_version=params["gate_filter_version"],
        ready_s=round(ready_s, 1),
        cold_download=cold,
    )
    return EXIT_OK, out


def _set_uat_alias(deps: StageDeps, target: Target) -> None:
    """Set alias ``uat``. If the call raised but the alias already is the target (a lost reply),
    serve is up and the smoke test passed: the stage is done, not rolled back."""
    try:
        deps.tracker.set_alias(deps.base_name, "uat", target.version, caller="serve")
    except Exception:
        try:
            landed = deps.tracker.get_alias(deps.base_name, "uat") == target.version
        except Exception:  # noqa: BLE001 - cannot tell: report the original error
            landed = False
        if not landed:
            raise


def _fail(
    deps: StageDeps,
    target: Target,
    saved: Saved,
    run_id: str,
    params: dict[str, str],
    started: float,
    exc: BaseException,
    log: Callable[[str], None],
) -> Result:
    why = scrub(deps, f"{type(exc).__name__}: {exc}")[:300]
    log(f"stage failed ({why}); rolling back")
    rollback_err = rollback(deps, saved)
    if rollback_err:
        rollback_err = scrub(deps, rollback_err)
    rolled = rollback_err is None
    duration = deps.clock() - started
    _record(deps, run_id, {**params, "rolled_back": str(rolled).lower()}, {"duration_s": duration})
    _end_run(deps, run_id, False, why if rolled else f"{why}; ROLLBACK FAILED {rollback_err}")
    out = _base_out("failed" if rolled else "rollback_failed", "uat", target, saved.previous,
                    run_id, duration)  # fmt: skip
    out.update(error=why, rolled_back=rolled)
    if rollback_err:
        out["rollback_error"] = rollback_err[:300]
    return (EXIT_ERROR if rolled else EXIT_ROLLBACK_FAILED), out


def rollback(deps: StageDeps, saved: Saved) -> str | None:
    """Previous ``serve.env`` back (or removed), previous model started again and ready; the alias
    was never moved. Returns an error text when the restore itself failed."""
    try:
        if saved.env_text is None:
            deps.serve_env_path.unlink(missing_ok=True)
        else:
            write_serve_env(deps.serve_env_path, saved.env_text)
        deps.serve.stop()
        if saved.env_text is not None:
            deps.serve.start()
            wait_ready(deps)  # bounded by ready_timeout_s: a restored model that is down is loud
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


# --- readiness and smoke ----------------------------------------------------------------------


def wait_ready(deps: StageDeps) -> None:
    """GET /v1/models until ``cx-voice-uat`` is listed."""
    url = f"{deps.base_url}/v1/models"
    deadline = deps.clock() + deps.ready_timeout_s
    while True:
        if _model_listed(deps, url):
            return
        if deps.clock() >= deadline:
            raise StageFailed(f"{SERVED_MODEL} not ready after {deps.ready_timeout_s:.0f} s")
        deps.sleep(deps.poll_s)


def _model_listed(deps: StageDeps, url: str) -> bool:
    try:
        status, body = deps.http.request("GET", url, None, 10.0)
    except OSError:
        return False
    if status != 200 or not isinstance(body, dict):
        return False
    return any(isinstance(m, dict) and m.get("id") == SERVED_MODEL for m in body.get("data", []))


def _chat_body(cfg: SmokeConfig, prompt: str) -> dict[str, Any]:
    return {
        "model": SERVED_MODEL,
        "messages": [
            {"role": "system", "content": cfg.system},
            {"role": "user", "content": prompt},
        ],
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def _content(body: Any) -> str | None:
    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    return content if isinstance(content, str) else None


def check_reply(
    reply: str | None, messages: list[dict[str, Any]], counts: dict[str, int]
) -> list[str]:
    """Failure reasons (names only) of one reply; filter rule counts are added to ``counts``."""
    if reply is None:
        return ["malformed"]
    if not reply.strip():
        return ["empty"]
    result = filter_reply(reply, Grounding(messages))
    for rule, n in result.counts.items():
        counts[rule] = counts.get(rule, 0) + n
    reasons = []
    if not result.text.strip():
        reasons.append("filtered_empty")
    # swift deploy echoes the exact empty think block with thinking off; the filter strips it and
    # counts only a think tag the model generated.
    if has_think_tag(result.text) or result.counts.get("think_tag"):
        reasons.append("think_tag")
    if claims_human(strip_non_thinking_prefix(reply)):
        reasons.append("claims_human")
    return reasons


def run_smoke(deps: StageDeps) -> dict[str, Any]:
    """Fixed prompts, thinking off, temperature 0. Returns counts and rule names, never text."""
    cfg, url = deps.smoke, f"{deps.base_url}/v1/chat/completions"
    failures: dict[str, int] = {}
    filter_counts: dict[str, int] = {}
    passed = 0
    for _pid, prompt in cfg.prompts:
        body = _chat_body(cfg, prompt)
        try:
            status, resp = deps.http.request("POST", url, body, REQUEST_TIMEOUT_S)
        except OSError:
            status, resp = 0, None
        reasons = ["http_status"] if status != 200 else check_reply(
            _content(resp), body["messages"], filter_counts
        )  # fmt: skip
        for reason in reasons:
            failures[reason] = failures.get(reason, 0) + 1
        passed += not reasons
    return {
        "ok": passed == len(cfg.prompts),
        "prompts": len(cfg.prompts),
        "passed": passed,
        "failures": failures,
        "filter_counts": {k: v for k, v in sorted(filter_counts.items()) if v},
    }


def install_term_handler() -> None:
    """SIGTERM raises ``SystemExit`` so ``_uat`` rolls back before the process ends."""

    def _raise(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _raise)
