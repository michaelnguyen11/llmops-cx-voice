"""Job launcher: env allowlist and the ``docker run`` for GPU container jobs (ADR-011, NFR-6).

The queue worker's user unit loads the whole ``.env``, which also holds server-side secrets
(Postgres, MLflow admin). Nothing reaches a job except the allowlists below. For container jobs
the worker builds the ``docker run`` itself, so the label (``cxv.job``), user, memory cap and
mounts cannot be forgotten:

* secret values are passed as ``-e NAME`` (taken from the docker client's env), never in argv;
* the image id of the job image (``IMAGES``) is resolved at launch, recorded and exported as
  ``CXV_CONTAINER_DIGEST``; an unresolvable image refuses the launch;
* git commit/dirty are computed on the host (a worktree ``.git`` is unusable in the container).

The docker CLI is ``CXV_DOCKER_CMD`` (default ``docker``), split like a shell line. When the
worker session lacks the docker group, set ``CXV_DOCKER_CMD="sg docker -c"``: a prefix ending in
``-c`` receives the whole docker command line as one quoted string.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from cx_voice.common.env import Settings

IMAGES = {"swift": "cx-voice-swift:latest", "eval": "cx-voice-swift:eval"}
"""``eval``: ``cx-voice-swift:latest`` plus evalscope, for ``swift eval`` only (task 4.1,
``docker/swift-eval.Dockerfile``); training, export and serving always use ``swift``."""
JOB_ID_ENV = "CXV_JOB_ID"
JOB_LABEL = "cxv.job"
DOCKER_CMD_ENV = "CXV_DOCKER_CMD"

# Fixed in-container paths. HOME and every tool cache live under CONTAINER_CACHE.
CONTAINER_REPO = "/workspace"
CONTAINER_CACHE = "/cx-cache"
CONTAINER_HF = "/hf-cache"
HOST_CONTAINER_CACHE_SUBDIR = "container"  # <CXV_CACHE_DIR>/container, not the queue spool

# Non-secret per-job variables captured from the submitter's environment (stored in the job).
WORKER_SHA_ENV = "CXV_WORKER_GIT_SHA"
"""Set by the worker (never taken from the submitter): the worker repo's HEAD sha, so the job can
record which code it ran. Allowlisted here; ``capture_job_vars`` does not capture it."""
JOB_PASSTHROUGH = (
    "CXV_PARENT_RUN_ID", "MLFLOW_RUN_ID", "CXV_SESSION", "CXV_TASK", "CXV_PR", WORKER_SHA_ENV,
)  # fmt: skip
"""Captured at submit (run ids, run context tags) and set in the job's environment."""
# Needed by any host process (python, docker clients); no credentials among them.
HOST_BASE_ENV = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "TERM",
    "TMPDIR",
    "XDG_RUNTIME_DIR",
    "DOCKER_HOST",
    "DOCKER_CONFIG",
    "VIRTUAL_ENV",
    "HF_HOME",
    DOCKER_CMD_ENV,
)

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class LaunchError(RuntimeError):
    """The job cannot be launched safely (the queue refuses it, exit 3)."""


def clean_env() -> dict[str, str]:
    """This process's environment without ``MLFLOW_*``: ``Tracker`` puts credentials in
    ``os.environ`` while a call runs, and helper processes (docker, git, nvidia-smi) must not
    inherit them.

    Never raises. Another thread may add or remove ``MLFLOW_*`` keys while we copy, which can
    raise ``KeyError`` or ``RuntimeError``: retry a few times, then fall back to the allowlisted
    ``HOST_BASE_ENV`` variables read one by one (never the unfiltered environment).
    """
    for _ in range(5):
        try:
            return {k: v for k, v in dict(os.environ).items() if not k.startswith("MLFLOW_")}
        except (KeyError, RuntimeError):
            continue
    return {n: v for n in HOST_BASE_ENV if (v := os.environ.get(n))}


def docker_prefix(environ: Mapping[str, str]) -> list[str]:
    return shlex.split(environ.get(DOCKER_CMD_ENV) or "docker")


def docker_argv(prefix: list[str], args: list[str]) -> list[str]:
    """``prefix + args``; a ``... -c`` prefix (``sg docker -c``) gets one ``docker ...`` string."""
    if prefix[-1] == "-c":  # sg runs the string with /bin/sh: it must name the binary
        return [*prefix, shlex.join(["docker", *args])]
    return [*prefix, *args]


def settings_env(settings: Settings) -> dict[str, str]:
    """Allowlisted settings as env vars (secret values included; never put these in argv)."""
    env = {
        "HF_ORG": settings.hf_org,
        "MLFLOW_TRACKING_URI": settings.mlflow_tracking_uri,
        "MLFLOW_EXPERIMENT_NAME": settings.mlflow_experiment_name,
        "CXV_MEM_FLOOR_GB": str(settings.cxv_mem_floor_gb),
        "CXV_GPU_MEM_FRACTION": str(settings.cxv_gpu_mem_fraction),
        "CXV_WATCHDOG_MAX_READ_FAILURES": str(settings.cxv_watchdog_max_read_failures),
        "CXV_JOB_MEM_LIMIT_GB": str(settings.cxv_job_mem_limit_gb),
        "CXV_RUNS_DIR": str(settings.cxv_runs_dir),
        "HF_TOKEN": settings.hf_token.get_secret_value(),
    }
    user, pw = settings.mlflow_tracking_username, settings.mlflow_tracking_password
    if user and pw:
        env["MLFLOW_TRACKING_USERNAME"] = user.get_secret_value()
        env["MLFLOW_TRACKING_PASSWORD"] = pw.get_secret_value()
    # CXV_PSEUDONYM_SALT and all server-side secrets are deliberately not passed.
    return env


def job_env(
    settings: Settings,
    base: Mapping[str, str],
    job_id: str,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Environment of a job process: host base + allowlisted settings + job vars. Nothing else."""
    env = {n: base[n] for n in HOST_BASE_ENV if base.get(n)}
    env.update(settings_env(settings))
    env.update({k: v for k, v in (extra or {}).items() if k in JOB_PASSTHROUGH})
    env[JOB_ID_ENV] = job_id
    return env


def capture_job_vars(environ: Mapping[str, str]) -> dict[str, str]:
    """Per-job variables stored at submit time (run ids of the submitting ``cxv`` command)."""
    return {n: environ[n] for n in JOB_PASSTHROUGH if n != WORKER_SHA_ENV and environ.get(n)}


EVAL_ONLY_COMMAND = ["swift", "eval"]


def check_image_command(image: str | None, command: list[str]) -> None:
    """The ``eval`` image runs ``swift eval`` only: it has packages training never saw."""
    if image == "eval" and command[:2] != EVAL_ONLY_COMMAND:
        raise LaunchError(f"the eval image runs only `swift eval`, not {' '.join(command[:2])!r}")


def image_ref(image: str) -> str:
    if image not in IMAGES:
        raise LaunchError(f"unknown image {image!r}; choose one of {', '.join(IMAGES)}")
    return IMAGES[image]


def resolve_image_id(prefix: list[str], image: str, run: Runner = subprocess.run) -> str:
    """Image id (``sha256:...``) of the job image, read at launch time."""
    ref = image_ref(image)
    argv = docker_argv(prefix, ["image", "inspect", "--format", "{{.Id}}", ref])
    try:
        out = run(
            argv, capture_output=True, text=True, check=True, timeout=30, env=clean_env()
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise LaunchError(f"cannot resolve image {ref}: {type(exc).__name__}") from exc
    if not out:
        raise LaunchError(f"cannot resolve image {ref}: empty id")
    return out


def _gb(value: float) -> str:
    return f"{int(value)}g" if value == int(value) else f"{int(value * 1024)}m"


def mem_limit_arg(settings: Settings) -> str:
    if settings.cxv_job_mem_limit_gb <= 0:
        raise LaunchError("CXV_JOB_MEM_LIMIT_GB must be positive")
    return _gb(settings.cxv_job_mem_limit_gb)


def hf_cache_dir(base: Mapping[str, str]) -> Path:
    return Path(base.get("HF_HOME") or "~/.cache/huggingface").expanduser()


def _git(repo: Path, run: Runner, *args: str, read_only: bool = False) -> str:
    """``read_only``: ``GIT_OPTIONAL_LOCKS=0`` so ``git status`` never refreshes the index of the
    live checkout (no lock file, no race with a git command running there)."""
    argv = ["git", "-C", str(repo), *args]
    env = clean_env()
    if read_only:
        env["GIT_OPTIONAL_LOCKS"] = "0"
    return run(argv, capture_output=True, text=True, check=True, timeout=30, env=env).stdout


def git_state(repo: Path, run: Runner = subprocess.run) -> tuple[str, bool]:
    """``(commit, dirty)`` of the repo, computed on the host."""
    try:
        commit = _git(repo, run, "rev-parse", "HEAD").strip()
        dirty = bool(_git(repo, run, "status", "--porcelain").strip())
    except (OSError, subprocess.SubprocessError):
        return "unknown", True
    return commit or "unknown", dirty


UNTRACKED_CODE_PATHS = ("plugins", "configs", "scripts", "src")  # src: mounted cx_voice code
UNKNOWN_SHA = "unknown"


@dataclass(frozen=True)
class WorkerGit:
    """Code lineage of the repo the worker mounts as ``/workspace``. ``dirty`` and
    ``untracked_code`` are ``None`` when git could not answer."""

    sha: str
    dirty: bool | None
    untracked_code: bool | None
    error: str = ""


def worker_git_state(repo: Path, run: Runner = subprocess.run) -> WorkerGit:
    """HEAD sha, dirty flag and untracked-code flag of the worker's own repo. Never raises.

    ``dirty`` is ``git status --porcelain --untracked-files=no``: modified or staged tracked files.
    Untracked files are left out of it on purpose (scratch notes, logs and build output are
    everywhere in a worktree and would make every job dirty); the one place an untracked file does
    change behaviour is code the job loads, so ``untracked_code`` reports untracked, non-ignored
    files under ``UNTRACKED_CODE_PATHS`` (a mounted plugin, config or ``src/`` module is used
    as is).
    """
    try:
        sha = _git(repo, run, "rev-parse", "HEAD", read_only=True).strip()
        status = _git(repo, run, "status", "--porcelain", "--untracked-files=no", read_only=True)
        dirty = bool(status.strip())
        others = _git(
            repo, run, "ls-files", "--others", "--exclude-standard", "--",
            *UNTRACKED_CODE_PATHS, read_only=True,
        )  # fmt: skip
    except Exception as exc:  # noqa: BLE001 - a lineage stamp must never block a job
        return WorkerGit(UNKNOWN_SHA, None, None, type(exc).__name__)
    if not sha:
        return WorkerGit(UNKNOWN_SHA, None, None, "empty HEAD")
    return WorkerGit(sha, dirty, bool(others.strip()))


def container_env(
    job_id: str, image_id: str, git: tuple[str, bool], runs_dir: Path
) -> dict[str, str]:
    """Non-secret variables set by value inside the container."""
    return {
        JOB_ID_ENV: job_id,
        "CXV_CONTAINER_DIGEST": image_id,
        "CXV_GIT_COMMIT": git[0],
        "CXV_GIT_DIRTY": "1" if git[1] else "0",
        "CXV_CACHE_DIR": CONTAINER_CACHE,
        "CXV_RUNS_DIR": str(runs_dir),
        "USE_HF": "1",  # ms-swift pulls from the Hugging Face Hub, not ModelScope
        "HOME": f"{CONTAINER_CACHE}/home",
        "HF_HOME": CONTAINER_HF,
        "XDG_CACHE_HOME": f"{CONTAINER_CACHE}/xdg",
        "TRITON_CACHE_DIR": f"{CONTAINER_CACHE}/triton",
        "TORCHINDUCTOR_CACHE_DIR": f"{CONTAINER_CACHE}/inductor",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def prepare_mount_dirs(settings: Settings, base: Mapping[str, str]) -> tuple[Path, Path, Path]:
    """Create (as the worker user) the host dirs behind the cache, HF and runs mounts."""
    cache = settings.cxv_cache_dir / HOST_CONTAINER_CACHE_SUBDIR
    hf, runs = hf_cache_dir(base), settings.cxv_runs_dir
    for d in (cache / "home", hf, runs):
        d.mkdir(parents=True, exist_ok=True)
    return cache, hf, runs


# Directories never walked for env files: VCS data, virtualenvs and tool caches (large, no secrets).
_ENV_SCAN_SKIP = frozenset(
    {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".ruff_cache",
     ".pytest_cache"}
)  # fmt: skip
ENV_EXAMPLE = ".env.example"


def is_env_file_name(name: str) -> bool:
    """``.env*`` (``.env.local``, ``.envrc``), ``*.env`` or ``*.env.*`` (``prod.env.gpg``).

    Also ``foo.env.bak``. Case-insensitive (``.ENV``); never ``.env.example``.
    """
    low = name.lower()
    if low == ENV_EXAMPLE:
        return False
    return low.startswith(".env") or low.endswith(".env") or ".env." in low


def mask_mount(target: str) -> list[str]:
    """``--mount`` that puts ``/dev/null`` read-only over ``target``.

    ``--mount`` rather than ``-v``: a ``:`` in a file name made ``-v /dev/null:a:b.env:ro`` an
    invalid volume spec, so the job never started. ``--mount`` is a CSV line, so a field with a
    ``,`` or ``"`` is quoted, inner quotes doubled.

    Refused with :class:`LaunchError` (the job does not start): a control character (docker's CSV
    reader ends the line at ``\n`` and folds ``\r\n``, so the mask would silently hit another
    path, leak the file and create a root-owned one on the host) or trailing whitespace (docker
    rejects the field). Rename such a file.
    """
    if any(ord(c) < 32 or ord(c) == 127 for c in target) or target != target.rstrip():
        raise LaunchError(
            f"cannot mask env file {target!r}: control character or trailing whitespace in "
            "its name; rename it"
        )
    field = f"target={target}"
    if "," in field or '"' in field:
        field = '"' + field.replace('"', '""') + '"'
    return ["--mount", f"type=bind,source=/dev/null,{field},readonly"]


def hidden_env_files(repo: Path, base: Mapping[str, str]) -> list[Path]:
    """Every existing env file in the repo, plus an in-repo ``CXV_ENV_FILE``: masked in the job.

    Env files are matched by name (:func:`is_env_file_name`) anywhere under the repo, except in
    ``_ENV_SCAN_SKIP`` directories; directory symlinks are not followed.

    Only files that exist: docker creates a missing bind-mount target on the host, as root, so
    masking an absent ``.env`` (e.g. in a git worktree) left an empty root-owned, mode-644
    ``.env`` there, which ``cxv``'s chmod-600 check then refused. A dangling symlink is skipped
    too (docker would create its target the same way).

    Gaps (docs/runbooks/queue-and-watchdog.md): secrets under other names, and env files created
    on the host while a job runs (the repo is mounted read-write), stay visible in the container.
    """
    root = repo.resolve()
    found: list[Path] = []
    for here, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _ENV_SCAN_SKIP)
        found += [Path(here) / f for f in sorted(files) if is_env_file_name(f)]
    explicit = base.get("CXV_ENV_FILE")
    if explicit:
        target = Path(explicit).expanduser().resolve()
        if target.is_relative_to(root) and target not in found:
            found.append(target)
    return [p for p in found if p.exists()]


def _mounts(repo: Path, cache: Path, hf: Path, runs: Path, hidden: list[Path]) -> list[str]:
    root = repo.resolve()
    masks = [a for p in hidden for a in mask_mount(f"{CONTAINER_REPO}/{p.relative_to(root)}")]
    return [
        "-v", f"{repo}:{CONTAINER_REPO}",
        "-v", f"{repo / 'configs'}:{CONTAINER_REPO}/configs:ro",
        "-w", CONTAINER_REPO,
        "-v", f"{cache}:{CONTAINER_CACHE}",
        "-v", f"{hf}:{CONTAINER_HF}",
        "-v", f"{runs}:{runs}",
        *masks,  # the host .env must not be readable inside the container
    ]  # fmt: skip


def docker_run_args(
    *,
    settings: Settings,
    base: Mapping[str, str],
    image: str,
    image_id: str,
    job_id: str,
    command: list[str],
    repo: Path,
    git: tuple[str, bool],
    extra: Mapping[str, str] | None = None,
) -> list[str]:
    """Arguments after ``docker``. No secret value appears: secrets go by name via ``-e NAME``."""
    cache, hf, runs = prepare_mount_dirs(settings, base)
    limit = mem_limit_arg(settings)
    args = [
        "run", "--rm", "--gpus", "all", "--ipc=host",
        "--network", "host",  # MLflow listens on 127.0.0.1 only
        "--label", f"{JOB_LABEL}={job_id}",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--memory", limit, "--memory-swap", limit,
        *_mounts(repo, cache, hf, runs, hidden_env_files(repo, base)),
    ]  # fmt: skip
    fixed = container_env(job_id, image_id, git, runs)
    for name, value in fixed.items():
        args += ["-e", f"{name}={value}"]
    allowed = [*settings_env(settings), *(k for k in (extra or {}) if k in JOB_PASSTHROUGH)]
    for name in dict.fromkeys(n for n in allowed if n not in fixed):
        args += ["-e", name]  # value comes from the docker client's env
    return [*args, image_ref(image), *command]


@dataclass(frozen=True)
class LaunchSpec:
    argv: list[str]
    env: dict[str, str]
    image_id: str | None


def launch_spec(
    *,
    settings: Settings,
    base: Mapping[str, str],
    image: str | None,
    command: list[str],
    job_id: str,
    repo: Path,
    extra: Mapping[str, str] | None = None,
    run: Runner = subprocess.run,
) -> LaunchSpec:
    """Argv, env and image id for a job. Raises ``LaunchError`` if it cannot launch safely."""
    env = job_env(settings, base, job_id, extra)
    if image is None:
        return LaunchSpec(command, env, None)
    check_image_command(image, command)
    prefix = docker_prefix(base)
    image_id = resolve_image_id(prefix, image, run)
    args = docker_run_args(
        settings=settings, base=base, image=image, image_id=image_id, job_id=job_id,
        command=command, repo=repo, git=git_state(repo, run), extra=extra,
    )  # fmt: skip
    return LaunchSpec(docker_argv(prefix, args), env, image_id)
