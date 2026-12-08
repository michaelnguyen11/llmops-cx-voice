"""Job launcher: env allowlist and the `docker run` for GPU container jobs (ADR-011, NFR-6).

The queue worker runs under a user unit that loads the whole `.env`, which also holds
server-side secrets (Postgres, MLflow admin). Nothing from the worker environment reaches a job
except the allowlists below. For container jobs the worker builds the `docker run` itself, so
the label (`cxv.job`), user, memory cap and mounts cannot be forgotten:

* secrets are passed as `-e NAME` (value taken from the docker client's env, never in argv);
* the image id is resolved at launch and recorded, and passed as `CXV_CONTAINER_DIGEST`;
* git commit/dirty are computed on the host (the container may not see a usable `.git`).
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

from cx_voice.common.env import cache_dir
from cx_voice.common.lineage import git_state

IMAGES = ("sft", "opd")
JOB_ID_ENV = "CXV_JOB_ID"
JOB_LABEL = "cxv.job"
MEM_LIMIT_ENV = "CXV_JOB_MEM_LIMIT_GB"
DEFAULT_MEM_LIMIT_GB = 100.0

# Fixed in-container paths. HOME and every tool cache live under CONTAINER_CACHE, so nothing
# is written into the (mounted) repo.
CONTAINER_REPO = "/workspace"
CONTAINER_CACHE = "/cx-cache"
CONTAINER_HF = "/hf-cache"
CONTAINER_HOME_DIR = f"{CONTAINER_CACHE}/home"
HOST_CONTAINER_CACHE_SUBDIR = "container"  # <CXV_CACHE_DIR>/container: not the queue spool

# Secrets: passed by name only. Server-side secrets (POSTGRES_PASSWORD, MLFLOW_AUTH_ADMIN_*,
# MLFLOW_FLASK_SERVER_SECRET_KEY) and CXV_PSEUDONYM_SALT are deliberately absent.
SECRET_ENV = (
    "HF_TOKEN",
    "MLFLOW_TRACKING_USERNAME",
    "MLFLOW_TRACKING_PASSWORD",
)
PLAIN_ENV = (
    "HF_ORG",
    "MLFLOW_TRACKING_URI",
    "MLFLOW_EXPERIMENT_NAME",
    "OLLAMA_HOST",
    "CXV_MEM_FLOOR_GB",
    "CXV_GPU_MEM_FRACTION",
    "CXV_WATCHDOG_MAX_READ_FAILURES",
    "CXV_JOB_MEM_LIMIT_GB",
    "CXV_PARENT_RUN_ID",
)
# Needed by any host process (uv, python, docker clients); no credentials among them.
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
    "CXV_CACHE_DIR",
)

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class LaunchError(RuntimeError):
    """The job cannot be launched safely (the queue refuses it, exit 3)."""


def _pick(environ: Mapping[str, str], names: tuple[str, ...]) -> dict[str, str]:
    return {n: environ[n] for n in names if environ.get(n)}


def job_env(environ: Mapping[str, str], job_id: str) -> dict[str, str]:
    """Environment of a plain (host) job: base + allowlisted settings + CXV_JOB_ID. Nothing else."""
    env = _pick(environ, HOST_BASE_ENV + PLAIN_ENV + SECRET_ENV)
    env[JOB_ID_ENV] = job_id
    return env


def image_ref(image: str) -> str:
    if image not in IMAGES:
        raise LaunchError(f"unknown image {image!r}; choose one of {', '.join(IMAGES)}")
    return f"cx-voice-{image}:latest"


def resolve_image_id(image: str, run: Runner = subprocess.run) -> str:
    """Image id (sha256:...) of cx-voice-<image>:latest, read at launch time."""
    ref = image_ref(image)
    try:
        out = run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", ref],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise LaunchError(f"cannot resolve image {ref}: {exc}") from exc
    if not out:
        raise LaunchError(f"cannot resolve image {ref}: empty id")
    return out


def mem_limit_gb(environ: Mapping[str, str]) -> float:
    raw = environ.get(MEM_LIMIT_ENV) or str(DEFAULT_MEM_LIMIT_GB)
    try:
        value = float(raw)
    except ValueError:
        raise LaunchError(f"{MEM_LIMIT_ENV} must be a number") from None
    if value <= 0:
        raise LaunchError(f"{MEM_LIMIT_ENV} must be positive")
    return value


def _gb(value: float) -> str:
    return f"{int(value)}g" if value == int(value) else f"{int(value * 1024)}m"


def hf_cache_dir(environ: Mapping[str, str]) -> Path:
    return Path(environ.get("HF_HOME") or "~/.cache/huggingface").expanduser()


def container_env(job_id: str, image_id: str, git: tuple[str, bool]) -> dict[str, str]:
    """Non-secret env set explicitly (by value) inside the container."""
    commit, dirty = git
    return {
        JOB_ID_ENV: job_id,
        "CXV_CONTAINER_DIGEST": image_id,
        "CXV_GIT_COMMIT": commit,
        "CXV_GIT_DIRTY": "1" if dirty else "0",
        "CXV_CACHE_DIR": CONTAINER_CACHE,
        "HOME": CONTAINER_HOME_DIR,
        "HF_HOME": CONTAINER_HF,
        "XDG_CACHE_HOME": f"{CONTAINER_CACHE}/xdg",
        "UNSLOTH_COMPILE_LOCATION": f"{CONTAINER_CACHE}/unsloth_compiled_cache",
        "TRITON_CACHE_DIR": f"{CONTAINER_CACHE}/triton",
        "TORCHINDUCTOR_CACHE_DIR": f"{CONTAINER_CACHE}/inductor",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def prepare_mount_dirs(environ: Mapping[str, str]) -> tuple[Path, Path]:
    """Create (as the worker user) the host dirs behind the cache and HF mounts."""
    cache = cache_dir(environ) / HOST_CONTAINER_CACHE_SUBDIR
    hf = hf_cache_dir(environ)
    for d in (cache / "home", hf):
        d.mkdir(parents=True, exist_ok=True)
    return cache, hf


def docker_run_command(
    *,
    image: str,
    image_id: str,
    job_id: str,
    command: list[str],
    environ: Mapping[str, str],
    repo: Path,
    git: tuple[str, bool],
    uid: int | None = None,
    gid: int | None = None,
) -> list[str]:
    """The full `docker run` argv. Contains no secret values (secrets go by name via `-e NAME`)."""
    cache, hf = prepare_mount_dirs(environ)
    limit = _gb(mem_limit_gb(environ))
    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--ipc=host",
        "--network",
        "host",  # MLflow listens on 127.0.0.1 only
        "--label",
        f"{JOB_LABEL}={job_id}",
        "--user",
        f"{os.getuid() if uid is None else uid}:{os.getgid() if gid is None else gid}",
        "--memory",
        limit,
        "--memory-swap",
        limit,
        "-v",
        f"{repo}:{CONTAINER_REPO}",
        "-w",
        CONTAINER_REPO,
        "-v",
        f"{cache}:{CONTAINER_CACHE}",
        "-v",
        f"{hf}:{CONTAINER_HF}",
    ]
    fixed = container_env(job_id, image_id, git)
    for name, value in fixed.items():
        cmd += ["-e", f"{name}={value}"]
    for name in _pick(environ, PLAIN_ENV + SECRET_ENV):
        if name not in fixed:
            cmd += ["-e", name]  # value comes from the docker client's env
    return [*cmd, image_ref(image), *command]


def launch_spec(
    *,
    image: str | None,
    command: list[str],
    job_id: str,
    environ: Mapping[str, str],
    repo: Path,
    run: Runner = subprocess.run,
) -> tuple[list[str], dict[str, str], str | None]:
    """(argv, env, image_id) for a job. Raises LaunchError if it cannot be launched safely."""
    env = job_env(environ, job_id)
    if image is None:
        return command, env, None
    image_id = resolve_image_id(image, run)
    argv = docker_run_command(
        image=image,
        image_id=image_id,
        job_id=job_id,
        command=command,
        environ=environ,
        repo=repo,
        git=git_state(repo),
    )
    return argv, env, image_id
