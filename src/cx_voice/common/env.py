"""Typed settings from the process env plus the optional repo-root ``.env`` (NFR-6).

Secrets are ``SecretStr`` (never in repr, logs or errors). Errors name variables, never values.
The process env wins over the file. The file must be mode 600 or it is refused.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel, SecretStr

ENV_FILE_VAR = "CXV_ENV_FILE"
REQUIRED = ("HF_TOKEN", "HF_ORG", "MLFLOW_TRACKING_URI")
_SECRETS = {
    "HF_TOKEN": "hf_token",
    "MLFLOW_TRACKING_USERNAME": "mlflow_tracking_username",
    "MLFLOW_TRACKING_PASSWORD": "mlflow_tracking_password",
    "CXV_PSEUDONYM_SALT": "cxv_pseudonym_salt",
    "ANTHROPIC_API_KEY": "anthropic_api_key",
}
_TEXT = {
    "MLFLOW_EXPERIMENT_NAME": "mlflow_experiment_name",
    "CXV_JUDGE_MODEL": "cxv_judge_model",
    "CXV_CLAUDE_BIN": "cxv_claude_bin",
}
_FLOATS = {
    "CXV_MEM_FLOOR_GB": "cxv_mem_floor_gb",
    "CXV_JOB_MEM_LIMIT_GB": "cxv_job_mem_limit_gb",
    "CXV_GPU_MEM_FRACTION": "cxv_gpu_mem_fraction",
    "CXV_CLAUDE_TIMEOUT_S": "cxv_claude_timeout_s",
    "CXV_TRACE_SAMPLE": "cxv_trace_sample",
}
_PATHS = {"CXV_CACHE_DIR": "cxv_cache_dir", "CXV_RUNS_DIR": "cxv_runs_dir"}


CONTEXT_ENV: Mapping[str, str] = {
    "CXV_SESSION": "cxv.session",
    "CXV_TASK": "cxv.task",
    "CXV_PR": "cxv.pr",
}
"""Optional, non-secret env vars copied as tags onto every MLflow run CX Voice creates (who ran
it, for which task and PR). Read from the process environment, not from ``.env``."""
_MAX_TAG = 250


def context_tags(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """``cxv.session`` / ``cxv.task`` / ``cxv.pr`` from ``CXV_SESSION`` / ``CXV_TASK`` /
    ``CXV_PR`` (default ``os.environ``); unset or blank variables give no tag."""
    env = os.environ if environ is None else environ
    return {
        tag: value.strip()[:_MAX_TAG]
        for name, tag in CONTEXT_ENV.items()
        if (value := env.get(name, "")).strip()
    }


class SettingsError(RuntimeError):
    """Missing or invalid settings. Never contains a value."""


class Settings(BaseModel, frozen=True):
    hf_token: SecretStr
    hf_org: str
    mlflow_tracking_uri: str
    mlflow_tracking_username: SecretStr | None = None
    mlflow_tracking_password: SecretStr | None = None
    mlflow_experiment_name: str = "cx-voice"
    cxv_mem_floor_gb: float = 18.0
    cxv_job_mem_limit_gb: float = 100.0
    cxv_cache_dir: Path = Path("~/.cache/cx-voice").expanduser()
    cxv_runs_dir: Path = Path("~/.local/share/cx-voice/runs").expanduser()
    cxv_pseudonym_salt: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    cxv_gpu_mem_fraction: float = 0.85
    cxv_watchdog_max_read_failures: int = 5
    cxv_judge_model: str | None = None
    cxv_judge_concurrency: int = 4
    """Parallel ``claude -p`` calls for the ``claude_cli`` judge backend."""
    cxv_redact_workers: int | None = None
    """Redaction processes (``CXV_REDACT_WORKERS``); ``None``: ``default_redact_workers()``."""
    cxv_claude_timeout_s: float = 180.0
    cxv_claude_bin: str = "claude"
    cxv_trace_sample: float | None = None
    """Fraction (0-1) of judge calls recorded as MLflow traces (``CXV_TRACE_SAMPLE``); ``None``:
    see :func:`default_trace_sample`."""


def find_env_file(start: Path | None = None) -> Path:
    """``.env`` next to the nearest ``pyproject.toml`` at or above ``start`` (default cwd)."""
    here = (start or Path.cwd()).resolve()
    for d in (here, *here.parents):
        if (d / "pyproject.toml").is_file():
            return d / ".env"
    return here / ".env"


def parse_env_file(path: Path) -> dict[str, str]:
    """``KEY=VALUE`` lines; blanks, ``#`` comments and ``export`` are tolerated."""
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip().removeprefix("export ").strip()] = value
    return values


def _read_file(env_file: Path | None, environ: Mapping[str, str]) -> dict[str, str]:
    if environ.get("CXV_JOB_ID"):
        return {}  # inside a queue job: settings come from the allowlisted env, never a .env
    explicit = env_file or (Path(environ[ENV_FILE_VAR]) if environ.get(ENV_FILE_VAR) else None)
    path = explicit or find_env_file()
    if not path.is_file():
        if explicit:
            raise SettingsError(f"env file not found: {path}")
        return {}
    if path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SettingsError(f"env file {path} is accessible by others; run: chmod 600 {path}")
    return parse_env_file(path)


def default_redact_workers(cpus: int | None = None) -> int:
    """``min(8, cpu_count - 2)``, at least 1: each worker holds a ~1-2 GB spaCy model."""
    n = cpus if cpus is not None else (os.cpu_count() or 1)
    return max(1, min(8, n - 2))


def default_trace_sample(score_limit: int | None) -> float:
    """Pilots (``--score-limit``) trace every call; full builds trace 2% (cost and UI noise)."""
    return 1.0 if score_limit is not None else 0.02


def trace_sample(settings: Settings, score_limit: int | None) -> float:
    if settings.cxv_trace_sample is not None:
        return settings.cxv_trace_sample
    return default_trace_sample(score_limit)


def _number(name: str, raw: str, kind: type[float] | type[int]) -> float:
    try:
        return kind(raw)
    except ValueError:
        raise SettingsError(f"{name} must be a {kind.__name__}") from None


def _check_uri(uri: str) -> None:
    """Credentials belong in MLFLOW_TRACKING_USERNAME/PASSWORD, not in the URI."""
    try:
        parts = urlsplit(uri)
        bad = bool(parts.username or parts.password or "@" in parts.netloc)
    except ValueError:
        bad = True
    if bad:
        raise SettingsError("MLFLOW_TRACKING_URI must not contain user:pass@ or be malformed")


def load_settings(
    env_file: Path | None = None, environ: Mapping[str, str] | None = None
) -> Settings:
    """Merge ``environ`` (default ``os.environ``) over the env file and validate."""
    environ = os.environ if environ is None else environ
    merged = _read_file(env_file, environ)
    merged.update({k: v for k, v in environ.items() if v != ""})
    missing = [n for n in REQUIRED if not merged.get(n)]
    if missing:
        raise SettingsError(f"missing required setting(s): {', '.join(missing)}")
    _check_uri(merged["MLFLOW_TRACKING_URI"])
    kw: dict[str, object] = {
        "hf_org": merged["HF_ORG"],
        "mlflow_tracking_uri": merged["MLFLOW_TRACKING_URI"],
    }
    for var, field in _SECRETS.items():
        if merged.get(var):
            kw[field] = SecretStr(merged[var])
    for var, field in _TEXT.items():
        if merged.get(var):
            kw[field] = merged[var]
    for var, field in _FLOATS.items():
        if merged.get(var):
            kw[field] = _number(var, merged[var], float)
    if merged.get("CXV_WATCHDOG_MAX_READ_FAILURES"):
        raw = merged["CXV_WATCHDOG_MAX_READ_FAILURES"]
        kw["cxv_watchdog_max_read_failures"] = int(
            _number("CXV_WATCHDOG_MAX_READ_FAILURES", raw, int)
        )
    if merged.get("CXV_JUDGE_CONCURRENCY"):
        raw = merged["CXV_JUDGE_CONCURRENCY"]
        kw["cxv_judge_concurrency"] = int(_number("CXV_JUDGE_CONCURRENCY", raw, int))
    if merged.get("CXV_REDACT_WORKERS"):
        raw = merged["CXV_REDACT_WORKERS"]
        workers = int(_number("CXV_REDACT_WORKERS", raw, int))
        if workers < 1:
            raise SettingsError("CXV_REDACT_WORKERS must be >= 1")
        kw["cxv_redact_workers"] = workers
    sample = kw.get("cxv_trace_sample")
    if isinstance(sample, float) and not 0.0 <= sample <= 1.0:
        raise SettingsError("CXV_TRACE_SAMPLE must be between 0 and 1")
    for var, field in _PATHS.items():
        if merged.get(var):
            kw[field] = Path(merged[var]).expanduser()
    return Settings.model_validate(kw)


def resolve_runs_dir(
    env_file: Path | None = None, environ: Mapping[str, str] | None = None
) -> Path:
    """``CXV_RUNS_DIR`` (process env over the repo ``.env``) or the default, without the other
    required settings: for read-only commands that need no Hub or MLflow (``cxv eval grounded``
    without a judge, ``cxv data freeze list``)."""
    environ = os.environ if environ is None else environ
    merged = _read_file(env_file, environ)
    merged.update({k: v for k, v in environ.items() if v != ""})
    value = merged.get("CXV_RUNS_DIR")
    return Path(value).expanduser() if value else Path("~/.local/share/cx-voice/runs").expanduser()


def get_secret(
    name: str, env_file: Path | None = None, environ: Mapping[str, str] | None = None
) -> SecretStr | None:
    """One optional secret by variable name (process env over the repo ``.env``), read at call time.

    For secrets that are not part of :class:`Settings` (e.g. the ``OSCAR_RAG_API_KEY`` named by
    ``retriever.api_key_env``). ``None`` when unset or empty. Errors never contain a value.
    """
    environ = os.environ if environ is None else environ
    value = environ.get(name) or _read_file(env_file, environ).get(name)
    return SecretStr(value) if value else None


def get_env_value(
    name: str, env_file: Path | None = None, environ: Mapping[str, str] | None = None
) -> str | None:
    """One optional non-secret knob that is not part of :class:`Settings` (process env over the
    repo ``.env``), read at call time. ``None`` when unset or empty."""
    environ = os.environ if environ is None else environ
    return environ.get(name) or _read_file(env_file, environ).get(name) or None
