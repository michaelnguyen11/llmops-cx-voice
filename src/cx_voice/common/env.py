"""Typed settings from the process env, with an optional gitignored repo ``.env`` file (NFR-6).

Tokens are ``SecretStr`` so they never show up in ``repr``, ``str`` or logs. Error messages
name the variable only, never a value.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, SecretStr

ENV_FILE_VAR = "CXV_ENV_FILE"

DEFAULT_CACHE_DIR = "~/.cache/cx-voice"

REQUIRED = ("HF_TOKEN", "HF_ORG", "MLFLOW_TRACKING_URI")


def default_env_file(start: Path | None = None) -> Path:
    """``.env`` in the repo root: the nearest dir at or above ``start`` (default cwd) that has
    a ``pyproject.toml``; falls back to ``start/.env``."""
    here = (start or Path.cwd()).resolve()
    for d in (here, *here.parents):
        if (d / "pyproject.toml").is_file():
            return d / ".env"
    return here / ".env"


class SettingsError(RuntimeError):
    """Raised for missing or invalid settings. Never contains a value."""


class Settings(BaseModel, frozen=True):
    hf_token: SecretStr
    hf_org: str
    mlflow_tracking_uri: str
    mlflow_tracking_username: SecretStr | None = None
    mlflow_tracking_password: SecretStr | None = None
    cxv_pseudonym_salt: SecretStr | None = None
    mlflow_experiment_name: str = "cx-voice"
    ollama_host: str = "http://127.0.0.1:11434"
    cxv_mem_floor_gb: float = 18.0
    cxv_cache_dir: Path = Path(DEFAULT_CACHE_DIR).expanduser()


def cache_dir(environ: Mapping[str, str] | None = None) -> Path:
    """The cache root: ``CXV_CACHE_DIR`` or the default. Needs no secrets, so the queue and
    other ops code can use it without ``load_settings``."""
    environ = os.environ if environ is None else environ
    return Path(environ.get("CXV_CACHE_DIR") or DEFAULT_CACHE_DIR).expanduser()


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines. Blank lines, ``#`` comments and ``export`` are tolerated."""
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def _refuse_if_open(path: Path) -> None:
    """NFR-6: never load secrets from a file that group or others can access."""
    if path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SettingsError(
            f"env file {path} is accessible by group or others; run: chmod 600 {path}"
        )


def _read_file_values(env_file: Path | None, environ: Mapping[str, str]) -> dict[str, str]:
    explicit = env_file is not None or ENV_FILE_VAR in environ
    if env_file is not None:
        path = env_file
    elif ENV_FILE_VAR in environ:
        path = Path(environ[ENV_FILE_VAR])
    else:
        path = default_env_file()
    if not path.is_file():
        if explicit:
            raise SettingsError(f"env file not found: {path}")
        return {}
    _refuse_if_open(path)
    return parse_env_file(path)


def _float(name: str, raw: str) -> float:
    try:
        return float(raw)
    except ValueError:
        raise SettingsError(f"{name} must be a number") from None


def load_settings(
    env_file: Path | None = None, environ: Mapping[str, str] | None = None
) -> Settings:
    """Process env wins; the env file fills gaps.

    The file is ``env_file``, else ``$CXV_ENV_FILE``, else the repo-root ``.env`` (optional).
    """
    environ = os.environ if environ is None else environ
    merged = dict(_read_file_values(env_file, environ))
    merged.update({k: v for k, v in environ.items() if v != ""})
    missing = [name for name in REQUIRED if not merged.get(name)]
    if missing:
        raise SettingsError(f"missing required setting(s): {', '.join(missing)}")
    optional: dict[str, Any] = {}
    if "MLFLOW_EXPERIMENT_NAME" in merged:
        optional["mlflow_experiment_name"] = merged["MLFLOW_EXPERIMENT_NAME"]
    if "OLLAMA_HOST" in merged:
        optional["ollama_host"] = merged["OLLAMA_HOST"]
    if "CXV_MEM_FLOOR_GB" in merged:
        optional["cxv_mem_floor_gb"] = _float("CXV_MEM_FLOOR_GB", merged["CXV_MEM_FLOOR_GB"])
    if "CXV_CACHE_DIR" in merged:
        optional["cxv_cache_dir"] = cache_dir(merged)
    for var in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD", "CXV_PSEUDONYM_SALT"):
        if merged.get(var):
            optional[var.lower()] = SecretStr(merged[var])
    return Settings(
        hf_token=SecretStr(merged["HF_TOKEN"]),
        hf_org=merged["HF_ORG"],
        mlflow_tracking_uri=merged["MLFLOW_TRACKING_URI"],
        **optional,
    )
