"""Per-stage checkpoints for ``cxv data build`` (task 1.7).

After a stage finishes, its output is written to ``<build_dir>/.stages/<stage>.jsonl`` with a small
``<stage>.meta.json`` (key, row count, sha256, the stage report). A re-run whose key matches
reuses it. The key is a hash of the stage input, the stage's resolved config and the code version
(the stage modules' source, the Python version and the versions of the libraries the stage uses),
so a change of any of them is a miss.

``clean`` is the exception: its output is unredacted text, so it is never written to disk. Only
``clean.meta.json`` is saved (key, row count, by-source counts, sha256 of the output, report
counts). ``redact`` is keyed on that recorded sha256, so when the clean key and the redact key both
match, clean does not run at all; on a redact miss, clean is recomputed in memory.

The ``.jsonl`` files hold *redacted* conversations: they live in the build directory only (never
in git, never uploaded: ``publish`` pushes an explicit allow-list; the default location is under
``CXV_CACHE_DIR``) and are written with the same default permissions as the other build outputs.
Writes are atomic: tmp file plus rename, meta last (the meta is the commit marker).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from types import ModuleType
from typing import Any

from cx_voice.common.schemas import Conversation

log = logging.getLogger(__name__)

STAGES_DIR = ".stages"
FORMAT_VERSION = 1


def jsonl_bytes(convs: Iterable[Conversation]) -> bytes:
    return b"".join(c.model_dump_json().encode("utf-8") + b"\n" for c in convs)


def sha256_hex(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _library_versions(names: Iterable[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "absent"
    return out


_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*")


def runtime_libraries(roots: Iterable[str], extra: Iterable[str] = ()) -> tuple[str, ...]:
    """``roots``, their direct non-extra requirements and ``extra``, sorted.

    Redaction output depends on the whole analysis stack, not only on the top-level packages.
    """
    names = {*roots, *extra}
    for root in roots:
        try:
            reqs = metadata.requires(root) or []
        except metadata.PackageNotFoundError:
            continue
        for req in reqs:
            m = _NAME.match(req)
            if m and "extra ==" not in req:
                names.add(m.group(0))
    return tuple(sorted(names))


def code_version(modules: Iterable[ModuleType], libraries: Iterable[str] = ()) -> dict[str, Any]:
    """Hashes of the modules' source, library versions and Python (uncommitted edits count)."""
    files = {}
    for m in modules:
        path = getattr(m, "__file__", None)
        files[m.__name__] = sha256_hex(Path(path).read_bytes()) if path else "unknown"
    return {
        "format": FORMAT_VERSION,
        "python": list(sys.version_info[:2]),
        "files": files,
        "libraries": _library_versions(libraries),
    }


def stage_key(input_sha: str, config: Any, code: Any) -> str:
    """Hash of the stage input, its resolved config and the code version."""
    blob = json.dumps(
        {"input": input_sha, "config": config, "code": code}, sort_keys=True, default=str
    )
    return sha256_hex(blob.encode("utf-8"))


# --- reports -----------------------------------------------------------------------------------


def _enc(value: Any) -> Any:
    if isinstance(value, Counter):
        pairs = [[list(k) if isinstance(k, tuple) else k, n] for k, n in value.items()]
        return {"__counter__": pairs}
    if isinstance(value, list):
        return [_enc(v) for v in value]
    if isinstance(value, tuple):
        return list(value)
    return value


def _dec(value: Any) -> Any:
    if isinstance(value, dict) and "__counter__" in value:
        return Counter(
            {(tuple(k) if isinstance(k, list) else k): n for k, n in value["__counter__"]}
        )
    if isinstance(value, list):
        return [tuple(v) if isinstance(v, list) else v for v in value]
    return value


def report_to_json(report: Any) -> dict[str, Any]:
    """A report dataclass (``CleanReport`` ...) as plain JSON. Counters keep tuple keys."""
    return {f.name: _enc(getattr(report, f.name)) for f in dataclasses.fields(report)}


def report_from_json[R](cls: type[R], data: dict[str, Any]) -> R:
    """Inverse of :func:`report_to_json`."""
    base = cls()
    for f in dataclasses.fields(base):  # type: ignore[arg-type]
        if f.name in data:
            setattr(base, f.name, _dec(data[f.name]))
    return base


# --- store -------------------------------------------------------------------------------------


@dataclass
class Cached:
    convs: list[Conversation]
    sha256: str
    report: dict[str, Any]


def _atomic_write(path: Path, blob: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    try:
        tmp.write_bytes(blob)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class StageCache:
    """Reads and writes stage checkpoints under ``<build_dir>/.stages``."""

    def __init__(self, build_dir: Path, *, enabled: bool = True, reuse: bool = True):
        self.dir = build_dir / STAGES_DIR
        self.enabled = enabled
        """False: neither read nor write (a stage that cannot be keyed safely)."""
        self.reuse = reuse
        """False (``--no-stage-cache``): recompute everything, still save the fresh output."""

    def _paths(self, stage: str) -> tuple[Path, Path]:
        return self.dir / f"{stage}.jsonl", self.dir / f"{stage}.meta.json"

    def load(self, stage: str, key: str) -> Cached | None:
        """The saved stage when its key matches and its file is intact; else ``None``."""
        if not (self.enabled and self.reuse):
            return None
        data_path, meta_path = self._paths(stage)
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            blob = data_path.read_bytes()
            if meta.get("key") != key or sha256_hex(blob) != meta.get("sha256"):
                return None
            convs = [Conversation.model_validate_json(ln) for ln in blob.splitlines() if ln]
            if len(convs) != meta.get("n"):
                return None
        except (OSError, ValueError):
            return None
        return Cached(convs, meta["sha256"], meta.get("report", {}))

    def load_meta(self, stage: str, key: str) -> dict[str, Any] | None:
        """Meta of a meta-only stage (``clean``) when its key matches; else ``None``."""
        if not (self.enabled and self.reuse):
            return None
        try:
            meta = json.loads(self._paths(stage)[1].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return meta if isinstance(meta, dict) and meta.get("key") == key else None

    def save_meta(self, stage: str, key: str, meta: dict[str, Any]) -> None:
        """Write only ``<stage>.meta.json`` (no data file: used for ``clean``, unredacted)."""
        if not self.enabled:
            return
        path = self._paths(stage)[1]
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            self._paths(stage)[0].unlink(missing_ok=True)  # never leave an old data file behind
            _atomic_write(path, json.dumps({**meta, "key": key}, sort_keys=True).encode("utf-8"))
        except OSError as exc:
            log.warning("stage cache: could not save %s (%s)", stage, type(exc).__name__)

    def save(self, stage: str, key: str, blob: bytes, n: int, report: dict[str, Any]) -> None:
        """Write the stage output (``blob`` is :func:`jsonl_bytes`) then its meta, atomically.

        A failed write only costs the cache: it is logged and the build goes on.
        """
        if not self.enabled:
            return
        data_path, meta_path = self._paths(stage)
        meta = {"key": key, "n": n, "sha256": sha256_hex(blob), "report": report}
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            meta_path.unlink(missing_ok=True)  # no stale meta next to a half-replaced data file
            _atomic_write(data_path, blob)
            _atomic_write(meta_path, json.dumps(meta, sort_keys=True).encode("utf-8"))
        except OSError as exc:
            log.warning("stage cache: could not save %s (%s)", stage, type(exc).__name__)
