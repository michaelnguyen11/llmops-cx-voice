"""Grounded eval freeze index (task G.11, ADR-018 amendment 6, spec 2.4 "Grounded eval freeze").

A local index under ``$CXV_RUNS_DIR/freeze/`` that outlives build directories::

    freeze/grounded-eval/<template_id>/eval-grounded-v<E>.json   one key file per (template id, E)
    freeze/blobs/<sha256>.jsonl                                  a byte copy of every frozen file
    freeze/.lock                                                 lock file for writers

The on-disk format is ``cx-voice/eval-freeze/v1`` (:data:`FORMAT`); any change bumps it and the
spec. This module is deliberately light (pydantic and the standard library only) so eval code can
import it. Reading is fail closed: a key file that does not parse or validate, an unknown format
or a blob whose sha256 differs from its name raises :class:`FreezeIndexError`; it is never read as
an empty index. Writes take an exclusive ``flock``, write a temp file, fsync, ``os.replace`` and
fsync the directory, so a crash leaves the old or the new key file, never a mix.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

FORMAT: Final = "cx-voice/eval-freeze/v1"
KIND: Final = "grounded"
FREEZE_DIR: Final = "freeze"
KEY_DIR: Final = "grounded-eval"
BLOB_DIR: Final = "blobs"
LOCK_FILE: Final = ".lock"
ARTIFACT_DIR: Final = "eval_freeze"
"""MLflow artifact directory of a key-file copy: ``eval_freeze/<tag>.json``."""

FreezeState = Literal["new", "adopted", "replaced", "skipped", "pilot"]
EvalStatusName = Literal["final", "provisional", "superseded", "unregistered"]
Registered = Literal["build", "migration"]

_NAME = re.compile(r"^eval-grounded-v(\d+)\.jsonl$")
_KEY_NAME = re.compile(r"^eval-grounded-v(\d+)\.json$")
_TEMPLATE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class FreezeRefused(RuntimeError):
    """The freeze index refuses (CLI exit 3)."""


class FreezeIndexError(FreezeRefused):
    """The index cannot be read (corrupt, unknown format, missing blob): never read as empty."""


class FreezeConflict(FreezeRefused):
    """A build would change a frozen eval (``FrozenEvalError`` in the build path)."""


def grounded_tag(eval_version: int) -> str:
    return f"eval-grounded-v{eval_version}"


def grounded_path(eval_version: int) -> str:
    return f"grounded/eval/eval-grounded-v{eval_version}.jsonl"


def eval_version_of_name(name: str) -> int | None:
    """``E`` of a file named ``eval-grounded-v<E>.jsonl`` (``None`` for any other name)."""
    m = _NAME.fullmatch(name)
    return int(m.group(1)) if m else None


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- model -----------------------------------------------------------------------------------


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SupersedesRef(_Model):
    sha256: str
    mlflow_run_id: str


class SupersededBy(_Model):
    sha256: str
    mlflow_run_id: str
    at: str


class PublishedRef(_Model):
    repo: str
    version: str
    revision: str
    tagged: bool


class FreezeEntry(_Model):
    sha256: str
    content_digest: str
    rows: int
    template_sha256: str
    scored: bool
    provisional: bool
    build_dir: str
    config_hash: str
    mlflow_run_id: str
    git_sha: str
    git_dirty: bool
    frozen_at: str
    registered_by: Registered
    supersedes: SupersedesRef | None = None
    superseded_by: SupersededBy | None = None
    published: list[PublishedRef] = []

    @model_validator(mode="after")
    def _consistent(self) -> FreezeEntry:
        if not _SHA.fullmatch(self.sha256):
            raise ValueError("sha256 is not a hex digest")
        if self.provisional == self.scored:
            raise ValueError("provisional must equal (not scored)")
        if not self.mlflow_run_id:
            raise ValueError("mlflow_run_id must not be empty")
        return self


class FreezeKeyFile(_Model):
    format: str
    kind: str
    template_id: str
    eval_version: int
    tag: str
    path: str
    entries: list[FreezeEntry]

    @model_validator(mode="after")
    def _consistent(self) -> FreezeKeyFile:
        if self.format != FORMAT or self.kind != KIND:
            raise ValueError(f"unknown format {self.format!r} / kind {self.kind!r}")
        if self.tag != grounded_tag(self.eval_version) or self.path != grounded_path(
            self.eval_version
        ):
            raise ValueError("tag or path does not match eval_version")
        if not self.entries:
            raise ValueError("a key file has at least one entry")
        if sum(1 for e in self.entries if e.superseded_by is None) != 1:
            raise ValueError("exactly one entry must have superseded_by null")
        return self

    @property
    def current(self) -> FreezeEntry:
        return next(e for e in self.entries if e.superseded_by is None)

    def text(self) -> str:
        data = self.model_dump(mode="json")
        return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def new_key_file(template_id: str, eval_version: int, entries: list[FreezeEntry]) -> FreezeKeyFile:
    return FreezeKeyFile(
        format=FORMAT,
        kind=KIND,
        template_id=template_id,
        eval_version=eval_version,
        tag=grounded_tag(eval_version),
        path=grounded_path(eval_version),
        entries=entries,
    )


# --- files -----------------------------------------------------------------------------------


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path: Path, data: bytes) -> None:
    """Temp file next to ``path``, fsync, ``os.replace``, then fsync the directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise
    _fsync_dir(path.parent)


def _check_template_id(template_id: str) -> str:
    if not _TEMPLATE_ID.fullmatch(template_id):
        raise FreezeIndexError(f"template id {template_id!r} is not usable as a directory name")
    return template_id


class FreezeIndex:
    """The index under ``<runs_dir>/freeze``. Reads need no lock; writes use :meth:`transaction`."""

    def __init__(self, runs_dir: Path) -> None:
        self.root = runs_dir / FREEZE_DIR

    # -- paths -------------------------------------------------------------------------------

    def key_path(self, template_id: str, eval_version: int) -> Path:
        name = f"{grounded_tag(eval_version)}.json"
        return self.root / KEY_DIR / _check_template_id(template_id) / name

    def blob_path(self, sha256: str) -> Path:
        if not _SHA.fullmatch(sha256):
            raise FreezeIndexError("blob name is not a sha256")
        return self.root / BLOB_DIR / f"{sha256}.jsonl"

    def relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    # -- reads -------------------------------------------------------------------------------

    def _read_key(self, path: Path, template_id: str, eval_version: int) -> FreezeKeyFile:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise FreezeIndexError(
                f"freeze key file {path} cannot be read ({type(exc).__name__}); see the freeze "
                "index recovery in docs/runbooks/grounded-training.md"
            ) from None
        if not isinstance(raw, dict) or raw.get("format") != FORMAT:
            raise FreezeIndexError(
                f"freeze key file {path} has an unknown format "
                f"({raw.get('format') if isinstance(raw, dict) else None!r}, expected {FORMAT})"
            )
        try:
            key = FreezeKeyFile.model_validate(raw)
        except ValidationError as exc:
            raise FreezeIndexError(
                f"freeze key file {path} is invalid ({exc.error_count()} errors)"
            ) from None
        if key.template_id != template_id or key.eval_version != eval_version:
            raise FreezeIndexError(f"freeze key file {path} does not match its location")
        return key

    def _template_dirs(self) -> list[Path]:
        base = self.root / KEY_DIR
        try:
            return sorted(p for p in base.iterdir() if p.is_dir())
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise FreezeIndexError(f"cannot read {base} ({type(exc).__name__})") from None

    def keys_for(self, eval_version: int) -> list[FreezeKeyFile]:
        """Every key file with this ``E`` (at most one is expected: an ``E`` has one template)."""
        out = []
        for d in self._template_dirs():
            path = d / f"{grounded_tag(eval_version)}.json"
            if path.is_file():
                out.append(self._read_key(path, d.name, eval_version))
        return out

    def all_keys(self) -> list[FreezeKeyFile]:
        out = []
        for d in self._template_dirs():
            for path in sorted(d.iterdir()):
                m = _KEY_NAME.fullmatch(path.name)
                if m and path.is_file():
                    out.append(self._read_key(path, d.name, int(m.group(1))))
        return out

    def key_for_eval(self, eval_version: int) -> FreezeKeyFile | None:
        keys = self.keys_for(eval_version)
        if len(keys) > 1:
            names = ", ".join(sorted(k.template_id for k in keys))
            raise FreezeIndexError(f"E={eval_version} has key files for several templates: {names}")
        return keys[0] if keys else None

    def read_blob(self, sha256: str) -> bytes:
        path = self.blob_path(sha256)
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise FreezeIndexError(
                f"blob {sha256[:12]} cannot be read ({type(exc).__name__})"
            ) from None
        if sha256_hex(data) != sha256:
            raise FreezeIndexError(f"blob {path} does not match its sha256 name")
        return data

    def blob_state(self, sha256: str) -> Literal["ok", "missing"]:
        """``missing`` when absent; a blob with the wrong content raises (never ``ok``)."""
        if not self.blob_path(sha256).exists():
            return "missing"
        self.read_blob(sha256)
        return "ok"

    # -- writes ------------------------------------------------------------------------------

    @contextmanager
    def transaction(self) -> Iterator[FreezeTransaction]:
        """Exclusive ``flock`` on ``freeze/.lock`` for a read, change, write."""
        self.root.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.root / LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield FreezeTransaction(self)
        finally:
            os.close(fd)  # closing releases the lock

    def _write_blob(self, data: bytes) -> str:
        sha = sha256_hex(data)
        path = self.blob_path(sha)
        if path.exists() and sha256_hex(path.read_bytes()) == sha:
            return sha
        atomic_write(path, data)
        if sha256_hex(path.read_bytes()) != sha:
            raise FreezeIndexError(f"blob {sha[:12]} changed after it was written")
        return sha

    def _write_key(self, key: FreezeKeyFile) -> Path:
        path = self.key_path(key.template_id, key.eval_version)
        atomic_write(path, key.text().encode("utf-8"))
        return path


# --- lookup (eval and publish) ---------------------------------------------------------------


@dataclass(frozen=True)
class EvalStatus:
    status: EvalStatusName
    sha256: str
    eval_version: int | None = None
    key: FreezeKeyFile | None = None
    entry: FreezeEntry | None = None

    def as_dict(self) -> dict[str, Any]:
        e, k = self.entry, self.key
        return {
            "status": self.status,
            "tag": k.tag if k else None,
            "template_id": k.template_id if k else None,
            "eval_version": self.eval_version,
            "sha256": self.sha256,
            "scored": e.scored if e else None,
            "provisional": e.provisional if e else None,
            "mlflow_run_id": e.mlflow_run_id if e else None,
        }


def lookup(index: FreezeIndex, file_name: str, sha256: str) -> EvalStatus:
    """Status of an eval file: the key by the ``E`` of its name, then its sha256 within that key.

    The current entry wins over a superseded one with the same sha256; entries of other keys are
    never consulted. A file not named ``eval-grounded-v<E>.jsonl`` is ``unregistered``.
    """
    version = eval_version_of_name(file_name)
    if version is None:
        return EvalStatus("unregistered", sha256)
    key = index.key_for_eval(version)
    if key is None:
        return EvalStatus("unregistered", sha256, version)
    cur = key.current
    if cur.sha256 == sha256:
        return EvalStatus("provisional" if cur.provisional else "final", sha256, version, key, cur)
    old = [e for e in key.entries if e.sha256 == sha256]
    if old:
        return EvalStatus("superseded", sha256, version, key, old[-1])
    return EvalStatus("unregistered", sha256, version, key)


# --- build decision --------------------------------------------------------------------------


@dataclass(frozen=True)
class Provenance:
    build_dir: str
    config_hash: str
    mlflow_run_id: str
    git_sha: str
    git_dirty: bool


@dataclass
class FreezePlan:
    state: Literal["new", "adopted", "replaced"]
    key: FreezeKeyFile
    current: FreezeEntry
    data: bytes
    """The bytes the build directory file gets (adopted bytes come from the blob)."""
    changed: bool
    warnings: list[str] = field(default_factory=list)


@dataclass
class FreezeContext:
    """What a grounded build needs to take its freeze decision (built by ``cli_ops``)."""

    index: FreezeIndex
    provenance: Provenance
    freeze_unscored_eval: bool = False
    replace_provisional_eval: bool = False
    allow_provisional: bool = False
    log_artifact: Any = None
    """``(artifact_path, text) -> None`` logging a key-file copy to the build's MLflow run."""
    warnings: list[str] = field(default_factory=list)


def _bump(eval_version: int) -> str:
    return f"bump the eval version (--eval-version {eval_version + 1})"


class FreezeTransaction:
    """Decisions and writes under the index lock."""

    def __init__(self, index: FreezeIndex) -> None:
        self.index = index

    def _key_for(self, template_id: str, eval_version: int) -> FreezeKeyFile | None:
        keys = self.index.keys_for(eval_version)
        for k in keys:
            if k.template_id != template_id:
                raise FreezeConflict(
                    f"eval version {eval_version} is bound to template {k.template_id!r} in the "
                    f"freeze index, this build has template {template_id!r}: a new template needs "
                    f"a new E; {_bump(eval_version)}"
                )
        return keys[0] if keys else None

    def decide(
        self,
        *,
        template_id: str,
        template_sha256: str,
        eval_version: int,
        data: bytes,
        content_digest: str,
        rows: int,
        scored: bool,
        freeze_unscored_eval: bool,
        replace_provisional_eval: bool,
        provenance: Provenance,
    ) -> FreezePlan:
        """The build x index table of spec 2.4 (the unscored-without-flag row never gets here)."""
        if not scored and not freeze_unscored_eval:
            raise ValueError("an unscored build freezes only with --freeze-unscored-eval")
        key = self._key_for(template_id, eval_version)
        now = utc_now()
        sha = sha256_hex(data)
        entry = FreezeEntry(
            sha256=sha, content_digest=content_digest, rows=rows, template_sha256=template_sha256,
            scored=scored, provisional=not scored, build_dir=provenance.build_dir,
            config_hash=provenance.config_hash, mlflow_run_id=provenance.mlflow_run_id,
            git_sha=provenance.git_sha, git_dirty=provenance.git_dirty, frozen_at=now,
            registered_by="build",
        )  # fmt: skip
        if key is None:
            return FreezePlan(
                "new", new_key_file(template_id, eval_version, [entry]), entry, data, True
            )
        cur = key.current
        same = cur.content_digest == content_digest
        if scored and cur.provisional and replace_provisional_eval:
            return self._replace(key, cur, entry, data, same, now)
        if same:
            warn = []
            if scored and cur.provisional:
                warn.append(
                    f"the grounded eval equals the provisional freeze of {key.tag} (same content): "
                    "adopted, still PROVISIONAL; --replace-provisional-eval makes it final"
                )
            return FreezePlan("adopted", key, cur, self.index.read_blob(cur.sha256), False, warn)
        raise FreezeConflict(self._conflict(key, cur, scored, eval_version))

    @staticmethod
    def _conflict(key: FreezeKeyFile, cur: FreezeEntry, scored: bool, eval_version: int) -> str:
        head = f"{key.tag} is frozen for template {key.template_id!r} (sha256 {cur.sha256[:12]}"
        head += ", provisional)" if cur.provisional else ", final)"
        head += " and this build's grounded eval has different content: "
        if not cur.provisional:
            return head + f"a final freeze is never replaced; {_bump(eval_version)}"
        if not scored:
            return head + (
                "only a scored build replaces a provisional freeze (--replace-provisional-eval); "
                f"otherwise {_bump(eval_version)}"
            )
        return head + (
            "pass --replace-provisional-eval to replace the provisional freeze with this scored "
            f"build, or {_bump(eval_version)}"
        )

    def _replace(
        self,
        key: FreezeKeyFile,
        cur: FreezeEntry,
        entry: FreezeEntry,
        data: bytes,
        same: bool,
        now: str,
    ) -> FreezePlan:
        if same:  # the final entry keeps the frozen bytes (and their sha256)
            data = self.index.read_blob(cur.sha256)
            entry = entry.model_copy(update={"sha256": cur.sha256})
        entry = entry.model_copy(
            update={"supersedes": SupersedesRef(sha256=cur.sha256, mlflow_run_id=cur.mlflow_run_id)}
        )
        old = cur.model_copy(
            update={
                "superseded_by": SupersededBy(
                    sha256=entry.sha256, mlflow_run_id=entry.mlflow_run_id, at=now
                )
            }
        )
        entries = [old if e is cur else e for e in key.entries] + [entry]
        new_key = key.model_copy(update={"entries": entries})
        return FreezePlan(
            "replaced", FreezeKeyFile.model_validate(new_key.model_dump()), entry, data, True
        )

    def commit(self, plan: FreezePlan) -> Path | None:
        """Blob, then index entry. Returns the key file written (``None`` when unchanged)."""
        if not plan.changed:
            return None
        self.index._write_blob(plan.data)
        return self.index._write_key(plan.key)

    # -- other writers -----------------------------------------------------------------------

    def register(
        self,
        *,
        template_id: str,
        template_sha256: str,
        eval_version: int,
        data: bytes,
        content_digest: str,
        rows: int,
        provenance: Provenance,
        frozen_at: str,
    ) -> tuple[Path, FreezeKeyFile]:
        """Migration: one provisional entry for a key that has none (``registered_by``)."""
        if self._key_for(template_id, eval_version) is not None:
            raise FreezeConflict(
                f"{grounded_tag(eval_version)} already has an entry for {template_id!r}"
            )
        entry = FreezeEntry(
            sha256=sha256_hex(data), content_digest=content_digest, rows=rows,
            template_sha256=template_sha256, scored=False, provisional=True,
            build_dir=provenance.build_dir, config_hash=provenance.config_hash,
            mlflow_run_id=provenance.mlflow_run_id, git_sha=provenance.git_sha,
            git_dirty=provenance.git_dirty, frozen_at=frozen_at, registered_by="migration",
        )  # fmt: skip
        key = new_key_file(template_id, eval_version, [entry])
        self.index._write_blob(data)
        return self.index._write_key(key), key

    def record_published(
        self, template_id: str, eval_version: int, sha256: str, ref: PublishedRef
    ) -> tuple[Path | None, FreezeKeyFile]:
        """Add ``ref`` to the entry with ``sha256`` (the current one first); idempotent on
        (repo, version). Returns ``(path or None when nothing changed, key file)``."""
        key = self._key_for(template_id, eval_version)
        if key is None:
            raise FreezeIndexError(f"no freeze key for {template_id!r} E={eval_version}")
        match = [e for e in key.entries if e.sha256 == sha256]
        if not match:
            raise FreezeIndexError(f"{key.tag} has no entry with sha256 {sha256[:12]}")
        cur = key.current
        target = cur if cur.sha256 == sha256 else match[-1]
        kept = [p for p in target.published if (p.repo, p.version) != (ref.repo, ref.version)]
        updated = target.model_copy(update={"published": [*kept, ref]})
        if updated == target:
            return None, key
        entries = [updated if e is target else e for e in key.entries]
        new_key = FreezeKeyFile.model_validate(
            key.model_copy(update={"entries": entries}).model_dump()
        )
        return self.index._write_key(new_key), new_key


def freeze_record(
    index: FreezeIndex, key: FreezeKeyFile | None, entry: FreezeEntry | None, state: FreezeState,
    *, tag: str, template_id: str, eval_version: int, scored: bool | None,
) -> dict[str, Any]:  # fmt: skip
    """The ``eval_freeze`` object of ``grounded/manifest.json`` (spec 2.4 Manifest fields)."""
    return {
        "index": index.relative(index.key_path(template_id, eval_version)) if key else None,
        "tag": tag,
        "template_id": template_id,
        "eval_version": eval_version,
        "sha256": entry.sha256 if entry else None,
        "content_digest": entry.content_digest if entry else None,
        "scored": entry.scored if entry else scored,
        "provisional": entry.provisional if entry else None,
        "state": state,
        "frozen_at": entry.frozen_at if entry else None,
        "mlflow_run_id": entry.mlflow_run_id if entry else None,
        "supersedes": entry.supersedes.model_dump() if entry and entry.supersedes else None,
    }
