"""Glue for the grounded eval freeze (task G.11, spec 1 and 2.4 Grounded eval freeze).

Build preflight (the three flags), the :class:`~cx_voice.data.eval_freeze.FreezeContext` of a
build, and the ``cxv data freeze list | register | mark-published`` commands. Every refusal is
exit 3; the index is only written through ``eval_freeze``. Host code only.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cx_voice.common.config import load_data_config
from cx_voice.common.env import Settings
from cx_voice.common.hub import HubClient
from cx_voice.common.tracking import Tracker, TrackingError, TrackingServerError
from cx_voice.data import eval_freeze as fz
from cx_voice.data import grounded_publish as gp
from cx_voice.data.publish_errors import PublishRefused
from cx_voice.data.resplit import EVAL
from cx_voice.data.variants import freeze_digest

if TYPE_CHECKING:
    from cx_voice.common.config import DataConfig
    from cx_voice.data.build_tracking import BuildRecorder
    from cx_voice.data.cli_ops import BuildOptions

EXIT_ERROR, EXIT_REFUSED = 1, 3
Result = tuple[int, dict[str, Any]]
BUILD_RUN_TAG = "cxv.build_run"
KIND_TAG = "cxv.kind"
KIND = "eval_freeze"


def _refused(message: str) -> Result:
    return EXIT_REFUSED, {"status": "refused", "error": message}


def is_pilot(opts: BuildOptions) -> bool:
    return opts.limit is not None or opts.score_limit is not None or opts.label_limit is not None


def would_freeze(cfg: DataConfig, opts: BuildOptions) -> bool:
    """From what is known before the pipeline starts (spec 2.4 Terms): a ``grounded`` block, not a
    pilot, ``eval`` in ``--label-splits``, and scored (``--stored-only`` counts) or
    ``--freeze-unscored-eval``."""
    return (
        cfg.grounded is not None
        and not is_pilot(opts)
        and EVAL in opts.label_splits
        and (not opts.no_score or opts.freeze_unscored_eval)
    )


def freeze_guard(cfg: DataConfig, opts: BuildOptions) -> str | None:
    """Refusal text (exit 3, before the pipeline starts) for the freeze flags, or ``None``."""
    grounded = cfg.grounded is not None
    pilot = is_pilot(opts)
    if opts.replace_provisional_eval:
        if not grounded:
            return "--replace-provisional-eval needs a config with a grounded block"
        if opts.no_score:
            return "--replace-provisional-eval needs a scored build (drop --no-score)"
        if pilot:
            return (
                "--replace-provisional-eval is refused with --limit, --score-limit, --label-limit"
            )
    if opts.allow_provisional:
        if not grounded:
            return "--allow-provisional needs a config with a grounded block"
        if opts.no_publish:
            return "--allow-provisional is for the publish step: drop --no-publish"
    if not grounded:
        return None
    if opts.freeze_unscored_eval and pilot:
        return "--freeze-unscored-eval is refused with --limit, --score-limit, --label-limit"
    if opts.no_score and not opts.no_publish and EVAL in opts.label_splits:
        # only a build that labels eval would produce (or skip) a grounded eval
        if not opts.freeze_unscored_eval:
            return (
                "an unscored grounded build that labels eval writes no grounded eval "
                "(unscored_not_frozen) and its version could not be approved: build with scores, "
                "or pass --freeze-unscored-eval "
                "--allow-provisional to publish a provisional eval, or use --no-publish"
            )
        if not opts.allow_provisional:
            return (
                "an unscored grounded build with --freeze-unscored-eval has a PROVISIONAL eval, "
                "which publish refuses without --allow-provisional"
            )
    return None


def check_index(settings: Settings, opts: BuildOptions) -> None:
    """Fail before the long pipeline when the index of this ``E`` cannot be read."""
    fz.FreezeIndex(settings.cxv_runs_dir).key_for_eval(opts.eval_version)


def make_context(
    settings: Settings,
    opts: BuildOptions,
    rec: BuildRecorder,
    cfg_hash: str,
    git: tuple[str, bool],
) -> fz.FreezeContext:
    """The freeze context of a grounded build (needs the build's MLflow run: checked by the caller
    for a build that would freeze)."""
    tracker, run_id = rec.tracker, rec.run_id

    def log_artifact(artifact: str, text: str) -> None:
        if tracker is None or run_id is None:
            raise TrackingError("no MLflow run")
        tracker.log_text(run_id, text, artifact)

    return fz.FreezeContext(
        index=fz.FreezeIndex(settings.cxv_runs_dir),
        provenance=fz.Provenance("", cfg_hash, run_id or "", git[0], git[1]),
        freeze_unscored_eval=opts.freeze_unscored_eval,
        replace_provisional_eval=opts.replace_provisional_eval,
        allow_provisional=opts.allow_provisional,
        log_artifact=log_artifact,
    )


# --- list ------------------------------------------------------------------------------------


def run_list(runs_dir: Path) -> Result:
    index = fz.FreezeIndex(runs_dir)
    try:
        keys = index.all_keys()
        out = []
        for key in keys:
            data = key.model_dump(mode="json")
            data["current_sha256"] = key.current.sha256
            data["blobs"] = {e.sha256: index.blob_state(e.sha256) for e in key.entries}
            data["index"] = index.relative(index.key_path(key.template_id, key.eval_version))
            out.append(data)
    except fz.FreezeRefused as exc:
        return _refused(str(exc))
    return 0, {"status": "ok", "root": str(index.root), "keys": out}


# --- register (migration) --------------------------------------------------------------------


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_manifest(eval_file: Path) -> dict[str, Any]:
    path = eval_file.parent.parent / "manifest.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise fz.FreezeRefused(f"{path} cannot be read (expected grounded/manifest.json)") from None
    if not isinstance(data, dict):
        raise fz.FreezeRefused(f"{path} is not a JSON object")
    return data


def _check_run_manifest(tracker: Tracker, run_id: str, eval_path: str, sha: str) -> None:
    try:
        manifest = tracker.load_json_artifact(run_id, "manifest.json")
        listed = manifest["build"]["grounded"]["variants"]["files"][eval_path]["sha256"]
    except (TrackingError, KeyError, TypeError):
        raise fz.FreezeRefused(
            f"the manifest.json artifact of run {run_id} does not list {eval_path} under "
            "build.grounded.variants.files"
        ) from None
    if listed != sha:
        raise fz.FreezeRefused(
            f"run {run_id} lists {eval_path} with sha256 {str(listed)[:12]}, the file has "
            f"{sha[:12]}"
        )


def register_eval(
    index: fz.FreezeIndex, tracker: Tracker, eval_file: Path, run_id: str
) -> tuple[Path, fz.FreezeKeyFile, str, list[str]]:
    """Migration (spec 2.4): register ``eval_file`` as a PROVISIONAL entry of its key.

    Returns ``(key file, key, own run id, warnings)``. Raises :class:`FreezeRefused`.
    """
    version = fz.eval_version_of_name(eval_file.name)
    if version is None:
        raise fz.FreezeRefused(f"{eval_file.name} is not named eval-grounded-v<E>.jsonl")
    try:
        data = eval_file.read_bytes()
    except OSError:
        raise fz.FreezeRefused(f"{eval_file} cannot be read") from None
    sha = fz.sha256_hex(data)
    manifest = _read_manifest(eval_file)
    path = fz.grounded_path(version)
    listed = (manifest.get("files") or {}).get(path, {}).get("sha256")
    if listed != sha:
        raise fz.FreezeRefused(
            f"{eval_file.name} has sha256 {sha[:12]}, grounded/manifest.json lists "
            f"{str(listed)[:12]}"
        )
    if manifest.get("scored") is True:
        raise fz.FreezeRefused(
            "the manifest says scored: true; a final freeze is made only by a build"
        )
    template = manifest.get("template") or {}
    template_id, template_sha = template.get("id"), template.get("sha256")
    if not template_id or not template_sha:
        raise fz.FreezeRefused("grounded/manifest.json has no template id and sha256")
    try:
        tags = tracker.get_run_tags(run_id)
        end = tracker.get_run_end_time(run_id)
    except TrackingError:
        raise fz.FreezeRefused(f"MLflow run {run_id} does not exist or cannot be read") from None
    if end is None:
        raise fz.FreezeRefused(f"MLflow run {run_id} has not ended")
    git_sha, dirty = tags.get("cxv.git_sha"), tags.get("cxv.git_dirty")
    if not git_sha or dirty not in ("true", "false"):
        raise fz.FreezeRefused(f"run {run_id} has no cxv.git_sha / cxv.git_dirty tags")
    _check_run_manifest(tracker, run_id, path, sha)
    prov = fz.Provenance(
        str(eval_file.resolve().parent.parent.parent),
        tags.get("cxv.config_hash", "unknown"),
        run_id,
        git_sha,
        dirty == "true",
    )
    rows = len([ln for ln in data.splitlines() if ln.strip()])
    warnings: list[str] = []
    own = tracker.create_child_run(
        f"eval-freeze-register-{fz.grounded_tag(version)}",
        tags={KIND_TAG: KIND, BUILD_RUN_TAG: run_id},
    )
    try:
        with index.transaction() as tx:
            key_path, key = tx.register(
                template_id=str(template_id),
                template_sha256=str(template_sha),
                eval_version=version,
                data=data,
                content_digest=freeze_digest(data),
                rows=rows,
                provenance=prov,
                frozen_at=_iso(end),
            )
    except BaseException:
        tracker.finish_run(own, ok=False)
        raise
    try:
        tracker.log_text(own, key.text(), f"{fz.ARTIFACT_DIR}/{key.tag}.json")
    except Exception as exc:
        warnings.append(
            f"eval_freeze artifact not logged ({type(exc).__name__}): log {key.tag}.json again on "
            f"run {own} (docs/runbooks/grounded-training.md, Freeze index recovery)"
        )
    tracker.finish_run(own)
    return key_path, key, own, warnings


def run_register(
    settings: Settings, eval_file: Path, run_id: str, *, tracker: Tracker | None = None
) -> Result:
    try:
        tracker = tracker or Tracker(settings)
        tracker.check_server()
        index = fz.FreezeIndex(settings.cxv_runs_dir)
        key_path, key, own, warnings = register_eval(index, tracker, eval_file, run_id)
    except (fz.FreezeRefused, TrackingServerError) as exc:
        return _refused(str(exc))
    except (TrackingError, OSError, ValueError) as exc:
        return EXIT_ERROR, {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    entry = key.current
    return 0, {
        "status": "registered",
        "index": index.relative(key_path),
        "tag": key.tag,
        "template_id": key.template_id,
        "sha256": entry.sha256,
        "provisional": entry.provisional,
        "build_run": run_id,
        "mlflow_run_id": own,
        "warnings": warnings,
    }


# --- mark-published --------------------------------------------------------------------------


def _grounded_summary(manifest: Any) -> tuple[str, dict[str, Any]]:
    """``(eval path, build.grounded.variants)`` of a Hub manifest; refuses without a grounded
    eval."""
    build = manifest.get("build") if isinstance(manifest, dict) else None
    grounded = build.get("grounded") if isinstance(build, dict) else None
    if not grounded:
        raise PublishRefused("the manifest has no build.grounded section (not a grounded version)")
    variants = grounded.get("variants")
    files = variants.get("files") if isinstance(variants, dict) else None
    paths = gp.eval_files(files) if isinstance(files, dict) else []
    if not paths or not isinstance(variants, dict):
        raise PublishRefused("the manifest lists no grounded eval file")
    return paths[0], variants


def mark_published(
    hub: HubClient, tracker: Tracker, index: fz.FreezeIndex, repo: str, version: str
) -> dict[str, Any]:
    """Record ``version`` in the ``published`` list of its freeze entry (idempotent on repo and
    version) and log the key file to the version's build run. Raises on any refusal."""
    if version not in hub.list_tags(repo, "dataset"):
        raise PublishRefused(f"{repo} has no tag {version}")
    try:
        manifest = json.loads(hub.read_file(repo, "dataset", "manifest.json", version))
    except Exception:
        raise PublishRefused(f"cannot read manifest.json of {version} on the Hub") from None
    path, variants = _grounded_summary(manifest)
    freeze = variants.get("eval_freeze")
    if not isinstance(freeze, dict):
        raise PublishRefused("the manifest has no eval_freeze record")
    template_id, eval_version, sha = (
        freeze.get("template_id"),
        freeze.get("eval_version"),
        freeze.get("sha256"),
    )
    if not (
        isinstance(template_id, str) and isinstance(eval_version, int) and isinstance(sha, str)
    ):
        raise PublishRefused("eval_freeze has no template_id, eval_version and sha256 (no eval)")
    tags = hub.list_tags(repo, "dataset")
    tag = fz.grounded_tag(eval_version)
    tagged = False
    if tag in tags:
        held = hashlib.sha256(hub.read_file(repo, "dataset", path, tag)).hexdigest()
        tagged = held == sha
    revision = hub.resolve_revision(repo, "dataset", version)
    ref = fz.PublishedRef(repo=repo, version=version, revision=revision, tagged=tagged)
    with index.transaction() as tx:
        written, key = tx.record_published(template_id, eval_version, sha, ref)
    warnings: list[str] = []
    run_id = tracker.find_run_by_tag("dataset_version", version) or tracker.find_run_by_param(
        "dataset_version", version
    )
    if run_id is None:
        warnings.append(f"no MLflow build run with dataset_version={version}: artifact not logged")
    else:
        try:
            tracker.log_text(run_id, key.text(), f"{fz.ARTIFACT_DIR}/{key.tag}.json")
        except Exception as exc:
            warnings.append(f"eval_freeze artifact not logged ({type(exc).__name__}) on {run_id}")
    return {
        "status": "marked",
        "version": version,
        "revision": revision,
        "tagged": tagged,
        "index_written": written is not None,
        "run_id": run_id,
        "warnings": warnings,
    }


def run_mark_published(
    settings: Settings,
    version: str,
    config: Path,
    *,
    hub: HubClient | None = None,
    tracker: Tracker | None = None,
) -> Result:
    from cx_voice.data.cli_ops import config_env

    try:
        cfg = load_data_config(config, env=config_env(settings))
        hub = hub or HubClient(settings.hf_token.get_secret_value())
        tracker = tracker or Tracker(settings)
        tracker.check_server()
        payload = mark_published(
            hub, tracker, fz.FreezeIndex(settings.cxv_runs_dir), cfg.output_repo, version
        )
    except (PublishRefused, fz.FreezeRefused, TrackingServerError) as exc:
        return _refused(str(exc))
    except (TrackingError, ValueError, OSError) as exc:
        return EXIT_ERROR, {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    return 0, payload
