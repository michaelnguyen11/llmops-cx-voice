"""Grounded part of publish and approve (task G.11, ADR-018 amendment 6, spec 2.4).

Pure helpers for :mod:`cx_voice.data.publish`: which grounded files are uploaded, the pre-1.6 path
refusal, the sha256 check against the manifest, the freeze-index lookup of the grounded eval
(check 2 and 3 of the publish rules), the dataset card sections, and the approve rule (decision
14). Nothing here pushes or tags. Host code only.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from cx_voice.data import eval_freeze as fz
from cx_voice.data.format import SFT_TEST, legacy_split
from cx_voice.data.publish_errors import PublishRefused
from cx_voice.data.resplit import TEST
from cx_voice.data.variants import GROUNDED_MANIFEST, GROUNDED_SFT_TEST

LEGACY_PATHS: Final = tuple(
    p.replace(f"/{TEST}.jsonl", f"/{legacy_split(TEST)}.jsonl")
    for p in (SFT_TEST, GROUNDED_SFT_TEST)
)
"""Paths from before task 1.6 (``sft/dev.jsonl``, ``grounded/sft/dev.jsonl``): no alias."""
_GROUNDED_EVAL = re.compile(r"^grounded/eval/eval-grounded-v(\d+)\.jsonl$")
PROVISIONAL_TAG: Final = "cxv.eval_provisional"


def refuse_legacy_paths(*manifests: Mapping[str, Any]) -> None:
    """Exit 3 when a manifest lists a pre-1.6 path (plain or grounded): rebuild."""
    for m in manifests:
        bad = sorted(set(m.get("files", {})) & set(LEGACY_PATHS))
        if bad:
            raise PublishRefused(
                f"the manifest lists {', '.join(bad)}, a path from before task 1.6 (the dev split "
                "is now test); rebuild the dataset, there is no old-path alias"
            )


def load_grounded_manifest(manifest: Mapping[str, Any], out_dir: Path) -> dict[str, Any] | None:
    """``grounded/manifest.json`` of a build that wrote grounded files (``None`` otherwise)."""
    grounded = (manifest.get("build") or {}).get("grounded")
    if not grounded or not grounded.get("variants"):
        return None
    try:
        data = json.loads((out_dir / GROUNDED_MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise PublishRefused(f"{out_dir / GROUNDED_MANIFEST} cannot be read") from None
    if not isinstance(data, dict):
        raise PublishRefused(f"{GROUNDED_MANIFEST} is not a JSON object")
    return data


def verify_files(out_dir: Path, gm: Mapping[str, Any]) -> None:
    """Each uploaded grounded file's sha256 equals its manifest entry (exit 3 otherwise)."""
    for name, info in sorted(gm["files"].items()):
        try:
            actual = fz.sha256_hex((out_dir / name).read_bytes())
        except OSError:
            raise PublishRefused(
                f"{name} is listed in {GROUNDED_MANIFEST} but cannot be read"
            ) from None
        if actual != info["sha256"]:
            raise PublishRefused(
                f"{name} has sha256 {actual[:12]}, its manifest says {str(info['sha256'])[:12]}: "
                "the file changed after the build; rebuild"
            )


def grounded_eval_file(gm: Mapping[str, Any]) -> tuple[str, str, int] | None:
    """``(path, sha256, E)`` of the grounded eval file in the manifest's files, if any."""
    for name, info in gm["files"].items():
        m = _GROUNDED_EVAL.fullmatch(name)
        if m:
            return name, str(info["sha256"]), int(m.group(1))
    return None


@dataclass(frozen=True)
class GroundedEval:
    path: str
    sha256: str
    eval_version: int
    key: fz.FreezeKeyFile
    entry: fz.FreezeEntry

    @property
    def provisional(self) -> bool:
        return self.entry.provisional


def registered_eval(
    index: fz.FreezeIndex | None, gm: Mapping[str, Any], found: tuple[str, str, int]
) -> GroundedEval:
    """Check 2 and 3 (index part): the file is the CURRENT entry of its key.

    The key is (``template.id`` of the grounded manifest, ``E`` of the file name); a matching
    superseded entry, another key's entry or no entry is refused. ``index=None`` refuses.
    """
    path, sha, version = found
    if index is None:
        raise PublishRefused(f"no freeze index to check {path} against")
    try:
        status = fz.lookup(index, Path(path).name, sha)
    except fz.FreezeRefused as exc:
        raise PublishRefused(str(exc)) from None
    template_id = (gm.get("template") or {}).get("id")
    if status.key is not None and status.key.template_id != template_id:
        raise PublishRefused(
            f"{status.key.tag} is bound to template {status.key.template_id!r} in the freeze "
            f"index, this build has {template_id!r}: bump the eval version"
        )
    if status.status not in ("final", "provisional") or status.key is None or status.entry is None:
        raise PublishRefused(
            f"{path} (sha256 {sha[:12]}) is not the current freeze of {fz.grounded_tag(version)} "
            f"for template {template_id!r} (status: {status.status}); a pilot or an old build "
            "cannot be published"
        )
    return GroundedEval(path, sha, version, status.key, status.entry)


# --- card ------------------------------------------------------------------------------------


def _variants(info: Mapping[str, Any]) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted((info.get("by_variant") or {}).items())) or "-"


def unscored_items(gm: Mapping[str, Any], path: str, filler_source: str) -> tuple[int, int]:
    """``(items from the unscored filler source, all items)`` of the grounded eval file."""
    info = gm["files"][path]
    by_source = info.get("by_source") or {}
    return int(by_source.get(filler_source, 0)), int(info["rows"])


def provisional_banner(gm: Mapping[str, Any], ev: GroundedEval, filler_source: str) -> str:
    n, total = unscored_items(gm, ev.path, filler_source)
    return (
        f"PROVISIONAL GROUNDED EVAL: `{ev.key.tag}` was frozen from an unscored build ({n} of "
        f"{total} items come from unscored {filler_source.upper()} conversations). It is not the "
        "eval of record, is not tagged on the Hub, and this version cannot be approved."
    )


def history_lines(key: fz.FreezeKeyFile) -> list[str]:
    """The freeze history of ONE key (never other keys), oldest first; the current entry marked."""
    lines = [
        f"Freeze history for (`{key.template_id}`, `E={key.eval_version}`):",
        "",
        "| sha256 | scored | provisional | frozen at | MLflow run | superseded by |",
        "|---|---|---|---|---|---|",
    ]
    for e in key.entries:
        by = (
            f"`{e.superseded_by.sha256[:16]}` (run `{e.superseded_by.mlflow_run_id}`)"
            if e.superseded_by
            else "-"
        )
        mark = " (current)" if e.superseded_by is None else ""
        lines.append(
            f"| `{e.sha256[:16]}`{mark} | {str(e.scored).lower()} | {str(e.provisional).lower()} "
            f"| {e.frozen_at} | `{e.mlflow_run_id}` | {by} |"
        )
    return [*lines, ""]


def card_files(gm: Mapping[str, Any]) -> list[str]:
    tmpl = gm.get("template") or {}
    layout = " (PROVISIONAL layout)" if tmpl.get("provisional") else ""
    lines = [
        "### Grounded files (ADR-018)",
        "",
        f"Prompt template `{tmpl.get('id')}`, sha256 `{str(tmpl.get('sha256'))[:16]}`{layout}. "
        "MultiDoc2Dial's licence (Apache-2.0) is card-only: the data zip has no licence file; "
        "re-check it before any non-internal use.",
        "",
        "| File | Rows | Variants | sha256 |",
        "|---|---|---|---|",
    ]
    for name, info in sorted(gm["files"].items()):
        lines.append(f"| `{name}` | {info['rows']} | {_variants(info)} | `{info['sha256'][:16]}` |")
    return [*lines, ""]


def card_eval_section(
    gm: Mapping[str, Any], ev: GroundedEval | None, filler_source: str
) -> list[str]:
    lines = ["### Grounded eval set", ""]
    if ev is None:
        reasons = ", ".join(f"{k}: {v}" for k, v in sorted((gm.get("skipped_files") or {}).items()))
        return [
            *lines,
            "This version has no grounded eval file"
            + (f" ({reasons})" if reasons else "")
            + ", so it cannot be approved.",
            "",
        ]
    tag, e = ev.key.tag, ev.entry
    if ev.provisional:
        lines += [
            f"**{provisional_banner(gm, ev, filler_source)}**",
            "",
            f"Neither `{tag}` nor `eval-v{ev.eval_version}` is tagged by this version; both are "
            "tagged by the final scored version.",
            "",
        ]
    else:
        lines += [
            f"`{ev.path}` is frozen and tagged `{tag}` (scored, sha256 `{e.sha256[:16]}`, MLflow "
            f"run `{e.mlflow_run_id}`).",
            "",
        ]
    return [*lines, *history_lines(ev.key)]


# --- approve (decision 14) -------------------------------------------------------------------


def check_approvable(manifest: Mapping[str, Any], run_tags: Mapping[str, str]) -> None:
    """Refuse a grounded version (Hub manifest with ``build.grounded``) without a FINAL grounded
    eval: no override. Fail closed on a missing section or a value of an unexpected type."""
    build = manifest.get("build")
    grounded = build.get("grounded") if isinstance(build, dict) else None
    if grounded is None:
        return
    why = _not_final(grounded, run_tags)
    if why:
        raise PublishRefused(
            f"this grounded version has no final grounded eval ({why}) and cannot be approved; "
            "there is no override (ADR-018 amendment 6): publish a scored version with a final "
            "grounded eval"
        )


def _not_final(grounded: Any, run_tags: Mapping[str, str]) -> str | None:
    if run_tags.get(PROVISIONAL_TAG) == "true":
        return f"the build run has {PROVISIONAL_TAG}=true"
    variants = grounded.get("variants") if isinstance(grounded, dict) else None
    if not isinstance(variants, dict):
        return "build.grounded.variants is missing"
    files = variants.get("files")
    if not isinstance(files, dict) or not any(
        isinstance(n, str) and _GROUNDED_EVAL.fullmatch(n) for n in files
    ):
        return "the manifest lists no grounded eval file"
    freeze = variants.get("eval_freeze")
    if not isinstance(freeze, dict):
        return "eval_freeze is missing"
    if freeze.get("provisional") is not False:
        return f"eval_freeze.provisional is {freeze.get('provisional')!r}, not false"
    return None


def eval_files(names: Iterable[str]) -> list[str]:
    return [n for n in names if _GROUNDED_EVAL.fullmatch(n)]


def banner_and_notes(banners: Sequence[str], notes: Sequence[str]) -> list[str]:
    """Card lines: the banners (blockquotes), then each note as its own line (card notes)."""
    out = [f"> **{b}**" for b in banners]
    out += [""] if out else []
    for note in notes:
        out += [" ".join(note.split()), ""]
    return out
