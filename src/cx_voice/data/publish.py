"""Publish a built dataset to the Hub and MLflow, and approve it (task 1.7, spec 1, 2.4, 4).

Publish order: checks that need no write (repo exists, version free, ``eval-vE`` and
``eval-grounded-vE`` frozen rules, the freeze index, provisional), open the MLflow run, push one
commit, tag (``eval-grounded-vE``, ``eval-vE`` when new, then ``vN``), then log lineage.
``eval-vE`` is frozen once pushed: if the Hub tag exists with a different ``sha256`` the publish
is refused before anything is pushed; if it is identical the file is not pushed again.

A grounded build (G.11, spec 2.4 Grounded eval freeze) also uploads its ``grounded/`` files. A
PROVISIONAL grounded eval (frozen from an unscored build) is published only with
``allow_provisional`` and creates no eval tag at all, neither ``eval-grounded-vE`` nor
``eval-vE``; both tags come from the final scored version.

A PARTIAL build (``--stored-only`` with eligible turns still unscored) is published without any
eval file and without an ``eval-vE`` tag or check, so it freezes no eval set; the card says so on
top, the MLflow run is tagged ``cxv.partial=true`` and :func:`approve` refuses it (no override).

A build without scores is published with ``scored=false`` (MLflow tag, manifest, card) and
:func:`approve` refuses it unless a person passes ``allow_unscored``.
Host code only; the Hub and MLflow clients come from ``cx_voice.common``.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

from cx_voice.common.config import DataConfig
from cx_voice.common.hub import HubClient, check_tag
from cx_voice.common.lineage import UNKNOWN, LineageRecord
from cx_voice.common.tracking import Tracker, default_http_retries
from cx_voice.data import eval_freeze as fz
from cx_voice.data import grounded_publish as gp
from cx_voice.data.build import BuildResult
from cx_voice.data.format import MANIFEST, data_config_hash, eval_path
from cx_voice.data.publish_errors import EvalFrozenError as EvalFrozenError
from cx_voice.data.publish_errors import PublishRefused as PublishRefused
from cx_voice.data.variants import GROUNDED_MANIFEST

CARD = "README.md"
DATA_DIRS: Final = ("sft", "opsd", "eval", "safety", "grounded")
"""Top-level repo dirs the build writes (``format.py``: ``sft/``, ``opsd/``, ``eval/``, ``safety/``;
``variants.py``: ``grounded/{sft,opsd,eval}/`` and ``grounded/manifest.json``). Only files under
these are ever pruned by a publish; ``README.md``, ``.gitattributes``, ``manifest.json`` and
anything else at the root are never deleted."""
RUN_NAME_PREFIX = "data-build"
VERSION_TAG = "dataset_version"
_VERSION = re.compile(r"^v\d+[a-z]?$")  # vN, or vN plus a letter: an experiment variant
_INT_VERSION = re.compile(r"^v(\d+)$")  # next_version counts only these
EvalState = Literal["new", "identical", "skipped", "untagged_provisional"]
"""``skipped``: a partial build; ``eval-vE`` is neither checked nor created.
``untagged_provisional``: the grounded eval is provisional, so neither eval tag is created."""
PARTIAL_TAG = "cxv.partial"
PROVISIONAL_TAG = gp.PROVISIONAL_TAG
CARD_NOTES_PARAM = "card_notes"
DELETED_PARAM = "publish.deleted"


@dataclass(frozen=True)
class Published:
    version: str
    repo: str
    revision: str
    run_id: str
    eval_state: EvalState
    scored: bool
    partial: bool = False
    plain_eval_state: EvalState | None = None
    """Result of the plain ``eval-vE`` check; recorded separately when ``eval_state`` is
    ``untagged_provisional`` (``new`` or ``identical``)."""
    grounded_eval_state: EvalState | None = None
    """``new`` / ``identical`` for ``eval-grounded-vE`` of a final eval, ``untagged_provisional``,
    or ``None`` (no grounded eval file)."""
    grounded_provisional: bool | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)
    deleted: tuple[str, ...] = field(default_factory=tuple)
    """Paths the commit deleted (stale files of the parent revision, see :func:`stale_paths`)."""


# --- version and eval checks -----------------------------------------------------------------


def next_version(tags: list[str]) -> str:
    nums = [int(m.group(1)) for t in tags if (m := _INT_VERSION.fullmatch(t))]
    return f"v{max(nums, default=0) + 1}"


def check_eval_frozen(
    hub: HubClient, repo: str, tag: str, path: str, sha256: str, tags: list[str]
) -> EvalState:
    """``new`` if ``tag`` does not exist, ``identical`` if its ``path`` has the same sha256.

    Used for (``eval-vE``, ``eval/eval-vE.jsonl``) and (``eval-grounded-vE``,
    ``grounded/eval/eval-grounded-vE.jsonl``). Raises :class:`EvalFrozenError` when the published
    file differs from the one just built.
    """
    if tag not in tags:
        return "new"
    published = hashlib.sha256(hub.read_file(repo, "dataset", path, tag)).hexdigest()
    if published != sha256:
        version = int(tag.rsplit("-v", 1)[1])
        raise EvalFrozenError(
            f"{tag} is frozen: {repo}@{tag} has {path} sha256 {published[:12]}, this build has "
            f"{sha256[:12]}. Rebuild with a new eval version (--eval-version {version + 1})."
        )
    return "identical"


def is_eval_file(name: str) -> bool:
    """``eval/eval-vE.jsonl`` and anything under an ``eval`` directory (grounded eval included)."""
    return "eval" in Path(name).parts[:-1]


def stale_paths(repo_files: Sequence[str], uploaded: Sequence[str]) -> list[str]:
    """Files of the parent tree under :data:`DATA_DIRS` that the new version does not upload.

    A version's tree must equal what its manifests list plus the card and manifests, so a path an
    earlier version had (``sft/dev.jsonl`` before the dev to test rename) or an eval file a
    partial publish (or a build with no grounded eval file) leaves out is deleted by the new
    commit. A plain-only build over a grounded parent deletes every ``grounded/*`` path,
    including ``grounded/manifest.json``: the tree equals the manifests. Nothing is lost: older
    versions keep those files under their own ``vN`` tags, nothing reads data from ``main``, and
    ``eval-vE`` / ``eval-grounded-vE`` are tags on the commit that created them, not the branch.
    """
    keep = {*uploaded, MANIFEST, CARD}
    return sorted(
        f for f in repo_files if "/" in f and f.split("/", 1)[0] in DATA_DIRS and f not in keep
    )


def partial_banner(result: BuildResult) -> str:
    return (
        f"PARTIAL: {result.turns_scored} of {result.turns_total} turns scored (stored-only "
        "build); eval set not included or frozen; not for approval; the complete scored set "
        "will be a later version"
    )


def _strip_eval(node: Any) -> Any:
    """Copy of a manifest part without the ``files`` entries of eval files, at any depth."""
    if isinstance(node, dict):
        return {
            k: (
                {n: v for n, v in _strip_eval(val).items() if not is_eval_file(n)}
                if k in ("files", "skipped_files") and isinstance(val, dict)
                else _strip_eval(val)
            )
            for k, val in node.items()
        }
    return node


def published_manifest(result: BuildResult) -> dict[str, Any]:
    """The manifest that goes to the Hub and MLflow: for a partial build without eval entries."""
    return _strip_eval(result.manifest) if result.partial else result.manifest


# --- dataset card ----------------------------------------------------------------------------


def _internal_only(licenses: dict[str, list[str]]) -> bool:
    flat = " ".join(x for v in licenses.values() for x in v).lower()
    return "nc" in re.findall(r"[a-z]+", flat) or "unknown" in flat


def _source_rows(cfg: DataConfig, result: BuildResult) -> list[str]:
    lic = result.manifest.get("licenses", {})
    rows = ["| Source | Role | Location | Licence (config) | Licence (rows) | Revision |"]
    rows.append("|---|---|---|---|---|---|")
    for name, src in cfg.sources.items():
        if src.role == "grounded":  # not in the plain files; the grounded card lists it (ADR-018)
            continue
        loc = src.hf_id or src.url or ""
        revs = ", ".join(f"`{r[:12]}`" for r in result.source_revisions.get(name, [])) or "n/a"
        row_lic = ", ".join(lic.get(name, [])) or "n/a"
        rows.append(
            f"| {name} | {src.role} | `{loc}` | {src.license or 'row-level'} | {row_lic} | {revs} |"
        )
    return rows


def _via(backend: str | None) -> str:
    parts = [
        {"claude_cli": "via Claude Code CLI", "anthropic": "via Anthropic API"}.get(b, f"via {b}")
        for b in (backend or "").split("+")
        if b
    ]
    return " and ".join(parts) or "via an unrecorded backend"


def _scoring_lines(result: BuildResult) -> list[str]:
    if not result.scored:
        return [
            "**UNSCORED: this build has no quality scores (`scored=false`).** Every agent turn "
            "that passed cleaning and de-macro is a training target. It must not be approved "
            "unless a person decides so (`cxv data approve --allow-unscored`).",
        ]
    if result.partial:
        return [
            f"Only verdicts already stored by the judge (`{result.score_model}` "
            f"{_via(result.score_backend)}) were used: {result.turns_scored} of "
            f"{result.turns_total} eligible agent turns are scored. The others are unscored, so "
            "they are not training targets, and eval membership is not final.",
        ]
    return [
        f"Agent turns are scored 0-1 by an LLM judge (`{result.score_model}` "
        f"{_via(result.score_backend)}, rubric "
        f"`resources/scorer_rubric.md`). Targets below `{result.min_score}` and turns flagged "
        "`claims_human` or `unsafe` are not used as training targets. `scored=true`.",
        "",
        "Every reply that is a target in `sft/train` or `sft/test` or a voice eval reference also "
        "passed three rounds of yes/no questions by the same judge "
        "(`resources/reply_review_rubric.md`, `resources/reply_review_strict_rubric.md`, "
        "`resources/reply_review_sources_rubric.md`). These "
        "are AI answers; no person has checked every reply.",
        "",
        "Rows with `source: opswat_docs`, if any, are AI-written: Claude wrote the customer "
        "message and the reply from a public OPSWAT page (ADR-023). They are not human replies.",
    ]


def _status(result: BuildResult) -> str:
    if result.partial:
        return "**PARTIAL**"
    return "**UNSCORED**" if not result.scored else "scored"


def _eval_lines(result: BuildResult, ev: int, prov: bool = False) -> list[str]:
    if prov:
        return [
            f"`eval/eval-v{ev}.jsonl` is in this commit but NOT tagged `eval-v{ev}`: the grounded "
            f"eval is provisional, so neither `eval-v{ev}` nor `eval-grounded-v{ev}` is tagged by "
            "this version (decision 13). Thinking is off for training, eval and serving."
        ]
    if result.partial:
        return [
            "No eval file is included and no `eval-v*` tag is created: eval membership depends on "
            "scoring, so the eval set is frozen only by the complete scored version. "
            "Thinking is off for training and serving."
        ]
    return [
        f"`eval/eval-v{ev}.jsonl` is frozen once tagged `eval-v{ev}`. "
        "Thinking is off for training, eval and serving."
    ]


def _pct(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.1%}"


def budget_lines(build: dict[str, Any]) -> list[str]:
    """Card lines for the scoring budget and the pass rate per source (ADR-017).

    ``build`` is the manifest ``build`` section; uses ``sample`` and ``score_pass`` when present.
    Empty without either; otherwise ends with a blank line.
    """
    sample = build.get("sample")
    passes = build.get("score_pass")
    if sample is None and passes is None:
        return []
    lines: list[str] = []
    if sample is not None:
        sampled = [k for k, v in sample["by_source"].items() if v["mode"] == "sampled"]
        whole = [k for k, v in sample["by_source"].items() if v["mode"] == "whole"]
        lines += [
            f"Scoring budget: at most {sample['max_turns']} agent turns sent to the judge "
            f"(`score.max_turns`, ADR-017); {sample['turns_to_score']} were selected. "
            f"Kept whole: {', '.join(whole) or 'none'}. Sampled by whole conversation: "
            f"{', '.join(sampled) or 'none'}. The final SFT set is whatever passes the filter; "
            "sampled sources are not topped up to reach a target size.",
            "",
        ]
    min_score = passes["min_score"] if passes is not None else None
    passed_head = f"Passed (>= {min_score})" if min_score is not None else "Passed"
    lines += [
        f"| Source | Budget | Turns to score | Scored | {passed_head} | Pass rate |",
        "|---|---|---|---|---|---|",
    ]
    by_sample = (sample or {}).get("by_source", {})
    by_pass = (passes or {}).get("by_source", {})
    for name in sorted(set(by_sample) | set(by_pass)):
        smp, ps = by_sample.get(name), by_pass.get(name)
        mode = smp["mode"] if smp else "no budget"
        to_score = smp["turns_to_score"] if smp else "n/a"
        scored = ps["turns_scored"] if ps else "n/a"
        passed = ps["turns_passed"] if ps else "n/a"
        rate = _pct(ps["pass_rate"]) if ps else "n/a"
        lines.append(f"| {name} | {mode} | {to_score} | {scored} | {passed} | {rate} |")
    if passes is not None:
        lines.append(
            f"| **all** | | {(sample or {}).get('turns_to_score', 'n/a')} | "
            f"{passes['turns_scored']} | {passes['turns_passed']} | {_pct(passes['pass_rate'])} |"
        )
    lines += [
        "",
        "Pass rate = turns scored >= `min_score` (and not flagged `claims_human`/`unsafe`) "
        "divided by turns scored.",
        "",
    ]
    return lines


def _persona_lines(persona: Any) -> list[str]:
    """Card line for the teacher persona of the ``teacher_prompt`` rows (task 3.6)."""
    if not isinstance(persona, dict):
        return []
    return [f"- Teacher persona: `{persona.get('version')}` (sha256 `{persona.get('sha256')}`)"]


def _persona_params(persona: Any) -> dict[str, str]:
    """MLflow params ``persona_version`` / ``persona_sha256`` when the manifest records them."""
    if not isinstance(persona, dict):
        return {}
    return {
        "persona_version": str(persona.get("version")),
        "persona_sha256": str(persona.get("sha256")),
    }


def _mlflow_lines(build: dict[str, Any]) -> list[str]:
    """Card lines linking the Hub dataset to its MLflow run (empty for a pre-link manifest)."""
    out: list[str] = []
    if build.get("mlflow_run_id"):
        out.append(f"- MLflow run: `{build['mlflow_run_id']}`")
    if build.get("attempt_group"):
        out.append(f"- MLflow attempt group: `{build['attempt_group']}`")
    return out


@dataclass(frozen=True)
class GroundedCard:
    """What the card needs of a grounded build: its manifest and the registered eval (or none)."""

    manifest: dict[str, Any]
    eval: gp.GroundedEval | None


def _voice_keep_lines(mix: Mapping[str, Any]) -> list[str]:
    """Card lines for ``mix.voice_keep`` (spec 3.4): the keep share and the training mix before
    and after, per source. Empty when the build kept every voice conversation."""
    keep = mix.get("voice_keep") or {}
    if not keep:
        return []
    lines = [
        "",
        "## Voice source share (`mix.voice_keep`)",
        "",
        "A voice source was down-sampled after scoring (ADR-021); approval is the Hub tag "
        "`vN-approved`, as for any version.",
        "",
    ]
    for source, rec in keep.items():
        conv, rows = rec["conversations"], rec["rows"]
        lines.append(
            f"- `{source}`: keep {rec['keep']:g} of train conversations "
            f"({conv['before']} -> {conv['after']}); `sft/train` rows "
            f"{rows['sft_train']['before']} -> {rows['sft_train']['after']}, `opsd/voice` rows "
            f"{rows['opsd_voice']['before']} -> {rows['opsd_voice']['after']}"
        )
    tm = mix.get("voice_keep_mix") or {}
    for name, label in (("sft", "`sft/train` + `sft/base`"), ("opsd_voice", "`opsd/voice`")):
        b, a = tm.get("before", {}).get(name), tm.get("after", {}).get(name)
        if not b or not a:
            continue
        shares = ", ".join(
            f"{k} {v['share']:.1%} -> {a['by_source'].get(k, {}).get('share', 0.0):.1%}"
            for k, v in b["by_source"].items()
        )
        lines.append(f"- {label}: {b['rows']} -> {a['rows']} rows; share {shares}")
    return lines


def render_card(
    cfg: DataConfig,
    result: BuildResult,
    version: str,
    *,
    git_commit: str,
    git_dirty: bool,
    grounded: GroundedCard | None = None,
    card_notes: Sequence[str] = (),
) -> str:
    """The dataset ``README.md``: sources, licences, redaction, tool turns, scoring, prompt hash.

    ``card_notes``: one line each, directly under the PARTIAL / PROVISIONAL banner (or at the top
    of the card without a banner); no other effect.
    """
    m = result.manifest
    g_eval = grounded.eval if grounded is not None else None
    prov = g_eval is not None and g_eval.provisional
    g_status = ""
    if grounded is not None:
        g_status = "; grounded eval: " + (
            "none" if g_eval is None else "PROVISIONAL" if prov else "final"
        )
    files = m["files"]
    internal = _internal_only(m.get("licenses", {}))
    ev = m["eval_version"]
    surrogates = "" if cfg.redact.surrogates else " off"
    commit = f"`{git_commit}`" + (" (dirty tree)" if git_dirty else "")
    banners = [partial_banner(result)] if result.partial else []
    if grounded is not None and g_eval is not None and prov:
        banners.append(gp.provisional_banner(g_eval))
    banner = gp.banner_and_notes(banners, card_notes)
    lines = [
        "---",
        "language: [en]",
        "license: other",
        f"pretty_name: CX Voice data {version}",
        "tags: [cx-voice, customer-support]",
        "---",
        "",
        *banner,
        f"# CX Voice data {version}",
        "",
        "Private dataset for fine-tuning the CX Voice agent (built by `cxv data build`).",
        "",
        f"- Status: {_status(result)}{g_status}; approval is the Hub tag `{version}-approved`"
        f"{' (refused for a partial version)' if result.partial else ''}.",
        f"- Git commit of the build: {commit}",
        f"- Config hash: `{m['config_hash']}`; seed: {m['seed']}; eval version: "
        f"`eval-v{m['eval_version']}`",
        f"- `student_system_sha256`: `{m['student_system_sha256']}`",
        *_persona_lines(m.get("persona")),
        *_mlflow_lines(m.get("build", {})),
        *_voice_keep_lines(m.get("mix", {})),
        "",
        "## Sources and licences",
        "",
        *_source_rows(cfg, result),
        "",
    ]
    if internal:
        lines += [
            "**Internal use only.** At least one source is non-commercial (NC) or has an unknown "
            "licence; do not redistribute this dataset or models trained on it without a "
            "licence review.",
            "",
        ]
    lines += [
        "## Redaction",
        "",
        "PII in every turn and in tool-call arguments is replaced by realistic fake surrogates "
        f"(Presidio NER plus a regex sweep, Faker surrogates{surrogates}; "
        "same value, same surrogate within a conversation; no `[REDACTED]` tokens). In agent "
        "turns, a self-introduced name maps to the persona name `Ozzy`. Details: "
        "`docs/runbooks/data-redaction.md`.",
        "",
        "## Tool turns",
        "",
        "Tool turns (agent actions, where a voice source records them) are kept in the context "
        "of the SFT, OPSD voice and eval rows as a `tool_call` message (action name and values) "
        "plus its `tool` result. They are not loss targets: the loss of these SFT rows is only "
        "on the last assistant reply (`loss_scale: last_round`). xLAM tool calls are SFT targets "
        "in `sft/base.jsonl` and appear in the OPSD base prompts and eval items.",
        "",
        "## Scoring",
        "",
        *_scoring_lines(result),
        "",
        *budget_lines(m.get("build", {})),
        "## Files",
        "",
        "| File | Rows | sha256 |",
        "|---|---|---|",
        *(
            f"| `{n}` | {f['rows']} | `{f['sha256'][:16]}` |"
            for n, f in sorted(files.items())
            if not (result.partial and is_eval_file(n))
        ),
        "",
        *_eval_lines(result, ev, prov),
        "",
    ]
    if grounded is not None:
        lines += [
            *gp.card_files(grounded.manifest),
            *gp.card_eval_section(grounded.manifest, g_eval),
        ]
    return "\n".join(lines)


# --- publish ---------------------------------------------------------------------------------


def _lineage(cfg: DataConfig, repo: str, revision: str, git: tuple[str, bool]) -> LineageRecord:
    return LineageRecord(
        dataset_repo=repo,
        dataset_revision=revision,
        base_model=UNKNOWN,  # a dataset build has no base model
        base_revision=UNKNOWN,
        config_hash=data_config_hash(cfg),
        seed=cfg.split.seed,
        git_sha=git[0],
        git_dirty=git[1],
    )


def _stage_params(result: BuildResult) -> dict[str, str]:
    """``stage.<name>.key`` and ``stage.<name>.cached`` for the checkpointed stages."""
    out: dict[str, str] = {}
    for name, info in sorted(result.stage_info.items()):
        out[f"stage.{name}.key"] = str(info["key"])
        out[f"stage.{name}.cached"] = str(bool(info["cached"])).lower()
    return out


def _run_tags(
    result: BuildResult,
    version: str,
    eval_state: EvalState,
    plain_state: EvalState | None = None,
    grounded_provisional: bool | None = None,
) -> dict[str, str]:
    partial = (
        {
            PARTIAL_TAG: "true",
            "cxv.turns_scored": str(result.turns_scored),
            "cxv.turns_total": str(result.turns_total),
        }
        if result.partial
        else {}
    )
    extra: dict[str, str] = {}
    if eval_state == "untagged_provisional":
        extra["plain_eval_state"] = str(plain_state)
    if grounded_provisional is not None:
        extra[PROVISIONAL_TAG] = "true" if grounded_provisional else "false"
    return {
        **partial,
        **extra,
        VERSION_TAG: version,
        "scored": "true" if result.scored else "false",
        "score_model": result.score_model or "none",
        "score_backend": result.score_backend or "none",
        "student_system_sha256": str(result.manifest["student_system_sha256"]),
        "eval_version": f"eval-v{result.dataset.eval_version}",
        "eval_state": eval_state,
        "job_type": "data_build",
    }


@dataclass(frozen=True)
class _EvalPlan:
    """Every eval check of a publish, taken before any write."""

    plain: EvalState
    gm: dict[str, Any] | None = None
    grounded: gp.GroundedEval | None = None
    grounded_state: EvalState | None = None

    @property
    def provisional(self) -> bool:
        return self.grounded is not None and self.grounded.provisional

    @property
    def state(self) -> EvalState:
        return "untagged_provisional" if self.provisional else self.plain

    @property
    def grounded_tag_new(self) -> bool:
        return self.grounded_state == "new" and not self.provisional

    @property
    def plain_tag_new(self) -> bool:
        return self.plain == "new" and not self.provisional


def _plan_eval(
    hub: HubClient,
    repo: str,
    result: BuildResult,
    ev: int,
    tags: list[str],
    index: fz.FreezeIndex | None,
    allow_provisional: bool,
) -> _EvalPlan:
    """Checks 1-3 of spec 2.4 Publish (each refusal exits 3); nothing is written."""
    m = result.manifest
    gm = gp.load_grounded_manifest(m, result.out_dir)
    gp.refuse_legacy_paths(m, *([gm] if gm is not None else []))
    if gm is not None:
        gp.verify_files(result.out_dir, gm)
    # a partial build never touches the eval tags: no check, no file, no tag (nothing is frozen)
    path = eval_path(ev)
    plain: EvalState = (
        "skipped"
        if result.partial
        else check_eval_frozen(
            hub, repo, f"eval-v{ev}", path, str(m["files"][path]["sha256"]), tags
        )
    )
    found = None if result.partial or gm is None else gp.grounded_eval_file(gm)
    if gm is None or found is None:
        return _EvalPlan(plain, gm)
    gpath, gsha, gver = found
    tag = fz.grounded_tag(gver)
    gstate = check_eval_frozen(hub, repo, tag, gpath, gsha, tags)  # check 1
    registered = gp.registered_eval(index, gm, found)  # check 2
    if registered.provisional:  # check 3
        if not allow_provisional:
            raise PublishRefused(
                f"the grounded eval {tag} is PROVISIONAL (frozen from an unscored build) and "
                "publish refuses it without --allow-provisional; with it no eval tag is created"
            )
        if tag in tags:
            raise PublishRefused(
                f"{tag} exists on the Hub but the freeze index says the current entry is "
                "provisional: the index or the Hub was changed by hand; fix that first"
            )
    return _EvalPlan(plain, gm, registered, gstate)


def publish(
    hub: HubClient,
    tracker: Tracker,
    cfg: DataConfig,
    result: BuildResult,
    *,
    git: tuple[str, bool],
    version: str | None = None,
    freeze_unscored_eval: bool = False,
    run_id: str | None = None,
    attempt_group: str | None = None,
    allow_provisional: bool = False,
    freeze_index: fz.FreezeIndex | None = None,
    card_notes: Sequence[str] = (),
) -> Published:
    """Check, push one commit, tag, and log the MLflow run. Raises :class:`PublishRefused`.

    ``run_id`` is the build's own run (opened when the build started, see ``build_tracking``):
    it is renamed ``data-build-<version>`` and gets the lineage and ``dataset_version`` tag, and
    the caller ends it. Without it a new run is created and ended here.

    An unscored build would freeze an eval set that a later scored build cannot reproduce (spec
    2.4), so it may only create a new ``eval-vE`` tag with ``freeze_unscored_eval``.

    A grounded build also pushes its ``grounded/`` files; its eval must be the CURRENT entry of
    ``freeze_index`` and, when provisional, needs ``allow_provisional`` and creates no eval tag.

    The run id and ``attempt_group`` (the usage-limit resume group of the build) go into
    ``manifest["build"]`` and the dataset card, so a Hub revision names its MLflow run.
    ``card_notes`` are lines under the card's banner (also in ``manifest["build"]`` and an MLflow
    param); they have no other effect.
    """
    repo = cfg.output_repo
    if result.score_limit is not None:
        raise PublishRefused("a --score-limit pilot is a sample and is never published")
    if result.manifest["build"].get("limit") is not None:
        raise PublishRefused("a --limit pilot build is never published")
    if (result.manifest.get("mix") or {}).get("empty_sources"):
        raise PublishRefused("a pilot build with an empty OPD source is never published")
    if not hub.repo_exists(repo, "dataset"):
        raise PublishRefused(
            f"dataset repo {repo} does not exist; create it first (not created here)"
        )
    tags = hub.list_tags(repo, "dataset")
    version = check_tag(version) if version else next_version(tags)
    if not _VERSION.fullmatch(version) or version in tags:
        raise PublishRefused(f"{version} is not a free vN tag in {repo}")
    ev = result.dataset.eval_version
    plan = _plan_eval(hub, repo, result, ev, tags, freeze_index, allow_provisional)
    if plan.plain_tag_new and not result.scored and not freeze_unscored_eval:
        raise PublishRefused(
            f"this build has no scores and would freeze eval-v{ev}; a later scored build changes "
            "eval membership and would need a new eval version. Pass --freeze-unscored-eval to "
            "accept that."
        )
    head = hub.resolve_revision(repo, "dataset", "main")  # the commit this build sits on
    name = f"{RUN_NAME_PREFIX}-{version}"
    own_run = run_id is None
    with default_http_retries():  # not the build's fast-fail: no lineage may be lost to a blip
        if run_id is None:
            run_id = tracker.create_child_run(name)
        else:
            tracker.rename_run(run_id, name)
    warnings: list[str] = []
    try:
        card = _link_run(cfg, result, version, git, run_id, attempt_group, plan, card_notes)
        revision, deleted = _push(hub, repo, result, version, ev, plan, head)
        key = _record_published(freeze_index, plan, repo, version, revision, warnings)
        with default_http_retries():
            _log_run(
                tracker,
                run_id,
                cfg,
                result,
                version,
                revision,
                git,
                plan,
                card,
                card_notes,
                deleted,
            )
            _log_key(tracker, run_id, key, warnings)
    except BaseException:
        if own_run:
            tracker.finish_run(run_id, ok=False)
        raise
    if own_run:
        tracker.finish_run(run_id)
    return Published(
        version,
        repo,
        revision,
        run_id,
        plan.state,
        result.scored,
        result.partial,
        plain_eval_state=plan.plain,
        grounded_eval_state="untagged_provisional" if plan.provisional else plan.grounded_state,
        grounded_provisional=None if plan.grounded is None else plan.provisional,
        warnings=tuple(warnings),
        deleted=tuple(deleted),
    )


def _record_published(
    index: fz.FreezeIndex | None,
    plan: _EvalPlan,
    repo: str,
    version: str,
    revision: str,
    warnings: list[str],
) -> fz.FreezeKeyFile | None:
    """After the push: the current entry's ``published`` gains this version (an index write).

    A failure after the Hub push never fails the publish: it warns and names the recovery command.
    Returns the key file written (``None`` when nothing was written).
    """
    g = plan.grounded
    if g is None or index is None:
        return None
    ref = fz.PublishedRef(repo=repo, version=version, revision=revision, tagged=not g.provisional)
    try:
        with index.transaction() as tx:
            path, key = tx.record_published(g.key.template_id, g.eval_version, g.sha256, ref)
    except Exception as exc:
        warnings.append(
            f"freeze index published-write failed for {version} ({type(exc).__name__}); the push "
            f"and tags stand: run `cxv data freeze mark-published {version}`"
        )
        return None
    return key if path is not None else None


def _log_key(
    tracker: Tracker, run_id: str, key: fz.FreezeKeyFile | None, warnings: list[str]
) -> None:
    """MLflow copy of an index write; a failure warns (the local key file is the truth)."""
    if key is None:
        return
    try:
        tracker.log_text(run_id, key.text(), f"{fz.ARTIFACT_DIR}/{key.tag}.json")
    except Exception as exc:
        warnings.append(
            f"eval_freeze artifact not logged ({type(exc).__name__}): log {key.tag}.json again on "
            f"run {run_id} (docs/runbooks/grounded-training.md, Freeze index recovery)"
        )


def _link_run(
    cfg: DataConfig,
    result: BuildResult,
    version: str,
    git: tuple[str, bool],
    run_id: str,
    attempt_group: str | None,
    plan: _EvalPlan,
    card_notes: Sequence[str] = (),
) -> str:
    """Add the MLflow links to the manifest (file and dict), then write the card; returns it."""
    build = result.manifest["build"]
    build["mlflow_run_id"] = run_id
    build["attempt_group"] = attempt_group
    if card_notes:
        build["card_notes"] = [" ".join(n.split()) for n in card_notes]
    _mark_hub_tagged(result, plan)
    _write_manifest(result.out_dir, result.manifest)  # local copy stays whole (Hub copy is cut)
    grounded = None
    if plan.gm is not None:
        (result.out_dir / GROUNDED_MANIFEST).write_text(
            json.dumps(plan.gm, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        grounded = GroundedCard(plan.gm, plan.grounded)
    card = render_card(
        cfg,
        result,
        version,
        git_commit=git[0],
        git_dirty=git[1],
        grounded=grounded,
        card_notes=card_notes,
    )
    (result.out_dir / CARD).write_text(card, encoding="utf-8")
    return card


def _mark_hub_tagged(result: BuildResult, plan: _EvalPlan) -> None:
    """``eval_freeze.hub_tagged`` in the grounded manifest and its summary in the plain one."""
    if plan.gm is None:
        return
    tagged = plan.grounded is not None and not plan.provisional
    summary = ((result.manifest["build"].get("grounded") or {}).get("variants") or {}).get(
        "eval_freeze"
    )
    for record in (plan.gm.get("eval_freeze"), summary):
        if isinstance(record, dict):
            record["hub_tagged"] = tagged


def _write_manifest(folder: Path, manifest: dict[str, Any]) -> None:
    (folder / MANIFEST).write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _push(
    hub: HubClient,
    repo: str,
    result: BuildResult,
    version: str,
    ev: int,
    plan: _EvalPlan,
    head: str,
) -> tuple[str, list[str]]:
    """One commit on top of ``head`` (a racing build fails instead of leaving an untagged commit).

    Only the manifests' files plus ``manifest.json``, ``grounded/manifest.json`` and
    ``README.md`` are uploaded. A complete build's eval files are part of the commit (identical
    bytes change nothing); a partial build leaves them out. Files of ``head`` under
    :data:`DATA_DIRS` that are not uploaded are deleted in the SAME commit (``create_commit``
    with add and delete operations, see ``HubClient.commit_files``), so the tree at ``vN`` is
    what the manifests list. Returns ``(commit sha, deleted paths)``.

    Tags, only for a final grounded eval or a plain build: ``eval-grounded-vE``
    (when new), ``eval-vE`` (when new), then ``vN``, so a failure between the tags never leaves a
    ``vN`` without its eval tags. A provisional grounded eval creates only ``vN``.
    """
    files = [n for n in result.manifest["files"] if not (result.partial and is_eval_file(n))]
    gfiles: list[str] = []
    if plan.gm is not None:
        gfiles = [n for n in plan.gm["files"] if not (result.partial and is_eval_file(n))]
        gfiles.append(GROUNDED_MANIFEST)
    allow = [*files, *gfiles, MANIFEST, CARD]
    deleted = stale_paths(hub.list_files(repo, "dataset", head), allow)
    with tempfile.TemporaryDirectory() as tmp:
        folder = result.out_dir
        if result.partial:  # upload a staged copy: the eval-stripped manifest is the Hub's only
            folder = Path(tmp)
            for name in [*files, *gfiles, CARD]:
                if name == GROUNDED_MANIFEST:
                    continue
                (folder / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(result.out_dir / name, folder / name)
            _write_manifest(folder, published_manifest(result))
            if plan.gm is not None:
                (folder / GROUNDED_MANIFEST).parent.mkdir(parents=True, exist_ok=True)
                (folder / GROUNDED_MANIFEST).write_text(
                    json.dumps(_strip_eval(plan.gm), indent=2, sort_keys=True, ensure_ascii=False)
                    + "\n",
                    encoding="utf-8",
                )
        revision = hub.commit_files(
            repo, "dataset", folder, allow, deleted, f"cx-voice data {version}", head
        )
    if plan.grounded_tag_new and plan.grounded is not None:
        hub.create_tag(repo, "dataset", plan.grounded.key.tag, revision=revision)
    if plan.plain_tag_new:  # never for "identical" or a partial build ("skipped")
        hub.create_tag(repo, "dataset", f"eval-v{ev}", revision=revision)
    hub.create_tag(repo, "dataset", version, revision=revision)
    return revision, deleted


def _deleted_param(deleted: Sequence[str], limit: int = 400) -> str:
    """Comma-joined deleted paths for the MLflow param, cut to ``limit`` characters."""
    text = ",".join(deleted) or "none"
    return text if len(text) <= limit else f"{text[: limit - 24]}...({len(deleted)} paths)"


def _log_run(
    tracker: Tracker,
    run_id: str,
    cfg: DataConfig,
    result: BuildResult,
    version: str,
    revision: str,
    git: tuple[str, bool],
    plan: _EvalPlan,
    card: str,
    card_notes: Sequence[str] = (),
    deleted: Sequence[str] = (),
) -> None:
    repo = cfg.output_repo
    tracker.log_config(run_id, cfg.model_dump(mode="json"), data_config_hash(cfg))
    tracker.log_lineage(run_id, _lineage(cfg, repo, revision, git))
    tracker.set_tags(
        run_id,
        _run_tags(
            result,
            version,
            plan.state,
            plan.plain,
            None if plan.grounded is None else plan.provisional,
        ),
    )
    notes = {CARD_NOTES_PARAM: json.dumps([" ".join(n.split()) for n in card_notes])}
    tracker.log_params(
        run_id,
        {
            "hf_id": repo,
            "hf_revision": revision,
            "git_commit": git[0],
            "git_dirty": str(git[1]).lower(),
            "student_system_sha256": str(result.manifest["student_system_sha256"]),
            **_persona_params(result.manifest.get("persona")),
            DELETED_PARAM: _deleted_param(deleted),
            "scored": str(result.scored).lower(),
            "score_backend": result.score_backend or "none",
            "score_cli_version": result.score_cli_version or "none",
            "redact_workers": str(result.redact_workers or "cached"),
            **_stage_params(result),
            **(notes if card_notes else {}),
        },
    )
    tracker.log_metrics(run_id, result.metrics)
    tracker.log_dataset_input(
        run_id,
        f"{repo}:{version}",
        revision[:16],
        f"https://huggingface.co/datasets/{repo}/tree/{revision}",
    )
    tracker.log_dict(run_id, published_manifest(result), MANIFEST)
    tracker.log_text(run_id, card, CARD)


# --- approve ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Approved:
    version: str
    run_id: str
    scored: bool
    already: bool


def _hub_reviewed(hub: HubClient, repo: str, version: str) -> bool:
    """Whether the replies of ``version`` were scored and passed the strict review."""
    build = json.loads(hub.read_file(repo, "dataset", MANIFEST, version)).get("build") or {}
    return bool(build.get("scored")) and bool(build.get("review"))


def _hub_partial(hub: HubClient, repo: str, version: str) -> tuple[bool, bool]:
    """``(partial, has_eval)`` from the Hub manifest of ``version``; raises when unreadable."""
    manifest = json.loads(hub.read_file(repo, "dataset", MANIFEST, version))
    files = manifest["files"]
    partial = bool((manifest.get("build") or {}).get("partial", False))
    return partial, any(is_eval_file(name) for name in files)


def approve(
    hub: HubClient,
    tracker: Tracker,
    repo: str,
    version: str,
    *,
    allow_unscored: bool = False,
) -> Approved:
    """Hub tag ``vN-approved`` plus MLflow tag ``approved=true`` on the build run.

    Refuses (exit 3) when ``vN`` is not on the Hub, when no build run is found, when the version
    is PARTIAL (MLflow tag ``cxv.partial`` or manifest ``build.partial``; no override), when the
    Hub manifest cannot be read or lists no eval file, when its manifest has ``build.grounded``
    without a final grounded eval (provisional, none, unreadable; no override, decision 14), and,
    unless ``allow_unscored``, when the build has no scores or no strict review. Missing or
    unreadable information counts as unscored (fail closed).
    """
    if not _VERSION.fullmatch(version):
        raise PublishRefused(f"'{version}' is not a dataset version (expected vN)")
    tags = hub.list_tags(repo, "dataset")
    if version not in tags:
        raise PublishRefused(f"{repo} has no tag {version}")
    run_id = tracker.find_run_by_tag(VERSION_TAG, version)
    if run_id is None:
        raise PublishRefused(f"no MLflow build run tagged {VERSION_TAG}={version}")
    run_tags = tracker.get_run_tags(run_id)
    try:  # fail closed: the MLflow tag OR the Hub manifest says partial; unreadable = refuse
        hub_partial, has_eval = _hub_partial(hub, repo, version)
    except Exception:
        raise PublishRefused(
            f"cannot read {MANIFEST} of {version} on the Hub, so it cannot be shown not to be a "
            "PARTIAL dataset; approval is refused"
        ) from None
    # no override flag: only the complete scored version is approved
    if hub_partial or run_tags.get(PARTIAL_TAG) == "true":
        raise PublishRefused(
            f"{version} is a PARTIAL dataset (stored-only build, not all turns scored, no eval "
            "set) and cannot be approved; approve the complete scored version instead"
        )
    if not has_eval:  # only a version with its frozen eval set is approved
        raise PublishRefused(f"{version} has no eval file in its {MANIFEST}; approval is refused")
    try:  # decision 14: a grounded version needs a FINAL grounded eval, no override; fail closed
        hub_manifest = json.loads(hub.read_file(repo, "dataset", MANIFEST, version))
        gp.check_approvable(hub_manifest, run_tags)
    except PublishRefused:
        raise
    except Exception:
        raise PublishRefused(
            f"cannot check the grounded eval of {version} in its {MANIFEST} on the Hub; approval "
            "is refused"
        ) from None
    run_scored = run_tags.get("scored") == "true"
    try:
        scored = run_scored and _hub_reviewed(hub, repo, version)
    except Exception:  # unreadable manifest: fail closed
        scored = False
    if not scored and not allow_unscored:
        raise PublishRefused(
            f"{version} was built without scores or without the strict review; approval needs "
            "--allow-unscored"
        )
    approved_tag = f"{version}-approved"
    already = approved_tag in tags
    if not already:
        hub.create_tag(
            repo, "dataset", approved_tag, revision=hub.resolve_revision(repo, "dataset", version)
        )
    mlflow_tags = {"approved": "true"}
    if not scored:
        mlflow_tags["approved_unscored"] = "true"
    tracker.set_tags(run_id, mlflow_tags)
    return Approved(version, run_id, scored, already)
