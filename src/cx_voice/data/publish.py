"""Publish a built dataset to the Hub and MLflow, and approve it (task 1.7, spec 1, 2.4, 4).

Publish order: checks that need no write (repo exists, version free, ``eval-vE`` frozen rule),
open the MLflow run, push one commit, tag ``vN`` (and ``eval-vE`` when new), then log lineage.
``eval-vE`` is frozen once pushed: if the Hub tag exists with a different ``sha256`` the publish
is refused before anything is pushed; if it is identical the file is not pushed again.

A PARTIAL build (``--stored-only`` with eligible turns still unscored) is published without any
eval file and without an ``eval-vE`` tag or check, so it freezes no test set; the card says so on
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from cx_voice.common.config import DataConfig
from cx_voice.common.hub import HubClient, check_tag
from cx_voice.common.lineage import UNKNOWN, LineageRecord
from cx_voice.common.tracking import Tracker, default_http_retries
from cx_voice.data.build import BuildResult
from cx_voice.data.format import MANIFEST, data_config_hash, eval_path

CARD = "README.md"
RUN_NAME_PREFIX = "data-build"
VERSION_TAG = "dataset_version"
_VERSION = re.compile(r"^v(\d+)$")
EvalState = Literal["new", "identical", "skipped"]
"""``skipped``: a partial build; ``eval-vE`` is neither checked nor created."""
PARTIAL_TAG = "cxv.partial"


class PublishRefused(RuntimeError):
    """A precondition failed (CLI exit 3). Nothing was pushed."""


class EvalFrozenError(PublishRefused):
    """``eval-vE`` exists on the Hub with a different ``sha256`` (spec 2.4, ADR-015)."""


@dataclass(frozen=True)
class Published:
    version: str
    repo: str
    revision: str
    run_id: str
    eval_state: EvalState
    scored: bool
    partial: bool = False


# --- version and eval checks -----------------------------------------------------------------


def next_version(tags: list[str]) -> str:
    nums = [int(m.group(1)) for t in tags if (m := _VERSION.fullmatch(t))]
    return f"v{max(nums, default=0) + 1}"


def check_eval_frozen(
    hub: HubClient, repo: str, eval_version: int, manifest: dict[str, Any], tags: list[str]
) -> EvalState:
    """``new`` if no ``eval-vE`` tag exists, ``identical`` if its file has the same sha256.

    Raises :class:`EvalFrozenError` when the published file differs from the one just built.
    """
    tag, path = f"eval-v{eval_version}", eval_path(eval_version)
    if tag not in tags:
        return "new"
    published = hashlib.sha256(hub.read_file(repo, "dataset", path, tag)).hexdigest()
    built = str(manifest["files"][path]["sha256"])
    if published != built:
        raise EvalFrozenError(
            f"{tag} is frozen: {repo}@{tag} has {path} sha256 {published[:12]}, this build has "
            f"{built[:12]}. Rebuild with a new eval version (--eval-version {eval_version + 1})."
        )
    return "identical"


def is_eval_file(name: str) -> bool:
    """``eval/eval-vE.jsonl`` and anything under an ``eval`` directory (grounded eval included)."""
    return "eval" in Path(name).parts[:-1]


def partial_banner(result: BuildResult) -> str:
    return (
        f"PARTIAL: {result.turns_scored} of {result.turns_total} turns scored (stored-only "
        "build); test set not included or frozen; not for approval; the complete scored set "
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
    ]


def _status(result: BuildResult) -> str:
    if result.partial:
        return "**PARTIAL**"
    return "**UNSCORED**" if not result.scored else "scored"


def _eval_lines(result: BuildResult, ev: int) -> list[str]:
    if result.partial:
        return [
            "No eval file is included and no `eval-v*` tag is created: eval membership depends on "
            "scoring, so the test set is frozen only by the complete scored version. "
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


def _mlflow_lines(build: dict[str, Any]) -> list[str]:
    """Card lines linking the Hub dataset to its MLflow run (empty for a pre-link manifest)."""
    out: list[str] = []
    if build.get("mlflow_run_id"):
        out.append(f"- MLflow run: `{build['mlflow_run_id']}`")
    if build.get("attempt_group"):
        out.append(f"- MLflow attempt group: `{build['attempt_group']}`")
    return out


def render_card(
    cfg: DataConfig,
    result: BuildResult,
    version: str,
    *,
    git_commit: str,
    git_dirty: bool,
) -> str:
    """The dataset ``README.md``: sources, licences, redaction, tool turns, scoring, prompt hash."""
    m = result.manifest
    files = m["files"]
    internal = _internal_only(m.get("licenses", {}))
    ev = m["eval_version"]
    surrogates = "" if cfg.redact.surrogates else " off"
    commit = f"`{git_commit}`" + (" (dirty tree)" if git_dirty else "")
    banner = [f"> **{partial_banner(result)}**", ""] if result.partial else []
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
        f"- Status: {_status(result)}; approval is the Hub tag `{version}-approved`"
        f"{' (refused for a partial version)' if result.partial else ''}.",
        f"- Git commit of the build: {commit}",
        f"- Config hash: `{m['config_hash']}`; seed: {m['seed']}; eval version: "
        f"`eval-v{m['eval_version']}`",
        f"- `student_system_sha256`: `{m['student_system_sha256']}`",
        *_mlflow_lines(m.get("build", {})),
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
        "Tool turns (ABCD agent actions) are kept as `tool` messages in the context of the SFT "
        "rows. They are not loss targets: the SFT loss is only on the last assistant reply "
        "(`loss_scale: last_round`). xLAM tool calls appear in the OPSD base prompts and eval "
        "items.",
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
        *_eval_lines(result, ev),
        "",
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


def _run_tags(result: BuildResult, version: str, eval_state: EvalState) -> dict[str, str]:
    partial = (
        {
            PARTIAL_TAG: "true",
            "cxv.turns_scored": str(result.turns_scored),
            "cxv.turns_total": str(result.turns_total),
        }
        if result.partial
        else {}
    )
    return {
        **partial,
        VERSION_TAG: version,
        "scored": "true" if result.scored else "false",
        "score_model": result.score_model or "none",
        "score_backend": result.score_backend or "none",
        "student_system_sha256": str(result.manifest["student_system_sha256"]),
        "eval_version": f"eval-v{result.dataset.eval_version}",
        "eval_state": eval_state,
        "job_type": "data_build",
    }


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
) -> Published:
    """Check, push one commit, tag, and log the MLflow run. Raises :class:`PublishRefused`.

    ``run_id`` is the build's own run (opened when the build started, see ``build_tracking``):
    it is renamed ``data-build-<version>`` and gets the lineage and ``dataset_version`` tag, and
    the caller ends it. Without it a new run is created and ended here.

    An unscored build would freeze an eval set that a later scored build cannot reproduce (spec
    2.4), so it may only create a new ``eval-vE`` tag with ``freeze_unscored_eval``.

    The run id and ``attempt_group`` (the usage-limit resume group of the build) go into
    ``manifest["build"]`` and the dataset card, so a Hub revision names its MLflow run.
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
    # a partial build never touches eval-vE: no check, no file, no tag (nothing is frozen)
    eval_state: EvalState = (
        "skipped" if result.partial else check_eval_frozen(hub, repo, ev, result.manifest, tags)
    )
    if eval_state == "new" and not result.scored and not freeze_unscored_eval:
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
    try:
        card = _link_run(cfg, result, version, git, run_id, attempt_group)
        revision = _push(hub, repo, result, version, ev, eval_state, head)
        with default_http_retries():
            _log_run(tracker, run_id, cfg, result, version, revision, git, eval_state, card)
    except BaseException:
        if own_run:
            tracker.finish_run(run_id, ok=False)
        raise
    if own_run:
        tracker.finish_run(run_id)
    return Published(version, repo, revision, run_id, eval_state, result.scored, result.partial)


def _link_run(
    cfg: DataConfig,
    result: BuildResult,
    version: str,
    git: tuple[str, bool],
    run_id: str,
    attempt_group: str | None,
) -> str:
    """Add the MLflow links to the manifest (file and dict), then write the card; returns it."""
    build = result.manifest["build"]
    build["mlflow_run_id"] = run_id
    build["attempt_group"] = attempt_group
    if not result.partial:  # a partial build keeps its full local manifest (Hub copy is cut)
        _write_manifest(result.out_dir, result.manifest)
    card = render_card(cfg, result, version, git_commit=git[0], git_dirty=git[1])
    (result.out_dir / CARD).write_text(card, encoding="utf-8")
    return card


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
    state: EvalState,
    head: str,
) -> str:
    """One commit on top of ``head`` (a racing build fails instead of leaving an untagged commit).

    Only the manifest's files plus ``manifest.json`` and ``README.md`` are uploaded. The eval file
    is always part of the commit (identical bytes change nothing). ``eval-vE`` is tagged first, so
    a failure between the tags never leaves a ``vN`` without its eval tag.
    """
    files = [n for n in result.manifest["files"] if not (result.partial and is_eval_file(n))]
    allow = [*files, MANIFEST, CARD]
    with tempfile.TemporaryDirectory() as tmp:
        folder = result.out_dir
        if result.partial:  # upload a staged copy: the eval-stripped manifest is the Hub's only
            folder = Path(tmp)
            for name in [*files, CARD]:
                (folder / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(result.out_dir / name, folder / name)
            _write_manifest(folder, published_manifest(result))
        revision = hub.upload_folder(
            repo,
            "dataset",
            folder,
            f"cx-voice data {version}",
            allow_patterns=allow,
            parent_commit=head,
        )
    if state == "new":  # never for "identical" or a partial build ("skipped")
        hub.create_tag(repo, "dataset", f"eval-v{ev}", revision=revision)
    hub.create_tag(repo, "dataset", version, revision=revision)
    return revision


def _log_run(
    tracker: Tracker,
    run_id: str,
    cfg: DataConfig,
    result: BuildResult,
    version: str,
    revision: str,
    git: tuple[str, bool],
    eval_state: EvalState,
    card: str,
) -> None:
    repo = cfg.output_repo
    tracker.log_config(run_id, cfg.model_dump(mode="json"), data_config_hash(cfg))
    tracker.log_lineage(run_id, _lineage(cfg, repo, revision, git))
    tracker.set_tags(run_id, _run_tags(result, version, eval_state))
    tracker.log_params(
        run_id,
        {
            "hf_id": repo,
            "hf_revision": revision,
            "git_commit": git[0],
            "git_dirty": str(git[1]).lower(),
            "student_system_sha256": str(result.manifest["student_system_sha256"]),
            "scored": str(result.scored).lower(),
            "score_backend": result.score_backend or "none",
            "score_cli_version": result.score_cli_version or "none",
            "redact_workers": str(result.redact_workers or "cached"),
            **_stage_params(result),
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


def _hub_scored(hub: HubClient, repo: str, version: str) -> bool:
    import json

    manifest = json.loads(hub.read_file(repo, "dataset", MANIFEST, version))
    return bool((manifest.get("build") or {}).get("scored", False))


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
    Hub manifest cannot be read or lists no eval file, and, unless
    ``allow_unscored``, when the build has no scores. Missing or unreadable score info counts as
    unscored (fail closed).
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
            f"{version} is a PARTIAL dataset (stored-only build, not all turns scored, no test "
            "set) and cannot be approved; approve the complete scored version instead"
        )
    if not has_eval:  # only a version with its frozen test set is approved
        raise PublishRefused(f"{version} has no eval file in its {MANIFEST}; approval is refused")
    run_scored = run_tags.get("scored") == "true"
    try:
        scored = run_scored and _hub_scored(hub, repo, version)
    except Exception:  # unreadable manifest: fail closed
        scored = False
    if not scored and not allow_unscored:
        raise PublishRefused(
            f"{version} was built without scores (scored=false); approval needs --allow-unscored"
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


def default_out_dir(cache_dir: Path, version_label: str) -> Path:
    return cache_dir / "data" / version_label
