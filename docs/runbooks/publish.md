# `cxv publish` (task 5.1)

Merges the `candidate` version's LoRA into its base model and pushes `adapter/`, `merged/` and a
model card to the private model repo `<HF_ORG>/cx-voice-<base>` as Hub tag `vK` (FR-P1, FR-P2).
It never sets an alias and never creates the repo.

## Run

```bash
cxv queue worker            # a worker must be running (the export is a queued swift job)
cxv publish                 # waits for the export
cxv publish --no-wait       # prints the export job id; rerun to resume
```

Optional `--session`, `--task`, `--pr` (or env `CXV_SESSION`, `CXV_TASK`, `CXV_PR`) tag the MLflow
run `publish-vK` (task defaults to `5.1`). Output JSON: `status`, `version`, `tag`, `commit`,
`run_id`, `job_id`.

## What it does

1. Preconditions (below), then resolves the candidate from its version tags: `hub_repo`,
   `hub_revision`, `cxv.train.run_id`, `cxv.adapter_path`, `cxv.filter_version`, `cxv.gate.run_id`.
2. Downloads `runs/<train run>/` at `hub_revision` to
   `$CXV_CACHE_DIR/container/publish/<version>/adapter` (that directory is the host side of the
   `/cx-cache` mount, the only cache directory the swift image sees).
3. Queues `swift export --adapters ... --model ... --model_revision ... --use_hf true
   --merge_lora true --output_dir <.../merged>`. No `--push_to_hub` (it has no tag and the repo
   would default to public). `merged/` must have `config.json` and `*.safetensors`.
4. `vK` = highest integer `v<N>` tag of the model repo plus one (`v1` if none; `v3b` and
   `v3-approved` are ignored). One Hub commit (parent = current `main`) adds `adapter/`,
   `merged/`, `README.md` and deletes the previous top-level ones; `runs/` stays. Then tag `vK`.
5. MLflow: version tags `hub_tag=vK`, `hub_model_revision=<commit>`; run `publish-vK` with params,
   `MODEL_CARD.md` and `publish_manifest.json`.

## Refusals (exit 3, `{"status": "refused", "error": ...}`)

MLflow unreachable; no `candidate` alias; the model repo is not private; the candidate is not promotable (experiment-only,
unapproved or partial data); dirty git tree; model repo missing; candidate tags missing or in
another repo; gate evidence missing or malformed (`cxv.filter_version` of the form `of-<N>`, at least `MIN_CERTIFIED_FILTER_VERSION`, not above the current `FILTER_VERSION`; `cxv.gate.run_id`); the adapter's `lineage.json` not clean or its dataset without `vN-approved` on the same commit; the dataset of the candidate has a provisional grounded eval (build run tag
`cxv.eval_provisional=true`, or the manifest fails `check_approvable`; an unreadable manifest, or a build run that is not the manifest's, refuses; there is no override), or its `vN` tag cannot be found (fail closed); a Hub tag
`vK` that already exists on another commit; another registry version with `hub_tag=vK`; an
`already_published` version whose Hub tag does not resolve to its `hub_model_revision`.

Dataset manifest: publish needs `build.mlflow_run_id` in the dataset manifest (every build since
948d8bf, 2026-12-10). An older dataset must be rebuilt: the `dataset_repo` fallback tag is not
written by `cxv data build` today, so there is no other way to find its build run.

Exit 1: export job failed or produced no weights, Hub or MLflow error. Exit 0 also covers
`already_published` (the version has `hub_tag` and that Hub tag exists).

## Resume

State is in `$CXV_CACHE_DIR/container/publish/<version>/state.json` (tag, export job, Hub commit).
Rerun `cxv publish`: a finished export is not repeated, a commit without a tag only tags, a failed
or cancelled export job is resubmitted (a stale `merged/` is deleted first: ms-swift refuses an
existing `--output_dir`). Delete the work directory to start over. If the Hub commit exists but
`main` moved before the tag, the tag still names that commit. `published_at` is stored once in
`state.json`, so the card is identical on a retry; a lost commit response is recovered because the
rerun reads `main`: when its commit title is this publish's message (or its `README.md` names this
tag and the MLflow version) that sha is adopted and no second commit is made. `runs/` is never
touched.

## Tag taken by another version (state stuck on vK)

Symptom: exit 3, `another registry version already carries hub_tag=vK`, or `Hub tag vK exists on
<sha>, not on this publish`. Recover, in this order:

1. Look at the Hub tags and the MLflow versions with `hub_tag=vK`. If the other version really owns
   `vK` (its `hub_model_revision` equals the Hub tag), nothing is wrong with it: continue at 3.
2. If the MLflow tag is stale (no such Hub tag, or it names another commit), the owner fixes the
   version tag in MLflow (`hub_tag` / `hub_model_revision`); cxv never edits another version.
3. Delete `$CXV_CACHE_DIR/container/publish/<version>/state.json` (keep `adapter/` and `merged/`)
   and rerun `cxv publish`: with no commit recorded it takes the next free tag. A commit already on
   `main` under the old tag stays in the history; the new publish replaces `adapter/`, `merged/`
   and `README.md` anyway. The old `publish-vK` run is ended FAILED when the tag switches by itself.

## Cleanup

After a successful publish the work directory is no longer needed (the Hub holds everything):
`rm -rf "$CXV_CACHE_DIR/container/publish/<version>"` frees the merged weights (several GB). Do not
remove it while a publish of that version is unfinished.

## ms-swift references (pinned 93e0f54)

`swift/arguments/export_args.py:54,80,83,87,106,120-121`, `swift/arguments/merge_args.py:22-23`,
`swift/pipelines/export/merge_lora.py:28-80`. The merge copies only `args.json`,
`preprocessor_config.json` and `additional_saved_files` from the adapter directory
(`swift/model/utils.py:297-336`); `lineage.json` and `resolved.yaml` stay in `adapter/`.
