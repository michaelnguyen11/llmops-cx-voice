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

MLflow unreachable; no `candidate` alias; the candidate is not promotable (experiment-only,
unapproved or partial data); dirty git tree; model repo missing; candidate tags missing or in
another repo; the dataset of the candidate has a provisional grounded eval (build run tag
`cxv.eval_provisional=true`), or its `vN` tag / build run cannot be found (fail closed); a Hub tag
`vK` that already exists on another commit.

Exit 1: export job failed or produced no weights, Hub or MLflow error. Exit 0 also covers
`already_published` (the version has `hub_tag` and that Hub tag exists).

## Resume

State is in `$CXV_CACHE_DIR/container/publish/<version>/state.json` (tag, export job, Hub commit).
Rerun `cxv publish`: a finished export is not repeated, a commit without a tag only tags, a failed
or cancelled export job is resubmitted (a stale `merged/` is deleted first: ms-swift refuses an
existing `--output_dir`). Delete the work directory to start over. If the Hub commit exists but
`main` moved before the tag, the tag still names that commit.

## ms-swift references (pinned 93e0f54)

`swift/arguments/export_args.py:54,80,83,87,106,120-121`, `swift/arguments/merge_args.py:22-23`,
`swift/pipelines/export/merge_lora.py:28-80`.
