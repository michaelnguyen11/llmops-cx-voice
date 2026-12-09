# Dataset build, publish and approve (task 1.7, FR-D1-D9, FR-T3)

```bash
# real build (needs ANTHROPIC_API_KEY and CXV_JUDGE_MODEL in .env, and the existing private repo)
uv run cxv data build --config configs/data/phase-minus-1.yaml

# local only: files under $CXV_CACHE_DIR/data/..., no Hub, no MLflow
uv run cxv data build --config configs/data/phase-minus-1.yaml --no-publish --limit 50

uv run cxv data approve v1
```

Needs the `data` extra (`uv sync --extra dev --extra data`). Output is one JSON object; exit codes
0 ok, 1 error, 3 refused (nothing was pushed).

## Stages

load, clean, redact, de-macro, score, format/split, write, publish. The loaders' drop counters are
reset at the start of every build. Per-stage counts (in, out, by source) and every drop reason
(`load.*`, `clean.*`, `demacro.*`, `format.skipped.*`, `format.excluded.*`) go to
`manifest.json` (`build` section) and to the MLflow run (metrics `stage.<name>.out`, `clean.*`,
`redact.*`, `demacro.*`, `score.*`, `format.*`).

## Options

| Option | Effect |
|---|---|
| `--eval-version E` | Eval set `eval-vE` (default 1) |
| `--version vN` | Dataset tag (default: next free `vN` in the Hub repo) |
| `--no-score` | Build **without** quality scores (spec 1). Logged as a warning; `scored=false` in the manifest, card and MLflow tag. All targets are kept. Needs no `ANTHROPIC_API_KEY` or `CXV_JUDGE_MODEL` |
| `--no-publish` | Write the files only (no Hub, no MLflow) |
| `--limit N` | Rows per source; only with `--no-publish` (a sample is never published) |
| `--freeze-unscored-eval` | Let an unscored build create a new `eval-vE` tag. Without it, an unscored publish is refused (exit 3, before the pipeline runs) unless `eval-vE` already exists |
| `--out-dir` | Local directory (default `$CXV_CACHE_DIR/data/<config hash>-e<E>-<scored\|unscored>[-limit<N>]`; a sample never shares a directory with a full build) |

Without `--no-score` and without `ANTHROPIC_API_KEY` the build is refused (exit 3) and names
`--no-score`. Scoring is the Batches API with a resumable store in `$CXV_RUNS_DIR/score/<config
hash>`; a rerun reuses verdicts. The cost lands in the `score.cost_usd` metric (the offline
estimate is `score.estimate_scoring_cost`).

## Publish

The repo `data.output_repo` must already exist (it is never created). One commit is pushed, then
tag `eval-vE` (when new) and then `vN`. The commit is pinned to the `main` sha read during the checks (`parent_commit`), so a racing build fails instead of leaving an untagged commit; only the manifest's files plus `manifest.json` and `README.md` are uploaded. Hub tags: `vN`, `eval-vE`, `vN-approved`.

- **eval-vE is frozen.** If tag `eval-vE` exists and its `eval/eval-vE.jsonl` sha256 differs from
  this build, the publish is refused before anything is pushed; rebuild with `--eval-version E+1`.
  If it is identical, the file is uploaded again (no change) and the tag is left where it is. A re-score can
  change eval membership, so the first scored build after an unscored `v1` needs a new `E`.
- The dataset card (`README.md`) lists sources, licences (marks internal-only for NC or unknown),
  redaction method, that tool turns are `tool` messages in the context and not loss targets, the scoring model or that the data is
  unscored, and `student_system_sha256`.
- MLflow run `data-build-vN` (experiment `cx-voice`): params `hf_id`, `hf_revision`, `git_commit`,
  `student_system_sha256`, `scored`, the lineage record, config, metrics, the dataset as an input,
  artifacts `manifest.json`, `README.md`, `lineage.json`. Tags `dataset_version`, `scored`,
  `score_model`, `eval_state`.
- If the push succeeds but a later step fails, the run is marked FAILED; check the Hub repo for a
  dangling commit or tag before retrying with `--version`.

## Approve

`cxv data approve vN` creates Hub tag `vN-approved` and sets MLflow tag `approved=true` on the
build run (lookup only: it never creates an MLflow experiment). It refuses (exit 3) when `vN` or its build run is missing, and refuses an unscored
build unless `--allow-unscored` (then it also sets `approved_unscored=true`). Both the MLflow tag
and the manifest on the Hub must say `scored`; anything unreadable counts as unscored.

## Redaction scope

Besides turn text and `action` arguments, redaction rewrites the string values (nested dicts and
lists too) of xLAM `meta.answers[*].arguments` with the same per-conversation surrogates as the
query, so the gold call in `eval` and the query agree and no original value reaches the file.
