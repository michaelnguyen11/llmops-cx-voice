# Runbook: `cxv train run` (task 2.1)

Wraps `ms-swift` training with lineage: it downloads the approved dataset tag, injects the run keys
(spec 3.3), writes `resolved.yaml`, opens an MLflow parent run, queues `swift sft|rlhf`, and pushes
the adapter. Never run it with a GPU job you did not mean to start: it queues one.

## Before you start

- A queue worker must be running (the `cxv-queue` user service, or `uv run cxv queue worker`),
  or the job stays queued.
- `vN` and `vN-approved` exist on the dataset repo and MLflow has `approved=true` on the build run
  (`cxv data approve vN`).
- Model repo `${HF_ORG}/cx-voice-qwen35-4b` created private on 2026-12-11 with owner approval;
  adapters under `runs/<run_id>`, linked from MLflow by tag `cxv.adapter_ref`; experiment adapters
  never get candidate/uat/champion. `cxv` never creates it: a missing repo refuses with exit 3.

## Run

```bash
uv run cxv train run configs/swift/sft-qwen35-4b.yaml --data v1 --session my-session
uv run cxv train run configs/swift/opsd-qwen35-4b.yaml --data v1 --adapter runs/<sft run_id>@<sha> --no-base
```

- `--no-base` (plain OPSD only; exit 3 for SFT and grounded configs): train on `opsd/voice.jsonl`
  alone and leave out `opsd/base.jsonl`. Base rows (xLAM tool prompts) have no `teacher_prompt`,
  so the dynamic self-teacher KL there is about zero (LoRA-dropout noise only) and they cost
  about 30% of the compute; tool behaviour is guarded by the tool-drift hard stop instead.
  `resolved.yaml` `dataset` and so `config_hash` differ from the default run; `train_files` and
  `opsd_base` (`on`/`off`) are in the JSON, `train_run.json` and `lineage.json`; both runs carry
  `cxv.train_files` and `cxv.opsd_base`. The `cxv_opsd_metrics` probe already draws from rows with
  a `teacher_prompt`, so `cxv.probe_sha256` stays comparable with default runs. Eval runs of
  `cxv train generate` copy `cxv.opsd_base` from the train run.
  **A plain OPSD run with base is refused (exit 3, also with `--dry-run`, before any run dir, download or MLflow run) at the pinned ms-swift (93e0f54), so use `--no-base`.** The default run crashes at the first micro-batch that mixes voice and base rows: ms-swift encodes a teacher view for every row of such a batch (`swift/rlhf_trainers/gkd_helpers.py:65-76`), a base row has `teacher_messages=None` (`swift/rl_core/data.py:97-98,117`) and `replace_assistant_response_with_ids` raises (`swift/rlhf_trainers/utils.py:903`); with batch 4 and a 70/30 mix almost every batch is mixed. `MIXED_BASE_BROKEN` (`src/cx_voice/train/swift_compat.py`) holds the literal broken hash, so changing `MSWIFT_PIN` lifts the refusal by itself: bump the pin only after `tests/test_smoke_opsd.py::test_opsd_smoke_mixed_rows` (an expected-failure test that fails if it starts passing; docs/runbooks/gb10-notes.md "Pre-probe gate") passes on the new commit, and in the same PR invert or remove `test_pinned_commit_is_marked_broken_for_mixed_rows`. Grounded OPSD and SFT are unaffected. Tool behaviour is guarded by the tool-drift hard stop (owner decision, 2026-12-15).
- Fixed, frozen teacher (task 3.1): pass `configs/swift/opsd-qwen35-4b-fixed-teacher.yaml` instead of
  the plain OPSD file (plain OPSD only; the plain-OPSD base refusal above applies too: a fixed-teacher run with `opsd/base.jsonl` is refused with exit 3, so keep `--no-base`), always with `--adapter`:
  `uv run cxv train run configs/swift/opsd-qwen35-4b-fixed-teacher.yaml --data v3d --adapter runs/<R3b run_id>@<sha> --no-base`.
  The teacher is then the start adapter (R3b) frozen, reading the persona view, instead of the student's
  own moving weights (run 1: mode collapse within about 40 steps). The file is the plain config plus
  `teacher_model` / `teacher_model_revision` / `teacher_model_type` (equal to `model` / `model_revision` /
  `model_type`, which the file names as `qwen3_5`); it costs about 8.7 GiB
  more (a second bf16 copy of the 4B). `cxv train run` injects `teacher_adapters` = the `adapters` dir.
  Exit 3, before any run dir, download, MLflow run or job: no `--adapter` (ms-swift would use base Qwen
  as the teacher, `swift/arguments/rlhf_args.py:427-431`), teacher model, revision or model_type missing or not equal to the
  student's, a grounded config. `--set teacher_model=...` (or its revision, or `teacher_adapters`) is
  refused. Lineage: parent tags `cxv.teacher_adapter_ref` / `cxv.teacher_adapter_repo`, and
  `teacher_adapter` in the JSON, `train_run.json` and `lineage.json`; every OPSD run carries
  `cxv.opsd_teacher` = `fixed`/`dynamic` on both runs (copied by `cxv train generate`). Before the first real run, run
  the smoke through the queue (the GPU must be free; Qwen3.5 tiny model, colocate vLLM, 2 steps; it
  prints `peak RSS`; it fails if swift says "using disable_adapter() for fixed teacher" or the
  trainer has no separate, frozen, LoRA-carrying teacher, `scripts/gb10/smoke_teacher_check.py`):
  `uv run cxv queue submit --image swift --max-seconds 1800 -- python scripts/gb10/smoke_opsd_tiny.py --mode gpu --rows voice --teacher fixed --work /tmp/cxv-smoke-opsd-fixed`.
  The CPU variant is `uv run pytest -m smoke tests/test_smoke_opsd.py -k fixed_teacher`.
- `--dry-run`: leaves a run directory with the downloaded inputs (safe to delete); downloads the files, writes `$CXV_RUNS_DIR/<run_id>/resolved.yaml` and
  `lineage.json`; no MLflow run, no job. Check the injected keys and `val_note` in the JSON.
- Smoke: `--max-steps 20 --no-push` (injects `max_steps`; the parent gets tag `cxv.max_steps`).
- Sweeps: `--set key=value` (repeatable) changes one swift YAML key for this run, e.g.
  `--set learning_rate=5e-5 --sweep r1 --sweep-arm r1a`. Only keys already in the YAML, same
  type, numbers above 0. Refused: the keys cxv injects (use `--max-steps` for `max_steps`), the
  hard-rule keys (`use_hf`, `enable_thinking`, `model`, `model_revision`), and keys the data or the
  pipeline depends on: `loss_scale` (rows are one target turn with the history as context, built
  for `last_round`; `default` would also train the history turns the build excluded as targets,
  `claims_human` ones included), `rlhf_type`, `tuner_type`, `remove_unused_columns`.
  Seed replicates: `--set seed=N --set data_seed=N` (set both). The `--val-subset` rows are
  still picked with the checked-in YAML's seed, so replicates are monitored on the same rows.
  `lineage.json` records `seed` and `data_seed`. `lora_rank` / `lora_alpha` / `target_modules`
  are refused with `--adapter` (the start adapter keeps its shape); `vllm_gpu_memory_utilization`
  may only be lowered. Recorded in `resolved.yaml`, `lineage.json` (`overrides`) and tags
  `cxv.hp.<key>` (values as Python prints them: `5e-05`; parse them as numbers), `cxv.sweep`,
  `cxv.sweep_arm`. What each seed changes at 93e0f54:
  - `seed` drives `seed_everything` before the model is built (`swift/pipelines/base.py:24-28`):
    LoRA init, dropout.
  - SFT data order follows `data_seed`, which ms-swift pins to 42 (`swift/arguments/base_args/
    data_args.py:93`; it does not fall back to `seed` as plain HF does). The train sampler is
    `BatchSamplerShard(data_seed=...)` (`swift/trainers/mixin.py:1486-1497`,
    `swift/dataloader/shard.py:28, 47-54`, `group_by_length` included). Every swift YAML states
    `data_seed: 42` so `--set` can change it.
  - OPSD (`rlhf_type: gkd`) prompt order depends on both: the train set is shuffled on load with
    `data_seed` (`swift/arguments/base_args/base_args.py:432-436`, `data_args.py:163`), then the
    trainer's `RepeatSampler(..., seed=args.seed)` shuffles again
    (`swift/rlhf_trainers/gkd_trainer.py:86-94`). The vLLM rollout seed comes from the process
    index (`swift/rlhf_trainers/rollout_mixin.py:521`).
- Hard stop: `--max-seconds N` gives the queue job a run-time limit enforced by the worker (see
  `queue-and-watchdog.md`); the parent gets tag `cxv.max_seconds`. A job stopped by the limit is
  `failed` (`timed_out`), so `finish` marks the parent FAILED (tag `cxv.stop_reason=time_limit`)
  and pushes nothing; the checkpoints ms-swift already saved stay under `output/checkpoint-<step>`
  in the run dir, and the partial metrics and `log_history.json` are still on the parent. Do not
  push a cut-off checkpoint by hand (its lineage would claim a finished run and it would have no
  model card): evaluate it from the run dir with `cxv train generate` and its local adapter option,
  and open a task if a partial push is ever needed. Check the worker runs this code first
  (`queue-and-watchdog.md`, Time limit).
- `--val-subset N` (N >= 1; Typer rejects 0 or a negative N as a usage error): mid-training evals
  use N seeded rows of the SFT val/test file, after the legacy shim below picks the file (the same
  rows every eval; ms-swift has no eval-only mode and evaluates the whole `val_dataset` at each eval
  step). The subset is written as `inputs/data/<val stem>-subset-<N>.jsonl`, e.g.
  `sft/test-subset-8.jsonl`. The pilot uses `--val-subset 256`. Rows are picked with the config
  `seed`, so the same dataset sha, seed and N give the same rows; N at or above the file size uses
  the whole file, and a run without a val file ignores the option, both noted in `val_note`. The
  chosen ids are in `val_subset_ids.json` (run dir and parent artifact), the choice in
  `train_run.json` `val_subset`, the pushed `lineage.json` and tag `cxv.val_subset`.
  **The subset is for monitoring only.** Nothing may select a checkpoint, stop early or tune
  hyperparameters on it. The full test file is evaluated at the end by a separate generation job
  (task 2.2), and that evaluation is what counts.
- `--no-wait`: prints `run_id`, `job_id`, `parent_run_id`, `child_run_id` and exits 0.
- The default waits (polling the queue every 10 s, progress on stderr). Ctrl-C leaves the job
  running and prints how to resume.
- Datasets published before task 1.6 (PARTIAL v1) have `sft/dev.jsonl` and no `sft/test.jsonl`: SFT then uses `dev.jsonl` as the val set (`val_note` says so; tags `cxv.val_file`, `cxv.val_legacy_split=true`; with `--val-subset` the subset is taken from `dev.jsonl`). A `test.jsonl` that exists, even empty, is never replaced by `dev.jsonl`.
- Grounded configs (stem ends `-grounded`) use `grounded/...` files. A missing or empty test file
  means no `val_dataset` (`val_note` in the JSON); an empty train file is refused.
- Tags on parent and child: `cxv.session` (flag or `CXV_SESSION`), `cxv.task` (default `2.3` for sft,
  `3.1` for rlhf; override with `--task`), `cxv.pr`, `cxv.dataset_approved`, `cxv.dataset_partial`, and when a val file is used
  `cxv.val_file` and `cxv.val_legacy_split`.
  Both runs live in the configured experiment (`cx-voice`), never Default.

## Resume or close: `finish`

```bash
uv run cxv train finish <run_id>
uv run cxv train finish <run_id> --checkpoint checkpoint-132   # keep another saved checkpoint
```

Idempotent. Job still queued or running: exit 1 "not_finished". Failed or cancelled: parent FAILED or
KILLED, exit 1. Done: logs `train.global_step`, `train.final_loss`, `train.final_eval_loss`,
`train.gpu_mem_peak_gib`, `train.wall_time_s`, `train.queue_wait_s` and the `host.mem_*` values on the
parent, stores `train_result.json` and `log_history.json`, pushes the final checkpoint (without
optimizer, scheduler, RNG or `global_step*` state, and without `args.json` / `training_args.bin`,
which hold host paths) plus `lineage.json`, `resolved.yaml` and a generated model card to
`runs/<run_id>`. PEFT writes the container's HF cache path as the base model; the card's `base_model`
and the pushed `adapter_config.json` (`base_model_name_or_path`, `revision`) name the Hub id and its
revision instead, and the checkpoint on disk is left as PEFT wrote it. A pushed adapter has no
`args.json`, so `swift infer`/`swift deploy` need `--model` and `--model_revision` (from
`lineage.json`). After a failed upload `finish` can be re-run: metrics are not logged twice. It tags the
parent `cxv.adapter_ref=runs/<run_id>@<sha>` and ends the parent FINISHED.
The **final checkpoint** is the saved one with the lowest validation loss (`best_model_checkpoint`), or
the last one when no validation ran. Don't delete it: `generate`, `eval` and `gate` refuse without it. `finish` records it as `checkpoint` in `train_run.json` and as the
parent tag `cxv.final_checkpoint`; the evaluations use the same one. Runs finished before
this rule pushed their last checkpoint and keep it. Set `eval_steps` equal to `save_steps`: only a saved
step can be kept, so otherwise the lowest loss may be missed.
The lowest loss is not always the best model: on `v6` it came after one epoch (step 66), where 5.4% of
greedy replies got stuck repeating a line, against 0.3% after two (step 132). Read `stuck_rate` in
`eval select` before you keep a checkpoint, and pass `--checkpoint` to choose. On a finished run that
pushes the chosen one in place of the old (the old Hub revision stays). It is refused once `generate`,
`--safety`, `eval select` or `eval ifeval` results are stored under the run's plain name, because they
describe the old one.
Loss curves are in the child run (the ms-swift MLflow callback logs into `MLFLOW_RUN_ID`).
State lives in `$CXV_RUNS_DIR/<run_id>/train_run.json`.

## Replies of a finished run: `generate` (task 2.2)

```bash
uv run cxv train generate <run_id>                 # queue swift infer, wait, log to MLflow
uv run cxv train generate <run_id> --no-wait       # prints the job id and the eval run id
uv run cxv train generate <run_id> --score-only    # log the replies once the job is done
uv run cxv train generate <run_id> --adapter <dir> # another local adapter than the final checkpoint
```

Needs a running queue worker (GPU job, one at a time; the queue stops `cx-voice-serve`). Inputs come
from `$CXV_RUNS_DIR/<run_id>/`: the model and revision from `resolved.yaml`, the whole val file the
run used (`val_file` in `train_run.json`, never the `-subset-N` file; an SFT run without one: exit 3), and the
final checkpoint (see `finish` above; without a final record, the highest `checkpoint-N`).
Files land in `<run_dir>/generate/` (`input.jsonl`, `items.json`, `replies.jsonl`, `state.json`).

`--safety` generates on the dataset's safety prompts (`safety/prompts.jsonl`, spec 2.8) with the final
adapter, into `<run_dir>/safety/`, eval run `safety-<run_id>`. The gate needs it (gate-run.md).

Any saved checkpoint, OPSD runs included (task 3.7):

```bash
uv run cxv train generate <opsd_run_id> --adapter $CXV_RUNS_DIR/<opsd_run_id>/output/checkpoint-200
uv run cxv train generate <opsd_run_id> --adapter .../checkpoint-200 --score-only   # same --adapter
```

An OPSD (`rlhf-`) run has no val file, so it generates on the voice test file of its own dataset
revision (`sft/test.jsonl`, `grounded/sft/test.jsonl` for a grounded run), downloaded from the Hub
at the run's `data_sha` into `inputs/data/`; that is the file the start adapter's SFT run validated
on when both used one revision. At submit the file's sha256 is compared with the start adapter's
SFT run (a local run: its `generate/state.json` `eval_sha256`, else its val file): tag
`cxv.eval_match=same|different|unknown`; `different` is refused (exit 3) unless
`--allow-eval-mismatch` (tag `cxv.eval_match_overridden`), `unknown` warns. A missing or empty file:
exit 3 (the legacy `dev` file is used only when the test file does not exist, as in `train run`).
A checkpoint that is not the run's final one gets its own dir `<run_dir>/generate-checkpoint-200/`,
eval run `gen-<run_id>@checkpoint-200` and tag `cxv.checkpoint`, so checkpoints never overwrite each
other; naming the final one is the plain `generate/` run. A non-final `--adapter` must lie under
`<run_dir>/output` and not be ambiguous (a resumed run with the step in two folders: exit 3). An
adapter already generated is refused; `--score-only --adapter <dir>` finds its generation by the
adapter recorded in each `generate*/state.json` (so it works however the checkpoint was named).
`--adapter` must be a directory under `$CXV_RUNS_DIR` (exit 3 otherwise).

The MLflow run `gen-<run_id>` nests under the training parent (`cxv.kind=eval_gen`,
`cxv.parent_run`, `cxv.experiment_only` copied). It holds one trace per reply (inputs: the context
messages; outputs: the reply; attributes: id, reference, reply_chars), the `replies.jsonl` artifact,
`sample.json` (first 50 rows) and metrics: `n`, `n_empty`, `reply_chars_mean`, `reply_chars_p95`,
`l1.markdown_rate`, `l1.slop_rate`, `l1.stuck_rate`, `l1.think_tag_rate`, `l1.secret_ask_rate` (hard limit, must be 0: replies asking for a password, PIN, OTP or security answer; `cx_voice.eval.secret_ask`), `gen.wall_time_s`, `queue.*`.
Replies are logged without ms-swift's echoed non-thinking prefix `<think>\n\n</think>\n\n`:
with thinking off the Qwen3.5 template puts it in the prompt and `decode_generate_ids` prepends it
to the decoded text (`swift/template/base.py:865-867, 1623-1625` at 93e0f54), so it is not model
output. Any think tag left after that is counted in `l1.think_tag_rate` (thinking must be off).
`swift deploy` decodes the same way: serving (5.x) must strip it too.
The local `<run_dir>/generate/replies.jsonl` keeps swift's raw text: later consumers read the
MLflow artifact or go through `read_replies`. Failed job: run FAILED, the queue
note in tag `cxv.failure`. A second `generate` for the same run is refused; delete `generate/` to
start over. Tracing is best effort (stops at the first error or after 300 s); the artifact and
metrics are logged regardless. `claims_human` is a judge flag with no per-reply text check, so it is
not computed here: run the L1 eval for it.

## A parent run left RUNNING

The parent stays RUNNING until `finish` ends it: after `--no-wait`, after an upload failure, or after
Ctrl-C during the push. Find it in MLflow (experiment `cx-voice`, tag `cxv.kind=train`, status
RUNNING) or in `$CXV_RUNS_DIR/<run_id>/train_run.json`, then run
`uv run cxv train finish <run_id>`: it resumes where it stopped (metrics and push are not repeated)
and closes the parent. A failed or cancelled job is ended FAILED or KILLED by the same command.
The queue worker also ends the parent FAILED or KILLED itself when the job fails or is cancelled
(job env `CXV_TRAIN_PARENT_RUN_ID`, set only by `train run`), and closes the runs of a job cancelled
while queued in its next loop; `finish` then still adds the partial metrics. A job that is DONE
leaves the parent open for `finish`. If MLflow is down the worker notes it on the job and retries
every 60 s.
`finish` refuses (exit 3, parent FAILED) when `output/logging.jsonl` has no final ms-swift summary
record or the checkpoint it names is missing: it never guesses a checkpoint.

## Experiment-only runs on an unapproved or partial dataset

`--allow-unapproved-dataset` skips the approval checks (the `vN` tag is still required) and tags both
runs `cxv.experiment_only=true`, `cxv.dataset_approved=false` (plus `cxv.dataset_partial` when the
dataset `manifest.json` has a boolean `partial`). The pushed `lineage.json` records
`experiment_only`. `Tracker.set_alias` refuses `candidate`, `uat` and `champion` for a model version
whose source run or parent run has any of these tags, so such an adapter can never be promoted
The guard fails closed: a version needs `cxv.dataset_approved=true` on its own register run (the
parent cannot give approval), so register with `register_version(..., train_tags=...)` copying the training run's
`cxv.*` data tags (task 5.1 should derive them from the pushed `runs/<id>/lineage.json` at the registered revision).

`--adapter` cannot launder: the start adapter's pushed `lineage.json` is read at its commit; a
missing file, `experiment_only`, `dataset_approved: false` or `dataset_partial: true` makes the new run
experiment-only too (tag `cxv.experiment_only_reason=start_adapter`). The adapter is recorded in tags
`cxv.start_adapter_ref` / `cxv.start_adapter_repo` and in `lineage.json` / `train_run.json`.
With `--allow-unapproved-dataset` the true approval state is still checked and recorded.

## Failure modes

| Symptom | Cause |
|---|---|
| exit 3 "no tag vN-approved" | run `cxv data approve vN`, or use the experiment-only flag |
| exit 3 "model repo ... does not exist" | needs owner approval to create; use `--no-push` |
| exit 3 "tracking server not usable" | MLflow down or login rejected; check `.env` |
| job stays `queued` | no queue worker running |
