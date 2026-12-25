# Tool and policy drift check (task 3.7)

Measures whether OPSD training on voice rows damages tool calling: L1 tool-call validity on the
xLAM held-out tool items of the frozen eval set, for the voice SFT adapter and for every OPSD
checkpoint, with the paired change against SFT. Code: `src/cx_voice/eval/drift.py`,
`src/cx_voice/eval/tool_l1.py`.

**Policy items.** `eval-v1` has no `kind: policy` items (no builder emits them yet). The check is
tool-only today and the report says so. When policy items exist, `prepare` includes them and
their replies are generated with the rest; they are scored by the L2 judge, not by L1.

## Steps

All paths given to `swift infer` must exist inside the GPU container. The queue mounts the runs
dir (`CXV_RUNS_DIR`, default `~/.local/share/cx-voice/runs`) at the same path, so keep the work dir
there.

```bash
W=~/.local/share/cx-voice/runs/drift/<opsd-run-name>
uv run python -m cx_voice.eval.drift prepare --eval <eval-v1.jsonl> --out $W
uv run python -m cx_voice.eval.drift plan --input $W --sft-adapter <sft adapter dir> --run-dir <opsd run dir> --base
```

`plan` only prints one `cxv queue submit --image swift -- swift infer ...` per model (`base` with `--base`,
then `sft`, then `opsd-<N>` for every `checkpoint-<N>`): greedy, `max_new_tokens 512`, thinking off, vLLM, the
run's base model and revision from its `resolved.yaml`. vLLM gets `--vllm_gpu_memory_utilization 0.5` (the default 0.9 is too much on unified memory),
`max_model_len` 65536 (the longest held-out Jira prompt is about 44k tokens), `max_lora_rank` = the run's `lora_rank` (vLLM's default 16 is below our 64), and
`--vllm_limit_mm_per_prompt '{"image": 0, "video": 0}'` so the vision tower is neither built nor
profiled (as in the OPSD configs; `gb10-notes.md`). `plan` refuses a checkpoint step found twice (a
resumed run) and writes `drift-plan.json`: each name's adapter path and the run's `resolved.yaml`
sha256, which `score` copies into the report and the MLflow run (params `<model>.adapter`,
`<model>.replies_sha256`). For `--sft-adapter`, prefer the OPSD run's own downloaded start
adapter (under the run dir, `inputs/adapter/...`): it is exactly the LoRA the run resumed, and the
runs dir is mounted in the container.
vLLM LoRA on Qwen3.5 on the GB10 is untested: submit the `sft` job alone first; if vLLM rejects
the LoRA, add `--merge_lora true` (merges on CPU to a sibling directory, about 8 GB per model). **It submits nothing: ask before any GPU
job.** Run the printed commands with the run context, for example
`CXV_SESSION=post-train-measure CXV_TASK=3.7 CXV_PR=<n> <command>`.

Then score (logs MLflow run `drift-<name>` in experiment `cx-voice`):

```bash
CXV_SESSION=post-train-measure CXV_TASK=3.7 CXV_PR=<n> uv run python -m cx_voice.eval.drift score \
  --input $W --eval <eval-v1.jsonl> --name <opsd-run-name> \
  --replies base=$W/replies/base.jsonl --replies sft=$W/replies/sft.jsonl \
  --replies opsd-50=$W/replies/opsd-50.jsonl ...
```

The first `--replies` is the baseline; every later name must be `opsd-<N>` (its MLflow step),
except `sft` right after a `base` baseline, or a sampled model the plan records (below).

## Sampled decoding

Serving may sample, so drift can be measured under the same decoding:

```bash
uv run python -m cx_voice.eval.drift plan --input $W --sft-adapter <adapter> --run-dir <run dir> \
  --sft-only --temperature 0.7 --top-p 0.9 --seed 42
```

Every model but `base` (the greedy baseline) is sampled and named `<name>-<tag>`
(`sft-t0.7-p0.9-s42`). Leave out `--base` when the base replies already exist: with it, `plan`
prints the `base` job again, and running it would overwrite `replies/base.jsonl`. The baseline
of a `score` must be greedy. The plan for the same run is extended, not replaced (a name already
planned with another adapter, or another run, is refused). Score it against `base` and, under
another `--name`, against its greedy twin:

```bash
... score --input $W --eval <eval> --name <run>-d1-vs-base \
  --replies base=$W/replies/base.jsonl --replies sft=$W/replies/sft.jsonl \
  --replies sft-t0.7-p0.9-s42=$W/replies/sft-t0.7-p0.9-s42.jsonl
... score --input $W --eval <eval> --name <run>-d1-vs-greedy \
  --replies sft=$W/replies/sft.jsonl --replies sft-t0.7-p0.9-s42=$W/replies/sft-t0.7-p0.9-s42.jsonl
```

A sampled model logs `sampled/<tag>/tool.<metric>` (and `_delta`) at its greedy twin's step,
param `<name>.decoding`, tag `cxv.decoding`. The seed is the vLLM engine seed (ms-swift `--seed`;
no per-request seed), so a rerun is best-effort reproducible, not guaranteed.

`tool.<metric>_delta` is measured against that run's baseline (param `baseline`). Don't compare
deltas across runs with different baselines: older runs used `sft`, new runs use `base`. To get
OPSD-vs-SFT deltas too, score the same replies again with `sft` first, under another `--name`.

**Use the base model as the baseline** (`plan --base`, then `--replies base=... --replies sft=...
--replies opsd-50=...`). Voice-only SFT can erase tool calling: SFT pilot A
(`sft-20261211T104452Z-13e36f`, checkpoint-1200, no tool rows in its train set) parsed 0.1% of
the 3,039 xLAM items against 93.2% for base Qwen3.5-4B (exact match 0.0% vs 59.8%; drift runs
`5b71b7a3f0ba45f5ac9afa1859d74afc` and `74f5acf3e78f43deba11feb69f324365`). Against an SFT
baseline at the floor, OPSD deltas cannot show a loss. `base` logs `base.tool.<metric>` at step 0;
the base model and revision are params `model` / `model_revision`. Output: `reports/eval/drift-<name>.md` and `.json`.

## Metrics

| Metric | Meaning |
|---|---|
| `parsed` | At least one tool call read from the reply (Qwen `<tool_call><function=...>` XML, Hermes JSON in `<tool_call>`, or a bare JSON call / list), after dropping the empty `<think>...</think>` prefix ms-swift puts on every reply with thinking off. A `<tool_call>` block in neither form is skipped, as ms-swift does |
| `schema_valid` | Parsed, and every call names an offered tool, has every required parameter, no unknown parameter, and JSON types that match |
| `name_match` | Same multiset of tool names as the expected calls |
| `exact_match` | Same multiset of `(name, arguments)`; order ignored, `1 == 1.0`; `"1" == 1` for a parameter typed `integer` or `number`; on a parameter typed only `string` a number compares as its text (gold `7890` equals `"7890"`, as the XML renders it) while `"02134"` stays apart from `2134` |

Each rate has a Wilson 95% interval. Each model after the baseline gets the paired delta with a
paired bootstrap 95% interval (2,000 seeded resamples) and the counts of items it broke (baseline
right, model wrong) and fixed. In MLflow, `opsd-<N>` logs `tool.<metric>` and
`tool.<metric>_delta` at step `N`; the baseline logs at step 0.

**Gold is not 100%.** Gold xLAM answers rendered in Qwen XML score 100% parsed, 95.9%
schema-valid and 99.9% exact on `eval-v1` (3,039 tool items): about 4% of gold answers break their
own schema (a required parameter left out, a float for an integer), and three gold answers put
`null` on a `string` parameter, which renders as the text `null` and reads back as `"null"` (as in
ms-swift), so they miss `exact_match`. Read the deltas between
models, not the distance from 100%.

Exit codes: 0 done, 3 refused (missing or mismatched inputs, a result file with the wrong number
of rows or rows out of order, an eval file that is not the one `prepare` read).
