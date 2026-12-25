# GB10 notes (ARM64 + Blackwell sm_121)

What does not work, or only works with care, on the Dell Pro Max GB10. Per CLAUDE.md, record
library gaps here and stop to ask rather than hacking around them. Facts are marked
**[verified]** (installed source, registry metadata, official docs or a run on the GB10) or
**[to verify]** (inferred; to be proven by `scripts/gb10/install-ms-swift.sh` or the smoke test).

Host: driver 580.159.03, CUDA 13.0, Docker 29.2.1.

## Pins

| Component | Pin | Notes |
|---|---|---|
| Base | `nvcr.io/nvidia/vllm:26.09-py3` | Digest recorded and pinned in `docker/swift.Dockerfile` by R.8 |
| ms-swift | `93e0f54f4866bc09569d69e2901989f675ffce25` (4.7.0.dev0) | `MS_SWIFT_REF` in `docker/swift.Dockerfile` |
| Qwen/Qwen3.5-4B | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | |

Library versions in the image are printed by `install-ms-swift.sh`; record them here after each build.
Get or re-check a digest without pulling: `docker buildx imagetools inspect nvcr.io/nvidia/vllm:26.09-py3`.

## Memory

- **Memory is unified (128 GB).** CPU and GPU share it, so CPU offload (for example ms-swift's
  PLE-table offload for Qwen4) does not free anything. Plan from measured peaks. [verified: hardware]
- **An out-of-memory hangs the whole box**; it does not just fail the process. Every GPU job runs
  through `cxv queue` with the memory watchdog on and a `--memory` cgroup cap (ADR-011).
- **Drop the page cache before starting vLLM.** On unified memory, vLLM can fail at startup when
  the page cache holds most of the memory: `sync && echo 3 | sudo tee /proc/sys/vm/drop_caches`.
  `install-ms-swift.sh` does this. [NGC vLLM notes; to verify how often it is needed]
- Host `MemAvailable` stays near 106–110 GB with only small jobs running. [verified: 2026-12-08]

## Base image and CUDA

- **No explicit sm_121 build.** NGC 26.09 images set `TORCH_CUDA_ARCH_LIST=8.0 8.6 9.0 10.0 11.0 12.0+PTX`;
  the GB10 runs the sm_120 kernels. [verified for the 26.09 PyTorch image; to verify in the vLLM image]
- **Driver 580 runs the CUDA 13.4 image** through CUDA minor-version compatibility (CUDA 13.x
  needs driver >= 580). PTX built by the 13.4 toolchain cannot be JIT-compiled by driver 580, so
  any kernel that relies on PTX JIT will fail. [verified: CUDA compatibility guide; runtime
  behaviour to verify]
- **Never let pip replace NVIDIA's builds.** `swift.Dockerfile` freezes torch, vLLM, flash-attn,
  triton, xformers and `nvidia-*` into `/opt/keep-constraints.txt` and installs ms-swift against it.
  `pip check` conflicts are reported, not fatal; `install-ms-swift.sh` verifies what matters.
- **Qwen4 support.** NGC 26.09 transformers or vLLM may predate `qwen4_moe`. `install-ms-swift.sh`
  checks it; the fix is a transformers upgrade inside ms-swift's cap (`<5.27`) or a newer NGC vLLM
  base. [to verify]

## Libraries

- **Qwen3.5 Gated DeltaNet fast path (R.8, 2026-12-11).** `swift.Dockerfile` installs
  `flash-linear-attention==0.6.1` + `fla-core==0.6.1` (pure Python + Triton, no `[cuda]` extra, so
  no PyPI torch/triton) and builds `causal-conv1d==1.7.0` from source (no aarch64 wheel). Without
  them transformers silently runs its torch fallbacks (`integrations/hub_kernels.py:822`
  `use_kernel_func_from_hub_with_fallback`: hub kernel if requested, else the local package, else
  torch). [verified]
  - Build: `MAX_JOBS=8 CAUSAL_CONV1D_FORCE_BUILD=TRUE pip install --no-build-isolation
    -c /opt/keep-constraints.txt causal-conv1d==1.7.0`, about 7.5 min. causal-conv1d's `setup.py`
    hard-codes its `-gencode` list (CUDA >= 13 adds sm_121 among ~9 archs), so
    `TORCH_CUDA_ARCH_LIST` has no effect. No source patches, and no protected package changes
    (the Dockerfile's check passes). `--no-build-isolation` is required: an isolated build would
    pull a PyPI torch. The compile loads unified memory outside the queue and watchdog: build the
    image only when the queue is idle. [verified]
  - Triton prints "Triton 3.9.0 or newer is recommended for Blackwell" (the image ships 3.8.0); the
    fla kernels compile and match anyway. The first training step is about 20 s slower while
    Triton JIT-compiles. [verified]
  - Parity (`scripts/gb10/kernel_parity.py`). The script prints `PARITY` lines and logs
    nothing; they were logged to MLflow by hand, with the script as an artifact.
    - Op level, fwd+bwd, package against the unwrapped torch bodies in modeling_qwen3_5.py (g in
      fp32, as the model computes it), re-measured with the current script at PR #85 head
      `836f07f` by `install-ms-swift.sh` (MLflow `c6f2e65440c44cca8562861ba13c952e`): GDN output
      0.56%, GDN grads ≤0.84%, conv output 0.30%, conv grads ≤0.42%; the transformers wrappers
      return exactly the package outputs; all four wrapped ops (chunk and recurrent gated delta
      rule, conv fn and update) resolve to fla / causal_conv1d. `--require` fails on NaN or >3%.
      The decode ops are only checked for resolution, not parity: add a parity check before any
      eval decodes through transformers (serving and OPSD rollouts use vLLM). [verified]
    - The first run (MLflow `7569a1342e744937a89abb9907acc244`) used an earlier script: g in bf16,
      conv forward only against a hand-written fp32 reference (0.17%). The model-level numbers
      below come from that run. [verified]
    - Model level, Qwen3.5-4B, 32 dev rows (5,485 tokens), against an fp32 torch-path reference:
      torch-bf16 mean |Δlogprob| 0.0215, p99 0.133, top-1 98.65%; fla-bf16 0.0218, p99 0.133,
      top-1 98.65%. This is the same error level as the current path. [verified]
  - Same-seed SFT, 30 steps, batch 8×2, group_by_length:
    - fla run `9b70d0f48fd04b4096570507ab37968c` against baseline `11c6d0f03c0b40baba332e83ba75d0b3`.
      The fla run used a test tag selected by a temporary launcher override, set for both
      `cxv train run` and the worker; the override was not merged (PR #85 review).
    - Logged losses agree within 0.005, eval_loss 1.8315 against 1.8330.
    - Steady state 5.25 s/step against 9.6 s/step (steps 5–30); full-dev eval 295 s against 402 s.
    - GPU peak 42.2 GiB on both. [verified]
- **bitsandbytes**: use >= 0.50.2 if 4-bit is needed (for example a 4-bit base for Qwen4-35B-A3B);
  it adds an sm121 dispatch rule. [verified: bnb release notes]

## GKD/OPSD colocate vLLM needs a single-process dist env (3.1, 2026-12-15)

- `swift rlhf --rlhf_type gkd --use_vllm true --vllm_mode colocate` as one plain process died in vLLM engine init with `KeyError: 'RANK'` (`uniproc_executor.py` `_distributed_args`). The engine uses `external_launcher` (`swift/rlhf_trainers/rollout_mixin.py:526`); ms-swift sets the env via `set_default_ddp_config()` (`swift/utils/torch_utils.py:343-352`) only for GRPO (`swift/arguments/rlhf_args.py:345-346`). Fix: `plugins/single_process_dist.py` calls it at import (no-op under torchrun); both OPSD configs load it first (`tests/test_swift_configs.py::test_opsd_colocate_sets_single_process_dist`). Remove once ms-swift does this for GKD. [verified in source; in-image run pending]

## OPSD KL probe crashed on Qwen3.5 at train begin (3.1, 2026-12-15)

- The first probe past vLLM init died in `cxv_opsd_metrics` `_probe_kl` (`on_train_begin`): `RuntimeError: Sizes of tensors must match except in dimension 3` in `apply_rotary_pos_emb`. Cause: the probe scored with a bare `model(input_ids=...)`. ms-swift's post-encode hook on the PEFT model (`swift/trainers/mixin.py:1071`, `swift/template/base.py:1872-1888`) swaps `input_ids` for `inputs_embeds` in training mode (`swift/template/templates/qwen.py:479-493`), so transformers builds M-RoPE positions from `model.model.rope_deltas` (`modeling_qwen3_5.py:1491-1501`), which the probe's own HF `generate` had left at `[gen_batch, 1]` (`:1828-1832`); `repeat_interleave(1 // 8)` gives batch 0. Fix: score with the inputs the GKD trainer uses (template `data_collator` in the trainer's template context, `gkd_trainer.py:282-286`, which adds the M-RoPE `position_ids`) and restore `rope_deltas` after `generate`. `generate` itself is unaffected: `PeftModel.generate` calls the base model, which has no hook. [verified on CPU in the image: reproduced, fixed]

## Pre-probe gate: tiny OPSD smoke (3.1, 2026-12-15)

Run before every OPSD probe and before a full OPSD run, from the checkout that will run it, **with the queue idle** (no job `running` in `uv run cxv queue list`):

```bash
CXV_SMOKE_REQUIRED=1 CXV_DOCKER_CMD="sg docker -c" uv run pytest -m smoke tests/test_smoke_opsd.py -rxXs   # CPU, ~3 min
```

- The queue must be idle. The CPU smoke runs outside `cxv queue`, so no memory watchdog guards it, and its `--memory 16g` cap is not proven to hold on unified memory (see "Memory caps on unified memory" below, `queue-and-watchdog.md` "Checks"). The test refuses to start each container (fails) while a container labelled `cxv.job` runs (`ops/launcher.py` `JOB_LABEL`) or a `job.json` under `$CXV_CACHE_DIR/queue/jobs/` is in status `running` (`ops/queue.py`). Don't submit jobs while it runs: the check happens at each container start, not throughout.
- `CXV_SMOKE_REQUIRED=1` turns "docker or the image unavailable" from a skip (exit 0, the gate silently passing) into a failure. Always set it when the smoke is used as the gate.
- What it runs: `scripts/gb10/smoke_opsd_tiny.py` in `cx-voice-swift:latest`, the real `swift rlhf` GKD path with the keys of `configs/swift/opsd-qwen35-4b.yaml` (plugins, `callbacks`, `log_completions`, LoRA, no `deepspeed`) and only sizes changed: a tiny random Qwen3.5 (4 layers, 3:1 linear/full attention like the 4B, real tokenizer from the HF cache, no download, `--network none`), 2 steps, the KL probe at start and every step (`probe_n: 2`, `gen_batch: 2`; the script writes these settings to its work dir and points the plugin at them with `CXV_OPSD_METRICS_SETTINGS`, so nothing under `configs/` is replaced; the queue never passes that variable, `tests/ops/test_launcher.py::test_opsd_settings_override_never_reaches_a_job`). Rows are v3d-shaped `opsd/voice` rows: the per-source system prompt (`student_system_for`), earlier user/assistant turns on some rows, `teacher_prompt` from `resources/persona.md`. Passes when both steps finish, `cxv/probe_kl`, `cxv/completion_*` and `cxv/completion_len_ratio` (completion length over the step-0 probe length, task 3.5; with `cxv/len_collapse_flag` in the real runs, which the smoke does not require) are in `logging.jsonl`, and the step-0 probe KL (`kl_step0` in `<output_dir>/cxv_probe.json`, written by the plugin) is below 1e-4. The checkout under test is mounted read-only at `/workspace` (never the queue's worker checkout); all writes go to the pytest work dir; env files are masked as in the queue.
- `test_opsd_smoke_mixed_rows` is an expected-failure test (it fails if it starts passing) that pins the mixed voice+base crash at the pinned ms-swift; `cxv train run` refuses a plain OPSD run with `opsd/base.jsonl` for the same reason (`MIXED_BASE_BROKEN` in `src/cx_voice/train/swift_compat.py`, task 3.1). The set holds the literal hash, so bumping `MSWIFT_PIN` lifts the refusal by itself: bump only after the test passes on the new commit, and invert or remove `tests/train/test_swift_compat.py::test_pinned_commit_is_marked_broken_for_mixed_rows` in the same PR.
- `test_plugin_tests_in_image` runs `tests/test_opsd_metrics_plugin.py` inside the image with the same mounts and no network (torch, transformers and Qwen3.5 are there; on the host those tests skip). It fails if any test skips, and requires `test_completion_logits_qwen35_after_generate` (the 3.1 probe crash regression) to pass. The image has no pytest: every top-level entry the host venv's pure-Python `pytest`, `pluggy` and `iniconfig` distributions install (`pytest`, `_pytest`, `py.py`, `pluggy`, `iniconfig`, their `*.dist-info`) is mounted read-only (same CPython 3.12.3 in both).
- GPU (colocate vLLM, CUDA kernels, the RANK env) runs as a queue job, never a direct `docker run --gpus` (one GPU, one job; the worker stops `cx-voice-serve` and runs the watchdog). The job's `/workspace` is the worker's checkout: the worker mounts the repo its `cxv` package was loaded from (`src/cx_voice/cli.py` `_worker_deps`, `repo = Path(__file__).resolve().parents[2]`), here the stable worker checkout `~/Desktop/workspace/llmops-cx-voice-worker` (a detached git worktree with its own `.venv`, run by the `cxv-queue` user service; see "Queue worker as a systemd user service" below; before 2026-12-22 it was `.claude/worktrees/worker-main` or a session worktree, started by hand). Put the worker on the commit under test first, only while no job is running:

  1. Wait until no job is `running` (`uv run cxv queue list`). Queued jobs will run on the new commit too: cancel or hold them if that matters.
  2. Stop the worker: `systemctl --user stop cxv-queue` (it would also stop a running job, hence step 1). To make sure it does not claim a queued job meanwhile, send the signal while holding `~/.cache/cx-voice/queue/queue.lock` (`flock`), after re-checking that nothing is `running`.
  3. Move the checkout: `cd ~/Desktop/workspace/llmops-cx-voice-worker && git status --short` (must be clean), `git fetch origin && git checkout --detach <sha under test> && uv sync --extra dev`.
  4. Start the worker again: `systemctl --user start cxv-queue`, then `systemctl --user is-active cxv-queue`. Check `git -C ~/Desktop/workspace/llmops-cx-voice-worker rev-parse HEAD` is the commit under test.
  5. Submit the smoke:

     ```bash
     uv run cxv queue submit --image swift --max-seconds 1800 -- python scripts/gb10/smoke_opsd_tiny.py --mode gpu --rows voice --work /tmp/cxv-smoke-opsd
     ```

     Pass: the job is `done` and its `output.log` ends with `smoke: PASS` (including the step-0 KL line). The mixed-rows case is checked on CPU only (the known gap fails the same way on both).
  6. Afterwards put the worker checkout back on the commit the queue should run (usually `origin/main`) with steps 1-4.

- **The queued GPU smoke is a hard precondition before the next probe**, not only the CPU smoke. The CPU run blocks the CUDA kernels (`smoke_cpu_kernels.py`), so the GPU code paths of the probe forward are exercised only there.
- Probe vs trainer forward inputs: the probe scores one sequence at a time through the template's `data_collator` in the trainer's template context, like the GKD trainer (`gkd_trainer.py:282-286`). For a one-sequence batch the Qwen-VL collator also adds packed-sequence keys `cu_seq_lens_q/k`, `max_length_q/k` (`swift/template/templates/qwen.py:559-561`, `swift/utils/transformers_utils.py:358-374`), which the trainer's batches (`per_device_train_batch_size` 4) never get, and `pre_forward_hook` passes them on (`swift/template/base.py:1872-1888`). On the GPU the linear-attention layers would then run fla's varlen kernel (`modeling_qwen3_5.py:518,531` pass `cu_seq_lens_q` as `cu_seqlens`), a path the training forwards never take and the CPU smoke cannot see (fla is blocked; the torch path ignores `cu_seqlens`). The plugin drops those keys (`PACKED_KEYS`, `tests/test_opsd_metrics_plugin.py::test_forward_inputs_drop_labels_and_packed_keys`): one sequence with `cu_seqlens = [0, T]` is the same computation, and the probe then runs the trainer's non-varlen kernels. Still unverified on the GPU until the queued smoke passes.
- `test_opsd_smoke_voice_rows` and `test_plugin_tests_in_image` must pass. `test_opsd_smoke_mixed_rows` (one voice row and one `opsd/base.jsonl`-style row at batch 2, so every batch is mixed whatever the seed) is expected to fail on a known ms-swift gap and xfails only on that error: a micro-batch with both kinds encodes a teacher view for every sample (`swift/rlhf_trainers/gkd_helpers.py:65-76`); a base row has `teacher_messages=None` (`swift/rl_core/data.py:97-98,117`) and `replace_assistant_response_with_ids` raises `'NoneType' object is not reversible` (`swift/rlhf_trainers/utils.py:903`). The plain OPSD run feeds `opsd/base.jsonl` (`cx_voice/train/run.py:304`; 6,235 of 20,782 rows in the 3.1 probe) with batch 4, so it would hit this at step 1. Open: how base rows enter OPSD (spec 2.3, M3). [verified on CPU]
- CPU differences (`--mode cpu`): `use_vllm: false` (vLLM needs the GPU), `use_cpu: true`, `ddp_backend: gloo` (accelerate chose MPI for the one-rank group and DDP's first broadcast failed with `IndexError: map::at`), and `scripts/gb10/smoke_cpu_kernels.py` blocks the CUDA-only `causal_conv1d` / `fla` kernels so transformers uses its torch paths. Not covered on CPU: colocate vLLM (rollouts, weight sync, `sleep_level`, the RANK env from `single_process_dist.py`), the CUDA kernels, bf16 GPU numerics, memory.
- What the CPU smoke does not catch: a file missing from the queue worker's checkout (it mounts the checkout under test, not the worker checkout). The queued GPU smoke does catch it, since it runs from the worker checkout; check that the worker checkout is at the commit you tested.

## Queue worker as a systemd user service (R.13, 2026-12-22)

The queue worker and its memory watchdog run as the `cxv-queue` systemd **user** unit, with linger on, so they survive a logout, a session ending and a reboot. Before this the worker ran by hand in a session shell (last in `.claude/worktrees/v3k-build`) and died with that session: then nothing guarded the next job against an OOM, which hangs the whole box.

Setup on this box (no sudo, nothing in /etc):

| What | Where |
|---|---|
| Unit (rendered) | `~/.config/systemd/user/cxv-queue.service` (template `deploy/systemd/cxv-queue.service`), enabled under `default.target` |
| Code the worker runs | `~/Desktop/workspace/llmops-cx-voice-worker`: a detached git worktree of this repo, own `.venv` (`uv sync --extra dev --extra data`, same packages as the earlier hand-run worker). Container jobs mount it as `/workspace` |
| Config and secrets | the repo-root `.env` only (`~/Desktop/workspace/llmops-cx-voice/.env`, mode 600), read by cxv through `CXV_ENV_FILE=` (`CXV_MEM_FLOOR_GB=18` etc.). No `EnvironmentFile=`: it would turn the empty keys `CXV_BASE_NAME=`, `CXV_SERVE_MODEL=`, `CXV_SERVE_REVISION=` into set-but-empty variables, which beat the code default and compose's `--env-file`, so serve would never be restored after a job |
| Docker | plain `docker`: the user manager has the docker group (checked). `CXV_DOCKER_CMD="sg docker -c"` in the `.env` is for shells that lack the group; the job launcher ignores it here, while `deploy/serve/ctl.sh` (called by the worker) still reads it from the `.env` (harmless) |
| Linger | `loginctl enable-linger "$USER"`: worked without sudo (polkit allows it for your own account) |
| Logs | `journalctl --user -u cxv-queue`; per-job logs under `~/.cache/cx-voice/queue/jobs/<id>/` |

Install or re-render (refuses a checkout under `.claude/worktrees/`, an env file under `/etc` (symlinks resolved) or readable by others, and a `CXV_MEM_FLOOR_GB` below 18 or not a number, parsed with cxv's own parser; warns on a checkout that is on a branch or dirty, or a user without the docker group). Re-rendering a running unit needs `systemctl --user restart cxv-queue` afterwards, only while no job is `running`:

```bash
deploy/systemd/install.sh ~/Desktop/workspace/llmops-cx-voice-worker            # enable + start
deploy/systemd/install.sh --no-start ~/Desktop/workspace/llmops-cx-voice-worker # enable only
```

Daily checks:

```bash
systemctl --user status cxv-queue                       # active (running), NRestarts 0
ls -l /proc/$(systemctl --user show cxv-queue -p MainPID --value)/fd | grep worker.lock
git -C ~/Desktop/workspace/llmops-cx-voice-worker rev-parse --short HEAD   # code jobs run
```

Never start a second `cxv queue worker` by hand while the unit runs: it exits 3 (`worker.lock` held). To run different code, move the worker checkout (steps 1-4 under "Pre-probe gate" above), not a session worktree.

Cut-over from a hand-run worker (done 2026-12-22): install with `--no-start`; check the unit's environment with a probe (`systemd-run --user --pipe -p Environment=CXV_ENV_FILE=<.env> -p WorkingDirectory=<checkout> <checkout>/.venv/bin/cxv queue list`, and `systemd-run --user --pipe docker ps`); take `~/.cache/cx-voice/queue/queue.lock` with `flock`, check that no `job.json` is `running`, SIGTERM the old worker's python process and release the lock; wait for it to exit; `systemctl --user start cxv-queue`; check it is active and holds `worker.lock`.

### Reboot drill (do not reboot just to test it)

Before a planned reboot:

1. `uv run cxv queue list`: no job `running`. Hold or cancel queued jobs you do not want started right after boot (they start as soon as the worker comes up).
2. `loginctl show-user "$USER" -p Linger` is `Linger=yes`, and `systemctl --user is-enabled cxv-queue` is `enabled`.
3. `systemctl --user stop cxv-queue` (clean stop; it does not restart serve).
4. Serve has `restart: unless-stopped` (`deploy/serve/compose.yaml`): if it is up now, docker starts it again at boot and it holds GPU memory until the next job stops it. `make serve-down` first if it should stay down.

After the reboot, before submitting anything (no login needed for the worker to start, but check):

1. `systemctl --user is-active cxv-queue` is `active`; `journalctl --user -u cxv-queue -b` has no errors; `NRestarts` is 0.
2. The worker holds `worker.lock` (daily check above) and runs from the worker checkout at the expected commit.
3. A job that was `running` at a crash or power loss is marked failed when the worker starts (it fails leftovers under the worker lock). Check `cxv queue list` and resubmit if needed.
4. The docker group applies (the user manager starts with the user's groups): `systemd-run --user --pipe docker ps` works. If it does not, the unit's container jobs fail; fix the group, do not add `sg` to the unit by hand.
5. `sg docker -c "docker ps"`: MLflow (`deploy/mlflow/compose.yaml`, `restart: unless-stopped`) is back if it was running before the reboot, else `deploy/mlflow/ctl.sh up`. `cx-voice-serve` is up only if it was up before (see step 4 above); otherwise it starts after the next job that ends while the MLflow alias `uat` exists, or with `make serve-up`.

## Unverified reports

- Triton crashes and GDN compile errors on DGX Spark (NVIDIA forum topic 380704).

## Memory caps on unified memory (ADR-011)

- On the GB10 the GPU allocates from the same unified memory as the CPU, and those allocations may not be charged to the container cgroup. `--memory` / `--memory-swap` may therefore not cap vLLM or training. [unverified: measure with a deliberate over-allocation before relying on it]
- The `cx-voice-serve` container is not watched by the watchdog (it runs only while no job runs). The `MemAvailable` floor kill during jobs is the real guard.

## Verified on 2026-12-08 (R.8)

Versions in the `cx-voice-swift` image, read from the built image by `scripts/gb10/install-ms-swift.sh`
and the smoke run.

| Component | Version | Notes |
|---|---|---|
| Base | `nvcr.io/nvidia/vllm:26.09-py3@sha256:557747337846eecf34486866f3d992383c6f8af869fdb0e365b5093fcaee02c2` | pinned in `docker/swift.Dockerfile` |
| Image | `cx-voice-swift:latest`, id `sha256:c0c5cf2aa66b865695f62229dc8e4c8576b91dc3a9a0d4a67ec1a5b3e8413a87` | |
| Python | 3.12.3 | |
| torch | 2.14.0a0+b2c75dd062.nv26.09 | CUDA 13.4 (forward compatibility); kernel driver 580.159.03 |
| Device | NVIDIA GB10, capability (12, 1) | sm_121 |
| cuDNN | 9.26 (92600) | no Conv3d engine on sm_121, see below |
| vLLM | 0.29.0+5013de39.nv26.9 | |
| transformers | 5.16.1 | does not know `qwen4_moe`, see below |
| peft | 0.22.0 | |
| trl | 0.29.1 | ms-swift dependency, inside the image only |
| accelerate | 1.16.0 | |
| flash-attn | 2.8.3.post1 | |
| flash-linear-attention / fla-core | 0.6.1 | R.8 Gated DeltaNet fast path |
| causal-conv1d | 1.7.0 | built from source (R.8) |
| triton | 3.8.0 nv26.9 | |
| flashinfer | 0.6.18.post1 | |
| deepspeed | not installed | No swift config may set `deepspeed` (`tests/test_swift_configs.py::test_no_deepspeed`): ms-swift calls `require_version('deepspeed')` at arg parsing (`swift/arguments/sft_args.py:265-267`), so the job dies before training. ZeRO-0 adds nothing on one GPU. |
| ms-swift | 4.7.0.dev0 @ `93e0f54f4866bc09569d69e2901989f675ffce25` | `MS_SWIFT_REF` in `docker/swift.Dockerfile` |
| mlflow-skinny | 3.18.0 | |
| qwen_vl_utils | 0.0.14 | needed by the Qwen3.5/Qwen4 loaders |

**Constraints.** The build writes the frozen packages as `name==version`. NGC records torch and
vLLM as `file://` wheels that are removed from the image, so copying `pip freeze` lines broke the
first build. The build fails if any of the 21 protected packages change.

**cuDNN and Conv3d.** cuDNN 9.26 has no Conv3d engine on sm_121 for bf16/fp16 forward, and none
for backward in any dtype (`GET was unable to find an engine`). ms-swift runs a dummy image through
the Qwen3.5/Qwen4 vision tower on text batches (`swift/template/base.py:2591-2596`), so text SFT
failed at step 1. Fixed by `plugins/gb10_conv3d_no_cudnn.py`, loaded through `external_plugins`:
Conv3d only, cuDNN off for forward and backward. Gradients match a CPU fp32 reference within bf16
tolerance (0.3% relative). Remove the plugin when NGC cuDNN supports Conv3d on sm_121.

**Qwen3.5/Qwen4 loaders** need `qwen_vl_utils>=0.0.14` (`swift/model/models/qwen.py:1159`).

**transformers and Qwen4.** transformers 5.16.1 does not know `qwen4_moe`. ms-swift's Qwen4 best
practice asks for `transformers>=5.26.0` (`docs/source_en/BestPractices/Qwen4-MoE-Best-Practice.md:15`).
Open for M7: NGC transformers is frozen with vLLM.

**vLLM on unified memory.** vLLM failed at startup (`CUBLAS_STATUS_INTERNAL_ERROR` in
`determine_available_memory`) with 94 GB of page cache and 16 GB free. It passed after
`sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`. The install script uses `sudo -n` and prints
a note when it cannot drop the cache. A sudoers entry for that one command would avoid the note;
this is an owner decision.

**Container user.** Containers must run as the user (`--user`). A root container wrote root-owned
files into `~/.cache/huggingface`. The verify steps now run as the user.

**Smoke (R.8).** `swift sft`, 10 LoRA steps, Qwen3.5-0.8B at `2fc06364715b967f1860aea9cf38778875588b17`,
50 synthetic rows, through `cxv queue`:

- done in 42 s wall (11 s training); loss 1.45 to 0.50 (train_loss 1.249);
- peak host memory used 16.6 GB (minimum MemAvailable 105 GB); torch reported 1.97 GiB;
- MLflow experiment `cx-voice`, run `smoke-sft-20261208T105806Z` (`b6d47f4921b14a4c81d02ec0ce4e4873`).

Run it with `CXV_DOCKER_CMD="sg docker -c" scripts/gb10/smoke-swift-sft.sh`.

**Run status.** A run started by swift's MLflow callback, with no `MLFLOW_RUN_ID` passed, stays
FINISHED even if training crashes. `cxv train run` (task 2.1) passes the run id, so the worker can
mark it FAILED.

**Thinking.** The vLLM raw-prompt generation in the smoke started with `<think>`. Training and
serving set `enable_thinking` to false.

## nvidia-smi on unified memory (checked 2026-12-09)

`nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits` prints `0, [N/A], [N/A]`: utilisation works, GPU memory fields are `[N/A]` because the GPU shares host memory. The queue therefore logs `gpu.util_pct` only. Memory is the HOST-wide `host.mem_*` family from `/proc/meminfo`: it covers GPU allocations (unified memory) but also any other work running on the machine at the same time, so compare `host.mem_peak_delta_gb` (peak minus the level at job start) and note concurrent jobs. A per-container figure (cgroup `memory.peak`) is not logged: GPU allocations on the GB10 may not be charged to the container cgroup (see above).

`nvidia-smi` can hang in the driver (D state). The probe runs in its own daemon thread with a 2 s timeout and no wait on the killed child, so the watchdog never waits for it. It stops asking only on `[N/A]` or a missing binary, not on a timeout.

## Grounded OPSD memory plan (G.6, 2026-12-09; derived, not yet measured)

For `configs/swift/opsd-qwen35-4b-grounded.yaml` (colocate vLLM, `sleep_level: 1`, batch 4 × GA 4,
`max_length` 4096, `max_completion_length` 128, `vllm_max_model_len` 4224, no image/video slots).
Arithmetic only; replace with the queue's `host.mem_peak_delta_gb` after the first run.

**Plain OPSD (3.1)** uses the same plan (`configs/swift/opsd-qwen35-4b.yaml`: utilization 0.25, no
image/video slots) with `max_completion_length` 256 and `vllm_max_model_len` 4352: the "Logits + KL" row
roughly doubles (4 × 257 × 248,320, ~5 GiB instead of ~2.5), so the trainer peak is ~25 GiB and the
rollout phase ~44–56 GiB. Both OPSD configs set `vllm_max_model_len = max_length + max_completion_length`.

vLLM source: line numbers below were checked against the upstream vLLM 0.29.0 sdist (architect
review) and read again in the installed source of the `cx-voice-swift` image
(`/usr/local/lib/python3.12/dist-packages/vllm`, NGC `0.29.0+5013de39.nv26.9`); the lines match.
The runtime behaviour on this box is still to be confirmed by the first run.

Model facts (`config.json` at `851bf6e`): 32 layers, of which 8 full attention (every 4th; 4 KV
heads × head_dim 256) and 24 Gated DeltaNet (32 value heads × 128 × 128 state, no KV cache);
hidden 2560, MLP 9216, vocab 248,320, `mamba_ssm_dtype: float32`; weights 9.32 GB (8.7 GiB) bf16.

**How vLLM sizes its memory on the GB10.** vLLM reserves `gpu_memory_utilization × total`
(`vllm/v1/worker/utils.py:516-533`) and gives the KV cache what is left after the profile:
`requested − non_kv_cache_memory − cudagraph estimate` (`vllm/v1/worker/gpu_worker.py:606-610`).
The GB10 is an integrated GPU (`vllm/platforms/cuda.py:684`), so vLLM's `MemorySnapshot` takes
free memory from psutil `available`, not `cudaMemGetInfo` (`vllm/utils/mem_utils.py:148-155`):
**page cache counts as free**. It is free only once the kernel reclaims it, and that can lag the
allocation. That is the R.8 failure (`CUBLAS_STATUS_INTERNAL_ERROR` in `determine_available_memory`
with 94 GB of page cache): the start-up check passed, the allocation did not. So drop the page cache
before the job (`docs/runbooks/grounded-training.md`, "How to run"), and keep the reservation small.
The start-up profile also runs the vision encoder unless every multimodal limit is 0: with
`vllm_limit_mm_per_prompt: '{"image": 0, "video": 0}'` the vision tower is not built
(`vllm/model_executor/models/interfaces.py:374`), which lowers both weights and profile peak.

| Item | Size | How |
|---|---|---|
| Trainer weights (bf16) | 8.7 GiB | `model.safetensors.index.json` total_size |
| LoRA r64 all-linear (LM only, ~0.13B params): fp32 weights + grads + Adam m, v | ~1.9 GiB | 0.13B × 16 B |
| Activations, gradient checkpointing, worst case 4 × 4096 | ~5.4 GiB | 32 layer inputs × 4 × 4096 × 2560 × 2 B = 2.7 GiB, plus one layer recomputed (MLP 4 × 4096 × 9216 tensors, LoRA dropout copies, DeltaNet chunk states) ~2.7 GiB. Realistic batches (padded ~600 tokens) ~1 GiB |
| Logits + KL, student and teacher | ~2.5 GiB | GKD pads left (`swift/arguments/rlhf_args.py:466-468`) and keeps logits for the completion only (`gkd_trainer.py:123-135`): 4 × 129 × 248,320, bf16 plus fp32 log-softmax per side. `logits_to_keep` is on only because transformers ≥ 5 is installed (5.16.1): for multimodal models with transformers < 5 ms-swift turns it off (`swift/trainers/mixin.py:230-231`), and logits would cover the whole sequence (4 × 4096 × 248,320 × 2 B = 7.6 GiB per side before fp32 copies) |
| Teacher forward (no grad, teacher view) | ~1 GiB | transient, one layer at a time |
| CUDA context, allocator slack | ~3 GiB | assumed |
| **Trainer peak** | **~22.5 GiB** | |
| vLLM awake (`vllm_gpu_memory_utilization: 0.25`) | 30.4 GiB | 0.25 × ~121.6 GiB (host MemTotal; vLLM's `total_memory` on the GB10 to measure) |
| of which KV and DeltaNet state | ~17.7 GiB | 30.4 − weights 8.7 − profile/CUDA graphs ~4 (less without the vision tower) |
| KV need of one rollout | ~2 GiB | 16 sequences (`max_num_seqs` = batch × `steps_per_generation`, `swift/rlhf_trainers/rollout_mixin.py:466-468`) × ≤ ~2.1k tokens × 32 KiB/token (8 layers × 2 × 4 × 256 × 2 B) ≈ 1 GiB, plus DeltaNet state ~52 MB per sequence ≈ 0.8 GiB |
| vLLM asleep (level 1) | ~9.7 GiB | level 1 offloads the weights to CPU and frees the KV cache (`vllm/entrypoints/llm.py:805-822` in the image). **On unified memory the "CPU" copy is the same pool**, so the 8.7 GiB of weights stay counted |

**Two effects not measured yet:**

1. **Mamba "align" mode.** ms-swift turns prefix caching on for colocate rollouts
   (`vllm_enable_prefix_caching: True`, `swift/rlhf_trainers/args_mixin.py:173`), and for hybrid
   models vLLM then sets `mamba_cache_mode = "align"` (`vllm/model_executor/models/config.py:624`,
   `:635`; `vllm/config/cache.py:188-196`): a DeltaNet state is kept per cached block, not one per
   sequence. The architect review estimates 2–3 GiB per sequence. My block arithmetic gives less
   (~52 MB per block, blocks of ≥ ~512 tokens, so ~0.2 GiB per 2k-token sequence). Either way it
   comes out of the fixed KV budget (`requested − non_kv`), so a larger need means fewer concurrent
   sequences and slower rollouts, not more memory. If rollouts queue, `vllm_enable_prefix_caching:
   false` (prompts barely share prefixes with `num_generations` 1) is the first thing to try.
2. **Pinned-host sleep backup.** Level-1 sleep copies the weights into pinned host buffers. If those
   8.7 GiB stay allocated after wake-up (allocator caching), they add to the rollout phase.

Phase peaks: **rollout ~44 GiB** (trainer weights, LoRA, context 13.6 + vLLM 30.4), **up to ~53 GiB**
with the pinned backup; **training ~32 GiB** (trainer 22.5 + sleeping vLLM 9.7). At 0.5 the rollout
phase would be ~74–83 GiB. With ~100 GiB `MemAvailable` before the job, 0.25 leaves ≥ 47 GiB, above
the 18 GB watchdog floor and under the 100 GB job cap. Below ~0.2 the KV left after weights and
profiling gets close to the need. `vllm_max_model_len: 4224` keeps vLLM from sizing for a
262,144-token request.

Grounded SFT for comparison (no vLLM, `max_length` 3072): worst case 4 × 3072 is ~48 GiB, because
SFT keeps logits from the first target token of the batch (right padding,
`swift/trainers/seq2seq_trainer.py:110-112`, `swift/trainers/mixin.py:1338-1343`): 4 × 3072 ×
248,320 in bf16 plus fp32 loss and its gradient is ~30 GiB. Realistic batches (padded ~500–1,500
tokens) are ~15–25 GiB.

Open: measure vLLM's `total_memory` on the GB10, the real rollout and training peaks, the align-mode
state size, whether the pinned backup persists, and whether `sleep_level: 2` (weights discarded,
re-synced from the trainer each step) is worth ~8.7 GiB here.

## Eval image `cx-voice-swift:eval` (task 4.1, 2026-12-14)

- Built by `scripts/gb10/build-eval-image.sh` FROM the exact training image id `sha256:ddd1e19b…` (tagged `cx-voice-swift:pin-ddd1e19bc68b`, 12 hex characters), plus `evalscope==1.15.1`, `langdetect==1.0.9`, `immutabledict==4.3.1` and nltk `punkt_tab`. Result: `sha256:a121c2d1…` (rebuilt with the additions-only guard and an empty build context), label `org.cx-voice.base-image-id`.
- Additions only (build-time check: all 267 packages of the training image keep their version; 21 added). Key versions: ms-swift 4.7.0.dev0 (93e0f54), vLLM 0.29.0 (NGC 26.09), torch 2.14.0a0 (NGC), transformers 5.16.1.
- `cx-voice-swift:latest` is not rebuilt or retagged; training stays bit-identical. The queue's `eval` image runs `swift eval` only (launcher and queue refuse any other command).
- Rebuild only when the training image changes (pass `SWIFT_IMAGE_ID`), and record the new ids here.

### Running IFEval (`cxv eval ifeval`)

```bash
cxv eval ifeval --run <train run id> --base      # once per base model + revision
cxv eval ifeval --run <train run id>             # the run's adapter
```

- Data: `google/IFEval` `ifeval_input_data.jsonl` at revision `966cd89545d6b6acfd7638bc708b98261ca58e84` (apache-2.0, 541 prompts), fetched once into `$CXV_RUNS_DIR/eval-data/ifeval-966cd89545d6/default_train.jsonl` with a manifest (revision, sha256). evalscope reads it through `--eval_dataset_args '{"ifeval": {"local_path": ...}}'`, so its ModelScope default (`opencompass/ifeval`) is never downloaded.
- Output: `$CXV_RUNS_DIR/eval-ifeval/<run id | base-<model>-<rev8>>/<data rev12>-t<max tokens>/` (evalscope under `evalscope/`, report `**/reports/**/ifeval.json`, report schema v2). ms-swift also appends `eval_result.jsonl` to the adapter dir, or for the base model to `result/<model>/` in the mounted repo (gitignored).
- A finished result is reused (`result.json`, in a sub-directory named by the data revision and token limit); delete it to run again. "Re-run to resume" re-attaches to the queued job; a resubmitted job (after a failure) starts the evaluation from scratch in a new MLflow eval run.
- **Hang risk.** At ms-swift 93e0f54, `swift eval` waits for its deploy subprocess with `while not is_accessible(port)` and never checks that the subprocess is alive (`swift/pipelines/infer/deploy.py` `run_deploy`). If vLLM dies at startup (out of memory, LoRA rank mismatch), the job hangs: check `cxv queue status <job>` (and `docker logs` of its container), then `cxv queue cancel <job>`.

## `NVRM: ... Out of memory [NV_ERR_NO_MEMORY]` at every vLLM start (checked 2026-12-15)

At each vLLM start (drift and generate `swift infer` jobs; seen 2026-12-15 02:37, 05:55, 11:08,
11:22) the kernel log shows bursts of `NVRM: nvCheckOkFailedNoLog: Check failed: Out of memory
[NV_ERR_NO_MEMORY] ... _memdescAllocInternal`: dozens to about 900 lines within a minute. There are
none during SFT training. The jobs succeed. They come from vLLM's memory profiling and allocation
probing on unified memory, and are benign.

A real out-of-memory looks different: the job fails or its record says `killed by memory watchdog
at ... GiB available`, and `MemAvailable` (`free -g`, `host.mem_min_available_gb`) is near
`CXV_MEM_FLOOR_GB`. NVRM lines alone, with a job that finished `done`, are not a problem.

## The docker `--memory` cap does not bound GPU allocations (checked 2026-12-15)

On the GB10, a job container's cgroup `memory.current` showed 4.3 GB while nvidia-smi showed the
same job at 46,061 MiB and host used was about 69 GiB: CUDA allocations on unified memory are not
charged to the container's cgroup. The NFR-4 `--memory` / `--memory-swap` cap therefore does not
bound GPU allocations, and the MemAvailable watchdog is the real guard.

## SFT batch size and loss memory (2026-12-25)

Plain SFT on the Jira data (v4) was killed twice by the memory watchdog (floor 18 GiB available):

| Queue job | Train batch × accumulation | Eval batch | Killed | GPU peak |
|---|---|---|---|---|
| `01798175077504824972-aaae3b` | 8 × 2 | 8 | during the val eval | 84.7 GiB |
| `01798197894556841946-9c93be` | 8 × 2 | 2 | first train steps after the step-500 checkpoint | 89.4 GiB |

The peaks are `job.gpu_mem_peak_gb` on the swift child runs `82197c6e4b5e414ba8787c4d39baca85` and
`0906b300844140bda51b56a70c4c6e63` (parents `0c71a40db752498b8ae6c69125886399` and
`5bd33c7ea62a4fdaa99cc7dc90a8489a`). The second run stayed at or below about 65 GiB until then, so a
run that starts well proves little. ms-swift keeps
logits from the earliest reply start in the batch to the batch's longest row
(`swift/trainers/mixin.py:1339`), for every row, over the 248,320-token vocabulary. One row with a long
reply, grouped with other long rows, decides the peak.

Estimate from the token lengths of the 12,616 v4 rows that fit 4,096 tokens, with length-grouped
batches simulated for 40 seeds of a 2-epoch run; loss memory only (6 to 10 bytes per logit):

| Train batch | Loss positions, worst batch | Loss memory |
|---|---|---|
| 8 | about 27,400 | 38–63 GiB |
| 4 | about 13,600 | 19–31 GiB |

So SFT trains at 4 × 4 (still 16 rows per optimizer step) and evaluates at 2. The longest batch comes
first with `group_by_length`, but it is not the batch with the most loss positions: the first steps do
not show the peak.

Speed: probes on the older `v1` data gave 15.7 s/step at 4 × 4 (20 steps,
`49643f5553a74cfd8d3bd09d36de1506`, 18.5 GiB) and 18.6 s/step at 8 × 2 (30 steps,
`e2ba285903dd4dbfbd45f19987c1d095`, 27.1 GiB), both without `group_by_length`. On `v4` with it, the
first 200 steps (before any val eval) averaged 18.6 s/step at 8 × 2 and 19.0 s/step at 4 × 4.
