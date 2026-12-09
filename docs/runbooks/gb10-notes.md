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

- **causal-conv1d** has no aarch64 wheel (1.7.0 is source only). Without it, transformers uses its
  torch fallback for the Qwen3.5 short convolution. [verified: PyPI, transformers source; whether
  the vLLM image ships it is to verify]
- **flash-linear-attention** (0.6.1) is pure Python with Triton kernels, so there is no aarch64
  build. If it is installed, install it without the `[cuda]` extra, which would pull torch and
  triton from PyPI. transformers uses a local `fla` package before its torch fallback for the
  Qwen3.5 gated delta rule. [verified: wheel metadata, `transformers/integrations/hub_kernels.py`]
  Triton compiled and ran the gated-delta-rule kernels on sm_121 with NGC 26.09. [verified:
  smoke test 2026-12-08]
- **bitsandbytes**: use >= 0.50.2 if 4-bit is needed (for example a 4-bit base for Qwen4-35B-A3B);
  it adds an sm121 dispatch rule. [verified: bnb release notes]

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
| triton | 3.8.0 nv26.9 | |
| flashinfer | 0.6.18.post1 | |
| deepspeed | not installed | |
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
