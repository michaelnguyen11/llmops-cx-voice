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
