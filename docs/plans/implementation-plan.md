# CX Voice — Implementation Plan (Phase −1, release R0)

| | |
|---|---|
| Owner | AI Platform team, OPSWAT |
| Status | Draft for review (re-planned for ms-swift, ADR-012/013) |
| Last updated | 2026-12-08 |
| Related | [PRD](../product/prd.md) · [Architecture](../architecture/architecture.md) · [Specification](../specs/specification.md) |

Goal: the full loop running end to end on public data on the GB10 with Qwen3.5-4B, plus a Qwen4-35B-A3B load and memory check, meeting the [Phase −1 acceptance criteria](../specs/specification.md#7-acceptance-criteria-for-phase-1-release-r0). Estimates assume two engineers; dates are proposals.

## 1. Milestones

```mermaid
gantt
    title CX Voice Phase −1 (ms-swift, proposed)
    dateFormat  YYYY-MM-DD
    axisFormat  %d %b
    excludes    weekends
    section Foundations
    M0 Foundations (PRs 1-5, done)        :done, m0, 2026-12-07, 2d
    MR Re-scaffold on ms-swift            :mr, 2026-12-09, 5d
    section Data
    M1 Dataset pipeline v1                :m1, after mr, 8d
    section Training (ms-swift)
    M2 SFT voice LoRA                     :m2, after m1, 3d
    M3 OPSD student                       :m3, after m2, 5d
    section Evaluation
    M4 L1, L2 judge, calibration, gate    :m4, after mr, 10d
    section Serving and UAT
    M5 Export, serve, rollback            :m5, after m3, 3d
    M6 UAT app + feedback export          :m6, after m4, 6d
    section Target model
    M7 Qwen4-35B-A3B readiness            :m7, after m3, 3d
    section Release
    R0 Phase −1 complete                  :milestone, r0, after m5, 0d
```

| Milestone | Exit gate |
|---|---|
| M0 Foundations | Done: PRs 1–5. What remains after MR is the MLflow server (`deploy/mlflow`) and CI; the rest is rebuilt in MR |
| MR Re-scaffold | No code, config, test or doc of the previous setup left; `git grep -niE 'unslot[h]\|\btr[l]\b\|ollam[a]\|ggu[f]\|modelfil[e]\|gemm[a]'` returns only CLAUDE.md's import rule (ms-swift's own dependencies inside the swift image do not count; the brackets keep this line from matching itself); `swift` image built and verified on the GB10; queue launches the `swift` image and stops `cx-voice-serve`; contracts match the spec; `make lint test` green; CI green |
| M1 Dataset | `cx-voice-data:v1` (sft, opsd/voice, opsd/base, eval-v1) on the Hub; MLflow input; `approved` |
| M2 SFT | Voice LoRA for Qwen3.5-4B via `cxv train run`; MLflow run with sample replies and lineage; no OOM |
| M3 OPSD | Student LoRA via OPSD; KL, length and L1 drift tracked; anchor pass decided from data; candidate pushed |
| M4 Evaluation | Stock baseline report; L1 + L2 on the candidate; calibration from ~100 labelled pairs (AI labels, named as such); `cxv gate run` sets `candidate` |
| M5 Serving | `cx-voice-qwen35-4b:v1` (adapter, merged, card); `cx-voice-uat` served by `swift deploy`; rollback < 5 min |
| M6 UAT | 20 blind reviews + 20 draft edits as MLflow traces; feedback dataset exported |
| M7 Target | Qwen4-35B-A3B loads with LoRA in the swift image; 5 OPSD steps under the watchdog; peak memory and step time recorded; `*-qwen4-35b.yaml` values set |
| R0 | All acceptance criteria checked; go/no-go for real data (Phase 0) |

## 2. Work breakdown

Estimates are engineer-days. Owners are TBD.

### M0 Foundations (done)
| # | Task | Status |
|---|---|---|
| 0.1 | Repo skeleton, Typer CLI, Makefile, pre-commit | Done (PR #1); rebuilt in R.2, R.7 |
| 0.2 | Container image pins | Done (PR #5); replaced by the `swift` image (R.8) |
| 0.3 | Typed configs + resolved-config logging | Done (PR #3); rebuilt in R.4 |
| 0.4 | Hub and MLflow clients, lineage, env | Done (PR #2); rebuilt in R.10 |
| 0.5 | Queue + watchdog + launcher | Done (PR #4); rebuilt in R.6 |
| 0.6 | CI | Done |
| 0.7 | Self-hosted MLflow server | Done (PR #2) |

### MR Re-scaffold on ms-swift
Owner decision (2026-12-08): remove everything from the previous setup and rebuild from the spec. Kept: `docs/`, `deploy/mlflow/`, `docker/swift.Dockerfile`, `scripts/gb10/install-ms-swift.sh`, `resources/`.

| # | Task | Est. | Agent | Status |
|---|---|---|---|---|
| R.1 | Apply ADR-012/013, inventory | 0.5 | architect | Done (PR #7) |
| R.2 | Remove previous setup: delete `src/`, `tests/`, `configs/`, old docker images (all but `docker/swift.Dockerfile`), `deploy/` except `deploy/mlflow/`, `uat/`; purge docs; bootstrap package skeleton (`cxv` CLI stubs per spec §1) | 1 | chore, architect (docs), implementer (skeleton) | Done (PR #8) |
| R.3 | `cx-voice-serve`: `deploy/serve/` (Compose, `swift deploy`, 127.0.0.1:8000) + `ctl.sh` | 1 | implementer | Done (PR #12) |
| R.4 | `contract:` `schemas.py` + `config.py` (`DataConfig`, `GateThresholds` with `l2.judge` `JudgeConfig`, `ServeConfig`, `config_hash` over dicts) + `configs/data`, `configs/gates`, `configs/serve` | 1 | architect | Done (PR #9) |
| R.5 | `configs/swift/*.yaml` + key test (cite ms-swift source) + `train/privileged.py` | 0.5 | implementer | Done (PR #11) |
| R.6 | GPU ops rebuilt: queue, watchdog, launcher (`swift` only), systemd user unit (ADR-011) | 1.5 | implementer | Done (PR #12) |
| R.7 | Makefile for the new targets | 0.25 | chore | Done (PR #8) |
| R.6a | R.6 follow-up (FR-O1, FR-O2): queue records each GPU job in MLflow (wait, run time, exit code, host memory series, GPU utilisation, watchdog tag), bounded and best effort | 0.5 | implementer | In review (PR #26) |
| R.8 | GB10: `install-ms-swift.sh` (fixed: `docker run -i`), digest pin, smoke via queue | 1 | verifier (GPU) | Done (PR #13) |
| R.9 | Runbooks: `queue-and-watchdog.md`, `serve.md`, `gb10-notes.md` | 0.5 | chore | Done (PR #13) |
| R.10 | `common` clients rebuilt: env settings, MLflow tracking, Hub, lineage (ADR-009) | 1.5 | implementer, test-writer | Done (PR #10) |
| R.11 | Host-memory hygiene (FR-O1): `--force-mem` preflight of `cxv data build`, `cxv eval select` and `drift score` against a running queue job (`ops/hostmem.py`); real sample times on the MLflow memory series; `job.container_mem_gb` series | 1 | implementer | In review |
| R.12 | Worker code lineage (FR-O1, FR-O2): the worker stamps `worker_git_sha`, `worker_git_dirty`, `worker_git_untracked_code` on each job, tags the MLflow runs, passes `CXV_WORKER_GIT_SHA` | 0.25 | implementer | In review |
| R.13 | Queue worker as a systemd user service (FR-O1): unit renders a stable checkout + the repo-root `.env`, installer guards (no session worktree, no /etc, floor >= 18, `--no-start`), installed on the GB10 with linger, runbook setup and reboot drill | 0.25 | implementer | In review |
| R.14 | Enforce `CXV_MEM_FLOOR_GB >= 18` in code (`Settings` or the worker), not only in `deploy/systemd/install.sh` (R.13 review follow-up; `contract:` PR) | 0.25 | implementer | Proposed |

### M1 Dataset pipeline
| # | Task | Est. | Status |
|---|---|---|---|
| 1.1 | Loaders: ABCD, Twitter, Ubuntu, xLAM, Bitext → Conversation | 3 | Done |
| 1.2 | Cleaning rules | 1 | Done |
| 1.3 | Presidio redaction with surrogates + entity report | 1.5 | Done |
| 1.4 | De-macro: template match + MinHash | 1 | Done |
| 1.5 | Scorer via the judge client (Claude by default) | 1 | Done |
| 1.6 | Format to ms-swift JSONL (sft, opsd/voice with `teacher_prompt`, opsd/base with `tools`, eval); split by conversation | 1.5 | Done |
| 1.6b | Secret-ask cleaning of the grounded rows (`variants._abcd_candidates`; after #166: 11 asking `multidoc2dial` targets and 248 asking histories across grounded train and test). Must land before any grounded training on v3j or later (follow-up of #165) | 0.5 | Done (PR #168) |
| 1.6c | Regenerate the B2B eval slice with the v3j detector (`b2b-slice-3`, follow-up of #165) | 0.25 | Done (PR #166) |
| 1.7 | Publish to Hub with tag + card; MLflow input; `cxv data approve`. Refuse to publish `eval-vE` if the Hub tag exists with a different file `sha256` (spec 2.4, ADR-015); log `student_system_sha256` from the manifest | 1 | Done |

### M2 SFT (ms-swift)
| # | Task | Est. | Status |
|---|---|---|---|
| 2.1 | `cxv train run`: approved check, key injection, resolved YAML, MLflow parent run, queue submit, adapter push | 1.5 | In review |
| 2.2 | Verify `report_to: mlflow` child runs land in the `cx-voice` experiment; log sample replies | 0.5 | Not started |
| 2.3 | First SFT on `v1`: memory profile, epochs, `loss_scale` check | 1 | Not started |

### M3 OPSD (ms-swift)
| # | Task | Est. | Status |
|---|---|---|---|
| 3.1 | OPSD run from `opsd-qwen35-4b.yaml` with `--adapter <voice>`; confirm `adapters` resumes the voice LoRA (ms-swift source) and teacher views contain the persona while student views do not | 1.5 | Not started |
| 3.2 | Drift control: L1 tool/policy on the candidate; if drift, an anchor pass (fixed self-teacher on `opsd/base.jsonl`) or `sft_alpha`; pick by eval. **Open item (spec §2.3):** decide how base rows train. In dynamic self-teacher mode they have no `teacher_prompt` and give no distillation signal, and `sft_alpha` never applies with `lmbda: 1` on prompt-only rows; so `data.mix.opd_prompts.base: 0.3` adds no signal until this is decided | 1.5 | Not started |
| 3.3 | Per-token divergence histogram; KL clip via `--external_plugins` only if style tokens dominate | 1 | Not started |
| 3.4 | Checkpoint L1 quick checks with early stop (callback or between-run check) | 0.5 | Not started |
| 3.5 | Post-training measurement (roadmap step 1), OPSD step metrics: completion length mean/p90, markdown and slop share, KL vs the voice SFT start weights on a fixed 200-prompt probe every 100 steps (50 until 3.5's kl_every change), to MLflow through an ms-swift callback (`plugins/cxv_opsd_metrics.py`) | 1 | Done (#82) |
| 3.6 | Roadmap step 1, persona versioning: version id and sha256 of `resources/persona.md` in the dataset manifest and on every OPSD run; two alternative personas for an ablation (not run without the owner's go-ahead) | 0.5 | Done (#84); the ablation awaits the owner's go-ahead |
| 3.7 | Roadmap step 1, drift check: L1 tool-call validity (xLAM held-out) and policy items on the base model (the baseline, owner decision 2026-12-11), the SFT checkpoint and every OPSD checkpoint, with the delta. Policy items are not in eval-v1 yet (policy is measured by L2) | 1 | Done (#86, #88, #96); runs on each OPSD checkpoint as it appears |
| 3.8 | Roadmap step 1, `reports/train/opsd-metrics.md` filled from an OPSD run's MLflow metrics (`python -m cx_voice.eval.opsd_report`; template and script in review, the real fill after the first OPSD run) | 0.5 | In review |

### M4 Evaluation
| # | Task | Est. | Status |
|---|---|---|---|
| 4.1 | L1 checks; replies via queued `swift infer`; IFEval via `swift eval`. Sweep selection set (`cx_voice.eval.select_set`, owner-delegated sweep) | 2.5 | In progress |
| 4.2 | L2 pairwise judge (Claude), both orders, traces, bootstrap intervals. Sweep selection L2 (`select_l2`, `cxv eval select`). Gate L2 (`gate_l2`, `cxv eval l2`): candidate and baseline vs gold, correctness / policy rubric, joint paired bootstrap, isolated `eval-gate/` store, `--max-calls` spend guard, stock baseline report mode (ADR-022, Proposed) | 2.5 | In review (gate L2 built and tested with fakes; no real judge call yet, owner questions Q1, Q4-Q6 defaulted as options) |
| 4.3 | Calibration: ~100 labelled pairs, kappa, position bias. `cxv eval calibrate` (`cx_voice.eval.calibrate`), labels by two Claude models that are not the judge: `cxv eval calibrate-labels` (owner decision 2026-12-25; runbook `judge-calibration.md`) | 1.5 | In progress: pairwise built, not run yet; score calibration not built |
| 4.4 | `cxv gate run`; stock Qwen3.5-4B baseline report | 1.5 | In progress: `eval/gate.py` collects evidence, decides, registers and sets `candidate` (needs the 4.2 L2 and 4.3 calibration runs to pass); the stock baseline L2 report is the 4.2 run's `baseline` identity |

> Task 4.4 note: `cxv gate run` must refuse a candidate whose training run (or its parent) has `cxv.experiment_only=true`, `cxv.dataset_approved=false` or `cxv.dataset_partial=true` (tags from `cxv train run --allow-unapproved-dataset`). `Tracker.set_alias` already refuses these for all aliases; its test pins the rule until the gate lands.


### M5 Export and serving
| # | Task | Est. | Status |
|---|---|---|---|
| 5.1 | `cxv publish`: queued `swift export --merge_lora`, push `adapter/` + `merged/`, tag `vK`, model card | 1 | In review |
| 5.2 | `cxv serve set-stage`: alias + restart `cx-voice-serve` at `vK` + smoke; rollback drill | 1 | In review |
| 5.3 | Serving output filter (NFR-3, FR-P3): host-side `eval.output_filter.filter_reply` after `render_links`; removes contacts and URLs not in the grounding, replaces secret asks with a verification template; reuses the `secret_ask` and `brand_claims` detectors; G1 gates on the filtered brand-swap replies (upper 95% CI <= 2 pp) plus a raw guard vs the champion (<= 1 pp), thresholds in `thresholds.yaml` (#158), raw guard implemented in 2.6; L1 `secret_ask` stays raw; reports `l1.filtered.*`. Design: `docs/design/serving-output-filter.md`, ADR-020 | 2 | Design #157, library 5.3a/b #160, brand-swap wiring 5.3c (#161), `of-2` channel-move rewrite 5.3e (owner 2026-12-18; G2 is gated on the filtered serving replies (G2-filtered <= 2%) plus a raw guard vs the champion (upper 95% CI <= 1 pp), #163); 5.3c' `l1.filtered.*` and 5.3d not started |

### M6 UAT and feedback
| # | Task | Est. | Status |
|---|---|---|---|
| 6.1 | FastAPI app with login: blind review + draft edit, calling the OpenAI-compatible serve endpoint | 3 | Not started |
| 6.2 | Feedback as MLflow traces with reviewer decisions | 1 | Not started |
| 6.3 | `cxv feedback export` | 1 | Not started |

### M7 Qwen4-35B-A3B readiness
| # | Task | Est. | Status |
|---|---|---|---|
| 7.1 | Tokenizer + template check (`trust_remote_code`), FP8 or 4-bit load with LoRA in the swift image | 1 | Not started |
| 7.2 | 5-step SFT and OPSD under the watchdog; peak memory and step time; FSDP2 vs Megatron per ms-swift examples | 1.5 | Not started |
| 7.3 | Fill `placeholders/*-qwen4-35b.yaml` and move them up; vLLM serve check for `cx-voice-serve` | 0.5 | Not started |

## 3. Testing strategy

| Level | What | When |
|---|---|---|
| Unit | Cleaning, redaction, de-macro, formatting, config validation, key injection, gate math | Every push (CI) |
| Contract | Loader outputs and every JSONL row against `schemas.py`; swift YAMLs have the required keys (§3.2) | Every push |
| Smoke | Inside the swift image on the GB10: 10-step `swift sft` + 5-step OPSD on Qwen3.5-0.8B with 50 rows, through `cxv queue` | Before each milestone exit |
| Golden | Fixed eval set + seed: L1 numbers stable across reruns | Before gate changes |
| Drill | Rollback; watchdog kill of a swift job; serve stop/start around a job | MR and M5 |

## 4. Definition of done

- Code merged with tests; CI green; `ruff` and `mypy` clean.
- No custom code where an ms-swift command or option exists (reviewer checks).
- Command documented in CLI help and `docs/runbooks/`.
- Runs reproducible from the resolved swift YAML, dataset revision, ms-swift commit, image digest and seed.

## 5. Risks

| Risk | Mitigation |
|---|---|
| ms-swift main moves fast; pinned commit has bugs | Pin by commit; bump only with the install script + smoke; keep `gb10-notes.md` current |
| NGC 26.09 transformers/vLLM predate Qwen4 | Install script checks; newer NGC vLLM base or a transformers upgrade within ms-swift's cap |
| Dynamic OPSD drifts on tools/policy | L1 tool/policy checks every candidate; anchor pass or `sft_alpha` (3.2) |
| Qwen4-35B-A3B does not fit with rollouts | FP8 or 4-bit base, lower `vllm_gpu_memory_utilization`, shorter rollouts; Megatron path; M7 decides before Phase 0 |
| Judge disagrees with humans; data policy blocks the Claude API for real data | Calibrate in M4 (AI labels show consistency between models only); L3 blind human review; `openai_compatible` backend to a local judge via `swift deploy` (the L2 gate accepts only `claude_cli` today) |
| Public data too noisy | ABCD as main voice source; tighten cleaning |
