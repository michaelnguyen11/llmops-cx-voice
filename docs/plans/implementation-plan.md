# CX Voice — Implementation Plan (Phase −1, release R0)

| | |
|---|---|
| Owner | AI Platform team, OPSWAT |
| Status | Draft for review |
| Last updated | 2026-12-08 |
| Related | [PRD](../product/prd.md) · [Architecture](../architecture/architecture.md) · [Specification](../specs/specification.md) |

Goal: the full loop running end to end on public data on the GB10, meeting the [Phase −1 acceptance criteria](../specs/specification.md#7-acceptance-criteria-for-phase-1-release-r0). Estimates assume two engineers; dates are proposals and skip the year-end holidays.

## 1. Milestones

```mermaid
gantt
    title CX Voice Phase −1 (proposed)
    dateFormat  YYYY-MM-DD
    axisFormat  %d %b
    excludes    weekends
    section Foundations
    M0 Repo, envs, queue, HF + MLflow         :m0, 2026-12-14, 5d
    section Data
    M1 Dataset pipeline v1                 :m1, after m0, 8d
    section Training
    M2 Unsloth SFT voice LoRA              :m2, after m1, 5d
    M3 TRL OPD student                     :m3, after m2, 8d
    section Evaluation
    M4 L1, L2 judge, calibration, gate     :m4, after m1, 10d
    section Serving and UAT
    M5 Publish, GGUF, Ollama, rollback     :m5, after m3, 4d
    M6 UAT app + feedback export           :m6, after m4, 6d
    section Release
    R0 Phase −1 dry run complete           :milestone, r0, after m5, 0d
```

| Milestone | Exit gate |
|---|---|
| M0 Foundations | `uv sync` works in both containers on the GB10; `cxv --help` runs; HF org repos exist and the MLflow server runs with experiment `cx-voice`; queue + watchdog kill a test job safely |
| M1 Dataset pipeline | `cx-voice-data:v1` and `eval-v1` on the Hub with dataset card; MLflow dataset input logged; sample review done and `approved` set |
| M2 SFT | Voice LoRA for Gemma 4 E4B trained and pushed; MLflow run with sample replies; no OOM |
| M3 OPD | Student LoRA trained with two teachers; length and KL tracked; candidate checkpoint pushed |
| M4 Evaluation | Baseline report for the stock model; L1 + L2 run on the candidate; calibration report from ~100 human labels; `cxv gate run` sets `candidate` |
| M5 Publishing | `cx-voice-gemma4-e4b:v1` with merged, GGUF, Modelfile, card; `cx-voice:uat` in Ollama; rollback < 5 minutes |
| M6 UAT | 20 blind reviews + 20 draft edits recorded with MLflow traces; feedback dataset exported |
| R0 | All acceptance criteria checked; retro and go/no-go for real data (Phase 0) |

## 2. Work breakdown

Owners are placeholders until the team assigns them. Estimates are engineer-days.

### M0 Foundations
| # | Task | Est. | Owner | Status |
|---|---|---|---|---|
| 0.1 | Repo skeleton: `pyproject.toml` (uv), `src/cx_voice`, Typer CLI, Makefile, pre-commit (ruff, mypy) | 1 | TBD | In review (PR #1); merge = Done |
| 0.2 | `base`, `sft` and `opd` Dockerfiles on NGC PyTorch ARM64; flash-linear-attention; pin digests | 1.5 | TBD | In review (PR #5): images build, GB10 smoke passes in sft and opd via the queue launcher; open: real-Gemma logits check (16 GB) |
| 0.3 | Pydantic config models + YAML loading; resolved-config logging | 1 | TBD | In review (PR #3) |
| 0.4 | Hub and MLflow clients in `common`; lineage record; secrets env file | 1 | TBD | In review (PR #2); private HF repos exist |
| 0.5 | `ops.queue` FIFO runner + `ops.watchdog` (MemAvailable); user-level queue unit; Ollama as a Compose service (ADR-011) | 1.5 | TBD | In review (PR #4): Ollama via Compose, launcher, env allowlist, immediate kill on breach; open: OOM drill on hardware |
| 0.6 | CI: lint, type-check, unit tests on push | 0.5 | TBD | Done (CI green on all PRs) |
| 0.7 | Self-hosted MLflow 3 server: PostgreSQL backend, served artifacts, basic auth, Docker Compose (user-level), nightly backup via cron; pin version after GB10 smoke test | 1 | TBD | In review (PR #2): Compose stack on the GB10, smoke passed, PG 19 + MLflow 3.18 pinned, backup cron + restore tested |

### M1 Dataset pipeline
| # | Task | Est. | Owner | Status |
|---|---|---|---|---|
| 1.1 | Conversation schema + loaders: ABCD, Twitter, Ubuntu, xLAM, Bitext | 3 | TBD | Not started |
| 1.2 | Cleaning rules (handles, sign-offs, URLs, promo, min agent turns) | 1 | TBD | Not started |
| 1.3 | Presidio redaction with surrogates + custom recognizers + entity report | 1.5 | TBD | Not started |
| 1.4 | De-macro: template match + MinHash dedupe | 1 | TBD | Not started |
| 1.5 | Scorer via Ollama with a fixed rubric | 1 | TBD | Not started |
| 1.6 | Format SFT records, OPD prompts (`teacher_id`), eval items; split by conversation | 1.5 | TBD | Not started |
| 1.7 | Publish to Hub with tag + dataset card; MLflow dataset input; `cxv data approve` | 1 | TBD | Not started |

### M2 SFT
| # | Task | Est. | Owner | Status |
|---|---|---|---|---|
| 2.1 | `cxv train sft` with Unsloth: LoRA, packing, completion-only loss, non-thinking template | 2 | TBD | Not started |
| 2.2 | MLflow logging: loss, sample replies table, config, lineage | 0.5 | TBD | Not started |
| 2.3 | Memory profiling on the GB10; decide on gradient checkpointing | 0.5 | TBD | Not started |
| 2.4 | Qwen3.5-4B config and smoke run (backup track) | 1 | TBD | Not started |

### M3 OPD
| # | Task | Est. | Owner | Status |
|---|---|---|---|---|
| 3.0 | ms-swift spike on GB10 (`docs/runbooks/ms-swift-spike.md`); accept or reject ADR-012 | 1.5 | TBD | Not started |
| 3.1 | `cxv train opd` driving `swift rlhf --rlhf_type gkd` (OPSD, LoRA student starting from the voice LoRA) | 2 | TBD | Not started |
| 3.2 | Voice OPSD (`teacher_prompt`, dynamic self-teacher) and base-teacher anchoring (servers for 4B; open for 35B, ADR-012) | 2 | TBD | Contract done (ADR-012) |
| 3.3 | Per-token KL clip via ms-swift plugin only if the spike shows style-token spikes; length and KL metrics per step | 1 | TBD | Not started |
| 3.4 | Checkpoint L1 quick checks with early stop | 1 | TBD | Not started |
| 3.5 | Push candidate checkpoint; link SFT and OPD runs as child runs of one MLflow parent run | 0.5 | TBD | Not started |

### M4 Evaluation
| # | Task | Est. | Owner | Status |
|---|---|---|---|---|
| 4.1 | L1 checks (slop, length, markdown, PII canaries, tool-call validity, IFEval subset, claims-human) | 2.5 | TBD | Not started |
| 4.2 | L2 pairwise judge via Ollama, both orders, MLflow traces, bootstrap intervals | 2.5 | TBD | Not started |
| 4.3 | Calibration: label ~100 pairs, kappa, position-bias report | 1.5 | TBD | Not started |
| 4.4 | `cxv gate run` with `gates/thresholds.yaml`; baseline report for stock models | 1.5 | TBD | Not started |

### M5 Publishing and serving
| # | Task | Est. | Owner | Status |
|---|---|---|---|---|
| 5.1 | Merge LoRA to BF16; GGUF Q8_0 export; Modelfile template | 1.5 | TBD | Not started |
| 5.2 | Push to model repo with tag + model card (lineage, licenses, gate scores) | 1 | TBD | Not started |
| 5.3 | `cxv serve set-stage`: MLflow alias + `ollama create` + smoke test; rollback drill | 1.5 | TBD | Not started |

### M6 UAT and feedback
| # | Task | Est. | Owner | Status |
|---|---|---|---|---|
| 6.1 | FastAPI app with login: blind review and draft-edit modes | 3 | TBD | Not started |
| 6.2 | Feedback store + MLflow trace per decision (reviewer decisions as feedback) | 1 | TBD | Not started |
| 6.3 | `cxv feedback export` into a Hub dataset | 1 | TBD | Not started |

## 3. Testing strategy

| Level | What | When |
|---|---|---|
| Unit | Cleaning rules, redaction, de-macro, formatting, config validation, gate math | Every push (CI) |
| Contract | Each loader's output against the conversation schema; SFT/OPD/eval record schemas | Every push |
| Smoke | Full loop on a tiny model (e.g. a sub-1B Qwen) and 200 conversations on the GB10 | Before each milestone exit |
| Golden | Fixed eval set + seed: L1 numbers must be stable across reruns | Before gate changes |
| Drill | Rollback and OOM-watchdog drills | M0 and M5 |

## 4. Definition of done

- Code merged with tests; CI green; `ruff` and `mypy` clean.
- Command documented in the CLI help and in `docs/runbooks/`.
- Runs reproducible from config, dataset revision, container digest and seed.
- Outputs versioned on the Hub and linked in MLflow.

## 5. Implementation risks

| Risk | Mitigation |
|---|---|
| Unsloth or TRL support for Gemma 4 / Qwen3.5 on ARM64 lags | Pin known-good versions; keep the backup model track; smoke-test in M0 |
| OPD does not converge or inflates length | Start from the SFT voice model; track length per step; KL clipping; fall back to GKD trainer |
| Judge disagrees with humans | Calibrate in M4 before trusting L2; L3 keeps the final say |
| Public data too noisy (Twitter, Ubuntu) | Rely on ABCD as the main voice source; tighten cleaning rules |
| Year-end holidays shift dates | Dates in the Gantt are proposals; re-baseline at M0 exit |
