# CX Voice — Product Requirements Document

| | |
|---|---|
| Owner | AI Platform team, OPSWAT |
| Status | Draft for review |
| Last updated | 2026-12-08 |
| Related | [Product vision](product-vision.md) · [Architecture](../architecture/architecture.md) · [Specification](../specs/specification.md) · [Implementation plan](../plans/implementation-plan.md) |

## 1. Summary

CX Voice is an LLMOps pipeline on one Dell Pro Max GB10 that fine-tunes a 4B open-weight model to reply like a skilled human CX agent. It covers the dataset pipeline, fine-tuning (SFT then on-policy distillation), evaluation gates, model publishing with local Ollama serving, and a UAT app whose feedback feeds the next dataset version. The first release (Phase −1) proves the whole loop on public datasets before any real CX data is used.

## 2. Goals and non-goals

**Goals**

- G1. Produce a model whose replies are judged human-like more often than the stock model, with no loss in correctness, policy compliance or tool calling.
- G2. Make every step repeatable: one command, one config, one versioned output.
- G3. Trace every model to its dataset revision, config, container and gate results.
- G4. Let CX reviewers test any gated model and feed their edits back into training.
- G5. Swap public data for real CX data by adding one loader, with no other change.

**Non-goals**

- Serving models to customers in production.
- The decision model.
- Full fine-tuning or training models larger than 4B in Phase −1.

## 3. Users and use cases

| Persona | Use case |
|---|---|
| ML engineer (AI Platform) | Build a dataset version, run SFT and OPD, read results in MLflow, promote a model |
| Reviewer (AI Platform, later CX agents) | Compare model and human replies blind; edit drafts; flag problems |
| Tech lead | Approve gate thresholds, approve the `uat` and `champion` aliases, roll back |
| CX lead | Read gate and UAT reports; sign off a champion |

## 4. Success metrics

| Metric | Definition | Target for Phase −1 | Target for the 4B champion |
|---|---|---|---|
| Human-likeness win rate | Share of blind pairs where the L2 judge picks the model reply as the human one, both orders | Measured and above the stock-model baseline | Beats champion with a 95% interval excluding zero |
| Slop-phrase rate | Banned phrases per 100 replies | Below baseline | Below champion |
| Correctness and policy | L2 rubric scores on held-out cases | No drop vs stock model | No drop vs champion |
| Tool-call validity | Valid schema and arguments on xLAM held-out | No drop vs stock model | No drop vs stock model |
| L3 preference | Reviewers prefer or tie model vs champion | Process runs end to end | Pass |
| PII leakage | Canary strings or real PII in outputs | 0 | 0 |
| Pipeline lead time | Dataset version to served UAT model | Under 1 day for 4B | Under 1 day |

## 5. Functional requirements

Priority: **M** = must for Phase −1, **S** = should, **C** = could.

### Data
| ID | Requirement | Priority |
|---|---|---|
| FR-D1 | Load ABCD, Customer Support on Twitter, Ubuntu Dialogue, xLAM and Bitext into one shared conversation schema | M |
| FR-D2 | Clean sources: strip handles, sign-offs, URLs and promo posts; drop conversations with fewer than 2 agent turns | M |
| FR-D3 | Redact PII with realistic surrogates and write an entity report | M |
| FR-D4 | Drop or tag templated replies and near-duplicates | M |
| FR-D5 | Score agent turns with a local judge and drop low scores as training targets | S |
| FR-D6 | Build SFT records, OPD prompts tagged with `teacher_id`, and eval items | M |
| FR-D7 | Split by conversation into train, dev and a frozen eval set | M |
| FR-D8 | Publish a dataset version to a private HF Hub repo with a tag and a dataset card; log it to MLflow as an input (Hub repo and tag) | M |
| FR-D9 | Keep source and license on every row | M |

### Training
| ID | Requirement | Priority |
|---|---|---|
| FR-T1 | Train a voice LoRA with Unsloth SFT from a config, logging to MLflow | M |
| FR-T2 | Train a student LoRA with TRL on-policy distillation from two teachers routed by `teacher_id` | M |
| FR-T3 | Refuse to train on a dataset version without the `approved` tag | M |
| FR-T4 | Run L1 checks on each checkpoint and stop runs that fail hard limits | S |
| FR-T5 | Support Gemma 4 E4B and Qwen3.5-4B through config only | M |

### Evaluation
| ID | Requirement | Priority |
|---|---|---|
| FR-E1 | L1 automated checks: slop rate, length, markdown rate, PII canaries, tool-call validity, IFEval regression | M |
| FR-E2 | L2 pairwise judge via Ollama, both orders, logged to MLflow traces | M |
| FR-E3 | Judge calibration against human labels: kappa and position-bias report | S |
| FR-E4 | Gate command compares candidate with champion and sets the `candidate` alias only on pass | M |
| FR-E5 | Thresholds live in a config file changed only by reviewed pull request | M |

### Publishing and serving
| ID | Requirement | Priority |
|---|---|---|
| FR-P1 | Merge LoRA into BF16 and push to a private HF model repo under a version tag | M |
| FR-P2 | Export GGUF (Q8_0) and a `Modelfile`; push both to the same tag | M |
| FR-P3 | Create the Ollama model for the version that holds the `uat` alias, and smoke-test it | M |
| FR-P4 | Roll back by moving the alias and re-creating the Ollama model | M |

### UAT and feedback
| ID | Requirement | Priority |
|---|---|---|
| FR-U1 | Blind review mode: real vs model reply, random order | M |
| FR-U2 | Draft mode: reviewer sends, edits or rejects a model draft | S |
| FR-U3 | Store every decision with a trace ID and log it to MLflow traces | M |
| FR-U4 | Export reviewed feedback into the next dataset version | S |

### Operations
| ID | Requirement | Priority |
|---|---|---|
| FR-O1 | One-GPU job queue: training, judging and Ollama never overlap | M |
| FR-O2 | Memory watchdog kills a job before free memory drops below the safe floor | M |
| FR-O3 | Pinned containers for SFT (with Unsloth) and OPD (without Unsloth) | M |

## 6. Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-1 Reproducibility | A run is reproducible from config, dataset revision, container digest and seed |
| NFR-2 Lineage | Every model version links to its dataset revision, run, config and gate report |
| NFR-3 Safety | Zero PII leaks at L1; outputs never claim to be human |
| NFR-4 Stability | No out-of-memory hang of the GB10 during any job |
| NFR-5 Performance | A 4B SFT + OPD cycle finishes within one working day on the GB10 |
| NFR-6 Security | HF repos private; tokens in a local secret store; UAT app behind login on the office network |
| NFR-7 Licensing | Models trained on non-commercial data are marked internal-only in their model card |

## 7. Release plan

| Release | Scope | Exit criteria |
|---|---|---|
| R0 Phase −1 | Full loop on public data, one model track | All "M" requirements; acceptance criteria in the specification |
| R1 Phase 0–3 | Real CX data, both model tracks, L3 with CX agents | A 4B champion passes all gates and CX sign-off |
| R2 Scale-up | 27–35B models on the same loop | GB10 memory check, then the same gates |

## 8. Assumptions and dependencies

- Hugging Face Hub organisation with private repos, and a self-hosted MLflow server on the GB10, are available.
- Ollama runs on the GB10 and the office network can reach the UAT app.
- Unsloth and TRL support the chosen base models on ARM64 / sm_121.

## 9. Open questions

- [ ] Whether real CX data may go to private HF Hub repos and MLflow traces, or must stay on the GB10.
- [ ] Languages in real CX chats (English only, or also Vietnamese, Japanese and others).
- [ ] Whether real transcripts record knowledge-base and CRM lookups.
- [ ] Who from CX joins L3 review, and for how many hours a month.
