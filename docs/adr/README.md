# Architecture decision records

One file per decision: `NNN-short-title.md` (context, decision, consequences). ADRs 001–007 are summaries in `docs/architecture/architecture.md` section 9 and have no file.

| ADR | Title | Status |
|---|---|---|
| 001 | SFT voice model, then on-policy distillation; no DPO (summary only) | Accepted |
| 003 | Hugging Face Hub for datasets and models (summary only) | Accepted |
| 004 | Weights & Biases for runs and traces (summary only) | Superseded by 009 |
| 006 | One-GPU FIFO queue + memory watchdog (summary only) | Superseded by 011 |
| 007 | Gate thresholds as reviewed config (summary only) | Accepted |
| 009 | [Self-hosted MLflow 3 for runs, registry, traces and feedback](009-self-hosted-mlflow.md) | Accepted |
| 010 | [Strict typed configs with environment expansion and resolved-config logging](010-typed-configs.md) | Accepted |
| 011 | [One-GPU queue, memory watchdog and GPU container launcher](011-gpu-queue-watchdog-launcher.md) | Accepted |
| 012 | [ms-swift for SFT and on-policy self-distillation](012-ms-swift-opsd.md) | Accepted |
| 013 | [ms-swift-native repository: keep only what ms-swift does not do](013-ms-swift-native-repo.md) | Accepted |
| 014 | [Agent self-introductions map to the persona name](014-agent-self-name.md) | Proposed |
| 015 | [Eval item provenance and one shared student system prompt](015-eval-provenance-student-prompt.md) | Accepted |
| 016 | [Claude Code CLI as a judge backend for the data scorer](016-claude-cli-judge.md) (amended: also the L2 gate) | Proposed |
| 017 | [Scoring budget, with voice sources sampled by whole conversation](017-scoring-budget-sample.md) | Accepted |
| 018 | [RAG-grounded voice training (provisional prompt layout)](018-rag-grounded-voice.md) | Accepted |
| 019 | [Batched judging for the claude_cli scorer](019-batched-judging.md) | Accepted |
| 020 | [Host-side serving output filter that reuses the L1 and brand-swap detectors](020-serving-output-filter.md) | Proposed |
| 021 | [Per-source keep share for voice training files (`mix.voice_keep`)](021-voice-source-share.md) | Accepted |
| 022 | [Gate L2 judge: candidate and baseline each vs gold, paired difference](022-gate-l2.md) | Proposed |
| 023 | [Practice replies written by Claude from OPSWAT's public documentation](023-ai-written-docs-replies.md) | Accepted |
