# Architecture decision records

One file per decision: `NNN-short-title.md` (context, decision, consequences). ADRs 001–008 are summarised in `docs/architecture/architecture.md` section 9 and have no file.

| ADR | Title | Status |
|---|---|---|
| 001 | SFT voice model, then on-policy distillation; no DPO (summary only) | Accepted |
| 002 | Unsloth SFT + TRL OPD, separate containers (summary only) | Superseded by 012 |
| 003 | Hugging Face Hub for datasets and models (summary only) | Accepted |
| 004 | W&B (summary only) | Superseded by 009 |
| 005 | Ollama for local serving (summary only) | Superseded by 013 |
| 006 | One-GPU FIFO queue + memory watchdog (summary only) | Accepted (updated by 011, 013) |
| 007 | Gate thresholds as reviewed config (summary only) | Accepted |
| 008 | Synchronous TRL `DistillationTrainer` (summary only) | Superseded by 012 |
| 009 | [Self-hosted MLflow 3 for runs, registry, traces and feedback](009-self-hosted-mlflow.md) | Accepted |
| 010 | [Strict typed configs with environment expansion and resolved-config logging](010-typed-configs.md) | Accepted (training config models removed by 013) |
| 011 | [User-level Compose services; queue-built GPU launcher](011-ollama-compose-and-gpu-launcher.md) | Accepted (Ollama parts superseded by 013) |
| 012 | [ms-swift for SFT and on-policy self-distillation](012-ms-swift-opsd.md) | Accepted |
| 013 | [ms-swift-native repository: keep only what ms-swift does not do](013-ms-swift-native-repo.md) | Accepted |
