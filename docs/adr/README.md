# Architecture decision records
One file per decision: `NNN-short-title.md` (context, decision, consequences). ADR 001-008 are summarised in docs/architecture/architecture.md section 9; write them out as files in M0.

## Index

| ADR | Title | Status |
|---|---|---|
| 004 | W&B for runs, artifacts, aliases and Weave traces (summary in architecture section 9; no file) | Superseded by 009 |
| 009 | [Self-hosted MLflow 3 for runs, registry, traces and feedback](009-self-hosted-mlflow.md) | Accepted (supersedes 004) |
| 010 | [Strict typed configs with environment expansion and resolved-config logging](010-typed-configs.md) | Accepted |
| 011 | [Ollama as a user-level Compose service; queue-built GPU launcher](011-ollama-compose-and-gpu-launcher.md) | Accepted (supersedes the Ollama mechanism and label convention of 006) |
| 012 | [ms-swift for SFT and on-policy self-distillation](012-ms-swift-opsd.md) | Accepted (supersedes 002 and 008) |
