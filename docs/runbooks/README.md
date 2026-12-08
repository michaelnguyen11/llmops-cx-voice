# Runbooks

| Runbook | Use it for |
|---|---|
| [ms-swift-spike.md](ms-swift-spike.md) | First ms-swift install and runs on the GB10 (Qwen3.5-4B, then the Qwen4-35B-A3B check) |
| [gb10-notes.md](gb10-notes.md) | Verified facts about the GB10 (ARM64, sm_121, unified memory) and library versions |
| [mlflow.md](mlflow.md) | MLflow server: start, stop, backup, restore |
| [secrets-and-tracking.md](secrets-and-tracking.md) | `.env`, tokens and how runs reach MLflow |
| [queue-and-watchdog.md](queue-and-watchdog.md) | One-GPU queue and memory watchdog (to be rewritten in R.9: `cx-voice-serve` replaces Ollama) |
| serve.md (R.9) | `cx-voice-serve` (`swift deploy`): start, switch stage, roll back |
