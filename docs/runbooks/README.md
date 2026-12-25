# Runbooks

| Runbook | Use it for |
|---|---|
| [gb10-notes.md](gb10-notes.md) | Verified facts about the GB10 (ARM64, sm_121, unified memory) and library versions |
| [mlflow.md](mlflow.md) | MLflow server: start, stop, backup, restore |
| [secrets-and-tracking.md](secrets-and-tracking.md) | `.env`, tokens and how runs reach MLflow |
| [queue-and-watchdog.md](queue-and-watchdog.md) | One-GPU queue, memory watchdog and GPU container launcher (ADR-011) |
| [train-run.md](train-run.md) | `cxv train run`: approved-data check, run keys, lineage, queue submit, `finish` and `generate` (task 2.1) |
| [sweep-selection.md](sweep-selection.md) | Picking winners of a hyperparameter sweep with `cxv eval select` (tasks 4.1, 4.2) |
| [gate-run.md](gate-run.md) | `cxv gate run`: evidence to produce, checks, exit codes (task 4.4) |
| [publish.md](publish.md) | `cxv publish`: merge the `candidate`, push `adapter/` + `merged/` + card as model tag `vK`; refusals and resume (task 5.1) |
| [serve.md](serve.md) | `cx-voice-serve` (`swift deploy`): start, stop, switch stage, roll back; the serving output filter (task 5.3) |
| [data-redaction.md](data-redaction.md) | Presidio redaction with Faker surrogates: setup, entities, known misses (task 1.3) |
| [data-loaders.md](data-loaders.md) | Source loaders (Jira, xLAM, Bitext, MultiDoc2Dial): usage, fetch layer, network tests |
| [grounded-retrieve.md](grounded-retrieve.md) | Retrieve stage of the grounded build: MultiDoc2Dial loader, BM25 and `oscar_rag` retrievers, caching, recall@k (task G.2) |
| [gate-l2.md](gate-l2.md) | `cxv eval l2`: gate L2 judge and the stock baseline report, spend guard, exit codes (task 4.2) |
| [eval-grounded.md](eval-grounded.md) | `cxv eval grounded`: plain vs grounded comparison report, hard limits, exit codes (task G.7) |
| [grounded-training.md](grounded-training.md) | Grounded SFT and OPSD configs: how to run, token lengths, memory, time estimates, train/serve gap (task G.6) |
| [drift-check.md](drift-check.md) | Tool and policy drift check: L1 tool-call validity on SFT vs every OPSD checkpoint (task 3.7) |
| [brand-swap-probe.md](brand-swap-probe.md) | Brand-swap and channel-move probe for the brand system prompts: prepare, plan, score, two gates (task 2.6) |
| [data-build.md](data-build.md) | `cxv data build` and `cxv data approve`: stages, publishing, the eval-vE rule, unscored builds (task 1.7) |
| [opsd-metrics-report.md](opsd-metrics-report.md) | Fill `reports/train/opsd-metrics.md` from an OPSD run: completion, probe KL, persona and drift (task 3.8) |
| [judge-calibration.md](judge-calibration.md) | `cxv eval calibrate-labels` and `cxv eval calibrate`: AI or human label file, run on stored verdicts, new judge calls, reading kappa and position bias (task 4.3) |
