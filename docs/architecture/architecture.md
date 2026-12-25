# CX Voice — Architecture Design

| | |
|---|---|
| Owner | AI Platform team, OPSWAT |
| Status | Draft for review (rewritten for ms-swift, ADR-012/013) |
| Last updated | 2026-12-08 |
| Related | [Product vision](../product/product-vision.md) · [PRD](../product/prd.md) · [Specification](../specs/specification.md) · [Implementation plan](../plans/implementation-plan.md) |

## 1. Overview

CX Voice is a five-step loop on one Dell Pro Max GB10. **ms-swift** does every model operation (train, merge, push, serve). The `cx_voice` package (CLI `cxv`) owns what ms-swift does not do: data, gates, lineage and operations.

| Step | Who does the work | Output |
|---|---|---|
| 1. Dataset | `cxv data build` (ours) | ms-swift JSONL at Hub tag `vN`, `approved` after review |
| 2. Fine-tune | `swift sft`, then `swift rlhf --rlhf_type gkd` (OPSD), launched by `cxv train run` | Voice LoRA, then a student LoRA checkpoint |
| 3. Gates | `cxv eval l2` (Claude judge), `cxv gate run` (ours) + `swift eval` (benchmarks) | Gate report; MLflow alias `candidate` |
| 4. Publish + serve | `swift export` (merge, push) via `cxv publish`; `swift deploy` (vLLM) via `cxv serve` | Hub tag `vK`; alias `uat`; OpenAI-compatible endpoint |
| 5. UAT + feedback | UAT app (ours) | Feedback traces → next dataset version |

The repo stores code and config only. Data and weights live on the Hugging Face Hub; runs, reports, aliases and traces live on a self-hosted MLflow 3 server on the GB10.

## 2. System context

```mermaid
flowchart LR
    subgraph GB10["Dell Pro Max GB10 · ARM64 · 1 GPU · 128 GB unified memory"]
        CLI["cxv CLI (host, uv)<br/>data · eval · gate · queue"]
        SW["swift image<br/>NGC vLLM + ms-swift"]
        SRV["cx-voice-serve<br/>swift deploy (vLLM)"]
        UAT["UAT app"]
        ML["MLflow server<br/>runs · registry · traces"]
    end
    SRC["Public datasets<br/>Jira, xLAM, Bitext, MultiDoc2Dial"]
    HUB["Hugging Face Hub<br/>private dataset + model repos"]
    CL["Claude API<br/>L2 judge, data scorer"]
    ENG["ML engineer"]
    REV["Reviewers"]

    SRC --> CLI
    CLI -->|queued GPU jobs| SW
    SW <-->|pull data, push adapters/merged| HUB
    CLI <-->|push dataset vN, tags| HUB
    SW -->|report_to mlflow| ML
    CLI -->|lineage, gates, aliases| ML
    CLI -->|judge calls| CL
    CLI -->|candidate replies| SRV
    UAT -->|drafts| SRV
    UAT -->|feedback traces| ML
    ENG --> CLI
    REV --> UAT
```

## 3. Components

```mermaid
flowchart TB
    subgraph ours["cx_voice (host)"]
        D["data<br/>load → clean → redact → demacro → sample → score → format → split → publish"]
        T["train.run<br/>lineage wrapper"]
        E["eval<br/>l1 · l2 · calibrate · gate"]
        P["publish / serve<br/>aliases, model card"]
        O["ops<br/>queue · watchdog · launcher"]
        C["common<br/>config · schemas · hub · tracking · lineage"]
    end
    subgraph swift["ms-swift (swift image)"]
        SFT["swift sft"]
        RL["swift rlhf --rlhf_type gkd (OPSD)"]
        EX["swift export"]
        DEP["swift deploy (vLLM)"]
        EV["swift eval"]
    end
    U["uat app (FastAPI)"]

    D -->|JSONL vN| T
    T -->|configs/swift/*.yaml| SFT --> RL
    RL -->|checkpoint| E
    E -->|benchmarks| EV
    E -->|pass| P
    P --> EX
    P --> DEP
    DEP --> U
    U -->|feedback export| D
    O -.runs GPU jobs.-> SFT & RL & EX & EV
    C -.-> D & T & E & P & U
```

| Package / tool | Responsibility | Main libraries |
|---|---|---|
| `common` | Typed configs (data, gates, serve), record schemas, Hub and MLflow clients, lineage | pydantic, huggingface_hub, mlflow |
| `data` | Loaders, cleaning, Presidio redaction, de-macro, scoring, ms-swift formatting, splits, publish | datasets, presidio |
| `train` | `cxv train run`: approved-data check, inject run keys into a swift YAML, MLflow parent run, queue submit; `privileged.py` builds `teacher_prompt` | (calls ms-swift in the image) |
| `eval` | L1 checks, L2 pairwise judge, calibration, gate decision | `claude -p`, mlflow |
| `publish` | `cxv publish` (swift export + Hub tag + model card), `cxv serve` (aliases + serve restart) | huggingface_hub, mlflow |
| `ops` | One-GPU FIFO queue, memory watchdog, `docker run` launcher | psutil, systemd (user) |
| `uat` | Blind review and draft editing; feedback as MLflow traces | FastAPI, openai client, mlflow |
| ms-swift | SFT, OPSD/GKD, export, deploy, benchmark eval | ms-swift (pinned commit), vLLM, transformers, peft |

## 4. Repository layout

```text
llmops-cx-voice/
├── pyproject.toml            # uv; extras: data, eval, dev (no training libs on the host)
├── Makefile                  # setup lint test | swift-image data sft opsd publish serve | serve-* mlflow-*
├── docker/                   # swift.Dockerfile (NGC vLLM + ms-swift@<commit>), swift-eval.Dockerfile
├── scripts/                  # check.sh (lint + types + tests); gb10/ (image build, smoke, drills)
├── plugins/                  # ms-swift --external_plugins hooks (OPSD metrics, GB10 fixes)
├── configs/
│   ├── swift/                # ms-swift argument files, one per stage x model (placeholders/, smoke/)
│   ├── data/                 # b2b-support.yaml, b2b-grounded.yaml
│   ├── train/opsd-metrics.yaml
│   ├── gates/thresholds.yaml # reviewed PR only
│   └── serve/                # serve.yaml (swift deploy settings), smoke.yaml
├── deploy/
│   ├── mlflow/               # MLflow + PostgreSQL (Compose, user-level)
│   ├── serve/                # cx-voice-serve (Compose, swift deploy)
│   └── systemd/              # cxv-queue user unit
├── resources/                # persona, prompts, rubrics, phrase lists, eval slices and holdouts
├── src/cx_voice/{common,data,train,eval,publish,ops}/ , cli.py
├── reports/                  # committed data, eval and training reports (no data or weights)
├── tests/                    # unit, contract (CPU); test_smoke_*.py (GB10, swift image)
└── docs/
```

The UAT app (M6) is not built yet.

## 5. Runtime on the GB10

- **Host vs image.** `cxv` runs on the host (uv venv, no GPU libraries). Every GPU step is `cxv queue submit --image swift -- swift <cmd> <config>`, run by the worker as a labelled, memory-capped `docker run` (ADR-011).
- **One GPU, one job.** Before a job, the worker stops `cx-voice-serve`. Afterwards it restarts the service only if an alias `uat` exists. The watchdog kills a job when `MemAvailable` falls below the floor (default 18 GB).
- **Unified memory.** CPU offload (for example ms-swift's PLE-table offload for Qwen4) does not free GPU memory on the GB10, so plan from real peaks. vLLM colocate rollouts use `vllm_gpu_memory_utilization` ≤ 0.5 and `sleep_level 1`.
- **Services.** MLflow (`deploy/mlflow`) and `cx-voice-serve` (`deploy/serve`) are user-level Compose projects; the queue is a `systemctl --user` unit. Nothing needs root.

## 6. Training recipe (ADR-012)

```mermaid
flowchart LR
    B["Base model<br/>Qwen3.5-4B / Qwen4-35B-A3B"] --> S["swift sft<br/>voice LoRA<br/>loss_scale: last_round"]
    S --> O["swift rlhf --rlhf_type gkd<br/>lmbda 1 · beta 1 (reverse KL)<br/>student LoRA starts from voice LoRA<br/>dynamic self-teacher reads teacher_prompt"]
    O --> A["anchor pass (if drift)<br/>fixed self-teacher = base via disable_adapter<br/>on tool/policy rows, or sft_alpha"]
    A --> C["candidate checkpoint"]
```

- **Why self-distillation.** OPD needs a teacher with the student's tokenizer. For Qwen4-35B-A3B no other open model is known to share it, and a second copy (~114 GB BF16) does not fit. The student reading privileged context (persona plus agent exemplars) is the teacher, with one copy of the weights.
- **Voice rows** carry `teacher_prompt`, which replaces the last user message for the teacher only. **Base rows** (tools, policy) carry none. In dynamic mode they give no signal, so drift is measured by L1 and a fixed-teacher anchor pass is run only if needed.
- **4B vs 35B.** Same configs, different model and memory settings. The 35B uses FP8 or 4-bit base weights with LoRA, and FSDP2 or Megatron per ms-swift's `examples/models/qwen4_moe/`.

## 7. Key flows

### 7.1 Dataset version

```mermaid
sequenceDiagram
    actor Eng as Engineer
    participant P as cxv data build
    participant J as Claude (scorer)
    participant H as HF Hub
    participant W as MLflow
    Eng->>P: cxv data build --config configs/data/b2b-support.yaml
    P->>P: load → clean → redact → de-macro → sample (score.max_turns, ADR-017)
    P->>J: score agent turns
    J-->>P: scores
    P->>P: format (sft, opsd-voice, opsd-base, eval) → split
    P->>H: push JSONL, tag vN, dataset card
    P->>W: log dataset input (repo, vN)
    Eng->>W: review sample report
    Eng->>P: cxv data approve vN
```

### 7.2 Training

```mermaid
sequenceDiagram
    actor Eng as Engineer
    participant T as cxv train run
    participant Q as cxv queue worker
    participant S as swift (image)
    participant H as HF Hub
    participant W as MLflow
    Eng->>T: cxv train run configs/swift/sft-qwen35-4b.yaml --data v3
    T->>W: check vN approved; open parent run; log resolved YAML + config_hash
    T->>Q: submit swift sft <resolved.yaml>
    Q->>Q: stop cx-voice-serve; start watchdog
    Q->>S: docker run cx-voice-swift swift sft ...
    S->>H: pull data vN
    S->>W: report_to mlflow (child run)
    S-->>T: voice LoRA in output_dir
    T->>H: push adapter (revision recorded)
    Eng->>T: cxv train run configs/swift/opsd-qwen35-4b.yaml --data v3 --adapter <voice ref>
    T->>Q: submit swift rlhf --rlhf_type gkd ...
    S-->>T: student checkpoint
    T->>H: push checkpoint; tag run candidate-ready
```

### 7.3 Gates, publishing and UAT

```mermaid
sequenceDiagram
    actor Eng as Engineer
    participant G as cxv gate run
    participant J as Claude (judge)
    participant W as MLflow
    participant P as cxv publish
    participant S as cxv serve
    participant D as cx-voice-serve (vLLM)
    participant U as UAT app
    actor R as Reviewer
    Eng->>G: cxv gate run --candidate <checkpoint>
    G->>G: L1 checks (replies from swift infer)
    G->>J: L2 pairs, both orders
    G->>W: gate report + traces
    alt pass
        G->>W: register version, alias candidate
        Eng->>P: cxv publish
        P->>P: swift export --merge_lora --push_to_hub; Hub tag vK; model card
        Eng->>S: cxv serve set-stage uat vK
        S->>W: alias uat → vK
        S->>D: restart with merged weights @ vK; smoke test
    else fail
        G->>W: failure report
    end
    R->>U: review / edit drafts
    U->>D: generate
    U->>W: trace + feedback per decision
```

## 8. Naming, lineage and security

| Thing | Name |
|---|---|
| Dataset repo / version | `<hf-org>/cx-voice-data` / tag `vN` (eval sets `eval-vE`, `eval-grounded-vE`; spec §2.4) |
| Model repo / version | `<hf-org>/cx-voice-<base>` (for example `cx-voice-qwen35-4b`) / tag `vK` |
| MLflow experiment / registered model | `cx-voice` / `cx-voice-<base>` |
| Aliases | `candidate`, `uat`, `champion` |
| Serve | `cx-voice-serve`, OpenAI-compatible on `127.0.0.1:8000`, served model name `cx-voice-<stage>` |

The lineage record goes in every model card and MLflow run: dataset repo and revision, base model and revision, ms-swift commit, image digest, resolved swift YAML and `config_hash`, seed, parent run IDs, gate report ID.

Security: private HF repos. Tokens (`HF_TOKEN`, MLflow, `ANTHROPIC_API_KEY`) live in the gitignored `.env` (mode 600). MLflow and the serve endpoint bind to 127.0.0.1; the UAT app sits behind login. Redaction runs on public data too. PII canaries are planted and searched for in outputs. Open: whether real CX data may go to the HF Hub or the Claude API.

## 9. Architecture decisions

| ADR | Decision | Status |
|---|---|---|
| 001 | SFT voice model, then on-policy distillation; no DPO | Accepted |
| 003 | Hugging Face Hub for datasets and models | Accepted |
| 004 | Weights & Biases for runs and traces | Superseded by 009 |
| 006 | One-GPU FIFO queue + memory watchdog | Superseded by 011 |
| 007 | Gate thresholds as reviewed config | Accepted |
| [009](../adr/009-self-hosted-mlflow.md) | Self-hosted MLflow 3 for runs, registry, traces, feedback | Accepted |
| [010](../adr/010-typed-configs.md) | Strict typed configs, `${VAR}` expansion, resolved-config logging | Accepted |
| [011](../adr/011-gpu-queue-watchdog-launcher.md) | One-GPU queue, memory watchdog, GPU container launcher | Accepted |
| [012](../adr/012-ms-swift-opsd.md) | ms-swift for SFT and OPSD; Qwen4-35B-A3B self-teacher | Accepted |
| [013](../adr/013-ms-swift-native-repo.md) | ms-swift-native repo: keep data, gates, lineage, ops, UAT only | Accepted |
| [014](../adr/014-agent-self-name.md) | Agent self-introductions map to the persona name, not a human name | Proposed |
| [015](../adr/015-eval-provenance-student-prompt.md) | Eval item provenance and one shared student system prompt | Accepted |
| [016](../adr/016-claude-cli-judge.md) | Claude Code CLI as the judge backend of the data scorer and the L2 gate | Proposed |
| [017](../adr/017-scoring-budget-sample.md) | Scoring budget: whole voice sources first, sampled sources by weight, whole conversations | Accepted |
| [018](../adr/018-rag-grounded-voice.md) | RAG-grounded voice training (provisional prompt layout) | Accepted |
| [019](../adr/019-batched-judging.md) | Batched judging for the claude_cli scorer | Accepted |
| [020](../adr/020-serving-output-filter.md) | Host-side serving output filter (after `render_links`) reusing the L1 `secret_ask` and brand-swap detectors | Proposed |
| [021](../adr/021-voice-source-share.md) | Per-source keep share for voice training files (`mix.voice_keep`) | Accepted |
| [022](../adr/022-gate-l2.md) | Gate L2 judge: candidate and baseline each vs gold, paired difference | Proposed |
