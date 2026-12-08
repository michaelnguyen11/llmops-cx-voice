# CX Voice — Architecture Design

| | |
|---|---|
| Owner | AI Platform team, OPSWAT |
| Status | Draft for review |
| Last updated | 2026-12-08 |
| Related | [Product vision](../product/product-vision.md) · [PRD](../product/prd.md) · [Specification](../specs/specification.md) · [Implementation plan](../plans/implementation-plan.md) |

## 1. Overview

CX Voice is one Python package (`cx_voice`, CLI `cxv`) that runs a five-step loop as queued jobs on one Dell Pro Max GB10:

1. **Dataset pipeline** — public (later real) conversations → cleaned, redacted, versioned dataset on the Hugging Face Hub.
2. **Fine-tuning** — Unsloth SFT trains a voice LoRA; TRL on-policy distillation trains the student.
3. **Evaluation gates** — L1 automated checks, L2 calibrated LLM judge, L3 blind human review.
4. **Publishing and serving** — merged weights and GGUF on the Hub; MLflow aliases mark stages; Ollama serves the `uat` model.
5. **UAT and feedback** — reviewers rate and edit drafts; feedback flows into the next dataset version.

The repo stores code and config only. Data and weights live on the Hugging Face Hub; runs, gate reports, aliases and traces live on a self-hosted MLflow 3 server on the GB10 (Docker Compose, `deploy/mlflow/`).

## 2. System context

```mermaid
flowchart LR
    subgraph GB10["Dell Pro Max GB10 · 1 GPU · 128 GB unified memory"]
        CLI["cxv CLI + job queue"]
        OLL["Ollama"]
        UAT["UAT app"]
        WB["MLflow server<br/>runs · registry · traces"]
    end
    SRC["Public datasets<br/>(ABCD, Twitter, Ubuntu, xLAM, Bitext)"]
    HUB["Hugging Face Hub<br/>private dataset + model repos"]
    ENG["ML engineer"]
    REV["Reviewers"]

    SRC -->|load| CLI
    CLI <-->|push / pull versions| HUB
    CLI -->|log runs, gates, aliases| WB
    CLI -->|create model, judge calls| OLL
    UAT -->|drafts| OLL
    UAT -->|traces| WB
    ENG --> CLI
    REV --> UAT
```

## 3. Component architecture

```mermaid
flowchart TB
    subgraph data["cx_voice.data"]
        L[loaders] --> C[clean] --> R[redact] --> D[demacro] --> S[score] --> F[format] --> SP[split] --> PB[publish]
    end
    subgraph train["cx_voice.train"]
        SFT["sft (Unsloth)"] --> OPD["opd (TRL + PEFT)"]
    end
    subgraph eval["cx_voice.eval"]
        L1[l1 checks] --> L2[l2 judge] --> G[gate]
        CAL[calibrate] -.-> L2
    end
    subgraph publish["cx_voice.publish"]
        M[merge] --> GG[gguf] --> O[ollama]
    end
    subgraph ops["cx_voice.ops"]
        Q[queue]
        W[watchdog]
    end
    common["cx_voice.common<br/>config · hub · tracking · lineage"]
    uat["uat app (FastAPI)"]

    PB --> SFT
    OPD --> L1
    G --> M
    O --> uat
    uat -->|feedback export| L
    common -.-> data & train & eval & publish & uat
    Q -.runs.-> data & train & eval & publish
```

| Package | Responsibility | Main libraries |
|---|---|---|
| `common` | Pydantic config models, Hub client, MLflow client, lineage records, logging | pydantic, huggingface_hub, mlflow |
| `data` | Loaders, cleaning, redaction, de-macro, scoring, formatting, splitting, publishing | datasets, presidio, datasketch |
| `train` | SFT voice LoRA; OPD student with two teachers | unsloth (SFT), trl + peft (OPD) |
| `eval` | L1 checks, L2 pairwise judge, judge calibration, gate decision | mlflow, ollama client |
| `publish` | LoRA merge, GGUF export, Modelfile render, Ollama create, smoke test | unsloth / llama.cpp convert, ollama |
| `ops` | One-GPU FIFO queue, memory watchdog | psutil, systemd |
| `uat` | Blind review and draft editing, feedback capture | FastAPI, mlflow |

## 4. Repository layout

```text
llmops-cx-voice/
├── pyproject.toml              # uv; extras: data, sft, opd, eval, uat
├── Makefile                    # make data | sft | opd | gate | publish | serve | uat
├── docker/
│   ├── base.Dockerfile         # NGC PyTorch ARM64 + flash-linear-attention
│   ├── sft.Dockerfile          # base + Unsloth
│   └── opd.Dockerfile          # base + TRL + PEFT (no Unsloth)
├── configs/
│   ├── data/phase-minus-1.yaml
│   ├── models/gemma4-e4b.yaml, qwen35-4b.yaml
│   ├── train/sft.yaml, opd.yaml
│   ├── gates/thresholds.yaml   # changed only by reviewed PR
│   └── serve/Modelfile.j2
├── resources/                  # slop phrases, judge rubric, persona prompt, PII canaries
├── src/cx_voice/
│   ├── cli.py                  # `cxv` (Typer)
│   ├── common/  data/  train/  eval/  publish/  ops/
├── uat/                        # FastAPI app + static UI
├── tests/                      # unit, contract, smoke (tiny model)
└── docs/                       # product, architecture, specs, plans, adr, runbooks
```

## 5. Runtime on the GB10

- **One GPU, one job.** `cxv queue` runs jobs FIFO. Before a GPU job starts, the queue stops Ollama; after the job, it restarts Ollama only if a `uat` model exists.
- **Two containers.** SFT runs in the Unsloth image; OPD runs in a TRL-only image, because importing Unsloth patches TRL classes. Both are pinned by digest.
- **Memory safety.** The watchdog reads `MemAvailable` and kills the job below the floor (default 18 GB). Each job also caps PyTorch with `set_per_process_memory_fraction`.
- **Synchronous OPD.** The GB10 has one GPU, so OPD uses TRL's synchronous `DistillationTrainer`, which loads the teacher in the same process.
- **Services.** Ollama runs as a user-level Docker Compose service (`deploy/ollama/compose.yaml`, `restart: unless-stopped`); the queue runs as a `systemctl --user` unit with `KillMode=mixed`. Nothing needs root or /etc.

## 6. Key flows

### 6.1 Dataset version

```mermaid
sequenceDiagram
    actor Eng as Engineer
    participant Q as Job queue
    participant P as cxv data
    participant O as Ollama (scorer)
    participant H as HF Hub
    participant W as MLflow
    Eng->>Q: cxv data build --config data/phase-minus-1.yaml
    Q->>P: run
    P->>P: load → clean → redact → de-macro
    P->>O: score agent turns
    O-->>P: scores
    P->>P: format → split
    P->>H: push dataset, tag vN, dataset card
    P->>W: log dataset input (Hub repo, tag vN)
    Eng->>W: review sample report
    Eng->>H: tag vN approved (cxv data approve vN)
```

### 6.2 Training run

```mermaid
sequenceDiagram
    actor Eng as Engineer
    participant Q as Job queue
    participant S as cxv train sft (Unsloth)
    participant D as cxv train opd (TRL)
    participant H as HF Hub
    participant W as MLflow
    Eng->>Q: cxv train sft + opd --model gemma4-e4b --data vN
    Q->>S: run (Ollama stopped)
    S->>H: pull dataset vN (must be approved)
    S->>S: train voice LoRA
    S->>H: push voice LoRA
    S->>W: log child run (SFT), metrics, samples
    Q->>D: run
    D->>H: pull base, voice LoRA, OPD prompts
    loop each OPD step
        D->>D: student samples replies
        D->>D: voice or base teacher scores tokens (by teacher_id)
        D->>D: reverse-KL update of student LoRA
        D->>D: L1 quick checks on checkpoints
    end
    D->>H: push student LoRA as candidate checkpoint
    D->>W: log child run (OPD) under the parent run
```

### 6.3 Gates, publishing and UAT

```mermaid
sequenceDiagram
    actor Eng as Engineer
    participant G as cxv gate
    participant O as Ollama
    participant H as HF Hub
    participant W as MLflow
    participant P as cxv publish
    participant S as cxv serve
    participant U as UAT app
    actor R as Reviewer
    Eng->>G: cxv gate run --candidate <run>
    G->>G: L1 checks
    G->>O: L2 judge pairs (both orders)
    G->>W: gate report + MLflow traces
    alt pass
        G->>W: register version (Hub repo + commit SHA), alias candidate
        Eng->>P: cxv publish (requires alias candidate)
        P->>H: merge, push merged + GGUF + Modelfile, tag vK
        P->>W: tag registered version hub_tag=vK
        Eng->>S: cxv serve set-stage uat vK after review
        S->>W: resolve vK to version, MLflow alias uat
        S->>O: ollama create cx-voice:uat
        U->>O: smoke test
    else fail
        G->>W: failure report, back to training
    end
    R->>U: review / edit drafts
    U->>W: MLflow trace per decision (feedback)
    U->>H: monthly feedback export → next dataset version
```

## 7. Configuration, naming and lineage

- **Configs** are YAML files validated by Pydantic models in `cx_voice.common.config`. A run's full resolved config is logged to MLflow and stored with every output.
- **Versions** are Hub git tags (`vN` for datasets, `vK` for models). MLflow dataset inputs and registry versions reference those revisions; MLflow aliases (`candidate`, `uat`, `champion`) mark stages, and `approved` is an MLflow tag on the dataset-build run plus the Hub tag.
- **Lineage record** (written to every model card and MLflow run): dataset repo and revision, base model and revision, config hash, container digest, seed, parent run IDs, gate report ID.

| Thing | Name |
|---|---|
| Dataset repo | `<hf-org>/cx-voice-data` |
| Model repo | `<hf-org>/cx-voice-<base>` e.g. `cx-voice-gemma4-e4b` |
| MLflow experiment | `cx-voice` |
| MLflow registered model | `cx-voice-<base>`, one per track; versions point at Hub `vK` |
| Ollama model | `cx-voice:<stage>` e.g. `cx-voice:uat` |

## 8. Security and privacy

- HF repos are private; HF tokens and MLflow credentials sit in the gitignored repo `.env` (chmod 600) on the GB10. The MLflow server is self-hosted on the GB10 as a user-level Docker Compose stack (MLflow + PostgreSQL, memory-limited, no GPU) behind basic auth, published on 127.0.0.1 only (ADR-009).
- Redaction runs on public data too, so the same path is proven before real data.
- PII canaries are planted in training data and searched for in outputs (L1).
- The UAT app is on the office network, behind login.
- Model cards record dataset licenses; models trained on non-commercial data are internal-only.
- Open question: whether real CX data may go to HF Hub, or must stay on the GB10.

## 9. Architecture decisions

| ADR | Decision | Why |
|---|---|---|
| 001 | SFT voice teacher, then on-policy distillation; no DPO | Dense, on-policy signal; protects capability; proven for human-like chat |
| 002 | Unsloth for SFT and GGUF; TRL + PEFT for OPD; separate containers | Best speed on the GB10 for SFT; TRL holds the tested OPD trainer; Unsloth patches TRL |
| 003 | Hugging Face Hub for datasets and models | Versioned by git tags, private repos, no server to run |
| 004 | Superseded by ADR-009 | Superseded by ADR-009 |
| 005 | Ollama for local serving of GGUF | Simple, one model per stage, also hosts the judge |
| 006 | One-GPU FIFO queue + memory watchdog | Out-of-memory hangs the whole GB10 |
| 007 | Gate thresholds as reviewed config | Gates are code; no manual promotion |
| 008 | Synchronous `DistillationTrainer` | Async trainers expect separate GPUs |
| 009 | Self-hosted MLflow 3 for runs, registry, aliases and traces | Own hardware; one tool for runs, registry, traces and human feedback |
| 010 | Strict typed configs (`extra="forbid"`, `Literal` values), `${VAR}` expansion at load, resolved config + `config_hash` logged per run | Typos and unsafe values fail before a run; reproducible lineage ([ADR 010](../adr/010-typed-configs.md)) |
| 011 | Ollama as user-level Compose service; queue builds the GPU `docker run` (label, user, memory cap, env allowlist, image digest) | No sudo/polkit; killed jobs cannot leave containers or leak secrets (updates 006) |
| 012 | ms-swift for SFT and OPSD (supersedes 002 and 008) | Self-teacher with privileged prompt, one weight copy, fits the Qwen4-35B-A3B target; see `docs/adr/012-ms-swift-opsd.md` |
