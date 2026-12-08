# ADR 010: Strict typed configs with environment expansion and resolved-config logging

| | |
|---|---|
| Status | Accepted. Training config models (`ModelConfig`, `SFTConfig`, `OPDConfig`, `LoraConfig`, `TeacherConfig`) removed by ADR-013: training configs are ms-swift YAML |
| Date | 2026-12-08 |
| Task | 0.3 (contract change to `src/cx_voice/common/config.py`) |
| Serves | NFR-1 (reproducible runs), NFR-2 (lineage), NFR-3 (safety), NFR-6 (secrets), FR-D1–D9, FR-E4 |
| Spec | [specification.md §3](../specs/specification.md#3-configuration) |

## Context

Architecture §7 says every config is validated by Pydantic and the full resolved config is logged with every run. Before 0.3, `common/config.py` typed only the model, SFT and OPD configs, and loosely: unknown keys were silently ignored (a typo such as `max_seq_length` fell back to the default), `thinking: true` was accepted although thinking must stay off, `prompt_mix` could sum to anything, and `trainer`, `loss_on` and teacher keys were free strings. `configs/data/*.yaml` and `configs/gates/thresholds.yaml` had no model at all, so the data pipeline and the gate would each parse raw dicts. There was no helper to produce the resolved config that runs must log; `common/tracking.py` (task 0.4) builds it inline from `config_hash(*values)`.

## Decision

1. **One strict base.** All config models inherit `ConfigModel` with `extra="forbid"`. Unknown keys are validation errors.
2. **Fixed values as `Literal`.** `loss_on`, `trainer`, teacher keys (`voice`/`base`, the same enum as `teacher_id` in spec 2.3), source `role`, `clean.strip`, `redact.engine`, `split.by`. New values require a `contract:` PR.
3. **Domain rules in the model**, with explicit messages: `thinking` must be false; mixes are non-negative and sum to 1 (tolerance 1e-6) and reference declared teachers; a source has exactly one of `url`/`hf_id`; split fractions leave a train split; numeric ranges on LoRA, OPD, de-macro and scoring fields.
4. **New models** `DataConfig` (with `SourceConfig`, `CleanConfig`, `RedactConfig`, `DemacroConfig`, `ScoreConfig`, `MixConfig`, `SplitConfig`) and `GateThresholds` (`L1Thresholds`, `L2Thresholds`). Every gate threshold is required. `pii_leaks_max` and `claims_human_max` must be 0, so the NFR-3 hard limits cannot be loosened by editing YAML; loosening them would need a code change and an ADR.
5. **Environment expansion at load time.** `load_yaml` expands `${NAME}` in all string values via `expand_env()`; an unset or empty variable is an error naming the file. Names that look like secrets (`TOKEN`, `KEY`, `SECRET`, `PASSWORD`) are refused, because the result is logged. Models accept the unexpanded template (`output_repo` may be `${HF_ORG}/cx-voice-data`) for code that loads with `expand=False`.
6. **Resolved-config logging.** `resolve_config(**named)` returns `{name: dump, ..., "config_hash": ...}`; `write_resolved(path, **named)` writes it as YAML or JSON. `config_hash(*configs)` is unchanged (same algorithm, same order semantics), and golden values are pinned in tests so existing hashes stay stable.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Keep `extra="ignore"` (Pydantic default) | Typos silently fall back to defaults and produce a run that differs from the reviewed config; this defeats NFR-1. |
| `Literal[False]` for `thinking` | Works, but the error ("Input should be False") does not say why; a validator gives a message pointing at the hard rule. |
| Enforce PII/claims-human = 0 only in gate code, not in the config model | The thresholds file would then advertise a tunable that the gate ignores, or a reviewer could loosen it by YAML. Failing at load makes the hard limit visible and impossible to misconfigure. |
| Hydra / OmegaConf for interpolation and composition | Heavier dependency, its own resolver syntax and merge semantics; we need only `${VAR}` and Pydantic validation. |
| Expand only `output_repo` in a field validator | Every new templated field would need its own validator, and model construction would read the environment implicitly; expanding once at the file boundary is simpler and testable with an explicit `env`. |
| Pydantic `BaseSettings` for configs | Mixes env and file sources implicitly and would let any env var override a reviewed value; settings belong to secrets/endpoints (`.env.example`), configs to reviewed YAML. |
| Hash names as well as values in `config_hash` | Would change every existing hash and the signature `tracking.py` already calls; names are recorded alongside in the resolved dict instead. |

## Consequences

| Workstream | Consequence |
|---|---|
| WS-0 Foundations | `common/tracking.py` (0.4) uses `resolve_config(**config)` (done in this change); the hash is unchanged, and the logged `resolved_config.yaml` gains a `config_hash` key. `common/lineage.py` keeps calling `config_hash(*configs)` unchanged. CLI commands should call `write_resolved(<run dir>/resolved_config.yaml, ...)` for every run. |
| WS-A Data | Load with `load_section(path, "data", DataConfig)`; `HF_ORG` must be set or loading fails. Use the typed fields (`sources[name].role`, `clean.strip`, `split.dev`) instead of raw dicts. Sources without `license` (currently `abcd`, `ubuntu`) must get their row-level license from the loader (FR-D9); consider adding it to the YAML. A new `clean.strip` target, redaction engine or source role needs a `contract:` PR. |
| WS-B Training | `teachers` and `prompt_mix` keys are typed `TeacherId`; a third teacher or a different trainer needs a contract PR. `prompt_mix` must sum to 1. Unknown keys in `sft.yaml`/`opd.yaml`/`models/*.yaml` now fail, so new hyperparameters must be added to the model first. |
| WS-C Evaluation | Load thresholds with `load_gates(path)`; all fields are required. `claims_human_max` and `pii_leaks_max` are pinned at 0 by validation. `l2.min_pairs` is the minimum pair count for a valid L2 report. |
| WS-D Publish | Model card lineage uses the same `config_hash`; no change. |
| WS-E UAT | No direct change. |
| WS-I Integration | Acceptance checks can assert a `resolved_config.*` with `config_hash` exists for each run (NFR-1, NFR-2). |
