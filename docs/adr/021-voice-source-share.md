# ADR-021: Per-source keep share for voice training files (`mix.voice_keep`)

- **Status:** Accepted (2026-12-21). Contract change; owner approval 2026-12-21 ("Yes, approve the voice_keep change"). Proposed 2026-12-19. Adopted for promotion, owner 2026-12-22 ("let promote"): the Twitter keep 0.47 recipe is the voice mix going forward, pending an approvable build (non-partial, with a final grounded eval or none).
- **Date:** 2026-12-19
- **Partly superseded (2026-12-23):** the Twitter source and its configs were removed (they do not fit B2B technical support), so the Twitter keep 0.47 recipe no longer applies; `mix.voice_keep` itself stays.
- **Serves:** task 1.6 (the G2-raw lever); FR-D6, FR-D7. Builds on ADR-017 (scoring budget and sample).

## Context

R7 (seed 42) and R7-s43 fail the brand-swap G2-raw guard: raw serving channel moves of 2.2% and 2.3%, against 1.7% for the champion R3b.

- All 33 probe items that move are in the Twitter "DM us" register.
- None of the 3,617 Twitter `sft/train` targets carries a move that `channel_move` detects, so a target drop cannot remove the habit.
- The orchestrator chose to roughly halve Twitter's share of the voice training files.

Until now the build had no way to down-sample a source after scoring:

- `sources.<name>.weight` only splits the scoring budget (ADR-017), so lowering it changes which conversations are scored, not the final share. It would also pull unscored Ubuntu turns into a `--stored-only` build.
- `mix.opd_prompts` only splits voice from base.
- Publishing happens only through `cxv data build`, so a share chosen by a script could not be published with lineage.

## Decision

1. `DataConfig.mix.voice_keep: {<voice source>: keep}` with `keep` in `(0, 1]`. Names that are not voice-role sources are refused. When empty it is left out of the config dump, so existing `config_hash` values do not change.
2. The format stage applies it last, after the mix samples and the secret-ask, B2B-style and contact-target drops, and only to `sft/train` and `opsd/voice`:
   - It keeps or drops whole conversations, by row id up to the last `#`.
   - It stratifies by the conversation's mean SFT score in tenths.
   - It orders each stratum by `sha256("<split.seed>:voice_keep:<conversation>")` and keeps the first `round(keep * n)`. The result is deterministic, does not depend on input order, and nests: a higher keep keeps a superset of a lower one.
3. These files are untouched: `sft/test`, eval, `sft/base` (its count is set before every drop, as for the other drops) and `opsd/base`. The grounded build does not read the setting.
4. The manifest records:
   - `mix.voice_keep`: keep, conversations and rows before and after, strata;
   - `mix.voice_keep_mix`: rows and share per source of `sft/train` + `sft/base` and of `opsd/voice`, before and after.

   The card shows both. Since the adoption (2026-12-22) it no longer marks such a dataset as an experiment: approval is the `vN-approved` tag, as for any version.
5. First use: `configs/data/grounded-pilot-tw50.yaml` (Twitter 0.47), dataset Hub tag v3k (called v3k-tw50 during the preview; experiment, trained with `--allow-unapproved-dataset`). Adopted, owner 2026-12-22, pending approvable build: the promoted version is v3l (v4 stays reserved for the full build). v3k itself is partial and stays experiment-only.

## Alternatives

- **Drop Twitter targets with channel moves.** Not possible: zero are detectable.
- **Lower the Twitter scoring weight.** This changes the scored sample, not the final share, and needs new judge calls for the freed budget.
- **Derive the files with a script and upload them through the HF API.** This bypasses the build's lineage, card and manifest checks.

## Consequences

Halving Twitter shifts more than Twitter's share. In the tw50 preview (published as Hub tag v3k), against the same build without `voice_keep` (its voice files are byte-identical to v3j):

| | without `voice_keep` (v3j) | tw50 (Hub tag v3k) |
|---|---|---|
| ABCD share of SFT | 72.4% | 76.8% |
| xLAM share of SFT | 11.53% | 12.24% |
| `opsd/voice` share of OPSD rows | 0.692 | 0.670 |
| SFT rows | baseline | 5.8% fewer |

ABCD carries the B2C identity-verification register, so a run on such a dataset watches `secret_ask_rate` and B2C signals as well as the gate it targets. A G2-raw change is attributed to the Twitter share only with these confounds stated.

## Amendment 1 (2026-12-22): promotion as a voice-only dataset

The owner adopted the recipe for promotion ("let promote") and chose a voice-only dataset (decision D2): `configs/data/voice-tw50.yaml` is `grounded-pilot-tw50.yaml` without the `grounded:` block and the multidoc2dial source. Its manifest has no `build.grounded`, so `grounded_publish.check_approvable` does not apply. A local stored-only build of it is byte-identical to v3k in all six plain files. It is still partial, so the approvable version (v3l; v4 stays reserved for the full build) waits for the owner's dataset review and the decision on scoring the remaining turns (D1). That scoring changes the plain files, so v3l is a new dataset and the model is retrained on it before any gate.

Note (2026-12-23, task 1.1): `configs/data/voice-tw50.yaml` was removed; the dataset it was for is replaced by a new source. `grounded-pilot-tw50.yaml` was removed with the Twitter source; `mix.voice_keep` stays, and no config uses it.
