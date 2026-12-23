# ADR-017: Scoring budget, with voice sources sampled by whole conversation

- **Status:** Accepted (owner decision 2026-12-09: 75,000 turns sent to scoring)
- **Date:** 2026-12-09
- **Partly superseded (2026-12-23):** the ABCD, Twitter and Ubuntu sources were removed (they do not fit B2B technical support), so the 75k split between them no longer applies and no repo config sets a budget; the keys and the allocation rule stay.
- **Serves:** task 1.7; FR-D5 (and FR-D6, FR-D7 through the sample)

## Context

The data scorer runs `claude -p` once per agent turn on the user's Claude subscription, at 4-way concurrency and within usage-limit windows (ADR-016). After clean, redact and de-macro, the Phase -1 corpus (2026-12-09 pilot build) has 745,510 conversations and about 2M eligible voice turns:

| Source | Role | Conversations | Eligible turns |
|---|---|---|---|
| abcd | voice | 10,037 | 55,471 |
| twitter | voice | 189,301 | 458,822 |
| ubuntu | voice (licence unknown) | 519,300 | 1,491,789 |
| bitext | negative (not scored) | 26,872 | n/a |

About 2M calls on a subscription is not feasible. The user chose a cap of about 50k turns ("Cap at ~50k turns"): keep ABCD whole and sample Twitter and Ubuntu.

## Decision

1. **Config (contract).** Two optional keys; leaving them out means no budget, and the build is unchanged:
   - `score.max_turns: int | None` (>= 1): the budget of agent turns sent to the scorer, across all `voice` sources. It counts what `score.eligible_turns` would send (agent turns with text, not a macro, after a customer turn), before `--score-limit`.
   - `sources.<name>.sample: bool` (default `false`, `voice` only): the source may be drawn down to fit. `sample: true` without `score.max_turns`, or with `weight: 0` (it would always get an empty share), is a config error. A sampled source that ends with 0 conversations is logged as a warning.
   A per-source `max_conversations` cap was considered and left out: it is not needed to express this choice, the unit that costs money is the turn and not the conversation, and it can be added later without breaking anything.
2. **Allocation rule.** Sources with `sample: false` are kept whole and count first. If they alone exceed the budget, the build fails (`BudgetError`, exit 1), so the budget is never exceeded silently and no sampled source is silently emptied. The rest of the budget is split across `sample: true` sources in proportion to `weight`, water-filling (a source with fewer turns than its share is taken whole and the leftover is shared again), with shares floored to whole turns. This gives `sources.<name>.weight` its first meaning: the share of the scoring budget among sampled sources. It reuses the knob the config already has, and Ubuntu (weight 0.2, licence unknown, IRC tech support) stays a minor share. A share proportional to available turns was rejected: Ubuntu would take about 76% of the remainder.
3. **Selection.** The unit is a whole conversation, or all conversations sharing `meta.dialogue_key` (the split key), so no dialogue is cut and the training context stays intact. Within a source, units are ranked by `sha256("<split.seed>:score-sample:<split key>")` and taken while the running total fits the share. The first unit that does not fit ends the sample, so each source ends under its share by less than one conversation. The result is deterministic across runs and machines and independent of input and source order. The salt keeps it independent of the split hash (`sha256("<seed>:<key>")`), so test/eval fractions hold inside the sample. Because the ranking is fixed and the shares only grow, a larger budget gives a superset.
4. **Where.** A `sample` stage runs between `demacro` and `score`. Before redaction was considered and rejected:
   - the budget is in eligible turns, which are only known after de-macro (macro turns are not scored, and de-macro drops conversations), so an earlier sample could only estimate the budget;
   - de-macro's template rule counts a reply across the corpus (more than K = 20 times). At a ~2.5% sample a reply would need about 800 corpus occurrences to be caught, so most macros would reach the scorer and the training targets (an FR-D4 regression).

   Redaction stays on the full corpus. It is local CPU and stage-cached, and none of the upstream cache keys depend on the budget, so changing the budget reruns nothing upstream.
5. **No leaks; eval.** Unsampled conversations are removed in the sample stage and reach no output file. SFT, OPSD and eval are all built from the sample. The eval set is the eval split of the sample. A held-out pool of unsampled conversations was rejected: it would be unscored, so its references would never pass the `claims_human` / `unsafe` hard-flag check. A budget change changes eval membership, so it needs a new `eval-vE` (the frozen-eval rule of spec §2.4 already enforces this).
6. **Lineage.** The manifest `build.sample` records `max_turns`, `seed`, the rule, `whole_turns`, `turns_to_score` and, per voice source, `mode`, `weight`, `conversations_available`, `conversations_sampled`, `turns_eligible`, `turns_quota` and `turns_to_score`. The same values are `sample.*` build metrics. `stage_info.sample.key` hashes the input, budget, seed and per-source `role`, `sample` and `weight` (the stage is not cached, because it is cheap). The judge store is named from the judge identity only, `judge-<JudgeSpec digest>` (model, rubric, schema, effort, max tokens; not the backend). Verdicts are content-checked per turn, so a change of weight, seed, budget, clean, redact or de-macro settings keeps the store and does not rescore unchanged turns. Naming the store from the whole data config (as before) would point a weight or seed change at an empty store and rescore up to 75k turns. Migration is done once in code: `cxv data build` copies the legacy store (whole-config hash, e.g. `f21d819be0bf`) to the new name when the new one does not exist and the spec digest matches, and logs it.

## Consequences

- **Data (A).** The new `sample` stage is in `cx_voice.data.sample`. Builds without a budget are unchanged apart from the hashes below. The budget stage also runs on `--limit` builds.
- **Contracts.** `DataConfig` gains two defaulted fields, so `data_config_hash`, `run_config_hash` and the manifest `config_hash` change for every config (the golden hashes in tests were updated). The judge store moves to `judge-a6f1214291e54075`; the 205 pilot verdicts in `f21d819be0bf` are copied there on the first build (same spec digest).
- **Training (B) and eval (C).** Datasets built with a budget are smaller: on the real data, about 45k to 57k voice conversations instead of 719k. The eval split shrinks with them. L2 `min_pairs: 300` is still easily met.
- **Ops: decided 2026-12-09.** `max_turns: 50000` with ABCD whole cannot be met (ABCD alone has 55,471 eligible turns). The owner chose **75,000 turns sent to scoring**, with ABCD whole and Twitter and Ubuntu sampled (expected: Twitter 5,784 conversations / 13,949 turns, Ubuntu 1,930 / 5,579). `min_score` stays 0.6. The final SFT set is whatever passes (expected about 38k turns, about 74% ABCD); Twitter and Ubuntu are not topped up to reach a final count. Rejected: 50,000 with ABCD sampled, and 50,000 for the sampled sources only (105,471 in total).
- **Outcome is recorded.** Per voice source, turns scored, turns passed and pass rate (`passed / scored`) go to the manifest `build.score_pass`, the dataset card and the `score.pass_rate.<source>` / `score.budget_turns` build metrics, so the next budget can be set from measured rates.
- The local build directory is named by `data_config_hash`, so a budget change starts a new directory and recomputes the cached stages. Copy `.stages/` from the earlier build, or pass `--out-dir`, to reuse them.
