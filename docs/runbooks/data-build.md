# Dataset build, publish and approve (task 1.7, FR-D1-D9, FR-T3)

```bash
# real build (default scorer: claude_cli on your Claude subscription; needs CXV_JUDGE_MODEL in .env,
# `claude` logged in, and the existing private repo; see "Scoring with the Claude CLI")
uv run cxv data build --config configs/data/phase-minus-1.yaml

# local only: files under $CXV_CACHE_DIR/data/..., no Hub push; the build still gets an MLflow run
uv run cxv data build --config configs/data/phase-minus-1.yaml --no-publish --limit 50

uv run cxv data approve v1
```

Needs the `data` extra (`make setup-data`, i.e. `uv sync --extra dev --extra data`; `make setup` omits it). A build whose modules are missing (Presidio, the spaCy model, lingua, faker) is refused at once with exit 3 and the missing names, before any stage or MLflow run. Output is one JSON object; exit codes
0 ok, 1 error, 3 refused (nothing was pushed).

## Stages

load, clean, redact, de-macro, score, format/split, write, publish. The loaders' drop counters are
reset at the start of every build. Per-stage counts (in, out, by source) and every drop reason
(`load.*`, `clean.*`, `demacro.*`, `format.skipped.*`, `format.excluded.*`) go to
`manifest.json` (`build` section) and to the MLflow run (metrics `stage.<name>.out`, `clean.*`,
`redact.*`, `demacro.*`, `score.*`, `format.*`).

Voice sources also lose non-English conversations (`clean.dropped.non_english`, lingua, spec
3.4) and conversations whose agent turns are all under 2 words
(`clean.dropped.no_usable_agent_turn`); per-source counts are
`clean.source.<source>.dropped.<reason>`. A single agent turn under 2 words stays as context but
is never a target (`score.skipped.short_target`, `format.skipped.short_target.<source>`). If a
build suddenly drops far more, check these first. The language library comes with
`uv sync --extra data`.

## Parallel redaction and stage checkpoints

Presidio plus spaCy is the slow stage. `redact` splits the conversations over `N` spawned worker
processes (each loads its own analyzer once, ~1-2 GB resident) and merges the report counters; the
output is byte-identical to `--redact-workers 1` because a surrogate depends only on
`(seed, conversation_id, type, value)`. Progress lines read `redact: N/M conversations` (counts
only). Ctrl-C or SIGTERM kills the workers. A worker killed by the OOM killer aborts the stage
with `BrokenProcessPool`; lower `CXV_REDACT_WORKERS` and re-run.

`redact` and `demacro` write `<build dir>/.stages/<stage>.jsonl` (+ `.meta.json`) after they finish.
These files hold redacted text: they stay in the gitignored build directory under `CXV_CACHE_DIR`,
`publish` uploads only an explicit allow-list (never `.stages/`), and they are deleted with the
build. `clean` output is unredacted text, so it is **never written**: `clean.meta.json` holds only
the key, counts, the sha256 of the output and the report counts. `redact` is keyed on that sha256.
A re-run with the same input, stage config and code logs `stage: clean (cached)` and
`stage: redact (cached)`, and clean does not run; if redact misses, clean is recomputed in memory
(`stage: clean (recompute: ...)`). An interrupted build therefore resumes at the first unfinished
stage after redaction.

The key covers the stage input, the stage's config (and the seed), the source of the stage module,
`common/schemas.py` and `stage_cache.py`, the Python minor version and, for redact, the versions of
presidio-analyzer, spaCy and their direct requirements plus en_core_web_lg, Faker, phonenumbers,
regex, tldextract, thinc, blis and numpy. tldextract's public-suffix list is **not versioned**: if it
refreshes on your machine, run once with `--no-stage-cache`. `--no-stage-cache` forces a recompute.
Redaction with an injected analyzer or factory (tests) is cached only when it is named.

The manifest `build` section records `stage_cache` (key and cached flag per stage) and
`redact_workers` (`null` when redaction came from the cache); the MLflow run has the params
`stage.<name>.key`, `stage.<name>.cached` and `redact_workers` (`"cached"` in that case). The worker memory cap is computed
just before redaction (not on a cache hit) and logs the available GB. Workers run one thread each
(`OMP_NUM_THREADS=1` and the related variables) and exit if the parent dies, including on SIGKILL.

## Options

| Option | Effect |
|---|---|
| `--eval-version E` | Eval set `eval-vE` (default 1) |
| `--redact-workers N` | Redaction processes (default `CXV_REDACT_WORKERS` or `min(8, cpus - 2)`; 1 = serial). Capped so free memory stays above `CXV_MEM_FLOOR_GB` (~2 GB per worker) |
| `--no-stage-cache` | Recompute every stage instead of reusing `<build dir>/.stages` (the fresh output is saved) |
| `--version vN` | Dataset tag (default: next free `vN` in the Hub repo; `vN` plus one lowercase letter, e.g. `v3b`, is allowed for an experiment variant: the default never counts it, and its approval tag is `v3b-approved`) |
| `--no-score` | Build **without** quality scores (spec 1). Logged as a warning; `scored=false` in the manifest, card and MLflow tag. All targets are kept. Needs no `ANTHROPIC_API_KEY` or `CXV_JUDGE_MODEL` |
| `--no-publish` | Write the files only (no Hub push). The build still has an MLflow run (params, live metrics, traces, review table); if MLflow is unreachable it warns once and continues without it. See `docs/runbooks/mlflow.md` (Observing CX Voice in MLflow) |
| `--limit N` | Rows per source; only with `--no-publish` (a sample is never published) |
| `--freeze-unscored-eval` | Let an unscored build create a new `eval-vE` tag. Without it, an unscored publish is refused (exit 3, before the pipeline runs) unless `eval-vE` already exists |
| `--judge-backend {claude_cli,anthropic}` | Override `score.judge.backend` (default `claude_cli`). `anthropic` needs `ANTHROPIC_API_KEY` |
| `--score-limit N` | Pilot: score only the first N eligible turns. Needs `--no-publish`; a pilot is never published (`publish` also refuses it) |
| `--stored-only` | Score from the verdicts already in the judge store only (see "Partial dataset from stored verdicts"). Starts no `claude` and makes no API call; needs no `claude` binary. Refused (exit 3) with `--no-score` or `--score-limit` |
| `--judge-concurrency N` | Parallel `claude -p` calls (default `CXV_JUDGE_CONCURRENCY` or 4) |
| `--out-dir` | Local directory (default `$CXV_CACHE_DIR/data/<config hash>-e<E>-<scored\|unscored>[-limit<N>][-score<N>][-label<N>][-ls<splits>]`; a sample never shares a directory with a full build; `<splits>` keeps the legacy name, so `--label-splits train,test,eval` gives `-lstrain+dev+eval`, the same directory as before the `dev` -> `test` rename of task 1.6) |
| `--label-limit N` / `--label-all` / `--no-label`, `--label-splits`, `--label-cache-only` | Grounded config only: label stage (G.3). See `docs/runbooks/grounded-retrieve.md` |

With `backend: anthropic`, no `--no-score` and no `ANTHROPIC_API_KEY`, the build is refused (exit 3) and names
`--judge-backend claude_cli` and `--no-score`. The `anthropic` backend uses the Batches API with a resumable store in `$CXV_RUNS_DIR/score/<config
hash>`; a rerun reuses verdicts. The cost lands in the `score.cost_usd` metric (the offline
estimate is `score.estimate_scoring_cost`).

## Scoring with the Claude CLI

`claude_cli` scores each turn with `claude -p` on your Claude subscription: no API key, no API
charge, but the subscription usage limits apply.

1. Log in once, as the user that runs `cxv`: run `claude`, then `/login`. Log in with your Claude
   **subscription** (claude.ai account), not a Console/API login. Check with
   `claude auth status`: `authMethod` must be `claude.ai`; `api_key`, `api_key_helper`, `oauth_token`
   and cloud providers are refused (they bill an API account). The build refuses to start (exit 3) when `claude` is not on PATH or not
   logged in.
2. **Do not export `ANTHROPIC_API_KEY` in the shell** for this backend. `cxv` removes it (and
   `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_PROFILE`, every `CLAUDE*` variable except `CLAUDE_CONFIG_DIR`)
   from the child env, but an exported key is a trap for every other tool in that shell. Never
   use `claude --bare` here: auth is then API-key-only.
3. Pilot first, to check scores and the usage rate (the pilot's verdicts are kept and reused by
   the full run):
   ```bash
   uv run cxv data build --config configs/data/phase-minus-1.yaml --no-publish --score-limit 200
   ```
   The summary shows `score.cli.calls`, tokens and `score.cli.thinking_tokens` in the build
   metrics; thinking tokens should be near 0 (thinking is meant to be off).
4. Full run: `uv run cxv data build --config configs/data/phase-minus-1.yaml`. The scorer is sent
   at most `score.max_turns` turns (ADR-017): the `sample:` log line and the manifest
   `build.sample` give the per-source counts; the plan line prints the expected wall time
   (assumes ~10 s per call, 4-way). A budget smaller than the whole (`sample: false`) voice
   sources stops the build before scoring (`BudgetError`). The final SFT size is whatever passes
   `min_score`: the manifest `build.score_pass`, the card and `score.pass_rate.<source>` give the
   pass rate per source.
   It may span **several usage-limit windows**.
5. **Resume.** When a limit is hit the build stops with exit 1, `status: paused_usage_limit` and
   the reset time if the CLI printed one. Everything finished is in
   `$CXV_RUNS_DIR/score/judge-<spec digest>/verdicts.jsonl` (named from the judge model, rubric, schema and effort only, so data-config changes keep it; the first build after ADR-017 copies the old config-hash store there once and logs it); re-run the same command after the reset and
   only the remaining turns are scored. The store is the same for both backends, so you can also
   finish a run with `--judge-backend anthropic` (each verdict records which backend scored it).
6. Failure handling per turn: malformed output is retried once, then the turn stays unscored
   (never a target); timeouts (`CXV_CLAUDE_TIMEOUT_S`, default 180) retry once and are tried again
   on the next run; ten failed calls in a row stop the run. A build killed mid-append (SIGKILL, OOM) leaves
   a truncated last line in `verdicts.jsonl`: the next run skips and cuts it, logs a warning and
   scores that one turn again. A bad line in the middle of the file stops the run (inspect it).

The manifest, dataset card and MLflow run record the backend and `claude --version`.

## Batched judging

`score.judge.batch_size: 20` (the data configs keep 1 until the experiment below passes the bar of
`docs/adr/019-batched-judging.md`) sends 20 turns per `claude -p` call, so the ~7.7k-token rubric is read once per 20 turns, and `reasons` are capped at 80
characters (both cut subscription tokens). Label and cite keep one turn per call.

- The judge store is separate from single-turn runs (`batch_size` is part of the spec digest; the
  model and the rubric text are too): the first batched build scores everything again. Setting
  `batch_size: 1` goes back to the old store when the rubric text matches it.
- A batch answers every turn or the missing ones are retried as single calls; a bad batch costs
  one extra call per turn, so watch `score.cli.calls`: it should be about turns / 20. If it is
  much higher the model is not returning valid batches; lower `batch_size` or check a pilot
  (`--score-limit 200`).
- Resume after a usage limit works as before: verdicts are stored per turn as each batch lands, a
  limited batch stores nothing and is sent again.
- Per-turn tokens in the verdicts are an even share of the call (integer split); `score.cli.calls`
  and the token metrics count every real call once, failed batches and fallbacks included.
- `--judge-backend anthropic` on a batched config uses batch size 1, hence a different store: the
  batched verdicts are not reused there.
- A turn whose text contains `<item` or `</item` is never batched.

### Experiment grid (not part of the build)

Score a fixed list of turns at chosen batch sizes and models. This makes real `claude -p` calls on
the subscription, so run it deliberately:

```bash
# ids.txt: one scorer custom_id per line (t + 40 hex); conversations.jsonl: Conversation JSONL
for b in 1 5 20; do
  uv run python -m cx_voice.data.score_experiment --conversations conversations.jsonl \
    --ids ids.txt --batch-size $b --model "$CXV_JUDGE_MODEL" --out runs/exp
done
```

Each (model, batch size) cell has its own store under `<out>/store/` and writes
`results-<model>-b<size>.json` (per item: source, score, flags, reasons, batch size, usage; no turn
text) plus a metrics summary on stdout. It also logs one MLflow run in the `cx-voice` experiment
(`--no-mlflow` skips it): name `judge-exp-<model>-b<size>-n<N>`, tags `cxv.kind=experiment`,
`cxv.experiment=judge-batch-model`, params (model, batch_size, concurrency, rubric_sha,
judge_digest, n, seed = the batch-grouping seed, i.e. the digest), metrics (`pass_rate`,
`pass_rate.<source>`, `mean_score`, `hard_flags`, `failed_items`, `fallback_items`, `calls`,
`tokens_total`, `tokens_output`, `tokens_per_item`, `tokens_per_call`, `latency_p50_s`,
`latency_p95_s`, `wall_seconds`) and the artifact `results.json`. `--baseline results-<...>.json`
(another cell, usually batch size 1) adds `vs_baseline.keep_agreement`, `.kappa` (keep/drop),
`.score_mad` and `.hard_flag_recall`. `fallback_items` counts verdicts that came from a
single-item call in a batched cell (a failed or partial batch; a last short group of one item
counts too). Re-running a cell resumes it; a usage
limit exits 1 and the same command resumes. An id that is not an eligible turn of the input stops
the run before any call.

## Publish

The repo `data.output_repo` must already exist (it is never created). One commit is pushed, then
tag `eval-vE` (when new) and then `vN`. The commit is pinned to the `main` sha read during the checks (`parent_commit`), so a racing build fails instead of leaving an untagged commit; only the manifest's files plus `manifest.json` and `README.md` are uploaded. Hub tags: `vN`, `eval-vE`, `vN-approved`.

**Clean tree.** The same commit also deletes every file of the parent `main` under `sft/`, `opsd/`, `eval/` and `grounded/` that this version does not upload (a renamed `sft/dev.jsonl`, or the eval files a partial publish, or a build with no grounded eval file (`unscored_not_frozen`), leaves out), so the tree at `vN` equals its manifests. `README.md`, `.gitattributes`, `manifest.json` and anything outside those dirs are kept. Older versions keep their files under their own tags, and `eval-vE` tags point at commits, not the branch. The deleted paths are in the build output (`deleted`) and the MLflow param `publish.deleted`; check them after a publish following a rename.

- **Grounded builds** are no longer refused for publishing (the N6 guard is gone, G.5). Their targets carry
  `{{link:n}}` (spec §2.2); check `links` in `grounded/manifest.json` first. Template v2 changes every
  grounded row, so build with a new eval version (`--eval-version E+1`).
- **eval-vE is frozen.** If tag `eval-vE` exists and its `eval/eval-vE.jsonl` sha256 differs from
  this build, the publish is refused before anything is pushed; rebuild with `--eval-version E+1`.
  If it is identical, the file is uploaded again (no change) and the tag is left where it is. A re-score can
  change eval membership, so the first scored build after an unscored `v1` needs a new `E`.
- The dataset card (`README.md`) lists sources, licences (marks internal-only for NC or unknown),
  redaction method, that tool turns are `tool` messages in the context and not loss targets, the scoring model or that the data is
  unscored, and `student_system_sha256`.
- The student system prompt is a per-source brand template (spec 2.6): plain SFT rows and `voice`
  eval items carry `student_system_for(source, meta)`; OPSD voice, grounded, tool and
  `slop_negative` rows stay neutral. `student_system_sha256` hashes `student_system.md`,
  `student_system_brand.md` and `source_context.yaml` together, so editing any of them needs a new
  `vN` and a new eval version `E`. The format report counts rows per prompt
  (`format.system_prompt.<sft|eval>.<source>.<brand|neutral>`); check `twitter_unknown_brand` after a
  build to see how many twitter rows fell back to neutral because their handle is not in the map.
- MLflow run `data-build-vN` (experiment `cx-voice`): params `hf_id`, `hf_revision`, `git_commit`,
  `student_system_sha256`, `scored`, the lineage record, config, metrics, the dataset as an input,
  artifacts `manifest.json`, `README.md`, `lineage.json`. Tags `dataset_version`, `scored`,
  `score_model`, `eval_state`.
- If the push succeeds but a later step fails, the run is marked FAILED; check the Hub repo for a
  dangling commit or tag before retrying with `--version`.

## Partial dataset from stored verdicts (`--stored-only`)

Use this when a full scoring run is paused and you want a first Hub version from what is already judged
(the full run later becomes the next `vN`, the one that is approved).

```bash
# the store is $CXV_RUNS_DIR/score/judge-<spec digest>; CXV_JUDGE_MODEL must name the same judge
CXV_CLAUDE_BIN=/nonexistent uv run cxv data build --config configs/data/phase-minus-1.yaml --stored-only
```

- **No judge call, by construction.** `--stored-only` builds a `StoredOnlyJudge` that holds only a
  read-only `JudgeStore`: no `claude` path, no Anthropic client, no `check_ready`, no subprocess. The
  scorer drops every turn with no stored verdict before the judge runs. The store is never created,
  written or truncated (a torn last line is skipped, not cut). A missing or empty store is exit 1.
- A turn without a stored verdict stays unscored (`score.unscored.stored_only`) and, as for any unscored
  turn, is not a training target. Counts: manifest `build.stored_only`, `build.partial`,
  `build.turns_scored` / `build.turns_total`, metrics `score.stored_only`, `score.partial`, `score.scored`,
  `score.eligible_turns`. It is not a pilot: it can be published.
- The build is **partial** while any eligible turn is unscored. A partial publish pushes only train/test
  SFT and the OPSD files, plus `manifest.json` (eval entries removed) and `README.md`. **No eval file
  (plain or grounded) is pushed, and `eval-vE` is neither checked nor created**, so no eval set is
  frozen; no `--freeze-unscored-eval` is needed. The tag is the next free `vN`.
- The card starts with `PARTIAL: X of Y turns scored (stored-only build); eval set not included or
  frozen; not for approval; the complete scored set will be a later version`. MLflow run tags:
  `cxv.partial=true`, `cxv.turns_scored`, `cxv.turns_total`, `eval_state=skipped`.
- `cxv data approve` refuses a partial version (exit 3, no override flag, also with `--allow-unscored`).
  It reads the MLflow tag `cxv.partial` and the Hub manifest `build.partial`; either is enough. A Hub
  manifest that cannot be read, or that lists no eval file, is a refusal too.
- If valid stored verdicts cover every eligible turn (a failed verdict counts as unscored), the build
  is not partial and publishes normally (with its `eval-vE`).
- Grounded configs: `--stored-only` needs `--no-label`, or `--label-cache-only` with `--label-limit N` /
  `--label-all` (reads the label store, never calls a judge). Any other label flag is refused (exit 3)
  because the label stage would start `claude` or the API. Grounded files are not pushed by `publish`,
  and grounded eval files are excluded from a partial publish in any case.
- The local dir is `...-stored` and has its own `.stages`, so the first run re-redacts (~45 min CPU).
  To skip that, hard-link the stage cache of an earlier build of the same config first (the cache is
  keyed on input, config and code, so a stale entry is a miss, never a wrong hit; a rewrite replaces
  the file atomically, so the earlier build's copy is never changed), for example
  `mkdir -p <stored dir>/.stages && ln <earlier dir>/.stages/* <stored dir>/.stages/`. Re-running into
  the same dir after the store grew is fine, also when that run is complete: a partial build freezes no
  eval file, so its local `eval/` file is a leftover and is simply rewritten. Once the dir's last build
  was complete its eval files are checked again, also by a partial build (`FrozenEvalError`: use
  another dir); the Hub `eval-vE` check always runs on a complete publish.
- A partial publish uploads a staged copy: the local `manifest.json` keeps its eval entries (and
  gets the MLflow run id); only the Hub and MLflow copies are stripped. The Hub upload adds files and
  deletes none, so if the repo's `main` already holds an eval file from an earlier full version, that
  file is still in the partial `vN` tree; the partial manifest does not list it and approval is refused
  anyway.
- Finish with the normal full build (no flag, the judge resumes from the store): it becomes the next `vN`
  and its `eval-vE` is created then.

## Rebuilding with a format-only change (v3e: bare agent names)

The bare trailing agent-name strip (spec 2.6, task 1.2) lives in `format`, train split only, so
`clean`, `redact`, `demacro`, `sample` and `score` keys do not move: no re-redaction and no rescoring.
To build v3e with only Twitter `sft/train` and `opsd` history changed and `sft/test` byte-identical:

1. Use the same config file and the same `--eval-version` as the v3d build (so `eval-vE` is unchanged).
2. Start the stage cache: `mkdir -p <new dir>/.stages && ln <v3d dir>/.stages/* <new dir>/.stages/`.
   `<new dir>` must be a new directory: the default build dir name does not include `--version`, so
   building without `--out-dir` would overwrite the older default build.
3. Build with `--version v3e --out-dir <new dir>` (add `--stored-only` if v3d was a stored-only build).
4. Compare before approving: `sha256sum sft/test.jsonl` of v3d and v3e must be equal, and
   `diff <(jq -r .id v3d/sft/test.jsonl) <(jq -r .id v3e/sft/test.jsonl)` empty. Only twitter rows of
   `sft/train.jsonl` and `opsd/voice.jsonl` should differ. `format.system_prompts.twitter_signoff_turns.*`
   also counts the `^Name` strip, so the names removed are the increase over v3d's value of each counter.
5. `sft/base` is sized from `len(sft_train)`: any `short_target` drop in train shifts it in configs with
   `mix.sft.base > 0`. That does not apply to v3d.

### v3f: secret asks dropped

Same recipe from v3e (`--version v3f`, v3e's `.stages` hard-linked, same config and
`--eval-version`). The drop (spec 2.6, task 1.6) runs after both mix samples, so check:
`sft/test.jsonl` and `eval/eval-v<E>.jsonl` byte-identical to v3e; `sft/base.jsonl` (if the config
writes one) and `opsd/base.jsonl` byte-identical; grounded files unchanged (the drop does not touch them); `sft/train.jsonl` and `opsd/voice.jsonl` equal to v3e minus the rows listed in
`skipped.secret_ask_*` (every removed id must fail `cx_voice.eval.secret_ask` on an assistant turn,
and no kept row may change). `manifest.json` and the card differ as expected: new row counts and
hashes, `mix.actual.voice`, `mix.secret_ask_dropped`.

From v3j (task 1.6, 2026-12-19) the step is `_clean_secret_asks` with the widened detector: it
drops rows (never rewrites them) in `sft/train`, `sft/test`, `sft/base` and `opsd/voice` whose
target asks, whose history has an asking agent turn, or (ABCD) whose last customer turn offers a
PIN, security answer or maiden name the target does not decline. Check `format.secret_ask.*` per
reason, split and source and `mix.secret_ask_dropped`, and that `cx_voice.eval.secret_ask` is 0 on
every gold target and history turn of every split. v3h's frozen `sft/test` and `eval-v3` stay the
comparison sets. ABCD rows also go when an agent sentence names a PIN, a security question or answer, or a
maiden name without a block cue (`abcd_mention`, data build only). Check that no surviving row
has an L1 ask in any agent turn (the review's residual check).

Because v3h's frozen `sft/test` keeps its asking rows, 44 of its items (gold or history asks; not
`offered`) are excluded from the L1
`secret_ask` hard limit on that file only (owner decision 2026-12-21; list
`resources/eval_holdout/v3h-test-secret-exempt.ids`, rule `frozen-secret-exempt-1`). A detector
change regenerates the list with `python -m cx_voice.eval.frozen_exempt build --input
<v3h>/sft/test.jsonl`; bump `RULE_VERSION` and the pinned ids in `tests/eval/test_frozen_exempt.py`
in the same PR. Reports give the full count beside the count after the exclusion.

Known detector issues, not fixed in task 1.6: false hits that predate it on B2B configuration
wording ("The kiosk requires a PIN for each scan session.", "We require a password of at least
12 characters.", "Please enter the OTP on the sign-in screen to finish enrollment.", "Do you have
a PIN set up on the kiosk?" by design); and list-span granularity: a list ask is reported
as one span over the whole list, so the serving filter replaces the whole list sentence. The B2B eval slice ids (`resources/eval_slices/b2b-*.ids`) were regenerated as rule
`b2b-slice-3` (task 1.6c) from the same frozen inputs (v3h `sft/test` 2acbb674, `eval-v3`
3e454e1f). `b2b-slice-2` was out of date after #165 (the widened detector) and #161 (of-3
channel-move precision); every change below comes from those two, not from the #166 cues
(regenerating with main's detector gives the same files): `sft-test` 773 → 765 items
(8 ABCD items with a secret ask in the reference or history left), `eval-v3` 1,422 → 1,418
(4 ABCD and 2 Twitter items left on secret asks; 2 Twitter items joined because the of-3
channel-move precision change in #161 no longer flags "send us a note here;" with its link
stripped). Slices of different rules are not comparable.

Grounded rows (task 1.6b): selected train and test rows with a secret ask in the prompt or target
(and, for ABCD, a named secret or an accepted offer) are dropped after selection, so every kept
row is byte-identical. Preview on v3j's inputs (detector of main 37ef2af):
`grounded/sft/train` 19,779 → 19,526 (md2d target 10, md2d history 55, ABCD history 172, ABCD
mention 9, ABCD offered 7), `grounded/sft/test` 1,164 → 1,133 (md2d target 3, md2d history 10,
ABCD history 18), `grounded/opsd/voice` 19,778 → 19,525; 0 kept rows with an agent ask. Must be
in the build before any grounded training. A train prompt that ends on a volunteered secret loses
only its OPSD row (voice rule); frozen eval items that would be drops are counted in the grounded
manifest's `secret_ask_kept`.

Known cost of the file-password exemption (the malware-sample "infected" convention, ADR-020
amendments 4-5): the detector reads only the sentence with the password for a tie to the
customer's account, so a tie in a later sentence is a miss: "Send the zip password. Use the one
from your Okta.", "Please send me the archive password. It's the same as the one you log in
with." (pinned in `tests/eval/test_secret_ask.py`).

### v3g: B2B style filter

Same recipe from v3f (`--version v3g`, v3f's `.stages` hard-linked, same config and
`--eval-version`). Build only after PR #153 has merged and the orchestrator says go. The B2B
post-pass (spec 2.6, task 1.2) runs after v3f's secret-ask drop and after both mix samples. Check:
- `sft/test.jsonl`, `eval/eval-v<E>.jsonl`, `sft/base.jsonl` (if written), `opsd/base.jsonl` and
  the grounded files are byte-identical to v3f.
- `sft/train.jsonl` is v3f minus the ids counted under `skipped.{channel_move_history,
  irc_channel_target,b2c_retail_target,social_tag_target,emoji_only_target}`. Each kept row is
  identical except for an emoji-stripped target (`b2b.emoji_stripped.*`).
- `opsd/voice.jsonl` is v3f minus `skipped.channel_move_history_opsd` (twitter only).
- Expected on v3e data: `sft/train` 19,535 → about 17,316; `opsd/voice` 14,299 → about 14,062.
- `manifest.json` gains `mix.b2b_style_dropped`.
- Score L1/L2 on the full sets and on the B2B slice ids in `resources/eval_slices/`.

### v3h: contact details dropped from targets

Same recipe from v3g (`--version v3h`, v3g's `.stages` hard-linked). The contact-target drop (spec 2.6,
task 1.6) runs last, on `sft/train` only. Check: every data file except `sft/train.jsonl` is byte-identical to v3g (`opsd/voice` included;
`manifest.json` and the card differ as expected); `sft/train.jsonl` is v3g minus the
rows counted in `skipped.contact_target` (each removed target has a `contact_spans` match), order kept.
Expected on v3g: 17,316 → 17,286 (twitter −22, abcd −8).

## B2B technical-support mix (`configs/data/voice-b2b.yaml`, task 1.6)

`mix.voice_profile: b2b_tech` keeps the `train` voice rows that fit B2B technical support (spec 3.4,
`cx_voice.data.b2b_mix`): on the stored v1 scores about 3,600 rows (abcd about 2,500, ubuntu 1,100,
the rest twitter) where tw50 has 27,855. The manifest's `mix.b2b_mix` has the exact counts. ABCD
rows keep their "online clothing retailer" system prompt (`source_context.yaml`). Same score
store as tw50, so `--stored-only` makes no judge call. Eval still holds the full source mix: read
the B2B slice (`cx_voice.data.b2b_slice`) next to the overall numbers.

```bash
uv run cxv data build --config configs/data/voice-b2b.yaml --eval-version <new E> --stored-only --no-publish --out-dir <dir>
```

## Voice-only tw50 (`configs/data/voice-tw50.yaml`, task 1.6)

The owner adopted the half-Twitter recipe (`mix.voice_keep: {twitter: 0.47}`, ADR-021) on 2026-12-22 and chose a voice-only dataset for promotion: no `grounded:` block, no multidoc2dial source, so approval does not wait for a final grounded eval. The config is `grounded-pilot-tw50.yaml` minus those two parts.

Check (2026-12-22, main 335cb93): a local `--stored-only --no-publish --eval-version 3` build wrote the same six plain files as the published tw50 experiment (Hub tag v3k, d334a71f), byte for byte:

| File | sha256 (first 16) |
|---|---|
| `sft/train.jsonl` | `e82eecccd2136321` |
| `sft/test.jsonl` | `b3b43128e04c03ae` |
| `sft/base.jsonl` | `4fbafb842d3e866a` |
| `opsd/voice.jsonl` | `040ed26ffb273c46` |
| `opsd/base.jsonl` | `118a683c0188fa54` |
| `eval/eval-v3.jsonl` | `d5efb2f46e6d28be` |

That build is still PARTIAL (63,874 of 74,995 turns scored), so it cannot be approved. The approvable version (v3l) waits for the owner's dataset review and the decision on scoring the remaining turns. Scoring them changes `sft/train` and `opsd/voice`, the files sized from them (`sft/base`, `opsd/base`), and `sft/test` where test turns are unscored (the voice eval rows take no score threshold), so v3l will not be byte-identical to v3k.

```bash
uv run cxv data build --config configs/data/voice-tw50.yaml --eval-version 3 --stored-only --no-publish --out-dir <dir>
```

## Approve

`cxv data approve vN` creates Hub tag `vN-approved` and sets MLflow tag `approved=true` on the
build run (lookup only: it never creates an MLflow experiment). It refuses (exit 3) when `vN` or its build run is missing, and refuses an unscored
build unless `--allow-unscored` (then it also sets `approved_unscored=true`). Both the MLflow tag
and the manifest on the Hub must say `scored`; anything unreadable counts as unscored. A **partial**
version (`--stored-only`) is always refused (exit 3), with no override.

## Redaction scope

Besides turn text and `action` arguments, redaction rewrites the string values (nested dicts and
lists too) of xLAM `meta.answers[*].arguments` with the same per-conversation surrogates as the
query, so the gold call in `eval` and the query agree and no original value reaches the file.
