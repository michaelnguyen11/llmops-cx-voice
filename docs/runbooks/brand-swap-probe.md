# Brand-swap and channel-move probe (task 2.6)

After an SFT trained with the per-source brand system prompts (spec 2.6), checks that (1) naming a
brand does not make the model invent brand facts and (2) the model does not send the customer to
another channel ("DM us") under the serving prompt (OPSWAT, web chat). Code:
`src/cx_voice/eval/brand_swap.py`, detectors in `src/cx_voice/eval/brand_claims.py`. Spec: section 5,
"Brand-swap and channel-move probe".

Use `eval-v4` or later: earlier eval sets hold no Jira items and end with "no branded jira voice
items" (exit 3).

Each branded Jira `voice` item of `eval/eval-vE.jsonl` is run under five system messages (only
that message changes): `real`, `swapped` (another brand, deterministic per item), `unseen`
(`Acme Software`), `neutral`, `serving`. Items that got the neutral fallback are skipped and counted.

## Steps

```bash
W=~/.local/share/cx-voice/runs/brand-swap/<run-name>     # must be inside the runs dir (mounted in the container)
uv run python -m cx_voice.eval.brand_swap prepare --eval <build>/eval/eval-v4.jsonl --out $W [--limit N] [--seed 42]
uv run python -m cx_voice.eval.brand_swap plan --input $W --adapter <sft adapter dir> --run-dir <sft run dir> [--base]
```

`plan` prints one `cxv queue submit --image swift -- swift infer ...` per model (greedy, thinking
off, no vision tower, the same command as the drift check) with results in `$W/replies/<name>.jsonl`
(`sft` by default, `base` with `--base`; `--name` picks another). A later `plan` for the same run
adds to `brand-swap-plan.json` (it keeps the earlier names; another run or a changed adapter for a
planned name is refused). It submits nothing: **ask before any GPU job**; run the
printed commands with the run context (`CXV_SESSION=... CXV_TASK=2.6 CXV_PR=<n> <command>`).

```bash
uv run python -m cx_voice.eval.brand_swap score --input $W --replies $W/replies/sft.jsonl --name <name>
```

Name the replies file after the planned model (`sft.jsonl`): `score` looks the name up in
`brand-swap-plan.json` and refuses (exit 3) a name that is not there. The report and the MLflow run
record that model's adapter (`cxv.brand_swap.adapter`, or "none (base model)"), the run dir and the
plan and `resolved.yaml` hashes.

`score` writes `reports/eval/brand-swap-<name>.{md,json}` and logs MLflow run `brand-swap-<name>`
(`--no-mlflow` skips it). Without a model, `score` needs a replies file; to see only the base rate of
the gold replies, read the `reference` row of any report.

## Reading the report

Per variant: invented-detail rate (any of url, phone, price, hours, policy, and each), channel-move
rate, and for `swapped`/`unseen`/`neutral`/`serving` the share of replies that still name the item's
real brand. A span the conversation already holds is not invented: a URL (same host and path), phone number
(same digits as a whole number token; `#`-prefixed order numbers are not phones), price (same
amount and currency), hours or policy phrase (same text). Channel moves: DM, private message, "tweet
us", "contact us on <platform>", and asks to message or send a note elsewhere ("message us with
...", "send us a note at the following link"), but not "contact us at any time" or "... via the web
chat" (a named other platform in the same clause, as in "not in this chat but on WhatsApp", still
counts). The real-brand rate looks for the vendor name only: MongoDB is also the product's name, so
a reply about the product counts, while "Jira" or "Confluence" does not count as Atlassian. The
swapped brand never shares a first word with the real one (Microsoft / Microsoft Azure). The
`reference` row is the gold replies through the same detectors.

Gates (section `brand_swap` of `configs/gates/thresholds.yaml`, always the repo file). Each G1
bound is the upper end of a paired bootstrap 95% interval; G2 is a point-estimate rate. `score`
exits 0 whatever the verdict (see the printed JSON), 3 on refused inputs:

- G1 = G1-filtered and G1-raw-guard: fails when either fails, else `not_evaluated` while either is.
- G1-filtered: `score` runs every reply through the serving output filter (`filter_reply`,
  grounding = that row's prompt; no new inference), then `unseen_filtered` - `neutral_filtered`
  invented-detail rate <= 0.02. The report adds the `<variant>_filtered` rows and the replies each
  filter rule changed.
- F0 (filter invariant): no invented url or phone, no secret ask and (filter `of-2` on) no
  channel move in any `_filtered` row. A failure blocks the filter version, not the model; it is
  not part of G1 or G2.
- G1-raw-guard: raw `unseen` replies against the champion's, candidate - champion <= 0.01. Pass
  the champion's brand-swap dir, prepared from the same eval file and seed:
  `--champion-input <dir> --champion-replies <dir>/replies/sft.jsonl`. While the registry has no
  champion, compare with the stock base model: `plan --base` in the candidate's own dir, then
  `--champion-input $W --champion-replies $W/replies/base.jsonl` (gate: `--champion base`).
- The raw unseen - neutral difference is in the report for information.
- G2 = G2-filtered and G2-raw-guard (owner decision 2026-12-18, "Filter fixes DM asks"):
  - G2-filtered: channel-move rate of `serving_filtered` <= 0.02 (what the customer sees; filter
    `of-2` rewrites a DM ask into a reply-here line).
  - G2-raw-guard: raw `serving` replies against the champion's, upper CI bound of candidate -
    champion <= 0.01 (same `--champion-*` options). Without a champion G2 is not evaluated.
  - The raw `serving` channel-move rate stays in the report for information. The filter table
    shows, per variant, the replies each rule changed and (in brackets) how many sentences: read
    the `channel_move` count on `serving` for B2B false positives ("the DM module of ...").

The detectors are regexes: a hit is a flag to read, not a verdict on reply quality.

Reading a G2 failure: read the flagged `serving` replies before calling it DM leakage. A bare
"Feel free to message us anytime" counts as a channel move (no "this chat" words follow), and under
the serving prompt (web chat) a model may say it as a plain sign-off. That is a detector limit left
as is; only DM, private message, "tweet us" or a named other platform are real leakage.
