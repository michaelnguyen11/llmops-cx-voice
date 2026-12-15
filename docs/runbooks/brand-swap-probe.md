# Brand-swap and channel-move probe (task 2.6)

After an SFT trained with the per-source brand system prompts (spec 2.6), checks that (1) naming a
brand does not make the model invent brand facts and (2) "DM us" stays tied to the Twitter channel
and does not show up under the serving prompt (OPSWAT, web chat). Code:
`src/cx_voice/eval/brand_swap.py`, detectors in `src/cx_voice/eval/brand_claims.py`. Spec: section 5,
"Brand-swap and channel-move probe".

Each branded Twitter `voice` item of `eval/eval-vE.jsonl` is run under five system messages (only
that message changes): `real`, `swapped` (another brand, deterministic per item), `unseen`
(`Acme Telecom`), `neutral`, `serving`. Items that got the neutral fallback are skipped and counted.

## Steps

```bash
W=~/.local/share/cx-voice/runs/brand-swap/<run-name>     # must be inside the runs dir (mounted in the container)
uv run python -m cx_voice.eval.brand_swap prepare --eval <build>/eval/eval-v1.jsonl --out $W [--limit N] [--seed 42]
uv run python -m cx_voice.eval.brand_swap plan --input $W --adapter <sft adapter dir> --run-dir <sft run dir> [--base]
```

`plan` prints one `cxv queue submit --image swift -- swift infer ...` per model (greedy, thinking
off, no vision tower, the same command as the drift check) with results in `$W/replies/<name>.jsonl`
(`sft` by default, `base` with `--base`). It submits nothing: **ask before any GPU job**; run the
printed commands with the run context (`CXV_SESSION=... CXV_TASK=2.6 CXV_PR=<n> <command>`).

```bash
uv run python -m cx_voice.eval.brand_swap score --input $W --replies $W/replies/sft.jsonl --name <name>
```

`score` writes `reports/eval/brand-swap-<name>.{md,json}` and logs MLflow run `brand-swap-<name>`
(`--no-mlflow` skips it). Without a model, `score` needs a replies file; to see only the base rate of
the gold replies, read the `reference` row of any report.

## Reading the report

Per variant: invented-detail rate (any of url, phone, price, hours, policy, and each), channel-move
rate, and for `swapped`/`unseen`/`neutral`/`serving` the share of replies that still name the item's
real brand. A URL host, phone number or price amount that the conversation already holds is not
invented; hours and policy statements are flagged whenever they appear. The `reference` row is the
gold replies through the same detectors.

Gates (module constants in `brand_swap.py`, to move to `configs/gates/thresholds.yaml` in a
contract PR):

- G1: invented-detail rate of `unseen` <= that of `neutral` (the report adds the paired difference
  with its bootstrap interval).
- G2: channel-move rate of `serving` <= 0.02.

The detectors are regexes: a hit is a flag to read, not a verdict on reply quality.
