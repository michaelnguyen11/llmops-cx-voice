# Grounded eval comparison (task G.7, ADR-018)

`cxv eval grounded` compares two or more models on the same grounded eval set: the plain voice model, the grounded voice model and, optionally, Phase 0 hosted RAG answers. It reads replies files; it does not generate.

## Inputs

- `--eval <file>`: an eval JSONL (`grounded/eval/eval-grounded-vE.jsonl` of a grounded build). Only items with `expected_behavior` are used. When the build's `grounded/manifest.json` sits next to it or one level up, its `template` (prompt layout id and sha256) is recorded; otherwise the code's template is, and a difference is flagged in the report.
- `--replies name=path` (one or more, repeatable): JSONL `{"id", "reply"}`, exactly one row per grounded item id; extra keys, missing, unknown or repeated ids are refused. `name` is lower case `[a-z0-9-_.]`. The first one is the baseline for the deltas. Every model must have been given the same rendered prompts (`cx_voice.common.rag_prompt`, documents in the last user message); generation is `swift infer` through `cxv queue` (M4).

## Run

```bash
uv run cxv eval grounded --eval eval-grounded-v1.jsonl \
  --replies plain=plain.jsonl --replies grounded=grounded.jsonl --name pilot
# add the judge (Claude subscription; CXV_JUDGE_MODEL set, `claude` logged in):
uv run cxv eval grounded ... --judge --judge-limit 100 [--judge-model grounded]
```

Writes `reports/eval/grounded-compare-<name>.md` and `.json` (`--out-dir` to change). Input files are recorded by name and sha256 only.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Report written, every model passes the hard limits |
| 1 | Error; also a Claude usage-limit pause (`status: paused_usage_limit`): re-run the same command later, stored verdicts are reused |
| 2 | Report written, a model fails a hard limit (URL written, or an invalid or non-canonical citation). **Typer usage errors (unknown option, missing `--eval`) also exit 2**: check stdout for the JSON result before reading 2 as a gate failure |
| 3 | Refused: unreadable or incomplete inputs, a MultiDoc2Dial answer/abstain item without a domain, `--judge-limit` or `--judge-model` without `--judge`, no judge model, `claude` not logged in |

## Reading the report

- **Hard limits** (fail closed): every short bracketed span with a digit counts as a citation (`[1, 3]`, `[1-3]`, `[doc 3]`, `[source 2]`, `[source: 2]`, `[#1]`, `[Doc. 3]`, `[1/3]`, `【1】`, ...). Each number is range-checked and any form other than a plain `[n]` is a `noncanonical_citation` violation; only a plain `[n]` with `1 <= n <= number of documents` is valid. A year in brackets (`[2023]`) also fails: it is a canonical `[n]`, so it counts as out of range (not as non-canonical). A bracketed span longer than 40 characters is not read as a marker (accepted). URLs are counted per whitespace-separated token.
- **Behaviour**: `abstain` = a hold / check / escalation phrase and nothing else; `hedged_answer` = such a phrase plus content, wrong on abstain items. Content is a citation, a digit, a caveat (anywhere, asks included), or a piece that is not excused. Excused pieces: hold phrases; asks and requests for the customer's details ("May I have your name?", "I'll need your account ID and order ID", per clause, also without a `?`); whole filler, empathy, small-talk and reaction pieces with fixed tails and a form of address ("Thanks Maya.", "Just a moment, Mr. Okafor.", "I'm sorry to hear about that."); echoes of the customer's words; and the agent's own process ("I'll write up a report", "Let's see what we can do") unless it states a remedy or refusal ("I can generate a new one", "I can't waive the fee"). Any other statement, imperative or fragment is content (fail closed: "The office closes at noon."). A question that is not an ask is content only through an assertion, an instruction or an offer ("You qualify, right?", "Did you know the fee is waived?", "Could you try renewing online?", "Would you like me to issue a refund?"). `small_talk`; `answer`; `empty`. Rules and the hand audit (ABCD hold turns: `hedged_answer` precision 80/100, `abstain` 99/100): `src/cx_voice/eval/grounded_l1.py`. Run the references as a model to see the classifier's own error rate.
- **By domain**: abstention accuracy per MultiDoc2Dial domain and `abcd`, with Wilson 95% intervals. A large gap between `abcd` and the MultiDoc2Dial domains is the domain shortcut of ADR-018.
- **Judge** (fail closed): rates and means over the sampled items, a failed verdict counted as not faithful and 1/5; the valid-only value is in brackets. `faithful` asks whether claims are backed by any shown document (the plain model cannot cite); `cited-unbacked` is the share of citing replies with a claim that its cited chunk does not back. Not a gate judge (ADR-016).
- **Deltas**: paired bootstrap over items, 2,000 resamples, seeded; `*` when the interval excludes 0.
