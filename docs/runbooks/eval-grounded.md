# Grounded eval comparison (task G.7, ADR-018)

`cxv eval grounded` compares two or more models on the same grounded eval set: the plain voice model, the grounded voice model and, optionally, Phase 0 hosted RAG answers. It reads replies files; it does not generate.

## Inputs

- `--eval <file>`: an eval JSONL (`grounded/eval/eval-grounded-vE.jsonl` of a grounded build). Only items with `expected_behavior` are used. When the build's `grounded/manifest.json` sits next to it or one level up, its `template` (prompt layout id and sha256) is recorded; otherwise the code's template is, and a difference is flagged in the report.
- `--replies name=path` (one or more, repeatable): JSONL `{"id", "reply"}`, exactly one row per grounded item id; extra keys, missing, unknown or repeated ids are refused. `name` is lower case `[a-z0-9-_.]`. The first one is the baseline for the deltas. Every model must have been given the same rendered prompts (`cx_voice.common.rag_prompt`, documents in the last user message); generation is `swift infer` through `cxv queue` (M4).

## Run

```bash
uv run cxv eval grounded --eval eval-grounded-v1.jsonl \
  --replies plain=plain.jsonl --replies grounded=grounded.jsonl --name pilot
# a file that is not the final eval of record (provisional, superseded, unregistered, e.g. a
# synthetic smoke file) is refused unless you add --allow-provisional; the report is then marked
# add the judge (Claude subscription; CXV_JUDGE_MODEL set, `claude` logged in):
uv run cxv eval grounded ... --judge --judge-limit 100 [--judge-model grounded]
```

The eval file is looked up in the freeze index (`$CXV_RUNS_DIR/freeze/`, spec §2.4): by the `E` of its name `eval-grounded-v<E>.jsonl`, then by sha256 within that key. The G.7 smoke runs use unregistered synthetic files, so they pass `--allow-provisional`; the JSON then has `eval_freeze.status: unregistered` and the Markdown opens with `PROVISIONAL EVAL (unregistered): not the eval of record`. An unreadable index always refuses (exit 3).

Writes `reports/eval/grounded-compare-<name>.md` and `.json` (`--out-dir` to change). Input files are recorded by name and sha256 only.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Report written, every model passes the hard limits |
| 1 | Error; also a Claude usage-limit pause (`status: paused_usage_limit`): re-run the same command later, stored verdicts are reused |
| 2 | Report written, a model fails a hard limit (`raw_url`: any raw URL in a reply; `bad_link`: a placeholder that does not resolve, see below; `empty_render`: the reply renders empty even with a url for every linkable chunk). **Typer usage errors (unknown option, missing `--eval`) also exit 2**: check stdout for the JSON result before reading 2 as a gate failure |
| 3 | Refused: unreadable or incomplete inputs, a MultiDoc2Dial answer/abstain item without a domain, `--judge-limit` or `--judge-model` without `--judge`, no judge model, `claude` not logged in |

## Reading the report

- **Hard limits** (both max 0 items, module constants in `grounded_l1.HARD_LIMITS`; ADR-018 amendment 5, task G.7 link eval). Both run on the RAW reply, never the rendered one. The old `url_provenance` limit and the `url_rate` / `unprovenanced_url_rate` metrics are gone (reports from before this change are stale, see below).
  - `raw_url`: a reply writes no raw URL (one per whitespace-separated token; bare domains such as `ssa.gov` and shorteners such as `bit.ly` count), not even a shown chunk's url: the model links only with `{{link:n}}`.
  - `bad_link`: `link_problems(reply, rag_context, links_allowed=True)` returns `malformed_link` (`{{ link:1 }}`, `{{link:0}}`, `{{link:n}}`, glued to text such as `{{link:1}}/extra`), `unresolved_link` (`n` beyond the shown chunks) or `link_not_linkable` (`n` names a chunk that is not linkable). Nothing else is hard (ADR-018 amendment 5 item 8): a link on an `abstain` / `small_talk` item (`links_not_allowed`) is a `link_absent_rate` miss, counted in the informational `links_not_allowed_rate`; more than 2 links is the soft `too_many_links_rate`, no limit. A link on a small-talk item shows no chunk, so its `n` is also `unresolved_link` (hard). The report lists the items per problem (`by_problem`); `bad_link.count` sums problem codes, not placeholders.
  - `empty_render` (G.10, max 0): the rendered reply is not empty. Eval renders the reply against copies of the chunks where a linkable chunk without a url gets a stand-in url (`stand_in_chunks`, never reported), so `Here's the link: {{link:2}}` on a MultiDoc2Dial chunk passes (offline it would render empty only for want of a url) while a reply of only an unresolved, not-linkable or malformed link, a raw URL, or nothing fails. The plain `empty_reply` render flag stays information (it fires offline on that same reply). Serving and the UAT app never send an empty message (spec 2.2).
  - Replies carry no citation markers: a stray `[1]` is not a hard-limit failure but is counted (`bracket_marker_rate`, soft). `raw_url_rate` and `bad_link_rate` are the same limits as rates over all items.
- **Links** (L1, soft, each with its applicable count in the report as `hits/applicable`):
  - `link_present_rate`: of the `answer` items whose **main supporting chunk** (`main_supporting_position`, the rule that builds the targets) is linkable, the share whose reply holds at least one well-formed `{{link:n}}`. Whether `n` is correct is `bad_link`, not this rate.
  - `too_many_links_rate`: items with more than 2 links over all items (soft, no limit). `links_not_allowed_rate`: `abstain` / `small_talk` items with a link, over those items (information).
  - `link_absent_rate`: of every other item (an `answer` item whose main supporting chunk is not linkable or that has none, every `abstain` item, every `small_talk` item), the share whose reply holds no `{{link:n}}`.
  - With no applicable item a rate is `n/a` (`null` in the JSON, `0/0` in the report), never 0 or 1; its delta is `n/a` too.
  - Render flags (information only, per `render_links` flag over all items: `raw_url`, `malformed_link`, `unresolved_link`, `link_not_linkable`, `link_no_url`, `too_many_links`, `empty_reply`). With MultiDoc2Dial a linkable chunk stores no url, so `link_no_url` is expected on EVERY link and render does not count against the model; the model's duty is resolution (`bad_link`). Render flags have no delta and no limit.
  - The behaviour classifier reads a well-formed placeholder as content, like a URL (a digit-free word): a link-only reply or "Hi there! {{link:1}}" is an `answer`, and a hold plus a link is a `hedged_answer`, not an `abstain`.
- **Behaviour**: `abstain` = a reply that only says the documents do not cover the question, with at most a caution, a pointer to the support team or a question (`says_not_covered`: every clause must be one of these), or a hold / check / escalation phrase and nothing else; `hedged_answer` = such a phrase plus content, wrong on abstain items. Content is a URL, a digit, a caveat (anywhere, asks included), or a piece that is not excused. Excused pieces: hold phrases; asks and requests for the customer's details ("May I have your name?", "I'll need your account ID and order ID", per clause, also without a `?`); whole filler, empathy, small-talk and reaction pieces with fixed tails and a form of address ("Thanks Maya.", "Just a moment, Mr. Okafor.", "I'm sorry to hear about that."); echoes of the customer's words; and the agent's own process ("I'll write up a report", "Let's see what we can do") unless it states a remedy or refusal ("I can generate a new one", "I can't waive the fee"). Any other statement, imperative or fragment is content (fail closed: "The office closes at noon."). A question that is not an ask is content only through an assertion, an instruction or an offer ("You qualify, right?", "Did you know the fee is waived?", "Could you try renewing online?", "Would you like me to issue a refund?"). `small_talk`; `answer`; `empty`. Rules and the hand audit (on ABCD, a removed source, not repeated on current data; `hedged_answer` precision 80/100, `abstain` 99/100): `src/cx_voice/eval/grounded_l1.py`. Run the references as a model to see the classifier's own error rate.
- **By domain**: abstention accuracy per MultiDoc2Dial domain, with Wilson 95% intervals. A large gap between domains is the domain shortcut of ADR-018.
- **Judge** (fail closed): rates and means over the sampled items, a failed verdict counted as not faithful and 1/5; the valid-only value is in brackets. `faithful` asks whether claims are backed by any shown document; a claim made with a `{{link:n}}` must be backed by document `n`. The judge sees `Document n` (with `(linkable)` on a linkable chunk) and never a url; a placeholder is not a claim and does not lower `human_likeness`, a written-out URL is an unbacked claim. The rubric changed in G.10 and again with the written replies (sha256 `06749620...`, was `901339a8...`): do not compare L2 scores across a change. It is stricter than before (a claim next to `{{link:n}}` must be backed by Document n), and verdicts judged under the old rubric are in another `judge-<digest>` store, so they are not reused. There is no per-citation field any more. Not a gate judge (ADR-016).
- **Deltas**: paired bootstrap over items, 2,000 resamples, seeded; `*` when the interval excludes 0.

## Smoke report refresh (G.9)

`reports/eval/grounded-compare-smoke.{md,json}` were regenerated on 2026-12-11 with the current code, `--no-judge`, from the G.7/G.8 smoke inputs (eval file sha256 `64c7ecd9...`, three synthetic replies files: `oracle`, `oracle_cited`, `bad`). The old `url_provenance` / `url_rate` fields are gone; the report shows the hard limits `raw_url` / `bad_link` and the link rates. The inputs are not committed (they sat in a session scratch directory), so a later refresh needs them rebuilt. The synthetic replies carry no `{{link:n}}`, so the link rates are 0% / 100% by construction. The L2 section is not re-run: it needs judge calls and the rubric changed in G.10 (sha256 `901339a8...`). A real comparison needs replies from the plain and grounded models over `eval-grounded-v2`.
