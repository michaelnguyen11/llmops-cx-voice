# ADR-018: RAG-grounded voice training (provisional prompt layout)

- **Status:** Accepted
- **Date:** 2026-12-09
- **Serves:** tasks G.1–G.8; FR-D1, FR-D6, FR-D9 (rows and lineage), FR-E1 (L1 URL provenance check)
- **Amended:** 2026-12-09 (1), 2026-12-10 (2), 2026-12-10 (3: links, no citations; supersedes decisions 2 and the `[n]` parts of 1 and 4)

## Context

Production Ozzy answers with RAG: retrieved DevHub chunks are put in the prompt and the answer cites them as `[1]`, `[2]`. The Phase −1 voice model (ADR-012) is trained on conversations with no documents, so it never learns to answer from docs, cite them, or say "let me check" when the docs do not cover a question.

Constraints:

- The production OSCAR prompt layout is not known yet (owner: "decide later").
- ABCD, the main voice corpus, has no public guideline text: its guideline Google Doc returns 401, and `kb.json` / `ontology.json` hold no prose.
- `EvalItem.context` already means the conversation (spec §2.4).
- Production rag (`/search/mop`) today returns only `{title, url, content}` per chunk: no tags, ids, domain or dates.

## Decision

1. **A second, grounded voice run** next to the plain voice baseline. Grounded rows carry retrieved chunks (`rag_context`), a `variant` (`grounded`, `not_covered`, `small_talk`) and the retrieval lineage (`retrieval`). Targets are always real human agent text. Claude only labels and scores; it never writes a target. (Until amendment 3 it also inserted `[n]` markers.)
2. **Citations, no URLs.** *Superseded by amendment 3 (links only by copying a shown chunk url, no `[n]`).* The model cites `[n]` (the 1-based chunk position) and never writes a URL; the app renders links from chunk metadata, and only when a url exists. The contract enforces it on SFT targets (`URL_RE`, `CITATION_RE` in `cx_voice.common.schemas`), and `strip_citations` gives the original agent reply back exactly.
3. **Docs in the student prompt.** The chunks sit in the student view, so the OPSD teacher sees them too (its `teacher_prompt` contains the last user message, which holds the docs). Only the persona stays hidden.
4. **Provisional layout.** Rendering lives in one module, `cx_voice.common.rag_prompt`, template `provisional-last-user-v0` (`PROVISIONAL = True`): docs in the last user message before the customer text, `[n] <title>\n<content>` per chunk, wrapped in `<documents>`, no url or date shown. *Amendment 3 replaces it with `provisional-last-user-v1` (no `[n]`, a `URL:` line when the chunk has a url); still provisional.* It stays provisional until the owner confirms OSCAR's production layout. Rows keep the raw `rag_context`, so a layout change means rendering again (a new dataset `vN` and a retrain), never labelling again. Every build and run records `template_info()` (id, sha256, provisional).
5. **Corpus.** The Phase −1 grounded corpus is MultiDoc2Dial (public docs plus real human agent replies). ABCD supplies `small_talk` and `not_covered` targets (real agent turns). New source role `grounded`: read only by the grounded build, never mixed into the plain voice files.
6. **Licence.** MultiDoc2Dial is recorded as Apache-2.0 from the Hugging Face card `IBM/multidoc2dial` (revision `1108a96`). The data zip contains no licence file, so the licence is **card-only** and must be re-checked before any non-internal use. The data config has no licence-note field, so this is a comment in `configs/data/grounded-pilot.yaml`; the dataset card (later task) carries it.
7. **Field name.** `rag_context` on every row type (SFT, OPSD, eval), because `EvalItem.context` exists. The owner may rename it in review.
8. **Chunk contract.** `RagChunk` follows OSCAR data-service contract v3 names (`id` = `documentId`, `doc_id`, `chunk_index`, `source_system`, `knowledge_domain`, `tags`, `last_updated` = last export time, `ingested_at`); only `id`, `title` and `content` are required. Without a backend id, `id = chunk_id_fallback(url, title, content)` (first 16 hex of `sha256(url\ntitle\ncontent)`). `RetrievalRecord` records backend, index, query, the k used, the call time (with a timezone), filters, `access_mode`, `filled_fields`, and the chunk ids retrieved, added as distractors and removed for `not_covered`, plus access-safety drops by reason.
9. **Wire format.** ms-swift loads JSONL with the Hugging Face `json` builder, which infers one schema from the first chunk of the file; nested chunk/record objects with varying keys (or a column that is null throughout the first chunk) fail the cast. In published JSONL, `rag_context` and `retrieval` are compact JSON strings (sorted keys); in Python they stay typed models and accept either form on input. Grounded rows always write the same key set (`jsonl_dict`), with `small_talk` writing `"[]"` and `"null"` as strings. A CPU test loads a heterogeneous file with `datasets` and a tiny chunk size.

### Access safety (hard rule)

Training data never contains a restricted chunk.

- The `oscar_rag` backend calls only `/search/mop` (fixed public-only, global identity; the config requires `https` and a path ending in exactly `/api/v1/rag/search/mop`, with no query string or fragment) and never sends `metadata_filters` that widen access. On `/search/mop` the guarantee is the endpoint's identity, recorded per row as `retrieval.access_mode: mop_public_only`.
- Whenever tags are present, a chunk is dropped if any tag is in `deny_tags` (`hr-private`, `finance-private`, `manager-private`, `leadership-only`, `intern`, `new-hire`, `status:Draft`, `status:Archived`) or starts with a `deny_tag_prefixes` entry (`sensitivity:`, `ownerscope:`, `location:`, `region:`) and is not in `allow_tags` (`sensitivity:public`, `location:global`, `region:global`). `sourceSystem == crm_catalog` is dropped (`deny_source_systems`). Matching is case-insensitive (casefold on both sides).
- The lists can only get stricter: the deny lists must contain their defaults, and `allow_tags` must be a subset of its default. A config that widens access is a config error.
- `require_tags` (default `false`, because `/search/mop` returns no tags today): when `true`, a chunk without tags is dropped (fail closed), for a future endpoint that is supposed to return tags.
- Chunks are deduplicated by `doc_id` (newest `ingested_at` wins) when present, and always by `id`.
- Contract and config shape: G.1. Implementation: G.2.

### Domain-shortcut risk

If every grounded row is gov-services (MultiDoc2Dial) and every `not_covered` or `small_talk` row is retail (ABCD), the model can learn domain → behaviour instead of docs → behaviour. Mitigation (G.4):

- Most `not_covered` rows are MultiDoc2Dial customer turns with their supporting chunks removed, keeping only irrelevant chunks; the target is a real, generic ABCD hold turn picked to fit, with no product nouns.
- Some ABCD-native `not_covered` rows are kept.
- `small_talk` rows come from both domains.
- A few ABCD rows carry irrelevant chunks.
- Abstention accuracy is reported by domain in G.7.

## Alternatives considered

- **Wait for the production layout.** Rejected: it blocks the pilot; storing raw chunks makes the layout cheap to change later.
- **Docs in the system message.** Rejected for now: the §2.6 system prompt is shared and hashed; changing it per row would break `check_student_system`. Equally provisional either way.
- **Docs only in the teacher prompt (privileged).** Rejected: production shows the docs to the answering model, so the student must learn to use them.
- **ABCD as the grounded corpus.** Rejected: no public guideline prose to retrieve from.
- **Name the field `context`.** Rejected: collides with `EvalItem.context`.

## Consequences

- **Contracts (G.1).** Grounded JSONL columns are JSON strings (decision 9), so readers parse them (the models do it on input). `Source` gains `multidoc2dial`; the `Conversation.conversation_id` pattern now allows digits in the source prefix (`^[a-z0-9_]+:.+$`), which `multidoc2dial` needs. `SFTRow`, `OPSDRow` and `EvalItem` gain optional grounded columns; plain rows are unchanged. `DataConfig.grounded` is optional and left out of the dump when absent, so existing `data_config_hash` / `run_config_hash` values (and the golden test) are unchanged. New role `grounded`; `load_all` skips it.
- **Data (A, G.2–G.4).** Retriever backends, the grounded builder and the access-safety filter use the contract above; `min_grounded_share` refuses a build with too few grounded rows.
- **Training (B).** A grounded SFT and OPSD run on the grounded `vN`, compared against the plain voice baseline.
- **Eval (C, G.7).** Grounded eval items carry `expected_behavior`; L1 adds citation and no-URL checks (reusing the schema helpers) and abstention accuracy by domain. (Amendment 3: one `url_provenance` check instead.)
- **Serving.** Requests render chunks through the same module and must match the template sha256 the model was trained with.

## Open items

- **Production layout:** the owner confirms OSCAR's layout; then a new template id, dataset `vN` and retrain.
- **Train/serve gap:** production rag returns the top 20 chunks of up to 1,024 tokens each (about 20k tokens), and the agentic mode merges per-source sub-agents, so what the answering model sees is unknown. The pilot trains with a capped k (`retriever.top_k`, default 3, max 5) and records k per row. Measuring the real production k is open.
- **Phase 0 retrieval:** either a richer `/search/mop` response (tags, `docId`, `updatedAt`) or a different endpoint. An owner and rag-team decision.
- **Licence:** re-check MultiDoc2Dial's licence (card-only) before any non-internal use.

## Amendment 1 (2026-12-09): mix planner, supply share, small-talk pool (G.4 review B1/B2)

Context: the first mix planner chose the largest total N that fit every variant's pool, so scarce small talk capped the whole build (G.6 saw about 3.6k rows and a grounded share of about 0.07), and `min_grounded_share` was measured on rows written, so a cap elsewhere could fail the gate.

Decision:

- **Weights are targets relative to grounded.** Every grounded candidate becomes a row. `target(v) = round(w_v / w_grounded × n_grounded)`; each other variant gets `min(target, available)`. A grounded-eligible turn is never moved to `not_covered` (that would trim grounded). `not_covered` stays at least 70% MultiDoc2Dial (ABCD-native rows only while that holds). The grounded manifest and report show available, target, planned and realised counts and shares side by side.
- **`min_grounded_share` is measured on supply**: grounded candidates (labelled, at least one `supports` chunk, all claims supported, passing the other target rules) / eligible turns, over the labelled splits among train and dev (train only until dev is labelled with `--label-splits`). The manifest also records the projected share (candidates / labelled eligible turns).
- **Small-talk pool.** De-macro-flagged agent greetings and thanks may be `small_talk` targets (only there): they are real agent text and template-like by nature. Identical exchanges stay capped at 3 per split. On the pilot sample (all conversations; small talk needs no labels), train small-talk supply is 3,113 at cap 3, 3,657 at cap 10 and 3,924 at cap 25 with macros, and 636 / 644 / 659 without. With the projected grounded supply (~0.74 of 24.6k eligible train turns, ~18k rows) and about 1k `not_covered` rows, cap 3 already puts small talk at about 14% of rows (target: at least 10%), so the cap stays 3 (least template repetition).
- **Empty grounded eval.** A full build never writes or freezes an empty grounded eval file (eval turns not labelled): skipped, warned and counted.

`GroundedConfig` is unchanged: the knobs are module constants in `cx_voice.data.variants`.

Consequence: with only non-grounded-eligible MultiDoc2Dial turns and the 70% rule, `not_covered` falls short of its target (about 4% of rows on the sample instead of 20%). Resolved by amendment 2.

## Amendment 2 (2026-12-10): convert grounded-eligible turns to not_covered (owner decision, option (a))

Decision (owner, 2026-12-10: "do as your recommendation", option (a)):

- When the MultiDoc2Dial turns that cannot be grounded rows are too few for the `not_covered` target, grounded-eligible MultiDoc2Dial turns are converted: their `supports` and `partial` chunks are removed (`retrieval.removed_ids`), only chunks labelled `irrelevant` from other articles are shown (or cross-domain fillers), and the target is a real generic ABCD hold turn. The real agent reply answers the question, so it is never the target.
- Reading of the owner's rule: a converted row meets the existing `not_covered` rules (no supporting chunk shown, the target is a hold) with a real ABCD hold as the target, because no MultiDoc2Dial answer is a hold, so "only turns whose real reply is valid for `not_covered`" would match nothing.
- Only turns whose `not_covered` candidate exists under the existing rules qualify: the customer turn is a question or request, it has factual claims and a `supports` chunk, and the shown chunks are found and fit the length cap.
- The planner converts the fewest turns that meet the target, with targets recomputed on the grounded rows that remain. Grounded is trimmed only by converted turns.
- `not_covered` stays at least 70% MultiDoc2Dial; ABCD hold rows fill at most the other 30%.
- Converted turns are spread over the MultiDoc2Dial domains in proportion to grounded supply (largest remainder, capped by each domain's convertible turns), and picked within a domain by seeded order, preferring turns that still show a same-domain `irrelevant` chunk over filler-only ones (G.4 follow-up, architect review of PR #39). Turns whose earlier agent turns already cover at least half of the real reply's content words are not converted (the conversation already answered); both effects are in the manifest and the report. The domain × variant table therefore keeps the grounded domain mix.
- The grounded manifest (`converted`, `mix.*.converted`) and the report show converted counts by split and domain. `min_grounded_share` is re-checked after conversion: grounded supply minus converted turns, over eligible turns.
- Pilot sample (300 labelled train turns): 32 of 171 convertible turns were converted (dmv 9, ssa 8, studentaid 6, va 9). Train rows went from grounded 201 / not_covered 11 / small_talk 67 to 169 / 56 / 56; the `not_covered` target is met with 71% MultiDoc2Dial rows. The projected full build is about 0.62 × 24.6k ≈ 15k grounded rows and 5k `not_covered` rows. Small talk stays at its cap-3 supply of about 3.1k rows (about 13% of rows), so the amendment 1 cap holds.

## Amendment 3 (2026-12-10): links only by copying a shown chunk url; no citation markers (G.8)

Owner decision, 2026-12-10, in their words: **"if the chunks have citation url, then use it. If they don't have, then use no links"**.

It replaces two fixed decisions above: "the model cites `[n]`" (decision 2, the `[n]` parts of decisions 1 and 4) and "the model never writes URLs" (decision 2).

Context, measured on the full-train no-cite mix (main at cd05dcb, all 24,552 labelled train turns): 14,107 grounded train rows, 12,028 with exactly one supporting chunk and 2,079 with several, and **0** shown chunks with a url (MultiDoc2Dial has none). Most rows would have carried a single `[1]`-style marker, and no row could have shown a link.

Decision:

1. **No inline citation markers.** Targets are the real agent replies, unchanged; nothing is inserted. The G.5 citation stage is removed (`cx_voice.data.cite`, `resources/citation_rubric.md`, `--cite-limit` / `--cite-all` / `--no-cite`, the manifest `cite` section, the `--no-cite` -> `--no-publish` coupling). A build is a pilot only through `--limit`, `--score-limit` or `--label-limit`; a `--label-all` build is a full build.
2. **A link only by copying a shown chunk's url verbatim; a chunk without a url gets no link.** Contract (`cx_voice.common.schemas`): `urls_in(text)` (one URL per whitespace-separated token with a `URL_RE` match, bare domains included, trailing sentence punctuation dropped) and `unprovenanced_urls(text, chunks)` (URLs that are not a chunk `url` character for character). Every grounded row and eval reference of every variant must have no unprovenanced URL; this replaces the "no URL" and `[n]` range rules. `CITATION_RE`, `citation_numbers` and `strip_citations` are removed (nothing needs them). The "all chunk contents in ONE prompt message, in order" rule existed only so that `[n]` was the n-th chunk shown; it becomes "every chunk content appears in some prompt message".
3. **Build.** The `has_url` drop becomes `url_not_in_chunks`: a grounded candidate is dropped when any URL in its real reply is not the url of a chunk shown in that row (checked after the chunks are chosen). URLs are never inserted or edited. Hold and small-talk targets keep their no-URL / no-digit filters (a hold is reused with any chunks, so it can carry no chunk's url).
4. **`preexisting_bracket` is kept, renamed `bracket_marker`**, for a reason other than `[n]`: MultiDoc2Dial replies carry span-id artifacts (`"... card .s [25] Your new card ..."`, `"[65] Nothing.s [66] ..."`); re-admitting them would train the model to write exactly the citation-like markers this amendment removes. On the full-train mix the rule drops 194 replies (130 grounded rows would otherwise have kept a bracketed number). Shown chunks still contain such artifacts in their content (2,254 chunk occurrences, manifest `chunks_with_bracket_numbers`); that is prompt input, not a target.
5. **Layout `provisional-last-user-v1`** (still provisional, swappable in `cx_voice.common.rag_prompt`): one `<document>` block per chunk with a `Title:` line (left out when empty), a `URL:` line only when the chunk has a url, then the content; **no `[n]` list label**, so nothing primes markers. The persona and the student system prompt hold no citation instruction, so they are unchanged.
6. **Eval (G.7).** The `citation_validity` hard limit and its catch-all machinery are replaced by one hard limit, **`url_provenance`**: every URL in a reply must be the verbatim url of a chunk shown for that item; an item whose chunks have no url fails on any URL (this absorbs the old "no URL" limit). Soft rates: `url_rate` (any URL) and `bracket_marker_rate` (a stray `[1]`). The behaviour classifier keeps its rules; citation-like markers are no longer stripped or counted as content, and a URL counts as content in a hold reply. On all 95,129 raw ABCD agent turns, the 200 hand-audited hold turns and the 29,302 MultiDoc2Dial agent turns no class changes, so the hand audit stands. The L2 field `unbacked_by_cited_chunk` is removed; `faithful` stays (a link is a claim, backed only when it is a shown document's url, and the judge sees each document's url).
7. **Config hash.** No config field changes (`GroundedConfig` never had cite settings), so `data_config_hash` / `run_config_hash` and the golden test are unchanged.

Consequences:

- **The pilot never sees a link.** MultiDoc2Dial has no urls, so no pilot prompt shows a `URL:` line and every pilot reply with a URL is dropped (98 grounded candidates on the full-train mix). The pilot model cannot learn link copying; that needs Phase 0 OSCAR / `/search/mop` data, which returns `{title, url, content}`.
- **Risk: the model invents links.** The base model can write URLs from pretraining, and the pilot never shows it one to copy. The eval hard limit `url_provenance` catches it: on every MultiDoc2Dial item any URL fails. Watch `url_rate` and `bracket_marker_rate` on the first grounded run.
- **Rows.** On the full-train mix the G.8 rules give the same rows as before (14,107 grounded / 4,699 not_covered / 3,113 small talk; the same ids, targets, chunks and licences): `has_url` 115 + `preexisting_bracket` 191 become `bracket_marker` 194 + `url_not_in_chunks` 98, and 14 URL replies are now counted under an earlier reason (no claims, no supports, unsupported claims) because the URL check runs after the chunks are chosen. Only the rendering changes: at most 130 characters per row, inside the G.6 `max_length` headroom.
- **New dataset version.** The layout change re-renders every grounded row and eval item: a new `vN`, a new grounded eval `E`, and a retrain. Nothing is relabelled.
- **L2 verdicts.** The rubric and judge prompt changed, so stored G.7 verdicts do not carry over; the smoke report's L2 section is marked stale until the judge is re-run.
- **Workstreams.** Data (A): drop rules and manifest `urls`, `supports_per_grounded_row`. Training (B): no config change. Eval (C): `url_provenance` replaces two hard limits; M4 wires it into `cxv gate`. Serving/UAT: render with `provisional-last-user-v1` and show the model's links as written (they are verbatim chunk urls by the eval rule); the app no longer maps `[n]` to links.

Alternatives considered:

- **Keep `[n]` and let the app render links.** Rejected by the owner decision.
- **Insert a chunk's url into the target when the reply uses that chunk.** Rejected: targets stay real human text, and there are no urls in the pilot data anyway.
- **Drop `bracket_marker` too (re-admit 194 replies).** Rejected: it would teach `[n]`-like markers (decision 4).
- **Keep the `[n]` list label in the layout without markers in targets.** Rejected: numbered documents prime the model to cite by number.

## Amendment 4 (2026-12-10): option C re-split for validation and test (owner decision, G.9)

Owner decision, 2026-12-10: "go with option C for validation/test". MultiDoc2Dial's own dev / eval turns (about 2,800 eligible agent turns) are unlabelled, and labelling them is not wanted. Instead:

1. **A seeded 10% of whole, already-labelled train conversations leaves train**: 5% becomes validation (`dev`), 5% the test split (`eval`). Config: `data.grounded.resplit: {from: train, dev: 0.05, eval: 0.05, seed: 42}` (`ResplitConfig`, contract change in this PR; the spec section 3.4 is updated with it). Selection is by whole conversation (all conversations sharing a `dialogue_key`, including ones without an agent turn, form one unit that moves together and is counted under one domain, so neither a cross-domain key nor a no-agent member can leave a moved dialogue partly in train), per domain (each domain keeps its 5% / 5%), ordered by `sha256(seed, split key)`, so it is deterministic and independent of input order.
2. **The corpus's own dev and eval conversations are unused.** With `resplit` set they are not retrieved, labelled or built (reported as `resplit.unused_by_original_split`). The built `dev` and `eval` grounded rows come only from the moved conversations. Split names stay `dev` / `eval`; a rename comes later.
3. **Same planner and mix.** Each split is built by the G.4 planner at 60/20/20; ABCD hold and small-talk rows come from the matching ABCD split (plain `data.split`); answer-in-context exclusion and conversion (amendment 2, option (a)) apply per split as before. The test file `grounded/eval/eval-grounded-vE.jsonl` is frozen like the plain eval file (`FrozenEvalError` on different bytes); a changed split plan means a new eval version `E`.
4. **Labels are read from the store, not requested.** A moved conversation keeps its `conversation_id` and turn numbers, so its label `custom_id` (`custom_id_for(conversation_id, turn)`) and prompt text are unchanged; the split is not part of either. The label stage only visits conversations whose assigned split is in `--label-splits`, so a build with `resplit` must pass `--label-splits train,dev,eval` (the default, train only, would skip the moved conversations and leave dev empty). This is enforced: `label_guard` refuses with exit 3 when labelling is on and `dev` or `eval` is missing. With the judge cache holding the verdicts, this is a lookup. `min_grounded_share` is measured over the labelled train and dev splits, as before.
5. **Config hash.** `data_config_hash` / `run_config_hash` change for every config that has a `grounded` block (the dump gains `resplit: null`, or the block); the golden fixture (`tests/fixtures/configs/data.yaml`) has no `grounded` block, so `GOLDEN_HASH` and `RAW_GOLDEN_HASH` do not change. The retrieve stage cache key changes only when `resplit` is set.

Known risk (accepted by the owner): **doc_id overlap.** Validation and test conversations are split from train by conversation, not by document, so the same government articles (and the same sections) appear in train. A dev / eval score on a moved conversation therefore partly measures recall of documents the model saw in training prompts, and is optimistic compared with unseen documents. Measured on the full build (manifest `doc_overlap`): all 240 dev documents and all 250 eval documents also appear in train (100%). The same overlap already existed between the corpus's own splits (the report's `doc_id overlap` table). It is a known limit of this pilot; do not read dev / eval grounded scores as generalisation to new documents. A document-level split would remove the overlap but cut the labelled data further; revisit when OSCAR data (Phase 0) is available.

Consequences: the dev / eval grounded rows are about 5% each of the labelled train conversations (measured: 1,317 dev and 1,305 eval labelled turns, giving 1,176 dev rows, 706 / 235 / 235 grounded / not_covered / small_talk, and 1,186 eval items, 712 / 237 / 237, after the 60/20/20 mix); train shrinks by about 10% of its conversations; the 2,800 unlabelled original dev / eval turns stay unused.
