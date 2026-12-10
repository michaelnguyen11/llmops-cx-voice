# ADR-018: RAG-grounded voice training (provisional prompt layout)

- **Status:** Accepted
- **Date:** 2026-12-09
- **Serves:** tasks G.1–G.7; FR-D1, FR-D6, FR-D9 (rows and lineage), FR-E1 (L1 citation checks)

## Context

Production Ozzy answers with RAG: retrieved DevHub chunks are put in the prompt and the answer cites them as `[1]`, `[2]`. The Phase −1 voice model (ADR-012) is trained on conversations with no documents, so it never learns to answer from docs, cite them, or say "let me check" when the docs do not cover a question.

Constraints:

- The production OSCAR prompt layout is not known yet (owner: "decide later").
- ABCD, the main voice corpus, has no public guideline text: its guideline Google Doc returns 401, and `kb.json` / `ontology.json` hold no prose.
- `EvalItem.context` already means the conversation (spec §2.4).
- Production rag (`/search/mop`) today returns only `{title, url, content}` per chunk: no tags, ids, domain or dates.

## Decision

1. **A second, grounded voice run** next to the plain voice baseline. Grounded rows carry retrieved chunks (`rag_context`), a `variant` (`grounded`, `not_covered`, `small_talk`) and the retrieval lineage (`retrieval`). Targets are always real human agent text. Claude only labels, scores and inserts `[n]` markers; it never writes a target.
2. **Citations, no URLs.** The model cites `[n]` (the 1-based chunk position) and never writes a URL; the app renders links from chunk metadata, and only when a url exists. The contract enforces it on SFT targets (`URL_RE`, `CITATION_RE` in `cx_voice.common.schemas`), and `strip_citations` gives the original agent reply back exactly.
3. **Docs in the student prompt.** The chunks sit in the student view, so the OPSD teacher sees them too (its `teacher_prompt` contains the last user message, which holds the docs). Only the persona stays hidden.
4. **Provisional layout.** Rendering lives in one module, `cx_voice.common.rag_prompt`, template `provisional-last-user-v0` (`PROVISIONAL = True`): docs in the last user message before the customer text, `[n] <title>\n<content>` per chunk, wrapped in `<documents>`, no url or date shown. It stays provisional until the owner confirms OSCAR's production layout. Rows keep the raw `rag_context`, so a layout change means rendering again (a new dataset `vN` and a retrain), never labelling again. Every build and run records `template_info()` (id, sha256, provisional).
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
- **Eval (C, G.7).** Grounded eval items carry `expected_behavior`; L1 adds citation and no-URL checks (reusing the schema helpers) and abstention accuracy by domain.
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
