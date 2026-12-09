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
