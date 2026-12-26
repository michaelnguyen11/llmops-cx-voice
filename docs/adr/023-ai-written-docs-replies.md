# ADR-023: Practice replies written by Claude from OPSWAT's public documentation

- **Status:** Accepted (2026-12-27). Contract change; owner approval 2026-12-26 ("yes, all five": allow training on AI-written replies that come from OPSWAT's public documentation, and publish and approve dataset v7 with them for trial training only).
- **Date:** 2026-12-27
- **Serves:** task 1.6 (FR-D1, FR-D9). Changes decision 1 of ADR-018 for one source.

## Context

The model will answer customers of OPSWAT, but no row of dataset `v6` mentions an OPSWAT product: its voice rows are public tickets of other vendors. Real OPSWAT conversations are not available yet (they need permission and redaction).

Until now a target was real human text, or one of the 115 owner-approved replies of `resources/written_replies.yaml` (ADR-018 amendment 7).

## Decision

1. **New source `opswat_docs`**, role `voice`. A row is a customer message and a reply, both written by Claude from one page of OPSWAT's public knowledge base, and checked against that page by a second Claude call.
2. **The page is in the prompt.** The customer message is rendered with `cx_voice.common.rag_prompt`: the page, and one page about something else, in seeded order. A small model trained to state product facts it cannot see learns to make them up. It must learn to read them instead, as it will when it is served with document search. The strict review (`data.review`) also refuses a reply whose facts are not in the prompt. It and the scorer read 4,000 characters of a turn, so the loader refuses a longer one.
3. **Some questions have no answer on the page.** The reply then says so and does not guess.
4. **The rows are marked as AI-written:** licence `LicenseRef-opswat-docs-ai-written`, source `opswat_docs`, and `written_by` and `human_reviewed` for each example in the source file. They are never described as human replies, and they never become voice items of the frozen eval set, whose references the L2 gate reads as human. `cxv eval select --reference human` refuses a selection that holds them, and a selection leaves them out unless it is built with `--ai-written`. A comparison against them measures agreement with Claude, not human-likeness.
5. **Public pages only.** A page is used only when `www.opswat.com/docs` serves it without signing in.
6. **The text is not in git.** The examples and page texts are one file in the private dataset repo (`sources/opswat-docs.jsonl`), read at a pinned commit.
7. **All examples of a page share a split** (`meta.dialogue_key` is the page's address).
8. **They pass every rule the other voice rows pass:** redaction, scoring, strict review, target rules.
9. **System prompt:** the serving one (`OPSWAT`, `web chat`), through `resources/source_context.yaml`.

## Consequences

- The replies hold no `{{link}}` and no OPSWAT address: the loader refuses them, because the plain rows carry no `rag_context` to check a link against. Other addresses are allowed when they are the answer, such as the hosts a firewall must allow.
- `check_student_system` refuses models trained on `v6` or earlier, although the serving prompt is the same text. They are trial models and are not served.
- `student_system_sha256` changes, so the rows need a new dataset version and a new eval version, and models trained on `v6` or earlier are compared across datasets only with the explicit option for it.
- Rows trained this way are for trial training. Someone at OPSWAT must read a sample before a model trained on them answers customers.
- The documents hold the page's own "open a support case" paragraph, and the reply does not repeat it: the assistant is the support channel.
- The plain rows carry no `rag_context` column: the documents are part of the message text. A new prompt layout needs a rebuild from the source file, as for the grounded rows.
- Pages change. The file records when each page was read; a refresh is a new file commit and a new dataset version.
