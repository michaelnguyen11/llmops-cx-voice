# ADR-020: Host-side serving output filter that reuses the L1 and brand-swap detectors

- **Status:** Proposed (2026-12-18)
- **Date:** 2026-12-18
- **Serves:** task 5.3 (new); NFR-3, FR-P3, FR-U1/U2, FR-E1. Builds on ADR-013 (ms-swift owns serving) and ADR-018 amendment 5 (`render_links`).
- **Design note:** [docs/design/serving-output-filter.md](../design/serving-output-filter.md)

## Context

Training filters (v3f secret asks, v3h contact targets) lower the rate of replies that ask for a PIN or password or recite contact details, but they cannot make it zero, and the R4 brand-swap run failed G1 mostly on invented phone numbers. ms-swift serves the model (`swift deploy`), so nothing of ours runs inside the engine. The only consumer in Phase −1 is the UAT app (task 6.1, not built yet).

## Decision

1. A pure function `cx_voice.eval.output_filter.filter_reply(reply, grounding) -> FilterResult`, called by the host-side caller of the OpenAI-compatible endpoint (the UAT app, later any proxy) **after** `links.render_links`. No serving-engine code; no `swift`/`vllm` import.
2. Detection reuses the gate detectors: `eval.secret_ask` (L1 hard limit), `eval.brand_claims` URL / phone / email (G1, v3h), `schemas.url_spans` (grounded `raw_url`). Small public span APIs are added to those modules; the existing functions are rebuilt on them.
3. Allowlist = the grounding of the request only: system message, every conversation message (assistant turns as delivered, i.e. filtered), and each chunk's title, content and url. No static list in `of-1`.
4. Replacement: a secret-ask sentence becomes one fixed verification ask (name, company email, account or licence ID); an ungrounded phone or email drops its sentence; an ungrounded URL token is removed with `render_links`' lead-in tidy; an empty result becomes a fallback sentence. No visible masks.
5. Gates stay on raw replies. The filtered view is reported with the same metric names under `l1.filtered.*` and the derived brand-swap variant `serving_filtered`, plus a filter invariant check that blocks a filter version, not a model.
6. Logging is counts and rule names only (`cxv.filter.*` trace tags, `filter.*` metrics), never removed text.

## Alternatives

- Filter inside `swift deploy` (plugin, logits processor, template): serving-engine code in the swift image; violates ADR-013 and the CLAUDE.md rule.
- Gate on the filtered output: hides model defects behind a filter with known misses; G1 would no longer test contact inventions. Left as an owner option.
- Visible masks such as `[phone removed]`: confusing to customers, tells a tester what was caught.
- A static OPSWAT contact allowlist: lets the model recite from memory what G1 and v3h treat as invented. Left as an owner option.

## Consequences

- **WS C (eval):** span APIs in `brand_claims` and `secret_ask` (results of existing functions unchanged, pinned by their tests); `serving_filtered` and `secret_ask_rate` in the brand-swap report; `l1.filtered.*` in L1 and grounded L1.
- **WS D (serve):** owns `output_filter.py` and its tests (task 5.3). `deploy/serve/` and `configs/serve/` are unchanged.
- **WS E (UAT):** 6.1 calls `render_links` then `filter_reply`, shows the filtered text, stores filtered history; 6.2 adds the trace tags; 6.3 marks drafts the filter changed.
- **WS A, B:** none. No dataset, swift config or retrain.
- **Contracts:** none. `common/schemas.py` and `common/config.py` are unchanged; `FeedbackRecord.flags` is already a free list and the filter fields live on traces.
- **Risk:** false positives on `.app` / `.io` file names, loopback console URLs and password-change walkthroughs (design note section 9); measured, owner decisions listed in section 10.
