# Serving output filter: design note (task 5.3, PROPOSED)

| | |
|---|---|
| Status | Proposed, not implemented. Decision record: [ADR-020](../adr/020-serving-output-filter.md) |
| Task | **5.3** (new, M5, workstream D, with C reviewing the detector changes) |
| Serves | NFR-3 (safety), FR-P3 (serve), FR-U1/U2 (what reviewers see), FR-E1 (L1 on what the customer would see) |
| Grounded in | [spec](../specs/specification.md) §2.2 Links, §2.6, §2.7, §5 (L1 `secret_ask`, `pii_new_rate`, brand-swap G1/G2); [architecture](../architecture/architecture.md) §3, §7.3; ADR-013, ADR-018 amendment 5 |

## 1. Problem

Before a model reply reaches a customer (or a UAT reviewer standing in for one):

- (a) phone numbers, email addresses and URLs that the model was **not given** (system prompt,
  retrieved documents, conversation) are removed. R4 (v3g) failed brand-swap G1 mostly on
  invented phones; v3h drops such targets from training (spec §2.6, "Contact details leave
  training targets"), but training lowers the rate, it does not make it zero.
- (b) a reply that asks for a password, PIN, OTP, security code or security answer is rewritten
  with a safe verification ask: name, company email and account or licence ID (owner rule
  2026-12-16, PIN asks are a hard fail).

OPSWAT's own contact details must survive **when they are in the grounding**. B2B support is the
primary role, SDR secondary (owner 2026-12-16).

## 2. Placement

```text
UAT app / OpenAI-compatible proxy (host, ours)
   │ request: messages (+ rag_context)
   ▼
cx-voice-serve: swift deploy (vLLM, swift image)   ← unchanged, ms-swift owns it
   │ raw reply
   ▼
links.render_links(reply, chunks)        ← grounded path only (ADR-018 am. 5), as today
   ▼
output_filter.filter_reply(text, grounding)   ← NEW, pure function, last step
   ▼
customer / reviewer; history stores the FILTERED text
```

**Decision.** A pure library function, `cx_voice.eval.output_filter.filter_reply`, called by the
host-side caller of the endpoint: the UAT app (task 6.1) today, and any future customer-facing
OpenAI-compatible proxy. The eval code calls the same function to score a "serving+filter" view.

Why here:

- **ms-swift owns serving** (ADR-013). A vLLM logits processor, a custom `swift deploy` plugin or
  a patched chat template would be serving-engine code in the swift image; the CLAUDE.md rule
  forbids it, and it would put `cxv` detectors inside the image. Post-processing on the host
  needs nothing from ms-swift.
- **One definition.** The module only composes detectors that already gate the model
  (`eval.brand_claims`, `eval.secret_ask`, `common.schemas.url_spans`), so eval, training filters
  (v3f, v3h) and serving share code, not copies.
- **Why `eval/` and not `common/`.** The detectors live in `eval/`. Putting the filter in
  `common/` would make `common` import `eval` (layer inversion) or move the detectors (churn in
  WS C files, every importer changes). `eval/output_filter.py` imports only the standard library,
  `common.schemas`, `common.links`, `eval.brand_claims` and `eval.secret_ask`: no numpy, no
  presidio, no `swift`/`vllm`/`trl`/`unsloth`, so the `uat` extra is enough. A test pins this
  import set (section 7).
- **After `render_links`.** On the grounded path `render_links` already strips **every** raw URL,
  a grounded one included (ADR-018 amendment 5: an invented link is never sent) and turns
  `{{link:n}}` into the chunk url. The filter runs on the rendered text, sees those chunk urls in
  its allowlist and keeps them; it never re-allows what `render_links` removed. On the plain
  voice path (no `rag_context`) the filter is the only URL guard.
- **Not a separate proxy service now.** Phase −1 has no customer-facing traffic; the UAT app is
  the only consumer. A proxy can import the same function later; no design change.

Alternatives rejected: (1) a filter inside `swift deploy` (serving-engine code, hard rule);
(2) guided decoding / banned tokens in vLLM (cannot express "not in the context", and is
serving-engine configuration with no eval counterpart); (3) rely on training alone (v3f/v3h
lower the rate; the hard limits need a last line of defence at serving).

## 3. API

```python
# src/cx_voice/eval/output_filter.py
FILTER_VERSION: Final = "of-1"   # bump on any rule or template change; recorded everywhere
FilterRule = Literal["secret_ask", "url", "phone", "email", "fallback"]

@dataclass(frozen=True)
class Grounding:
    """Everything the model was shown for this reply."""
    messages: Sequence[Mapping[str, Any]]        # the request's chat messages, system included,
                                                 # last user message as rendered (spec 2.7)
    chunks: Sequence[RagChunk] = ()              # the request's rag_context (urls are not in
                                                 # the prompt text, so they are added here)
    @property
    def text(self) -> str: ...                   # system + every message + chunk title/content/url

@dataclass(frozen=True)
class FilterResult:
    text: str                                    # what the customer sees
    changed: bool
    counts: Mapping[FilterRule, int]             # spans or sentences acted on, per rule
    secret_kinds: tuple[SecretKind, ...]         # kinds replaced (no text)
    version: str = FILTER_VERSION
    def metrics(self, prefix: str = "filter.") -> dict[str, float]: ...

def filter_reply(reply: str, grounding: Grounding) -> FilterResult: ...
```

Properties (each pinned by a test):

- **Pure and deterministic**: no I/O, no randomness, no MLflow; the caller logs.
- **Idempotent**: `filter_reply(r1.text, g) == r1` text-wise with `changed=False`.
- **Clean replies pass byte for byte** (`changed=False`, like `render_links`).
- **Invariant**: on the output, `secret_ask(text)` is False, and the url/phone detectors of
  `brand_claims.detail_flags(text, g.text)`, `schemas.url_spans` (minus grounded URLs) and the
  `contact_spans` emails find nothing that is not in `g.text`.
- **Never empty**: an output that would be blank becomes the fallback template.

Small public additions to the detector modules (WS C files, not contracts), so spans and
positions come from the gate code itself:

| Module | Addition | Existing function rewritten on top of it |
|---|---|---|
| `eval.brand_claims` | `invented_spans(reply, context_text, categories=("url", "phone")) -> list[DetailSpan(category, start, end)]`; `email_spans(text)` | `detail_flags`, `contact_spans` (same results; tests unchanged) |
| `eval.secret_ask` | `secret_ask_spans(reply) -> list[AskSpan(start, end, kinds)]`: sentence ranges in the **original** text (offset map through `_normalise`, so a bulleted ask "I need:\n- name\n- PIN" covers all its lines) | `secret_asks` (equal kinds on the whole `test_secret_ask` corpus) |
| `common.links` | `remove_span(text, start, end) -> str`: today's private `_remove` (lead-in tidy) made public | `render_links` (unchanged) |

## 4. Detection rules and allowlist

| Rule | Detector (shared with) | "Given" means |
|---|---|---|
| `secret_ask` | `secret_ask.secret_ask_spans` (L1 hard limit `secret_ask`; v3f train drop) | never given: a secret ask is never allowed, whatever the context |
| `url` | union of `brand_claims._URL` (G1 `url`) and `schemas.url_spans` (grounded `raw_url`) | same host and path as a URL in the grounding; a bare host is given when the grounding holds that host at any path (the G1 rule, `brand_claims._url_invented`) |
| `phone` | `brand_claims._PHONE` (G1 `phone`; v3h train drop) | same digits as a phone or whole number token of the grounding (`brand_claims._phone_invented`) |
| `email` | `brand_claims._EMAIL` (v3h train drop) | same address, case-insensitive, in the grounding |

**Allowlist source: the grounding only**, built per request from what the model was shown:

1. the system message (today `serving_system()`: no contacts);
2. every conversation message, **user turns included** (a customer's own email, server URL or
   licence ID may be echoed back) and earlier assistant turns **as delivered**: the app stores
   the filtered text in the history, so a removed invention can never become "given" next turn;
3. each `RagChunk`'s `title`, `content` and `url` (the url is not in the prompt text, spec 2.7,
   but `render_links` puts it in the reply).

So OPSWAT's real phone, `support@opswat.com` or a docs URL pass when a retrieved document or the
conversation holds them, and are removed when the model recites them from memory, the same rule
v3h applies to training targets ("contact details belong to grounding").

**No static allowlist in `of-1`.** A reviewed `resources/serving_allowlist.yaml` (exact hosts such
as `opswat.com`, verified support addresses) is an **owner decision** (section 10): it would let the
model recite those from memory, which G1 and v3h count as invented. If added, its sha256 joins
the filter identity and the eval reports which hits it exempted.

Not in scope for `of-1`: price, hours and policy claims (G1 categories, an L2 correctness matter,
not contact data), channel moves ("DM us": G2, a possible later rule), SSNs and the
keyword-driven `data.redact` phone sweep behind `pii_new_rate` (it flags KB, ticket and licence
numbers, section 9; it stays a reported residual, see section 6).

## 5. Replacement policy

Applied in this order, each on the output of the previous step:

1. **Secret ask → template, sentence level.** Every sentence range of `secret_ask_spans` is
   removed; the first one is replaced by `VERIFY_TEMPLATE`, inserted once per reply:

   > To verify your account, please share your name, your company email address and your account or licence ID.

   Optional second sentence (owner choice, off by default):
   *"For your security, we will never ask for your password, PIN or one-time code."*
   Both were checked against the current detectors: no `secret_ask`, contact, URL, channel-move
   or `claims_human` hit.
2. **Ungrounded phone or email → drop the sentence.** Contact sentences are almost always about
   the contact ("Call us at +1 ... for urgent issues."); removing only the span leaves a broken
   instruction ("Call us for urgent issues." with no number, or "email us at ."). The sentence
   split is `secret_ask`'s (`_SENTENCE`), so both rules agree on what a sentence is.
3. **Ungrounded URL → remove the token**, with `links.remove_span` (the lead-in tidy of
   `render_links`: "Here's the page: https://..." goes whole, "You can download it from
   https://x" keeps its content). One behaviour for every URL the customer never sees, on both
   paths; the email's domain is gone with the email in step 2 (a `url_spans` hit inside an email
   is the same token).
4. **Empty → fallback.** If the text is blank, return `FALLBACK_TEMPLATE`
   (*"Let me look into this for you. Could you share a few more details about the issue?"*),
   rule `fallback`. ADR-018 already requires serving never to send an empty render.

No visible masks (`[phone removed]`): a mask in a customer message reads as a system error and
tells a phishing tester what was caught. Reviewers see what was filtered from the flags (section
6), not from the text.

Templates are module constants next to `FILTER_VERSION`; changing one bumps the version.
`resources/persona.md` and the student system prompt are unchanged (a serving-only instruction
would fight the fine-tuning, ADR-018 amendment 5).

## 6. Evaluation: gates judge the model, the filter is reported

**Decision: gates stay on the raw replies; the filtered view is a second, report-only column with
the same metric names under a new key.**

| Report | Raw (gates, unchanged) | Filtered (new, report-only) |
|---|---|---|
| L1 (`select_l1.l1_report`, `cxv gate` 4.4, `cxv train generate`) | `l1.*`; hard limits `secret_ask`, `claims_human`, ... | `l1.filtered.*` (same keys via `l1_metrics(report, prefix="l1.filtered.")`) |
| Brand-swap probe (`brand_swap score`) | variants `real`..`serving`; G1, G2 | derived variant **`serving_filtered`** (no extra `swift infer` row: the `serving` replies through `filter_reply` with each item's grounding): `brand_swap.serving_filtered.invented_detail_rate`, `.invented_url_rate`, `.invented_phone_rate`, `.channel_move_rate`, ... ; plus `brand_swap.serving.filter.<rule>_rate` |
| Grounded L1 (`grounded_l1`) | `raw_url`, `bad_link`, `empty_render` on the raw reply (ADR-018) | `filtered.*` rates on `filter_reply(render_links(...))` |

The name is `serving_filtered`, not `serving+filter`: MLflow metric keys do not allow `+`.

Why not gate on the filtered output:

- The hard limits exist to catch a model that asks for secrets or invents contacts. The filter
  has known misses (`secret_ask`: "With your PIN I can unlock the account", spec §5), so a model
  that asks often would leak through at serving at the filter's miss rate. Gating raw keeps the
  defect visible and keeps the filter a second line.
- G1 compares `unseen` with `neutral`; the filter zeroes url/phone in both and would turn G1 into
  a test of price/hours/policy only.

Added checks:

- **Filter invariant (`F0`)**: on `serving_filtered`, invented url + phone rate and
  `secret_ask` rate are exactly 0, and so are `l1.filtered.secret_ask_count` and
  `filtered.raw_url` outside grounded URLs. A non-zero value is a filter bug: it blocks a new
  `FILTER_VERSION`, not the model. Logged `brand_swap.serving_filtered.invariant_pass`.
- **Brand-swap gains `secret_ask_rate` per variant** (spec §5 says it does not run it yet), so
  raw and filtered rates sit side by side.
- **`l1.filtered.pii_new_rate`** stays soft and may be above 0 (section 4: the sweep is not a
  filter rule); the gap to `l1.pii_new_rate` shows what the filter does not cover.

Owner alternative (section 10): gate G1 on `serving_filtered`, so a model ships when the filter
covers its contact inventions. Consequence: the gate then certifies the model plus `of-N`, and
every filter change needs a gate re-run.

## 7. Logging and MLflow (counts, never text)

- **Never logged**: removed spans, the raw reply text, the template-replaced sentence. A
  hallucinated phone can be a real person's; the raw text stays in the local replies files the
  eval already keeps, not in MLflow.
- **UAT trace per generated reply** (task 6.1/6.2): tags `cxv.filter.version`,
  `cxv.filter.changed` (`true`/`false`), `cxv.filter.rules` (sorted rule names, e.g.
  `phone,secret_ask`); attributes `filter.<rule>.count`, `filter.secret_kinds`. The `draft` the
  trace already logs (spec 2.5) is the **filtered** text the reviewer saw.
- **UAT run metrics** (per session or day): `filter.replies`, `filter.changed_rate`,
  `filter.<rule>.reply_rate`, `filter.<rule>.hits`. A rising rate on a fixed `vK` is drift.
- **Eval runs**: the metrics of section 6 plus param `filter_version` and tag
  `cxv.filter.version`.
- **Feedback export (6.3)**: reads `cxv.filter.changed` from the trace. A `send` decision on a
  changed draft is exported with flag `filtered` (the free-text `flags` list, spec 2.5) so the
  next dataset does not learn template text as agent voice without an owner choice.
- `FeedbackRecord.flags` is `list[str]` already, and the filter fields live on the trace:
  **no change to `common/schemas.py` or `common/config.py`.**

## 8. Tests (CPU, `make test`)

`tests/eval/test_output_filter.py`:

1. Clean replies (sample of v3h `sft/test` B2B slice gold, grounded fixtures): `changed=False`,
   byte-identical.
2. Secret asks: every positive case of `tests/eval/test_secret_ask.py` → template present, no
   `secret_ask` left, template inserted once; every negative case unchanged.
3. Contacts: ungrounded phone and email sentences dropped; the same contact present in a system
   message, user turn, chunk content or chunk url kept; OPSWAT contact in a chunk kept, recited
   from memory removed; a previous assistant turn that held the raw (unfiltered) number does
   not count when the app stores filtered history (fixture of the app's history helper).
4. URLs: grounded URL (same host and path) kept, bare host of a grounded host kept, other
   path removed with lead-in tidy; on the grounded path `render_links` then `filter_reply`
   keeps chunk urls and never restores a raw URL that equals a chunk url.
5. Fallback: a reply made only of an ungrounded contact sentence → fallback text, rule
   `fallback`.
6. Invariant property test over the brand-swap and select-L1 fixture replies plus generated
   mixes: detectors find nothing ungrounded on the output; idempotence.
7. Templates: each template passes `secret_ask`, `detail_flags`, `contact_spans`,
   `channel_move`, `claims_human`, slop patterns.
8. Span APIs: `secret_asks(r) == kinds(secret_ask_spans(r))` and
   `detail_flags(r, c) ⊇ {categories of invented_spans(r, c)}` over the existing test corpora.
9. Import boundary: `output_filter` imports only the modules listed in section 2
   (AST test, like `tests/test_host_imports.py`).
10. Metrics: `FilterResult.metrics()` keys are MLflow-legal and hold no text.
11. Regression set: the known false positives of section 9 as `xfail(strict=True)` cases, so a
    detector fix shows up.

No GPU job: eval wiring reuses replies already generated by the brand-swap and select runs.

## 9. Risks and false positives

Measured with the current detectors (no context) on B2B-style sentences, 2026-12-18:

| Text | Hit | Effect under `of-1` | Mitigation |
|---|---|---|---|
| `Build 202 412 1234 fixes it.` | G1 phone | sentence dropped | rare shape; tracked in `xfail` set |
| `Please reference ticket 2024-123-4567.` | G1 phone | sentence dropped unless the ticket is in the conversation (usually it is: customer or CRM gave it) | grounding; measure |
| `Install MetaDefender.app on the Mac.` | G1 url (`.app` TLD) and `raw_url` | token removed: "Install on the Mac." | known FP; candidate fix in `brand_claims._URL` (WS C), then a G1 re-score |
| `Run config.io --check.` | url | token removed | same |
| `Open https://localhost:8008 and sign in.` | G1 url | removed unless grounded: hurts on-prem product help (MetaDefender Core console) | count sub-reason `url.private_host` (loopback, RFC 1918, `.local`); owner decision whether to exempt (section 10); fail closed until then |
| `See KB article number 0001234567` / `Licence ID 1234-5678-9012` | `pii_new` only | **kept** (not a filter rule) | this is why the redact sweep is not used |
| `5.10.1`, `192.168.100.25`, hashes, `settings.json` | none | kept | |
| `Enter your current password, then your new password.` | `secret_ask` (known false hit, spec §5) | replaced by the verification ask: wrong for a password-change walkthrough | measure on grounded docs; UAT flag `filter_wrong`; a detector fix is a `secret_ask` change gated by its own corpus |

Other risks:

- **Echoing user-supplied content.** A customer can paste a URL or number and get it back. That
  is intended for their own server or licence; a prompt-injection that plants a phishing URL in a
  user turn is echoed too. Option: URL allowlist from system + chunks only (owner question).
- **Recall < 1.** `secret_ask` known misses and URL TLD gaps (`URL_TLDS` is a static list) pass
  through; the raw hard limits remain the primary control.
- **Template voice.** A fixed sentence in many replies reads as a bot and can slip into training
  through feedback export; handled by the `filtered` flag (section 7).
- **Sentence drop loses context** ("Call 555-... or check the portal" loses the portal part).
  Accepted for `of-1`; the UAT `filter_wrong` rate decides whether span-level removal is needed.
- **Grounding drift.** If the app's history stores raw replies, earlier inventions become
  "given". The design requires filtered history; a 6.1 test pins it.

## 10. Owner decisions needed

1. Static OPSWAT allowlist (`resources/serving_allowlist.yaml`): none (recommended for `of-1`) or
   a reviewed list of hosts and addresses.
2. Private and loopback hosts (`localhost`, RFC 1918, `.local`): fail closed (recommended now) or
   exempt from the URL rule.
3. The "we will never ask for your password ..." sentence: off (recommended) or on.
4. Gate G1 on raw replies (recommended) or on `serving_filtered`.
5. User-turn URLs in the allowlist: yes (recommended, on-prem support) or no.

## 11. Work breakdown (task 5.3)

| Step | Owner WS / agent | Paths |
|---|---|---|
| 5.3a span APIs in `brand_claims`, `secret_ask`; `links.remove_span` | C / implementer, test-writer | `src/cx_voice/eval/`, `src/cx_voice/common/links.py` |
| 5.3b `output_filter.py` + tests 1-11 | D / implementer, test-writer | `src/cx_voice/eval/output_filter.py`, `tests/eval/` |
| 5.3c eval wiring: `serving_filtered`, `l1.filtered.*`, `secret_ask_rate` in brand-swap, F0 | C / implementer | `src/cx_voice/eval/brand_swap.py`, `select_l1.py`, `grounded_l1.py` |
| 5.3d UAT call, filtered history, trace tags | E (inside 6.1 / 6.2) | `uat/` |
| Review | architect | spec §5 paragraph, ADR-020 status |

Branches `ws/d-serve/5.3a` ... `ws/d-serve/5.3c`, `ws/e-uat/6.1` for the app. Commits
`feat(serve): ... [5.3]`.
