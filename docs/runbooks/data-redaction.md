# Data redaction (task 1.3, FR-D3)

`cx_voice.data.redact` replaces PII in `Conversation` rows with realistic Faker surrogates and counts what it replaced. It runs after cleaning (1.2) in `cxv data build`.

## Setup

The spaCy model is a pinned wheel in the `data` extra (`en-core-web-lg` 3.8.0, about 400 MB, locked with its hash), so `uv sync --extra dev --extra data` installs it. Nothing is downloaded at import time. Plain `make setup` (dev only) does not install it; tests marked `presidio` are then skipped.

We use `en_core_web_lg` over `_md` (43 MB): better NER for PERSON and LOCATION, and disk and RAM are not a constraint on the GB10 or the host. Presidio only needs it for those two types; the rest is pattern based.

```bash
uv run pytest -m presidio tests/data/test_redact.py   # real Presidio + model
```

## What is replaced

PERSON, EMAIL_ADDRESS, PHONE_NUMBER, CREDIT_CARD, IBAN_CODE, IP_ADDRESS, LOCATION, US_SSN (Presidio); URL (only URLs with userinfo, an email, an id-like query key such as `uid=`/`token=`/`reset=`/`t=`, or an opaque 16+ character path segment); and by regex: ORDER_ID (`order/account/ticket/... [number] [is|ending in|:] 123456`, `#123456`, `ABC-12345`), USERNAME, HANDLE (`@name`), ZIP_CODE (after `zip`/`postal code` or a state), DATE_OF_BIRTH (after `dob`/`born`/`date of birth`), STREET_ADDRESS (US and a few European shapes), EMAIL_ADDRESS, SSN shapes. It covers every turn's `text` and the string values in `action` arguments (keys are kept).

Two passes: pass 1 collects every detected original in the conversation, pass 2 replaces them literally in every string (so "crystal minh" in a tool turn goes when the customer turn named her). A final sweep re-checks the output (emails, handles, phone-like groups, 6+ digit runs, SSN shapes, zip, dob) and counts hits as `redact.sweep.<TYPE>`; a build (1.7) should treat a non-zero `redact.sweep.total` as a signal that the detectors missed something.

Surrogates are obviously fake: payment-processor test card numbers, 9xx SSNs, 555-01xx phones, `example.*` emails, private IPs, same-shape ids. They depend on `(seed, conversation_id, entity type, normalised value)`, so a name repeats identically across turns and reruns give the same output, and they never equal an original in the conversation. Originals are never logged or stored. `redact.surrogates: false` writes `<PERSON>`-style placeholders instead. `seed` is required (pass `data.split.seed`).

Agent self-introductions ("this is Sarah", "Sarah here") become `AGENT_PERSONA_NAME` ("Ozzy"), never a new human name (ADR-014); counted as `redact.agent_self_name`.

## Report and review sample

`RedactReport.as_metrics()` gives `redact.seen`, `redact.touched`, `redact.agent_self_name`, `redact.entities.<TYPE>`, `redact.by_source.<source>.<TYPE>`, `redact.sweep.<TYPE>` and `redact.sweep.total` for MLflow. `sample_for_review(convs, n, seed=...)` returns a seeded sample of redacted conversations for the reviewer check.

## Known misses and false positives

- Misses: lowercase or rare names ("my name is priya"), non-English and non-US addresses, ids without a keyword or prefix, names inside URLs.
- False positives: countries and regions become random cities ("Europe"); product or bank names read as PERSON; `ABC-12345` style part numbers read as ids.
- The English model is applied to every language.
- The L1 PII-leak check with canaries is M4 (4.1), not here.
