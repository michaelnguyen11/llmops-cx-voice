# Data redaction (task 1.3, FR-D3)

`cx_voice.data.redact` replaces PII in `Conversation` rows with realistic Faker surrogates and counts what it replaced. It runs after cleaning (1.2) in `cxv data build`.

## Setup

The spaCy model is a pinned wheel in the `data` extra (`en-core-web-lg` 3.8.0, about 400 MB, locked with its hash), so `uv sync --extra dev --extra data` installs it. Nothing is downloaded at import time. Plain `make setup` (dev only) does not install it; tests marked `presidio` are then skipped.

We use `en_core_web_lg` over `_md` (43 MB): better NER for PERSON and LOCATION, and disk and RAM are not a constraint on the GB10 or the host. Presidio only needs it for those two types; the rest is pattern based.

```bash
uv run pytest -m presidio tests/data/test_redact.py   # real Presidio + model
```

## What is replaced

PERSON, EMAIL_ADDRESS, PHONE_NUMBER, CREDIT_CARD, IBAN_CODE, IP_ADDRESS, LOCATION, US_SSN (Presidio); URL (only URLs with userinfo, an email or an id-like query key such as `uid=`); ORDER_ID (`order/account/ticket/case/ref ... 123456`, `#123456`, `ABC-12345`) and STREET_ADDRESS (regex, in `regex_spans`). It covers every turn's `text` and the string values in `action` arguments (keys are kept).

Surrogates are Faker values: `example.*` emails, fictional 555-01xx phones, private IPs, same-shape ids. They are a function of `(seed, conversation_id, entity type, normalised value)`, so a name repeats identically across turns and reruns give the same output. Originals are never logged or stored. `redact.surrogates: false` writes `<PERSON>`-style placeholders instead.

## Report and review sample

`RedactReport.as_metrics()` gives `redact.seen`, `redact.touched`, `redact.entities.<TYPE>` and `redact.by_source.<source>.<TYPE>` for MLflow. `sample_for_review(convs, n, seed=...)` returns a seeded sample of redacted conversations for the reviewer check.

## Known misses and false positives

- Misses: lowercase or rare names ("my name is priya"), non-English and non-US addresses, ids without a keyword or prefix, names inside URLs.
- False positives: countries and regions become random cities ("Europe"); product or bank names read as PERSON; `ABC-12345` style part numbers read as ids.
- The English model is applied to every language.
- The L1 PII-leak check with canaries is M4 (4.1), not here.
