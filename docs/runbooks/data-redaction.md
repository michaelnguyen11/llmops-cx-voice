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

## ABCD action values

ABCD `action` turns carry `{"name", "values"}` with positional values and no slot names. Pass 1 adds the values to the originals, so pass 2 replaces them in the tool text and the other turns too. Positions (ABCD v1.1 ontology, checked on the cached data): `pull-up-account` `[name]`; `verify-identity` `[name, account id or zip, phone, email or order id]`; `validate-purchase` `[username, email, order id]`. Other values, and positions past those, are typed by shape: address (a house number plus a street word, or ending in "ST zip"), email, 5-digit zip, formatted phone, alphanumeric id of 5+ characters with a digit. A bare digit string is an id, never a phone (ABCD order ids are 10 digits). Plain words ("boots", "refund") are left alone.

A value found in an action beats a partial detector span: literal matches score 0.95 against the detectors' usual 0.85-0.9, so when NER finds only "joseph" and the slot says "joseph banter", the whole name is replaced. Action slot values are authoritative: they override what the detector guessed (a bare 10-digit order id stays an id even when a detector says phone), and they match case-insensitively (ABCD action values are lowercased, the text is not). Other originals under 4 characters match case-sensitively.

Each token of a slot name (3+ characters) is also an original on its own, so "banter is my last name" is replaced when the slot says "joseph banter". Tokens map consistently with the full name (first name to first name, last name to last name). Tokens that are everyday words (`COMMON_WORD_NAMES`: will, may, mark, bill, grant, rose, king, brown, white ...) are skipped on their own and only the full name is replaced for them; a lone "Brown" in the text for a customer Mr Brown is a known miss unless a detector catches it.

## Phone and number sweep

A sweep hit is a PHONE only with a leading `+` or `(`, or next to a phone keyword (phone, call, tel, mobile, cell, number, reach me at, text; not "order/account/tracking number"), or as separated groups of 10-15 digits ending in a group of 4. Other runs of 6+ digits become NUMBER (same shape). Never touched: runs of years, dates, IPv4, version/build/kernel numbers, amounts after a currency sign, counts before a unit (users, GB, %, ms, times ...). URLs without PII (no email, id-like query key, `/@handle`, opaque path segment) are left whole, nothing inside them is replaced; short links (bit.ly, t.co ...) count as URLs.

## Agent self-introductions (ADR-014)

Only an agent turn can trigger the persona mapping, and only in the agent's first two turns, never for a possessive ("Maria's agent") and never for a name a customer used earlier. A customer's "Sarah Jones" is not captured by an agent "Sarah".

## Technical sources (`jira`)

The detectors above read support tickets badly: products become people (`Mongo`, `Jira`), `::` an IP
address, log timestamps phone numbers, ticket keys order ids. Sources in `TECHNICAL_SOURCES` use
`technical_spans` instead.

- **Everywhere, code included:** personal emails, logins in URLs (`https://user:pass@host`; the rest
  of the URL stays), passwords and tokens with a digit after their label, `Authorization` headers,
  private keys, `SEN-` licence numbers, user names in home directories, public IPs, the names in
  `Name <email>` lines, and links to shared files (Google Drive, Dropbox) or with a token.
- **Outside code only:** names, `@mentions`, phone numbers (with `+`, a label, or the US 3-3-4 shape), card numbers after
  "card", and street addresses.
- **A name needs evidence besides the model:** a known first name (`ticket_names()`), or its place in
  the text ("Thanks Rusi!", a signature, a name alone on the first or last line). It is then replaced
  in the whole thread, in the same casing.
- **Kept:** ticket keys, versions, timestamps, plain numbers, private IPs, shared mailboxes
  (`support@`), place names, and first names that are mostly something else (`TECHNICAL_NAMES`:
  Ruby, Jan, Hudson), unless a known surname follows.
- **Known misses:** unusual names in mid-sentence, lowercase names, initials ("JC"), names in code
  comments, account names in repository URLs, national phone numbers without a label outside the US
  shape, passwords without a digit or a label, and passwords
  that contain `$` or brackets.

## Known misses and false positives

- Misses: lowercase or rare names ("my name is priya"), non-English and non-US addresses, ids without a keyword or prefix, names inside URLs.
- False positives: countries and regions become random cities ("Europe"); product or bank names read as PERSON (ABCD brands "Calvin Klein", "Michael Kors" and "Tommy Hilfiger" are kept: no name or place inside an `ABCD_BRANDS` mention is replaced, and such a span overlapping one keeps only a capitalized non-product word outside it, so "Anna" in "Michael Kors Anna" is still replaced. Typos beyond `Kline`, `Kores`, `Micheal` and `Hilf*` are not covered); `ABC-12345` style part numbers read as ids.
- Field labels: spaCy tags capitalized form labels ("Order" in "Order ID", "Email Address", "Zipcode"), membership tiers ("Bronze") and the ABCD store name ("AcmeBrands") as PERSON or LOCATION. Because originals of 4+ characters match case-insensitively across the conversation, one such span used to turn every "order" in it into a fake name. A PERSON or LOCATION span made only of `NON_NAME_WORDS` (`FIELD_LABEL_WORDS` plus `ABCD_STORE_WORDS` in `redact.py`; possessive `'s`, `#` and hyphenated forms such as "Zip-code" count) is dropped before resolving; a span with any other token ("Nate Silver", "Order Anna") is kept. A real name that is itself a listed word, standing alone (a lone "Silver" after "Nate Silver"), is no longer replaced, unless it comes from an ABCD action slot. Spread guard: a one-word NER name or place (not from an action slot) found with a capital matches any casing elsewhere in the conversation ("BhanuShankar" after "Bhanushankar") except the all-lowercase form, which it matches only when it is a PERSON with a known first name (`known_names()`: ASCII first names of Faker's `NAME_LOCALES`, minus `COMMON_WORD_NAMES` and `LEXICON_STOPWORDS`; surnames and hyphenated or apostrophe names are left out). A place never spreads to lowercase. So a label word missing from the list ("Ticket", "Pending") is replaced only where it is capitalized, not in every "pending". Cost: a lowercase mention of an unknown first name, of a surname ("gonzalez" after NER found "Gonzalez" alone) or of a place ("berlin") is no longer replaced. Residual: a first name that is also an everyday word and not in `LEXICON_STOPWORDS` ("frank", "jack", "ray") still spreads to lowercase if NER tags it as PERSON. Multi-word names, slot values, emails, ids and other originals still match in any case.
- The English model is applied to every language.
- The L1 PII-leak check with canaries is M4 (4.1), not here.
- Detector confusions seen with the real model: "Crystal's" and "I'm Crystal" are often tagged LOCATION (replaced by a city, still hidden but unnatural). A LOCATION span followed by `'s` and account/order/profile/ticket/... is re-typed PERSON ("Crystal Minh's account"), other possessives are not; `jane_doe(at)gmail.com` (only `(at)`/`[at]` with a TLD after a dot or `(dot)` is caught when written fully); a phone extension ("ext 23") is dropped with the number; the persona name is a module constant, to move to `resources/persona.md` or a config field in a contract PR.
- Lowercase street addresses use one to three words plus a street suffix (street, st, ave, rd, blvd, lane, drive, court, circle, hwy; not way/dr/ct/pl), so "2 blocks from main street" is replaced too.
