# Data loaders (task 1.1, FR-D1)

`cx_voice.data.loaders.load_source(name, cfg, limit=None)` yields `Conversation` rows lazily for
`jira`, `opswat_docs`, `xlam`, `bitext` and `multidoc2dial`. `cfg` is the `SourceConfig` from
`configs/data/*.yaml`. Needs the `data` extra (`uv sync --extra dev --extra data`); host code only,
no swift/vllm imports.

```python
from cx_voice.common.config import load_data_config
cfg = load_data_config("configs/data/b2b-support.yaml")
from cx_voice.data.loaders import load_source
for conv in load_source("bitext", cfg.sources["bitext"], limit=5): ...
```

## Where data comes from

| Source | Fetch | Notes |
|---|---|---|
| bitext | HF `datasets` streaming | |
| jira | Zenodo record 15719919 (5.8 GB zip, md5 checked), cached in `$HF_HOME/cx-voice/jira/` | Zenodo throttles one connection to about 1.5 MB/s, so the first download takes about an hour; extracting takes about 2 minutes, later runs about 10 seconds. Licence CC BY 4.0 (dataset) |
| xlam | HF `datasets` streaming | **gated**: accept the terms on the dataset page with the `HF_TOKEN` account |
| opswat_docs | `sources/opswat-docs.jsonl` in the private dataset repo, at the pinned `revision` | replies written by Claude from public OPSWAT pages (ADR-023) |
| multidoc2dial | zip from doc2dial.github.io, sha256 checked | grounded build only (`grounded-retrieve.md`) |

`HF_TOKEN` is read from the environment by `huggingface_hub`; it is never printed. `language` is
always `en` (no detection yet). `license` comes from the config, else `unknown`. Rows read through
Hugging Face carry `meta.hf_id` and `meta.hf_revision` (the dataset's commit sha when the Hub
answers). A source with `hf_id` can set `revision: <40-hex commit>`; the loader then reads exactly
that commit, and `meta.hf_revision` records it. Without it the loader reads the default branch.

## Jira: which tickets, roles and names

Public tickets of four software vendors (`jira.PROJECTS`): MongoDB, Atlassian, JFrog and Sonatype
Nexus. Red Hat, Qt, Spring and Apache are left out (mostly developers talking to developers), and
so are Sonatype's templated repository requests (`OSSRH`).

- **Roles are inferred.** Authors are pseudonyms, so staff are the people assigned at least five
  commented tickets of a tracker. The customer is a reporter who is not staff and reported at most 20.
  In about 165 threads the customer also commented on 20 or more other people's tickets, so a few
  may be staff or partners.
- **Only two-way support threads.** Product requests are dropped, and the customer must answer a
  staff reply. A thread is cut at the first comment that breaks the dialogue: another customer, a
  second staff member talking over the first, housekeeping, a reply after 90 days, a comment naming
  a colleague, a staff screenshot or long code block, a reply about running the tracker, or a staff
  comment more than 10 minutes after the previous one. The counts are `jira.cut_<reason>`.
- **Replies about running the tracker** (`ticket_admin`): closing or reopening, sending the customer
  to a forum or support desk, duplicates, code review. The whole reply goes, so an answer that ends
  with "this project is for bugs only" is lost too. In
  threads the loader kept before this rule, 13.5% of these cuts are longer than 700 characters (25%
  for MongoDB). Links to one article or answer are ignored when matching.
- **Numbered lists.** Jira writes every item as `#`, so the loader counts them (`1.`, `2.`; sub-items `1.1.`).
  In builds up to `v6` every item was `1.`, in 586 of 11,711 conversations.
- **Names are in the text.** The source masks authors, not comment bodies. The loader removes
  greeting and sign-off names; redaction must handle the rest (about 10% of threads still contain a
  word that was greeted as a name in that ticket). The extracted `<tracker>.jsonl` files
  in the cache are unredacted: keep them on this host.
- **Rights.** CC BY 4.0 covers the dataset. The rights in individual comments are less clear.

## OPSWAT documentation examples (`opswat_docs`)

Customer messages and replies written by Claude from public pages of `www.opswat.com/docs`
(ADR-023). A second Claude call checked each reply against its page, and the rows say
`human_reviewed: false` until someone at OPSWAT reads them. The row format is in the loader.

- **The documents are in the customer message:** the page itself and a short page of the same product
  about something else, in random order, rendered by `common/rag_prompt.py`. Where both would not
  fit in 4,000 characters (27 of 172), the page is alone.
- **About one in seven has no answer on the page**, and the reply says so.
- **Pages the split would send to eval are not in the file,** and the format stage would drop them
  (`eval_ai_written`): the voice eval items are human replies. Those pages are kept on the build host to compare models on pages they never saw.
- **Left out:** examples whose message would pass 4,000 characters, which is what the scorer
  and the review read (the second page is dropped first), and examples whose
  technical text the redaction rewrites: it reads `$1::BIGINT` as an address and "Round Robin" as a
  name.
- **To change the examples,** upload a new file to the dataset repo, put the commit in `revision`
  of `configs/data/b2b-support.yaml`, and build a new dataset version.

## Dropped rows

`cx_voice.data.loaders.base.drop_counts()` returns counts keyed `<source>.<reason>`
(`xlam.bad_json`, `jira.cut_<reason>`, `<source>.empty`);
`reset_drops()` clears them. Task 1.7 logs them.

## Network tests

Skipped by default (`make test` is offline). To run them:

```bash
CXV_NETWORK_TESTS=1 uv run --extra data pytest tests/data -m network
```

xLAM is skipped with a message while the terms are not accepted.
