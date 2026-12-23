# Data loaders (task 1.1, FR-D1)

`cx_voice.data.loaders.load_source(name, cfg, limit=None)` yields `Conversation` rows lazily for
`abcd`, `twitter`, `ubuntu`, `xlam` and `bitext`. `cfg` is the `SourceConfig` from
`configs/data/*.yaml`. Needs the `data` extra (`uv sync --extra dev --extra data`); host code only,
no swift/vllm imports.

```python
from cx_voice.common.config import load_data_config
cfg = load_data_config("configs/data/phase-minus-1.yaml")
from cx_voice.data.loaders import load_source
for conv in load_source("bitext", cfg.sources["bitext"], limit=5): ...
```

## Where data comes from

| Source | Fetch | Notes |
|---|---|---|
| abcd | `raw.githubusercontent.com` at a pinned commit, cached in `$HF_HOME/cx-voice/abcd/`, sha256 checked | 120 MB JSON, read whole (about 1 GB RAM). `action` entries become `tool` turns. Licence MIT (config) |
| twitter, bitext | HF `datasets` streaming | |
| ubuntu | HF mirror `rojagtap/ubuntu_dialogs_corpus` (named in the config, read as named) | the canonical id is a loading script that `datasets` no longer runs. Licence `unknown` (see below) |
| xlam | HF `datasets` streaming | **gated**: accept the terms on the dataset page with the `HF_TOKEN` account |

`HF_TOKEN` is read from the environment by `huggingface_hub`; it is never printed. `language` is
always `en` (no detection yet). `license` comes from the config, else `unknown`. Rows read through
Hugging Face carry `meta.hf_id` and `meta.hf_revision` (the dataset's commit sha when the Hub
answers); ABCD rows carry `meta.git_commit`. A source with `hf_id` can set `revision: <40-hex commit>`; every Hugging Face loader (twitter,
ubuntu, xlam, bitext) then reads exactly that commit, and `meta.hf_revision` records it. Without it
the loader reads the default branch. The grounded configs (`configs/data/grounded-pilot*.yaml`) pin twitter and
ubuntu (the commits the link-phrase mining read; task G.5); `phase-minus-1.yaml` does not, so its
config hash and caches are unchanged. To re-mine: `python -m cx_voice.data.link_mining --config
configs/data/grounded-pilot.yaml` (about 4 minutes; set `HF_ORG` and `CXV_JUDGE_MODEL`).

## Ubuntu: roles, windows and licence

- The context starts at the start of the dialogue: the opener is the `customer`, speakers alternate
  forwards, the other speaker is the `agent` (a heuristic, the mirror has no speaker ids). A
  3-turn dialogue is customer, agent, customer.
- The mirror's rows are sliding windows over the same dialogue. A window split across train and
  test would leak, so the loader keeps the longest row per dialogue. The dialogue key is a hash of
  the first two turns (a one-turn key collides on openers like "hi") and is emitted as
  `meta.dialogue_key`. Both passes read one pinned dataset revision (resolved once). This needs two passes over the
  stream (the first keeps only keys and lengths), about two minutes for the full train split, even
  with a small `limit`.
- Licence: the original corpus is tagged `license:unknown`; the mirror's MIT tag cannot relicense
  it. The config says `unknown` explicitly.

## Dropped rows

`cx_voice.data.loaders.base.drop_counts()` returns counts keyed `<source>.<reason>`
(`xlam.bad_json`, `ubuntu.label_0`, `ubuntu.collapsed_window`, `<source>.empty`);
`reset_drops()` clears them. Task 1.7 logs them.

## Network tests

Skipped by default (`make test` is offline). To run them:

```bash
CXV_NETWORK_TESTS=1 uv run --extra data pytest tests/data -m network
```

xLAM is skipped with a message while the terms are not accepted.
