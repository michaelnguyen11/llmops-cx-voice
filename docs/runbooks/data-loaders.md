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
| abcd | `raw.githubusercontent.com` at a pinned commit, cached in `$HF_HOME/cx-voice/abcd/` | 120 MB JSON, read whole (about 1 GB RAM). `action` entries become `tool` turns |
| twitter, bitext | HF `datasets` streaming | |
| ubuntu | HF mirror `rojagtap/ubuntu_dialogs_corpus` | the canonical id is a loading script that `datasets` no longer runs |
| xlam | HF `datasets` streaming | **gated**: accept the terms on the dataset page with the `HF_TOKEN` account |

`HF_TOKEN` is read from the environment by `huggingface_hub`; it is never printed. `language` is
always `en` (no detection yet). `license` comes from the config, else `unknown`.

## Network tests

Skipped by default (`make test` is offline). To run them:

```bash
CXV_NETWORK_TESTS=1 uv run --extra data pytest tests/data -m network
```

xLAM is skipped with a message while the terms are not accepted.
