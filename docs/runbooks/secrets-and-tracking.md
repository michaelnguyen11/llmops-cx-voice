# Secrets and tracking (task 0.4)

## Env file

- Location on the GB10: `/etc/cx-voice/.env`, owned by root, `chmod 600`. Template: `.env.example`.
- Override the path with `CXV_ENV_FILE=/path/to/file` (or `load_settings(env_file=...)`).
- Process environment wins over the file; the file only fills gaps. A missing default file is fine, a missing explicit file is an error.
- Required: `HF_TOKEN`, `HF_ORG`, `WANDB_API_KEY`, `WANDB_ENTITY`. Optional with defaults: `WANDB_PROJECT=cx-voice`, `OLLAMA_HOST`, `CXV_MEM_FLOOR_GB=18`, `CXV_CACHE_DIR`.
- A missing variable error names the variable only. Tokens are `SecretStr`; never call `get_secret_value()` into a log line.
- A group/world-readable file logs a warning (`chmod 600` to fix).

```bash
sudo install -m 600 -o root -g root .env.example /etc/cx-voice/.env
sudo chmod 600 /etc/cx-voice/.env && sudoedit /etc/cx-voice/.env
```

## Offline mode

`WANDB_MODE=offline` or `WANDB_MODE=disabled` runs without network or login (used by tests and dry runs). Moving aliases is refused in these modes. Sync an offline run later with `wandb sync`.

## Hub and aliases

- Repo ids: `<org>/cx-voice-data`, `<org>/cx-voice-<base>`. Tags: `vN`, `eval-vE`.
- `HubClient.ensure_repo(..., private=True)` is never called automatically. Creating Hub resources needs user approval.
- W&B artifacts only hold `hf://` references pinned to a commit sha; no data or weights go to W&B.
- Aliases `approved`, `candidate`, `uat`, `champion` are set only by `cxv data approve`, `cxv gate` and `cxv serve`.

## Lineage and release runs

`collect_lineage(...)` builds the record (container digest from `CXV_CONTAINER_DIGEST`, else `unknown`). `require_clean_tree()` raises `DirtyTreeError` on a dirty tree, including untracked files, or when git state is unknown. Use it at the start of any release run (NFR-1). `LineageRecord.to_markdown()` goes into the model card.
