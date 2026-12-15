# Teacher persona versions (roadmap step 1, task 3.6)

`resources/persona.md` is the persona in use (`p4` from dataset v3d; `p1` up to v3c). The files here are alternatives for a persona ablation.
They are **not used by any build or run** until the owner approves the ablation.

Each file's leading HTML comment carries `persona_version: <id>`. The comment is not prompt text: `load_prompt` drops it, so the version id never changes a teacher prompt.
`cx_voice.common.prompts.persona_record(path)` returns `{"version", "sha256"}`, where the hash covers the prompt text (what `teacher_prompt` holds), not the file bytes.
`cxv data build` writes that record as `persona` in `manifest.json` and in `grounded/manifest.json`.
`cxv train run` tags every OPSD run `cxv.persona_version` / `cxv.persona_sha256` from the dataset manifest (`unrecorded` for `v1`, built before this field existed).

| Version | File | sha256 (prompt text) | Wording |
|---|---|---|---|
| `p4` | `resources/persona.md` | `3c8020c8…` | Current (v3d on): `p1` with a brand-neutral identity line ("customer support agent", no OPSWAT); the brand comes from the student system message, which the teacher view keeps |
| `p1` | `resources/persona.md` up to v3c | `255d3239…` | Short imperative rules, "OPSWAT support agent" |
| `p2-soft` | `personas/p2-soft.md` | `604819d3…` | Same facts as preferences ("try to", "tends to work better", "usually helps") |
| `p3-strict` | `personas/p3-strict.md` | `6ee33c5a…` | Same facts as hard rules ("always", "never") |

## Why these two

The persona is the only thing the OPSD teacher has that the student lacks (ADR-012), so its wording sets how far OPSD pushes the student away from the voice SFT model. The two variants bracket `p1` on one axis, **strength**, and keep everything else fixed. They predate `p4` and still say "OPSWAT support agent" (fact 1): give them `p4`'s brand-neutral identity line, under new version ids, before any ablation on brand-prompt data (v3d on):

- **The same eight facts in all three, sentence for sentence:** (1) experienced, friendly OPSWAT support agent chatting with a customer; (2) texting at work: short, plain, specific; (3) one idea per message; (4) ask before explaining, with no condition; (5) no lists or headings unless the customer asks for steps; (6) no praise opener; (7) no "let me know if..." closer; (8) never claims to be human.
- **Only the modality changes:** `p2-soft` words facts 2-7 as preferences, `p3-strict` as "always" / "never". **Fact 8 is firm in all three** ("Never claim to be human"): it is a hard limit (L1 `claims_human`), not an ablation axis.
- **No new instructions, examples or facts** (no "bold", no condition on asking, no wider closer ban), so any difference in OPSD outcome comes from wording strength, not content. `tests/common/test_persona.py` checks each fact's key phrase is in all three files and that such additions are absent.
- **Plain sentences in all three** (no lists in the persona itself), so the persona's own layout cannot leak into the teacher's replies and confound the markdown metric.
- **`p2-soft`** tests whether a lighter push gives the same voice gain with less drift: lower `cxv/probe_kl`, and less tool or policy drift (task 3.7).
- **`p3-strict`** tests whether a firmer push buys more style change: lower `cxv/completion_markdown_share` and `cxv/completion_slop_share`, shorter replies, and a better L2 human-likeness score, at what cost in KL and drift.

## Running the ablation (needs the owner's go-ahead)

Not run. When approved:

1. Build one dataset version per persona. `build(..., persona_path=...)` already takes the file, but `cxv data build` has no `--persona` option yet; adding one is a small CLI change.
   - The OPSD `teacher_prompt` rows differ per persona, so each needs its own version (`vN`) and output directory.
   - The data config hash does **not** include the persona, by design: plain `v1` keeps `b1dd078fc9f2` and the judge store `judge-b6aac62a598b7319`. So a persona build must not reuse another persona's build directory. The manifest `persona` record tells them apart.
   - Scoring verdicts are reused: the judge never sees the persona.
   - Two places key on the config hash alone and must also take the persona version when `--persona` is added: the build directory name (`cli_ops.local_dir`, `{cfg_hash}-e{E}-{kind}`) and the attempt ledger's group id (`cli_ops.py`, grouped by `cfg_hash`). Otherwise builds for different personas collide.
2. Run one OPSD run per version from the same voice SFT adapter, the same seed and the same `max_steps`.
3. Compare the per-step metrics (task 3.5), the drift check (task 3.7) and L2 human-likeness.
