# ADR-015: Eval item provenance and one shared student system prompt

- **Status:** Accepted
- **Date:** 2026-12-09
- **Serves:** task 1.6 (freeze eval-v1), unblocks 1.7 (publish); FR-D6, FR-D9, FR-E1, NFR-1, NFR-7

## Context

eval-v1 is about to be frozen and published. Three gaps showed up before that happened:

1. `EvalItem` had no lineage. Its source could only be read from the `id` prefix, and its licence could not be read at all, so a frozen set could not be filtered by licence (NFR-7). SFT and OPSD rows already carry `source` and `license`.
2. Tool items kept the tool list inside `expected_tool_call.tools`. ms-swift reads tools from a top-level `tools` column (`swift/dataset/preprocessor/core.py:128-152`), so `swift infer` on the eval file would have generated without the tools in the prompt.
3. The student system prompt was a constant in `cx_voice.data.format`. Eval and serving need the same text. Copying it there invites silent drift, and nothing recorded which prompt a dataset was built with.

Once eval-v1 is published, changing any of this costs a new eval version.

## Decision

- **`EvalItem` extends `LineageRow`.** `source` (the `Source` enum) and `license` (a non-empty string) are **required**, and `id` must start with `<source>:`. Required, because eval-v1 is not published yet and no existing data has to stay valid. An optional field would allow items with no lineage in exactly the frozen set that has to be traceable.
- **Top-level `tools`** is `list[dict[str, Any]] | None` with `min_length=1`, the same type as `OPSDRow.tools`. It is required for `kind: tool` and **absent for every other kind**, mirroring `expected_tool_call`. Each entry must be `{"type": "function", "function": {"name": <non-empty>}}`. `expected_tool_call` becomes `{"calls": [...]}` and no longer repeats the tools. Its shape is validated: exactly the key `calls`, a non-empty list of `{name, arguments}` with `arguments` an object and no other keys, and every call names a tool in `tools`. `{}` and the old `tools` key are rejected. The formatter skips an xLAM row with malformed answers (`bad_answers`) instead of failing the build.
  - Alternative: allow `tools` on voice and policy items too, which real CX contexts with agent tools may need later. Rejected for now. Phase −1 has no such items, and relaxing the rule later is backward compatible, while tightening it would not be.
- **`resources/student_system.md`** holds the student prompt. Its text is unchanged. `cx_voice.common.prompts` (standard library only) provides `student_system()`, `student_system_sha256()` (SHA-256 of the prompt text, with comment lines excluded), `prompt_sha256()` and `check_student_system()`, which raises `PromptMismatchError`. The format manifest records `student_system_sha256`.
  - Alternatives: keep the constant and import it from `format.py` (rejected: eval and serve would import the data package), or put it in `DataConfig` (rejected: it is a prompt, not a data setting, and serve would have to load a data config).
- **Every eval context starts with the student system message, tool items included.** Before this change, tool items were `[user]` only, but eval generation and serving always send the student prompt, so tool items were scored under a prompt that differs from what is served. `opsd/base` rows stay without a system message. ms-swift treats it as optional, and in dynamic self-teacher mode base rows give no distillation signal (spec §2.3), so adding it would change no training result. Revisit this if M3 trains base rows with a real teacher or `sft_alpha`.
  - Alternatives: (b) generate tool items without a system message at eval time, which rejects the spec rule that every generation uses the student prompt; (c) add the prompt to `opsd/base` as well, which changes training bytes for no signal in Phase −1.
- **The prompt loader strips HTML comments properly.** A leading BOM is dropped, single- and multi-line `<!-- -->` comments are removed, and an unbalanced comment is an error. Before this change, only lines that started with `<!--` were dropped, so the later lines of a multi-line comment leaked into the prompt. The hashes of `student_system.md` and `persona.md` are unchanged.
- **Eval membership rule, written down.** Eval items follow the SFT target rules without the score threshold (amended by task 1.6, 2026-12-25: voice items use the threshold, spec §2.4), so hard-flagged and unscored turns are not items, and a re-score can change membership. `eval-vE` is frozen once it is published under its Hub tag, and any rebuild that changes the file needs a new `E`.

## Consequences

- **Data (A, 1.6/1.7).** Every eval item carries `source`, `license` and, for tool items, `tools`. `manifest.json` gains `student_system_sha256`, and the `by_source` count of eval files comes from `source` rather than the id prefix. 1.7 must refuse to publish `eval-vE` when the Hub tag exists with a different `sha256`.
- **Eval (4.x).** Run `swift infer` with `--columns '{"context": "messages"}'`, since ms-swift does not read `context` (`swift/dataset/preprocessor/core.py:745-751`, `:762`). Pass `tools` from the column, score tool calls against `expected_tool_call.calls`, and call `check_student_system(<manifest hash>)` before generating.
- **Serve and UAT (5.x/6.x).** Send `serving_system_for(<manifest hash>)` as the system message (amended by task 2.6), log its hash, and refuse on a mismatch with the served model's dataset hash.
- **Train (2.x/3.x).** No change. SFT and OPSD bytes are identical (golden test), and `opsd/base` deliberately has no system message.
- **Compatibility.** An eval file written before this change no longer validates. None was published.
- Changing the student prompt text is a `contract:` change that needs a new `vN`, a retrain and a new `E`.

> **Amendment (task 2.6).** The student prompt is now a per-source brand template plus the neutral prompt; `student_system_sha256()` hashes both and `source_context.yaml`, and `check_student_system(expected)` returns `"brand"` or `"neutral"` (legacy models). See spec 2.6.
