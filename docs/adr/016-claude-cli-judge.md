# ADR-016: Claude Code CLI as a judge backend for the data scorer

- **Status:** Proposed; amended 2026-12-25 (gates judge on `claude_cli`, see Amendment 1)
- **Date:** 2026-12-09
- **Serves:** task 1.5 follow-up (PR #23); FR-D5

## Context

The data scorer rates every candidate agent turn 0-1 with an LLM judge. The Phase -1 corpus is about 50k turns. The only backend so far is the Anthropic Message Batches API, which is cheap per token but is a separate bill on a Console API key. The user already pays for a Claude subscription and wants the scorer to run on it.

## Decision

Add `claude_cli` to `JudgeBackend` (`common/config.py`) and make it the default of `configs/data/phase-minus-1.yaml`. It runs `claude -p` once per turn (`common/judge_cli.py`), with the rubric as a system prompt file, the score schema in `--json-schema`, no tools, no MCP servers, no setting sources and no session persistence. Both backends stay supported and share one resumable store.

- **Auth guard.** The subscription must be what is billed, so preflight fails (exit 3) unless `claude auth status` reports `authMethod == "claude.ai"` and, when present, `apiProvider == "firstParty"`. `api_key`, `api_key_helper`, `third_party` (Bedrock, Vertex), `none` and `oauth_token` are refused. `oauth_token` is a long-lived subscription token, but the only way to hand one to the child is `CLAUDE_CODE_OAUTH_TOKEN`, which the child env removes; if it is reported anyway we cannot tell what it bills, so we fail closed. The child env also drops every `ANTHROPIC_*` and `CLAUDE*` variable (except `CLAUDE_CONFIG_DIR`), and `--bare` is never used (it makes auth API-key-only and ignores the login). `auth status` takes no `--setting-sources`, so it is run with the same env and a neutral cwd; a user-settings `apiKeyHelper` therefore shows up and is refused, which is the safe direction.
- **Excluded from L2 gates** (reversed by Amendment 1). `L2Thresholds` rejects `backend: claude_cli`. Gate decisions need a pinned, reproducible judge with exact token accounting, parallelism under our control and no dependence on a personal login or usage window. The gate stays on `anthropic` (or `openai_compatible`). The data scorer only filters and scores; it never writes training text (spec section 5).
- **Usage-limit pause and resume.** A usage or rate limit stops the run cleanly (exit 1, `status: paused_usage_limit`, reset time when the output has one) instead of retrying. Every finished verdict is already in `$CXV_RUNS_DIR/score/<store>/verdicts.jsonl` (store named from the judge identity since ADR-017), keyed by content hash and recording its backend; re-running the same command resumes. The store key ignores the backend, so a run can also be finished on the API. A 50k-turn run can span several limit windows.
- **Interrupts.** Children run in their own process groups; Ctrl-C or any exception starts no new call and kills the running ones.
- **Thinking.** `claude -p` has no thinking flag. We pass `--effort low`, `CLAUDE_CODE_DISABLE_THINKING=1` and `MAX_THINKING_TOKENS=0` and record the thinking tokens the envelope reports. Whether the model honours them is checked by a pilot run (`--score-limit`).

### Alternatives

1. **Batches API only (status quo).** Half price, fully supported, deterministic. Rejected as the only option: it needs a funded Console key, which the user wants to avoid for a one-off public-data dry run. It stays available and is the choice for gates.
2. **`claude --bare` with an API key.** Gives the leanest startup and no hooks, but it is the API again (key-only auth, OAuth never read), so it removes the reason for the change. Rejected.
3. **Drive the subscription through the Agent SDK or a direct OAuth call.** More control, but it adds a dependency or relies on undocumented use of the login. Rejected; the CLI is the supported surface.

## Consequences

- Scoring runs on subscription limits and can be slow (about 10 s per call is assumed; the pilot measures it) and interrupted by limit windows.
- No API cost is reported for `claude_cli` (`score.cli.*` metrics: calls, tokens, thinking tokens).
- The success envelope with `--json-schema` and the real limit wording were not verified live when this was written (no logged-in CLI on the build machine). The parser has fallbacks; the pilot is the check. Move to Accepted after a successful pilot.
- A dataset may mix verdicts from both backends after a resumed run. The card, manifest and MLflow record `a+b` in that case.

## Amendment 1 (2026-12-25): L2 gates and calibration labels run on `claude_cli`

Owner decisions: "I want to use claude cli, not the anthropic api key." and "We dont have human to labels, use claude cli to labels."

- **Gate judge.** `L2Thresholds` accepts only `backend: claude_cli` with `batch_size: 1`. The gate path has no API key, no Batches API and no dollar estimate. `cxv eval l2` reuses `select_l2.make_judge` and `ClaudeCliJudge`; the data scorer keeps its backends.
- **What replaces the original reasons for the API.** Pinned: model, rubric sha256 and backend are fixed per gate run and compared by `cxv gate run`, and every answer must name that model (`modelUsage` of the CLI envelope); any other answer is not a verdict. Accounted: `--max-calls` and the ledger count real `claude` invocations, retries included. Usage window: a limit pauses the run, never passes it, and the same command resumes. Isolation: gate verdicts keep their own store, and only traced ones are served.
- **What is lost.** The gate depends on a personal login and its usage window, and the CLI version is not pinned by the gate. A gate of a new stock baseline and a candidate is about 1,920 calls and can span more than one window.
- **Calibration.** The judge that is calibrated is the gate's own (`l2.judge`), on its own store. Only verdicts recorded as traced count, whoever made them. The gate's stored verdicts can therefore calibrate it at no cost; `cxv eval select` keeps no such record, so its verdicts cannot, and calibrating on those pairs costs about 200 calls.
- **AI labels.** `cxv eval calibrate-labels` has two or more Claude models, none of them the judge, label the pairs without seeing its verdicts. Each label carries `ai:claude_cli:<model>`. Such a calibration shows consistency between models, not agreement with people: models of one family can share the same blind spots. The reports say so, and L3 blind human review stays the only human check. Human labels remain accepted.
