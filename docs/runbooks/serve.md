# cx-voice-serve: start, stop, stage, roll back (ADR-011, ADR-013)

`cx-voice-serve` is `swift deploy` (vLLM) in a user-level Compose project. It serves the UAT model
as `cx-voice-uat` on `127.0.0.1:8000`. The GPU queue stops it before every GPU job and starts it
again after, if the MLflow alias `uat` exists (see `queue-and-watchdog.md`).

## Start, stop, logs

```bash
make serve-up       # deploy/serve/ctl.sh up
make serve-down     # deploy/serve/ctl.sh down
make serve-logs     # follow the last 100 lines and new ones (Ctrl-C to leave)
deploy/serve/ctl.sh status
```

`ctl.sh` refuses to run unless `.env` exists and is mode 600. Fix with `chmod 600 .env`.
It reads only the few non-secret values it needs from `.env`. Secrets reach the container by name.

`up` needs a model stage. It reads `<CXV_CACHE_DIR>/serve/serve.env` (default
`~/.cache/cx-voice/serve/serve.env`), which `cxv serve set-stage` writes. Without that file, `up`
stops with `CXV_SERVE_MODEL set by cxv serve set-stage`.

The first start downloads the model and warms up vLLM. The health check has a 300 s start period,
so `deploy/serve/ctl.sh status` may show `starting` for a while.

## Switch stage

```bash
uv run cxv serve set-stage uat <vK> [--ready-timeout 900] [--session S --task 5.2 --pr N]
uv run cxv serve set-stage champion <vK>
```

`champion` moves the alias only (no restart). It is refused (exit 3) unless `vK` is the version
the `uat` alias points at now, and it needs the same filter certification as `uat`: only a
UAT-tested version can become champion; there is no bypass. `uat` does, in this order:

1. Preconditions, exit 3 with nothing changed: MLflow reachable; exactly one registry version has
   `hub_tag=vK`; `check_promotable`; the Hub commit of `vK` holds `README.md`, `merged/config.json`
   and a `merged/*.safetensors`, and Hub tag `vK` is that commit; the filter certification below.
2. Under the queue claim lock (`JobQueue.hold_claims`, so the worker cannot claim; the lock holder is
   written to `<CXV_CACHE_DIR>/queue/claims.holder`, removed on exit): exit 3 if a job is RUNNING (serve and a job never overlap).
3. Save the current `serve.env` and `uat` version; write the new `serve.env` atomically, mode 600:
   `CXV_SERVE_MODEL=<org>/cx-voice-<base>:merged`, `CXV_SERVE_REVISION=<vK commit sha>`,
   `CXV_SERVE_TAG`, `CXV_SERVE_FILTER_VERSION`. The served name stays `cx-voice-uat`.
4. `ctl.sh down`, `ctl.sh up`, then wait for `GET /v1/models` to list `cx-voice-uat`
   (`--ready-timeout`, default 900 s for a first download; `cold_download` in the output says
   whether the merged weights were missing from the HF cache).
5. Smoke test (`configs/serve/smoke.yaml`: B2B support prompts, student system prompt,
   temperature 0, 256 tokens, thinking off): HTTP 200, non-empty reply, no think tag after
   `filter_reply`, and the raw reply must not claim to be human (L1 `claims_human`). The output
   and MLflow hold counts and rule names only, never reply text.
6. Pass: set alias `uat`, run FINISHED (if `set_alias` raised but the alias already is `vK`, the
   stage counts as done). Fail (not ready, smoke, alias error, Ctrl-C, SIGTERM): the previous
   `serve.env` is restored (or removed if there was none), the previous model is started again
   and must answer on `/v1/models` within `--ready-timeout`, the alias is untouched, exit 1 with
   `"rolled_back": true`. If the restore fails, or the restored model does not answer: exit 4,
   `"status": "rollback_failed"`; check `make serve-logs` and `deploy/serve/ctl.sh status` and fix
   by hand.

Output: JSON with `status`, `stage`, `tag`, `version`, `previous {tag, version}`, `smoke`,
`filter_version` (serving), `gate_filter_version`, `duration_s` (start to alias set), `ready_s`,
`run_id`. MLflow run `serve-set-stage-<stage>-<vK>` in experiment `cx-voice` (tags `cxv.task=5.2`,
`cxv.session`, `cxv.pr`; params incl. `previous_tag`, `revision`, both filter versions; metrics
`duration_s`, `ready_s`, `smoke.passed`).

Queue lock wait is bounded. While a stage change holds the lock, `cxv queue submit|cancel` print
once on stderr that a serve stage change holds the queue lock (with the holder from
`claims.holder`), retry for up to `CXV_QUEUE_LOCK_TIMEOUT_S` seconds (default 900, `.env` or
process env), then exit 3 naming the holder. The worker's claim does not wait: it skips the poll. A busy lock with no `claims.holder` marker
(a brief `submit` or `cancel`) is reported as "the queue lock is busy", not as a stage change.
A second `set-stage uat` that cannot get the lock in that time also exits 3.

Filter certification (ADR-020, `uat` and `champion`): the version tag `cxv.filter_version` (set by the gate)
is the filter that G1/G2 were scored with. Refused when it is missing, not `of-<N>`, below
`MIN_CERTIFIED_FILTER_VERSION` (`of-7`), or above the serving `FILTER_VERSION` (the served filter
must be at or above the certified one). Otherwise accepted: a filter bump that does not change
output (`of-7` to `of-8`) needs no re-score. If refused, re-score G1/G2 with the current filter
and run `cxv gate` again.

Operational notes. `swift deploy` runs with `--verbose false`: its default logs every request and
reply text (`swift/arguments/deploy_args.py:45`, `swift/pipelines/infer/deploy.py:259-260`).
Compile caches (inductor, triton, vLLM) live in `<CXV_CACHE_DIR>/serve/compile-cache` (mode 700,
created by `ctl.sh`, mounted at `/compile-cache`), so a restart or rollback does not recompile.
With thinking off, swift deploy returns replies that start with the empty `<think>\n\n</think>\n\n`
block; the filter strips it, and the smoke test fails only on a think tag the model generated.
`ctl.sh up` takes `CXV_SERVE_MODEL` and `CXV_SERVE_REVISION` from `serve.env` over the process
environment (compose lets the environment win, and an empty value counts as set), so do not set
them in `.env`.

Which weights: `swift deploy --model <org>/<repo>:merged --model_revision <sha> --use_hf true`
serves the `merged/` sub-folder at that commit. ms-swift 93e0f54,
`swift/utils/hub_utils.py:86-104` (`safe_snapshot_download`) splits the id on ':' and sets
`allow_patterns` to `merged/*`. The files go to the HF cache (`/hf-cache` in the container), so
serving an already-served `vK` again downloads nothing. No local snapshot is needed.

## Roll back

Roll back by setting `uat` to the previous `vK` (the output of the stage shows `previous`):

```bash
uv run cxv serve set-stage uat <previous vK>
```

Target: under 5 minutes (spec §7). `duration_s` is in the output and the MLflow run.

### Rollback drill

Run once on the GB10 with the queue empty, after a first successful `set-stage uat vK` and with a
previous `vK_prev` whose weights were served before (cached):

```bash
scripts/gb10/serve-rollback-drill.sh <vK_prev> <vK>
```

It sets `uat` to `vK_prev`, then back to `vK`, times each leg by wall clock, prints both times,
`duration_s` and the MLflow run ids, and fails if either leg is 300 s or more or if the first leg
was a cold download. Record both runs in the PR or the delivery tracker. A first
(cold) download of weights is not a rollback and is not timed.

## Smoke test

With serve up, list the model and send one chat request. Thinking is off.

```bash
curl -sS http://127.0.0.1:8000/v1/models

curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
        "model": "cx-voice-uat",
        "messages": [{"role": "user", "content": "Hi, my order has not arrived."}],
        "max_tokens": 200,
        "chat_template_kwargs": {"enable_thinking": false}
      }'
```

The reply is in `choices[0].message.content`. If the request hangs, check `make serve-logs`.

## Settings

Defaults are in `configs/serve/serve.yaml`: port 8000, `max_model_len` 8192,
`gpu_memory_utilization` 0.6. The port is the `port` in `configs/serve/serve.yaml` (8000 by
default); there is no env override, because the queue worker checks that same port. Override
`CXV_SERVE_MAX_MODEL_LEN` and `CXV_SERVE_GPU_MEM_UTIL` as needed. The container memory cap is `CXV_SERVE_MEM_LIMIT_GB`, else
`CXV_JOB_MEM_LIMIT_GB`, else 100.

The docker CLI follows `CXV_DOCKER_CMD`. If the session lacks the docker group, set
`CXV_DOCKER_CMD="sg docker -c"` (see `queue-and-watchdog.md`).

## Notes

- Serve is not watched by the memory watchdog while it runs. Only the queue's kill during a job
  guards memory.
- Serve is down during GPU jobs. UAT is offline until the job ends.

## Output filter (task 5.3, ADR-020)

Replies from `cx-voice-serve` go through `cx_voice.eval.output_filter.filter_reply(reply,
Grounding(messages, chunks))` before a customer or reviewer sees them (after `render_links` on the
grounded path). It is a host-side library call, not part of the swift image. It removes phone
numbers, emails and URLs that are not in the grounding (system, every turn, chunk title, content
and url; `localhost`, `127/8` and RFC 1918 hosts are exempt), replaces a secret-ask sentence with a
fixed verification ask, and returns a fallback sentence if nothing is left. Store the **filtered**
text in the chat history, or a removed number becomes "given" next turn.

```python
result = filter_reply(rendered.text, Grounding(messages=history, chunks=chunks))
result.text            # send this
result.metrics()       # counts only, safe to log; never log the raw reply or removed spans
```

Changing a rule or template, or the `secret_ask` module it calls: bump `FILTER_VERSION` (currently `of-8`; `MIN_CERTIFIED_FILTER_VERSION`, `of-7`, is the oldest filter `set-stage uat` accepts from the gate). Eval wiring (G1 on the
filtered view, raw guard) is task 5.3c.
