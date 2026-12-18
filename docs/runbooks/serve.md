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
uv run cxv serve set-stage uat <vK>
```

Not implemented yet: task 5.2. The command currently prints
`{"status": "not_implemented", "task": "5.2"}` and exits 1.

When 5.2 is done, `set-stage uat vK` will:

- move the MLflow alias `uat` to the version tagged `vK`;
- write `<CXV_CACHE_DIR>/serve/serve.env` with `CXV_SERVE_MODEL=<org>/cx-voice-<base>` and
  `CXV_SERVE_REVISION=vK`;
- restart `cx-voice-serve` and smoke-test it.

Open point: ms-swift cannot serve a Hub sub-folder (`merged/`) at a revision. 5.2 will snapshot
`merged/` of tag `vK` to a local directory and set `CXV_SERVE_MODEL` to that path.

## Roll back

Roll back by setting `uat` to the previous `vK`:

```bash
uv run cxv serve set-stage uat <previous vK>
```

Target: under 5 minutes (spec §7). Until 5.2 is done, this command does not work, so a rollback
is not possible yet.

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

Changing a rule or template: bump `FILTER_VERSION` (currently `of-1`). Eval wiring (G1 on the
filtered view, raw guard) is task 5.3c and waits for the thresholds contract PR.
