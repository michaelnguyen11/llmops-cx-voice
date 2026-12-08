# Self-hosted MLflow server (task 0.7, ADR-009)

MLflow 3 tracking server on the GB10: PostgreSQL backend store, local artifact root `/srv/mlflow/artifacts` served through the server (`--serve-artifacts`), basic-auth, CPU only. Files: `deploy/host-setup.sh`, `deploy/mlflow/`.

Layout on the host:

| Path | Purpose |
|---|---|
| `/srv/mlflow/venv` | server venv (from `deploy/mlflow/requirements.txt`) |
| `/srv/mlflow/artifacts` | artifact root |
| `/srv/mlflow/backups` | local staging of nightly dumps |
| `/etc/mlflow/mlflow.env` | DB URIs, Flask secret key, admin password (root:mlflow 0640) |
| `/etc/mlflow/basic_auth.ini` | basic-auth config (rendered, root:mlflow 0640) |
| `/etc/mlflow/backup.env` | `MLFLOW_BACKUP_DEST`, `MLFLOW_BACKUP_RETENTION_DAYS` |

## Install

The script needs sudo, so a human reviews and runs it. Agents must not run it.

```bash
bash deploy/host-setup.sh --bind-address <office-ip> --dry-run   # review the plan
sudo bash deploy/host-setup.sh --bind-address <office-ip>
```

- `--bind-address` is required. `0.0.0.0` is refused unless `--allow-any`. Other flags: `--port` (5000), `--user`, `--default-permission READ|NO_PERMISSIONS`.
- It is idempotent. Re-running keeps `/etc/mlflow/mlflow.env` and `/etc/mlflow/backup.env`, and re-renders the units and `basic_auth.ini`.
- Steps: docker group, PostgreSQL (databases `mlflow` and `mlflow_auth`, role `mlflow`), `mlflow` user and venv, units and timer, polkit rule for `systemctl start|stop|restart ollama.service`, then it prints the URL and next steps.
- Log out and in again so the docker group applies.
- Edit `/etc/mlflow/backup.env` and set `MLFLOW_BACKUP_DEST` (see Backup).

## Creating users

The admin login is in `/etc/mlflow/mlflow.env` (`MLFLOW_ADMIN_USER`, `MLFLOW_ADMIN_PASSWORD`). Never paste it into chat, tickets or git.

```bash
URL=http://<office-ip>:5000
curl -u admin:"$ADMIN_PW" -X POST $URL/api/2.0/mlflow/users/create \
     -H 'Content-Type: application/json' -d '{"username":"cx-voice","password":"<strong>"}'
# write access to the CX Voice experiments (default permission for new users is READ):
curl -u admin:"$ADMIN_PW" -X POST $URL/api/2.0/mlflow/experiments/permissions/create \
     -H 'Content-Type: application/json' \
     -d '{"experiment_id":"<id>","username":"cx-voice","permission":"MANAGE"}'
```

Change the admin password after first start: `PATCH $URL/api/2.0/mlflow/users/update-password` with `{"username":"admin","password":"<new>"}`, then update `MLFLOW_ADMIN_PASSWORD` in `/etc/mlflow/mlflow.env` and re-run `host-setup.sh` so `basic_auth.ini` matches. Verify these endpoints against the pinned version's auth REST docs.

Client side, in the repo `.env` (chmod 600): `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`.

## Upgrading MLflow

1. Run a backup first: `sudo systemctl start mlflow-backup.service` and check `journalctl -u mlflow-backup`.
2. Stop the server and upgrade in the venv:
   ```bash
   sudo systemctl stop mlflow
   sudo -u mlflow /srv/mlflow/venv/bin/pip install -U -r /srv/mlflow/requirements.txt
   sudo bash -c '. /etc/mlflow/mlflow.env && runuser -u mlflow -- /srv/mlflow/venv/bin/mlflow db upgrade "$MLFLOW_BACKEND_URI"'
   sudo systemctl start mlflow
   ```
3. Run the smoke test below. If it fails, restore (see Restore) and reinstall the previous pinned version.
4. Pin: `sudo -u mlflow /srv/mlflow/venv/bin/pip freeze | grep -iE '^(mlflow|psycopg2)'` into `deploy/mlflow/requirements.txt`. Keep the client version in `pyproject.toml` compatible (same major).

The auth database is migrated by the server on start; check `journalctl -u mlflow` for migration errors.

## Backup

`mlflow-backup.timer` runs nightly at 02:30 (randomised by up to 10 minutes, `Persistent=true`). It runs `deploy/mlflow/mlflow-backup.sh` as user `mlflow`:

- `pg_dump --format=custom` of `mlflow` and `mlflow_auth` into `/srv/mlflow/backups`, deleting dumps older than `MLFLOW_BACKUP_RETENTION_DAYS` (default 14).
- `rsync` of the dumps (mirrored, so the destination keeps the same window) and of `/srv/mlflow/artifacts` (append-only, no `--delete`) to `$MLFLOW_BACKUP_DEST` (rsync syntax, off the box, for example `backup@nas.office:/backups/cx-voice-mlflow`).
- The `mlflow` user needs passwordless SSH to the destination: create a key in `/srv/mlflow/.ssh` and add it to the destination host.

```bash
systemctl list-timers mlflow-backup.timer     # next run
sudo systemctl start mlflow-backup.service    # run now
journalctl -u mlflow-backup -n 50
```

Also keep `/etc/mlflow/mlflow.env` in the team password manager: without it, a restored database is not reachable.

## Restore

Use a clean host or the same host after `host-setup.sh`. `<DEST>` is the backup destination.

1. Stop the server: `sudo systemctl stop mlflow`.
2. Fetch the backup (pick the newest dump pair):
   ```bash
   sudo -u mlflow rsync -a <DEST>/dumps/ /srv/mlflow/backups/
   sudo -u mlflow rsync -a <DEST>/artifacts/ /srv/mlflow/artifacts/
   ls -1t /srv/mlflow/backups/*.dump | head
   ```
3. Recreate the databases and load the dumps (as root; the `mlflow` role must exist, `host-setup.sh` creates it):
   ```bash
   for db in mlflow mlflow_auth; do
     sudo -u postgres dropdb --if-exists "$db"
     sudo -u postgres createdb -O mlflow "$db"
   done
   sudo -u postgres pg_restore --no-owner --role=mlflow -d mlflow      /srv/mlflow/backups/mlflow-<STAMP>.dump
   sudo -u postgres pg_restore --no-owner --role=mlflow -d mlflow_auth /srv/mlflow/backups/mlflow_auth-<STAMP>.dump
   ```
4. If the host is new, restore `/etc/mlflow/mlflow.env` from the password manager. Its DB password must match the `mlflow` role (`host-setup.sh` re-syncs it with `ALTER ROLE`).
5. `sudo systemctl start mlflow`, then run the health checks.
6. Check a known run: open it in the UI and download one artifact.

## Health checks

```bash
systemctl status mlflow postgresql --no-pager
journalctl -u mlflow -n 50 --no-pager
curl -fsS http://<office-ip>:5000/health            # prints OK
curl -s -o /dev/null -w '%{http_code}\n' http://<office-ip>:5000/api/2.0/mlflow/experiments/search   # 401 without credentials
ss -ltnp | grep 5000                                # bound to the office IP, not 0.0.0.0
df -h /srv/mlflow
```

The server is CPU only and must not use GPU memory: `nvidia-smi` shows no `mlflow` process.

If clients get 403 on a host name that differs from the bind IP, the MLflow security middleware is rejecting the Host header; check the pinned version's `--allowed-hosts` option and add it to `ExecStart` in `deploy/mlflow/mlflow.service`.

## Smoke test (used to pin the version)

Run from the repo with `.env` set (`MLFLOW_TRACKING_*`), after install or upgrade. All must pass before changing `requirements.txt`.

```bash
uv run python - <<'PY'
import mlflow, tempfile, pathlib
mlflow.set_experiment("smoke-0.7")
with mlflow.start_run(run_name="smoke") as run:
    mlflow.log_param("k", "v")
    for step in range(3):
        mlflow.log_metric("loss", 1.0 / (step + 1), step=step)
    p = pathlib.Path(tempfile.mkdtemp()) / "hello.txt"
    p.write_text("artifact ok")
    mlflow.log_artifact(str(p))
c = mlflow.MlflowClient()
r = c.get_run(run.info.run_id)
assert r.data.params["k"] == "v" and "loss" in r.data.metrics
local = mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="hello.txt")
assert pathlib.Path(local).read_text() == "artifact ok"
print("smoke ok", mlflow.__version__, run.info.run_id)
PY
```

Then check: an unauthenticated request is rejected (401), a user with only default `READ` cannot log a run, the backup service completes, and `sudo systemctl restart mlflow` brings the run back. Record the `mlflow` and `psycopg2-binary` versions that passed in `deploy/mlflow/requirements.txt`.
