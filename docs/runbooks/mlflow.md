# Self-hosted MLflow server (task 0.7, ADR-009)

MLflow 3 tracking server on the GB10: PostgreSQL backend store, local artifact root `/srv/mlflow/artifacts` served through the server (`--serve-artifacts`), basic-auth, CPU only. Files: `deploy/host-setup.sh`, `deploy/mlflow/`.

Layout on the host:

| Path | Purpose |
|---|---|
| `/srv/mlflow/venv` | server venv (from `deploy/mlflow/requirements.txt`) |
| `/srv/mlflow/artifacts` | artifact root |
| `/srv/mlflow/backups` | local staging of nightly dumps |
| `/etc/mlflow` | config dir (root:mlflow 0750; the service user must be able to read it) |
| `/etc/mlflow/mlflow.env` | Flask secret key, `MLFLOW_AUTH_ADMIN_USERNAME` / `MLFLOW_AUTH_ADMIN_PASSWORD` (root:mlflow 0640) |
| `/etc/mlflow/basic_auth.ini` | basic-auth config, no credentials (rendered, root:mlflow 0640) |
| `/etc/mlflow/backup.env` | `MLFLOW_BACKUP_DEST`, `MLFLOW_BACKUP_RETENTION_DAYS` |
| `/var/lib/mlflow/backup-failed` | marker file, present when the last nightly backup failed |

Database access uses PostgreSQL peer auth over the Unix socket: OS user `mlflow` logs in as role `mlflow` (no password), with URIs `postgresql://mlflow@/mlflow?host=/var/run/postgresql` and `postgresql://mlflow@/mlflow_auth?host=/var/run/postgresql`. No database password exists, so none can show in `ps` or `systemctl status`. The role is created with `LOGIN` only. `host-setup.sh` checks `pg_hba_file_rules` and stops if the first local rule matching role `mlflow` is not `peer`. Ubuntu's default `local all all peer` satisfies this; to verify by hand: `sudo -u postgres psql -c "select line_number, database, user_name, auth_method from pg_hba_file_rules where type='local'"`. If you tightened it, add `local all mlflow peer` above other local rules and `sudo systemctl reload postgresql`.

Security notes for Phase -1: HTTP basic auth is cleartext; bound to 127.0.0.1 it never leaves the host. Put TLS in front (reverse proxy) before binding a LAN address. Also re-run `host-setup.sh --default-permission NO_PERMISSIONS` before real data, so new users see nothing until granted.

## Install

The script needs sudo, so a human reviews and runs it. Agents must not run it.

```bash
bash deploy/host-setup.sh --dry-run   # review the plan
sudo bash deploy/host-setup.sh
```

- `--bind-address` defaults to `127.0.0.1`: only programs on the GB10 can reach MLflow. Containers use `--network host`. From a laptop, open the UI through a tunnel: `ssh -L 5000:127.0.0.1:5000 <gb10>`, then browse `http://localhost:5000`. `0.0.0.0` is refused unless `--allow-any`; add TLS before binding any LAN address. Other flags: `--port` (5000), `--user`, `--default-permission READ|NO_PERMISSIONS`.
- It is idempotent. Re-running keeps `/etc/mlflow/mlflow.env` and `/etc/mlflow/backup.env`, and re-renders the units and `basic_auth.ini`.
- `--user` must be an existing login; the script exits before changing anything otherwise.
- Steps, in this order: (a) docker group (makes the user root-equivalent; with (f) the polkit rule this serves tasks 0.2 and 0.5, bundled here for one-time convenience), (b) `mlflow` user then `/etc/mlflow` as root:mlflow 0750, (c) PostgreSQL with passwordless role `mlflow`, databases `mlflow` and `mlflow_auth`, the pg_hba check and `mlflow.env`, (d) venv, (e) units, backup timer and failure unit, (f) polkit rule for `systemctl start|stop|restart ollama.service`, (g) it prints the URL and next steps.
- Log out and in again so the docker group applies.
- Edit `/etc/mlflow/backup.env` and set `MLFLOW_BACKUP_DEST` (see Backup).

## Creating users

The admin login is in `/etc/mlflow/mlflow.env` (`MLFLOW_AUTH_ADMIN_USERNAME`, `MLFLOW_AUTH_ADMIN_PASSWORD`; MLflow 3.18 reads these env vars, and `basic_auth.ini` holds no credentials). Never paste the password into chat, tickets, git or a command line: use `curl -u admin` (curl prompts for it) or a netrc file (`chmod 600`, `curl --netrc-file`). New passwords go on stdin, not in `-d '...'`.

```bash
URL=http://127.0.0.1:5000
read -rsp 'new cx-voice password: ' NEWPW; echo
jq -n --arg p "$NEWPW" '{username: "cx-voice", password: $p}' | \
  curl -u admin -X POST $URL/api/2.0/mlflow/users/create \
       -H 'Content-Type: application/json' -d @-
unset NEWPW
# write access to the CX Voice experiments (default permission for new users is READ):
curl -u admin -X POST $URL/api/2.0/mlflow/experiments/permissions/create \
     -H 'Content-Type: application/json' \
     -d '{"experiment_id":"<id>","username":"cx-voice","permission":"MANAGE"}'
```

Rotate the admin password: change it through the API (`PATCH $URL/api/2.0/mlflow/users/update-password`, body on stdin as above), then update `MLFLOW_AUTH_ADMIN_PASSWORD` in `/etc/mlflow/mlflow.env` (`sudoedit`) and `sudo systemctl restart mlflow`. Verify these endpoints against the pinned version's auth REST docs.

Client side, in the repo `.env` (chmod 600): `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`.

## Upgrading MLflow

1. Run a backup first: `sudo systemctl start mlflow-backup.service` and check `journalctl -u mlflow-backup`.
2. Stop the server and upgrade in the venv:
   ```bash
   sudo systemctl stop mlflow
   sudo -u mlflow /srv/mlflow/venv/bin/pip install -U -r /srv/mlflow/requirements.txt
   sudo -u mlflow /srv/mlflow/venv/bin/mlflow db upgrade 'postgresql://mlflow@/mlflow?host=/var/run/postgresql'
   sudo systemctl start mlflow
   ```
3. Run the smoke test below. If it fails, restore (see Restore) and reinstall the previous pinned version.
4. Pin: `sudo -u mlflow /srv/mlflow/venv/bin/pip freeze | grep -iE '^(mlflow|psycopg2)'` into `deploy/mlflow/requirements.txt`. Keep the client version in `pyproject.toml` compatible (same major).

The auth database is migrated by the server on start; check `journalctl -u mlflow` for migration errors.

## Backup

`mlflow-backup.timer` runs nightly at 02:30 (randomised by up to 10 minutes, `Persistent=true`). It runs `deploy/mlflow/mlflow-backup.sh` as user `mlflow`:

- `pg_dump --format=custom` (as OS user `mlflow` over the Unix socket, peer auth, no password) of `mlflow` and `mlflow_auth` into `/srv/mlflow/backups`, deleting dumps older than `MLFLOW_BACKUP_RETENTION_DAYS` (default 14).
- `rsync` of the dumps (mirrored, so the destination keeps the same window) and of `/srv/mlflow/artifacts` (append-only, no `--delete`) to `$MLFLOW_BACKUP_DEST` (rsync syntax, off the box, for example `backup@nas.office:/backups/cx-voice-mlflow`).
- The `mlflow` user needs passwordless SSH to the destination: create a key in `/srv/mlflow/.ssh` and add it to the destination host.

```bash
systemctl list-timers mlflow-backup.timer     # next run
sudo systemctl start mlflow-backup.service    # run now
journalctl -u mlflow-backup -n 50
```

Failure alert: `mlflow-backup.service` has `OnFailure=mlflow-backup-failed@%n.service`. On failure that unit logs at priority err to the journal and touches `/var/lib/mlflow/backup-failed`; a successful run removes the marker. Check it (for example from a login banner or monitoring):

```bash
ls -l /var/lib/mlflow/backup-failed        # exists = the last backup failed
journalctl -t mlflow-backup -p err -n 20   # the failure records
journalctl -u mlflow-backup -n 50          # the cause
```

Also keep `/etc/mlflow/mlflow.env` in the team password manager: without it, the admin login of a restored auth database is unknown.

## Restore

> **Open acceptance step: the tested restore has NOT been done yet.** Before relying on the backups, restore the newest dump pair onto a scratch database or clean host, start the server against it, and confirm a known run and one artifact. Record the date here when done.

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
4. If the host is new, `host-setup.sh` generates a new `/etc/mlflow/mlflow.env`; restore the old one from the password manager if you need the previous admin login and Flask secret. There is no database password to sync (peer auth).
5. `sudo systemctl start mlflow`, then run the health checks.
6. Check a known run: open it in the UI and download one artifact.

## Health checks

```bash
systemctl status mlflow postgresql --no-pager
journalctl -u mlflow -n 50 --no-pager
curl -fsS http://127.0.0.1:5000/health            # prints OK
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:5000/api/2.0/mlflow/experiments/search   # 401 without credentials
ss -ltnp | grep 5000                                # bound to 127.0.0.1, not 0.0.0.0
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
