#!/usr/bin/env bash
# One-time GB10 host setup for the self-hosted MLflow server (task 0.7, ADR-009).
# REVIEW BEFORE RUNNING. Run with sudo:
#   sudo bash deploy/host-setup.sh --bind-address <office-ip> [--port 5000] [--user <login>] [--dry-run]
# Idempotent: safe to re-run. Existing secrets and /etc/mlflow/backup.env are never overwritten.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$SCRIPT_DIR/mlflow"

BIND_ADDRESS=""
PORT=5000
DRY_RUN=0
TARGET_USER="${SUDO_USER:-}"
DEFAULT_PERMISSION="READ"
ETC=/etc/mlflow
HOME_DIR=/srv/mlflow
ENV_FILE="$ETC/mlflow.env"

usage() {
  cat <<'USAGE'
Usage: sudo bash deploy/host-setup.sh --bind-address ADDR [options]
  --bind-address ADDR   office-network IP or interface address MLflow listens on (required;
                        0.0.0.0 is refused unless --allow-any is also given)
  --port N              listen port (default 5000)
  --user LOGIN          user to add to docker and to grant the ollama polkit rule
                        (default: $SUDO_USER)
  --default-permission  READ (default) or NO_PERMISSIONS, for new MLflow users
  --allow-any           allow --bind-address 0.0.0.0
  --dry-run             print every step, change nothing (works without root)
USAGE
}

ALLOW_ANY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bind-address) BIND_ADDRESS="${2:?}"; shift 2 ;;
    --port) PORT="${2:?}"; shift 2 ;;
    --user) TARGET_USER="${2:?}"; shift 2 ;;
    --default-permission) DEFAULT_PERMISSION="${2:?}"; shift 2 ;;
    --allow-any) ALLOW_ANY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$BIND_ADDRESS" ]] || { echo "error: --bind-address is required" >&2; usage >&2; exit 2; }
if [[ "$BIND_ADDRESS" == "0.0.0.0" && $ALLOW_ANY -eq 0 ]]; then
  echo "error: refusing to bind 0.0.0.0 without --allow-any" >&2; exit 2
fi
[[ "$DEFAULT_PERMISSION" =~ ^(READ|NO_PERMISSIONS)$ ]] || { echo "error: bad --default-permission" >&2; exit 2; }
[[ "$PORT" =~ ^[0-9]+$ ]] || { echo "error: bad --port" >&2; exit 2; }
[[ -n "$TARGET_USER" && "$TARGET_USER" != "root" ]] || { echo "error: cannot tell the invoking user; pass --user" >&2; exit 2; }
if [[ $DRY_RUN -eq 0 && $EUID -ne 0 ]]; then
  echo "error: run with sudo (or use --dry-run)" >&2; exit 1
fi

STEP=0
step() { STEP=$((STEP + 1)); printf '\n==> [%s] %s\n' "$STEP" "$*"; }
note() { printf '    %s\n' "$*"; }

# run CMD...: print the command, execute unless --dry-run.
run() {
  printf '    + %s\n' "$*"
  [[ $DRY_RUN -eq 1 ]] || "$@"
}

# install_file SRC DEST MODE OWNER:GROUP [SED_ARGS...]: render SRC with sed (if args), install.
install_rendered() {
  local src="$1" dest="$2" mode="$3" owner="$4"; shift 4
  printf '    + render %s -> %s (%s %s)\n' "${src#"$SCRIPT_DIR"/}" "$dest" "$mode" "$owner"
  [[ $DRY_RUN -eq 1 ]] && return 0
  local tmp
  tmp="$(mktemp)"
  if [[ $# -gt 0 ]]; then sed "$@" "$src" >"$tmp"; else cat "$src" >"$tmp"; fi
  install -m "$mode" -o "${owner%%:*}" -g "${owner##*:}" "$tmp" "$dest"
  rm -f "$tmp"
}

env_get() { grep -E "^$1=" "$ENV_FILE" | head -n1 | cut -d= -f2-; }

step_docker_group() {
  step "(a) add $TARGET_USER to the docker group"
  if ! getent group docker >/dev/null; then
    note "WARNING: group 'docker' does not exist (Docker is not installed); skipping."
    return 0
  fi
  if id -nG "$TARGET_USER" | tr ' ' '\n' | grep -qx docker; then
    note "already a member"
  else
    run usermod -aG docker "$TARGET_USER"
    note "log out and back in for the new group to apply"
  fi
}

step_postgres() {
  step "(b) PostgreSQL from apt, mlflow databases and role"
  run apt-get update
  run apt-get install -y postgresql postgresql-client rsync python3-venv
  run systemctl enable --now postgresql
  run install -d -m 0750 -o root -g root "$ETC"
  if [[ $DRY_RUN -eq 1 ]]; then
    note "would create $ETC/mlflow.env (0640 root:root, later root:mlflow) once, with generated"
    note "  database password, MLFLOW_FLASK_SERVER_SECRET_KEY and MLFLOW_ADMIN_PASSWORD;"
    note "  an existing file is kept as is"
    note "would CREATE ROLE mlflow, DATABASES mlflow and mlflow_auth (or ALTER the password)"
    return 0
  fi
  if [[ ! -f "$ENV_FILE" ]]; then
    local pw secret admin
    pw="$(openssl rand -hex 24)"; secret="$(openssl rand -hex 32)"; admin="$(openssl rand -hex 16)"
    (
      umask 077
      cat >"$ENV_FILE" <<EOF
MLFLOW_DB_PASSWORD=$pw
MLFLOW_BACKEND_URI=postgresql://mlflow:$pw@127.0.0.1:5432/mlflow
MLFLOW_AUTH_DB_URI=postgresql://mlflow:$pw@127.0.0.1:5432/mlflow_auth
MLFLOW_FLASK_SERVER_SECRET_KEY=$secret
MLFLOW_ADMIN_USER=admin
MLFLOW_ADMIN_PASSWORD=$admin
EOF
    )
    note "wrote $ENV_FILE (secrets are not printed)"
  else
    note "$ENV_FILE exists, keeping it"
  fi
  local dbpw
  dbpw="$(env_get MLFLOW_DB_PASSWORD)"
  if runuser -u postgres -- psql -tAc "SELECT 1 FROM pg_roles WHERE rolname='mlflow'" | grep -q 1; then
    note "role mlflow exists, syncing its password"
    runuser -u postgres -- psql -q <<<"ALTER ROLE mlflow PASSWORD '$dbpw';"
  else
    runuser -u postgres -- psql -q <<<"CREATE ROLE mlflow LOGIN PASSWORD '$dbpw';"
  fi
  local db
  for db in mlflow mlflow_auth; do
    if runuser -u postgres -- psql -tAc "SELECT 1 FROM pg_database WHERE datname='$db'" | grep -q 1; then
      note "database $db exists"
    else
      runuser -u postgres -- createdb -O mlflow "$db"
      note "created database $db"
    fi
  done
}

step_user_and_venv() {
  step "(c) mlflow system user, $HOME_DIR and the server venv"
  if id mlflow >/dev/null 2>&1; then
    note "user mlflow exists"
  else
    run useradd --system --home-dir "$HOME_DIR" --shell /usr/sbin/nologin --user-group mlflow
  fi
  run install -d -m 0750 -o mlflow -g mlflow "$HOME_DIR" "$HOME_DIR/artifacts" "$HOME_DIR/backups" "$HOME_DIR/bin"
  run install -d -m 0700 -o mlflow -g mlflow "$HOME_DIR/.ssh"
  run chgrp mlflow "$ENV_FILE"
  run chmod 0640 "$ENV_FILE"
  install_rendered "$SRC/requirements.txt" "$HOME_DIR/requirements.txt" 0644 mlflow:mlflow
  if [[ -x "$HOME_DIR/venv/bin/python" ]]; then
    note "venv exists"
  else
    run runuser -u mlflow -- python3 -m venv "$HOME_DIR/venv"
  fi
  run runuser -u mlflow -- "$HOME_DIR/venv/bin/pip" install --quiet -r "$HOME_DIR/requirements.txt"
}

step_units() {
  step "(d) render and install mlflow.service, basic_auth.ini and the backup timer (bind $BIND_ADDRESS:$PORT)"
  local admin_user="admin" admin_pw="" auth_uri=""
  if [[ $DRY_RUN -eq 0 ]]; then
    admin_user="$(env_get MLFLOW_ADMIN_USER)"
    admin_pw="$(env_get MLFLOW_ADMIN_PASSWORD)"
    auth_uri="$(env_get MLFLOW_AUTH_DB_URI)"
  fi
  install_rendered "$SRC/basic_auth.ini.template" "$ETC/basic_auth.ini" 0640 root:mlflow \
    -e "s|@DEFAULT_PERMISSION@|$DEFAULT_PERMISSION|" -e "s|@AUTH_DB_URI@|$auth_uri|" \
    -e "s|@ADMIN_USER@|$admin_user|" -e "s|@ADMIN_PASSWORD@|$admin_pw|"
  if [[ -f "$ETC/backup.env" ]]; then
    note "$ETC/backup.env exists, keeping it"
  else
    install_rendered "$SRC/backup.env.template" "$ETC/backup.env" 0640 root:mlflow
  fi
  install_rendered "$SRC/mlflow-backup.sh" "$HOME_DIR/bin/mlflow-backup.sh" 0755 mlflow:mlflow
  install_rendered "$SRC/mlflow.service" /etc/systemd/system/mlflow.service 0644 root:root \
    -e "s|@BIND_ADDRESS@|$BIND_ADDRESS|" -e "s|@PORT@|$PORT|"
  install_rendered "$SRC/mlflow-backup.service" /etc/systemd/system/mlflow-backup.service 0644 root:root
  install_rendered "$SRC/mlflow-backup.timer" /etc/systemd/system/mlflow-backup.timer 0644 root:root
  run systemctl daemon-reload
  run systemctl enable --now mlflow.service
  run systemctl enable --now mlflow-backup.timer
  note "set MLFLOW_BACKUP_DEST in $ETC/backup.env, or the nightly backup will fail loudly"
}

step_polkit() {
  step "(e) polkit rule: $TARGET_USER may start/stop/restart ollama.service without a password"
  local rule=/etc/polkit-1/rules.d/50-cx-voice-ollama.rules
  local tmp
  tmp="$(mktemp)"
  cat >"$tmp" <<EOF
// Managed by deploy/host-setup.sh (task 0.7). cxv queue stops Ollama before training.
polkit.addRule(function(action, subject) {
  if (action.id == "org.freedesktop.systemd1.manage-units" &&
      action.lookup("unit") == "ollama.service" &&
      ["start", "stop", "restart"].indexOf(action.lookup("verb")) >= 0 &&
      subject.user == "$TARGET_USER") {
    return polkit.Result.YES;
  }
});
EOF
  printf '    + install polkit rule -> %s\n' "$rule"
  if [[ $DRY_RUN -eq 0 ]]; then
    install -d -m 0755 /etc/polkit-1/rules.d
    install -m 0644 "$tmp" "$rule"
  fi
  rm -f "$tmp"
}

step_report() {
  step "(f) next steps"
  cat <<EOF
    MLflow URL:   http://$BIND_ADDRESS:$PORT
    Admin login:  user and password are in $ETC/mlflow.env (root only):
                    sudo grep MLFLOW_ADMIN $ETC/mlflow.env

    Create the cx-voice user (from any machine on the office network):
      curl -u admin:<admin-password> -X POST http://$BIND_ADDRESS:$PORT/api/2.0/mlflow/users/create \\
           -H 'Content-Type: application/json' \\
           -d '{"username": "cx-voice", "password": "<new-strong-password>"}'
    Then grant it write access (see docs/runbooks/mlflow.md, "Creating users").

    Add to the repo .env (chmod 600), never to git:
      MLFLOW_TRACKING_URI=http://$BIND_ADDRESS:$PORT
      MLFLOW_TRACKING_USERNAME=cx-voice
      MLFLOW_TRACKING_PASSWORD=<new-strong-password>

    Still to do by hand: set MLFLOW_BACKUP_DEST in $ETC/backup.env and install an SSH key for
    the mlflow user in $HOME_DIR/.ssh. Then follow the smoke test in docs/runbooks/mlflow.md.
EOF
}

[[ $DRY_RUN -eq 1 ]] && echo "DRY RUN: nothing will be changed"
echo "target user: $TARGET_USER, bind: $BIND_ADDRESS:$PORT, default permission: $DEFAULT_PERMISSION"
step_docker_group
step_postgres
step_user_and_venv
step_units
step_polkit
step_report
echo
echo "done"
