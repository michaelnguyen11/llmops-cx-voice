#!/usr/bin/env bash
# One-time GB10 host setup for the self-hosted MLflow server (task 0.7, ADR-009).
# REVIEW BEFORE RUNNING. Run with sudo:
#   sudo bash deploy/host-setup.sh [--bind-address 127.0.0.1] [--port 5000] [--user <login>] [--dry-run]
# Idempotent: safe to re-run. Existing secrets and /etc/mlflow/backup.env are never overwritten.
#
# SECURITY NOTES
# - Step (a) adds the target user to the docker group. That makes the user root-equivalent on
#   this host (anyone in the docker group can mount / into a container). Only do it for people
#   who already have root.
# - The docker step (a) and the polkit step (f) serve tasks 0.2 and 0.5 (container runtime,
#   cxv queue stopping Ollama). They are bundled here for one-time convenience, not because
#   MLflow needs them.
# - The database uses PostgreSQL peer auth over the Unix socket (OS user mlflow = role mlflow),
#   so there is no database password anywhere. Admin credentials live only in
#   /etc/mlflow/mlflow.env (root:mlflow 0640) and are never printed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$SCRIPT_DIR/mlflow"

BIND_ADDRESS="127.0.0.1"
PORT=5000
DRY_RUN=0
TARGET_USER="${SUDO_USER:-}"
DEFAULT_PERMISSION="READ"
ETC=/etc/mlflow
HOME_DIR=/srv/mlflow
ENV_FILE="$ETC/mlflow.env"

usage() {
  cat <<'USAGE'
Usage: sudo bash deploy/host-setup.sh [options]
  --bind-address ADDR   address MLflow listens on (default 127.0.0.1: this host only; reach
                        the UI with an SSH tunnel). 0.0.0.0 is refused unless --allow-any
  --port N              listen port (default 5000)
  --user LOGIN          existing user to add to docker (root-equivalent!) and to grant the
                        ollama polkit rule (default: $SUDO_USER)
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

[[ -n "$BIND_ADDRESS" ]] || { echo "error: empty --bind-address" >&2; exit 2; }
if [[ "$BIND_ADDRESS" == "0.0.0.0" && $ALLOW_ANY -eq 0 ]]; then
  echo "error: refusing to bind 0.0.0.0 without --allow-any" >&2; exit 2
fi
[[ "$DEFAULT_PERMISSION" =~ ^(READ|NO_PERMISSIONS)$ ]] || { echo "error: bad --default-permission" >&2; exit 2; }
[[ "$PORT" =~ ^[0-9]+$ ]] || { echo "error: bad --port" >&2; exit 2; }
[[ -n "$TARGET_USER" && "$TARGET_USER" != "root" ]] || { echo "error: cannot tell the invoking user; pass --user" >&2; exit 2; }
id -u "$TARGET_USER" >/dev/null 2>&1 || { echo "error: user '$TARGET_USER' does not exist; pass a valid --user" >&2; exit 2; }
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

# install_rendered SRC DEST MODE OWNER:GROUP [SED_ARGS...]: render SRC with sed (if args), install.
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

step_docker_group() {
  step "(a) add $TARGET_USER to the docker group (makes the user root-equivalent)"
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

# Must run before anything that chowns to mlflow. The user comes first, then /etc/mlflow as
# root:mlflow 0750 so mlflow.service can read basic_auth.ini (MLflow silently skips an
# unreadable file and then fails with a KeyError). install -d also fixes the mode on re-runs.
step_user_and_dirs() {
  step "(b) mlflow system user, $HOME_DIR and $ETC (root:mlflow 0750)"
  if id mlflow >/dev/null 2>&1; then
    note "user mlflow exists"
  else
    run useradd --system --home-dir "$HOME_DIR" --shell /usr/sbin/nologin --user-group mlflow
  fi
  run install -d -m 0750 -o root -g mlflow "$ETC"
  run install -d -m 0750 -o mlflow -g mlflow "$HOME_DIR" "$HOME_DIR/artifacts" "$HOME_DIR/backups" "$HOME_DIR/bin"
  run install -d -m 0700 -o mlflow -g mlflow "$HOME_DIR/.ssh"
}

# The first local rule that matches role mlflow on its databases must be peer, otherwise the
# passwordless socket login fails. Ubuntu's default "local all all peer" satisfies this.
check_pg_hba_peer() {
  local method
  method="$(runuser -u postgres -- psql -tAc "SELECT auth_method FROM pg_hba_file_rules
    WHERE type='local' AND ('all'=ANY(database) OR 'mlflow'=ANY(database))
      AND ('all'=ANY(user_name) OR 'mlflow'=ANY(user_name))
    ORDER BY line_number LIMIT 1")"
  if [[ "$method" == "peer" ]]; then
    note "pg_hba: first matching local rule for role mlflow is peer (ok)"
  else
    echo "error: first pg_hba.conf local rule for mlflow is '${method:-none}', need 'local all mlflow peer'." >&2
    echo "       add that line above the others (see docs/runbooks/mlflow.md) and reload postgresql." >&2
    exit 1
  fi
}

write_env_file() {
  local secret admin tmp
  secret="$(openssl rand -hex 32)"; admin="$(openssl rand -hex 16)"
  tmp="$(mktemp)"
  cat >"$tmp" <<EOF
MLFLOW_FLASK_SERVER_SECRET_KEY=$secret
MLFLOW_AUTH_ADMIN_USERNAME=admin
MLFLOW_AUTH_ADMIN_PASSWORD=$admin
EOF
  install -m 0640 -o root -g mlflow "$tmp" "$ENV_FILE"
  rm -f "$tmp"
  note "wrote $ENV_FILE (root:mlflow 0640, values are not printed)"
}

step_postgres() {
  step "(c) PostgreSQL from apt, peer-auth role and databases, $ENV_FILE"
  run apt-get update
  run apt-get install -y postgresql postgresql-client rsync python3-venv jq
  run systemctl enable --now postgresql
  if [[ $DRY_RUN -eq 1 ]]; then
    note "would create $ENV_FILE (0640 root:mlflow) once with a generated Flask secret key and"
    note "  admin credentials (MLFLOW_AUTH_ADMIN_USERNAME / MLFLOW_AUTH_ADMIN_PASSWORD); an"
    note "  existing file is kept as is"
    note "would CREATE ROLE mlflow LOGIN (no password), DATABASES mlflow and mlflow_auth"
    note "would verify pg_hba.conf has a peer rule for role mlflow on the local socket"
    return 0
  fi
  if [[ -f "$ENV_FILE" ]]; then
    note "$ENV_FILE exists, keeping it"
    run chown root:mlflow "$ENV_FILE"
    run chmod 0640 "$ENV_FILE"
  else
    write_env_file
  fi
  if runuser -u postgres -- psql -tAc "SELECT 1 FROM pg_roles WHERE rolname='mlflow'" | grep -q 1; then
    note "role mlflow exists, making sure it has LOGIN and no password"
    runuser -u postgres -- psql -q <<<"ALTER ROLE mlflow LOGIN PASSWORD NULL;"
  else
    runuser -u postgres -- psql -q <<<"CREATE ROLE mlflow LOGIN;"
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
  check_pg_hba_peer
}

step_venv() {
  step "(d) the server venv in $HOME_DIR/venv"
  install_rendered "$SRC/requirements.txt" "$HOME_DIR/requirements.txt" 0644 mlflow:mlflow
  if [[ -x "$HOME_DIR/venv/bin/python" ]]; then
    note "venv exists"
  else
    run runuser -u mlflow -- python3 -m venv "$HOME_DIR/venv"
  fi
  run runuser -u mlflow -- "$HOME_DIR/venv/bin/pip" install --quiet -r "$HOME_DIR/requirements.txt"
}

step_units() {
  step "(e) render and install mlflow.service, basic_auth.ini and the backup timer (bind $BIND_ADDRESS:$PORT)"
  install_rendered "$SRC/basic_auth.ini.template" "$ETC/basic_auth.ini" 0640 root:mlflow \
    -e "s|@DEFAULT_PERMISSION@|$DEFAULT_PERMISSION|"
  if [[ -f "$ETC/backup.env" ]]; then
    note "$ETC/backup.env exists, keeping it"
  else
    install_rendered "$SRC/backup.env.template" "$ETC/backup.env" 0640 root:mlflow
  fi
  install_rendered "$SRC/mlflow-backup.sh" "$HOME_DIR/bin/mlflow-backup.sh" 0755 mlflow:mlflow
  install_rendered "$SRC/mlflow.service" /etc/systemd/system/mlflow.service 0644 root:root \
    -e "s|@BIND_ADDRESS@|$BIND_ADDRESS|" -e "s|@PORT@|$PORT|"
  install_rendered "$SRC/mlflow-backup.service" /etc/systemd/system/mlflow-backup.service 0644 root:root
  install_rendered "$SRC/mlflow-backup-failed@.service" /etc/systemd/system/mlflow-backup-failed@.service 0644 root:root
  install_rendered "$SRC/mlflow-backup.timer" /etc/systemd/system/mlflow-backup.timer 0644 root:root
  run systemctl daemon-reload
  run systemctl enable --now mlflow.service
  run systemctl enable --now mlflow-backup.timer
  note "set MLFLOW_BACKUP_DEST in $ETC/backup.env, or the nightly backup will fail loudly"
}

step_polkit() {
  step "(f) polkit rule: $TARGET_USER may start/stop/restart ollama.service without a password"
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
  step "(g) next steps"
  cat <<EOF
    MLflow URL:   http://$BIND_ADDRESS:$PORT
    Admin login:  user "admin"; the password is in $ETC/mlflow.env (root only), key
                  MLFLOW_AUTH_ADMIN_PASSWORD. Read it on a terminal only:
                    sudo grep MLFLOW_AUTH_ADMIN_PASSWORD $ETC/mlflow.env
    Note: HTTP basic auth is cleartext. Bound to 127.0.0.1 it never leaves this host; from a
    laptop use: ssh -L $PORT:127.0.0.1:$PORT <gb10>. Add TLS before binding a LAN address.

    Create the cx-voice user (on this host, or through the SSH tunnel). "curl -u admin" prompts
    for the admin password; the new password is read silently and sent on stdin, so neither
    appears on a command line:
      read -rsp 'new cx-voice password: ' NEWPW; echo
      jq -n --arg p "\$NEWPW" '{username: "cx-voice", password: \$p}' | \\
        curl -u admin -X POST http://$BIND_ADDRESS:$PORT/api/2.0/mlflow/users/create \\
             -H 'Content-Type: application/json' -d @-
      unset NEWPW
    (A netrc file with mode 0600 and curl --netrc-file works too.)
    Then grant it write access (see docs/runbooks/mlflow.md, "Creating users").

    Add to the repo .env (chmod 600), never to git:
      MLFLOW_TRACKING_URI=http://$BIND_ADDRESS:$PORT
      MLFLOW_TRACKING_USERNAME=cx-voice
      MLFLOW_TRACKING_PASSWORD=<the cx-voice password>

    Still to do by hand: set MLFLOW_BACKUP_DEST in $ETC/backup.env and install an SSH key for
    the mlflow user in $HOME_DIR/.ssh. Then follow the smoke test in docs/runbooks/mlflow.md.
    Backup failure marker: if /var/lib/mlflow/backup-failed exists, the last nightly run failed.
EOF
}

[[ $DRY_RUN -eq 1 ]] && echo "DRY RUN: nothing will be changed"
echo "target user: $TARGET_USER, bind: $BIND_ADDRESS:$PORT, default permission: $DEFAULT_PERMISSION"
step_docker_group
step_user_and_dirs
step_postgres
step_venv
step_units
step_polkit
step_report
echo
echo "done"
