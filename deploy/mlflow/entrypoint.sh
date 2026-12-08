#!/usr/bin/env bash
# Builds the database URIs and the basic-auth config from env, then execs the server.
# Passwords never appear on a command line (so not in `ps`): the backend URI goes in
# MLFLOW_BACKEND_STORE_URI, the auth URI in a 0600 file under /tmp (inside the container).
# MLflow 3.18 reads: MLFLOW_AUTH_ADMIN_USERNAME / MLFLOW_AUTH_ADMIN_PASSWORD (admin bootstrap
# on first start), MLFLOW_FLASK_SERVER_SECRET_KEY, MLFLOW_AUTH_CONFIG_PATH.
set -euo pipefail

: "${POSTGRES_PASSWORD:?POSTGRES_PASSWORD is not set}"
: "${MLFLOW_AUTH_ADMIN_USERNAME:?MLFLOW_AUTH_ADMIN_USERNAME is not set}"
: "${MLFLOW_AUTH_ADMIN_PASSWORD:?MLFLOW_AUTH_ADMIN_PASSWORD is not set}"
: "${MLFLOW_FLASK_SERVER_SECRET_KEY:?MLFLOW_FLASK_SERVER_SECRET_KEY is not set}"
PG_HOST="${POSTGRES_HOST:-postgres}"
DEFAULT_PERMISSION="${MLFLOW_DEFAULT_PERMISSION:-READ}"
case "$DEFAULT_PERMISSION" in
  READ | EDIT | MANAGE | NO_PERMISSIONS) ;;
  *) echo "error: MLFLOW_DEFAULT_PERMISSION must be READ, EDIT, MANAGE or NO_PERMISSIONS" >&2; exit 2 ;;
esac

# Explicit +psycopg2: SQLAlchemy 2.1 defaults plain postgresql:// to psycopg v3, which is not installed.
# URL-encode the password for the URI. The ini file is read by configparser, where a literal
# % must be written %%, hence the second variable.
ENC_PW="$(python -c 'import os, urllib.parse as u; print(u.quote(os.environ["POSTGRES_PASSWORD"], safe=""))')"
export MLFLOW_BACKEND_STORE_URI="postgresql+psycopg2://mlflow:${ENC_PW}@${PG_HOST}:5432/mlflow"
AUTH_URI="postgresql+psycopg2://mlflow:${ENC_PW}@${PG_HOST}:5432/mlflow_auth"

umask 077
export MLFLOW_AUTH_CONFIG_PATH=/tmp/basic_auth.ini
cat >"$MLFLOW_AUTH_CONFIG_PATH" <<INI
[mlflow]
default_permission = ${DEFAULT_PERMISSION}
database_uri = ${AUTH_URI//%/%%}
authorization_function = mlflow.server.auth:authenticate_request_basic_auth
INI

exec "$@"
