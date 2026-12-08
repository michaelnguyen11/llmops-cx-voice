#!/usr/bin/env bash
# Nightly MLflow backup: pg_dump of both databases + rsync of artifacts off the box.
# Env (from /etc/mlflow/mlflow.env and /etc/mlflow/backup.env):
#   MLFLOW_BACKEND_URI, MLFLOW_AUTH_DB_URI, MLFLOW_BACKUP_DEST, MLFLOW_BACKUP_RETENTION_DAYS
set -euo pipefail

: "${MLFLOW_BACKEND_URI:?}" "${MLFLOW_AUTH_DB_URI:?}"
: "${MLFLOW_BACKUP_DEST:?set MLFLOW_BACKUP_DEST in /etc/mlflow/backup.env}"
RETENTION_DAYS="${MLFLOW_BACKUP_RETENTION_DAYS:-14}"
STAGE=/srv/mlflow/backups
ARTIFACTS=/srv/mlflow/artifacts
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"

mkdir -p "$STAGE"
echo "pg_dump -> $STAGE ($STAMP)"
pg_dump --format=custom --file="$STAGE/mlflow-$STAMP.dump" "$MLFLOW_BACKEND_URI"
pg_dump --format=custom --file="$STAGE/mlflow_auth-$STAMP.dump" "$MLFLOW_AUTH_DB_URI"

echo "retention: dumps older than ${RETENTION_DAYS} days"
find "$STAGE" -name '*.dump' -mtime "+${RETENTION_DAYS}" -delete

# Dumps mirror the local retention window; artifacts are append-only (no --delete) so an
# accidental local deletion never propagates to the backup.
rsync -a --delete "$STAGE/" "${MLFLOW_BACKUP_DEST%/}/dumps/"
rsync -a "$ARTIFACTS/" "${MLFLOW_BACKUP_DEST%/}/artifacts/"
echo "backup done"
