#!/usr/bin/env bash
# Nightly MLflow backup: pg_dump of both databases + rsync of artifacts off the box.
# Runs as OS user mlflow; pg_dump connects over the Unix socket with peer auth (role mlflow),
# so no password or URI is ever on a command line.
# Env (from /etc/mlflow/backup.env): MLFLOW_BACKUP_DEST, MLFLOW_BACKUP_RETENTION_DAYS
set -euo pipefail

: "${MLFLOW_BACKUP_DEST:?set MLFLOW_BACKUP_DEST in /etc/mlflow/backup.env}"
RETENTION_DAYS="${MLFLOW_BACKUP_RETENTION_DAYS:-14}"
PG_SOCKET_DIR=/var/run/postgresql
MARKER=/var/lib/mlflow/backup-failed
STAGE=/srv/mlflow/backups
ARTIFACTS=/srv/mlflow/artifacts
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"

mkdir -p "$STAGE"
echo "pg_dump -> $STAGE ($STAMP)"
for db in mlflow mlflow_auth; do
  pg_dump --format=custom --host="$PG_SOCKET_DIR" --username=mlflow \
    --file="$STAGE/$db-$STAMP.dump" "$db"
done

echo "retention: dumps older than ${RETENTION_DAYS} days"
find "$STAGE" -name '*.dump' -mtime "+${RETENTION_DAYS}" -delete

# Dumps mirror the local retention window; artifacts are append-only (no --delete) so an
# accidental local deletion never propagates to the backup.
rsync -a --delete "$STAGE/" "${MLFLOW_BACKUP_DEST%/}/dumps/"
rsync -a "$ARTIFACTS/" "${MLFLOW_BACKUP_DEST%/}/artifacts/"
rm -f "$MARKER"
echo "backup done"
