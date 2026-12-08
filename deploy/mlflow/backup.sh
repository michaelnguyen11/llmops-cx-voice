#!/usr/bin/env bash
# MLflow backup, run inside the compose `backup` service (make mlflow-backup).
# Writes, timestamped, into /backup (the host dir MLFLOW_BACKUP_DEST):
#   mlflow-<stamp>.dump, mlflow_auth-<stamp>.dump (pg_dump custom format), artifacts-<stamp>.tar.gz
# then keeps the newest MLFLOW_BACKUP_KEEP (default 14) of each kind. Any failure exits non-zero;
# a half-written set is removed. PG* connection settings and PGPASSWORD come from the env.
set -euo pipefail
umask 077  # dumps hold password hashes

KEEP="${MLFLOW_BACKUP_KEEP:-14}"
[[ "$KEEP" =~ ^[1-9][0-9]*$ ]] || { echo "error: MLFLOW_BACKUP_KEEP must be a positive integer" >&2; exit 2; }
OUT=/backup
ARTIFACTS=/mlartifacts
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
FILES=()

cleanup_on_failure() {
  local rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "backup FAILED (exit $rc); removing partial files" >&2
    rm -f -- "${FILES[@]}" 2>/dev/null || true
  fi
  exit "$rc"
}
trap cleanup_on_failure EXIT

[[ -d "$OUT" && -w "$OUT" ]] || { echo "error: $OUT is not a writable directory" >&2; exit 1; }
[[ -d "$ARTIFACTS" ]] || { echo "error: $ARTIFACTS missing" >&2; exit 1; }

echo "backup $STAMP"
for db in mlflow mlflow_auth; do
  f="$OUT/$db-$STAMP.dump"
  FILES+=("$f")
  pg_dump --format=custom --dbname="$db" --file="$f"
  pg_restore --list "$f" >/dev/null # the dump must be readable
  echo "  $db: $(du -h "$f" | cut -f1)"
done
f="$OUT/artifacts-$STAMP.tar.gz"
FILES+=("$f")
tar -C "$ARTIFACTS" -czf "$f" .
echo "  artifacts: $(du -h "$f" | cut -f1)"

# Retention: newest $KEEP of each kind (names sort by stamp). Runs only after a full success.
for prefix in mlflow mlflow_auth artifacts; do
  ext=dump; [[ $prefix == artifacts ]] && ext=tar.gz
  # shellcheck disable=SC2012
  ls -1 "$OUT"/"$prefix"-[0-9]*T*Z."$ext" 2>/dev/null | sort -r | tail -n "+$((KEEP + 1))" |
    while read -r old; do echo "  prune $(basename "$old")"; rm -f -- "$old"; done
done
FILES=()
echo "backup done"
