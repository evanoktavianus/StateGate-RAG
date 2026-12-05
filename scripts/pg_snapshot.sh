#!/usr/bin/env bash
# A PostgreSQL database saved once as a copy of its data directory and restored on other machines, so that every machine measures
# the very index that was built (an HNSW build is not deterministic: two builds of one table give two graphs).
#
#   scripts/pg_snapshot.sh save DIR        stops the cluster cleanly, writes DIR/snapshot.tar.zst (the data directory, tar + zstd)
#                                          and DIR/snapshot.sha256, then starts the cluster again
#   scripts/pg_snapshot.sh restore FILE SHA256
#                                          refuses FILE unless its sha256 is SHA256; then stops the cluster, replaces the data
#                                          directory with FILE's, starts the cluster and waits until it accepts connections
#
# PGDATA names the data directory. PG_STOP and PG_START stop and start the cluster and PG_READY says when it accepts connections,
# each a shell command (default: pg_ctl on PGDATA, and pg_isready; on Debian, for
# example, PG_STOP="pg_ctlcluster 18 main stop" PG_START="pg_ctlcluster 18 main start"). The machine restoring a copy must run the
# same PostgreSQL major version and pgvector as the one that saved it. The measuring programs check the restored database against
# the build's own record (row and page digests) before they measure anything.
set -euo pipefail
: "${PGDATA:?set PGDATA to the data directory}"
PG_STOP=${PG_STOP:-pg_ctl -D "$PGDATA" -m fast -w stop}
PG_START=${PG_START:-pg_ctl -D "$PGDATA" -w -l "$PGDATA.log" start}
PG_READY=${PG_READY:-pg_isready -q}
parent=$(dirname "$PGDATA")
base=$(basename "$PGDATA")

case "${1:-}" in
  save)
    dir=${2:?save DIR}
    mkdir -p "$dir"
    eval "$PG_STOP"
    tar -C "$parent" -cf - "$base" | zstd -T0 -3 -q -f -o "$dir/snapshot.tar.zst"
    (cd "$dir" && sha256sum snapshot.tar.zst > snapshot.sha256)
    eval "$PG_START"
    cat "$dir/snapshot.sha256"
    ;;
  restore)
    file=${2:?restore FILE SHA256}
    want=${3:?restore FILE SHA256}
    got=$(sha256sum "$file" | cut -d' ' -f1)
    if [ "$got" != "$want" ]; then
      echo "pg_snapshot: $file has sha256 $got, not $want: not restored" >&2
      exit 1
    fi
    eval "$PG_STOP" || true
    rm -rf "${PGDATA:?}"
    zstd -dc -T0 "$file" | tar -x -C "$parent"
    [ -d "$PGDATA" ] || { echo "pg_snapshot: $file holds no $base directory" >&2; exit 1; }
    eval "$PG_START"
    until eval "$PG_READY"; do sleep 0.2; done
    echo "restored $file ($got)"
    ;;
  *)
    echo "usage: $0 save DIR | restore FILE SHA256" >&2
    exit 2
    ;;
esac
