#!/usr/bin/env bash
# A snapshot of the union repository of one size (python -m evalkit.scaling.union build), saved once and restored on any machine of
# the same PostgreSQL major version and pgvector build.
#
#   scripts/union_snapshot.sh save    BUILD.json OUTDIR   on the build machine: the cluster is stopped cleanly, its data directory and
#                                                         the version files of the build are packed (tar, zstd) into OUTDIR/snap.tar.zst,
#                                                         with OUTDIR/snap.sha256 and a copy of BUILD.json; the cluster is started again
#   scripts/union_snapshot.sh restore SNAPDIR             on a fresh machine: the archive's sha256 is checked, the cluster is stopped, its
#                                                         data directory replaced by the snapshot's, the version files put back where the
#                                                         build had them, the cluster started, and `union verify` run: the namespace's
#                                                         rows, row digests and files, and the world loaded from it, must be the build's
#
# The cluster is PG_VERSION/PG_CLUSTER (default 18/main, Debian's pg_ctlcluster); its data directory is read from pg_lsclusters.
# Every step that fails stops the script with a non-zero status; the seconds of each step are printed. Run from the tree's root with
# PYTHONPATH=src:eval and DATABASE_URL set, and PYTHON naming the interpreter (default python3).
set -euo pipefail
V=${PG_VERSION:-18}; C=${PG_CLUSTER:-main}; PY=${PYTHON:-python3}
datadir() { pg_lsclusters -h | awk -v v="$V" -v c="$C" '$1 == v && $2 == c {print $6}'; }
field() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }
t() { echo "$(date -u +%T) $*"; }
since() { echo $(( $(date +%s) - $1 )); }
case "${1:-}" in
save)
  build=$2; out=$3
  D=$(datadir); [ -n "$D" ] && [ -d "$D" ] || { echo "union_snapshot: no data directory for cluster $V/$C"; exit 2; }
  files=$(field "$build" files); [ -d "$files" ] || { echo "union_snapshot: the build's files $files are not here"; exit 2; }
  mkdir -p "$out"; s=$(date +%s)
  pg_ctlcluster "$V" "$C" stop -m fast; t "cluster stopped"
  tar -C / -cf - "${D#/}" "${files#/}" | zstd -T0 -3 -q -o "$out/snap.tar.zst"
  t "packed in $(since $s) s: $(stat -c %s "$out/snap.tar.zst") bytes"
  (cd "$out" && sha256sum snap.tar.zst > snap.sha256)
  cp "$build" "$out/build.json"
  printf '{"data_directory": "%s", "files": "%s", "pg_version": "%s", "cluster": "%s"}\n' "$D" "$files" "$V" "$C" > "$out/where.json"
  pg_ctlcluster "$V" "$C" start; until pg_isready -q; do sleep 0.2; done
  t "saved in $(since $s) s: $(cat "$out/snap.sha256")" ;;
restore)
  snap=$2
  s=$(date +%s)
  (cd "$snap" && sha256sum -c --quiet snap.sha256) || { echo "union_snapshot: the archive does not match its sha256"; exit 3; }
  t "sha256 checked in $(since $s) s"
  D=$(datadir); want=$(field "$snap/where.json" data_directory); files=$(field "$snap/where.json" files)
  [ "$D" = "$want" ] || { echo "union_snapshot: this cluster's data directory is $D, the snapshot's $want"; exit 2; }
  pg_ctlcluster "$V" "$C" stop -m fast || true
  rm -rf "$D" "$files"
  zstd -dc -T0 "$snap/snap.tar.zst" | tar -C / -xf -
  t "unpacked in $(since $s) s"
  pg_ctlcluster "$V" "$C" start; until pg_isready -q; do sleep 0.2; done
  t "cluster started in $(since $s) s"
  "$PY" -m evalkit.scaling.union verify --build "$snap/build.json" --namespace "$(field "$snap/build.json" namespace)" --files "$files"
  t "restored and verified in $(since $s) s" ;;
*)
  sed -n 2,17p "$0"; exit 1 ;;
esac
