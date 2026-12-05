#!/usr/bin/env bash
# The combined snapshot of one union size: the full namespace and its latest namespace (derived by SQL, evalkit.scaling.union_latest) in ONE cluster snapshot, so a
# shard restores once. The full-only snapshot of scripts/union_snapshot.sh is not changed and stays for the cells that read only the full namespace.
#
#   scripts/union_combined.sh build   BUILD.json OUTDIR   on a machine where the full-only snapshot is restored (80 GB volume): derives the latest namespace,
#                                                         writes OUTDIR/build_combined.json (the full-only record plus `latest` and `full_equals_full_only`), stops the
#                                                         cluster, packs the data directory, the full files and the latest files into OUTDIR/snap.tar.zst with snap.sha256
#   scripts/union_combined.sh restore SNAPDIR             on a fresh machine: sha256 checked, data directory and both file folders replaced, cluster started, then
#                                                         the deep check with FULL_VERIFY=1 (the first restore of a size: every row and file by digest), else the quick
#                                                         check (free space, row counts against the record, the loader's world digest; a mismatch stops with exit 4)
# Run from the tree's root with PYTHONPATH=src:eval, DATABASE_URL set and PYTHON naming the interpreter. Every step prints its seconds.
set -euo pipefail
V=${PG_VERSION:-18}; C=${PG_CLUSTER:-main}; PY=${PYTHON:-python3}
datadir() { pg_lsclusters -h | awk -v v="$V" -v c="$C" '$1 == v && $2 == c {print $6}'; }
field() { "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); [d := d[k] for k in sys.argv[2].split('.')]; print(d)" "$1" "$2"; }
t() { echo "$(date -u +%T) $*"; }
since() { echo $(( $(date +%s) - $1 )); }
case "${1:-}" in
build)
  build=$2; out=$3; mkdir -p "$out"; s=$(date +%s)
  D=$(datadir); files=$(field "$build" files); lfiles="${files}_latest"
  "$PY" -m evalkit.scaling.union_latest --build "$build" --latest-files "$lfiles" --out "$out/build_combined.json"; t "latest derived in $(since $s) s"
  pg_ctlcluster "$V" "$C" stop -m fast; t "cluster stopped"
  tar -C / -cf - "${D#/}" "${files#/}" "${lfiles#/}" | zstd -T0 -3 -q -o "$out/snap.tar.zst"
  t "packed in $(since $s) s: $(stat -c %s "$out/snap.tar.zst") bytes"
  (cd "$out" && sha256sum snap.tar.zst > snap.sha256)
  printf '{"data_directory": "%s", "files": "%s", "latest_files": "%s", "pg_version": "%s", "cluster": "%s"}\n' "$D" "$files" "$lfiles" "$V" "$C" > "$out/where.json"
  pg_ctlcluster "$V" "$C" start; until pg_isready -q; do sleep 0.2; done
  t "saved in $(since $s) s: $(cat "$out/snap.sha256")" ;;
restore)
  snap=$2; s=$(date +%s)
  (cd "$snap" && sha256sum -c --quiet snap.sha256) || { echo "union_combined: the archive does not match its sha256"; exit 3; }
  t "sha256 checked in $(since $s) s"
  D=$(datadir); want=$(field "$snap/where.json" data_directory); files=$(field "$snap/where.json" files); lfiles=$(field "$snap/where.json" latest_files)
  [ "$D" = "$want" ] || { echo "union_combined: this cluster's data directory is $D, the snapshot's $want"; exit 2; }
  pg_ctlcluster "$V" "$C" stop -m fast || true
  rm -rf "$D" "$files" "$lfiles"
  zstd -dc -T0 "$snap/snap.tar.zst" | tar -C / -xf -
  t "unpacked in $(since $s) s"
  pg_ctlcluster "$V" "$C" start; until pg_isready -q; do sleep 0.2; done
  t "cluster started in $(since $s) s"
  if [ "${FULL_VERIFY:-0}" = 1 ]; then  # the first restore of a size: every row and file by digest
    "$PY" -m evalkit.scaling.union_latest --verify "$snap/build_combined.json" || exit 4
  else                                  # every later machine: free space, row counts per table, the loader's world digest; a mismatch stops it
    "$PY" -m evalkit.scaling.union_latest --quick-verify "$snap/build_combined.json" || exit 4
  fi
  t "restored and verified in $(since $s) s" ;;
*)
  sed -n 2,13p "$0"; exit 1 ;;
esac
