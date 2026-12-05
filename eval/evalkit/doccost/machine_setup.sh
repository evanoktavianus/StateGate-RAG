#!/bin/bash
# Prepares an Ubuntu 24.04 machine for the timing tests: the local disk as the work disk, PostgreSQL 18 with pgvector, the Python
# environment, the code tree and the snapshots, each restored as a private cluster with the timing machines' settings.
#
# Run from a machine whose ssh agent holds a key the data source accepts (nothing secret is copied to the machine); the data source
# (USER@SOURCE, read only) is the one argument:
#     ssh -A USER@HOST 'CODE=<tree> CODE_DIR=<dir> SNAP_DIR=<dir> PAIRS_FILE=<file> bash -s -- USER@SOURCE' < machine_setup.sh
#     ssh -A USER@HOST 'SIZES="x1 x3" CODE=<tree> CODE_DIR=<dir> SNAP_DIR=<dir> PAIRS_FILE=<file> bash -s -- USER@SOURCE' < machine_setup.sh
#
# Settings (environment):
#   DEV    the disk to format and mount (default /dev/nvme0n1; formatted only if it holds no file system)
#   WORK   its mount point (default /work); everything is written under $WORK/doccost
#   CODE       the code tree on the source, CODE_DIR/code_$CODE (engine plus this package; its COMMIT file must say $CODE)
#   CODE_DIR   the folder on the source that holds code_$CODE
#   SNAP_DIR   the folder on the source that holds the snapshot folders (${SNAP}_x1, ...)
#   PAIRS_FILE the fixed pairs file on the source (pairs.json)
#   SIZES  snapshots to restore, among x1 x3 x10 (default x1); x30 and x100 are made from x10 with `copies` (see the package doc)
#   SNAP   snapshot family (default union_snap_daef3c6)
# Each size gets a private cluster: x1 port 5441, x3 5444, x10 5442, socket $WORK/doccost/<size>/sock, trust on that socket only.
set -euo pipefail
DEV=${DEV:-/dev/nvme0n1}
WORK=${WORK:-/work}
usage() { echo "usage: CODE=<tree> CODE_DIR=<dir> SNAP_DIR=<dir> PAIRS_FILE=<file> bash machine_setup.sh USER@SOURCE" >&2; exit 2; }
SRC=${1:-}
[ -n "$SRC" ] || usage
[ -n "${CODE:-}" ] && [ -n "${CODE_DIR:-}" ] && [ -n "${SNAP_DIR:-}" ] && [ -n "${PAIRS_FILE:-}" ] || usage
SIZES=${SIZES:-x1}
SNAP=${SNAP:-union_snap_daef3c6}
PG_VERSION=18.7-1.pgdg24.04+5
PGVECTOR_VERSION=0.8.7-2.pgdg24.04+1
D=$WORK/doccost
SSH="ssh -n -o BatchMode=yes -o StrictHostKeyChecking=accept-new $SRC"
say() { echo "$(date -u +%T) $*"; }

say "work disk"
if ! mountpoint -q "$WORK"; then
  if ! sudo blkid "$DEV" > /dev/null 2>&1; then sudo mkfs.ext4 -q -F -L work "$DEV"; fi
  sudo mkdir -p "$WORK"
  sudo mount -o noatime "$DEV" "$WORK"
  grep -q " $WORK " /etc/fstab || echo "LABEL=work $WORK ext4 noatime,nofail 0 2" | sudo tee -a /etc/fstab > /dev/null
fi
sudo mkdir -p "$D"
sudo chown "$(id -un)":"$(id -gn)" "$D"

say "packages"
if ! dpkg -s postgresql-18 > /dev/null 2>&1; then
  sudo apt-get -qq update
  sudo apt-get -qq install -y curl ca-certificates gnupg > /dev/null
  sudo install -d /usr/share/postgresql-common/pgdg
  sudo curl -fsSL -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc https://www.postgresql.org/media/keys/ACCC4CF8.asc
  echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt noble-pgdg main" | sudo tee /etc/apt/sources.list.d/pgdg.list > /dev/null
  sudo apt-get -qq update
  pin() { apt-cache madison "$1" | awk -v v="$2" '$3 == v {f = 1} END {if (f) print "=" v}'; }
  p=$(pin postgresql-18 "$PG_VERSION"); v=$(pin postgresql-18-pgvector "$PGVECTOR_VERSION")
  [ -n "$p" ] || say "NOTE postgresql-18 $PG_VERSION is not offered: the newest is installed (listed below)"
  [ -n "$v" ] || say "NOTE postgresql-18-pgvector $PGVECTOR_VERSION is not offered: the newest is installed (listed below)"
  sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y "postgresql-18$p" "postgresql-18-jit$p" "postgresql-18-pgvector$v" zstd fio python3-venv > /dev/null
  sudo systemctl disable --now postgresql > /dev/null 2>&1 || true   # the packaged cluster is not used
fi

say "python environment"
if [ ! -x "$D/venv_dc/bin/python" ]; then
  python3 -m venv "$D/venv_dc"
  "$D/venv_dc/bin/pip" -q install annotated-doc==0.0.7 annotated-types==0.8.0 anyio==4.16.0 certifi==2026.11.20 click==8.5.1 fastapi==0.165.0 \
    h11==0.16.0 httpcore==1.0.9 httpx==0.29.0 idna==3.20 iniconfig==2.3.1 numpy==2.5.5 opentelemetry-api==1.45.2 packaging==26.4 pluggy==1.7.0 \
    psycopg==3.3.9 psycopg-binary==3.3.9 psycopg-pool==3.3.3 pydantic==2.14.4 pydantic_core==2.50.5 Pygments==2.21.0 pytest==9.2.0 \
    PyYAML==6.0.4 starlette==1.10.0 typing-inspection==0.4.5 typing_extensions==4.16.0 uvicorn==0.55.0
fi

say "code tree $CODE"
if [ ! -f "$D/code_$CODE/COMMIT" ]; then
  $SSH "cd $CODE_DIR && tar chf - --exclude=__pycache__ code_$CODE" | tar -C "$D" -xf -
fi
[ "$(cat "$D/code_$CODE/COMMIT")" = "$CODE" ] || { say "the code tree's COMMIT file does not say $CODE"; exit 1; }
want=$($SSH "cd $CODE_DIR/code_$CODE && find src eval tests -type f -name '*.py' | LC_ALL=C sort | xargs md5sum | md5sum")
have=$(cd "$D/code_$CODE" && find src eval tests -type f -name '*.py' | LC_ALL=C sort | xargs md5sum | md5sum)
[ "$want" = "$have" ] || { say "the code tree differs from the source's"; exit 1; }
say "code tree matches the source (engine $(cat "$D/code_$CODE/ENGINE_COMMIT"))"

say "pairs file"
[ -f "$D/pairs.json" ] || $SSH "cat $PAIRS_FILE" > "$D/pairs.json"
echo "de734f7ba916aa04ffa42bf846e6634d  $D/pairs.json" | md5sum -c --quiet

port_of() { case $1 in x1) echo 5441;; x3) echo 5444;; x10) echo 5442;; *) echo "no port for $1" >&2; exit 1;; esac; }
for S in $SIZES; do
  R=$D/$S; P=$(port_of "$S"); PGD=$R/data/pg/18
  if [ ! -d "$PGD" ]; then
    say "snapshot ${SNAP}_$S"
    mkdir -p "$R" "$D/snapinfo"
    t=$(date +%s)
    $SSH "cat $SNAP_DIR/${SNAP}_$S/snap.tar.zst" | tee >(sha256sum | awk '{print $1}' > "$D/snapinfo/${S}_archive.sha256") | zstd -dcq | tar -C "$R" -xf -
    sleep 2
    $SSH "cat $SNAP_DIR/${SNAP}_$S/build_combined.json" > "$D/snapinfo/${S}_build.json"
    got=$(cat "$D/snapinfo/${S}_archive.sha256"); exp=$($SSH "awk '{print \$1}' $SNAP_DIR/${SNAP}_$S/snap.sha256")
    [ "$got" = "$exp" ] || { say "snapshot $S: sha256 $got, expected $exp"; exit 1; }
    say "snapshot $S unpacked in $(( $(date +%s) - t )) s, sha256 matches"
  fi
  mkdir -p "$R/sock" "$R/log"
  printf "port = %s\nlisten_addresses = ''\nunix_socket_directories = '%s'\nshared_buffers = '8GB'\neffective_cache_size = '20GB'\nmax_connections = 200\nlogging_collector = off\nssl = off\n" "$P" "$R/sock" > /tmp/pgconf.$$
  sudo cp /tmp/pgconf.$$ "$PGD/postgresql.conf"; rm -f /tmp/pgconf.$$
  echo "local all all trust" | sudo tee "$PGD/pg_hba.conf" > /dev/null
  sudo truncate -s 0 "$PGD/pg_ident.conf"; sudo rm -f "$PGD/postgresql.auto.conf"
  sudo chown -R postgres:postgres "$R/data" "$R/sock" "$R/log"; sudo chmod 755 "$R/sock"; sudo chmod 700 "$PGD"   # the socket is reachable by the login user; trust is on this socket only
  sudo -u postgres /usr/lib/postgresql/18/bin/pg_ctl -D "$PGD" -l "$R/log/postgres.log" -w status < /dev/null > /dev/null 2>&1 || \
    sudo -u postgres /usr/lib/postgresql/18/bin/pg_ctl -D "$PGD" -l "$R/log/postgres.log" -w start < /dev/null > /dev/null
  DSN="host=$R/sock port=$P user=postgres dbname=stategate"
  (cd "$D/code_$CODE" && PYTHONPATH=src:eval "$D/venv_dc/bin/python" -m evalkit.doccost load --dsn "$DSN" --namespace union --files "$R/data/unionfiles" \
     --build "$D/snapinfo/${S}_build.json" --out "$D/snapinfo/load_$S.json" > /dev/null)
  python3 -c "
import json, sys
d = json.load(open('$D/snapinfo/load_$S.json'))
ok = d.get(\"world_digest_is_the_build's\")
print('$S', {k: d.get(k) for k in ('documents', 'passages', 'bytes')}, 'world digest is the build\'s:', ok)
sys.exit(0 if ok else 1)"
  say "$S cluster: $(psql "$DSN" -Atc "select current_setting('server_version'), current_setting('shared_buffers'), current_setting('max_connections'), current_setting('effective_cache_size'), coalesce(nullif(current_setting('temp_tablespaces'), ''), 'none')" | tr '|' ' ')"
done

say "machine"
echo "cpu: $(lscpu | awk -F: '/Model name/ {gsub(/^ +/, "", $2); print $2; exit}'), $(nproc) vCPU, $(free -g | awk '/Mem:/ {print $2}') GB"
echo "postgresql: $(dpkg-query -W -f '${Version}' postgresql-18), pgvector: $(dpkg-query -W -f '${Version}' postgresql-18-pgvector)"
echo "python: $("$D/venv_dc/bin/python" -V)"
echo "work disk: $(df -h "$WORK" | awk 'NR==2 {print $2, "size,", $4, "free"}')"
say "SETUP DONE"
