"""A collection of one size: its repository namespace in PostgreSQL and the engine World loaded from it.

Three ways to have one:

  * a restored snapshot (sizes x1 and x10): see `restore` and the package docstring for the layout;
  * the small synthetic collection made here from the repository's own data (`build_synthetic`): the paper's synthetic documents
    (eval/data/documents/docs.json, chunks.jsonl.gz and the stored vectors), a chosen number of them replayed into a World under the
    `policy_analysis` workflow (docflow.support.synthetic) and written by the engine's own writer (world_store.save_world);
  * either of them grown by copies (`copies.make_copies`).

In every case the World of a run is loaded from PostgreSQL by the engine's loader (`world_store.load_world`), with the release rights
"anyone", as the union snapshots are loaded."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from . import record, store

RIGHTS = "anyone"
ROOT = record.ROOT
DATA = ROOT / "eval" / "data" / "documents"
WORKFLOW_FILE = ROOT / "tests" / "fixtures" / "policy_analysis.yml"


@dataclass
class Loaded:
    repo: object
    world: object
    seconds: float


def load(dsn: str, namespace: str, files: str | Path) -> Loaded:
    """The World as the namespace holds it (`world_store.load_world`, rights "anyone") and the repository it was read from."""
    from docflow.stores.world_store import load_world

    repo = store.open_repository(dsn, namespace, files)
    t = time.perf_counter()
    world = load_world(repo, release_by=RIGHTS, approve_by=RIGHTS)
    return Loaded(repo, world, round(time.perf_counter() - t, 3))


# The digest of a loaded world, as the snapshot builds record it (`world_digest` in build.json), so that a restored snapshot can be checked.

def _doc_record(world, d) -> list:
    return [d.workspace, d.owner, d.workflow, [list(e) for e in d.timeline.entries], sorted(d.invited), list(d.shas), list(d.actors),
            world.unit_of(d), d.timeline.version, d.timeline.state]


def _user_record(u) -> list:
    return [u.org, list(u.groups), u.org_admin, u.unit, list(u.positions), sorted(u.attrs.items())]


def world_record(world) -> dict:
    return {"workflows": {n: world.released[n]["sha256"] for n in sorted(world.workflows)},
            "orgs": sorted(world.orgs, key=str),
            "people": {p: _user_record(u) for p, u in sorted(world.users.items())},
            "workspaces": {k: [ws.org, sorted(ws.members.items()), sorted(ws.group_roles.items())] for k, ws in sorted(world.workspaces.items())},
            "rights": repr(world._rights),
            "documents": {d: _doc_record(world, doc) for d, doc in sorted(world.documents.items())}}


def world_digest(world) -> str:
    return hashlib.sha256(json.dumps(world_record(world), sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def describe(conn, ns: str, world) -> dict:
    """Sizes of a loaded collection: documents, passages and the other rows, people, workspaces, units, bytes on disk."""
    c = store.counts(conn, ns)
    return {"documents": len(world.documents), "passages": c["chunks"], "versions": c["versions"], "history_entries": c["history"],
            "term_rows": c["chunk_terms"], "people": len(world.users), "workspaces": len(world.workspaces), "units": c["units"],
            "bytes": store.size_bytes(conn, store.namespace_schemas(conn, ns))}


# ── the small synthetic collection ─────────────────────────────────────────────────────────────────────────────────────────────

class _Vectors:
    """Vector `row` of the stored vectors of the synthetic documents: eval/data/documents/embeddings.f32, or its parts
    embeddings.f32.part-NN read as one file."""

    def __init__(self, directory: Path) -> None:
        whole = directory / "embeddings.f32"
        self.parts = [whole] if whole.exists() else sorted(directory.glob("embeddings.f32.part-*"))
        if not self.parts:
            raise FileNotFoundError(f"no stored vectors in {directory}")
        self.sizes = [p.stat().st_size for p in self.parts]

    def read(self, row: int):
        import array

        from docflow.stores.search_index import DIMS

        need, start, out = DIMS * 4, row * DIMS * 4, b""
        for path, size in zip(self.parts, self.sizes):
            if start >= size:
                start -= size
                continue
            with open(path, "rb") as f:
                f.seek(start)
                out += f.read(need - len(out))
            start = 0
            if len(out) == need:
                break
        if len(out) != need:
            raise ValueError(f"no stored vector for row {row}")
        a = array.array("f")
        a.frombytes(out)
        return a


def choose_documents(docs: list[dict], n: int, prefer=()) -> list[dict]:
    """`n` documents of the manifest: those named in `prefer` first, then the others, each group in manifest order; returned in manifest order."""
    prefer = set(prefer)
    first = [d for d in docs if d["id"] in prefer]
    rest = [d for d in docs if d["id"] not in prefer]
    keep = {d["id"] for d in (first + rest)[:n]}
    return [d for d in docs if d["id"] in keep]


def build_synthetic(dsn: str, namespace: str, files: str | Path, n_docs: int, prefer=(), data: Path = DATA) -> dict:
    """Writes `n_docs` synthetic documents (with every version they reach, their passages and stored vectors) into a new namespace."""
    import array

    from docflow import Machine
    from docflow.stores.search_index import Corpus, Passage
    from docflow.stores.world_store import save_world
    from docflow.support import synthetic

    t0 = time.perf_counter()
    docs, identity = synthetic.load(data / "docs.json")
    chosen = choose_documents(docs, n_docs, prefer)
    world = synthetic.build_world({"policy_analysis": Machine.load(WORKFLOW_FILE)}, chosen, identity, release_by=RIGHTS, approve_by=RIGHTS)
    reach = {d: doc.timeline.version for d, doc in world.documents.items()}
    vectors = _Vectors(data)
    plain = data / "chunks.jsonl"
    passages, flat = [], array.array("f")
    with (plain.open(encoding="utf-8") if plain.exists() else gzip.open(data / "chunks.jsonl.gz", "rt", encoding="utf-8")) as lines:
        for line in lines:
            r = json.loads(line)
            if r["doc"] in reach and r["version"] <= reach[r["doc"]]:
                passages.append(Passage(r["doc"], r["version"], r["seq"], tuple(r["pages"]), r["breadcrumb"], r["content"], len(passages)))
                flat.extend(vectors.read(r["row"]))
    corpus = Corpus(passages, flat)
    t1 = time.perf_counter()
    conn = store.connect(dsn)
    try:
        if store.namespace_schemas(conn, namespace):
            raise SystemExit(f"the namespace {namespace} already exists: drop it first (drop command) or choose another")
    finally:
        conn.close()
    repo = store.open_repository(dsn, namespace, files)
    try:
        people = sorted(world.users)
        save_world(world, repo, corpus, released_by=people[0], approved_by=people[1])
    finally:
        repo.close()
    return {"documents": len(world.documents), "passages": len(passages), "people": len(world.users), "workspaces": len(world.workspaces),
            "preferred_present": sorted(set(prefer) & set(reach)), "read_seconds": round(t1 - t0, 3), "write_seconds": round(time.perf_counter() - t1, 3)}


# ── a restored snapshot ───────────────────────────────────────────────────────────────────────────────────────────────────────

PG_BIN = Path(os.environ.get("DOCCOST_PG_BIN", "/usr/lib/postgresql/18/bin"))


def snapshot_files(snapshot: Path) -> dict:
    """What a snapshot folder holds and says: where.json (the data directory and version-file folder the archive was packed from),
    the build record (build.json or build_combined.json: namespace, size, world_digest, db_digest), and the archive and its sha256."""
    snapshot = Path(snapshot)
    where = json.loads((snapshot / "where.json").read_text())
    build_path = snapshot / "build.json" if (snapshot / "build.json").exists() else snapshot / "build_combined.json"
    build = json.loads(build_path.read_text())
    return {"where": where, "build_path": str(build_path), "namespace": build["namespace"], "size": build["size"], "world_digest": build["world_digest"],
            "documents": build.get("documents"), "archive": str(snapshot / "snap.tar.zst"), "archive_bytes": (snapshot / "snap.tar.zst").stat().st_size,
            "sha256_file": str(snapshot / "snap.sha256")}


def archive_contents(archive: Path, where: dict) -> dict:
    """Reads the archive through (zstd -dc | tar -tv, nothing written) and adds up the bytes it would unpack: the cluster's data
    directory, its largest database folder (base/<oid>), and the version files."""
    data = where["data_directory"].lstrip("/")
    files = where["files"].lstrip("/")
    totals = {"data_directory": 0, "files": 0, "other": 0}
    per_db: dict[str, int] = {}
    p1 = subprocess.Popen(["zstd", "-dc", "-T1", str(archive)], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(["tar", "-tvf", "-"], stdin=p1.stdout, stdout=subprocess.PIPE, text=True)
    p1.stdout.close()
    for line in p2.stdout:
        parts = line.split(None, 5)
        if len(parts) < 6 or not parts[0].startswith("-"):
            continue
        size, name = int(parts[2]), parts[5].rstrip("\n")
        if name.startswith(data + "/"):
            totals["data_directory"] += size
            rest = name[len(data) + 1:].split("/")
            if rest[0] == "base" and len(rest) > 2:
                per_db[rest[1]] = per_db.get(rest[1], 0) + size
        elif name.startswith(files + "/"):
            totals["files"] += size
        else:
            totals["other"] += size
    if p2.wait() != 0 or p1.wait() != 0:
        raise RuntimeError("the archive could not be read through")
    totals["total"] = sum(totals.values())
    totals["database_folders"] = dict(sorted(per_db.items(), key=lambda kv: -kv[1]))
    return totals


def restore_plan(snapshot: Path, root: Path, port: int) -> dict:
    """The steps that restore a snapshot as a PRIVATE cluster: nothing of an existing cluster is stopped, replaced or written.

    The archive is a whole PostgreSQL data directory and the version files (tar -C / of both paths, zstd): it cannot be loaded into a
    database of a running cluster. It is unpacked under `root` (the data directory at root/<data_directory>, the files at
    root/<files>), given the configuration files a Debian cluster keeps outside its data directory (postgresql.conf, pg_hba.conf with
    trust on a socket folder only root and postgres can enter, no TCP), and started with pg_ctl on `port`."""
    info = snapshot_files(snapshot)
    root = Path(root)
    datadir = root / info["where"]["data_directory"].lstrip("/")
    files = root / info["where"]["files"].lstrip("/")
    sock = root / "sock"
    conf = {"port": str(port), "listen_addresses": "''", "unix_socket_directories": f"'{sock}'", "shared_buffers": "'512MB'", "max_connections": "20",
            "logging_collector": "off", "ssl": "off"}
    steps = [
        ["sha256sum", "-c", "--quiet", "snap.sha256"],  # in the snapshot folder
        f"zstd -dc -T1 {info['archive']} | tar -C {root} -xf -",
        f"write {datadir}/postgresql.conf ({', '.join(f'{k}={v}' for k, v in conf.items())}) and pg_hba.conf (local all all trust)",
        f"chown -R postgres:postgres {root}/{info['where']['data_directory'].lstrip('/').split('/')[0]} {sock} {root}/log; chmod 700 {sock}",
        f"sudo -u postgres {PG_BIN}/pg_ctl -D {datadir} -l {root}/log/postgres.log -w start",
    ]
    return {"snapshot": info, "root": str(root), "data_directory": str(datadir), "files": str(files), "socket": str(sock), "port": port,
            "settings": conf, "steps": steps, "dsn_without_database": f"host={sock} port={port} user=postgres"}


def restore(snapshot: Path, root: Path, port: int, need_bytes: int | None = None) -> dict:
    """Carries out `restore_plan`. Stops before unpacking unless the free space under `root` exceeds what the archive unpacks to
    (`need_bytes`, from `archive_contents`; read here when not given) by 10%."""
    plan = restore_plan(snapshot, root, port)
    root, snapshot = Path(root), Path(snapshot)
    t0 = time.perf_counter()
    subprocess.run(["sha256sum", "-c", "--quiet", "snap.sha256"], cwd=snapshot, check=True)
    if need_bytes is None:
        need_bytes = archive_contents(Path(plan["snapshot"]["archive"]), plan["snapshot"]["where"])["total"]
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    if free < 1.1 * need_bytes:
        raise SystemExit(f"restore: {root} has {free / 1e9:.2f} GB free, the snapshot unpacks to {need_bytes / 1e9:.2f} GB (+10%): not restored")
    subprocess.run(f"zstd -dc -T1 '{plan['snapshot']['archive']}' | tar -C '{root}' -xf -", shell=True, check=True)
    datadir = Path(plan["data_directory"])
    (datadir / "postgresql.conf").write_text("".join(f"{k} = {v}\n" for k, v in plan["settings"].items()))
    (datadir / "pg_hba.conf").write_text("local all all trust\n")
    (datadir / "pg_ident.conf").write_text("")
    sock = Path(plan["socket"])
    sock.mkdir(exist_ok=True)
    (root / "log").mkdir(exist_ok=True)
    top = root / plan["snapshot"]["where"]["data_directory"].lstrip("/").split("/")[0]
    subprocess.run(["chown", "-R", "postgres:postgres", str(top), str(sock), str(root / "log")], check=True)
    os.chmod(sock, 0o700)
    start_private(datadir, root / "log" / "postgres.log")
    plan["seconds"] = round(time.perf_counter() - t0, 1)
    plan["unpacked_bytes"] = need_bytes
    return plan


def find_database(dsn_without_database: str, namespace: str) -> str | None:
    """The database of a cluster that holds the schema `namespace`."""
    import psycopg

    with psycopg.connect(dsn_without_database + " dbname=postgres", autocommit=True) as c:
        names = [r[0] for r in c.execute("SELECT datname FROM pg_database WHERE datallowconn AND NOT datistemplate ORDER BY 1").fetchall()]
    for name in names:
        with psycopg.connect(f"{dsn_without_database} dbname={name}", autocommit=True) as c:
            if c.execute("SELECT 1 FROM pg_namespace WHERE nspname = %s", (namespace,)).fetchone():
                return name
    return None


def start_private(datadir: Path, log: Path) -> None:
    """Starts a restored private cluster again (after `stop_private`)."""
    subprocess.run(["sudo", "-u", "postgres", str(PG_BIN / "pg_ctl"), "-D", str(datadir), "-l", str(log), "-w", "start"], check=True)


def stop_private(datadir: Path) -> None:
    subprocess.run(["sudo", "-u", "postgres", str(PG_BIN / "pg_ctl"), "-D", str(datadir), "-m", "fast", "-w", "stop"], check=True)
