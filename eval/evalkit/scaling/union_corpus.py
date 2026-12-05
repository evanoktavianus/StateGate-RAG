"""The data side of the union snapshot loader (`scaling.union_source` imports it): the grown corpus, the passages of a stored version, the "latest" namespace
and the pairs, each a function of what it needs, so that it runs on the real snapshot and on the fake alike.

    corpus(k, G, pool_dir)       the grown repository of size x k as E5 reads it (`e5_scale.load_union`: every original passage first and unchanged, then each
                                 generated document's versions 1 .. v from the pool); `G` is the E5 setup (`retrieval_utility.G`)
    passages_for(grown, d, v)    the passages of a stored (document, version) with their stored vectors, as the Writer takes them (`repository.PassageIn`);
                                 None when the version has no text
    current_versions(world)      {document: its current version}: the one version the latest namespace keeps of each document
    latest_content_digest(...)   sha256 of the passages (and vectors) of those current versions, in document order: no database needed
    build_latest(...)            the latest namespace: the Writer writes the world, every version but the current one is deleted (`keep_current`), the
                                 tables are rebuilt compact; returns (namespace, `db_content_digest` of it); an existing namespace is dropped first
    drop_namespace(conn, ns)     drops a namespace and its unit schemas
    keep_current(repo, current)  deletes every row of a version that is not its document's current one, then rebuilds those tables compact
    pairs(e5_worlds, ids)        every world's committed sample as (question, asker's union id) pairs with their vectors and the pairs' digest
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from docflow.stores.repository import PassageIn
from docflow.stores.search_index import DIMS
from evalkit import e5_scale
from evalkit.scaling import digests, union

LATEST_SUFFIX = "_latest"


# --- the corpus ---------------------------------------------------------------------------------------------------------------


@contextmanager
def _pool_env(pool_dir):
    """`e5_scale.load_union` reads the pool's folder from $STATEGATE_GENERATED_POOL: set it for the call only."""
    if pool_dir is None:
        yield
        return
    old = os.environ.get(e5_scale.POOL_ENV)
    os.environ[e5_scale.POOL_ENV] = str(pool_dir)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(e5_scale.POOL_ENV, None)
        else:
            os.environ[e5_scale.POOL_ENV] = old


def corpus(k: int, G: dict, pool_dir=None) -> "e5_scale.Grown":
    """The grown repository of size x k: `e5_scale.load_union(k, G)` with the pool read from `pool_dir` (None: as the environment names it). `G` is not changed."""
    with _pool_env(pool_dir):
        g = e5_scale.load_union(k, G)
    if g.k != k:
        raise ValueError(f"the loader gave size x{g.k} for x{k}")
    return g


def _vector(corp, row: int) -> tuple:
    emb = corp._embeddings
    if emb is None:
        raise ValueError("the corpus holds no vectors")
    return tuple(float(x) for x in np.asarray(emb[row * DIMS:(row + 1) * DIMS], dtype=np.float32))


def passages_for(grown, doc_id: str, version: int):
    """The passages of one stored version, in order, with their vectors, as the Writer takes them. The working-document corpus is read first, then the
    regulation corpus (a regulation or its generated copy lives there); None when neither holds that version."""
    for corp in (grown.syn_corpus, grown.reg_corpus):
        rows = corp.by_version.get((doc_id, version))
        if rows:
            return [PassageIn(p.seq, tuple(p.pages), p.breadcrumb, p.content, _vector(corp, p.row)) for p in (corp.passages[i] for i in rows)]
    return None


# --- the latest namespace -----------------------------------------------------------------------------------------------------


def current_versions(world) -> dict[str, int]:
    """{document id: its current version} of a world, in document-id order: what the latest namespace keeps (one version of each document)."""
    return {d: int(world.documents[d].timeline.version) for d in sorted(world.documents)}


def latest_content_digest(world, passages) -> str:
    """The sha256 of what the latest namespace holds in passages: for each document in id order its current version's passages (seq, pages, breadcrumb,
    content, vector as little-endian float32). `passages(doc, version)` is `passages_for` bound to the grown corpus. A document with no text of its current
    version stops the build (ValueError): a latest namespace would not hold it."""
    h = hashlib.sha256()
    for d, v in current_versions(world).items():
        ps = passages(d, v)
        if not ps:
            raise ValueError(f"document {d} has no text of its current version {v}")
        h.update(f"{d}|{v}|{len(ps)}\n".encode("utf-8"))
        for p in ps:
            h.update(f"{p.seq}|{list(p.pages)}|{p.breadcrumb}|{p.content}|".encode("utf-8"))
            h.update(np.asarray(p.vector, dtype="<f4").tobytes())
    return h.hexdigest()


def latest_namespace(full: str) -> str:
    return full + LATEST_SUFFIX


def held_versions(conn, ns: str) -> dict[str, int]:
    """{document: its version} of a namespace's stored passages; ValueError when a document holds more than one version."""
    got: dict = {}
    schemas = [s for (s,) in conn.execute("SELECT nspname FROM pg_namespace WHERE nspname = %s OR starts_with(nspname, %s) ORDER BY 1", (ns, ns + "_u_")).fetchall()]
    for s in schemas:
        if not conn.execute("SELECT 1 FROM pg_tables WHERE schemaname = %s AND tablename = 'chunks'", (s,)).fetchone():
            continue
        for d, vs in conn.execute(f'SELECT doc_id, array_agg(DISTINCT version) FROM "{s}".chunks GROUP BY doc_id').fetchall():
            if len(vs) != 1:
                raise ValueError(f"{d} holds versions {vs} in {s}.chunks")
            got[d] = int(vs[0])
    return got


def db_content_digest(conn, ns: str, files: Path | None = None) -> dict:
    """`union.db_digest` of a namespace built at load time: the same tables, rows and version files, but each row without its timestamp-typed columns
    (`history.at`, `versions.created_at`, the migration and workflow records' times), which differ between two builds of the same content. The release
    time stored inside `workflow_releases.entry` (its `at`) is part of a jsonb value and stays in, so the content digests of two builds differ by that field.
    `digest` is the sha256 of all of it."""
    tables = {}
    for s in union._schemas(conn, ns):
        for (t,) in conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = %s ORDER BY 1", (s,)).fetchall():
            cols = [c for (c,) in conn.execute("SELECT column_name FROM information_schema.columns WHERE table_schema = %s AND table_name = %s "
                                               "AND data_type NOT LIKE 'timestamp%%' AND data_type <> 'date' ORDER BY ordinal_position", (s, t)).fetchall()]
            row = ", ".join(f'x."{c}"' for c in cols) or "1"
            n, h = conn.execute(f'SELECT count(*), md5(coalesce(string_agg(h, \'\' ORDER BY h), \'\')) FROM '
                                f'(SELECT md5(row({row})::text) h FROM "{s}"."{t}" x) y').fetchone()
            tables[f"{s}.{t}"] = [int(n), h, cols]
    out = {"namespace": ns, "excluded": "timestamp and date columns", "tables": tables}
    if files is not None:
        files = Path(files)
        h, n = hashlib.sha256(), 0
        for p in sorted(x for x in files.rglob("*") if x.is_file()):
            h.update(str(p.relative_to(files)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
            n += 1
        out["files"] = {"count": n, "sha256": h.hexdigest()}
    out["digest"] = hashlib.sha256(json.dumps(out, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return out


VERSIONED = ("chunk_terms", "chunk_words", "chunks", "versions")  # the tables that hold rows per version


def drop_namespace(conn, ns: str) -> None:
    from psycopg import sql
    for (s,) in conn.execute("SELECT nspname FROM pg_namespace WHERE nspname = %s OR starts_with(nspname, %s)", (ns, ns + "_u_")).fetchall():
        conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(s)))


def keep_current(repo, current: dict[str, int]) -> None:
    """Delete every row of a version that is not the document's current one, then rebuild the tables compact."""
    conn = repo._conn
    schemas = [x for (x,) in conn.execute("SELECT nspname FROM pg_namespace WHERE starts_with(nspname, %s)", (repo.ns + "_u_",)).fetchall()]
    tables = [f'"{s}"."{t}"' for s in schemas for t in VERSIONED]
    with conn.transaction():
        conn.execute("SET LOCAL session_replication_role = replica")  # the search tables refuse deletes (append-only triggers)
        conn.execute("CREATE TEMP TABLE current_versions (doc_id text, version int, PRIMARY KEY (doc_id, version)) ON COMMIT DROP")
        with conn.cursor().copy("COPY current_versions FROM STDIN") as cp:
            for d, v in current.items():
                cp.write_row((d, v))
        for x in tables:
            conn.execute(f"DELETE FROM {x} x WHERE NOT EXISTS (SELECT 1 FROM current_versions c WHERE c.doc_id = x.doc_id AND c.version = x.version)")
    for x in tables:
        conn.execute(f"VACUUM FULL {x}")


def build_latest(world, passages, full_namespace: str, files, url: str | None = None) -> tuple[str, dict]:
    """The latest namespace `<full namespace>_latest` of a loaded world, made at load time: dropped if it exists, written by the Writer, every version that is
    not its document's current one deleted and the tables rebuilt compact (`keep_current`), then checked: each document holds exactly one version, its
    current one. Returns (namespace, `db_content_digest` of it with its version files). `url` is the database (default $DATABASE_URL)."""
    import psycopg
    from docflow.stores.postgres_repository import PostgresRepository
    from docflow.stores.world_store import Writer
    ns = latest_namespace(full_namespace)
    url = url or os.environ.get("DATABASE_URL")
    if not url:
        raise ValueError("build_latest: no database (url or $DATABASE_URL)")
    files = Path(files) / ns
    shutil.rmtree(files, ignore_errors=True)
    with psycopg.connect(url, autocommit=True) as c:
        drop_namespace(c, ns)
    current = current_versions(world)
    repo = PostgresRepository(url, files, namespace=ns)
    try:
        Writer(repo, passages).sync(world)
        keep_current(repo, current)
        held = held_versions(repo._conn, ns)
        if held != current:
            bad = sorted(d for d in set(held) | set(current) if held.get(d) != current.get(d))
            raise ValueError(f"the latest namespace does not hold exactly the current version of each document, e.g. {bad[:3]}")
        return ns, db_content_digest(repo._conn, ns, files)
    finally:
        repo.close()


# --- the pairs ----------------------------------------------------------------------------------------------------------------


def pairs(e5_worlds: dict, ids):
    """Every world's committed sample (`E5World.pairs`: (question, asker), each world's sample order), worlds in WORLDS order, the askers under their union ids
    (`ids.person(world, asker)`), with each question's document and vector and `digests.pairs_digest` of the (world, question id, asker) triples. A question
    id that two worlds hold with different vectors stops the call (ValueError)."""
    from evalkit.scaling.strong_filter import WORLDS
    from evalkit.scaling.union_source import UnionPairs
    names = [n for n in WORLDS if n in e5_worlds] + sorted(n for n in e5_worlds if n not in WORLDS)
    out, worlds, groups, vec, doc = [], [], [], {}, {}
    for name in names:
        w = e5_worlds[name]
        for q, u in w.pairs:
            qid = q["id"]
            v = np.asarray(w.question_vector(q), dtype=np.float32)
            if qid in vec and not np.array_equal(vec[qid], v):
                raise ValueError(f"question {qid} has two different vectors (second in world {name})")
            vec[qid], doc[qid] = v, q.get("doc")
            out.append((q, ids.person(name, u)))
            worlds.append(name)
            groups.append(qid)
    digest = digests.pairs_digest(worlds, [(q["id"], u) for q, u in out])
    return UnionPairs(out, worlds, groups, digest, lambda q: doc[q["id"]], lambda q: vec[q["id"]])
