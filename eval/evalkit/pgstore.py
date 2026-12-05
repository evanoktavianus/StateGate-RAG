"""Reads from PostgreSQL (pgvector) instead of memory, for E5, E6 and E7.

The worlds and the corpus of these experiments are built in memory. When `DATABASE_URL` is set (and `DOCFLOW_STORE` is not `memory`) each
world is written once into PostgreSQL with the engine's own writer (`stores.world_store.Writer`: the documents, their histories, every version with its
passages and vectors), and every search and every passage the service reads then comes from the repository's per-unit index (`PartitionedIndex`: keyword
ranking in the application over the visible passages, ranking by meaning in SQL with pgvector). What a person may see is still decided by the world and
the service; PostgreSQL holds the passages.

The load happens the first time a process needs the index, under an advisory lock, so many worker processes can share one load; a marker table says it is
done, and a later run reuses it (the namespace is named after the world, the corpus size, the key and a sha256 of the content of the corpus and of the world's people, workspaces, documents and versions: a changed passage, vector, workflow, document or placement is another namespace, loaded afresh, and never an old store). `python -m evalkit.pgstore --drop` removes
everything this module made.
"""

from __future__ import annotations

import os
import sys
import hashlib
import threading
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = ROOT / "work" / "pgfiles"
PREFIX = "evp"
NAMESPACE_LENGTH = 20  # the most a PostgresRepository namespace may have (3 + 17 hexadecimal digits)
MARKER_LOCK = zlib.crc32(b"public.evp_loaded")  # one advisory lock, the same in every process, for creating the shared marker table


def enabled() -> bool:
    return bool(os.environ.get("DATABASE_URL")) and os.environ.get("DOCFLOW_STORE", "postgres") != "memory"


_STORE: dict = {}


def store_label() -> str:
    """The store this process's runs read from, as every E6 and E7 record and run id file states it: "memory", or "postgresql <server version>, pgvector
    <extension version>" asked of the server named by DATABASE_URL (once per process and DATABASE_URL)."""
    if not enabled():
        return "memory"
    url = os.environ["DATABASE_URL"]
    if url not in _STORE:
        import psycopg

        with psycopg.connect(url, autocommit=True) as conn:
            server = conn.execute("show server_version").fetchone()[0]
            ext = conn.execute("select extversion from pg_extension where extname = 'vector'").fetchone()
        _STORE[url] = f"postgresql {server}" + (f", pgvector {ext[0]}" if ext else ", no pgvector")
    return _STORE[url]


_DIGESTS: dict[int, tuple] = {}      # id of a corpus -> (the corpus, its content digest): the corpus is kept so that its id is not reused (one corpus is shared by many indexes and worlds)


def content_digest(corpus) -> str:
    """The sha256 of what a search reads from a corpus: every passage (document, version, sequence, pages, breadcrumb, text) in order, and its vectors when it has them."""
    got = _DIGESTS.get(id(corpus), (None, None))[1]
    if got is None:
        h = hashlib.sha256()
        for p in corpus.passages:
            h.update(f"{p.doc}\0{p.version}\0{p.seq}\0{tuple(p.pages)}\0{p.breadcrumb}\0{p.content}\n".encode("utf-8"))
        vectors = getattr(corpus, "_embeddings", None)
        if vectors is not None:
            h.update(bytes(memoryview(vectors).cast("B")))
        got = h.hexdigest()
        _DIGESTS[id(corpus)] = (corpus, got)
    return got


_WORLD_DIGESTS: dict[int, tuple] = {}      # id of a world -> (the world, its digest), as for the corpora


def _plain(obj, depth=0):
    """A sorted, repeatable form of what a world holds (dataclasses, dicts, sets, lists, numbers, strings; anything else by its type and, when it has no memory address in it, its repr)."""
    import dataclasses
    if depth > 12:
        return "..."
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _plain(getattr(obj, f.name), depth + 1) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): _plain(v, depth + 1) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (set, frozenset)):
        return sorted((_plain(v, depth + 1) for v in obj), key=str)
    if isinstance(obj, (list, tuple)):
        return [_plain(v, depth + 1) for v in obj]
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    text = repr(obj)
    return type(obj).__name__ if " at 0x" in text else f"{type(obj).__name__}:{text}"


def world_digest(world) -> str:
    """The sha256 of what the Writer takes from a world: its organizations, people, workspaces, documents (with their states and versions) and the workflows' names."""
    got = _WORLD_DIGESTS.get(id(world), (None, None))[1]
    if got is None:
        import json
        body = {"orgs": sorted(world.orgs), "users": _plain(world.users), "workspaces": _plain(world.workspaces), "documents": _plain(world.documents), "workflows": sorted(world.workflows)}
        got = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()
        _WORLD_DIGESTS[id(world)] = (world, got)
    return got


def wrap(world, corpus, key: str):
    """The index to give a `DocumentService` in place of `corpus`: the PostgreSQL index of this world when enabled, else the corpus itself."""
    return LazyIndex(world, corpus, key) if enabled() else corpus


class LazyIndex:
    """Loads the world into PostgreSQL on first use and answers `search`, `similar` and `passages_of` from there; opens a connection of its own in each process."""

    def __init__(self, world, corpus, key: str) -> None:
        from docflow.stores.world_store import release_all_first_versions

        # the first release of each workflow is part of what will be written; made now, while the world is built, with the rights the host gave
        # the world (this class never changes them)
        by, approved_by = list(world.users)[:2]  # the first two people of the cast make and approve the first releases
        release_all_first_versions(world, by=by, approved_by=approved_by)
        self._world, self._corpus, self._key = world, corpus, key
        size = f"{key}|{len(corpus.passages)}|{len(world.documents)}|{content_digest(corpus)}|{world_digest(world)}"
        self._ns = PREFIX + hashlib.sha256(size.encode()).hexdigest()[:NAMESPACE_LENGTH - len(PREFIX)]
        self._pid, self._index = None, None
        self._mutex = threading.Lock()

    def _get(self):
        if self._pid != os.getpid():
            with self._mutex:  # the threads of one process open the index once
                if self._pid != os.getpid():
                    self._index = self._open()
                    self._pid = os.getpid()
        return self._index

    def _open(self):
        import psycopg
        from docflow.document_service.retrieve import PartitionedIndex
        from docflow.stores.postgres_repository import PostgresRepository

        FILES.mkdir(parents=True, exist_ok=True)
        lock = zlib.crc32(self._ns.encode())
        guard = psycopg.connect(os.environ["DATABASE_URL"], autocommit=True)  # holds the advisory lock while this process creates and loads the schema
        guard.execute("SELECT pg_advisory_lock(%s)", (lock,))
        ensure_marker_table(guard)  # shared by every namespace: created under a lock of its own
        try:
            repo = PostgresRepository(os.environ["DATABASE_URL"], FILES / self._ns, namespace=self._ns, pool_size=int(os.environ.get("DOCFLOW_PG_POOL", "0")) or None)  # DOCFLOW_PG_POOL: connections for reads
            with repo._lock:
                if repo._conn.execute("SELECT 1 FROM public.evp_loaded WHERE ns = %s", (self._ns,)).fetchone() is None:
                    self._load(repo)
                    repo._conn.execute("INSERT INTO public.evp_loaded VALUES (%s, %s)", (self._ns, len(self._corpus.passages)))
        finally:
            guard.execute("SELECT pg_advisory_unlock(%s)", (lock,))
            guard.close()
        return PartitionedIndex(repo)

    def _load(self, repo) -> None:
        from docflow.stores.repository import PassageIn
        from docflow.stores.world_store import Writer

        corpus = self._corpus
        vectors = getattr(corpus, "_embeddings", None) is not None

        def passages_for(doc_id: str, version: int):
            found = corpus.passages_of(doc_id, version)
            if not found:
                return None
            return [PassageIn(p.seq, tuple(p.pages), p.breadcrumb, p.content, tuple(corpus.vector_of(p)) if vectors else None) for p in found]

        Writer(repo, passages_for).sync(self._world)  # the first releases were made when this index was built, never here (a read path)

    def drop(self) -> None:
        """Removes this world's schemas and its marker (for tests and for a clean start)."""
        import psycopg

        with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
            for (name,) in conn.execute("SELECT nspname FROM pg_namespace WHERE nspname = %s OR starts_with(nspname, %s)", (self._ns, self._ns + "_u_")).fetchall():
                conn.execute(f'DROP SCHEMA IF EXISTS "{name}" CASCADE')
            if conn.execute("SELECT to_regclass('public.evp_loaded')").fetchone()[0]:
                conn.execute("DELETE FROM public.evp_loaded WHERE ns = %s", (self._ns,))
        self._pid, self._index = None, None

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._get(), name)


def ensure_marker_table(conn) -> None:
    """Creates the shared marker table `public.evp_loaded` if it is not there, under one advisory lock (`MARKER_LOCK`): processes that start at
    once on a fresh database would otherwise each insert the table's type and all but one fail (`UniqueViolation`). `conn` is in autocommit, so
    the table exists for everyone once this returns."""
    conn.execute("SELECT pg_advisory_lock(%s)", (MARKER_LOCK,))
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS public.evp_loaded (ns text PRIMARY KEY, passages integer)")
    finally:
        conn.execute("SELECT pg_advisory_unlock(%s)", (MARKER_LOCK,))


def drop_all() -> int:
    """Removes every namespace this module made and its marker table. Returns how many namespaces were dropped."""
    from docflow.stores.postgres_repository import PostgresRepository
    import tempfile

    repo = PostgresRepository(os.environ["DATABASE_URL"], Path(tempfile.mkdtemp()), namespace=PREFIX + "00000000")
    n = 0
    with repo._lock:
        names = [r[0] for r in repo._conn.execute("SELECT nspname FROM pg_namespace WHERE nspname LIKE %s", (PREFIX + "%",))]
        for name in names:
            repo._conn.execute(f'DROP SCHEMA IF EXISTS "{name}" CASCADE')
            n += 1
        repo._conn.execute("DROP TABLE IF EXISTS public.evp_loaded")
    return n


if __name__ == "__main__":
    if "--drop" in sys.argv:
        print(f"dropped {drop_all()} schemas")
    else:
        print(__doc__)
