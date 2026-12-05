"""What a timed run records about memory, the database's buffers and the query plans of the ranking statements.

memory(conn)        the machine's RAM, PostgreSQL's memory settings in force, the database's size, and whether it fits in RAM
buffers(conn)       blocks hit and read in the database so far (pg_stat_database: every session of the database, so another job
                    using it at the same time counts too); `hit_ratio(before, after)` for the timed part
plans(...)          EXPLAIN (no ANALYZE) of every statement one keyword and one vector search issue for an asker, captured as the
                    engine's repository sends them"""
from __future__ import annotations

from . import record, store


def memory(conn, namespace: str | None = None) -> dict:
    """RAM, the memory settings, the database's size and the collection's (its namespace's tables) and whether the collection fits in RAM
    (the database may hold other namespaces that a run does not read)."""
    ram_gb = record.machine().get("ram_gb")
    size = int(conn.execute("SELECT pg_database_size(current_database())").fetchone()[0])
    ns_bytes = store.size_bytes(conn, store.namespace_schemas(conn, namespace)) if namespace else size
    settings = {k: conn.execute(f"SHOW {k}").fetchone()[0] for k in ("shared_buffers", "effective_cache_size", "work_mem")}
    fits = None if ram_gb is None else ns_bytes < ram_gb * 1024 ** 3
    return {"ram_gb": ram_gb, "database_bytes": size, "collection_bytes": ns_bytes, "settings": settings,
            "data fitted in memory": None if fits is None else ("yes" if fits else "no")}


def buffers(conn) -> dict:
    hit, read = conn.execute("SELECT blks_hit, blks_read FROM pg_stat_database WHERE datname = current_database()").fetchone()
    return {"blocks_hit": int(hit), "blocks_read": int(read), "at": record.now()}


def hit_ratio(before: dict, after: dict) -> dict:
    hit, read = after["blocks_hit"] - before["blocks_hit"], after["blocks_read"] - before["blocks_read"]
    return {"blocks_hit": hit, "blocks_read": read, "hit_ratio": hit / (hit + read) if hit + read else None,
            "note": "all sessions of the database during the timed part"}


def plans(dsn: str, namespace: str, files, visible: dict, query: str, vector) -> list[dict]:
    """The plan of each statement a keyword search and a vector search over `visible` send, in the order sent."""
    from docflow.document_service.retrieve import PartitionedIndex

    repo = store.open_repository(dsn, namespace, files)
    sent = []
    inner = repo._conn.execute

    def recording(q, params=None, **kw):
        sent.append((q, params))
        return inner(q, params, **kw)

    repo._conn.execute = recording
    try:
        index = PartitionedIndex(repo)
        index.search(query, visible, 5)
        index.similar(vector, visible, 5)
    finally:
        repo._conn.execute = inner
    out = []
    for q, params in sent:
        text = q.as_string(repo._conn) if hasattr(q, "as_string") else str(q)
        head = text.lstrip().split(None, 1)[0].upper() if text.strip() else ""
        if head not in ("SELECT", "WITH"):
            continue
        rows = inner("EXPLAIN " + text, params, prepare=False).fetchall()
        out.append({"statement": text[:300], "plan": [r[0] for r in rows]})
    repo.close()
    return out
