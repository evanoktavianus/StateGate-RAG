"""The approximate (HNSW) index measured through the engine's own API: the index is built on the collection, the search settings are set
for the whole database, and the usual HTTP requests are sent; the engine itself is unchanged and plans its own vector statement.

build(conn, ns)             `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)` on every unit schema's chunks (pgvector's
                            defaults: m = 16, ef_construction = 64), with no ANALYZE: the planner's statistics stay as they were.
                            CREATE INDEX itself rewrites the table's relpages and reltuples in pg_class, which the planner reads, so
                            those are recorded before and after for every chunks table, with the build seconds and index bytes.
drop(conn, ns)              the index dropped again, the same pg_class record.
set_search(conn, ef)        `ALTER DATABASE <current> SET hnsw.ef_search = ef` and `SET hnsw.iterative_scan = off`: every new session of
                            the database, such as the servers a run starts, searches with them; reset_search(conn) removes both.
search_settings(dsn)        the settings as a new session of the database sees them.
vector_plans(...)           for one asker and query vector, every statement the engine's vector search sends (for a vector request,
                            limit 5, and for the vector half of a hybrid request, HYBRID_DEPTH), with the plan the statement gets for
                            these values and its generic plan (the plan a prepared statement keeps): whether each uses the index.

The per-asker reference tables of a run get no index: they are the exact comparison."""
from __future__ import annotations

import json
import re
import time

from . import record, store

INDEX = "doccost_hnsw_embedding"
DEFAULTS = "USING hnsw (embedding vector_cosine_ops), no options: pgvector defaults m = 16, ef_construction = 64"


def _classes(conn, ns: str) -> dict:
    out = {}
    for unit, schema in store.unit_schemas(conn, ns).items():
        pages, tuples, seen = conn.execute("SELECT relpages, reltuples::bigint, relallvisible FROM pg_class WHERE oid = %s::regclass",
                                           (f"{store.q(schema)}.chunks",)).fetchone()
        out[unit] = {"relpages": int(pages), "reltuples": int(tuples), "relallvisible": int(seen)}
    return out


def build(conn, ns: str, maintenance_work_mem: str = "1GB") -> dict:
    conn.execute(f"SET maintenance_work_mem = '{maintenance_work_mem}'")
    out = {"namespace": ns, "index": DEFAULTS, "name": INDEX, "analyze": "none: the planner's statistics are left as they were",
           "maintenance_work_mem": maintenance_work_mem, "pgvector": conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0],
           "max_parallel_maintenance_workers": conn.execute("SHOW max_parallel_maintenance_workers").fetchone()[0],
           "started": record.now(), "pg_class_before": _classes(conn, ns), "units": {}}
    t0 = time.perf_counter()
    for unit, schema in store.unit_schemas(conn, ns).items():
        t = time.perf_counter()
        conn.execute(f"CREATE INDEX IF NOT EXISTS {INDEX} ON {store.q(schema)}.chunks USING hnsw (embedding vector_cosine_ops)")
        size = conn.execute("SELECT coalesce(pg_relation_size(to_regclass(%s)), 0)", (f"{store.q(schema)}.{INDEX}",)).fetchone()[0]
        out["units"][unit] = {"schema": schema, "build_seconds": round(time.perf_counter() - t, 1), "index_bytes": int(size)}
    out["seconds"] = round(time.perf_counter() - t0, 1)
    out["index_bytes"] = sum(u["index_bytes"] for u in out["units"].values())
    out["pg_class_after"] = _classes(conn, ns)
    out["pg_class_changed"] = sorted(u for u in out["pg_class_before"] if out["pg_class_before"][u] != out["pg_class_after"][u])
    return out


def drop(conn, ns: str) -> dict:
    before = _classes(conn, ns)
    for schema in store.unit_schemas(conn, ns).values():
        conn.execute(f"DROP INDEX IF EXISTS {store.q(schema)}.{INDEX}")
    return {"namespace": ns, "dropped": INDEX, "pg_class_before": before, "pg_class_after": _classes(conn, ns), "at": record.now()}


def present(conn, ns: str) -> int:
    """Unit schemas of the namespace whose chunks carry the index."""
    return sum(1 for s in store.unit_schemas(conn, ns).values()
               if conn.execute("SELECT to_regclass(%s)", (f"{store.q(s)}.{INDEX}",)).fetchone()[0] is not None)


def set_search(conn, ef_search: int) -> None:
    db = conn.execute("SELECT current_database()").fetchone()[0]
    conn.execute(f"ALTER DATABASE {store.q(db)} SET hnsw.ef_search = {int(ef_search)}")
    conn.execute(f"ALTER DATABASE {store.q(db)} SET hnsw.iterative_scan = off")


def reset_search(conn) -> None:
    db = conn.execute("SELECT current_database()").fetchone()[0]
    conn.execute(f"ALTER DATABASE {store.q(db)} RESET hnsw.ef_search")
    conn.execute(f"ALTER DATABASE {store.q(db)} RESET hnsw.iterative_scan")


def search_settings(dsn: str) -> dict:
    c = store.connect(dsn)
    try:
        c.execute("LOAD 'vector'")
        return {k: c.execute(f"SHOW {k}").fetchone()[0] for k in ("hnsw.ef_search", "hnsw.iterative_scan")}
    finally:
        c.close()


def uses_index(plan, name: str = INDEX) -> bool:
    """Whether a plan (EXPLAIN FORMAT JSON) scans the index."""
    def walk(node):
        if node.get("Index Name") == name and "Index" in node.get("Node Type", ""):
            return True
        return any(walk(c) for c in node.get("Plans", []))
    return any(walk(p["Plan"]) for p in plan)


def _numbered(text: str) -> str:
    """A statement with the driver's %s placeholders written as $1, $2, ... (EXPLAIN (GENERIC_PLAN) takes no values)."""
    n = [0]

    def one(_m):
        n[0] += 1
        return f"${n[0]}"

    return re.sub(r"%s", one, text)


def vector_plans(dsn: str, ns: str, files, visible: dict, vector) -> dict:
    """{"vector": [...], "hybrid": [...]}: per statement of the engine's vector search, whether the plan for these values and the
    generic plan scan the index. Read on a new session of the database (its settings), nothing timed."""
    from docflow.document_service.retrieve import HYBRID_DEPTH, PartitionedIndex

    repo = store.open_repository(dsn, ns, files)
    out = {}
    try:
        inner = repo._conn.execute
        for label, limit in (("vector", 5), ("hybrid", HYBRID_DEPTH)):
            sent = []

            def recording(q, params=None, **kw):
                sent.append((q, params))
                return inner(q, params, **kw)

            repo._conn.execute = recording
            try:
                PartitionedIndex(repo).similar(vector, visible, limit)
            finally:
                repo._conn.execute = inner
            rows = []
            for q, params in sent:
                text = q.as_string(repo._conn) if hasattr(q, "as_string") else str(q)
                if "<=>" not in text:
                    continue
                custom = inner("EXPLAIN (FORMAT JSON) " + text, params, prepare=False).fetchone()[0]
                res = repo._conn.pgconn.exec_(("EXPLAIN (GENERIC_PLAN, FORMAT JSON) " + _numbered(text)).encode())
                generic = json.loads(res.get_value(0, 0).decode())
                unit = re.search(r'"([^"]+)"\."chunks"', text)
                rows.append({"schema": unit.group(1) if unit else None, "custom_plan_uses_index": uses_index(custom),
                             "generic_plan_uses_index": uses_index(generic)})
            out[label] = {"statements": len(rows), "custom_with_index": sum(r["custom_plan_uses_index"] for r in rows),
                          "generic_with_index": sum(r["generic_plan_uses_index"] for r in rows), "units": rows}
    finally:
        repo.close()
    return out
