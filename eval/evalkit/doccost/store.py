"""Plain SQL helpers on one repository namespace: its unit schemas, row counts, sizes, statistics, and opening the engine's repository.

A repository namespace `NS` is the schema `NS` (people, workspaces, workflows, units, document_units) and one schema per unit, named in
`NS.units.schema_name`, holding documents, versions, chunks (passages with their vectors), history, chunk_words and chunk_terms
(docflow/stores/migrations)."""
from __future__ import annotations

from pathlib import Path

UNIT_TABLES = ("documents", "versions", "chunks", "history", "chunk_words", "chunk_terms")
GLOBAL_TABLES = ("orgs", "units", "people", "workspaces", "workflows", "workflow_versions", "workflow_releases", "document_units", "schema_migrations")


def q(name: str) -> str:
    """A quoted SQL identifier (names here come from the database's own catalog or from a checked namespace)."""
    return '"' + name.replace('"', '""') + '"'


def connect(dsn: str):
    import psycopg

    return psycopg.connect(dsn, autocommit=True)


def open_repository(dsn: str, namespace: str, files: str | Path, pool_size: int | None = None):
    """`pool_size`: connections for reads (None: the one connection under its lock)."""
    from docflow.stores.postgres_repository import PostgresRepository

    return PostgresRepository(dsn, Path(files), namespace=namespace, pool_size=pool_size)


def unit_schemas(conn, ns: str) -> dict[str, str]:
    """unit id -> schema name, as the namespace's units table holds them, in registration order."""
    rows = conn.execute(f"SELECT unit_id, schema_name FROM {q(ns)}.units ORDER BY ordinal").fetchall()
    return {u: s for u, s in rows}


def tables_of(conn, schema: str) -> list[str]:
    return [r[0] for r in conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = %s ORDER BY 1", (schema,)).fetchall()]


def indexes_of(conn, schema: str) -> list[list[str]]:
    """[table, index, definition] of every index of a schema."""
    return [list(r) for r in conn.execute("SELECT tablename, indexname, indexdef FROM pg_indexes WHERE schemaname = %s ORDER BY 1, 2", (schema,)).fetchall()]


def counts(conn, ns: str) -> dict:
    """Rows of every unit table summed over the units, and of document_units, people, workspaces, units."""
    out = {t: 0 for t in UNIT_TABLES}
    for schema in unit_schemas(conn, ns).values():
        for t in UNIT_TABLES:
            out[t] += int(conn.execute(f"SELECT count(*) FROM {q(schema)}.{q(t)}").fetchone()[0])
    for t in ("document_units", "people", "workspaces", "units"):
        out[t] = int(conn.execute(f"SELECT count(*) FROM {q(ns)}.{q(t)}").fetchone()[0])
    return out


def size_bytes(conn, schemas) -> int:
    """Bytes of every table of the schemas with their indexes and TOAST (pg_total_relation_size)."""
    total = 0
    for s in schemas:
        total += int(conn.execute("SELECT coalesce(sum(pg_total_relation_size(format('%%I.%%I', schemaname, tablename)::regclass)), 0) "
                                  "FROM pg_tables WHERE schemaname = %s", (s,)).fetchone()[0])
    return total


def namespace_schemas(conn, ns: str) -> list[str]:
    return [r[0] for r in conn.execute("SELECT nspname FROM pg_namespace WHERE nspname = %s OR starts_with(nspname, %s) ORDER BY 1",
                                        (ns, ns + "_u_")).fetchall()]


def analyze(conn, schemas) -> float:
    """VACUUM (ANALYZE) every table of the schemas; returns the seconds it took."""
    import time

    t = time.perf_counter()
    for s in schemas:
        for table in tables_of(conn, s):
            conn.execute(f"VACUUM (ANALYZE) {q(s)}.{q(table)}")
    return round(time.perf_counter() - t, 3)


def visibility(conn, schemas) -> dict:
    """Pages and all-visible pages of every table of the schemas, as pg_class holds them (VACUUM sets both). A page that is not
    all-visible makes every index-only scan that reaches it read the table too, so timings are only comparable when every table is
    all-visible. VACUUM can mark a page all-visible only when no session holds a snapshot older than the page's rows."""
    tables = {}
    for s in schemas:
        for t in tables_of(conn, s):
            pages, seen = conn.execute("SELECT relpages, relallvisible FROM pg_class WHERE oid = %s::regclass", (f"{q(s)}.{q(t)}",)).fetchone()
            tables[f"{s}.{t}"] = [int(pages), int(seen)]
    short = sorted(k for k, (p, v) in tables.items() if v < p)
    return {"tables": len(tables), "pages": sum(p for p, _ in tables.values()), "all_visible_pages": sum(v for _, v in tables.values()),
            "all_visible": not short, "not_all_visible": short[:20], "per_table": tables}


def other_sessions(conn) -> int:
    """Client sessions of this database other than this one."""
    return int(conn.execute("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid() "
                            "AND backend_type = 'client backend'").fetchone()[0])


def maintain(conn, namespaces) -> dict:
    """VACUUM (ANALYZE) every table of the namespaces with no other session of the database open, then CHECKPOINT: the maintenance state a
    timed run takes its collection in. Refused while another session is open (its snapshot would keep pages from being marked
    all-visible). Records the visibility before and after and the seconds."""
    import time

    others = other_sessions(conn)
    if others:
        raise RuntimeError(f"{others} other session(s) of the database are open: the collection is vacuumed with none open")
    schemas = [s for ns in namespaces for s in namespace_schemas(conn, ns)]
    before = visibility(conn, schemas)
    seconds = analyze(conn, schemas)
    t = time.perf_counter()
    conn.execute("CHECKPOINT")
    after = visibility(conn, schemas)
    return {"namespaces": list(namespaces), "schemas": len(schemas), "other_sessions": others, "vacuum_analyze_seconds": seconds,
            "checkpoint_seconds": round(time.perf_counter() - t, 3), "before": before, "after": after,
            "note": "the collection's maintenance state for the run: every table vacuumed and analysed with no other session open"}


def drop_namespace(conn, ns: str) -> None:
    for s in namespace_schemas(conn, ns):
        conn.execute(f"DROP SCHEMA IF EXISTS {q(s)} CASCADE")


VACUUM_COUNTS = ("vacuum_count", "autovacuum_count", "analyze_count", "autoanalyze_count", "last_vacuum", "last_autovacuum", "last_analyze", "last_autoanalyze")


def vacuum_counts(conn, schemas) -> dict:
    """Per table of the schemas, pg_stat_all_tables' vacuum and analyse counts and times (as text), to see whether anything vacuumed or
    analysed a table between two readings."""
    out = {}
    for s in schemas:
        for r in conn.execute("SELECT relname, " + ", ".join(VACUUM_COUNTS) + " FROM pg_stat_all_tables WHERE schemaname = %s ORDER BY relname", (s,)).fetchall():
            out[f"{s}.{r[0]}"] = [x if isinstance(x, int) else (None if x is None else str(x)) for x in r[1:]]
    return out


def vacuum_changes(before: dict, after: dict) -> list:
    """Tables whose vacuum or analyse counts or times differ between two readings of `vacuum_counts` (tables in only one reading left out)."""
    return [{"table": t, "before": dict(zip(VACUUM_COUNTS, before[t])), "after": dict(zip(VACUUM_COUNTS, after[t]))}
            for t in sorted(set(before) & set(after)) if before[t] != after[t]]


def after_build(dsn: str, schemas, what: str) -> dict:
    """After a test's build (which ends with VACUUM (ANALYZE) of what it wrote, store.analyze) and before any server of the run starts:
    a CHECKPOINT, then the visibility of the built tables, which must all be all-visible (else nothing is timed)."""
    conn = connect(dsn)
    try:
        conn.execute("CHECKPOINT")
        seen = visibility(conn, schemas)
    finally:
        conn.close()
    out = {"what": what, "schemas": list(schemas), "checkpoint": True, **{k: v for k, v in seen.items() if k != "per_table"},
           "note": "the build ended with VACUUM (ANALYZE) of every table it wrote, with no other session open; then CHECKPOINT; the collection it "
                   "reads besides (a restored namespace) is not vacuumed or analysed"}
    if not seen["all_visible"]:
        raise SystemExit(f"{what}: not all-visible after its build: {seen['not_all_visible']}")
    return out


SEARCHED_TABLES = ("chunks", "chunk_words", "chunk_terms")  # the tables the timed search statements read


def all_schemas(conn) -> list:
    """Every schema of the database but PostgreSQL's own: the collection, its unit schemas, and every namespace a test built or kept."""
    return [r[0] for r in conn.execute("SELECT nspname FROM pg_namespace WHERE nspname NOT LIKE 'pg\\_%' AND nspname <> 'information_schema' ORDER BY 1").fetchall()]


def vacuums_running(conn) -> list:
    """Vacuums and analyses running now in THIS database (pg_stat_progress_vacuum and pg_stat_progress_analyze: autovacuum's and any
    other), each with its table as schema.table and its phase. Another database's (a kept copy's) are left out: their table oids would
    resolve to this database's names."""
    out = []
    for view, kind in (("pg_stat_progress_vacuum", "vacuum"), ("pg_stat_progress_analyze", "analyze")):
        out += [{"kind": kind, "pid": p, "table": t, "phase": ph} for p, t, ph in conn.execute(
            f"SELECT v.pid, n.nspname || '.' || c.relname, v.phase FROM {view} v LEFT JOIN pg_class c ON c.oid = v.relid "
            "LEFT JOIN pg_namespace n ON n.oid = c.relnamespace WHERE v.datid = (SELECT oid FROM pg_database WHERE datname = current_database()) "
            "ORDER BY 1").fetchall()]
    return out
