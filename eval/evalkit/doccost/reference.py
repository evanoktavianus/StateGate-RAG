"""The permitted-only reference of one person: exactly the passages that person's visible set permits, in a namespace of their own, laid
out as the engine lays out a repository (its own migrations, one schema per unit), searched by the engine's own statements with no
visible list and no access decision.

`build(conn, dsn, src_ns, ref_ns, visible, root)` makes the reference namespace `ref_ns` beside the collection's namespace `src_ns`
(the same database): it registers, through `PostgresRepository.put_unit`, every unit that holds a visible document, and copies into
each unit schema, from the collection's same unit schema, the documents row and the ONE version row of every visible (document,
version), every passage of that version with its vector (chunks), its word counts (chunk_words) and its rows of the inverted index
(chunk_terms). The history is not copied: the reference decides nothing. Nothing of another version and nothing of a document the person
may not find is copied, so both sides rank exactly the same passages.

Passage rows are numbered 1, 2, ... over the whole reference in the order (place of the document in the visible list, passage row in the
collection). A search breaks ties by (place, row) with a visible list and by row alone without one, so the reference breaks ties as
the normal request does; `tie_order_consistent` records, per unit, whether the collection's rows also follow the place order (the
condition for the per-unit cut of the vector search to agree on ties). Whether hits and scores agree is checked on every request
anyway.

The reference is searched through `docflow.document_service.retrieve.PartitionedIndex` with `units=[...]` on a repository with
`fold_visible_filter` set: the same statements, the visible-list condition folded away, which the repository allows only on a
repository so marked (`index`). The reference holds only what the person may read, so nothing outside it can be returned."""
from __future__ import annotations

import time
from pathlib import Path

from . import store


def build(conn, dsn: str, src_ns: str, ref_ns: str, visible: dict[str, int], root: str | Path) -> dict:
    q = store.q
    t0 = time.perf_counter()
    if store.namespace_schemas(conn, ref_ns):
        store.drop_namespace(conn, ref_ns)
    src_units = store.unit_schemas(conn, src_ns)
    docs = list(visible)
    unit_of = dict(conn.execute(f"SELECT doc_id, unit FROM {q(src_ns)}.document_units WHERE doc_id = ANY(%s)", (docs,)).fetchall())
    if len(unit_of) != len(docs):
        raise ValueError(f"{len(docs) - len(unit_of)} visible documents are not in the collection")
    units = sorted(set(unit_of.values()))
    repo = store.open_repository(dsn, ref_ns, root)
    try:
        for unit in units:
            repo.put_unit(unit)
    finally:
        repo.close()
    ref_units = store.unit_schemas(conn, ref_ns)
    conn.execute("DROP TABLE IF EXISTS doccost_visible")
    conn.execute("CREATE TEMP TABLE doccost_visible (doc_id text PRIMARY KEY, version int NOT NULL, place int NOT NULL, unit text NOT NULL)")
    with conn.cursor() as cur:
        cur.execute("INSERT INTO doccost_visible SELECT * FROM unnest(%s::text[], %s::int[], %s::int[], %s::text[])",
                    (docs, [visible[d] for d in docs], list(range(len(docs))), [unit_of[d] for d in docs]))
    conn.execute("DROP TABLE IF EXISTS doccost_rows")
    conn.execute("CREATE TEMP TABLE doccost_rows (unit text, old_row bigint, place int)")
    for unit in units:
        s = q(src_units[unit])
        conn.execute(f"INSERT INTO doccost_rows SELECT %s, c.row_no, v.place FROM {s}.chunks c JOIN doccost_visible v USING (doc_id, version) WHERE v.unit = %s", (unit, unit))
    conn.execute("DROP TABLE IF EXISTS doccost_rowmap")
    conn.execute("CREATE TEMP TABLE doccost_rowmap AS SELECT unit, old_row, place, row_number() OVER (ORDER BY place, old_row) AS new_row FROM doccost_rows")
    conn.execute("CREATE INDEX ON doccost_rowmap (unit, old_row)")
    with conn.transaction():
        conn.execute(f"INSERT INTO {q(ref_ns)}.document_units (doc_id, unit) SELECT doc_id, unit FROM doccost_visible ORDER BY place")
        for unit in units:
            s, r = q(src_units[unit]), q(ref_units[unit])
            conn.execute(f"INSERT INTO {r}.documents (doc_id, workflow, owner, workspace, invited) SELECT d.doc_id, d.workflow, d.owner, d.workspace, d.invited "
                         f"FROM {s}.documents d JOIN doccost_visible v USING (doc_id) WHERE v.unit = %s ORDER BY v.place", (unit,))
            conn.execute(f"INSERT INTO {r}.versions (doc_id, version, sha256, size, rel_path, created_at) SELECT x.doc_id, x.version, x.sha256, x.size, x.rel_path, x.created_at "
                         f"FROM {s}.versions x JOIN doccost_visible v USING (doc_id, version) WHERE v.unit = %s ORDER BY v.place", (unit,))
            conn.execute(f"INSERT INTO {r}.chunks (doc_id, version, seq, row_no, pages, breadcrumb, content, embedding) "
                         f"SELECT c.doc_id, c.version, c.seq, m.new_row, c.pages, c.breadcrumb, c.content, c.embedding FROM {s}.chunks c "
                         f"JOIN doccost_rowmap m ON m.unit = %s AND m.old_row = c.row_no ORDER BY m.new_row", (unit,))
            conn.execute(f"INSERT INTO {r}.chunk_words (doc_id, version, seq, n_words, words) SELECT w.doc_id, w.version, w.seq, w.n_words, w.words "
                         f"FROM {s}.chunk_words w JOIN doccost_visible v USING (doc_id, version) WHERE v.unit = %s", (unit,))
            conn.execute(f"INSERT INTO {r}.chunk_terms (doc_id, version, term, row_no, tf, n_words) SELECT t.doc_id, t.version, t.term, m.new_row, t.tf, t.n_words "
                         f"FROM {s}.chunk_terms t JOIN doccost_rowmap m ON m.unit = %s AND m.old_row = t.row_no", (unit,))
            conn.execute(f"SELECT setval(pg_get_serial_sequence('{r}.chunks', 'row_no'), (SELECT coalesce(max(row_no), 0) + 1 FROM {r}.chunks), false)")
    copied = time.perf_counter()
    analyze_s = store.analyze(conn, store.namespace_schemas(conn, ref_ns))
    # what the reference holds against what the visible set permits in the collection
    want = {"chunks": 0, "vectors": 0, "chunk_words": 0, "chunk_terms": 0}
    have = dict(want)
    for unit in units:
        s, r = q(src_units[unit]), q(ref_units[unit])
        row = conn.execute(f"SELECT count(*), count(c.embedding) FROM {s}.chunks c JOIN doccost_visible v USING (doc_id, version)").fetchone()
        want["chunks"] += row[0]
        want["vectors"] += row[1]
        want["chunk_words"] += conn.execute(f"SELECT count(*) FROM {s}.chunk_words w JOIN doccost_visible v USING (doc_id, version)").fetchone()[0]
        want["chunk_terms"] += conn.execute(f"SELECT count(*) FROM {s}.chunk_terms t JOIN doccost_visible v USING (doc_id, version)").fetchone()[0]
        row = conn.execute(f"SELECT count(*), count(embedding) FROM {r}.chunks").fetchone()
        have["chunks"] += row[0]
        have["vectors"] += row[1]
        have["chunk_words"] += conn.execute(f"SELECT count(*) FROM {r}.chunk_words").fetchone()[0]
        have["chunk_terms"] += conn.execute(f"SELECT count(*) FROM {r}.chunk_terms").fetchone()[0]
    ties = {u: int(n) for u, n in conn.execute(
        "SELECT unit, count(*) FILTER (WHERE place < prev) FROM (SELECT unit, place, lag(place) OVER (PARTITION BY unit ORDER BY old_row) AS prev "
        "FROM doccost_rowmap) x GROUP BY unit ORDER BY unit").fetchall()}
    return {"namespace": ref_ns, "units": units, "documents": len(docs), "passages": have["chunks"], "vector_passages": have["vectors"],
            "word_rows": have["chunk_words"], "term_rows": have["chunk_terms"], "permitted": want, "complete": want == have,
            "tie_order_consistent": {u: n == 0 for u, n in ties.items()},
            "bytes": store.size_bytes(conn, store.namespace_schemas(conn, ref_ns)),
            "copy_seconds": round(copied - t0, 3), "analyze_seconds": analyze_s, "build_seconds": round(time.perf_counter() - t0, 3)}


def open_index(dsn: str, ref_ns: str, root: str | Path):
    """The engine's partitioned index on the reference, with the visible-list condition folded away."""
    from docflow.document_service.retrieve import PartitionedIndex

    repo = store.open_repository(dsn, ref_ns, root)
    repo.fold_visible_filter = True
    return PartitionedIndex(repo)


def drop(conn, ref_ns: str) -> None:
    store.drop_namespace(conn, ref_ns)
