"""The copies of `copies.make_copies`, made on several database connections at once, with checks that the result is the same collection.

    python -m evalkit.doccost.fastcopies copies  --dsn DSN --namespace union --files FILES --factor 10 [--jobs 8] [--wal-size 16GB] --out F
    python -m evalkit.doccost.fastcopies verify  --dsn DSN --namespace union [--jobs 8] --out F   # every copy against its original (also run by copies)
    python -m evalkit.doccost.fastcopies plant-check --dsn DSN --namespace union --out F     # test of verify on a throw-away copied collection
    python -m evalkit.doccost.fastcopies digest  --dsn DSN --namespace union --out F         # what a collection holds, for `compare`
    python -m evalkit.doccost.fastcopies answers --dsn DSN --namespace union --files FILES --pairs P --start 0 --end 6 --out F
    python -m evalkit.doccost.fastcopies compare A.json B.json                               # two digests or two answer files

What is made
------------
Exactly what `copies.make_copies` makes (see copies.py): copy j of document d is `d~cj`, with its original's unit, workspace, owner,
workflow, invited people, whole history, version rows, passages with their vectors, word counts and inverted-index rows. Each row is
written by the same SQL statement as there, in the same order.

Why the result is the same, row for row
---------------------------------------
Every unit of a namespace is a schema of its own (documents, versions, chunks, history, chunk_words, chunk_terms), and the passage row
numbers (chunks.row_no) come from that schema's own sequence. `make_copies` runs, for each copy number j = 1 .. factor-1 in turn, the
document_units insert and then the six inserts of every unit schema. Here:

  * the document_units inserts of every copy number run first, one after the other, on one connection (the only table shared by the
    units; its `ordinal` sequence is used by nothing else, so every copy gets the ordinal it gets there);
  * then each unit schema is given to one connection, which runs that schema's six inserts for j = 1, 2, .. factor-1 in turn. No other
    connection writes to that schema, so its sequence hands out the same row numbers in the same order, and every table receives its
    rows in the same order as there (the heap of each table is filled in the same order);
  * the originals' temporary table of every connection is made as there (TEMP, from document_units, before any copy is added).

Only the split into transactions differs (one per schema and copy number instead of one per copy number) and the session's commit
durability (synchronous_commit off; a crash would lose the unfinished build, which is thrown away and restored anyway). The checkpoint
distance is raised for the build (ALTER SYSTEM max_wal_size, reloaded) and reset afterwards, followed by a CHECKPOINT, so the cluster's
settings are what they were. VACUUM (ANALYZE) of every table of the namespace follows, as in `copies`, spread over the connections.
No index, constraint, trigger or table setting is dropped, changed or rebuilt.

`digest` records, per table of every schema of the cluster's database: the row count, an order-free hash of the rows, a hash of the rows
in their physical order (ctid), and the catalog (columns, indexes, constraints, triggers, sequences, settings); `answers` records the
hits (document, version, passage, score) of the service's own calls for a block of pairs; `compare` lists every difference.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

from . import copies, store

SEP = copies.SEP
META = copies.META
UNIT_STATEMENTS = ("documents", "versions", "history", "chunks", "chunk_words", "chunk_terms")


def _unit_sql(s: str) -> list[tuple[str, int]]:
    """The six inserts of one unit schema for one copy number, as copies.make_copies writes them: (SQL, how many times the suffix is bound)."""
    return [
        (f"INSERT INTO {s}.documents (doc_id, workflow, owner, workspace, invited) SELECT d.doc_id || %s, d.workflow, d.owner, d.workspace, d.invited "
         f"FROM {s}.documents d JOIN doccost_originals o USING (doc_id) ORDER BY o.ordinal", 1),
        (f"INSERT INTO {s}.versions (doc_id, version, sha256, size, rel_path, created_at) SELECT v.doc_id || %s, v.version, v.sha256, v.size, v.rel_path, v.created_at "
         f"FROM {s}.versions v JOIN doccost_originals o USING (doc_id) ORDER BY o.ordinal, v.version", 1),
        (f"INSERT INTO {s}.history (subject_id, seq, event, at) SELECT h.subject_id || %s, h.seq, h.event, h.at "
         f"FROM {s}.history h JOIN doccost_originals o ON o.doc_id = h.subject_id ORDER BY o.ordinal, h.seq", 1),
        (f"INSERT INTO {s}.chunks (doc_id, version, seq, pages, breadcrumb, content, embedding) "
         f"SELECT c.doc_id || %s, c.version, c.seq, c.pages, c.breadcrumb, c.content, c.embedding "
         f"FROM {s}.chunks c JOIN doccost_originals o USING (doc_id) ORDER BY o.ordinal, c.row_no", 1),
        (f"INSERT INTO {s}.chunk_words (doc_id, version, seq, n_words, words) SELECT w.doc_id || %s, w.version, w.seq, w.n_words, w.words "
         f"FROM {s}.chunk_words w JOIN doccost_originals o USING (doc_id)", 1),
        (f"INSERT INTO {s}.chunk_terms (doc_id, version, term, row_no, tf, n_words) "
         f"SELECT t.doc_id || %s, t.version, t.term, c2.row_no, t.tf, t.n_words FROM {s}.chunk_terms t "
         f"JOIN doccost_originals o USING (doc_id) JOIN {s}.chunks c ON c.row_no = t.row_no "
         f"JOIN {s}.chunks c2 ON c2.doc_id = c.doc_id || %s AND c2.version = c.version AND c2.seq = c.seq", 2),
    ]


def _session(dsn: str):
    conn = store.connect(dsn)
    conn.execute("SET synchronous_commit = off")
    return conn


def _originals(conn, ns: str) -> None:
    """The originals' table of copies.make_copies, in this session."""
    conn.execute("DROP TABLE IF EXISTS doccost_originals")
    conn.execute(f"CREATE TEMP TABLE doccost_originals AS SELECT doc_id, unit, ordinal FROM {store.q(ns)}.document_units")
    conn.execute("CREATE INDEX ON doccost_originals (doc_id)")


def _unit_weights(conn, units: dict) -> dict:
    """schema -> bytes of its tables, to hand the largest schemas out first."""
    return {s: store.size_bytes(conn, [s]) for s in units.values()}


def _run_pool(jobs: int, tasks: list, work) -> list:
    """Runs work(task, conn_slot) for every task on `jobs` threads, largest first as given; the first error stops the rest and is raised."""
    todo: queue.Queue = queue.Queue()
    for t in tasks:
        todo.put(t)
    results, errors, lock = [], [], threading.Lock()

    def worker(slot: int) -> None:
        while not errors:
            try:
                t = todo.get_nowait()
            except queue.Empty:
                return
            try:
                r = work(t, slot)
                with lock:
                    results.append(r)
            except BaseException as e:  # noqa: BLE001 - reported below
                with lock:
                    errors.append((t, e))
                return

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(max(1, min(jobs, len(tasks))))]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        t, e = errors[0]
        raise RuntimeError(f"{t}: {e}") from e
    return results


def make_copies_parallel(dsn: str, ns: str, factor: int, jobs: int = 8, wal_size: str | None = "16GB") -> dict:
    """copies.make_copies on `jobs` connections (module docstring). Returns the same record as there, plus the parallel layout."""
    q = store.q
    if factor < 2:
        raise ValueError("a factor of at least 2")
    conn = store.connect(dsn)
    copies._meta(conn)
    if copies.recorded(conn, ns) is not None:
        raise SystemExit(f"the namespace {ns} was copied before ({copies.recorded(conn, ns)}): restore it again to copy it anew")
    units = store.unit_schemas(conn, ns)
    for unit, schema in units.items():
        extra = sorted(set(store.tables_of(conn, schema)) - set(store.UNIT_TABLES))
        if extra:
            raise SystemExit(f"unit {unit}: tables {extra} are not copied by this function: stopping")
    clash = conn.execute(f"SELECT doc_id FROM {q(ns)}.document_units WHERE doc_id LIKE %s LIMIT 1", (f"%{SEP}%",)).fetchone()
    if clash:
        raise SystemExit(f"an original document id holds {SEP!r} ({clash[0]}): copy ids would not be told apart")
    before = store.counts(conn, ns)
    n_orig = before["document_units"]
    weights = _unit_weights(conn, units)
    order = sorted(units.values(), key=lambda s: -weights[s])

    wal_before = None
    if wal_size:
        wal_before = conn.execute("SELECT setting || coalesce(unit, '') FROM pg_settings WHERE name = 'max_wal_size'").fetchone()[0]
        conn.execute(f"ALTER SYSTEM SET max_wal_size = '{wal_size}'")
        conn.execute("SELECT pg_reload_conf()")

    t_all = time.perf_counter()
    try:
        # one session per worker, each with the originals' table taken before any copy exists
        sessions = [_session(dsn) for _ in range(max(1, min(jobs, len(order))))]
        for c in sessions:
            _originals(c, ns)
        conn.execute(f"INSERT INTO {META}.copies (namespace, factor, copies_done, original_documents) VALUES (%s, %s, 0, %s)", (ns, factor, n_orig))
        _originals(conn, ns)
        t = time.perf_counter()
        for j in range(1, factor):
            with conn.transaction():
                conn.execute(f"INSERT INTO {q(ns)}.document_units (doc_id, unit) SELECT doc_id || %s, unit FROM doccost_originals ORDER BY ordinal", (f"{SEP}{j}",))
        document_units_s = round(time.perf_counter() - t, 3)

        def copy_unit(schema: str, slot: int) -> dict:
            c = sessions[slot]
            s = q(schema)
            per = []
            t0 = time.perf_counter()
            for j in range(1, factor):
                sfx = f"{SEP}{j}"
                tj = time.perf_counter()
                with c.transaction():
                    for sql, n in _unit_sql(s):
                        c.execute(sql, (sfx,) * n)
                per.append(round(time.perf_counter() - tj, 3))
            return {"schema": schema, "slot": slot, "bytes_before": weights[schema], "copy_seconds": per, "seconds": round(time.perf_counter() - t0, 3)}

        per_unit = _run_pool(len(sessions), order, copy_unit)
        conn.execute(f"UPDATE {META}.copies SET copies_done = %s WHERE namespace = %s", (factor - 1, ns))
        seconds = round(time.perf_counter() - t_all, 3)
        conn.execute(f"UPDATE {META}.copies SET seconds = %s WHERE namespace = %s", (seconds, ns))

        # VACUUM (ANALYZE) of every table of the namespace, as store.analyze does, spread over the sessions (largest schemas first)
        t = time.perf_counter()
        schemas = store.namespace_schemas(conn, ns)
        by_size = sorted(schemas, key=lambda s: -store.size_bytes(conn, [s]))
        _run_pool(len(sessions), by_size, lambda s, slot: store.analyze(sessions[slot], [s]))
        analyze_s = round(time.perf_counter() - t, 3)
        for c in sessions:
            c.close()
    finally:
        if wal_size:
            conn.execute("ALTER SYSTEM RESET max_wal_size")
            conn.execute("SELECT pg_reload_conf()")
            conn.execute("CHECKPOINT")
    wal_after = conn.execute("SELECT setting || coalesce(unit, '') FROM pg_settings WHERE name = 'max_wal_size'").fetchone()[0]

    after = store.counts(conn, ns)
    problems = [f"{t}: {after[t]} rows, expected {factor * before[t]}" for t in (*store.UNIT_TABLES, "document_units") if after[t] != factor * before[t]]
    problems += [f"{t}: {after[t]} rows, expected {before[t]} (not copied)" for t in ("people", "workspaces", "units") if after[t] != before[t]]
    problems += copies.row_order_problems(conn, ns)
    if wal_size and wal_after != wal_before:
        problems.append(f"max_wal_size is {wal_after} after the build, {wal_before} before")
    return {"namespace": ns, "factor": factor, "before": before, "after": after, "seconds": seconds, "analyze_seconds": analyze_s,
            "jobs": len(sessions), "document_units_seconds": document_units_s, "per_unit": sorted(per_unit, key=lambda r: -r["seconds"]),
            "max_wal_size": {"before": wal_before, "during": wal_size, "after": wal_after}, "problems": problems}


# ── every copy holds what its original holds ────────────────────────────────────────────────────────────────────────────────────
#
# Per unit schema and per kind of row, a digest per document: the number of its rows and two sums of 60-bit slices of each row's md5
# (order-free, exact numerics). A copy `d~cj` passes a kind when its digest equals its original `d`'s, and every original with rows of
# that kind has factor-1 copies with rows of it. Passage row numbers differ between a copy and its original by construction, so the
# term rows are compared through the passage they point to (version, seq of the passage of the same document).

_COPY_RE = "~c[0-9]+$"


def _kinds(ns: str, s: str) -> dict:
    q = store.q
    return {
        # unit, workspace, owner, workflow, invited people (sharing)
        "document": f"SELECT d.doc_id, md5(concat_ws(':', du.unit, d.workspace, d.owner, d.workflow, d.invited::text)) AS m "
                    f"FROM {s}.documents d LEFT JOIN {q(ns)}.document_units du USING (doc_id)",
        "versions": f"SELECT doc_id, md5(concat_ws(':', version, sha256, size, rel_path, created_at)) AS m FROM {s}.versions",
        # the whole history with its stamps and actors (the workflow state is read from it)
        "history": f"SELECT subject_id AS doc_id, md5(concat_ws(':', seq, event::text, at)) AS m FROM {s}.history",
        "passages": f"SELECT doc_id, md5(concat_ws(':', version, seq, pages::text, breadcrumb, content, coalesce(md5(vector_send(embedding)), 'NO VECTOR'))) AS m FROM {s}.chunks",
        "words": f"SELECT doc_id, md5(concat_ws(':', version, seq, n_words, words::text)) AS m FROM {s}.chunk_words",
        "terms": f"SELECT t.doc_id, md5(concat_ws(':', t.version, coalesce(c.seq::text, 'NO PASSAGE'), t.term, t.tf, t.n_words)) AS m FROM {s}.chunk_terms t "
                 f"LEFT JOIN {s}.chunks c ON c.row_no = t.row_no AND c.doc_id = t.doc_id AND c.version = t.version",
    }


def _compare_sql(inner: str) -> str:
    h = "('x' || substr(m, {0}, 15))::bit(60)::bigint::numeric"
    return (f"WITH r AS ({inner}), d AS (SELECT doc_id, count(*) AS n, sum({h.format(1)}) AS a, sum({h.format(16)}) AS b FROM r GROUP BY doc_id), "
            f"x AS (SELECT c.doc_id, (o.doc_id IS NOT NULL AND c.n = o.n AND c.a = o.a AND c.b = o.b) AS same FROM d c "
            f"LEFT JOIN d o ON o.doc_id = regexp_replace(c.doc_id, '{_COPY_RE}', '') WHERE c.doc_id ~ '{_COPY_RE}') "
            f"SELECT (SELECT count(*) FROM d WHERE doc_id !~ '{_COPY_RE}'), (SELECT count(*) FROM x), (SELECT count(*) FROM x WHERE NOT same), "
            f"coalesce((SELECT array_agg(doc_id ORDER BY doc_id) FROM (SELECT doc_id FROM x WHERE NOT same ORDER BY doc_id LIMIT 5) y), '{{}}')")


def verify_copies(dsn: str, ns: str, factor: int | None = None, jobs: int = 8) -> dict:
    """Every copy against its original, per unit schema and kind (above), on `jobs` connections; plus, per unit, every passage has a
    vector (count(embedding) = count(*)) and every term row points to a passage of its own document. `ok` only when nothing differs."""
    conn = store.connect(dsn)
    rec = copies.recorded(conn, ns)
    factor = factor or (rec or {}).get("factor")
    if not factor:
        raise SystemExit(f"the namespace {ns} has no copies record: give --factor")
    units = store.unit_schemas(conn, ns)
    weights = _unit_weights(conn, units)
    tasks = sorted(((schema, kind) for schema in units.values() for kind in _kinds(ns, "x")),
                   key=lambda t: -(weights[t[0]] * (4 if t[1] in ("terms", "passages") else 1)))
    sessions = [store.connect(dsn) for _ in range(max(1, min(jobs, len(tasks))))]
    t0 = time.perf_counter()

    def check(task, slot: int) -> dict:
        schema, kind = task
        c = sessions[slot]
        t = time.perf_counter()
        originals, copies_n, bad, first = c.execute(_compare_sql(_kinds(ns, store.q(schema))[kind])).fetchone()
        r = {"schema": schema, "kind": kind, "originals": originals, "copies": copies_n, "expected_copies": originals * (factor - 1),
             "differing": bad, "first_differing": list(first), "seconds": round(time.perf_counter() - t, 1)}
        if kind == "passages":
            r["passages"], r["with_vector"] = c.execute(f"SELECT count(*), count(embedding) FROM {store.q(schema)}.chunks").fetchone()
        if kind == "terms":
            r["terms_without_passage"] = c.execute(f"SELECT count(*) FROM {store.q(schema)}.chunk_terms t WHERE NOT EXISTS (SELECT 1 FROM {store.q(schema)}.chunks c "
                                                   f"WHERE c.row_no = t.row_no AND c.doc_id = t.doc_id AND c.version = t.version)").fetchone()[0]
        r["ok"] = (bad == 0 and copies_n == r["expected_copies"] and r.get("passages") == r.get("with_vector") and not r.get("terms_without_passage"))
        return r

    rows = _run_pool(len(sessions), tasks, check)
    for c in sessions:
        c.close()
    # the namespace's own table of documents and units: every original has factor-1 copies, each in its original's unit
    du = conn.execute(f"WITH u AS (SELECT doc_id, unit FROM {store.q(ns)}.document_units) "
                      f"SELECT (SELECT count(*) FROM u WHERE doc_id !~ '{_COPY_RE}'), (SELECT count(*) FROM u WHERE doc_id ~ '{_COPY_RE}'), "
                      f"(SELECT count(*) FROM u c LEFT JOIN u o ON o.doc_id = regexp_replace(c.doc_id, '{_COPY_RE}', '') "
                      f" WHERE c.doc_id ~ '{_COPY_RE}' AND (o.doc_id IS NULL OR o.unit <> c.unit))").fetchone()
    document_units = {"originals": du[0], "copies": du[1], "expected_copies": du[0] * (factor - 1), "copies_without_original_or_in_another_unit": du[2]}
    document_units["ok"] = du[1] == du[0] * (factor - 1) and du[2] == 0
    failed = [r for r in rows if not r["ok"]]
    return {"namespace": ns, "factor": factor, "ok": not failed and document_units["ok"], "seconds": round(time.perf_counter() - t0, 1),
            "document_units": document_units, "failed": sorted(failed, key=lambda r: (r["schema"], r["kind"])),
            "checked": sorted(rows, key=lambda r: (r["schema"], r["kind"]))}


def plant_check(dsn: str, ns: str, jobs: int = 8) -> dict:
    """On a THROW-AWAY copied collection: plants one fault of each kind in one copy (a passage without its vector, a changed passage
    text, the document moved to another workspace), runs `verify_copies` after each, and puts the copied value back from the original.
    Passes when each fault is caught under the kind it belongs to, and the collection passes again after each repair."""
    q = store.q
    conn = store.connect(dsn)
    units = store.unit_schemas(conn, ns)
    schema = max(units.values(), key=lambda s: conn.execute(f"SELECT count(*) FROM {q(s)}.chunks").fetchone()[0])
    s = q(schema)
    doc, version, seq = conn.execute(f"SELECT doc_id, version, seq FROM {s}.chunks WHERE doc_id ~ '{_COPY_RE}' ORDER BY row_no LIMIT 1").fetchone()
    orig = conn.execute(f"SELECT regexp_replace(%s, '{_COPY_RE}', '')", (doc,)).fetchone()[0]
    other_ws = conn.execute(f"SELECT workspace FROM {s}.documents WHERE workspace <> (SELECT workspace FROM {s}.documents WHERE doc_id = %s) LIMIT 1", (doc,)).fetchone()[0]
    plants = [
        ("passages", "a passage without its vector", f"UPDATE {s}.chunks SET embedding = NULL WHERE doc_id = %s AND version = %s AND seq = %s", (doc, version, seq),
         f"UPDATE {s}.chunks c SET embedding = o.embedding FROM {s}.chunks o WHERE c.doc_id = %s AND o.doc_id = %s AND o.version = c.version AND o.seq = c.seq AND c.version = %s AND c.seq = %s",
         (doc, orig, version, seq), "chunks"),
        ("passages", "a changed passage text", f"UPDATE {s}.chunks SET content = content || ' (changed)' WHERE doc_id = %s AND version = %s AND seq = %s", (doc, version, seq),
         f"UPDATE {s}.chunks c SET content = o.content FROM {s}.chunks o WHERE c.doc_id = %s AND o.doc_id = %s AND o.version = c.version AND o.seq = c.seq AND c.version = %s AND c.seq = %s",
         (doc, orig, version, seq), "chunks"),
        ("document", "the copy moved to another workspace", f"UPDATE {s}.documents SET workspace = %s WHERE doc_id = %s", (other_ws, doc),
         f"UPDATE {s}.documents c SET workspace = o.workspace FROM {s}.documents o WHERE c.doc_id = %s AND o.doc_id = %s", (doc, orig), "documents"),
    ]
    out = {"schema": schema, "copy": doc, "original": orig, "before": verify_copies(dsn, ns, jobs=jobs)["ok"], "plants": []}
    for kind, what, plant, pargs, repair, rargs, table in plants:
        conn.execute(f"ALTER TABLE {s}.{q(table)} DISABLE TRIGGER USER")
        try:
            conn.execute(plant, pargs)
            v = verify_copies(dsn, ns, jobs=jobs)
            caught = [(r["kind"], r["first_differing"], r.get("passages"), r.get("with_vector")) for r in v["failed"]]
            conn.execute(repair, rargs)
        finally:
            conn.execute(f"ALTER TABLE {s}.{q(table)} ENABLE TRIGGER USER")
        after = verify_copies(dsn, ns, jobs=jobs)["ok"]
        out["plants"].append({"fault": what, "kind": kind, "caught": caught, "caught_as_its_kind": any(k == kind and doc in f for k, f, _, _ in caught),
                              "passes_after_repair": after})
    out["ok"] = out["before"] and all(p["caught_as_its_kind"] and p["passes_after_repair"] for p in out["plants"])
    return out


# ── what a collection holds ─────────────────────────────────────────────────────────────────────────────────────────────────────

_SYSTEM = "nspname NOT IN ('pg_catalog', 'information_schema', 'pg_toast') AND nspname NOT LIKE 'pg_temp_%' AND nspname NOT LIKE 'pg_toast_temp_%'"
# columns that record when or how fast a build ran, not what it made
_VOLATILE = {(META, "copies"): ("started_at", "seconds")}


def _row_hash_sql(s: str, t: str, cols: list[str]) -> str:
    """count, an order-free hash (two sums of 60-bit slices of each row's md5) and a hash of the rows in physical order (each row's
    slice times its position by ctid), all exact numerics."""
    row = "md5(ROW(" + ", ".join(store.q(c) for c in cols) + ")::text)"
    h1 = f"('x' || substr({row}, 1, 15))::bit(60)::bigint::numeric"
    h2 = f"('x' || substr({row}, 16, 15))::bit(60)::bigint::numeric"
    return (f"SELECT count(*), coalesce(sum(h1), 0)::text || ':' || coalesce(sum(h2), 0)::text, coalesce(sum(h1 * pos), 0)::text "
            f"FROM (SELECT {h1} AS h1, {h2} AS h2, row_number() OVER (ORDER BY ctid) AS pos FROM {store.q(s)}.{store.q(t)}) x")


def digest(dsn: str, ns: str) -> dict:
    conn = store.connect(dsn)
    out = {"database": conn.execute("SELECT current_database()").fetchone()[0], "namespace": ns, "tables": {}, "catalog": {}}
    tables = conn.execute(f"SELECT n.nspname, c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace WHERE c.relkind = 'r' AND {_SYSTEM} ORDER BY 1, 2").fetchall()
    t0 = time.perf_counter()
    for s, t in tables:
        cols = [r[0] for r in conn.execute("SELECT attname FROM pg_attribute WHERE attrelid = %s::regclass AND attnum > 0 AND NOT attisdropped ORDER BY attnum",
                                           (f"{store.q(s)}.{store.q(t)}",)).fetchall()]
        cols = [c for c in cols if c not in _VOLATILE.get((s, t), ())]
        n, h, phys = conn.execute(_row_hash_sql(s, t, cols)).fetchone()
        out["tables"][f"{s}.{t}"] = {"rows": int(n), "content": h, "physical_order": phys,
                                     "bytes": int(conn.execute("SELECT pg_total_relation_size(%s::regclass)", (f"{store.q(s)}.{store.q(t)}",)).fetchone()[0])}
    out["hash_seconds"] = round(time.perf_counter() - t0, 1)
    cat = out["catalog"]
    cat["columns"] = [list(r) for r in conn.execute(f"SELECT table_schema, table_name, column_name, data_type, column_default, is_nullable FROM information_schema.columns "
                                                    f"WHERE table_schema IN (SELECT nspname FROM pg_namespace WHERE {_SYSTEM}) ORDER BY 1, 2, ordinal_position").fetchall()]
    cat["indexes"] = [list(r) for r in conn.execute(f"SELECT schemaname, tablename, indexname, indexdef FROM pg_indexes WHERE schemaname IN (SELECT nspname FROM pg_namespace WHERE {_SYSTEM}) ORDER BY 1, 2, 3").fetchall()]
    cat["constraints"] = [list(r) for r in conn.execute(f"SELECT n.nspname, c.conrelid::regclass::text, c.conname, pg_get_constraintdef(c.oid) FROM pg_constraint c "
                                                        f"JOIN pg_namespace n ON n.oid = c.connamespace WHERE {_SYSTEM} ORDER BY 1, 2, 3").fetchall()]
    cat["triggers"] = [list(r) for r in conn.execute(f"SELECT n.nspname, c.relname, t.tgname, pg_get_triggerdef(t.oid) FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid "
                                                     f"JOIN pg_namespace n ON n.oid = c.relnamespace WHERE NOT t.tgisinternal AND {_SYSTEM} ORDER BY 1, 2, 3").fetchall()]
    cat["sequences"] = [list(r) for r in conn.execute("SELECT schemaname, sequencename, last_value FROM pg_sequences ORDER BY 1, 2").fetchall()]
    cat["table_options"] = [list(r) for r in conn.execute(f"SELECT n.nspname, c.relname, c.relkind, c.relpersistence, coalesce(c.reloptions::text, '') FROM pg_class c "
                                                          f"JOIN pg_namespace n ON n.oid = c.relnamespace WHERE c.relkind IN ('r', 'i', 'S') AND {_SYSTEM} ORDER BY 1, 2").fetchall()]
    cat["settings"] = [list(r) for r in conn.execute("SELECT name, setting FROM pg_settings WHERE source NOT IN ('default', 'override', 'client', 'session') ORDER BY 1").fetchall()]
    cat["auto_conf"] = [list(r) for r in conn.execute("SELECT name, setting FROM pg_file_settings WHERE sourcefile LIKE '%postgresql.auto.conf' ORDER BY 1").fetchall()]
    cat["extensions"] = [list(r) for r in conn.execute("SELECT extname, extversion FROM pg_extension ORDER BY 1").fetchall()]
    cat["copies_record"] = copies.recorded(conn, ns)
    if cat["copies_record"]:
        cat["copies_record"].pop("seconds", None)
    # what the visibility map says (VACUUM sets it): pages all-visible per table, as a share
    out["all_visible_share"] = {f"{s}.{t}": float(r[0]) if r[0] is not None else None for s, t in tables
                                for r in [conn.execute("SELECT CASE WHEN relpages > 0 THEN round(relallvisible::numeric / relpages, 3) END FROM pg_class WHERE oid = %s::regclass",
                                                       (f"{store.q(s)}.{store.q(t)}",)).fetchone()]}
    out["analyzed"] = {f"{r[0]}.{r[1]}": r[2] is not None for r in conn.execute(f"SELECT schemaname, relname, last_analyze FROM pg_stat_user_tables WHERE schemaname LIKE %s ORDER BY 1, 2", (ns + "%",)).fetchall()}
    return out


# ── what the service answers ────────────────────────────────────────────────────────────────────────────────────────────────────

def answers(dsn: str, ns: str, files: str, pairs_file: str, start: int, end: int, channels: list[str], limit: int = 5) -> dict:
    """The service's own answer (stages.Plain, untimed use) of every channel for pairs [start:end): hits with document, version,
    passage and score for the searches, the listed documents, the opened document."""
    from . import collection, run, stages

    loaded = collection.load(dsn, ns, files)
    chosen = json.loads(Path(pairs_file).read_text())
    chosen = chosen["pairs"] if isinstance(chosen, dict) and "pairs" in chosen else chosen
    todo, skipped, qs, vecs = run.requests_of(chosen[start:end], loaded.world)
    plain = stages.Plain(loaded.world, loaded.repo)
    rows = []
    for p in todo:
        req = {"query": qs[p["question"]]["text"], "vector": vecs[p["question"]], "open_doc": p.get("open_doc"),
               "hidden_doc": p.get("hidden_doc") if p.get("hidden_doc") in loaded.world.documents else None, **run.versions_for(loaded.world, p)}
        got = {}
        for ch in channels:
            if stages.available(ch, req):
                ans, _ = plain.run(ch, p["asker"], req, limit)
                got[ch] = json.loads(json.dumps(stages.answer_rows(ch, ans), default=str))
        rows.append({"question": p["question"], "asker": p["asker"], "answers": got})
    return {"namespace": ns, "pairs": len(todo), "skipped": len(skipped), "channels": channels, "limit": limit, "rows": rows}


def compare(a: dict, b: dict) -> dict:
    diffs = []
    if "tables" in a:
        for k in sorted(set(a["tables"]) | set(b["tables"])):
            x, y = a["tables"].get(k), b["tables"].get(k)
            if x is None or y is None:
                diffs.append(f"table {k} only in {'b' if x is None else 'a'}")
                continue
            for f in ("rows", "content", "physical_order"):
                if x[f] != y[f]:
                    diffs.append(f"{k}: {f} differs ({x[f]} / {y[f]})")
        for k in sorted(set(a["catalog"]) | set(b["catalog"])):
            if a["catalog"].get(k) != b["catalog"].get(k):
                xa, xb = a["catalog"].get(k), b["catalog"].get(k)
                if isinstance(xa, list) and isinstance(xb, list):
                    sa, sb = {json.dumps(r) for r in xa}, {json.dumps(r) for r in xb}
                    diffs.append(f"catalog {k}: {len(sa - sb)} entries only in a, {len(sb - sa)} only in b: {sorted(sa - sb)[:3]} / {sorted(sb - sa)[:3]}")
                else:
                    diffs.append(f"catalog {k}: {xa} / {xb}")
        summary = {"tables": len(a["tables"]), "rows": sum(t["rows"] for t in a["tables"].values()),
                   "catalog_entries": {k: len(v) if isinstance(v, list) else v for k, v in a["catalog"].items()}}
    else:
        if len(a["rows"]) != len(b["rows"]):
            diffs.append(f"pairs: {len(a['rows'])} / {len(b['rows'])}")
        n = 0
        for ra, rb in zip(a["rows"], b["rows"]):
            for ch in sorted(set(ra["answers"]) | set(rb["answers"])):
                n += 1
                if ra["answers"].get(ch) != rb["answers"].get(ch):
                    diffs.append(f"{ra['question']} {ra['asker']} {ch}: answers differ")
        summary = {"pairs": len(a["rows"]), "answers_compared": n,
                   "search_hits_compared": sum(len(r["answers"].get(ch, [])) for r in a["rows"] for ch in ("keyword", "vector", "hybrid"))}
    return {"same": not diffs, "differences": diffs, **summary}


def _write(obj, path: str | None) -> None:
    text = json.dumps(obj, indent=1, default=str) + "\n"
    if path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".part")
        tmp.write_text(text)
        os.replace(tmp, p)
        print(f"wrote {p}", file=sys.stderr)
    else:
        sys.stdout.write(text)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evalkit.doccost.fastcopies", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def db(s, files=True):
        s.add_argument("--dsn", default=os.environ.get("DATABASE_URL", ""))
        s.add_argument("--namespace", required=True)
        if files:
            s.add_argument("--files", required=True)

    s = sub.add_parser("copies", help="the copies of `copies` on several connections (one unit schema per connection)")
    db(s)
    s.add_argument("--factor", type=int, required=True, help="the size after copying, as a multiple of the size before (2 or more)")
    s.add_argument("--jobs", type=int, default=os.cpu_count() or 4, help="connections (default: the number of CPUs)")
    s.add_argument("--wal-size", default="16GB", help="max_wal_size during the build, reset afterwards ('' keeps the cluster's)")
    s.add_argument("--out")
    s = sub.add_parser("verify", help="every copy against its original, per unit and kind of row (document, versions, history, passages with vectors, words, terms)")
    db(s, files=False)
    s.add_argument("--factor", type=int, help="default: the namespace's copies record")
    s.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    s.add_argument("--out")
    s = sub.add_parser("plant-check", help="TEST on a throw-away copied collection: one planted fault per kind must be caught by verify, then repaired")
    db(s, files=False)
    s.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    s.add_argument("--out")
    s = sub.add_parser("digest", help="row counts, row hashes (order-free and physical order) of every table, and the catalog")
    db(s, files=False)
    s.add_argument("--out")
    s = sub.add_parser("answers", help="the service's answers (hits with scores, lists, opened documents) for a block of pairs")
    db(s)
    s.add_argument("--pairs", required=True)
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--end", type=int, default=6)
    s.add_argument("--channels", default="keyword,vector,hybrid,list,open,open_refused,open_version,open_version_refused")
    s.add_argument("--limit", type=int, default=5)
    s.add_argument("--out")
    s = sub.add_parser("compare", help="two digests or two answer files: every difference")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--out")
    a = ap.parse_args(argv)

    if a.cmd == "copies":
        res = make_copies_parallel(a.dsn, a.namespace, a.factor, a.jobs, a.wal_size or None)
        conn = store.connect(a.dsn)
        res["bytes_after"] = store.size_bytes(conn, store.namespace_schemas(conn, a.namespace))
        # required: every copy holds what its original holds (verify_copies); the build fails when it does not
        res["verify"] = verify_copies(a.dsn, a.namespace, a.factor, a.jobs)
        if not res["verify"]["ok"]:
            res["problems"].append(f"verify: {len(res['verify']['failed'])} unit/kind check(s) failed, document_units ok={res['verify']['document_units']['ok']}")
        _write(res, a.out)
        if res["problems"]:
            sys.exit("the copies are not complete: " + "; ".join(res["problems"]))
    elif a.cmd == "verify":
        res = verify_copies(a.dsn, a.namespace, a.factor, a.jobs)
        _write(res, a.out)
        if not res["ok"]:
            sys.exit("a copy differs from its original: " + "; ".join(f"{r['schema']} {r['kind']} {r['first_differing']}" for r in res["failed"][:5]))
    elif a.cmd == "plant-check":
        res = plant_check(a.dsn, a.namespace, a.jobs)
        _write(res, a.out)
        if not res["ok"]:
            sys.exit("a planted fault was not caught, or the collection does not pass after its repair")
    elif a.cmd == "digest":
        _write(digest(a.dsn, a.namespace), a.out)
    elif a.cmd == "answers":
        _write(answers(a.dsn, a.namespace, a.files, a.pairs, a.start, a.end, a.channels.split(","), a.limit), a.out)
    elif a.cmd == "compare":
        res = compare(json.loads(Path(a.a).read_text()), json.loads(Path(a.b).read_text()))
        _write(res, a.out)
        if not res["same"]:
            sys.exit(f"{len(res['differences'])} difference(s)")


if __name__ == "__main__":
    main()
