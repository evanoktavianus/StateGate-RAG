"""Copies of a whole collection, for a size no stored snapshot has (x100 = the x10 collection copied ten times).

`make_copies(conn, ns, factor)` adds factor - 1 copies of every document of the namespace, in SQL, inside PostgreSQL. Copy j of a
document `d` is the document `d~cj`. It keeps its original's unit (the copy is written in the same unit schema), workspace, owner,
workflow, invited people, the whole history (every entry with its released-version stamp and actor, as stored), every version row (the
same sha256, size and version file: the copy's row names the original's file), and every passage of every version with its breadcrumb,
pages, content and stored vector, its word counts (chunk_words) and its rows of the inverted index (chunk_terms, pointing at the
copy's own passage rows). Nothing is embedded again. People, workspaces, units and workflows are not touched.

Consequently every person may read a copy exactly when they may read its original, at the same version, and each person's visible set
grows by `factor`. The World of a run is loaded from the namespace afterwards (`collection.load`), which is how a collection of that
size would be loaded; `world_with_copies` makes the same World in memory (for tests and for checks).

The copies are added one copy number at a time, each in one transaction, in the order of the originals (document_units.ordinal, then
the passage row), so a copy's passages come after every earlier document's, as a document written later would. A table of this
package (doccost_meta.copies) records what was copied; a namespace is copied once."""
from __future__ import annotations

import random
import time

from . import store

SEP = "~c"


def copy_id(doc_id: str, j: int) -> str:
    return f"{doc_id}{SEP}{j}"


def original_of(doc_id: str) -> tuple[str, int]:
    """(original id, copy number); copy number 0 for an original."""
    if SEP in doc_id:
        base, _, j = doc_id.rpartition(SEP)
        if j.isdigit():
            return base, int(j)
    return doc_id, 0


META = "doccost_meta"


def _meta(conn) -> None:
    conn.execute(f"CREATE SCHEMA IF NOT EXISTS {META}")
    conn.execute(f"CREATE TABLE IF NOT EXISTS {META}.copies (namespace text PRIMARY KEY, factor integer NOT NULL, copies_done integer NOT NULL, "
                 "original_documents integer NOT NULL, started_at timestamptz NOT NULL DEFAULT now(), seconds double precision)")


def recorded(conn, ns: str) -> dict | None:
    if not conn.execute(f"SELECT to_regclass('{META}.copies')").fetchone()[0]:
        return None
    row = conn.execute(f"SELECT factor, copies_done, original_documents, seconds FROM {META}.copies WHERE namespace = %s", (ns,)).fetchone()
    return None if row is None else {"factor": row[0], "copies_done": row[1], "original_documents": row[2], "seconds": row[3]}


def make_copies(conn, ns: str, factor: int) -> dict:
    """Adds factor - 1 copies of every document of namespace `ns` (see the module docstring). Returns the counts before and after and
    the seconds of each copy number. Stops, changing nothing, when the namespace was copied before, a unit schema holds a table this
    function does not copy, or an original's id already looks like a copy's."""
    q = store.q
    if factor < 2:
        raise ValueError("a factor of at least 2")
    _meta(conn)
    if recorded(conn, ns) is not None:
        raise SystemExit(f"the namespace {ns} was copied before ({recorded(conn, ns)}): restore it again to copy it anew")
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
    conn.execute(f"INSERT INTO {META}.copies (namespace, factor, copies_done, original_documents) VALUES (%s, %s, 0, %s)", (ns, factor, n_orig))
    conn.execute("DROP TABLE IF EXISTS doccost_originals")
    conn.execute(f"CREATE TEMP TABLE doccost_originals AS SELECT doc_id, unit, ordinal FROM {q(ns)}.document_units")
    conn.execute("CREATE INDEX ON doccost_originals (doc_id)")
    t_all, per_copy = time.perf_counter(), []
    for j in range(1, factor):
        t = time.perf_counter()
        sfx = f"{SEP}{j}"
        with conn.transaction():
            conn.execute(f"INSERT INTO {q(ns)}.document_units (doc_id, unit) SELECT doc_id || %s, unit FROM doccost_originals ORDER BY ordinal", (sfx,))
            for schema in units.values():
                s = q(schema)
                conn.execute(f"INSERT INTO {s}.documents (doc_id, workflow, owner, workspace, invited) SELECT d.doc_id || %s, d.workflow, d.owner, d.workspace, d.invited "
                             f"FROM {s}.documents d JOIN doccost_originals o USING (doc_id) ORDER BY o.ordinal", (sfx,))
                conn.execute(f"INSERT INTO {s}.versions (doc_id, version, sha256, size, rel_path, created_at) SELECT v.doc_id || %s, v.version, v.sha256, v.size, v.rel_path, v.created_at "
                             f"FROM {s}.versions v JOIN doccost_originals o USING (doc_id) ORDER BY o.ordinal, v.version", (sfx,))
                conn.execute(f"INSERT INTO {s}.history (subject_id, seq, event, at) SELECT h.subject_id || %s, h.seq, h.event, h.at "
                             f"FROM {s}.history h JOIN doccost_originals o ON o.doc_id = h.subject_id ORDER BY o.ordinal, h.seq", (sfx,))
                conn.execute(f"INSERT INTO {s}.chunks (doc_id, version, seq, pages, breadcrumb, content, embedding) "
                             f"SELECT c.doc_id || %s, c.version, c.seq, c.pages, c.breadcrumb, c.content, c.embedding "
                             f"FROM {s}.chunks c JOIN doccost_originals o USING (doc_id) ORDER BY o.ordinal, c.row_no", (sfx,))
                conn.execute(f"INSERT INTO {s}.chunk_words (doc_id, version, seq, n_words, words) SELECT w.doc_id || %s, w.version, w.seq, w.n_words, w.words "
                             f"FROM {s}.chunk_words w JOIN doccost_originals o USING (doc_id)", (sfx,))
                conn.execute(f"INSERT INTO {s}.chunk_terms (doc_id, version, term, row_no, tf, n_words) "
                             f"SELECT t.doc_id || %s, t.version, t.term, c2.row_no, t.tf, t.n_words FROM {s}.chunk_terms t "
                             f"JOIN doccost_originals o USING (doc_id) JOIN {s}.chunks c ON c.row_no = t.row_no "
                             f"JOIN {s}.chunks c2 ON c2.doc_id = c.doc_id || %s AND c2.version = c.version AND c2.seq = c.seq", (sfx, sfx))
            conn.execute(f"UPDATE {META}.copies SET copies_done = %s WHERE namespace = %s", (j, ns))
        per_copy.append(round(time.perf_counter() - t, 3))
    seconds = round(time.perf_counter() - t_all, 3)
    conn.execute(f"UPDATE {META}.copies SET seconds = %s WHERE namespace = %s", (seconds, ns))
    analyze_s = store.analyze(conn, store.namespace_schemas(conn, ns))
    after = store.counts(conn, ns)
    problems = [f"{t}: {after[t]} rows, expected {factor * before[t]}" for t in (*store.UNIT_TABLES, "document_units") if after[t] != factor * before[t]]
    problems += [f"{t}: {after[t]} rows, expected {before[t]} (not copied)" for t in ("people", "workspaces", "units") if after[t] != before[t]]
    problems += row_order_problems(conn, ns)
    return {"namespace": ns, "factor": factor, "before": before, "after": after, "copy_seconds": per_copy, "seconds": seconds,
            "analyze_seconds": analyze_s, "problems": problems}


def row_order_problems(conn, ns: str) -> list[str]:
    """Per unit: whether the passage rows of the copies come in the order of their documents (document_units.ordinal), as rows of
    documents written one after the other do. A search breaks ties by row; a copy's place in that order is then its document's."""
    q = store.q
    out = []
    for unit, schema in store.unit_schemas(conn, ns).items():
        bad = conn.execute(f"SELECT count(*) FROM (SELECT o.ordinal, lag(o.ordinal) OVER (ORDER BY c.row_no) AS prev FROM {q(schema)}.chunks c "
                           f"JOIN {q(ns)}.document_units o USING (doc_id)) x WHERE ordinal < prev").fetchone()[0]
        if bad:
            out.append(f"unit {unit}: {bad} passage rows come before a row of an earlier document")
    return out


def world_with_copies(world, factor: int):
    """The same copies in a World in memory: the documents of `world` followed by copies 1 .. factor-1 of each, in that order (copy
    number first), each sharing its original's history object (a history is never changed in place) and holding its own copies of
    the invited people, version stamps and actors. Returns the world, its documents replaced."""
    from docflow.stores.documents import Document

    base = list(world.documents.values())
    docs = {d.id: d for d in base}
    for j in range(1, factor):
        for d in base:
            c = copy_id(d.id, j)
            docs[c] = Document(c, d.workspace, d.owner, d.workflow, d.timeline, set(d.invited), list(d.shas), list(d.actors), unit=d.unit)
    world.documents = docs
    return world


def check_copies(world, people=None, sample: int | None = None, seed: int = 1) -> dict:
    """For every person and every copy (or `sample` random (person, copy) pairs), the decision on the copy equals the decision on its
    original, for finding and for opening: visible or not, and which version (`World.readable_version`). Returns counts and the first
    mismatches; any mismatch is a failure."""
    people = sorted(world.users) if people is None else list(people)
    copies = [d for d in world.documents if original_of(d)[1] > 0]
    missing = sorted({original_of(c)[0] for c in copies} - set(world.documents))
    if sample is None:
        cells = [(p, c) for p in people for c in copies]
    else:
        rng = random.Random(seed)
        cells = [(rng.choice(people), rng.choice(copies)) for _ in range(sample)] if copies and people else []
    t = time.perf_counter()
    compared = mismatched = visible = 0
    first = []
    for p, c in cells:
        o = original_of(c)[0]
        for for_search in (True, False):
            a = world.readable_version(c, p, for_search=for_search)
            b = world.readable_version(o, p, for_search=for_search)
            compared += 1
            visible += a is not None
            if a != b:
                mismatched += 1
                if len(first) < 20:
                    first.append({"person": p, "copy": c, "for_search": for_search, "copy_decision": a, "original_decision": b})
    return {"mode": "all" if sample is None else f"sample of {sample} (seed {seed})", "people": len(people), "copies": len(copies),
            "cells": len(cells), "decisions_compared": compared, "visible_decisions": visible, "mismatches": mismatched,
            "first_mismatches": first, "originals_missing": missing[:20], "ok": mismatched == 0 and not missing, "seconds": round(time.perf_counter() - t, 3)}


GLOBAL_COPIED = (("orgs", "org_id", "ordinal"), ("people", "user_id, org, unit, groups, org_admin, positions, attrs", "ordinal"),
                 ("workspaces", "ws_id, org, members, group_roles", "ws_id"), ("workflow_versions", "name, sha256, yaml, kept_at", "seq"),
                 ("workflows", "name, yaml, sha256, loaded_at", "name"), ("workflow_releases", "entry", "seq"))


def extract_originals(conn, dsn: str, src_ns: str, dst_ns: str, files) -> dict:
    """A namespace `dst_ns` holding only the ORIGINAL documents of a copied namespace `src_ns` (every document whose id is not a copy's),
    with everything else the source holds: the collection the copies were made from, rebuilt in SQL. The new namespace is made by the
    engine's own migrations; every row is copied as stored (passage rows keep their numbers, so the inverted index points where it did)."""
    q = store.q
    t0 = time.perf_counter()
    if store.namespace_schemas(conn, dst_ns):
        raise SystemExit(f"the namespace {dst_ns} exists already")
    src_units = store.unit_schemas(conn, src_ns)
    orgs_of = dict(conn.execute(f"SELECT unit_id, org FROM {q(src_ns)}.units").fetchall())
    repo = store.open_repository(dsn, dst_ns, files)
    try:
        for unit in src_units:
            repo.put_unit(unit, orgs_of.get(unit))
    finally:
        repo.close()
    dst_units = store.unit_schemas(conn, dst_ns)
    not_copy = f"NOT (doc_id LIKE '%{SEP}%')"
    with conn.transaction():
        for table, cols, order in GLOBAL_COPIED:
            conn.execute(f"INSERT INTO {q(dst_ns)}.{table} ({cols}) SELECT {cols} FROM {q(src_ns)}.{table} ORDER BY {order}")
        conn.execute(f"INSERT INTO {q(dst_ns)}.document_units (doc_id, unit) SELECT doc_id, unit FROM {q(src_ns)}.document_units WHERE {not_copy} ORDER BY ordinal")
    for unit, s in src_units.items():
        d = q(dst_units[unit])
        s = q(s)
        with conn.transaction():
            conn.execute(f"INSERT INTO {d}.documents SELECT * FROM {s}.documents WHERE {not_copy}")
            conn.execute(f"INSERT INTO {d}.versions SELECT * FROM {s}.versions WHERE {not_copy} ORDER BY doc_id, version")
            conn.execute(f"INSERT INTO {d}.history SELECT * FROM {s}.history WHERE NOT (subject_id LIKE '%{SEP}%') ORDER BY subject_id, seq")
            conn.execute(f"INSERT INTO {d}.chunks (doc_id, version, seq, row_no, pages, breadcrumb, content, embedding) "
                         f"SELECT doc_id, version, seq, row_no, pages, breadcrumb, content, embedding FROM {s}.chunks WHERE {not_copy} ORDER BY row_no")
            conn.execute(f"SELECT setval(pg_get_serial_sequence('{dst_units[unit]}.chunks', 'row_no'), (SELECT coalesce(max(row_no), 0) + 1 FROM {d}.chunks), false)")
            conn.execute(f"INSERT INTO {d}.chunk_words SELECT * FROM {s}.chunk_words WHERE {not_copy}")
            conn.execute(f"INSERT INTO {d}.chunk_terms SELECT * FROM {s}.chunk_terms WHERE {not_copy}")
    analyze_s = store.analyze(conn, store.namespace_schemas(conn, dst_ns))
    return {"source": src_ns, "namespace": dst_ns, "counts": store.counts(conn, dst_ns), "bytes": store.size_bytes(conn, store.namespace_schemas(conn, dst_ns)),
            "seconds": round(time.perf_counter() - t0, 1), "analyze_seconds": analyze_s}
