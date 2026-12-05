"""StateGate's filter with an approximate vector index (pgvector HNSW): does the index still return the passages the exact search
returns, and how long does the search take. A measuring arm beside the engine; the engine's code is not changed.

    python -m evalkit.doccost.ann build --dsn DSN --namespace union --out build.json
    python -m evalkit.doccost.ann run   --dsn DSN --namespace union --files FILES --pairs P --start 0 --end 120 \\
                                        [--modes E,A,B] [--repetitions 3] --out run.json

What is the engine's and what is the arm's
-------------------------------------------
The engine's own code gives, per (question, asker) pair: the asker's visible set (`World.visible(asker, for_search=True)`, the function
every search of the API calls), its split by unit (`PartitionedIndex._by_unit`), the exact ranking (`PartitionedIndex.similar` and
`search`, which run the repository's own statements), the merge over units and the fusion of a hybrid search (`retrieve.fuse`). The
arm runs one statement of its own, per unit: the engine's vector statement (postgres_repository `_PostgresIndex.similar`: the same
columns, the same visible-list condition, `embedding IS NOT NULL`, the same distance) with `ORDER BY embedding <=> q LIMIT k` in place
of the engine's `ORDER BY embedding <=> q, row_no LIMIT k`. The engine's extra tie-break by row cannot be served by an HNSW index, so the
engine's statement scans exactly even with an index present; the arm's shape is the one the index can serve. Nothing goes through
HTTP: the API's statement cannot use the index (above), and the visible set is the same function the API calls.

Modes
-----
  E  exact: the engine's own statement (the paper's mechanism), the reference;
  A  approximate, pgvector's defaults: the HNSW index built with m = 16, ef_construction = 64, searched with hnsw.ef_search = 40 and
     hnsw.iterative_scan off (filtering then applies after the index scan);
  B  approximate with pgvector's own answer to filtered search: as A with `hnsw.iterative_scan = strict_order` (its defaults:
     hnsw.max_scan_tuples 20,000, hnsw.scan_mem_multiplier 1).

Measured per pair and mode, for vector search and for hybrid search (keyword part exact in every mode; the vector part of A and B from
the index): the top 10 returned, how many of the exact top 10 are among them (`correct`: a passage counts when it is in the exact top
10 or, for vector search, its similarity equals the exact 10th one: a tie the engine broke by row), recall = correct / min(10, exact
returned), whether fewer than 10 came back while the exact search gave 10, the statement time, and for every unit statement whether
its plan uses the HNSW index (EXPLAIN, FORMAT JSON: an Index Scan on the unit's HNSW index) or falls back to a scan and sort. Passages
are compared by (document, version, seq). The visible share of the collection (visible passages / all passages) is recorded per pair.

Per unit of every pair and approximate mode: the unit's name, its passages, the visible passages in it (the unit-level visible share),
the rows the approximate statement returned there and how many of that unit's own exact top 10 they hold (unit-level recall; the unit's
exact top 10 is the arm's statement with the ordering written `(embedding <=> q) + 0`, which no index serves, its plan checked to hold no
HNSW scan; on the API-check pairs these per-unit lists merged by the engine's rule are compared with the engine's exact top 10), and the
planner's estimated cost of the chosen plan and of the alternative (see `approximate`). For the merged top 10, exact and approximate,
the unit each passage came from. The build also counts the pairs of passages with equal vectors by where they lie.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

from psycopg import sql

from . import collection, pairs as pairs_mod, record, run as run_mod, store

K = 10
INDEX = "ann_hnsw_embedding"
MODES = {"E": "exact: the engine's own statement",
         "A": "approximate: pgvector HNSW defaults (m 16, ef_construction 64, ef_search 40, iterative_scan off), planner left alone",
         "B": "approximate: as A with hnsw.iterative_scan = strict_order (pgvector's own setting for filtered search), planner left alone",
         "AF": "index forced by planner settings: as A with enable_sort = off (ef_search 40)",
         "BF": "index forced by planner settings: as B with enable_sort = off (iterative scan strict_order, ef_search 40)",
         **{f"F{n}": f"index forced by planner settings: as AF with hnsw.ef_search = {n}" for n in (100, 200, 400, 1000)}}
# enable_sort = off for the arm's statement only: the sort of the visible passages by distance is then priced out, so the plan that ranks
# is an ordered scan of the HNSW index, the visible-list condition applied to the rows it yields. Nothing else of the session is changed.
SETTINGS = {"A": {"hnsw.ef_search": "40", "hnsw.iterative_scan": "off"},
            "B": {"hnsw.ef_search": "40", "hnsw.iterative_scan": "strict_order"},
            "AF": {"hnsw.ef_search": "40", "hnsw.iterative_scan": "off", "enable_sort": "off"},
            "BF": {"hnsw.ef_search": "40", "hnsw.iterative_scan": "strict_order", "enable_sort": "off"},
            **{f"F{n}": {"hnsw.ef_search": str(n), "hnsw.iterative_scan": "off", "enable_sort": "off"} for n in (100, 200, 400, 1000)}}
FORCED = {m for m, s in SETTINGS.items() if s.get("enable_sort") == "off"}
ITERATIVE = {m for m, s in SETTINGS.items() if s.get("hnsw.iterative_scan") != "off"}
SHOWN = ("hnsw.ef_search", "hnsw.iterative_scan", "hnsw.max_scan_tuples", "hnsw.scan_mem_multiplier", "enable_sort")
CANDIDATES = 40  # hnsw.ef_search of AF: the nearest passages one plain index scan yields before any filter
COLUMNS = "doc_id, version, seq, pages, breadcrumb, content, row_no"


# ── building the index on a copy ───────────────────────────────────────────────────────────────────────────────────────────

EQUAL_VECTORS = """WITH g AS (SELECT md5(embedding::text) AS h, doc_id, version, count(*) AS c FROM {s}.chunks WHERE embedding IS NOT NULL GROUP BY 1, 2, 3),
     d AS (SELECT h, doc_id, sum(c) AS c FROM g GROUP BY 1, 2),
     t AS (SELECT h, sum(c) AS c FROM g GROUP BY 1)
SELECT (SELECT coalesce(sum(c * (c - 1) / 2), 0) FROM t), (SELECT coalesce(sum(c * (c - 1) / 2), 0) FROM d),
       (SELECT coalesce(sum(c * (c - 1) / 2), 0) FROM g)"""


def equal_vector_pairs(conn, schema: str) -> dict:
    """Pairs of passages in one unit with the same vector (compared through md5 of the vector's text form, grouped by hash, so memory
    stays small), split into: same document and version, same document another version, different documents."""
    every, same_doc, same_version = (int(x) for x in conn.execute(EQUAL_VECTORS.format(s=store.q(schema))).fetchone())
    return {"pairs": every, "same_document_same_version": same_version, "same_document_other_version": same_doc - same_version,
            "different_documents": every - same_doc}


def build(dsn: str, ns: str, maintenance_work_mem: str = "1GB", rebuild: bool = False) -> dict:
    """An HNSW index with pgvector's defaults (`USING hnsw (embedding vector_cosine_ops)`, no WITH options) on every unit's passages,
    then ANALYZE. Records per unit: passages, distinct vectors (two passages with the same vector would distort such an index), the
    pairs of passages with equal vectors by where they lie, build seconds and index bytes. With `rebuild`, an existing index is dropped
    first and built again with the same settings. Run on a copy of a collection, never on a timing set."""
    conn = store.connect(dsn)
    conn.execute(f"SET maintenance_work_mem = '{maintenance_work_mem}'")
    out = {"namespace": ns, "maintenance_work_mem": maintenance_work_mem, "rebuild": rebuild, "index": "USING hnsw (embedding vector_cosine_ops), no options: pgvector defaults m = 16, ef_construction = 64",
           "max_parallel_maintenance_workers": conn.execute("SHOW max_parallel_maintenance_workers").fetchone()[0], "pgvector": conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0],
           "postgres": conn.execute("SELECT version()").fetchone()[0], "units": {}, "started": record.now()}
    t_all = time.perf_counter()
    for unit, schema in store.unit_schemas(conn, ns).items():
        s = store.q(schema)
        # distinct vectors counted through a small key (md5 of the text form): counting the 1536-number vectors themselves holds them all in memory
        n, distinct = conn.execute(f"SELECT count(*), count(DISTINCT md5(embedding::text)) FROM {s}.chunks WHERE embedding IS NOT NULL").fetchone()
        equal = equal_vector_pairs(conn, schema)
        if rebuild:
            conn.execute(f"DROP INDEX IF EXISTS {s}.{INDEX}")
        t = time.perf_counter()
        conn.execute(f"CREATE INDEX IF NOT EXISTS {INDEX} ON {s}.chunks USING hnsw (embedding vector_cosine_ops)")
        built = round(time.perf_counter() - t, 1)
        conn.execute(f"ANALYZE {s}.chunks")
        size = conn.execute("SELECT coalesce(pg_relation_size(to_regclass(%s)), 0)", (f"{schema}.{INDEX}",)).fetchone()[0]
        out["units"][unit] = {"schema": schema, "passages": int(n), "distinct_vectors": int(distinct), "equal_vector_pairs": equal,
                              "build_seconds": built, "index_bytes": int(size)}
    out["seconds"] = round(time.perf_counter() - t_all, 1)
    out["passages"] = sum(u["passages"] for u in out["units"].values())
    out["duplicate_vectors"] = sum(u["passages"] - u["distinct_vectors"] for u in out["units"].values())
    out["equal_vector_pairs"] = {k: sum(u["equal_vector_pairs"][k] for u in out["units"].values())
                                 for k in ("pairs", "same_document_same_version", "same_document_other_version", "different_documents")}
    return out


# ── the arm's statement ────────────────────────────────────────────────────────────────────────────────────────────────────

def _statement(table, index_usable: bool = True) -> sql.Composed:
    """The arm's statement. With `index_usable` False the ordering is written `(embedding <=> q) + 0`: the same order, which no index
    can serve, so the plan is the planner's best one without the HNSW index (everything else of the plan left free)."""
    order = "embedding <=> %s::vector" if index_usable else "(embedding <=> %s::vector) + 0"
    return sql.SQL("SELECT " + COLUMNS + ", 1 - (embedding <=> %s::vector) AS similarity FROM {} "
                   "WHERE (doc_id, version) IN (SELECT * FROM unnest(%s::text[], %s::int[])) AND embedding IS NOT NULL "
                   "ORDER BY " + order + " LIMIT %s").format(table)


def _settings(conn, settings: dict) -> None:
    for k, v in settings.items():
        conn.execute(sql.SQL("SET LOCAL {} = {}").format(sql.Identifier(*k.split(".")), sql.Literal(v)))


set_local = _settings


def statement(table, filtered: bool = True, index_usable: bool = True) -> sql.Composed:
    """The arm's statement; without `filtered` there is no visible-list condition (args (q, q, limit))."""
    if filtered:
        return _statement(table, index_usable)
    order = "embedding <=> %s::vector" if index_usable else "(embedding <=> %s::vector) + 0"
    return sql.SQL("SELECT " + COLUMNS + ", 1 - (embedding <=> %s::vector) AS similarity FROM {} WHERE embedding IS NOT NULL "
                   "ORDER BY " + order + " LIMIT %s").format(table)


def settings_in_force(conn, settings: dict) -> dict:
    """The values of SHOWN after `settings`, read in a transaction of its own."""
    conn.execute("SELECT '[1]'::vector")  # loads pgvector in this session, so its settings exist to be shown
    with conn.transaction():
        _settings(conn, settings)
        return {s: conn.execute(sql.SQL("SHOW {}").format(sql.Identifier(*s.split(".")))).fetchone()[0] for s in SHOWN}


def delivered(plan: list, name: str = INDEX):
    """Rows the HNSW index node handed on (Actual Rows x Actual Loops); None when the plan does not scan the index."""
    found = []

    def walk(node):
        if node.get("Index Name") == name and "Index" in node.get("Node Type", ""):
            found.append(round(node.get("Actual Rows", 0) * node.get("Actual Loops", 1)))
        for c in node.get("Plans", []):
            walk(c)
    for p in plan:
        walk(p["Plan"])
    return sum(found) if found else None


def unit_search(conn, table, q: str, limit: int, settings: dict, part: dict | None = None, explain: bool = False) -> tuple[list, dict]:
    """One unit's statement under `settings` in its own transaction. `part` {doc: version} is the visible list (None: no filter).
    Returns ([(similarity, Passage)], facts); with `explain`, facts hold `index`, `delivered`, `shape`, `chosen` (EXPLAIN ANALYZE, untimed)."""
    from docflow.stores.postgres_repository import _passage

    stmt = statement(table, filtered=part is not None)
    args = (q, list(part), [part[d] for d in part], q, limit) if part is not None else (q, q, limit)
    facts = {}
    with conn.transaction():
        _settings(conn, settings)
        if explain:
            # explain="plan": the plan without running it (cost and shape; `delivered` is then None); True: EXPLAIN ANALYZE
            head = "EXPLAIN (FORMAT JSON) " if explain == "plan" else "EXPLAIN (ANALYZE, FORMAT JSON) "
            plan = conn.execute(sql.SQL(head) + stmt, args, prepare=False).fetchone()[0]
            pf = plan_facts(plan)
            facts = {"index": pf["index"], "delivered": delivered(plan) if explain is True else None, "shape": pf["shape"], "chosen": plan_cost(plan)}
        rows = conn.execute(stmt, args, prepare=False).fetchall()
        if explain:
            # the alternative plan's cost, as in `approximate`: with the index chosen, the statement no index serves; else enable_sort off
            if facts["index"]:
                alt = conn.execute(sql.SQL("EXPLAIN (FORMAT JSON) ") + statement(table, filtered=part is not None, index_usable=False), args, prepare=False).fetchone()[0]
                facts["alternative_is"] = "the statement with the index made unusable (ordering + 0)"
            else:
                _settings(conn, {"enable_sort": "off"})
                alt = conn.execute(sql.SQL("EXPLAIN (FORMAT JSON) ") + stmt, args, prepare=False).fetchone()[0]
                facts["alternative_is"] = "the statement with enable_sort = off"
            facts["alternative"] = plan_cost(alt)
    return [(float(r[7]), _passage(r)) for r in rows], facts


def merge_by_row(lists, limit: int) -> list:
    """The engine's merge of whole-unit searches (no visible set): similarity, then row."""
    rows = [sp for xs in lists for sp in xs]
    rows.sort(key=lambda sp: (-sp[0], sp[1].row))
    return rows[:limit]


def tie_at_cut(scored: list, limit: int) -> bool:
    """Whether the item after position `limit` of a sorted, uncut list has the score of the last kept item."""
    return len(scored) > limit >= 1 and scored[limit - 1][0] == scored[limit][0]


def rows_of(scored: list) -> list:
    return [[p.doc, p.version, p.seq, s] for s, p in scored]


class ListCorpus:
    """A corpus for `retrieve.hybrid` whose keyword search is the engine's and whose semantic search returns a given list."""

    def __init__(self, keyword_index, semantic_rows: list):
        self.keyword_index, self.semantic_rows = keyword_index, semantic_rows

    def search(self, query, visible, limit=5):
        return self.keyword_index.search(query, visible, limit)

    def similar(self, vector, visible, limit=5):
        return self.semantic_rows[:limit]


class _Fixed:
    """A keyword 'index' that returns a list already computed by the engine's keyword search (the same for every mode of a pair)."""

    def __init__(self, ranked: list):
        self.ranked = ranked

    def search(self, query, visible, limit=5):
        return self.ranked[:limit]


def hybrid_rows(access, corpus, user: str, query: str, vector) -> list:
    """The engine's own `retrieve.hybrid` with no cut: the fused list [(score, Passage)], best first."""
    from docflow.document_service import retrieve
    return [(h.score, h.passage) for h in retrieve.hybrid(access, corpus, user, query, vector, limit=None)]


def plan_cost(plan: list) -> dict:
    """The planner's estimated total cost of a plan (EXPLAIN FORMAT JSON, top node), whether it scans the HNSW index, and how many of
    its nodes are disabled by planner settings (PostgreSQL 18 counts disabled nodes apart from the cost, so the cost is a plain estimate)."""
    def disabled(node):
        return int(bool(node.get("Disabled"))) + sum(disabled(c) for c in node.get("Plans", []))
    top = plan[0]["Plan"]
    return {"total_cost": top.get("Total Cost"), "index": uses_index(plan), "disabled_nodes": disabled(top),
            "disabled_nodes_reported": top.get("Disabled Nodes")}


def exact_units(repo, parts: dict, vector, limit: int) -> tuple[dict, dict]:
    """Per unit, that unit's own exact top `limit`: the arm's statement with the HNSW index made unusable (ordering `+ 0`), its plan
    checked to hold no HNSW scan. Returns ({unit: [(similarity, passage)]}, {unit: whether the plan scanned the HNSW index})."""
    from docflow.stores.postgres_repository import _passage, vector_literal

    q = vector_literal(vector)
    lists, hnsw = {}, {}
    for unit, part in parts.items():
        docs = list(part)
        stmt = _statement(repo._x(unit, "chunks"), index_usable=False)
        args = (q, docs, [part[d] for d in docs], q, limit)
        with repo._read() as conn:
            with conn.transaction():
                hnsw[unit] = uses_index(conn.execute(sql.SQL("EXPLAIN (FORMAT JSON) ") + stmt, args, prepare=False).fetchone()[0])
                rows = conn.execute(stmt, args, prepare=False).fetchall()
        lists[unit] = [(float(r[7]), _passage(r)) for r in rows]
    return lists, hnsw


def engine_plans_with_hnsw(repo, parts: dict, vector, limit: int) -> int:
    """How many units' plans of the ENGINE's own exact statement (postgres_repository `_PostgresIndex.similar`: ordering
    `embedding <=> q, row_no`) scan the HNSW index (EXPLAIN, not run). Must be 0: else the exact rows are not exact."""
    q = vector_literal(vector)
    n = 0
    for unit, part in parts.items():
        docs = list(part)
        stmt = sql.SQL("SELECT " + COLUMNS + ", 1 - (embedding <=> %s::vector) AS similarity FROM {} "
                       "WHERE (doc_id, version) IN (SELECT * FROM unnest(%s::text[], %s::int[])) AND embedding IS NOT NULL "
                       "ORDER BY embedding <=> %s::vector, row_no LIMIT %s").format(repo._x(unit, "chunks"))
        with repo._read() as conn:
            n += uses_index(conn.execute(sql.SQL("EXPLAIN (FORMAT JSON) ") + stmt, (q, docs, [part[d] for d in docs], q, limit), prepare=False).fetchone()[0])
    return n


def same_ties_aside(a: list, b: list) -> bool:
    """Two scored lists of one length hold the same passages, apart from passages whose score equals the last kept score (a tie at the cut)."""
    if len(a) != len(b):
        return False
    ka, kb = {key(p): s for s, p in a}, {key(p): s for s, p in b}
    last = min([s for s, _ in a] + [s for s, _ in b]) if a else None
    return all(ka[k] == last for k in set(ka) - set(kb)) and all(kb[k] == last for k in set(kb) - set(ka))


def merge(lists, place: dict, limit: int) -> list:
    """Per-unit (similarity, passage) lists merged as the engine merges: similarity, then the document's place in the visible set, then row."""
    rows = [sp for xs in lists for sp in xs]
    rows.sort(key=lambda sp: (-sp[0], place[sp[1].doc], sp[1].row))
    return rows[:limit]


def uses_index(plan: list, name: str = INDEX) -> bool:
    """Whether a plan (EXPLAIN FORMAT JSON) has an index scan on the HNSW index."""
    def walk(node):
        if node.get("Index Name") == name and "Index" in node.get("Node Type", ""):
            return True
        return any(walk(c) for c in node.get("Plans", []))
    return any(walk(p["Plan"]) for p in plan)


def plan_facts(plan: list, name: str = INDEX) -> dict:
    """From an EXPLAIN (ANALYZE, FORMAT JSON) plan: whether the HNSW index is scanned; the visible list's rows as the planner estimated
    them and as they were (the unnest function scan); whether the visible-list condition is applied after the index scan (a filter on
    the index scan node, or a join above it with the list on its other side); and the plan's shape (node types, depth first)."""
    facts = {"index": False, "visible_rows_estimated": None, "visible_rows_actual": None, "filter_after_index": False}
    shape = []

    def walk(node, parent=None):
        label = node.get("Node Type", "?") + (f"({node['Index Name']})" if node.get("Index Name") else "")
        children = node.get("Plans", [])
        shape.append(label)
        if node.get("Node Type") == "Function Scan" and "unnest" in (node.get("Function Name"), node.get("Alias")) and facts["visible_rows_estimated"] is None:
            facts["visible_rows_estimated"] = node.get("Plan Rows")
            facts["visible_rows_actual"] = node.get("Actual Rows")
        if node.get("Index Name") == name and "Index" in node.get("Node Type", ""):
            facts["index"] = True
            below = json.dumps(children)
            above_join = parent is not None and any(w in parent.get("Node Type", "") for w in ("Join", "Nested Loop"))
            facts["filter_after_index"] = ("unnest" not in below) and (bool(node.get("Filter")) or above_join)
        for c in children:
            walk(c, node)

    for p in plan:
        walk(p["Plan"])
    facts["shape"] = " > ".join(shape)
    return facts


def approximate(repo, parts: dict, vector, limit: int, mode: str, place: dict, explain=True, info: dict | None = None) -> tuple[list, list, float]:
    """The arm's search: per unit the index-usable statement under the mode's settings, merged over units as the engine merges
    (similarity, then the document's place in the visible set, then row). Returns (merged top `limit` as (similarity, passage), per unit
    the facts of its plan (EXPLAIN ANALYZE, untimed; with `explain`), seconds of the statements alone). For the forced modes the facts
    also hold what the index's nearest CANDIDATES passages are, with no filter: visible, another version of a visible document (an older
    version's passage can carry the very vector of the visible one), or not visible. With `explain` the facts also hold the unit's name,
    the rows it returned (`rows`, for the caller to compare and drop), and the planner's cost of the chosen plan and of the alternative:
    when the chosen plan scans the HNSW index, the same statement with the index made unusable (ordering `+ 0`); when it does not, the
    statement with `enable_sort = off` added (checked: `alternative.index`). Costs are estimates only (EXPLAIN without ANALYZE for the
    alternative), not timed. With `explain="light"` the facts hold only the unit, whether the index was scanned and the rows its node
    handed on (`delivered`). `info`, when given, receives the uncut merged list's tie at the cut (`tie_at_cut`) and per unit the rows
    returned (`unit_rows`)."""
    from docflow.stores.postgres_repository import _passage, vector_literal

    q = vector_literal(vector)
    merged, facts, seconds = [], [], 0.0
    returned = {}
    for unit, part in parts.items():
        table = repo._x(unit, "chunks")
        docs = list(part)
        versions = [part[d] for d in docs]
        stmt = _statement(table)
        args = (q, docs, versions, q, limit)
        with repo._read() as conn:
            with conn.transaction():
                _settings(conn, SETTINGS[mode])
                if explain == "light":
                    plan = conn.execute(sql.SQL("EXPLAIN (ANALYZE, FORMAT JSON) ") + stmt, args, prepare=False).fetchone()[0]
                    facts.append({"unit": unit, "index": uses_index(plan), "delivered": delivered(plan)})
                elif explain:
                    plan = conn.execute(sql.SQL("EXPLAIN (ANALYZE, FORMAT JSON) ") + stmt, args, prepare=False).fetchone()[0]
                    f = plan_facts(plan)
                    f["unit"] = unit
                    f["chosen"] = plan_cost(plan)
                    f["delivered"] = delivered(plan)
                    if mode in ("AF", "BF"):
                        cand = conn.execute(sql.SQL("SELECT doc_id, version FROM {} WHERE embedding IS NOT NULL ORDER BY embedding <=> %s::vector LIMIT %s")
                                            .format(table), (q, CANDIDATES)).fetchall()
                        f["candidates"] = {"visible": sum(1 for d, v in cand if part.get(d) == v),
                                           "other_version_of_visible": sum(1 for d, v in cand if d in part and part[d] != v),
                                           "not_visible": sum(1 for d, v in cand if d not in part)}
                    facts.append(f)
                t = time.perf_counter()
                rows = conn.execute(stmt, args, prepare=False).fetchall()  # planned at every run, as EXPLAIN shows it
                seconds += time.perf_counter() - t
                returned[unit] = len(rows)
                if explain is True:
                    # the alternative plan's cost, after the rows (a setting changed here is gone with the transaction)
                    if f["index"]:
                        alt = conn.execute(sql.SQL("EXPLAIN (FORMAT JSON) ") + _statement(table, index_usable=False), args, prepare=False).fetchone()[0]
                        f["alternative_is"] = "the statement with the index made unusable (ordering + 0)"
                    else:
                        _settings(conn, {"enable_sort": "off"})
                        alt = conn.execute(sql.SQL("EXPLAIN (FORMAT JSON) ") + stmt, args, prepare=False).fetchone()[0]
                        f["alternative_is"] = "the statement with enable_sort = off"
                    f["alternative"] = plan_cost(alt)
                    f["rows"] = [(float(r[7]), _passage(r)) for r in rows]
        merged += [(float(r[7]), _passage(r)) for r in rows]
    merged.sort(key=lambda sp: (-sp[0], place[sp[1].doc], sp[1].row))
    if info is not None:
        info["tie_at_cut"] = tie_at_cut(merged, limit)
        info["unit_rows"] = returned
    return merged[:limit], facts, seconds


from collections import namedtuple
_Saved = namedtuple("_Saved", "doc version seq row")


def _scored(rows: list) -> list:
    """Saved rows [doc, version, seq, score] as (score, passage) with the fields a comparison and the fusion use."""
    return [(r[3], _Saved(r[0], r[1], r[2], None)) for r in rows]


def key(p) -> tuple:
    return (p.doc, p.version, p.seq)


def vector_literal(vector) -> str:
    from docflow.stores.postgres_repository import vector_literal as lit
    return lit(vector)


def compare(exact: list, got: list, ties: bool = True) -> dict:
    """How many of the exact top `K` the other list holds; with `ties`, a passage whose score equals the exact K-th score also counts
    (the engine broke that tie by row). recall = correct / min(K, exact returned)."""
    want = {key(p) for _, p in exact}
    tenth = exact[-1][0] if exact and len(exact) >= K else None
    correct = sum(1 for s, p in got if key(p) in want or (ties and tenth is not None and s == tenth))
    correct = min(correct, len(exact))
    return {"exact_returned": len(exact), "returned": len(got), "correct": correct,
            "recall": (correct / min(K, len(exact))) if exact else None, "fewer_than_exact": len(got) < len(exact)}


def visible_passages(repo, parts: dict) -> dict:
    """Per unit, the visible passages (with a vector) in it."""
    n = {}
    for unit, part in parts.items():
        docs = list(part)
        with repo._read() as conn:
            n[unit] = int(conn.execute(sql.SQL("SELECT count(*) FROM {} WHERE (doc_id, version) IN (SELECT * FROM unnest(%s::text[], %s::int[])) "
                                               "AND embedding IS NOT NULL").format(repo._x(unit, "chunks")), (docs, [part[d] for d in docs])).fetchone()[0])
    return n


def unit_rows(facts: list, exact: dict, unit_passages: dict, visible: dict) -> list:
    """Per unit of one pair and mode: the unit's name, its passages, the visible passages in it and their share, the plan's facts
    (index, costs), the rows the approximate statement returned, and how many of the unit's own exact top K it returned (ties at the
    unit's K-th score count, as for the pair). Drops the rows themselves from the facts."""
    out = []
    for f in facts:
        u = f["unit"]
        got = f.pop("rows")
        c = compare(exact[u], got)
        out.append({"unit": u, "passages": unit_passages.get(u), "visible_passages": visible[u],
                    "visible_share": (visible[u] / unit_passages[u]) if unit_passages.get(u) else None,
                    "index": f["index"], "chosen": f["chosen"], "alternative": f["alternative"], "alternative_is": f["alternative_is"],
                    "exact_rows": c["exact_returned"], "rows": c["returned"], "correct": c["correct"], "recall": c["recall"]})
    return out


# ── one run ────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def run(dsn: str, ns: str, files: str, pairs_file: str, start: int, end: int, modes: list[str], repetitions: int, out: str,
        api_check: int = 0, size: str = "", exact_from: str | None = None) -> dict:
    from docflow.document_service.retrieve import HYBRID_DEPTH, PartitionedIndex, fuse
    from docflow.document_service.service import DocumentService

    loaded = collection.load(dsn, ns, files)
    world, repo = loaded.world, loaded.repo
    index = PartitionedIndex(repo)
    service = DocumentService(world, PartitionedIndex(repo))
    listed = json.loads(Path(pairs_file).read_text())
    chosen = (listed["pairs"] if isinstance(listed, dict) else listed)[start:end]
    todo, skipped, qs, vecs = run_mod.requests_of(chosen, world)
    conn = store.connect(dsn)
    unit_passages = {u: int(conn.execute(f"SELECT count(*) FROM {store.q(s)}.chunks WHERE embedding IS NOT NULL").fetchone()[0])
                     for u, s in store.unit_schemas(conn, ns).items()}
    total = sum(unit_passages.values())
    indexed = {u: bool(conn.execute("SELECT to_regclass(%s)", (f"{s}.{INDEX}",)).fetchone()[0]) for u, s in store.unit_schemas(conn, ns).items()}
    if "E" in modes and any(indexed.values()):
        raise RuntimeError("mode E is made before the HNSW index exists (with the index present the engine's exact statement can be served by it); "
                           "run --modes E first, build the index, then the other modes with --exact-from")
    if exact_from is None and any(m != "E" for m in modes) and "E" not in modes:
        raise RuntimeError("the approximate modes need the exact rows: --exact-from the rows file of the --modes E run")
    saved = None
    if exact_from:
        saved = {x["pair"]: x for x in (json.loads(t) for t in Path(exact_from).read_text().splitlines() if t.strip())
                 if x.get("kind") == "pair_mode" and x.get("mode") == "E"}
    head = {"study": "filter with an approximate vector index", "description": __doc__.split("\n\n")[0], "modes": {m: MODES[m] for m in modes},
            "settings": {m: SETTINGS.get(m, {}) for m in modes}, "k": K, "hybrid_depth": HYBRID_DEPTH, "pairs_file": pairs_file,
            "pairs_file_sha256": pairs_mod.sha256_of(Path(pairs_file)), "block": [start, end], "repetitions": repetitions,
            "passages_total": total, "unit_passages": unit_passages, "units_with_index": sum(indexed.values()), "units": len(indexed), "documents": len(world.documents),
            "started": record.now(), "provenance": record.provenance(), "skipped": skipped, "api_check_pairs": min(api_check, len(todo)),
            "load_average_before": os.getloadavg(),
            "timing": "per pair, every mode's statement once untimed, then the timed passes with the order of the modes rotated each pass; "
                      "times are of this machine and this run only",
            "not_through_the_api": "the ranking statement of modes A and B runs on the database directly; the visible set, the split by "
                                   "unit, the exact rankings, the merge and the fusion are the engine's own code"}
    head["settings_in_force"] = {m: settings_in_force(conn, SETTINGS.get(m, {})) for m in modes}
    head["size"], head["namespace"], head["part"] = size, ns, "main"
    recpath = Path(out).with_name(Path(out).name + ".records.jsonl")
    rowspath = Path(out).with_name(Path(out).name + ".rows.jsonl")
    recpath.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    enf = service.enforcement
    with recpath.open("w") as rec, rowspath.open("w") as rowsf:
        rec.write(json.dumps({"kind": "header", **head}, default=str) + "\n")
        rowsf.write(json.dumps({"kind": "header", **{k: head[k] for k in ("part", "size", "namespace", "pairs_file", "pairs_file_sha256", "block",
                                                                          "k", "hybrid_depth", "repetitions", "modes", "settings_in_force", "provenance", "started")}},
                               default=str) + "\n")
        position = {id(x): start + j for j, x in enumerate(chosen)}  # a pair is numbered by its place in the pairs file
        for i, p in enumerate(todo):
            asker, vec, query = p["asker"], vecs[p["question"]], qs[p["question"]]["text"]
            visible = world.visible(asker, for_search=True)
            parts = index._by_unit(visible)
            place = {doc: j for j, doc in enumerate(visible)}
            row = {"index": i, "question": p["question"], "asker": asker, "third": p.get("third"), "workflow": p.get("workflow"),
                   "visible_documents": len(visible), "units_searched": len(parts)}
            vis_unit = visible_passages(repo, parts)
            row["visible_passages"] = sum(vis_unit.values())
            row["visible_share"] = row["visible_passages"] / total if total else None
            unit_of = {doc: u for u, part in parts.items() for doc in part}
            # answers: the exact ones by the engine's own code (made before the HNSW index exists, or read from that run); the
            # approximate ones with their plans (EXPLAIN, untimed)
            el = saved.get(position[id(p)]) if saved is not None else None
            if saved is not None and el is None:
                raise RuntimeError(f"pair {position[id(p)]}: no exact line in {exact_from}")
            if el is not None:
                if (el["question"], el["asker"]) != (p["question"], asker):
                    raise RuntimeError(f"pair {position[id(p)]}: the exact line is of another question or asker")
                exact_v, keyword = _scored(el["semantic"]["top10"]), _scored(el["keyword50"])
                exact_h = _scored(el["hybrid"]["top10"])
            else:
                exact_v = index.similar(vec, visible, K)
                keyword = index.search(query, visible, HYBRID_DEPTH)
                exact_h = fuse(keyword, index.similar(vec, visible, HYBRID_DEPTH), limit=K)
            # each unit's own exact top K (the unit-level reference), its plans checked to hold no HNSW scan
            exact_u51, hnsw_u = exact_units(repo, parts, vec, HYBRID_DEPTH + 1)
            exact_u = {u: xs[:K] for u, xs in exact_u51.items()}
            row["E"] = {"vector_returned": len(exact_v), "hybrid_returned": len(exact_h), "top_units": [unit_of[p.doc] for _, p in exact_v],
                        "unit_exact_plans_with_hnsw": sum(hnsw_u.values())}
            # exact semantic list of depth 50 (one more row to see a tie at the cut) and the engine's own hybrid, uncut
            exact51 = _scored(el["semantic"]["rows50"]) if el is not None else index.similar(vec, visible, HYBRID_DEPTH + 1)
            # the exact rows are exact: the engine's statement plans scan no HNSW index, and its lists equal the per-unit lists of a
            # statement no index can serve (ordering + 0), merged by the engine's rule (ties at the cut aside), at depth 10 and 51
            row["E"]["engine_plans_with_hnsw"] = engine_plans_with_hnsw(repo, parts, vec, K) + engine_plans_with_hnsw(repo, parts, vec, HYBRID_DEPTH)
            depth = len(exact51)
            row["E"]["exact_proven"] = (same_ties_aside(exact_v, merge(exact_u.values(), place, K))
                                        and same_ties_aside(exact51, merge(exact_u51.values(), place, depth)))
            if el is not None:
                # the exact rows were made before the index existed; here it is only recorded whether the engine's statement would now be
                # served by the index (an exact search turned approximate by the index)
                row["E"]["engine_plans_with_hnsw_when_index_present"] = row["E"].pop("engine_plans_with_hnsw")
            if row["E"].get("engine_plans_with_hnsw") or row["E"]["unit_exact_plans_with_hnsw"] or not row["E"]["exact_proven"]:
                raise RuntimeError(f"pair {i}: the exact rows are not proven exact ({row['E']})")
            if el is not None:
                exact_hfull = exact_h
                row["E"]["api_equal"], row["E"]["api_equal_hybrid"] = el["api_equal"]["semantic"], el["api_equal"]["hybrid"]
            else:
                exact_hfull = hybrid_rows(enf, index, asker, query, vec)
                if [key(p) for _, p in exact_hfull[:K]] != [key(p) for _, p in exact_h]:
                    raise RuntimeError(f"pair {i}: the engine's hybrid differs from fuse over its own lists")
                # the API's own searches (DocumentService.similar / .hybrid, what the routes call), limit K: row for row, every pair
                api_s = [(h.doc, h.version, h.passage.seq, h.score) for h in service.similar(asker, vec, K)]
                api_h = [(h.doc, h.version, h.passage.seq, h.score) for h in service.hybrid(asker, query, vec, K)]
                row["E"]["api_equal"] = api_s == [(*key(p), s) for s, p in exact_v]
                row["E"]["api_equal_hybrid"] = api_h == [(*key(p), s) for s, p in exact_hfull[:K]]
            if i < api_check:
                # the per-unit exact lists merged by the engine's rule give the engine's exact top K (ties at the K-th score aside)
                um = merge(exact_u.values(), place, K)
                row["E"]["unit_exact_merge_same_list"] = [key(p) for _, p in um] == [key(p) for _, p in exact_v]
                row["E"]["unit_exact_merge_correct"] = compare(exact_v, um)["correct"]
            base = {"kind": "pair_mode", "part": "main", "size": size, "namespace": ns, "pair": position[id(p)], "question": p["question"],
                    "asker": asker, "target": p.get("target"), "third": p.get("third"), "workflow": p.get("workflow"),
                    "visible_share": row["visible_share"]}
            lines = {"E": {**base, "mode": "E", "setting": head["settings_in_force"].get("E", {}),
                           "semantic": {"top10": rows_of(exact_v), "rows50": rows_of(exact51[:HYBRID_DEPTH]), "length10": len(exact_v),
                                        "length50": min(len(exact51), HYBRID_DEPTH), "tie_at_cut10": tie_at_cut(exact51, K),
                                        "tie_at_cut50": tie_at_cut(exact51, HYBRID_DEPTH), "per_unit": []},
                           "hybrid": {"top10": rows_of(exact_hfull[:K]), "length10": len(exact_hfull[:K]), "tie_at_cut10": tie_at_cut(exact_hfull, K)},
                           "keyword50": rows_of(keyword), "top_units": [unit_of[p.doc] for _, p in exact_v],
                           "exact_share": {"semantic": compare(exact_v, exact_v), "hybrid": compare(exact_hfull[:K], exact_hfull[:K], ties=False)},
                           "plan": {"units": len(parts), "units_index_used": 0, "shapes": [], "max_scan_tuples_reached_inferred": 0},
                           "api_equal": {"semantic": row["E"]["api_equal"], "hybrid": row["E"]["api_equal_hybrid"]}}}
            if not (row["E"]["api_equal"] and row["E"]["api_equal_hybrid"]):
                rowsf.write(json.dumps(lines["E"], default=str) + "\n")
                rowsf.flush()
                raise RuntimeError(f"pair {i} ({p['question']}, {asker}): mode E differs from the API's own search "
                                   f"(semantic equal {row['E']['api_equal']}, hybrid equal {row['E']['api_equal_hybrid']})")
            cap = {m: int(head["settings_in_force"][m]["hnsw.max_scan_tuples"]) for m in modes if m != "E"}
            for m in modes:
                if m == "E":
                    continue
                info10, info50 = {}, {}
                got, facts, _ = approximate(repo, parts, vec, K, m, place, info=info10)
                deep, light, _ = approximate(repo, parts, vec, HYBRID_DEPTH, m, place, explain="light", info=info50)
                hfull = hybrid_rows(enf, ListCorpus(_Fixed(keyword), deep), asker, query, vec)
                used = [f["index"] for f in facts]
                found = {key(p) for _, p in got}
                per_unit = []
                for f, g in zip(facts, light):
                    u = f["unit"]
                    r10, r50 = info10["unit_rows"][u], info50["unit_rows"][u]
                    per_unit.append({"unit": u, "visible_passages": vis_unit[u], "unit_passages": unit_passages.get(u), "rows10": r10, "rows50": r50,
                                     "delivered10": f.get("delivered"), "delivered50": g.get("delivered"),
                                     "short10": r10 < min(K, vis_unit[u]), "short50": r50 < min(HYBRID_DEPTH, vis_unit[u]),
                                     "index_used": f["index"]})
                reached = sum(1 for x in per_unit if m in ITERATIVE and (
                    max(x["delivered10"] or 0, x["delivered50"] or 0) >= cap[m]
                    or ((x["short10"] or x["short50"]) and (x["unit_passages"] or 0) > cap[m])))
                lines[m] = {**base, "mode": m, "setting": head["settings_in_force"][m],
                            "semantic": {"top10": rows_of(got), "rows50": rows_of(deep), "length10": len(got), "length50": len(deep),
                                         "tie_at_cut10": info10["tie_at_cut"], "tie_at_cut50": info50["tie_at_cut"], "per_unit": per_unit},
                            "hybrid": {"top10": rows_of(hfull[:K]), "length10": len(hfull[:K]), "tie_at_cut10": tie_at_cut(hfull, K)},
                            "exact_share": {"semantic": compare(exact_v, got), "hybrid": compare(exact_hfull[:K], hfull[:K], ties=False)},
                            "plan": {"units": len(used), "units_index_used": sum(used), "shapes": sorted({f["shape"] for f in facts}),
                                     "max_scan_tuples_reached_inferred": reached},
                            "top_units": [unit_of[p.doc] for _, p in got], "exact_found": [key(p) in found for _, p in exact_v]}
                row[m] = {"vector": compare(exact_v, got), "hybrid": compare(exact_h, hfull[:K], ties=False),
                          "top_units": [unit_of[p.doc] for _, p in got],
                          "exact_found": [key(p) in found for _, p in exact_v],
                          "per_unit": unit_rows(facts, exact_u, unit_passages, vis_unit),
                          "units_index_used": sum(used), "units": len(used), "index_used_in_every_unit": all(used) if used else None,
                          "units_filter_after_index": sum(f["filter_after_index"] for f in facts),
                          "visible_rows_estimated": [f["visible_rows_estimated"] for f in facts],
                          "visible_rows_actual": [f["visible_rows_actual"] for f in facts],
                          "shapes": sorted({f["shape"] for f in facts})}
                if m in ("AF", "BF"):
                    row[m]["candidates"] = {k: sum(f["candidates"][k] for f in facts) for k in ("visible", "other_version_of_visible", "not_visible")}
            # times: every mode's semantic and hybrid search once untimed (warm-up), then `repetitions` timed passes, the order of the
            # modes rotated each pass. Hybrid: the engine's keyword search, the mode's semantic list of depth 50 and the engine's fusion.
            sem = {m: (lambda: index.similar(vec, visible, K)) if m == "E" else (lambda m=m: approximate(repo, parts, vec, K, m, place, explain=False))
                   for m in modes}
            hyb = {m: (lambda: hybrid_rows(enf, index, asker, query, vec)) if m == "E" else
                   (lambda m=m: hybrid_rows(enf, ListCorpus(index, approximate(repo, parts, vec, HYBRID_DEPTH, m, place, explain=False)[0]), asker, query, vec))
                   for m in modes}
            for kind, timers in (("semantic", sem), ("hybrid", hyb)):
                for m in modes:
                    timers[m]()
                times = {m: [] for m in modes}
                for r in range(repetitions):
                    for m in modes[r % len(modes):] + modes[:r % len(modes)]:
                        t = time.perf_counter()
                        timers[m]()
                        times[m].append(time.perf_counter() - t)
                for m in modes:
                    row[m]["vector_seconds" if kind == "semantic" else "hybrid_seconds"] = times[m]
                    lines[m].setdefault("times_ms", {})[kind] = [round(1000 * x, 3) for x in times[m]]
            rows.append(row)
            rec.write(json.dumps({"kind": "pair", "row": row}, default=str) + "\n")
            rec.flush()
            for m in modes:
                rowsf.write(json.dumps(lines[m], default=str) + "\n")
            rowsf.flush()
            if i % 10 == 0:
                print(f"HEARTBEAT {record.now()} pair {i + 1}/{len(todo)}", file=sys.stderr, flush=True)
    api = [r["E"]["api_equal"] for r in rows if "api_equal" in r["E"]]
    failures = [{"what": "the exact top 10 differs from the API's own search", "question": r["question"], "asker": r["asker"]}
                for r in rows if r["E"].get("api_equal") is False]
    failures += [{"what": "a unit's exact reference plan scanned the HNSW index", "question": r["question"], "asker": r["asker"]}
                 for r in rows if r["E"].get("unit_exact_plans_with_hnsw")]
    failures += [{"what": "the per-unit exact lists merged by the engine's rule miss passages of the engine's exact top 10 (beyond ties)",
                  "question": r["question"], "asker": r["asker"]}
                 for r in rows if "unit_exact_merge_correct" in r["E"] and r["E"]["unit_exact_merge_correct"] < min(K, r["E"]["vector_returned"])]
    unit_merge = [r["E"]["unit_exact_merge_same_list"] for r in rows if "unit_exact_merge_same_list" in r["E"]]
    res = {**head, "finished": record.now(), "load_average_after": os.getloadavg(), "per_pair": rows, "summary": summarise(rows, modes),
           "api_check": {"pairs": len(api), "equal": sum(api)},
           "unit_reference_check": {"pairs": len(unit_merge), "same_list": sum(unit_merge),
                                    "same_passages_ties_aside": sum(1 for r in rows if "unit_exact_merge_correct" in r["E"]
                                                                    and r["E"]["unit_exact_merge_correct"] >= min(K, r["E"]["vector_returned"]))},
           "failures": failures}
    return res


def _med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 6) if xs else None


def summarise(rows: list[dict], modes: list[str]) -> dict:
    """Per asker group (third) and for all pairs: the visible share, and per mode: mean recall of vector and hybrid search, the share
    of searches that returned fewer than the exact search, the share whose plans used the index in every unit, and the median time."""
    groups = {"all": rows, **{f"third {t}": [r for r in rows if r["third"] == t] for t in sorted({r["third"] for r in rows if r["third"] is not None})}}
    out = {}
    for g, rs in groups.items():
        if not rs:
            continue
        shares = sorted(r["visible_share"] for r in rs if r["visible_share"] is not None)
        o = {"pairs": len(rs), "visible_share_median": _med(shares), "visible_share_min": shares[0] if shares else None,
             "visible_share_max": shares[-1] if shares else None,
             "E": {"vector_ms_median": _med([1000 * statistics.median(r["E"]["vector_seconds"]) for r in rs if r["E"].get("vector_seconds")])}}
        for m in modes:
            if m == "E":
                continue
            ms = [r[m] for r in rs]
            def dist(part):
                c = [x[part]["correct"] for x in ms]
                n = len(c)
                return {"all_10": round(sum(v >= K for v in c) / n, 4), "5_to_9": round(sum(5 <= v < K for v in c) / n, 4),
                        "1_to_4": round(sum(1 <= v < 5 for v in c) / n, 4), "0": round(sum(v == 0 for v in c) / n, 4),
                        "fewer_rows_than_exact": round(sum(x[part]["fewer_than_exact"] for x in ms) / n, 4)}
            o[m] = {"vector_distribution": dist("vector"), "hybrid_distribution": dist("hybrid"),
                    "vector_recall_mean": round(statistics.mean([x["vector"]["recall"] for x in ms if x["vector"]["recall"] is not None]), 4),
                    "vector_recall_min": min(x["vector"]["recall"] for x in ms if x["vector"]["recall"] is not None),
                    "vector_fewer_than_exact": sum(x["vector"]["fewer_than_exact"] for x in ms),
                    "hybrid_recall_mean": round(statistics.mean([x["hybrid"]["recall"] for x in ms if x["hybrid"]["recall"] is not None]), 4),
                    "hybrid_fewer_than_exact": sum(x["hybrid"]["fewer_than_exact"] for x in ms),
                    "index_used_in_every_unit": sum(bool(x["index_used_in_every_unit"]) for x in ms),
                    "unit_plans_with_index": f"{sum(x['units_index_used'] for x in ms)} of {sum(x['units'] for x in ms)}",
                    "vector_ms_median": _med([1000 * statistics.median(x["vector_seconds"]) for x in ms]),
                    "unit_plans_filter_after_index": f"{sum(x.get('units_filter_after_index', 0) for x in ms)} of {sum(x['units'] for x in ms)}",
                    "visible_rows_estimated_median": _med([v for x in ms for v in x.get("visible_rows_estimated", []) if v is not None]),
                    "visible_rows_actual_median": _med([v for x in ms for v in x.get("visible_rows_actual", []) if v is not None]),
                    "visible_rows_actual_max": max([v for x in ms for v in x.get("visible_rows_actual", []) if v is not None], default=None),
                    "plan_shapes": sorted({s for x in ms for s in x.get("shapes", [])})[:6]}
            if m.endswith("F"):
                o[m]["candidates_of_the_index"] = {k: sum(x["candidates"][k] for x in ms) for k in ("visible", "other_version_of_visible", "not_visible")}
            units = [u for x in ms for u in x.get("per_unit", [])]
            if units:
                o[m]["unit_recall_by_visible_share"] = unit_bins(units)
                o[m]["plans_by_cost"] = cost_summary(units)
            lost = {}
            for r in rs:
                for u, hit in zip(r["E"].get("top_units", []), r[m].get("exact_found", [])):
                    lost.setdefault(u, [0, 0])
                    lost[u][0] += 1
                    lost[u][1] += (not hit)
            if lost:
                o[m]["exact_top_passages_by_unit"] = {u: {"in_exact_top": a, "not_returned": b} for u, (a, b) in sorted(lost.items())}
        out[g] = o
    return out


SHARE_BINS = [(0, 0.01), (0.01, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.5), (0.5, 1.0000001)]


def unit_bins(units: list) -> list:
    """Unit-level recall (a unit's own exact top K against what the approximate statement returned in that unit) by the unit-level
    visible share (visible passages in the unit / the unit's passages); units with no visible passage are left out."""
    out = []
    for lo, hi in SHARE_BINS:
        xs = [u for u in units if u["visible_share"] is not None and lo <= u["visible_share"] < hi and u["exact_rows"]]
        out.append({"share_from": lo, "share_to": min(hi, 1.0), "unit_plans": len(xs),
                    "recall_mean": round(statistics.mean([u["recall"] for u in xs]), 4) if xs else None,
                    "all_returned": sum(u["correct"] >= min(K, u["exact_rows"]) for u in xs),
                    "fewer_rows": sum(u["rows"] < u["exact_rows"] for u in xs),
                    "plans_with_index": sum(u["index"] for u in xs)})
    return out


def cost_summary(units: list) -> dict:
    """Plans by the planner's costs: how many scan the index, and in how many the chosen plan's estimated cost is above its
    alternative's (the planner takes the cheapest plan it finds, so that would show a plan the planner did not choose by cost)."""
    return {"unit_plans": len(units), "with_index": sum(u["index"] for u in units),
            "alternative_checked_as_other_kind": sum(u["alternative"]["index"] != u["index"] for u in units),
            "chosen_cost_above_alternative": sum((u["chosen"]["total_cost"] or 0) > (u["alternative"]["total_cost"] or 0) for u in units),
            "chosen_with_disabled_nodes": sum(bool(u["chosen"]["disabled_nodes"]) for u in units)}


def _write(obj, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    os.replace(tmp, p)
    print(f"wrote {p}", file=sys.stderr)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evalkit.doccost.ann", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build", help="an HNSW index with pgvector's defaults on every unit's passages (on a copy), then ANALYZE")
    s.add_argument("--dsn", default=os.environ.get("DATABASE_URL", ""))
    s.add_argument("--namespace", required=True)
    s.add_argument("--maintenance-work-mem", default="1GB")
    s.add_argument("--rebuild", action="store_true", help="drop an existing index first and build it again with the same settings")
    s.add_argument("--out", required=True)
    s = sub.add_parser("run", help="per pair: the exact top 10 against the approximate one, per mode; records as they are made")
    s.add_argument("--dsn", default=os.environ.get("DATABASE_URL", ""))
    s.add_argument("--namespace", required=True)
    s.add_argument("--files", required=True)
    s.add_argument("--pairs", required=True)
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--end", type=int, default=120)
    s.add_argument("--modes", default="E,A,B")
    s.add_argument("--repetitions", type=int, default=3)
    s.add_argument("--api-check", type=int, default=0, help="the first N pairs: the exact top 10 is also compared with the API's own search (DocumentService.similar)")
    s.add_argument("--exact-from", help="the rows file of the --modes E run made before the index existed: its exact rows are the reference")
    s.add_argument("--size", default="", help="the size label written on every row (x1, x3, x10)")
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        _write(build(a.dsn, a.namespace, a.maintenance_work_mem, a.rebuild), a.out)
    else:
        res = run(a.dsn, a.namespace, a.files, a.pairs, a.start, a.end, a.modes.split(","), a.repetitions, a.out, a.api_check, a.size, a.exact_from)
        _write(res, a.out)


if __name__ == "__main__":
    main()
