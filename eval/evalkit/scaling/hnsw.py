"""The tables, HNSW indexes, queries and scores of the filtered-search study (evalkit.scaling.strong_filter).

A table holds one row per passage: (row_no, doc_id, version, embedding). The exact arm filters by the readable (document, version)
list with no index; an HNSW arm writes the same filter as one expression per row, which no (doc_id, version) index can serve, so the
planner must walk the HNSW index (the filtering the paper discusses). Every approximate query's plan is read (EXPLAIN) and must walk
the HNSW index of each table it searches; every exact query's plan must walk none. Each HNSW search runs at an hnsw.ef_search of
EF_SEARCH, read back from the session.

A built index is described by its metapage (pageinspect: m, ef_construction, the entry element and the table row it points at) and
by the sha256 of its pages; a table by the sha256 of its rows. Both digests are computed inside PostgreSQL, so a database restored
from a copy of the data directory can be checked against the one that was built: the same rows, and the same graph page for page.
"""
from __future__ import annotations

import hashlib
import random
import statistics
import struct
import sys
import time

import numpy as np

from docflow.stores.search_index import DIMS

from evalkit.scaling.common import BOOTSTRAP, connect, resample

LIMIT = 10
EXACT_SETTINGS = ("SET enable_indexscan = off", "SET enable_bitmapscan = on")
HNSW_SETTINGS = ("SET enable_seqscan = off", "SET enable_bitmapscan = off", "SET hnsw.iterative_scan = relaxed_order",
                 "SET hnsw.max_scan_tuples = 400000", "SET hnsw.scan_mem_multiplier = 8")  # and one hnsw.ef_search of EF_SEARCH
EF_SEARCH = (40, 200, 1000)  # every HNSW search at each: pgvector's default, the study's setting, a wide one
BUILD_MEMORY = "10GB"  # the graph of the largest size must fit, or the build slows sharply
BUILD_WORKERS = 7  # parallel maintenance workers for each shared HNSW build
UNIT_BUILD_MEMORY = "2GB"  # each unit's index is built at the same time as the others (its own connection)
UNIT_BUILD_WORKERS = 2
MARK = "+"  # a generated document's id is "<template id>+<j>" (growth.Sibling); no world document id holds it


def is_generated(doc_id: str) -> bool:
    return MARK in doc_id


# ── Scores (no database) ──

def merge(lists: list[list], limit: int = LIMIT) -> list:
    """The per-unit top lists merged by distance, nearest first: [(distance, row, doc, version)]."""
    return sorted((x for xs in lists for x in xs), key=lambda x: (x[0], x[1]))[:limit]


def recall(got: list, exact: list) -> float:
    """The share of the exact top list that this list found (by passage)."""
    want = {x[1] for x in exact}
    return len({x[1] for x in got} & want) / len(want) if want else 1.0


def recall_within(got: list, exact: list) -> float:
    """recall@10 by distance: the results at or nearer than the exact list's last distance, over the exact list's length."""
    if not exact:
        return 1.0
    edge = max(x[0] for x in exact) + 1e-9
    return min(len(exact), sum(1 for x in got if x[0] <= edge)) / len(exact)


def generated_share(got: list) -> float:
    """The share of a result list's rows (distance, row, document id, version) that are generated documents (0.0 for an empty list)."""
    return sum(1 for x in got if is_generated(x[2])) / len(got) if got else 0.0


def mean_ci(xs: list[float], groups: list) -> list[float]:
    """95% bootstrap interval of the mean (BOOTSTRAP resamples of whole questions, seed 1), as common.median_ci does for a median."""
    rng = random.Random(1)
    means = sorted(statistics.mean(resample(xs, groups, rng)) for _ in range(BOOTSTRAP))
    return [round(means[int(0.025 * BOOTSTRAP)], 4), round(means[int(0.975 * BOOTSTRAP) - 1], 4)]


def by_share(recalls: list[float], shares: list[float], groups: list) -> dict:
    """Recall@10 of the pairs at or below the median readable share against those above it: each side's mean and number of pairs,
    and the difference (at or below minus above) with a 95% interval from one bootstrap of questions (BOOTSTRAP resamples, seed 1):
    each resample draws whole questions, with all their askers, once, and both sides are taken from that same draw. A resample with no
    pair on a side is drawn again. A side with no pair at all gives no difference (None)."""
    m = statistics.median(shares)
    low = [i for i, x in enumerate(shares) if x <= m]
    high = [i for i, x in enumerate(shares) if x > m]
    side = lambda idx: ({"mean": round(statistics.mean(recalls[i] for i in idx), 4), "pairs": len(idx),
                         "questions": len({groups[i] for i in idx})} if idx else None)
    out = {"median_share": m, "ties_at_median": sum(1 for x in shares if x == m), "at_or_below": side(low), "above": side(high),
           "difference": None, "difference_ci95": None, "redraws": 0}
    if not low or not high:
        return out
    out["difference"] = round(out["at_or_below"]["mean"] - out["above"]["mean"], 4)
    by: dict = {}
    for i, g in enumerate(groups):
        by.setdefault(g, []).append(i)
    labels = sorted(by, key=str)
    rng = random.Random(1)
    diffs, redraws = [], 0
    while len(diffs) < BOOTSTRAP:
        idx = [i for g in rng.choices(labels, k=len(labels)) for i in by[g]]  # one draw of questions for both sides
        lo_r = [recalls[i] for i in idx if shares[i] <= m]
        hi_r = [recalls[i] for i in idx if shares[i] > m]
        if lo_r and hi_r:
            diffs.append(statistics.mean(lo_r) - statistics.mean(hi_r))
        else:
            redraws += 1  # the interval is conditional on both sides holding a pair: with few questions on a side it is too narrow
    out["redraws"] = redraws
    diffs.sort()
    out["difference_ci95"] = [round(diffs[int(0.025 * BOOTSTRAP)], 4), round(diffs[int(0.975 * BOOTSTRAP) - 1], 4)]
    return out


def describe_share_difference(d: dict) -> str:
    """The words a difference allows: "lower" or "higher" only when its interval excludes 0, otherwise that the interval covers 0."""
    if d.get("difference") is None:
        return "no difference: a side has no pair"
    lo, hi = d["difference_ci95"]
    if hi < 0:
        return "recall is lower at or below the median share (the interval excludes 0)"
    if lo > 0:
        return "recall is higher at or below the median share (the interval excludes 0)"
    return "no difference shown (the interval covers 0)"


# ── The pool's units ──

def pool_unit_ids(pool) -> set:
    """The units of the pool's documents, as its docs.jsonl writes them (growth.Pool.units(): pool document id -> unit). Stops the
    run if the pool gives none."""
    units = getattr(pool, "units", None)
    if units is None:
        sys.exit("the pool gives no units of its documents (growth.Pool.units()), so they cannot be checked against the world's")
    return set(units().values())


def check_units(pool_units: set, world_units: set) -> None:
    """Stops the run unless every unit of the pool's documents is a unit id of the worlds."""
    unknown = sorted(pool_units - world_units, key=repr)
    if unknown:
        sys.exit(f"the pool's documents hold units the worlds do not have: {unknown} (the worlds': {sorted(world_units)})")


# ── The database ──

def _table(conn, name: str) -> None:
    conn.execute(f"DROP TABLE IF EXISTS {name}")
    conn.execute(f"CREATE TABLE {name} (row_no bigint PRIMARY KEY, doc_id text NOT NULL, version int NOT NULL, embedding vector({DIMS}) NOT NULL)")


def _load(conn, name: str, rows) -> None:
    with conn.cursor() as cur, cur.copy(f"COPY {name} (row_no, doc_id, version, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
        cp.set_types(["int8", "text", "int4", "vector"])
        for r in rows:
            cp.write_row(r)
    conn.execute(f"CREATE INDEX ON {name} (doc_id, version)")


def _build(conn, name: str, memory: str = BUILD_MEMORY, workers: int = BUILD_WORKERS) -> float:
    t = time.time()
    conn.execute(f"DROP INDEX IF EXISTS {name}_hnsw")
    conn.execute(f"SET maintenance_work_mem = '{memory}'")
    conn.execute(f"SET max_parallel_maintenance_workers = {workers}")
    conn.execute(f"CREATE INDEX {name}_hnsw ON {name} USING hnsw (embedding vector_cosine_ops)")
    conn.execute("RESET max_parallel_maintenance_workers")
    conn.execute("RESET maintenance_work_mem")
    return time.time() - t


def _build_units(tables: list[str]) -> tuple[float, dict]:
    """Every unit's HNSW index at the same time, each on its own connection (they are separate tables): (seconds until the last is
    built, each table's own seconds)."""
    from concurrent.futures import ThreadPoolExecutor

    def one(tb):
        c = connect(prepare=False)
        try:
            return tb, _build(c, tb, UNIT_BUILD_MEMORY, UNIT_BUILD_WORKERS)
        finally:
            c.close()
    t = time.time()
    with ThreadPoolExecutor(max_workers=len(tables)) as ex:
        each = dict(ex.map(one, tables))
    return time.time() - t, each


def fingerprint(conn, tables: list[str]) -> dict:
    """Each table's HNSW index size on disk, in bytes."""
    return {tb: conn.execute("SELECT pg_relation_size(%s::regclass)", (f"{tb}_hnsw",)).fetchone()[0] for tb in tables}


def _query(name: str, vec, readable: dict, through_index: bool, limit: int = LIMIT) -> tuple[str, tuple]:
    """The nearest-passage statement among the readable versions and its arguments. The exact arm joins the list of (document,
    version); an HNSW arm writes the same filter as one expression per row, which no (doc_id, version) index can serve, so the
    planner must walk the HNSW index and check each candidate against the list."""
    head = f"SELECT embedding <=> %s::vector, row_no, doc_id, version FROM {name} WHERE "
    tail = f" ORDER BY embedding <=> %s::vector LIMIT {limit}"
    if through_index:
        return head + "(doc_id || '@' || version) = ANY(%s::text[])" + tail, (vec, [f"{d}@{v}" for d, v in readable.items()], vec)
    return head + "(doc_id, version) IN (SELECT * FROM unnest(%s::text[], %s::int[]))" + tail, (vec, list(readable), list(readable.values()), vec)


def _query_all(name: str, limit: int = LIMIT) -> str:
    """The nearest passages of the whole table, no filter."""
    return f"SELECT embedding <=> %s::vector, row_no, doc_id, version FROM {name} ORDER BY embedding <=> %s::vector LIMIT {limit}"


def _nearest_all(conn, name: str, vec, limit: int = LIMIT) -> list:
    """[(distance, row_no, doc_id, version)] of the nearest passages of the whole table, no filter."""
    return [tuple(r) for r in conn.execute(_query_all(name, limit), (vec, vec)).fetchall()]


def _plan_all(conn, name: str, vec) -> set[str]:
    return indexes_used(conn.execute("EXPLAIN (FORMAT JSON) " + _query_all(name), (vec, vec)).fetchone()[0])


def _nearest(conn, name: str, vec, readable: dict, through_index: bool = False, limit: int = LIMIT) -> list:
    """[(distance, row_no, doc_id, version)] of the nearest passages among the readable versions."""
    q, a = _query(name, vec, readable, through_index, limit)
    return [tuple(r) for r in conn.execute(q, a).fetchall()]


def indexes_used(plan) -> set[str]:
    """Every index a JSON plan (EXPLAIN (FORMAT JSON)) scans."""
    out, todo = set(), [plan]
    while todo:
        x = todo.pop()
        if isinstance(x, dict):
            if "Index Name" in x:
                out.add(x["Index Name"])
            todo += list(x.values())
        elif isinstance(x, list):
            todo += x
    return out


def _plan(conn, name: str, vec, readable: dict, through_index: bool, limit: int = LIMIT) -> set[str]:
    q, a = _query(name, vec, readable, through_index, limit)
    return indexes_used(conn.execute("EXPLAIN (FORMAT JSON) " + q, a).fetchone()[0])


def check_hnsw(where: str, tables: list[str], used: list[set]) -> None:
    """Stops the run unless the query on each table walked that table's HNSW index: an approximate arm that fell back to exact
    search would score a recall of 1.0 that measures nothing."""
    missing = [t for t, u in zip(tables, used) if f"{t}_hnsw" not in u]
    if missing:
        sys.exit(f"{where}: the HNSW index was not used on {missing} (indexes used: {[sorted(u) for u in used]})")


def check_exact(where: str, used: set) -> None:
    """Stops the run if an exact query's plan walks an HNSW index: the exact lists are the truth the approximate arms are scored
    against, so they must come from no approximate index."""
    hnsw = sorted(u for u in used if u.endswith("_hnsw"))
    if hnsw:
        sys.exit(f"{where}: the exact query walked the HNSW index {hnsw}")


def _session(conn, settings) -> None:
    conn.execute("RESET ALL")
    for s in settings:
        conn.execute(s)


def hnsw_session(conn, ef: int) -> int:
    """HNSW_SETTINGS and hnsw.ef_search = ef; returns the ef the session reports (SHOW), and stops the run unless it is ef."""
    _session(conn, HNSW_SETTINGS)
    conn.execute(f"SET hnsw.ef_search = {int(ef)}")
    issued = int(conn.execute("SHOW hnsw.ef_search").fetchone()[0])
    if issued != ef:
        sys.exit(f"hnsw.ef_search is {issued} in the session, not {ef}")
    return issued


# ── Digests of a table and of an index, computed in PostgreSQL and in Python ──

ROW_DIGEST_SQL = ("SELECT count(*), encode(sha256(coalesce(string_agg(sha256(convert_to(row_no::text || '|' || doc_id || '|' || "
                  "version::text || '|', 'UTF8') || vector_send(embedding)), ''::bytea ORDER BY row_no), ''::bytea)), 'hex') FROM {}")


def row_bytes(row_no: int, doc_id: str, version: int, vector) -> bytes:
    """One row as ROW_DIGEST_SQL hashes it: "row_no|doc_id|version|" in UTF-8, then the vector as pgvector's binary form
    (vector_send: the dimension and an unused field as 16-bit integers, then each value as a big-endian float4)."""
    v = np.asarray(vector, dtype=np.float32)
    return f"{int(row_no)}|{doc_id}|{int(version)}|".encode("utf-8") + struct.pack(">hh", len(v), 0) + v.astype(">f4").tobytes()


def rows_digest(rows) -> tuple[int, str]:
    """(count, sha256) of rows (row_no, doc_id, version, vector) as ROW_DIGEST_SQL computes them over a table holding exactly these
    rows: the sha256 of the concatenated sha256 of each row, in row_no order."""
    rows = sorted(rows, key=lambda r: int(r[0]))
    h = hashlib.sha256()
    for r in rows:
        h.update(hashlib.sha256(row_bytes(*r)).digest())
    return len(rows), h.hexdigest()


def table_digest(conn, name: str) -> tuple[int, str]:
    """(rows, sha256) of a table as ROW_DIGEST_SQL computes it."""
    n, d = conn.execute(ROW_DIGEST_SQL.format(name)).fetchone()
    return int(n), d


def index_digest(conn, name: str) -> dict:
    """The sha256 of every page of table `name`'s HNSW index, in block order (the sha256 of the concatenated sha256 of each page,
    read with pageinspect's get_raw_page), and its number of blocks. Each page is hashed from byte 10 on: its first 10 bytes are
    the page's WAL position and checksum (pd_lsn, pd_checksum), which say where and how the page was written, not what it holds; a
    page read back from disk carries the checksum written with it, the same page in memory may not. Two indexes with the same
    digest are the same graph."""
    index = f"{name}_hnsw"
    conn.execute("CREATE EXTENSION IF NOT EXISTS pageinspect")
    blocks = conn.execute("SELECT pg_relation_size(%s::regclass) / current_setting('block_size')::bigint", (index,)).fetchone()[0]
    digest = conn.execute("SELECT encode(sha256(coalesce(string_agg(sha256(substring(get_raw_page(%s, b) from 11)), ''::bytea ORDER BY b), ''::bytea)), "
                          "'hex') FROM generate_series(0::bigint, %s::bigint - 1) b", (index, blocks)).fetchone()[0]
    return {"blocks": int(blocks), "sha256": digest}


# ── The HNSW metapage and entry element of a built index (pageinspect) ──
# pgvector 0.8.x, src/hnsw.h (the same in v0.8.1 and v0.8.7):
#   #define HNSW_METAPAGE_BLKNO 0, HNSW_MAGIC_NUMBER 0xA953A953, HNSW_VERSION 1, HNSW_ELEMENT_TUPLE_TYPE 1, HNSW_HEAPTIDS 10
#   typedef struct HnswMetaPageData { uint32 magicNumber; uint32 version; uint32 dimensions; uint16 m; uint16 efConstruction;
#                                     BlockNumber entryBlkno; OffsetNumber entryOffno; int16 entryLevel; BlockNumber insertPage; }
#     read at PageGetContents(page) = MAXALIGN(SizeOfPageHeaderData) = byte 24 of block 0
#   typedef struct HnswElementTupleData { uint8 type; uint8 level; uint8 deleted; uint8 version;
#                                         ItemPointerData heaptids[HNSW_HEAPTIDS]; ItemPointerData neighbortid; uint16 unused; Vector data; }
#     ItemPointerData = BlockIdData {uint16 bi_hi; uint16 bi_lo} + OffsetNumber ip_posid (6 bytes); heaptids[0] at byte 4
# The page header (PageHeaderData) holds pd_lower at byte 12; the line pointers (ItemIdData, 32 bits: lp_off:15, lp_flags:2,
# lp_len:15) follow it from byte 24, offset numbers counted from 1. Little-endian, as on the machines the study runs on.
PAGE_HEADER = 24
HNSW_MAGIC = 0xA953A953
HNSW_PAGE_VERSION = 1
ELEMENT_TUPLE = 1
LP_NORMAL = 1
ENTRY_KEYS = ("m", "ef_construction", "entry_block", "entry_offset", "entry_level", "entry_doc", "entry_is_generated")


def hnsw_meta(page: bytes) -> dict:
    """The HNSW metapage's fields (HnswMetaPageData) from the raw bytes of block 0."""
    magic, version, dims, m, ef_c, blk, off, level, insert = struct.unpack_from("<IIIHHIHhI", page, PAGE_HEADER)
    return {"magic": magic, "version": version, "dimensions": dims, "m": m, "ef_construction": ef_c, "entry_block": blk,
            "entry_offset": off, "entry_level": level, "insert_page": insert}


def element_heaptid(page: bytes, offset: int) -> tuple[dict, tuple[int, int] | None, str | None]:
    """The element tuple at `offset` of an index page: its header (type, level, deleted, version), its first heap TID (block,
    offset), and why it cannot be read (None when it can)."""
    pd_lower = struct.unpack_from("<H", page, 12)[0]
    items = (pd_lower - PAGE_HEADER) // 4
    if not 1 <= offset <= items:
        return {}, None, f"offset {offset} is not a line pointer of the page ({items} line pointers)"
    word = struct.unpack_from("<I", page, PAGE_HEADER + 4 * (offset - 1))[0]
    lp_off, lp_flags, lp_len = word & 0x7FFF, (word >> 15) & 0x3, word >> 17
    if lp_flags != LP_NORMAL or lp_len < 10 or lp_off + lp_len > len(page):
        return {}, None, f"line pointer {offset} is not a normal tuple (flags {lp_flags}, offset {lp_off}, length {lp_len})"
    typ, level, deleted, version = struct.unpack_from("<BBBB", page, lp_off)
    bi_hi, bi_lo, posid = struct.unpack_from("<HHH", page, lp_off + 4)
    head = {"type": typ, "level": level, "deleted": deleted, "version": version}
    if typ != ELEMENT_TUPLE:
        return head, None, f"the tuple at offset {offset} is of type {typ}, not an element tuple ({ELEMENT_TUPLE})"
    if posid == 0:
        return head, None, "the element's first heap TID is not valid"
    return head, ((bi_hi << 16) | bi_lo, posid), None


def entry_element(conn, name: str) -> dict:
    """The metapage of table `name`'s HNSW index (m, ef_construction, the entry block, offset and level), then the entry element's
    first heap TID, then the table row and its document. {"measured": True, "why": None, m, ef_construction, entry_*} or, when any
    step cannot be read or does not check (magic number, version, dimensions, an element tuple at the entry level, a live row),
    {"measured": False, "why": ..., the rest None} (m and ef_construction kept once the metapage is read)."""
    def no(why: str, meta: dict | None = None) -> dict:
        out = {"measured": False, "why": why, **dict.fromkeys(ENTRY_KEYS)}
        if meta:
            out.update(m=meta["m"], ef_construction=meta["ef_construction"])
        return out
    index = f"{name}_hnsw"
    try:
        conn.execute("CREATE EXTENSION IF NOT EXISTS pageinspect")
        meta = hnsw_meta(bytes(conn.execute("SELECT get_raw_page(%s, 0)", (index,)).fetchone()[0]))
    except Exception as e:  # no pageinspect, or no right to read raw pages
        return no(f"the metapage of {index} cannot be read: {type(e).__name__}: {str(e).strip()}")
    if meta["magic"] != HNSW_MAGIC or meta["version"] != HNSW_PAGE_VERSION or meta["dimensions"] != DIMS:
        return no(f"the metapage of {index} is not that of pgvector 0.8's layout: magic {meta['magic']:#x}, version {meta['version']}, "
                  f"dimensions {meta['dimensions']}")
    blk, off, level = meta["entry_block"], meta["entry_offset"], meta["entry_level"]
    if level < 0:
        return no(f"{index} has no entry element (entry level {level})", meta)
    try:
        page = bytes(conn.execute("SELECT get_raw_page(%s, %s::bigint)", (index, blk)).fetchone()[0])
    except Exception as e:
        return no(f"block {blk} of {index} cannot be read: {type(e).__name__}: {str(e).strip()}", meta)
    head, tid, why = element_heaptid(page, off)
    if why:
        return no(f"{index} entry ({blk}, {off}): {why}", meta)
    if head["level"] != level or head["deleted"]:
        return no(f"{index} entry ({blk}, {off}): the element's level {head['level']} (deleted {head['deleted']}) is not the "
                  f"metapage's entry level {level}", meta)
    row = conn.execute(f"SELECT doc_id FROM {name} WHERE ctid = %s::tid", (f"({tid[0]},{tid[1]})",)).fetchone()
    if row is None:
        return no(f"{index} entry ({blk}, {off}): no row of {name} at heap TID {tid}", meta)
    return {"measured": True, "why": None, "m": meta["m"], "ef_construction": meta["ef_construction"], "entry_block": blk,
            "entry_offset": off, "entry_level": level, "entry_doc": row[0], "entry_is_generated": is_generated(row[0])}
