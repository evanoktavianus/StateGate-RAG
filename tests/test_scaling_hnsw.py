"""The tables, HNSW indexes, queries and scores of the filtered-search study (eval/evalkit/scaling/hnsw.py): the merge of the
per-unit lists, recall against exact search, the generated share, the intervals, the plan checks, the pool's units, the metapage and
entry element read from the index pages, and the row and page digests. The database part needs DATABASE_URL (PostgreSQL with
pgvector, and pageinspect)."""
import os
import secrets
import struct

import numpy as np
import pytest

from docflow.stores.search_index import DIMS
from evalkit.scaling import hnsw as I


def _vectors(n=50, seed=3):
    x = np.random.default_rng(seed).standard_normal((n, DIMS)).astype(np.float32) + 0.5  # a shared mean direction, as embeddings have
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_the_per_unit_lists_are_merged_nearest_first():
    a = [(0.1, 5, "x", 1), (0.4, 7, "y", 1)]
    b = [(0.2, 3, "z", 2), (0.1, 2, "w", 1)]
    assert I.merge([a, b], limit=3) == [(0.1, 2, "w", 1), (0.1, 5, "x", 1), (0.2, 3, "z", 2)]  # ties by row
    assert I.merge([a, b])[-1] == (0.4, 7, "y", 1) and len(I.merge([a, b])) == 4
    assert I.merge([[(float(d), d, "x", 1) for d in range(20, 0, -1)]]) == [(float(d), d, "x", 1) for d in range(1, I.LIMIT + 1)]


def test_recall_is_counted_by_passage_and_within_the_exact_10th_distance():
    exact = [(0.1, 1, "a", 1), (0.2, 2, "a", 1), (0.3, 3, "b", 1), (0.4, 4, "c", 1)]
    assert I.recall(exact, exact) == 1.0
    assert I.recall([(0.1, 1, "a", 1), (0.5, 8, "a", 1), (0.3, 3, "b", 1)], exact) == 0.5  # another passage of a found document
    assert I.recall([], exact) == 0.0 and I.recall([(0.1, 1, "a", 1)], []) == 1.0
    other = [(0.1, 103, "a+1", 1), (0.25, 50, "c", 1)]
    assert I.recall_within(other, exact[:2]) == 0.5 and I.recall_within([], exact) == 0.0 and I.recall_within(other, []) == 1.0


def test_the_generated_share_counts_the_rows_of_generated_documents():
    assert I.generated_share([(0.1, 103, "a+1", 1), (0.25, 50, "c", 1)]) == 0.5
    assert I.generated_share([(0.1, 1, "a+1", 1), (0.1, 2, "b+12", 2)]) == 1.0 and I.generated_share([]) == 0.0
    assert I.generated_share([(0.1, 1, "reg-0001/text", 1)]) == 0.0


def test_the_indexes_a_plan_uses_and_the_stops_on_a_wrong_plan():
    plan = [{"Plan": {"Node Type": "Limit", "Plans": [{"Node Type": "Index Scan", "Index Name": "t_hnsw", "Plans": [
        {"Node Type": "Index Scan", "Index Name": "t_doc_id_version_idx"}]}]}}]
    assert I.indexes_used(plan) == {"t_hnsw", "t_doc_id_version_idx"}
    I.check_hnsw("w", ["t"], [I.indexes_used(plan)])
    with pytest.raises(SystemExit, match="HNSW index was not used"):
        I.check_hnsw("w", ["t", "u"], [{"t_hnsw"}, {"u_doc_id_version_idx"}])
    I.check_exact("w", {"t_doc_id_version_idx"})
    with pytest.raises(SystemExit, match="the exact query walked the HNSW index"):  # a planted exact plan on the HNSW index
        I.check_exact("w", I.indexes_used(plan))


def test_the_mean_recall_interval_resamples_questions():
    xs, groups = [1.0, 1.0, 0.5, 0.5, 1.0, 0.0], ["a", "a", "b", "b", "c", "d"]
    lo, hi = I.mean_ci(xs, groups)
    assert lo <= sum(xs) / len(xs) <= hi and I.mean_ci([1.0] * 4, list("abcd")) == [1.0, 1.0]
    xs = [0.1, 0.9, 0.4, 1.0, 0.7, 0.2, 0.55, 0.8, 0.35, 0.65, 0.05, 0.95]
    groups = ["q1", "q1", "q2", "q3", "q3", "q4", "q5", "q5", "q6", "q7", "q8", "q8"]
    assert I.mean_ci(xs, groups) == [0.4167, 0.6792]  # pinned: BOOTSTRAP question resamples, seed 1


def test_the_recall_by_readable_share_and_its_difference_are_pinned():
    d = I.by_share([1.0, 1.0, 0.5, 0.8], [0.05, 0.2, 0.04, 0.3], ["q1", "q2", "q3", "q4"])
    assert d == {"median_share": 0.125, "ties_at_median": 0, "at_or_below": {"mean": 0.75, "pairs": 2, "questions": 2},
                 "above": {"mean": 0.9, "pairs": 2, "questions": 2}, "difference": -0.15, "difference_ci95": [-0.5, 0.2], "redraws": 284}
    assert I.describe_share_difference(d) == "no difference shown (the interval covers 0)"
    d = I.by_share([0.4, 1.0, 0.5, 1.0, 0.6, 1.0], [0.05, 0.2, 0.04, 0.3, 0.03, 0.25], ["q1", "q1", "q2", "q2", "q3", "q4"])
    assert d["difference"] == -0.5 and d["difference_ci95"] == [-0.6, -0.4]
    assert I.describe_share_difference(d) == "recall is lower at or below the median share (the interval excludes 0)"
    assert I.describe_share_difference({**d, "difference_ci95": [0.1, 0.3]}).startswith("recall is higher")
    none = I.by_share([1.0, 1.0], [0.1, 0.1], ["a", "b"])
    assert none["above"] is None and none["difference"] is None and I.describe_share_difference(none) == "no difference: a side has no pair"


def test_a_pool_without_units_and_a_pool_unit_the_worlds_lack_stop_the_run():
    class NoUnits:
        pass

    class Pool:
        def units(self):
            return {"g1": "U1", "g2": "U9"}
    with pytest.raises(SystemExit, match="the pool gives no units"):
        I.pool_unit_ids(NoUnits())
    assert I.pool_unit_ids(Pool()) == {"U1", "U9"}
    I.check_units({"U1"}, {"U1", "U2"})
    with pytest.raises(SystemExit, match=r"units the worlds do not have: \['U9'\]"):
        I.check_units(I.pool_unit_ids(Pool()), {"U1", "U2"})


def test_a_row_digest_hashes_each_row_with_pgvector_s_binary_vector():
    v = np.array([1.0, -2.5, 0.0], dtype=np.float32)
    assert I.row_bytes(3, "d+1", 2, v) == b"3|d+1|2|" + struct.pack(">hh", 3, 0) + struct.pack(">fff", 1.0, -2.5, 0.0)
    rows = [(1, "a", 1, v), (0, "b", 2, v * 2)]
    n, d = I.rows_digest(rows)
    assert n == 2 and (n, d) == I.rows_digest(list(reversed(rows)))  # in row_no order, whatever order given
    assert I.rows_digest([(1, "a", 1, v), (0, "b", 2, v * 3)])[1] != d  # one changed value changes it
    assert I.rows_digest([(1, "a", 1, v)])[1] != d  # a dropped row changes it


def _page(items: list[bytes]) -> bytes:
    page = bytearray(8192)
    end = 8192
    for i, t in enumerate(items):
        end -= len(t) + (-len(t) % 8)
        page[end:end + len(t)] = t
        struct.pack_into("<I", page, I.PAGE_HEADER + 4 * i, end | (I.LP_NORMAL << 15) | (len(t) << 17))
    struct.pack_into("<H", page, 12, I.PAGE_HEADER + 4 * len(items))
    return bytes(page)


def _element(level=1, block=70000, offset=5, typ=1, deleted=0):
    head = struct.pack("<BBBB", typ, level, deleted, 0) + struct.pack("<HHH", block >> 16, block & 0xFFFF, offset)
    return head + bytes(6 * 9 + 6 + 2 + 8)


def test_the_metapage_and_an_element_s_heap_tid_are_read_as_pgvector_lays_them_out():
    meta = bytearray(8192)
    struct.pack_into("<IIIHHIHhI", meta, 24, I.HNSW_MAGIC, 1, DIMS, 16, 64, 12, 3, 2, 40)
    m = I.hnsw_meta(bytes(meta))
    assert (m["magic"], m["version"], m["dimensions"], m["m"], m["ef_construction"]) == (I.HNSW_MAGIC, 1, DIMS, 16, 64)
    assert (m["entry_block"], m["entry_offset"], m["entry_level"], m["insert_page"]) == (12, 3, 2, 40)
    page = _page([_element(level=0), _element(level=0, block=4), _element(level=2, block=70000, offset=5)])
    head, tid, why = I.element_heaptid(page, 3)
    assert why is None and tid == (70000, 5) and head == {"type": 1, "level": 2, "deleted": 0, "version": 0}
    assert I.element_heaptid(page, 2)[1] == (4, 5)
    assert "not a line pointer" in I.element_heaptid(page, 4)[2] and "not a line pointer" in I.element_heaptid(page, 0)[2]
    assert "not an element tuple" in I.element_heaptid(_page([_element(typ=2)]), 1)[2]
    assert "not valid" in I.element_heaptid(_page([_element(offset=0)]), 1)[2]


needs_db = pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="needs DATABASE_URL (PostgreSQL with pgvector)")


@needs_db
def test_the_filtered_queries_return_only_readable_rows_and_exact_is_the_brute_force_top_10():
    from evalkit.scaling.common import connect
    from evalkit.scaling.strong_filter import leaks
    conn = connect(prepare=False)
    name = "scaling_hn_test_" + secrets.token_hex(4)
    x = _vectors(300, seed=5)
    docs = [(f"d{j // 3}", 1 + j % 3) for j in range(300)]
    rows = [(j, d, v, x[j]) for j, (d, v) in enumerate(docs)]
    readable = {f"d{i}": 1 + i % 3 for i in range(0, 100, 2)}
    try:
        I._table(conn, name)
        I._load(conn, name, rows)
        assert I._build(conn, name) >= 0
        q = _vectors(1, seed=11)[0]
        dist = 1 - x @ q
        allowed = [j for j, (d, v) in enumerate(docs) if readable.get(d) == v]
        want = sorted(allowed, key=lambda j: dist[j])[:I.LIMIT]
        I._session(conn, I.EXACT_SETTINGS)
        # with the HNSW index present, the exact plans walk no HNSW index
        I.check_exact("test", I._plan(conn, name, q, readable, False))
        I.check_exact("test", I._plan(conn, name, q, readable, False, 50))
        I.check_exact("test", I._plan_all(conn, name, q))
        got = I._nearest(conn, name, q, readable)
        assert [r[1] for r in got] == want and leaks(got, readable) == []
        assert np.allclose([r[0] for r in got], [dist[j] for j in want], atol=1e-5)
        assert [r[1] for r in I._nearest_all(conn, name, q)] == sorted(range(300), key=lambda j: dist[j])[:I.LIMIT]
        I._session(conn, I.HNSW_SETTINGS)
        assert f"{name}_hnsw" in I._plan_all(conn, name, q)
        approx = I._nearest(conn, name, q, readable, True)
        assert approx and leaks(approx, readable) == [] and len(approx) <= I.LIMIT
        for r in (readable, dict(list(readable.items())[:3])):
            I.check_hnsw("test", [name], [I._plan(conn, name, q, r, True)])
        assert I.hnsw_session(conn, 200) == 200
        conn.execute("RESET ALL")
    finally:
        conn.execute(f"DROP TABLE IF EXISTS {name}")
        conn.close()


@needs_db
def test_the_unit_indexes_built_at_once_are_walked():
    from evalkit.scaling.common import connect
    conn = connect(prepare=False)
    names = ["scaling_hn_test_u_" + secrets.token_hex(3) for _ in range(3)]
    x = _vectors(200, seed=7)
    readable = {f"d{i}": 1 for i in range(0, 200, 3)}
    try:
        for n in names:
            I._table(conn, n)
            I._load(conn, n, [(j, f"d{j}", 1, x[j]) for j in range(200)])
        wall, each = I._build_units(names)
        assert set(each) == set(names) and wall >= 0
        fp = I.fingerprint(conn, names)
        assert set(fp) == set(names) and all(v > 0 for v in fp.values())
        I._session(conn, I.HNSW_SETTINGS)
        q = _vectors(1, seed=13)[0]
        for n in names:
            I.check_hnsw("test", [n], [I._plan(conn, n, q, readable, True)])
        conn.execute("RESET ALL")
    finally:
        for n in names:
            conn.execute(f"DROP TABLE IF EXISTS {n}")
        conn.close()


@needs_db
def test_the_table_digest_in_postgresql_is_the_rows_digest_and_catches_a_changed_row():
    from evalkit.scaling.common import connect
    conn = connect(prepare=False)
    name = "scaling_hn_test_d_" + secrets.token_hex(3)
    x = _vectors(120, seed=19)
    rows = [(j, f"d{j // 2}" + ("+1" if j % 7 == 0 else ""), 1 + j % 2, x[j]) for j in range(120)]
    try:
        I._table(conn, name)
        I._load(conn, name, rows)
        assert I.table_digest(conn, name) == I.rows_digest(rows)
        conn.execute(f"UPDATE {name} SET version = version + 1 WHERE row_no = 5")  # a planted change of one row
        assert I.table_digest(conn, name) != I.rows_digest(rows)
        conn.execute(f"DELETE FROM {name} WHERE row_no = 7")
        assert I.table_digest(conn, name)[0] == 119
    finally:
        conn.execute(f"DROP TABLE IF EXISTS {name}")
        conn.close()


@needs_db
def test_the_index_digest_is_stable_and_names_the_graph():
    from evalkit.scaling.common import connect
    conn = connect(prepare=False)
    name = "scaling_hn_test_i_" + secrets.token_hex(3)
    x = _vectors(400, seed=23)
    try:
        I._table(conn, name)
        I._load(conn, name, [(j, f"d{j}", 1, x[j]) for j in range(400)])
        I._build(conn, name)
        a = I.index_digest(conn, name)
        assert a["blocks"] > 1 and len(a["sha256"]) == 64
        I._session(conn, I.HNSW_SETTINGS)
        I._nearest(conn, name, x[0], {f"d{j}": 1 for j in range(0, 400, 5)}, True)  # searching changes no page
        conn.execute("RESET ALL")
        assert I.index_digest(conn, name) == a
        conn.execute(f"INSERT INTO {name} VALUES (400, 'extra', 1, %s)", (x[1] * 0.5 + x[2] * 0.5,))  # a planted change of the graph
        assert I.index_digest(conn, name) != a
    finally:
        conn.execute(f"DROP TABLE IF EXISTS {name}")
        conn.close()


@needs_db
def test_the_entry_element_of_a_built_index_is_a_row_of_its_table():
    from evalkit.scaling.common import connect
    conn = connect(prepare=False)
    name = "scaling_hn_test_e_" + secrets.token_hex(3)
    x = _vectors(400, seed=17)
    docs = [f"d{j}" if j < 200 else f"d{j - 200}+1" for j in range(400)]
    try:
        I._table(conn, name)
        I._load(conn, name, [(j, d, 1, x[j]) for j, d in enumerate(docs)])
        I._build(conn, name)
        e = I.entry_element(conn, name)
        assert e["measured"] is True and e["why"] is None, e
        assert (e["m"], e["ef_construction"]) == (16, 64)  # pgvector's defaults, read back from the metapage
        meta = I.hnsw_meta(bytes(conn.execute("SELECT get_raw_page(%s, 0)", (f"{name}_hnsw",)).fetchone()[0]))
        assert (e["entry_block"], e["entry_offset"], e["entry_level"]) == (meta["entry_block"], meta["entry_offset"], meta["entry_level"])
        assert e["entry_doc"] in docs and e["entry_is_generated"] == ("+" in e["entry_doc"])
        page = bytes(conn.execute("SELECT get_raw_page(%s, %s::bigint)", (f"{name}_hnsw", e["entry_block"])).fetchone()[0])
        _, tid, _ = I.element_heaptid(page, e["entry_offset"])
        row = conn.execute(f"SELECT doc_id, embedding FROM {name} WHERE ctid = %s::tid", (f"({tid[0]},{tid[1]})",)).fetchone()
        assert row[0] == e["entry_doc"]
        word = struct.unpack_from("<I", page, I.PAGE_HEADER + 4 * (e["entry_offset"] - 1))[0]
        start = (word & 0x7FFF) + 4 + 6 * 11 + 2
        dim = struct.unpack_from("<H", page, start + 4)[0]
        stored = np.frombuffer(page, dtype="<f4", count=dim, offset=start + 8)
        want = row[1].to_numpy() if hasattr(row[1], "to_numpy") else row[1]
        assert dim == DIMS and np.allclose(stored, np.asarray(want, dtype=np.float32))
        conn.execute(f"DROP INDEX {name}_hnsw")
        e = I.entry_element(conn, name)
        assert e["measured"] is False and e["why"] and all(e[k] is None for k in I.ENTRY_KEYS)
    finally:
        conn.execute(f"DROP TABLE IF EXISTS {name}")
        conn.close()
