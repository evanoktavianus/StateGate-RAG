"""The approximate-index arm (evalkit.doccost.ann): its comparison of top-10 lists, its reading of plans, its summary, and on a database
(DATABASE_URL) that its exact path is the API's own search and that its approximate statement keeps to the visible list."""
import os
import uuid
from collections import namedtuple

import pytest

from evalkit.doccost import ann

P = namedtuple("P", "doc version seq row")


def ranked(*specs):
    """(similarity, passage) rows from (score, doc, seq)."""
    return [(s, P(d, 1, q, i)) for i, (s, d, q) in enumerate(specs)]


def test_compare_counts_the_exact_top_ten_and_ties_at_the_tenth():
    exact = ranked(*[(1.0 - i / 100, f"d{i}", 0) for i in range(10)])
    same = ann.compare(exact, list(exact))
    assert same["correct"] == 10 and same["recall"] == 1.0 and not same["fewer_than_exact"]
    # a different passage with the exact 10th score is a tie the engine broke by row: it counts
    tie = exact[:9] + [(exact[9][0], P("other", 1, 0, 99))]
    assert ann.compare(exact, tie)["correct"] == 10
    assert ann.compare(exact, tie, ties=False)["correct"] == 9
    # a worse passage does not count; fewer rows are counted separately
    worse = exact[:9] + [(0.1, P("far", 1, 0, 98))]
    assert ann.compare(exact, worse)["correct"] == 9
    short = ann.compare(exact, exact[:4])
    assert short["correct"] == 4 and short["recall"] == 0.4 and short["fewer_than_exact"]


def test_recall_is_over_what_the_asker_can_see_when_that_is_less_than_ten():
    exact = ranked((0.9, "a", 0), (0.8, "b", 0), (0.7, "c", 0))
    r = ann.compare(exact, exact[:2])
    assert r["recall"] == pytest.approx(2 / 3) and r["fewer_than_exact"]
    assert ann.compare([], [])["recall"] is None


def test_uses_index_reads_an_index_scan_on_the_hnsw_index_anywhere_in_the_plan():
    scan = [{"Plan": {"Node Type": "Limit", "Plans": [{"Node Type": "Index Scan", "Index Name": ann.INDEX}]}}]
    sort = [{"Plan": {"Node Type": "Limit", "Plans": [{"Node Type": "Sort", "Plans": [{"Node Type": "Hash Join", "Plans": [
        {"Node Type": "Seq Scan"}, {"Node Type": "Index Scan", "Index Name": "chunks_pkey"}]}]}]}}]
    assert ann.uses_index(scan) and not ann.uses_index(sort)


def test_summary_gives_the_distribution_per_group():
    def row(third, correct, returned=10, used=True):
        part = {"exact_returned": 10, "returned": returned, "correct": correct, "recall": correct / 10, "fewer_than_exact": returned < 10}
        return {"third": third, "visible_share": 0.1 * (third + 1), "E": {"vector_seconds": [0.01]},
                "A": {"vector": part, "hybrid": part, "vector_seconds": [0.002], "units_index_used": int(used), "units": 1,
                      "index_used_in_every_unit": used}}
    rows = [row(0, 0, returned=3, used=True), row(0, 4, returned=4), row(1, 7), row(2, 10), row(2, 10, used=False)]
    s = ann.summarise(rows, ["E", "A"])
    assert s["all"]["pairs"] == 5
    d = s["all"]["A"]["vector_distribution"]
    assert (d["all_10"], d["5_to_9"], d["1_to_4"], d["0"]) == (0.4, 0.2, 0.2, 0.2) and d["fewer_rows_than_exact"] == 0.4
    assert s["third 0"]["A"]["vector_distribution"]["0"] == 0.5 and s["third 2"]["A"]["index_used_in_every_unit"] == 1


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="needs a PostgreSQL with pgvector (DATABASE_URL)")
def test_on_a_small_collection_the_exact_path_is_the_api_search_and_the_index_keeps_to_the_visible_list(tmp_path):
    from docflow.document_service.retrieve import PartitionedIndex
    from docflow.document_service.service import DocumentService
    from evalkit.doccost import collection, store

    dsn, ns = os.environ["DATABASE_URL"], "tann" + uuid.uuid4().hex[:6]
    files = tmp_path / "files"
    collection.build_synthetic(dsn, ns, files, 60)
    conn = store.connect(dsn)
    try:
        built = ann.build(dsn, ns, maintenance_work_mem="64MB")
        assert built["passages"] > 0 and all(u["index_bytes"] > 0 for u in built["units"].values() if u["passages"])
        loaded = collection.load(dsn, ns, files)
        world, repo = loaded.world, loaded.repo
        index = PartitionedIndex(repo)
        person = sorted(world.users)[0]
        visible = world.visible(person, for_search=True)
        assert visible
        vec = [0.0] * 1536
        vec[0] = 1.0
        exact = index.similar(vec, visible, ann.K)
        hits = DocumentService(world, PartitionedIndex(repo)).similar(person, vec, ann.K)
        assert [(h.doc, h.version, h.passage.seq) for h in hits] == [ann.key(p) for _, p in exact]
        parts = index._by_unit(visible)
        place = {d: i for i, d in enumerate(visible)}
        for mode in ("A", "B"):
            got, flags, secs = ann.approximate(repo, parts, vec, ann.K, mode, place)
            assert len(got) <= ann.K and len(flags) == len(parts) and secs >= 0
            assert all((p.doc in visible and visible[p.doc] == p.version) for _, p in got)
    finally:
        store.drop_namespace(conn, ns)


def test_plan_facts_tells_a_forced_index_scan_with_the_list_after_it_from_the_filter_first_plan():
    forced = [{"Plan": {"Node Type": "Limit", "Plans": [{"Node Type": "Nested Loop", "Plans": [
        {"Node Type": "Index Scan", "Index Name": ann.INDEX},
        {"Node Type": "HashAggregate", "Plans": [{"Node Type": "Function Scan", "Alias": "unnest", "Plan Rows": 10, "Actual Rows": 215}]}]}]}}]
    natural = [{"Plan": {"Node Type": "Limit", "Plans": [{"Node Type": "Sort", "Plans": [{"Node Type": "Nested Loop", "Plans": [
        {"Node Type": "HashAggregate", "Plans": [{"Node Type": "Function Scan", "Function Name": "unnest", "Plan Rows": 10, "Actual Rows": 215}]},
        {"Node Type": "Index Scan", "Index Name": "chunks_pkey"}]}]}]}}]
    f = ann.plan_facts(forced)
    assert f["index"] and f["filter_after_index"] and (f["visible_rows_estimated"], f["visible_rows_actual"]) == (10, 215)
    n = ann.plan_facts(natural)
    assert not n["index"] and not n["filter_after_index"] and "Sort" in n["shape"]


def test_plan_cost_reads_the_top_cost_the_index_and_disabled_nodes():
    plan = [{"Plan": {"Node Type": "Limit", "Total Cost": 12.5, "Plans": [{"Node Type": "Sort", "Disabled": True, "Plans": [
        {"Node Type": "Index Scan", "Index Name": ann.INDEX}]}]}}]
    c = ann.plan_cost(plan)
    assert c["total_cost"] == 12.5 and c["index"] and c["disabled_nodes"] == 1


def test_merge_orders_by_similarity_then_place_then_row():
    a = [(0.9, P("x", 1, 0, 5)), (0.5, P("x", 1, 1, 6))]
    b = [(0.9, P("y", 1, 0, 1)), (0.7, P("y", 1, 1, 2))]
    m = ann.merge([a, b], {"y": 0, "x": 1}, 3)
    assert [p.doc for _, p in m] == ["y", "x", "y"]


def test_unit_rows_give_unit_level_recall_and_drop_the_rows():
    exact = {"U1": ranked(*[(1.0 - i / 100, f"d{i}", 0) for i in range(10)]), "U2": ranked((0.5, "e", 0))}
    cost = {"total_cost": 1.0, "index": False, "disabled_nodes": 0, "disabled_nodes_reported": None}
    facts = [{"unit": "U1", "index": True, "rows": exact["U1"][:6], "chosen": cost, "alternative": cost, "alternative_is": "x"},
             {"unit": "U2", "index": False, "rows": exact["U2"], "chosen": cost, "alternative": cost, "alternative_is": "y"}]
    out = ann.unit_rows(facts, exact, {"U1": 200, "U2": 50}, {"U1": 20, "U2": 1})
    assert [(u["unit"], u["correct"], u["recall"], u["rows"]) for u in out] == [("U1", 6, 0.6, 6), ("U2", 1, 1.0, 1)]
    assert out[0]["visible_share"] == 0.1 and all("rows" not in f for f in facts)
    bins = ann.unit_bins(out)
    assert [b["unit_plans"] for b in bins if b["unit_plans"]] == [1, 1]
    assert next(b for b in bins if b["share_from"] == 0.1)["recall_mean"] == 0.6
    assert ann.cost_summary(out)["with_index"] == 1


def test_summary_counts_where_the_lost_passages_were():
    part = {"exact_returned": 10, "returned": 10, "correct": 8, "recall": 0.8, "fewer_than_exact": False}
    r = {"third": 0, "visible_share": 0.05, "E": {"vector_seconds": [0.01], "top_units": ["U1"] * 8 + ["U2"] * 2},
         "A": {"vector": part, "hybrid": part, "vector_seconds": [0.01], "units_index_used": 1, "units": 2, "index_used_in_every_unit": False,
               "exact_found": [True] * 8 + [False] * 2}}
    s = ann.summarise([r], ["E", "A"])["all"]["A"]["exact_top_passages_by_unit"]
    assert s == {"U1": {"in_exact_top": 8, "not_returned": 0}, "U2": {"in_exact_top": 2, "not_returned": 2}}


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="needs a PostgreSQL with pgvector (DATABASE_URL)")
def test_on_a_small_collection_the_unit_reference_is_the_engines_and_a_rebuild_replaces_the_index(tmp_path):
    from docflow.document_service.retrieve import PartitionedIndex
    from evalkit.doccost import collection, store

    dsn, ns = os.environ["DATABASE_URL"], "tann" + uuid.uuid4().hex[:6]
    files = tmp_path / "files"
    collection.build_synthetic(dsn, ns, files, 60)
    conn = store.connect(dsn)
    try:
        first = ann.build(dsn, ns, maintenance_work_mem="64MB")
        e = first["equal_vector_pairs"]
        assert e["pairs"] == e["same_document_same_version"] + e["same_document_other_version"] + e["different_documents"]
        again = ann.build(dsn, ns, maintenance_work_mem="64MB", rebuild=True)
        assert again["rebuild"] and all(u["index_bytes"] > 0 for u in again["units"].values() if u["passages"])
        loaded = collection.load(dsn, ns, files)
        world, repo = loaded.world, loaded.repo
        index = PartitionedIndex(repo)
        for person in sorted(world.users)[:3]:
            visible = world.visible(person, for_search=True)
            if not visible:
                continue
            vec = [0.0] * 1536
            vec[1] = 1.0
            parts = index._by_unit(visible)
            place = {d: i for i, d in enumerate(visible)}
            lists, hnsw = ann.exact_units(repo, parts, vec, ann.K)
            assert not any(hnsw.values())
            exact = index.similar(vec, visible, ann.K)
            merged = ann.merge(lists.values(), place, ann.K)
            assert ann.compare(exact, merged)["correct"] == min(ann.K, len(exact))
            for mode in ("A", "AF"):
                got, facts, _ = ann.approximate(repo, parts, vec, ann.K, mode, place)
                assert all({"unit", "chosen", "alternative", "rows"} <= set(f) for f in facts)
                assert all(f["alternative"]["index"] != f["index"] for f in facts if mode == "A")
                units = ann.unit_rows(facts, lists, {u: 1000 for u in parts}, {u: 1 for u in parts})
                assert len(units) == len(parts) and all(0 <= (u["recall"] or 0) <= 1 for u in units)
    finally:
        store.drop_namespace(conn, ns)


def test_tie_at_cut_rows_of_and_merge_by_row():
    xs = ranked((0.9, "a", 0), (0.8, "b", 0), (0.8, "c", 0), (0.7, "d", 0))
    assert ann.tie_at_cut(xs, 2) and not ann.tie_at_cut(xs, 3) and not ann.tie_at_cut(xs, 4)
    assert ann.rows_of(xs[:1]) == [["a", 1, 0, 0.9]]
    m = ann.merge_by_row([[(0.5, P("x", 1, 0, 9))], [(0.5, P("y", 1, 0, 2)), (0.9, P("z", 1, 0, 5))]], 3)
    assert [p.doc for _, p in m] == ["z", "y", "x"]


def test_delivered_counts_rows_times_loops_of_the_hnsw_node():
    plan = [{"Plan": {"Node Type": "Limit", "Plans": [{"Node Type": "Nested Loop", "Plans": [
        {"Node Type": "Index Scan", "Index Name": ann.INDEX, "Actual Rows": 40, "Actual Loops": 1}, {"Node Type": "Function Scan"}]}]}}]
    assert ann.delivered(plan) == 40
    assert ann.delivered([{"Plan": {"Node Type": "Sort", "Plans": [{"Node Type": "Seq Scan"}]}}]) is None


def test_the_new_modes_force_the_index_and_set_ef_search():
    assert {"AF", "BF", "F100", "F200", "F400", "F1000"} == ann.FORCED and ann.ITERATIVE == {"B", "BF"}
    assert ann.SETTINGS["F1000"]["hnsw.ef_search"] == "1000"


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="needs a PostgreSQL with pgvector (DATABASE_URL)")
def test_on_a_small_collection_the_wrapper_with_the_exact_list_is_the_api_hybrid_and_modes_record_their_lists(tmp_path):
    from docflow.document_service.retrieve import HYBRID_DEPTH, PartitionedIndex
    from docflow.document_service.service import DocumentService
    from evalkit.doccost import collection, store

    dsn, ns = os.environ["DATABASE_URL"], "tann" + uuid.uuid4().hex[:6]
    files = tmp_path / "files"
    collection.build_synthetic(dsn, ns, files, 60)
    conn = store.connect(dsn)
    try:
        ann.build(dsn, ns, maintenance_work_mem="64MB")
        loaded = collection.load(dsn, ns, files)
        world, repo = loaded.world, loaded.repo
        index = PartitionedIndex(repo)
        service = DocumentService(world, PartitionedIndex(repo))
        vec = [0.0] * 1536
        vec[2] = 1.0
        query = "the"
        assert ann.settings_in_force(conn, ann.SETTINGS["F200"])["hnsw.ef_search"] == "200"
        for person in sorted(world.users)[:3]:
            visible = world.visible(person, for_search=True)
            if not visible:
                continue
            exact50 = index.similar(vec, visible, HYBRID_DEPTH)
            wrapped = ann.hybrid_rows(service.enforcement, ann.ListCorpus(index, exact50), person, query, vec)[:ann.K]
            api = service.hybrid(person, query, vec, ann.K)
            assert [(*ann.key(p), s) for s, p in wrapped] == [(h.doc, h.version, h.passage.seq, h.score) for h in api]
            parts = index._by_unit(visible)
            place = {d: i for i, d in enumerate(visible)}
            for mode in ("AF", "F200", "BF"):
                info = {}
                got, light, _ = ann.approximate(repo, parts, vec, HYBRID_DEPTH, mode, place, explain="light", info=info)
                assert len(got) <= HYBRID_DEPTH and set(info["unit_rows"]) == set(parts) and "tie_at_cut" in info
                assert all(f["index"] and f["delivered"] is not None for f in light)
            with repo._read() as c:
                unit = next(iter(parts))
                rows, facts = ann.unit_search(c, repo._x(unit, "chunks"), ann.vector_literal(vec), 5, ann.SETTINGS["AF"], part=None, explain=True)
                assert len(rows) <= 5 and facts["index"]
    finally:
        store.drop_namespace(conn, ns)
