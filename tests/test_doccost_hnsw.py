"""The HNSW index through the API: build and drop without ANALYZE (pg_class recorded), the database-level search setting seen by a new
session, the per-pair record of whether the engine's vector statements scan the index, and the scorer against exact rows."""
import argparse
import json

from doccost_fixture import QUERIES, query_vector, tiny  # noqa: F401  (the fixture)
from evalkit.doccost import collection, hnsw, hnsw_score, httpclient, pairs, store


def test_a_plan_scans_the_index_only_when_a_node_names_it():
    scan = [{"Plan": {"Node Type": "Limit", "Plans": [{"Node Type": "Index Scan", "Index Name": hnsw.INDEX}]}}]
    other = [{"Plan": {"Node Type": "Limit", "Plans": [{"Node Type": "Index Only Scan", "Index Name": "chunks_pkey"}]}}]
    assert hnsw.uses_index(scan) and not hnsw.uses_index(other)
    assert hnsw._numbered("a = %s AND b = ANY(%s)") == "a = $1 AND b = ANY($2)"


def test_build_set_and_drop_on_a_collection(tiny):
    dsn, ns, _ = tiny
    conn = store.connect(dsn)
    analysed = conn.execute("SELECT max(last_analyze) FROM pg_stat_user_tables WHERE relname = 'chunks' AND starts_with(schemaname, %s)", (ns,)).fetchone()[0]
    built = hnsw.build(conn, ns)
    units = len(store.unit_schemas(conn, ns))
    assert hnsw.present(conn, ns) == units and set(built["units"]) == set(store.unit_schemas(conn, ns))
    assert all(u["index_bytes"] > 0 for u in built["units"].values()) and set(built["pg_class_before"]) == set(built["pg_class_after"])
    again = conn.execute("SELECT max(last_analyze) FROM pg_stat_user_tables WHERE relname = 'chunks' AND starts_with(schemaname, %s)", (ns,)).fetchone()[0]
    assert again == analysed  # no ANALYZE: the planner's statistics are those the collection had
    try:
        hnsw.set_search(conn, 200)
        assert hnsw.search_settings(dsn) == {"hnsw.ef_search": "200", "hnsw.iterative_scan": "off"}
    finally:
        hnsw.reset_search(conn)
    assert hnsw.search_settings(dsn)["hnsw.ef_search"] == "40"  # pgvector's default again
    hnsw.drop(conn, ns)
    assert hnsw.present(conn, ns) == 0
    conn.close()


def test_a_run_records_the_index_and_each_pairs_vector_plans(tiny, tmp_path, monkeypatch):
    dsn, ns, files = tiny
    loaded = collection.load(dsn, ns, files)
    loaded.repo.close()
    world = loaded.world
    target = next(iter(world.documents))
    may = sorted(p for p in world.users if world.readable_version(target, p, for_search=False) is not None)
    row = lambda q, p: {"question": q, "asker": p, "target": target, "open_doc": target, "hidden_doc": None, "visible_documents": 0, "workflow": "w"}
    pf = tmp_path / "pairs.json"
    pf.write_text(json.dumps({"pairs": [row("qa", may[0]), row("qb", may[-1])]}))
    monkeypatch.setattr(pairs, "question_set", lambda: {"qa": {"text": QUERIES[0]}, "qb": {"text": QUERIES[1]}})
    monkeypatch.setattr(pairs, "vectors", lambda ids: {q: query_vector(i) for i, q in enumerate(ids)})
    conn = store.connect(dsn)
    hnsw.build(conn, ns)
    hnsw.set_search(conn, 40)
    conn.close()
    ap = argparse.ArgumentParser()
    httpclient.add_arguments(ap)
    port = 21300 + (hash(ns) % 200) * 4
    try:
        a = ap.parse_args(["--dsn", dsn, "--namespace", ns, "--files", str(files), "--pairs", str(pf), "--size", "tiny", "--repetitions", "1",
                           "--channels", "vector,hybrid", "--limit", "10", "--reference", "none", "--keep-rows", "--record-vector-plans",
                           "--collection-visibility", "record", "--port", str(port), "--run-dir", str(tmp_path / "run"),
                           "--ref-root", str(tmp_path / "ref"), "--out", str(tmp_path / "h.json")])
        res = httpclient.http_run(a)
    finally:
        conn = store.connect(dsn)
        hnsw.reset_search(conn)
        hnsw.drop(conn, ns)
        conn.close()
    assert res["failures"] == [], res["failures"][:3]
    assert res["hnsw"]["unit_schemas_with_index"] == res["hnsw"]["unit_schemas"] > 0
    assert res["hnsw"]["settings_of_a_new_session"] == {"hnsw.ef_search": "40", "hnsw.iterative_scan": "off"}
    assert res["settings"]["record_vector_plans"] is True and not res["references"]
    for r in res["per_pair"]:
        vp = r["vector_plans"]
        assert vp["vector"]["statements"] > 0 and vp["hybrid"]["statements"] == vp["vector"]["statements"]
        assert all({"custom_plan_uses_index", "generic_plan_uses_index"} <= set(u) for u in vp["vector"]["units"])
        assert all("rows" in x for x in r["channels"]["vector"])
    # scored against itself as the exact rows: every share is 1, no pair differs
    sc = hnsw_score.score({"tiny": res}, {("tiny", "none"): res, ("tiny", "40"): res}, resamples=50)
    cells = {(c["setting"], c["search"]): c for c in sc["cells"]}
    for ch in ("vector", "hybrid"):
        c = cells[("40", ch)]
        assert c["exact_share"] == 1.0 and c["pairs_rows_equal_exact"] == c["pairs"] == 2 and c["pairs_without_index_rows_differ"] == 0
        assert c["time_ratio_to_no_index"] == 1.0


def test_the_scorer_counts_lost_rows_targets_and_rows_that_differ_without_the_index():
    def run(rows_by_pair, plans_with_index):
        return {"summary": {"vector": {"e_request": {"median": 10.0, "median_ci95": [9.0, 11.0]}}},
                "per_pair": [{"question": q, "asker": "p", "target": "d1", "channels": {"vector": [{"rows": rows, "e_request": 0.01}]},
                              "vector_plans": {"vector": {"custom_with_index": plans_with_index.get(q, 0), "generic_with_index": 0}}}
                             for q, rows in rows_by_pair.items()]}
    exact_rows = [["d1", 1, i, 1.0 - i / 100] for i in range(10)]
    exact = run({"q1": exact_rows, "q2": exact_rows}, {})
    approx = run({"q1": exact_rows[:5], "q2": [["d9", 1, 0, 0.5]] + exact_rows[:9]}, {"q1": 1})
    c = hnsw_score.score({"s": exact}, {("s", "none"): exact, ("s", "40"): approx}, resamples=50)["cells"]
    c = next(x for x in c if x["setting"] == "40")
    assert c["exact_share"] == (0.5 + 0.9) / 2 and c["pairs_short"] == 1 and c["target_top5"] == 1.0
    assert c["pairs_plan_with_index"] == 1 and c["pairs_without_index_rows_differ"] == 1  # q2: no index in its plans, yet other rows
