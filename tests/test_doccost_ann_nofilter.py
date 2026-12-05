"""The no-access-control part of the approximate-index arm (evalkit.doccost.ann_nofilter): the expansion of per-question results to
pairs, the count of equal scores at the cut, and on a database (DATABASE_URL) that its exact rows are really unfiltered and in the
engine's order, and that a namespace holding only newest versions returns no other version.

    DATABASE_URL=postgresql://... pytest tests/test_doccost_ann_nofilter.py
"""
import os
import uuid
from collections import namedtuple

import pytest

from evalkit.doccost import ann, ann_nofilter as nf

P = namedtuple("P", "doc version seq row")
NEEDS_DB = pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="needs a PostgreSQL with pgvector (DATABASE_URL)")


def one_hot(i: int) -> list:
    vec = [0.0] * 1536
    vec[i] = 1.0
    return vec


def in_engine_order(scored) -> bool:
    """Best similarity first, equal similarities by row: the engine's key of a whole-unit search."""
    keys = [(-s, p.row) for s, p in scored]
    return keys == sorted(keys)


def passages(conn, ns) -> int:
    from evalkit.doccost import store

    return sum(int(conn.execute(f"SELECT count(*) FROM {store.q(s)}.chunks WHERE embedding IS NOT NULL").fetchone()[0])
               for s in store.unit_schemas(conn, ns).values())


def words_of(scored) -> str:
    """A keyword query that the best passage answers: its first words."""
    return " ".join(scored[0][1].content.split()[:4])


# ── no database ────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_every_pair_of_a_question_gets_that_questions_rows():
    pairs = [(0, {"question": "q1", "asker": "ana", "target": "d1", "third": 0, "workflow": "w"}),
             (1, {"question": "q2", "asker": "ana", "target": "d2", "third": 0, "workflow": "w"}),
             (2, {"question": "q1", "asker": "budi", "target": "d1", "third": 2, "workflow": "w"}),
             (5, {"question": "q1", "asker": "citra", "target": "d1", "third": 1, "workflow": "w"})]
    results = {q: {m: {"semantic": {"top10": [[f"{q}-{m}", 1, 0, 0.9]]}, "times_ms": {"semantic": [1.0], "hybrid": [2.0]}} for m in ("NE", "N40")}
               for q in ("q1", "q2")}
    base = {"part": "nofilter", "size": "x1", "namespace": "union"}
    lines = nf.expand(pairs, results, base, {"NE": {"enable_sort": "on"}, "N40": {"enable_sort": "off"}})
    # one line per pair per mode, in the order of the pairs
    assert [(x["pair"], x["mode"]) for x in lines] == [(i, m) for i in (0, 1, 2, 5) for m in ("NE", "N40")]
    assert all(x["kind"] == "pair_mode" and x["part"] == "nofilter" and x["size"] == "x1" and x["namespace"] == "union" for x in lines)
    # the three pairs of q1 carry q1's rows, each with its own asker; q2's pair carries q2's
    q1 = [x for x in lines if x["question"] == "q1" and x["mode"] == "N40"]
    assert [x["asker"] for x in q1] == ["ana", "budi", "citra"] and [x["third"] for x in q1] == [0, 2, 1]
    assert all(x["semantic"]["top10"] == [["q1-N40", 1, 0, 0.9]] and x["target"] == "d1" for x in q1)
    q2 = [x for x in lines if x["question"] == "q2"]
    assert len(q2) == 2 and all(x["pair"] == 1 and x["target"] == "d2" and x["semantic"]["top10"][0][0].startswith("q2-") for x in q2)
    assert [x["setting"] for x in lines[:2]] == [{"enable_sort": "on"}, {"enable_sort": "off"}]
    assert all(x["visible_share"] == 1.0 for x in lines)


def test_equal_scores_at_the_last_returned_position_are_counted():
    scored = [(0.9, P("a", 1, 0, 0)), (0.8, P("b", 1, 0, 1)), (0.8, P("b", 2, 0, 2)), (0.8, P("c", 1, 0, 3)), (0.7, P("d", 1, 0, 4))]
    # cut after 2: one kept row has the last score, two more with that score are cut away: three rows, three pairs
    assert nf.equal_at_cut(scored, 2) == {"kept": 1, "cut_away": 2, "pairs": 3}
    assert ann.tie_at_cut(scored, 2)
    # cut after 4: the three equal rows are all kept, nothing equal is cut away
    assert nf.equal_at_cut(scored, 4) == {"kept": 3, "cut_away": 0, "pairs": 3}
    assert not ann.tie_at_cut(scored, 4)
    # fewer rows than the cut, and no rows
    assert nf.equal_at_cut(scored, 10) == {"kept": 1, "cut_away": 0, "pairs": 0}
    assert nf.equal_at_cut([], 10) == {"kept": 0, "cut_away": 0, "pairs": 0}


def test_the_settings_force_the_index_as_the_main_arm_does_at_both_depths():
    assert nf.SETTINGS["N40"] == ann.SETTINGS["AF"] and nf.SETTINGS["N40"]["enable_sort"] == "off"
    assert nf.SETTINGS["N200"] == {**ann.SETTINGS["AF"], "hnsw.ef_search": "200"}
    assert "enable_sort" not in nf.SETTINGS["NP40"] and "enable_sort" not in nf.SETTINGS["NP200"]
    assert (nf.SETTINGS["NP40"]["hnsw.ef_search"], nf.SETTINGS["NP200"]["hnsw.ef_search"]) == ("40", "200")
    assert set(nf.SETTINGS) == set(nf.MODES) and nf.SETTINGS["NE"] == {}


def test_per_unit_rows_say_what_each_unit_returned_and_whether_it_was_short():
    f10 = [{"unit": "U1", "rows": 10, "index": True, "delivered": 10, "shape": "Limit > Index Scan"}, {"unit": "U2", "rows": 3, "index": False}]
    f50 = [{"unit": "U1", "rows": 40, "index": True, "delivered": 40, "shape": "Limit > Index Scan"}, {"unit": "U2", "rows": 3, "index": False}]
    rows = nf.per_unit_rows(f10, f50, {"U1": 500, "U2": 3}, 10, 50)
    u1, u2 = rows
    assert (u1["rows10"], u1["rows50"], u1["delivered50"], u1["short10"], u1["short50"], u1["index_used"]) == (10, 40, 40, False, True, True)
    assert (u2["rows10"], u2["short10"], u2["short50"], u2["index_used"], u2["delivered10"]) == (3, False, False, False, None)
    assert u1["visible_passages"] == u1["unit_passages"] == 500


# ── on a database ──────────────────────────────────────────────────────────────────────────────────────────────────────────

@NEEDS_DB
def test_the_exact_rows_are_unfiltered_and_in_the_engines_order(tmp_path):
    from docflow.document_service.retrieve import HYBRID_DEPTH, PartitionedIndex, fuse
    from evalkit.doccost import collection, store

    dsn, ns = os.environ["DATABASE_URL"], "tnf" + uuid.uuid4().hex[:6]
    files = tmp_path / "files"
    collection.build_synthetic(dsn, ns, files, 60)
    conn = store.connect(dsn)
    repo = None
    try:
        ann.build(dsn, ns, maintenance_work_mem="64MB")
        total = passages(conn, ns)
        loaded = collection.load(dsn, ns, files)
        world = loaded.world
        repo, index, units = nf.open_whole(dsn, ns, files)
        vec = one_hot(0)
        # asked for more rows than there are, the whole-unit search returns every stored passage, in the engine's order
        every = nf.exact_semantic(index, units, vec, total + 5)
        assert len(every) == total and in_engine_order(every)
        # the access-controlled search of a person returns only that person's visible versions: a strict part of the unfiltered rows
        person = min(sorted(world.users), key=lambda p: len(world.visible(p, for_search=True)))
        visible = world.visible(person, for_search=True)
        controlled = PartitionedIndex(loaded.repo).similar(vec, visible, total + 5)
        assert all(visible.get(p.doc) == p.version for _, p in controlled)
        outside = [p for _, p in every if visible.get(p.doc) != p.version]
        assert outside, "the unfiltered rows hold passages this person's search may not return"
        assert {ann.key(p) for _, p in controlled} < {ann.key(p) for _, p in every}
        assert len(controlled) + len(outside) == total
        # the lists of one question: cut lists of the same search, the keyword list over every passage, the fusion by the engine's fuse
        query = words_of(every)
        e = nf.exact(index, units, query, vec)
        assert len(e["top10"]) == min(nf.K, total) and len(e["rows50"]) == min(HYBRID_DEPTH, total)
        assert in_engine_order(e["top10"]) and in_engine_order(e["rows50"]) and in_engine_order(e["beyond"])
        assert [s for s, _ in e["top10"]] == [s for s, _ in every[:nf.K]]
        assert e["keyword50"] and index.counted == total  # BM25 counted every stored passage
        assert [ann.key(p) for _, p in e["hybrid"]] == [ann.key(p) for _, p in fuse(e["keyword50"], e["rows50"], limit=nf.K)]
        assert [ann.key(p) for _, p in nf.exact_hybrid(index, units, query, vec)] == [ann.key(p) for _, p in e["hybrid"]]
        # the approximate statement has no visible list either; its merged rows are in the engine's order
        for mode in ("N40", "N200", "NP40", "NP200"):
            merged, facts = nf.approximate(repo, units, vec, nf.K, nf.SETTINGS[mode], explain=True)
            assert in_engine_order(merged) and len(facts) == len(units)
            assert sum(f["rows"] for f in facts) == len(merged) and all({"index", "delivered", "shape"} <= set(f) for f in facts)
            assert {ann.key(p) for _, p in merged} <= {ann.key(p) for _, p in every}
        # one question through every mode, then written on two pairs of it
        result = nf.question_result(repo, index, units, {u: 1 for u in units}, query, vec, list(nf.MODES), 1)
        assert set(result) == set(nf.MODES)
        assert result["NE"]["semantic"]["top10"] == ann.rows_of(e["top10"]) and "keyword50" in result["NE"] and "keyword50" not in result["N40"]
        for mode, fields in result.items():
            assert len(fields["times_ms"]["semantic"]) == 1 and len(fields["times_ms"]["hybrid"]) == 1
            assert fields["semantic"]["length10"] == len(fields["semantic"]["top10"]) <= nf.K
            assert fields["hybrid"]["length10"] == len(fields["hybrid"]["top10"]) <= nf.K
            if mode != "NE":
                assert len(fields["semantic"]["per_unit"]) == len(units) == fields["plan"]["units"]
        target = every[0][1].doc
        pairs = [(0, {"question": "q", "asker": person, "target": target, "third": 0}), (1, {"question": "q", "asker": "other", "target": target, "third": 2})]
        lines = nf.expand(pairs, {"q": result}, {"part": nf.PART, "size": "x1", "namespace": ns})
        assert len(lines) == 2 * len(nf.MODES)
        assert all(a["semantic"] == b["semantic"] for a, b in zip(lines[:len(nf.MODES)], lines[len(nf.MODES):]))
        # the target is found by the exact search with no access control: some version of it is in the top 10
        assert any(row[0] == target for row in lines[0]["semantic"]["top10"])
    finally:
        if repo is not None:
            repo.close()
        store.drop_namespace(conn, ns)


@NEEDS_DB
def test_a_namespace_of_newest_versions_returns_no_other_version(tmp_path):
    from docflow.document_service.retrieve import HYBRID_DEPTH
    from evalkit.doccost import collection, store

    dsn, ns = os.environ["DATABASE_URL"], "tnf" + uuid.uuid4().hex[:6]
    files = tmp_path / "files"
    collection.build_synthetic(dsn, ns, files, 60)
    conn = store.connect(dsn)
    repo = None
    try:
        schemas = store.unit_schemas(conn, ns)
        newest = {}
        for s in schemas.values():
            newest.update(dict(conn.execute(f"SELECT doc_id, max(version) FROM {store.q(s)}.versions GROUP BY 1").fetchall()))
        repo, index, units = nf.open_whole(dsn, ns, files)
        vec = one_hot(2)
        before = nf.exact_semantic(index, units, vec, passages(conn, ns))
        assert any(p.version != newest[p.doc] for _, p in before), "the collection holds passages of older versions"
        query = words_of(before)
        # keep only the passages of each document's newest version, as a newest-version-only namespace holds them (the append-only
        # triggers bypassed as scaling/union_latest.py bypasses them when it derives such a namespace)
        conn.execute("SET session_replication_role = replica")
        for s in schemas.values():
            for table in ("chunk_terms", "chunk_words", "chunks"):
                conn.execute(f"DELETE FROM {store.q(s)}.{table} t USING (SELECT doc_id, max(version) AS v FROM {store.q(s)}.versions GROUP BY 1) m "
                             "WHERE t.doc_id = m.doc_id AND t.version < m.v")
        conn.execute("SET session_replication_role = origin")
        ann.build(dsn, ns, maintenance_work_mem="64MB", rebuild=True)
        total = passages(conn, ns)
        assert 0 < total < len(before)
        every = nf.exact_semantic(index, units, vec, total + 5)
        assert len(every) == total and all(p.version == newest[p.doc] for _, p in every)
        e = nf.exact(index, units, query, vec)
        for name in ("top10", "rows50", "keyword50", "hybrid"):
            assert e[name] and all(p.version == newest[p.doc] for _, p in e[name]), name
        for mode in ("N40", "N200", "NP40", "NP200"):
            merged, _ = nf.approximate(repo, units, vec, HYBRID_DEPTH, nf.SETTINGS[mode])
            assert merged and all(p.version == newest[p.doc] for _, p in merged)
            fused = nf.approximate_hybrid(repo, index, units, query, vec, nf.SETTINGS[mode])
            assert fused and all(p.version == newest[p.doc] for _, p in fused)
        result = nf.question_result(repo, index, units, {u: 1 for u in units}, query, vec, list(nf.MODES), 1)
        for fields in result.values():
            assert all(row[1] == newest[row[0]] for row in fields["semantic"]["top10"] + fields["semantic"]["rows50"] + fields["hybrid"]["top10"])
    finally:
        if repo is not None:
            repo.close()
        store.drop_namespace(conn, ns)
