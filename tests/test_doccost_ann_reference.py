"""The reference part of the approximate-index arm (evalkit.doccost.ann_reference): which askers a process takes, and on a database
(DATABASE_URL, the tiny collection of doccost_fixture) that the exact rows on a person's permitted-only reference are the engine's
access-controlled exact rows, that the statement with no visible-list condition returns only rows of the reference in the engine's
merge order, and that one asker's measurement writes its lines and drops the reference.

    DATABASE_URL=postgresql://... python -m pytest tests/test_doccost_ann_reference.py"""
import secrets

import pytest

from doccost_fixture import QUERIES, query_vector, tiny  # noqa: F401  (the fixture)
from evalkit.doccost import ann, ann_reference, collection, reference, stages, store


# ── which askers a process takes (no database) ─────────────────────────────────────────────────────────────────────────────

def test_askers_are_numbered_in_the_order_they_first_appear():
    pairs = [{"asker": "b"}, {"asker": "a"}, {"asker": "b"}, {"asker": "c"}, {"asker": "a"}]
    assert ann_reference.asker_order(pairs) == ["b", "a", "c"]
    assert ann_reference.select_askers(["b", "a", "c"]) == [(1, "b"), (2, "a"), (3, "c")]


@pytest.mark.parametrize("n_askers, n", [(98, 2), (98, 3), (7, 4), (5, 1), (3, 5)])
def test_slices_partition_the_askers_without_overlap(n_askers, n):
    order = [f"p{i}" for i in range(n_askers)]
    parts = [ann_reference.select_askers(order, slice_=f"{k}/{n}") for k in range(1, n + 1)]
    taken = [x for part in parts for x in part]
    assert len(taken) == len(set(taken)) == n_askers  # no asker twice
    assert sorted(taken) == list(enumerate(order, start=1))  # every asker once, with its own number
    assert max(len(p) for p in parts) - min(len(p) for p in parts) <= 1


def test_asker_ranges_partition_the_askers_without_overlap():
    order = [f"p{i}" for i in range(98)]
    first, second = ann_reference.select_askers(order, askers="1/49"), ann_reference.select_askers(order, askers="50/98")
    assert [i for i, _ in first] == list(range(1, 50)) and [i for i, _ in second] == list(range(50, 99))
    assert not set(first) & set(second) and first + second == list(enumerate(order, start=1))
    assert ann_reference.select_askers(order, askers="90/200") == list(enumerate(order, start=1))[89:]  # past the end: what is there
    assert ann_reference.select_askers(order, askers="3-4") == [(3, "p2"), (4, "p3")]


@pytest.mark.parametrize("kwargs", [{"askers": "0/3"}, {"askers": "5/2"}, {"askers": "x"}, {"slice_": "0/2"}, {"slice_": "3/2"},
                                    {"slice_": "1"}, {"askers": "1/2", "slice_": "1/2"}])
def test_a_wrong_asker_option_is_refused(kwargs):
    with pytest.raises(ValueError):
        ann_reference.select_askers(["a", "b", "c"], **kwargs)


def test_timed_passes_call_every_mode_once_untimed_and_then_in_rotated_order():
    calls = []
    sem = {m: (lambda m=m: calls.append(("s", m))) for m in ("R40", "R200")}
    hyb = {m: (lambda m=m: calls.append(("h", m))) for m in ("R40", "R200")}
    out = ann_reference.timed_passes(sem, hyb, ["R40", "R200"], 3)
    assert [m for k, m in calls if k == "s"] == ["R40", "R200", "R40", "R200", "R200", "R40", "R40", "R200"]
    assert all(len(out[m][kind]) == 3 for m in out for kind in ("semantic", "hybrid"))


def test_a_reference_that_is_not_complete_or_not_in_list_order_stops_the_run():
    good = {"namespace": "r", "complete": True, "permitted": {}, "passages": 1, "vector_passages": 1, "word_rows": 1, "term_rows": 1,
            "tie_order_consistent": {"U1": True}}
    ann_reference.check_reference(good)
    with pytest.raises(RuntimeError):
        ann_reference.check_reference({**good, "complete": False})
    with pytest.raises(RuntimeError):
        ann_reference.check_reference({**good, "tie_order_consistent": {"U1": True, "U2": False}})


# ── on the tiny collection ─────────────────────────────────────────────────────────────────────────────────────────────────

def people_spread(world):
    """The person who may find the fewest documents (but some), one in the middle and the one who may find the most."""
    sees = sorted((len(world.visible(p, for_search=True)), p) for p in world.users)
    sees = [x for x in sees if x[0] > 0]
    return list(dict.fromkeys([sees[0][1], sees[len(sees) // 2][1], sees[-1][1]]))


def engine_and_access(loaded):
    from docflow.document_service.retrieve import PartitionedIndex
    from docflow.document_service.service import DocumentService

    return PartitionedIndex(loaded.repo), DocumentService(loaded.world, PartitionedIndex(loaded.repo)).enforcement


def same(a, b) -> bool:
    return stages.compare(stages.ranked_rows(a), stages.ranked_rows(b))["equal"]


def test_exact_rows_on_the_reference_are_the_engines_access_controlled_exact_rows(tiny, tmp_path):
    from docflow.document_service.retrieve import HYBRID_DEPTH

    dsn, ns, files = tiny
    loaded = collection.load(dsn, ns, files)
    world = loaded.world
    engine, access = engine_and_access(loaded)
    conn = store.connect(dsn)
    assert ann_reference.DEPTH == HYBRID_DEPTH
    for person in people_spread(world):
        visible = world.visible(person, for_search=True)
        ref_ns = "dar" + secrets.token_hex(3)
        info = reference.build(conn, dsn, ns, ref_ns, visible, tmp_path / "ref")
        try:
            ann_reference.check_reference(info)
            index = reference.open_index(dsn, ref_ns, tmp_path / "ref")
            for i, query in enumerate(QUERIES):
                vec = query_vector(i)
                got = ann_reference.exact(index, info["units"], access, person, query, vec)
                assert same(got["top"], engine.similar(vec, visible, ann.K)), (person, query)
                assert same(got["deep"], engine.similar(vec, visible, HYBRID_DEPTH + 1)), (person, query)
                assert same(got["keyword"], engine.search(query, visible, HYBRID_DEPTH)), (person, query)
                assert same(got["hybrid"], ann.hybrid_rows(access, engine, person, query, vec)), (person, query)
                assert all(visible.get(p.doc) == p.version for _, p in got["top"] + got["hybrid"])
            index.repository.close()
        finally:
            reference.drop(conn, ref_ns)


def test_the_statement_without_the_visible_list_returns_only_reference_rows_in_the_merge_order(tiny, tmp_path):
    from docflow.stores.postgres_repository import vector_literal

    dsn, ns, files = tiny
    loaded = collection.load(dsn, ns, files)
    world = loaded.world
    conn = store.connect(dsn)
    for person in people_spread(world):
        visible = world.visible(person, for_search=True)
        place = {d: j for j, d in enumerate(visible)}
        ref_ns = "dar" + secrets.token_hex(3)
        info = reference.build(conn, dsn, ns, ref_ns, visible, tmp_path / "ref")
        try:
            ann.build(dsn, ref_ns, maintenance_work_mem="64MB")
            index = reference.open_index(dsn, ref_ns, tmp_path / "ref")
            repo, units = index.repository, info["units"]
            held = set()
            for schema in store.unit_schemas(conn, ref_ns).values():
                held |= set(conn.execute(f'SELECT doc_id, version, seq FROM "{schema}".chunks').fetchall())
            assert {(d, v) for d, v, _ in held} == set(visible.items())
            for mode in ann_reference.APPROXIMATE:
                for limit in (ann.K, ann_reference.DEPTH):
                    rows, facts = ann_reference.approximate(repo, units, vector_literal(query_vector(3)), limit, ann_reference.SETTINGS[mode],
                                                            place, explain=True)
                    assert rows and all(ann.key(p) in held for _, p in rows)  # only rows of the reference: the asker's visible versions
                    keys = [(-s, place[p.doc], p.row) for s, p in rows]
                    assert keys == sorted(keys)  # similarity, then place in the visible list, then row
                    assert len({ann.key(p) for _, p in rows}) == len(rows)
                    assert set(facts) == set(units) and sum(f["rows"] for f in facts.values()) == len(rows)
                    assert all(f["rows"] <= limit for f in facts.values())
                    assert all(f["index"] for f in facts.values()), {u: f["shape"] for u, f in facts.items()}  # the forced plan scans the index
                    # equal similarities next to each other are in (place, row) order
                    for (s1, p1), (s2, p2) in zip(rows, rows[1:]):
                        if s1 == s2:
                            assert (place[p1.doc], p1.row) < (place[p2.doc], p2.row)
            index.repository.close()
        finally:
            reference.drop(conn, ref_ns)


def test_one_asker_is_measured_in_every_mode_and_its_reference_is_dropped(tiny, tmp_path):
    dsn, ns, files = tiny
    loaded = collection.load(dsn, ns, files)
    world = loaded.world
    engine, access = engine_and_access(loaded)
    conn = store.connect(dsn)
    person = people_spread(world)[-1]
    visible = world.visible(person, for_search=True)
    requests = [{"pair": i, "size": "tiny", "question": f"q{i}", "target": next(iter(visible)), "third": 2, "workflow": "policy_analysis",
                 "query": query, "vector": query_vector(i)} for i, query in enumerate(QUERIES[:2])]
    ref_ns = "dar" + secrets.token_hex(3)
    lines, info = ann_reference.measure_asker(conn, dsn, ns, ref_ns, tmp_path / "ref", access, person, visible, requests,
                                              repetitions=2, total_passages=1000, maintenance_work_mem="64MB")
    assert not store.namespace_schemas(conn, ref_ns)  # dropped
    assert info["complete"] and info["index"]["bytes"] > 0
    assert [(x["pair"], x["mode"]) for x in lines] == [(i, m) for i in range(2) for m in ("RE", "R40", "R200")]
    for x in lines:
        assert x["kind"] == "pair_mode" and x["part"] == "reference" and x["asker"] == person and x["namespace"] == ns
        assert x["visible_share"] == info["vector_passages"] / 1000
        assert len(x["times_ms"]["semantic"]) == len(x["times_ms"]["hybrid"]) == 2
        assert x["semantic"]["length10"] == len(x["semantic"]["top10"]) <= ann.K and x["hybrid"]["length10"] == len(x["hybrid"]["top10"]) <= ann.K
        assert all(visible.get(d) == v for d, v, _, _ in x["semantic"]["top10"] + x["semantic"]["rows50"] + x["hybrid"]["top10"])
        assert set(x["exact_share"]) == {"semantic", "hybrid"}
        if x["mode"] == "RE":
            assert "keyword50" in x and x["semantic"]["per_unit"] == [] and x["exact_made_without_index"]
            vec = requests[x["pair"]]["vector"]
            assert [r[:3] for r in x["semantic"]["top10"]] == [list(ann.key(p)) for _, p in engine.similar(vec, visible, ann.K)]
        else:
            assert x["plan"]["units_index_used"] == x["plan"]["units"] == len(info["units"])
            assert [u["unit"] for u in x["semantic"]["per_unit"]] == info["units"]
            assert all(u["index_used"] and u["rows10"] <= ann.K and u["rows50"] <= ann_reference.DEPTH for u in x["semantic"]["per_unit"])
