"""The permitted-only reference of the document-cost test: it holds exactly the passages a person's visible set permits, and the same search
there, with no visible list and no decision, gives the normal request's hits and scores."""
import secrets

import pytest

from doccost_fixture import QUERIES, query_vector, tiny  # noqa: F401  (the fixture)
from evalkit.doccost import collection, copies, reference, stages, store


def people_spread(world):
    """The person who may find the fewest documents (but some), one in the middle and the one who may find the most."""
    sees = sorted((len(world.visible(p, for_search=True)), p) for p in world.users)
    sees = [x for x in sees if x[0] > 0]
    return [sees[0][1], sees[len(sees) // 2][1], sees[-1][1]]


def check_person(dsn, ns, files, loaded, person, root):
    world = loaded.world
    conn = store.connect(dsn)
    visible = world.visible(person, for_search=True)
    ref_ns = "dcr" + secrets.token_hex(3)
    info = reference.build(conn, dsn, ns, ref_ns, visible, root)
    try:
        assert info["complete"], info["permitted"]
        assert info["documents"] == len(visible)
        units = store.unit_schemas(conn, ref_ns)
        held = set()
        for schema in units.values():
            held |= set(conn.execute(f'SELECT DISTINCT doc_id, version FROM "{schema}".chunks').fetchall())
            assert conn.execute(f'SELECT count(*) FROM "{schema}".history').fetchone()[0] == 0  # nothing to decide from
        assert held == set(visible.items())  # every permitted version, nothing else, one version per document
        index = reference.open_index(dsn, ref_ns, root)
        plain = stages.Plain(world, loaded.repo)
        checked = 0
        for i, query in enumerate(QUERIES):
            for mode in stages.MODES:
                for limit in (5, 20):
                    hits, _ = plain.run(mode, person, {"query": query, "vector": query_vector(i)}, limit)
                    ref, _ = stages.timed_reference(index, info["units"], mode, query, query_vector(i), limit)
                    same = stages.compare(stages.ranked_rows(hits), stages.ranked_rows(ref))
                    assert same["equal"], (person, mode, query, limit, same)
                    checked += 1
        index.repository.close()
        return info, checked
    finally:
        reference.drop(conn, ref_ns)
        assert not store.namespace_schemas(conn, ref_ns)


def test_the_reference_ranks_as_the_normal_request(tiny, tmp_path):
    dsn, ns, files = tiny
    loaded = collection.load(dsn, ns, files)
    for person in people_spread(loaded.world):
        info, checked = check_person(dsn, ns, files, loaded, person, tmp_path / "ref")
        assert checked == len(QUERIES) * 3 * 2


def test_the_reference_ranks_as_the_normal_request_on_copies(tiny, tmp_path):
    """Copies repeat every passage and vector exactly: every score ties with its copies', and the tie order must still agree."""
    dsn, ns, files = tiny
    copies.make_copies(store.connect(dsn), ns, 3)
    loaded = collection.load(dsn, ns, files)
    for person in people_spread(loaded.world):
        info, _ = check_person(dsn, ns, files, loaded, person, tmp_path / "ref")
        assert all(info["tie_order_consistent"].values())


def test_the_reference_search_is_refused_without_the_folded_filter(tiny, tmp_path):
    from docflow.document_service.retrieve import PartitionedIndex

    dsn, ns, files = tiny
    loaded = collection.load(dsn, ns, files)
    with pytest.raises(ValueError):
        PartitionedIndex(loaded.repo).search("pajak", {}, 5, units=["U1"])  # a repository not marked: no search of whole units


def test_compare_names_the_first_difference():
    a = [("d1", 1, 0, 1.0), ("d2", 1, 0, 0.5)]
    assert stages.compare(a, list(a))["equal"]
    assert stages.compare(a, [("d1", 1, 0, 1.0 + 1e-13), ("d2", 1, 0, 0.5)])["equal"]
    swapped = stages.compare(a, [a[1], a[0]])
    assert not swapped["equal"] and swapped["first_difference"]["place"] == 0
    off = stages.compare(a, [("d1", 1, 0, 1.0), ("d2", 1, 0, 0.5001)])
    assert not off["equal"] and off["ids_equal"] and off["first_difference"]["place"] == 1
    short = stages.compare(a, a[:1])
    assert not short["equal"]


def test_scores_compare_up_to_ties():
    a = [("d1", 1, 0, 0.9), ("d1~c1", 1, 0, 0.9), ("d2", 1, 0, 0.5), ("d3", 1, 0, 0.4)]
    swapped = [a[1], a[0], a[2], a[3]]
    r = stages.compare_scores(a, swapped)
    assert r["equal"] and not r["ids_equal"]
    other = [a[0], ("d9", 1, 0, 0.9), a[2], a[3]]
    assert not stages.compare_scores(a, other)["equal"]  # a tie group not cut by the limit must hold the same passages
    tail = [a[0], a[1], ("d3", 1, 0, 0.4), ("d5", 1, 0, 0.4)]
    cut = [a[0], a[1], ("d3", 1, 0, 0.4), ("d6", 1, 0, 0.4)]
    assert stages.compare_scores(tail, cut)["equal"]  # a last tie group of two or more may be cut through by the limit
    assert not stages.compare_scores(a, [a[0], a[1], a[2], ("d4", 1, 0, 0.4)])["equal"]  # a single last passage is compared
    assert not stages.compare_scores(a, [a[0], a[1], a[2], ("d3", 1, 0, 0.41)])["equal"]


def test_a_last_passage_with_no_tie_must_be_the_same():
    a = [("d1", 1, 0, 0.9), ("d2", 1, 0, 0.5)]
    assert not stages.compare_scores(a, [a[0], ("d7", 1, 0, 0.5)])["equal"]


def table_digests(conn, ns):
    """Rows and an order-free digest of every unit table of a namespace, keyed by unit and table (the schema name left out)."""
    out = {}
    for unit, schema in store.unit_schemas(conn, ns).items():
        for t in store.UNIT_TABLES:
            n, h = conn.execute(f'SELECT count(*), md5(coalesce(string_agg(md5(x::text), \'\' ORDER BY md5(x::text)), \'\')) FROM "{schema}"."{t}" x').fetchone()
            out[(unit, t)] = (n, h)
    return out


def test_references_built_in_parallel_equal_those_built_one_by_one(tiny, tmp_path):
    from evalkit.doccost import httpclient

    dsn, ns, files = tiny
    world = collection.load(dsn, ns, files).world
    people = people_spread(world)
    conn = store.connect(dsn)
    tag = secrets.token_hex(2)
    one_by_one = [reference.build(conn, dsn, ns, f"dcs{tag}{i}", world.visible(p, for_search=True), tmp_path / "r") for i, p in enumerate(people)]
    parallel = httpclient.build_references(dsn, ns, [(f"dcp{tag}{i}", world.visible(p, for_search=True)) for i, p in enumerate(people)], tmp_path / "r", workers=3)
    try:
        for i in range(len(people)):
            assert parallel[i]["complete"] and parallel[i]["passages"] == one_by_one[i]["passages"]
            assert table_digests(conn, f"dcp{tag}{i}") == table_digests(conn, f"dcs{tag}{i}")
    finally:
        for i in range(len(people)):
            reference.drop(conn, f"dcs{tag}{i}")
            reference.drop(conn, f"dcp{tag}{i}")
