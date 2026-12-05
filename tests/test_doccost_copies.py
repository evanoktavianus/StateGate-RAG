"""The copy builder of the document-cost test (x100 = x10 copied): every copy keeps its original's place, history, versions, passages and
vectors, and is decided exactly as its original for every person."""
import pytest

from doccost_fixture import QUERIES, query_vector, tiny  # noqa: F401  (the fixture)
from evalkit.doccost import collection, copies, store


def test_three_copies_in_postgres_hold_three_times_every_row(tiny):
    dsn, ns, files = tiny
    conn = store.connect(dsn)
    res = copies.make_copies(conn, ns, 3)
    assert res["problems"] == []
    for t in (*store.UNIT_TABLES, "document_units"):
        assert res["after"][t] == 3 * res["before"][t] > 0, t
    for t in ("people", "workspaces", "units"):
        assert res["after"][t] == res["before"][t]
    assert copies.recorded(conn, ns)["copies_done"] == 2
    with pytest.raises(SystemExit):
        copies.make_copies(conn, ns, 3)  # a namespace is copied once


def test_the_world_loaded_after_copying_is_the_world_with_copies(tiny):
    dsn, ns, files = tiny
    before = collection.load(dsn, ns, files).world
    copies.make_copies(store.connect(dsn), ns, 3)
    after = collection.load(dsn, ns, files).world
    want = collection.world_record(copies.world_with_copies(before, 3))
    got = collection.world_record(after)
    assert got == want
    assert list(after.documents) == list(before.documents)  # the same order: originals, then copy 1 of each, then copy 2


def test_every_copy_is_decided_as_its_original_and_visible_sets_grow_by_the_factor(tiny):
    dsn, ns, files = tiny
    base = collection.load(dsn, ns, files).world
    sizes = {p: len(base.visible(p, for_search=True)) for p in base.users}
    copies.make_copies(store.connect(dsn), ns, 3)
    world = collection.load(dsn, ns, files).world
    res = copies.check_copies(world)
    assert res["ok"] and res["mismatches"] == 0
    assert res["decisions_compared"] == 2 * len(world.users) * 2 * len(base.documents)
    for p, n in sizes.items():
        assert len(world.visible(p, for_search=True)) == 3 * n
    sampled = copies.check_copies(world, sample=50, seed=3)
    assert sampled["ok"] and sampled["cells"] == 50


def test_a_copy_decided_differently_is_counted(tiny):
    dsn, ns, files = tiny
    world = copies.world_with_copies(collection.load(dsn, ns, files).world, 2)
    copy = next(d for d in world.documents if copies.original_of(d)[1] == 1)
    stranger = next(p for p in sorted(world.users) if world.readable_version(copy, p, for_search=False) is None)
    world.documents[copy].invited.add(stranger)  # only the copy is opened to this person
    res = copies.check_copies(world)
    assert not res["ok"] and res["mismatches"] >= 1
    assert any(m["person"] == stranger and m["copy"] == copy for m in res["first_mismatches"])


def test_the_copies_passages_are_searched_with_their_own_rows(tiny):
    """A copy's inverted-index rows point at the copy's own passages, so a search finds the copies' passages with their original's scores."""
    from docflow.document_service.service import DocumentService
    from docflow.document_service.retrieve import PartitionedIndex

    dsn, ns, files = tiny
    copies.make_copies(store.connect(dsn), ns, 2)
    loaded = collection.load(dsn, ns, files)
    world = loaded.world
    conn = store.connect(dsn)
    for schema in store.unit_schemas(conn, ns).values():
        bad = conn.execute(f'SELECT count(*) FROM "{schema}".chunk_terms t JOIN "{schema}".chunks c ON c.row_no = t.row_no WHERE c.doc_id <> t.doc_id OR c.version <> t.version').fetchone()[0]
        assert bad == 0
    svc = DocumentService(world, PartitionedIndex(loaded.repo))
    owner = world.documents[next(iter(world.documents))].owner
    hits = svc.search(owner, QUERIES[0], limit=50)
    by = {}
    for h in hits:
        by.setdefault((copies.original_of(h.doc)[0], h.version, h.passage.seq), []).append(h.score)
    assert any(len(s) == 2 and s[0] == s[1] for s in by.values())  # an original and its copy, same score
    assert svc.similar(owner, query_vector(1), limit=10)


def test_the_originals_of_a_copied_namespace_are_its_source_again(tiny):
    dsn, ns, files = tiny
    before = collection.world_record(collection.load(dsn, ns, files).world)
    conn = store.connect(dsn)
    copies.make_copies(conn, ns, 3)
    dst = ns[:12] + "o"
    try:
        res = copies.extract_originals(conn, dsn, ns, dst, files)
        assert res["counts"]["document_units"] == len(before["documents"])
        assert collection.world_record(collection.load(dsn, dst, files).world) == before
    finally:
        store.drop_namespace(conn, dst)
