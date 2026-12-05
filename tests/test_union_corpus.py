"""scaling.union_corpus on the fake snapshot: the grown corpus, the passages of a stored version (equal to the union build's own), the latest namespace (one
version per document, the same digest twice) and the pairs (union ids, digest). The PostgreSQL parts run only with DATABASE_URL."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

import union_fixture as F
from docflow.stores.search_index import DIMS
from evalkit import e5_scale as E
from evalkit.scaling import digests
from evalkit.scaling import strong_filter as S
from evalkit.scaling import union_corpus as UC
from evalkit.scaling import union_ids
from test_union import _g
from union_snapshot_fake import FakeSnapshot

K = 3


@pytest.fixture(scope="module")
def snap(tmp_path_factory):
    return FakeSnapshot(size=K, workdir=tmp_path_factory.mktemp("snap"))


@pytest.fixture(scope="module", autouse=True)
def fixture_meta(snap):
    """The allocation reads the corpus metadata of every document (strong_filter.document_meta, from eval/data): the fixture's own."""
    from evalkit import retrieval_utility as U
    mp = pytest.MonkeyPatch()
    mp.setattr(S, "document_meta", lambda *a: F.meta(snap.ws))
    mp.setattr(U, "SUBSTITUTION", None)
    yield
    mp.undo()


@pytest.fixture(scope="module")
def grown(snap):
    return UC.corpus(K, _g(snap.ws), snap.ref.pool)


def test_corpus_is_the_grown_repository_of_its_size(snap, grown):
    assert grown.k == K and grown.digest == snap.allocation_digest
    n_docs = sum(len(w.base) for w in snap.ws.values())
    assert sum(len(x) for x in grown.siblings.values()) == (K - 1) * n_docs
    assert len(grown.syn_corpus._embeddings) == len(grown.syn_corpus.passages) * DIMS


def test_corpus_does_not_leave_the_pool_setting_behind_or_change_the_setup(snap, monkeypatch):
    monkeypatch.delenv(E.POOL_ENV, raising=False)
    G = _g(snap.ws)
    before = (G["syn"][1], G["reg"][1], len(G["syn"][1].passages))
    UC.corpus(K, G, snap.ref.pool)
    assert E.POOL_ENV not in os.environ and (G["syn"][1], G["reg"][1], len(G["syn"][1].passages)) == before


def test_corpus_x1_holds_the_originals_only(snap):
    g = UC.corpus(1, _g(snap.ws), None)
    assert g.k == 1 and g.siblings == {} and g.digest is None


def test_passages_for_every_stored_version_is_what_the_union_build_gives(snap, grown):
    w = snap.built.world
    checked = 0
    for d, doc in w.documents.items():
        for v in range(1, doc.timeline.version + 1):
            assert UC.passages_for(grown, d, v) == snap.passages_for(d, v), (d, v)
            checked += 1
    assert checked > len(w.documents) and any("+" in d for d in w.documents)


def test_passages_for_a_version_with_no_text_is_none(grown):
    assert UC.passages_for(grown, "nowhere", 1) is None
    d = next(iter(grown.syn_corpus.by_version))[0]
    assert UC.passages_for(grown, d, 99) is None


def test_latest_holds_exactly_one_version_per_document_the_current_one(snap, grown):
    w = snap.built.world
    cur = UC.current_versions(w)
    assert list(cur) == sorted(w.documents) and set(cur) == set(w.documents)
    assert all(v == w.documents[d].timeline.version for d, v in cur.items())
    assert any(w.documents[d].timeline.version > 1 for d in w.documents), "the fixture must hold a document with several versions"
    assert all(UC.passages_for(grown, d, v) for d, v in cur.items())


def test_latest_digest_is_the_same_twice_and_changes_with_the_text_or_the_version(snap, grown):
    f = lambda d, v: UC.passages_for(grown, d, v)  # noqa: E731
    a, b = UC.latest_content_digest(snap.built.world, f), UC.latest_content_digest(snap.built.world, f)
    assert a == b and len(a) == 64
    w = snap.built.world
    d = next(d for d, doc in w.documents.items() if doc.timeline.version > 1)
    assert UC.latest_content_digest(w, lambda dd, v: f(dd, 1) if dd == d else f(dd, v)) != a
    with pytest.raises(ValueError, match="no text"):
        UC.latest_content_digest(w, lambda dd, v: None if dd == d else f(dd, v))


def test_latest_namespace_name():
    assert UC.latest_namespace("snap_x3") == "snap_x3_latest"


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="needs DATABASE_URL (PostgreSQL with pgvector)")
def test_build_latest_in_postgres_one_version_each_and_the_same_digest_twice(snap, grown, tmp_path):
    import psycopg
    f = lambda d, v: UC.passages_for(grown, d, v)  # noqa: E731
    w = snap.built.world
    a = UC.build_latest(w, f, "ucorp", tmp_path / "a")
    b = UC.build_latest(snap.built.world, f, "ucorp", tmp_path / "a")
    try:
        assert a[0] == b[0] == "ucorp_latest" and a[1]["digest"] == b[1]["digest"]  # the wall-clock columns (history.at, versions.created_at) are left out of it
        assert a[1]["tables"] == b[1]["tables"] and a[1]["files"] == b[1]["files"]
        chunks = [v for k, v in a[1]["tables"].items() if k.endswith(".chunks")]
        assert sum(v[0] for v in chunks) == sum(len(UC.passages_for(grown, d, v)) for d, v in UC.current_versions(w).items())
        with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as c:
            assert UC.held_versions(c, a[0]) == UC.current_versions(w)
            with pytest.raises(ValueError, match="holds versions"):  # the check fires on a namespace that keeps two versions
                from docflow.stores.postgres_repository import PostgresRepository
                from docflow.stores.world_store import Writer
                two = PostgresRepository(os.environ["DATABASE_URL"], tmp_path / "two", namespace="ucorp_two")
                try:
                    Writer(two, f).sync(snap.built.world)
                    UC.held_versions(c, "ucorp_two")
                finally:
                    UC.drop_namespace(c, "ucorp_two")
                    two.close()
    finally:
        with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as c:
            UC.drop_namespace(c, "ucorp_latest")


# --- pairs -----------------------------------------------------------------------------------------------------------------------


def _worlds_with_pairs(ws):
    """Source worlds with two questions each; the first asker of a world is its first person, the second `aud` (held alike by every world)."""
    out = {}
    for i, (name, s) in enumerate(ws.items()):
        people = sorted(s.world.users)
        qs = [{"id": f"{name}-q{j}", "doc": sorted(s.base)[0], "workflow": name} for j in range(2)]
        vec = {q["id"]: np.random.default_rng(100 * i + j).standard_normal(DIMS).astype(np.float32) for j, q in enumerate(qs)}
        out[name] = SimpleNamespace(world=s.world, base=s.base, pairs=[(qs[0], people[0]), (qs[0], F.SHARED), (qs[1], people[1])],
                                    question_vector=lambda q, vec=vec: vec[q["id"]], vec=vec)
    return out


def test_pairs_are_every_worlds_sample_under_union_ids_with_their_digest(snap):
    e5 = _worlds_with_pairs(snap.ws)
    ids = union_ids.Ids(*union_ids.conflicts(e5))
    p = UC.pairs(e5, ids)
    assert len(p.pairs) == len(p.world) == len(p.groups) == sum(len(w.pairs) for w in e5.values())
    order = [n for n in S.WORLDS if n in e5]
    assert [n for n in dict.fromkeys(p.world)] == order
    i = 0
    for name in order:
        for (q, u) in e5[name].pairs:
            assert p.pairs[i] == (q, ids.person(name, u)) and p.world[i] == name and p.groups[i] == q["id"]
            assert p.doc_of(q) == q["doc"] and np.array_equal(p.vector_of(q), e5[name].vec[q["id"]])
            i += 1
    assert p.digest == digests.pairs_digest(p.world, [(q["id"], u) for q, u in p.pairs])
    assert p.digest == UC.pairs(e5, ids).digest


def test_pairs_digest_follows_the_union_ids_and_the_pairs(snap):
    e5 = _worlds_with_pairs(snap.ws)
    plain = UC.pairs(e5, union_ids.Ids(set(), set()))
    qualified = UC.pairs(e5, union_ids.Ids({F.SHARED}, set()))
    assert any("@" in u for _, u in qualified.pairs) and plain.digest != qualified.digest
    first = next(iter(e5))
    e5[first].pairs = e5[first].pairs[:-1]
    assert UC.pairs(e5, union_ids.Ids(set(), set())).digest != plain.digest


def test_two_worlds_with_one_question_id_and_two_vectors_are_refused(snap):
    e5 = _worlds_with_pairs(snap.ws)
    a, b = list(e5.values())[:2]
    q = a.pairs[0][0]
    b.pairs = [(q, sorted(b.world.users)[0])]
    b.question_vector = lambda qq: np.ones(DIMS, dtype=np.float32)
    with pytest.raises(ValueError, match="two different vectors"):
        UC.pairs(e5, union_ids.Ids(set(), set()))
