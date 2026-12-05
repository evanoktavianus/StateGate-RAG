"""The loader of the grown E5 repository (evalkit.e5_scale.load_union) on the union fixture's small worlds and a real small pool: x0 loads nothing, the
original rows stay first and unchanged, each generated document has its template's version count, a pool whose MANIFEST does not match is refused, and the
allocation is the union snapshots' and the filtered-search study's (equal digests, equal siblings)."""
import array

import pytest

import union_fixture as F
from docflow.stores.search_index import DIMS
from evalkit import e5_scale as E
from evalkit import retrieval_utility as U
from evalkit.scaling import growth
from evalkit.scaling import strong_filter as S
from evalkit.scaling import union as UN
from test_union import _g

K = 3


@pytest.fixture(scope="module")
def ws():
    return F.worlds()


@pytest.fixture(scope="module")
def pool(ws, tmp_path_factory):
    return F.pool_for(tmp_path_factory.mktemp("pool"), ws, K)


@pytest.fixture()
def env(ws, pool, monkeypatch):
    monkeypatch.setenv(E.POOL_ENV, str(pool.root))
    monkeypatch.setattr(S, "document_meta", lambda *a: F.meta(ws))
    monkeypatch.setattr(U, "SUBSTITUTION", None)
    return _g(ws)


def test_x0_loads_nothing_and_needs_no_pool(env, monkeypatch):
    monkeypatch.setenv(E.POOL_ENV, "/nonexistent")
    before = (env["syn"][1], env["reg"][1])
    E.grow(env, 0)
    assert (env["syn"][1], env["reg"][1]) == before and "growth" not in env


def test_the_original_rows_are_first_and_unchanged_and_each_sibling_has_its_templates_versions(env, ws):
    syn0, reg0 = env["syn"][1], env["reg"][1]
    keep = {id(syn0): (list(syn0.passages), array.array("f", syn0._embeddings)), id(reg0): (list(reg0.passages), array.array("f", reg0._embeddings))}
    E.grow(env, K)
    g = env["growth"]
    assert g.k == K and g.digest and g.pool is not None and g.templates
    for new, old in ((g.syn_corpus, syn0), (g.reg_corpus, reg0)):
        ps, emb = keep[id(old)]
        assert new.passages[:len(ps)] == ps and list(new._embeddings[:len(ps) * DIMS]) == list(emb) and len(new._embeddings) == len(new.passages) * DIMS
    n_docs = sum(len(w.base) for w in ws.values())
    assert sum(len(x) for x in g.siblings.values()) == (K - 1) * n_docs
    for world, xs in g.siblings.items():
        corpus = g.reg_corpus if world == E.REGULATION_WORLD else g.syn_corpus
        for x in xs:
            assert x.versions == ws[world].base[x.template].timeline.version
            assert sorted(v for d, v in corpus.by_version if d == x.id) == list(range(1, x.versions + 1))
            assert g.oracle_texts(x.id, x.versions) == [c for _, c in g.pool.texts(g.pool.rows_of(x.pool_doc, x.versions))]
    assert g.oracle_texts("not-a-sibling", 1) is None


def test_the_allocation_is_the_union_snapshots_and_the_filtered_search_studys(env, ws, pool):
    E.grow(env, K)
    g = env["growth"]
    built = UN.build(ws, K, pool, meta=F.meta(ws))
    sf_templates = S.templates_of(ws, S.unit_ids(ws), F.meta(ws))
    assert g.digest == built.allocation_digest == growth.allocation_digest(sf_templates, pool)
    assert g.templates == sf_templates
    sf = growth.siblings_all(sf_templates, pool, K)
    assert {w: [(x.id, x.pool_doc) for x in xs] for w, xs in g.siblings.items()} == {w: [(x.id, x.pool_doc) for x in xs] for w, xs in sf.items()}
    assert {w: [x.id for x in xs] for w, xs in g.siblings.items()} == {w: [x.id for x in xs] for w, xs in built.siblings.items()}


def test_a_pool_whose_manifest_does_not_match_its_files_is_refused(env, pool, monkeypatch, tmp_path):
    import shutil
    bad = tmp_path / "bad"
    shutil.copytree(pool.root, bad)
    data = bytearray((bad / "embeddings.f32").read_bytes())
    data[0] ^= 1
    (bad / "embeddings.f32").write_bytes(bytes(data))
    monkeypatch.setenv(E.POOL_ENV, str(bad))
    with pytest.raises(growth.PoolError, match="sha256"):
        E.grow(env, K)
    assert "growth" not in env


def test_a_size_beyond_the_pool_is_refused(env):
    with pytest.raises(UN.UnionError, match="serves up to"):
        E.grow(env, K + 1)


def test_x1_opens_no_pool_unless_the_substitution_control_asks(env, monkeypatch, pool):
    monkeypatch.setenv(E.POOL_ENV, "/nonexistent")
    E.grow(env, 1)
    g = env["growth"]
    assert g.digest is None and g.siblings == {} and g.pool is None
    monkeypatch.setenv(E.POOL_ENV, str(pool.root))
    env.pop("growth")
    env["pool_needed"] = True
    E.grow(env, 1)
    g = env["growth"]
    assert g.digest is None and g.siblings == {} and g.pool is not None and g.templates


def test_the_substitution_control_runs_on_what_the_loader_gives_at_x1(env, ws, monkeypatch):
    env["pool_needed"] = True
    E.grow(env, 1)
    sub = E.Substitution(env)
    pairs = [(wf, p) for wf, w in env["syn"][0].items() for p in list(w.users)[:2]]
    out = sub.prepare(pairs)
    assert out["askers"] == len(pairs) and out["replaced_documents"] > 0 and out["readable_passages_checked"] > 0
