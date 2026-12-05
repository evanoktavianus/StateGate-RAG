"""The oracle check of E5 on the real build (the committed corpus, question set and placement): for questions spread over the whole set,
working documents and regulations, the engine's visible set of every asker equals the independent oracle's, and every result of the
access-controlled arm lies inside it. Planted: an engine that lets one asker find one document more is stopped."""

import pytest

from evalkit import datasha
from evalkit import e5_scale as S
from evalkit import retrieval_utility as U


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    if missing := datasha.required_problems():   # the real build reads the joined vectors
        pytest.skip("the data is not set up: " + "; ".join(missing))
    saved = dict(U.G)
    U.setup()
    ids = U.spread(40)
    pairs = S.distinct_askers(U.G, ids, U.askers)
    yield ids, pairs
    U.G.clear()
    U.G.update(saved)


def test_engine_and_oracle_agree_and_every_result_is_inside(real):
    ids, pairs = real
    assert {w for w, _ in pairs} >= {S.REGULATION_WORLD} and len({w for w, _ in pairs}) > 2
    sets, report = S.oracle_sets(U.G, pairs)
    assert report["askers"] == report["askers_engine_equals_oracle"] == len(pairs)
    U.G["oracle_sets"] = sets
    try:
        parts = [U.one_checked(i) for i in ids]
    finally:
        del U.G["oracle_sets"]
    out = S.verdict(sum(p[1] for p in parts), [x for p in parts for x in p[2]], report)
    assert out["results_outside"] == 0 and out["results_checked"] > 1000


def test_planted_an_engine_that_shows_one_hidden_document_is_stopped(real, monkeypatch):
    ids, pairs = real
    world_name, person = next(p for p in pairs if p[0] != S.REGULATION_WORLD)
    world = U.G["syn"][0][world_name]
    seen = world.visible(person, for_search=True)
    hidden = next(d for d in sorted(world.documents) if d not in seen)
    real_visible = world.visible

    def leaky(user, for_search=False):
        v = real_visible(user, for_search=for_search)
        return {**v, hidden: 1} if user == person else v

    monkeypatch.setattr(world, "visible", leaky)
    with pytest.raises(S.Stop) as e:
        S.oracle_sets(U.G, pairs)
    assert e.value.report["askers_differing"] == 1 and e.value.report["differences"][0]["engine_only"][0][0] == hidden


def _sibling_growth(pairs):
    """A small grown repository on the real build: one generated document for each of a few templates of one working-document world and of
    the regulation world, each holding its template's texts and vectors under its own id (versions 1 .. the template's current version)."""
    from docflow.stores.search_index import DIMS
    from evalkit.oracle.texts import file_texts
    from evalkit.scaling.growth import Sibling

    wf, person = next(p for p in pairs if p[0] != S.REGULATION_WORLD)
    world = U.G["syn"][0][wf]
    seen = world.visible(person, for_search=True)
    shown = sorted(d for d in world.documents if d in seen)[:2]
    hidden = sorted(d for d in world.documents if d not in seen)[:2]
    reg_world = U.G["reg"][0]
    regs = sorted(reg_world.documents)[:3]
    sibs = {wf: [Sibling(f"{t}+1", t, 1, f"g-{i}", world.documents[t].timeline.version) for i, t in enumerate(shown + hidden)],
            S.REGULATION_WORLD: [Sibling(f"{t}+1", t, 1, f"r-{i}", reg_world.documents[t].timeline.version) for i, t in enumerate(regs)]}
    own: dict = {}
    files = file_texts()
    for w, corpus in ((wf, U.G["syn"][1]), (S.REGULATION_WORLD, U.G["reg"][1])):
        for s in sibs[w]:
            for v in range(1, s.versions + 1):
                rows = corpus.by_version[(s.template, v)]
                texts = [corpus.passages[i].content for i in rows]
                vecs = [list(corpus._embeddings[i * DIMS:(i + 1) * DIMS]) for i in rows]
                corpus.add(s.id, v, texts, vecs)
                own[(s.id, v)] = texts
    texts = lambda d, v: list(own[(d, v)]) if (d, v) in own else files(d, v)
    return wf, person, shown, hidden, S.Grown(2, U.G["syn"][1], U.G["reg"][1], sibs, "test", oracle_texts=texts)


def test_generated_documents_have_their_own_oracle_documents_and_a_planted_engine_fault_on_one_is_stopped(real, monkeypatch):
    ids, pairs = real
    wf, person, shown, hidden, g = _sibling_growth(pairs)
    monkeypatch.setattr(S, "LOADER", lambda k, G: g)
    S.grow(U.G, 2)
    try:
        oracle = S.Oracle(U.G)
        o = oracle.visible(wf, person)
        assert all(f"{t}+1" in o for t in shown) and not any(f"{t}+1" in o for t in hidden)
        assert oracle._gen and all(od.id.endswith("+1") for od in oracle._gen.values())   # built by the oracle's interpreter, not by readable_at
        sets, report = S.oracle_sets(U.G, pairs, oracle)
        assert report["askers_engine_equals_oracle"] == len(pairs)

        class Leaky(S.Grown):   # planted: the engine side lets the asker find the generated document of a template they may not read
            def readable(self, world, vis):
                out = super().readable(world, vis)
                return {**out, f"{hidden[0]}+1": 1} if world == wf else out

        bad = Leaky(**{f: getattr(g, f) for f in ("k", "syn_corpus", "reg_corpus", "siblings", "digest", "oracle_texts", "cell_of")})
        U.G["growth"] = bad
        with pytest.raises(S.Stop) as e:
            S.oracle_sets(U.G, pairs, S.Oracle(U.G))
        assert any(x["engine_only"] == [(f"{hidden[0]}+1", 1)] for x in e.value.report["differences"])
        c = S.Checker({**sets, (wf, person): {**sets[(wf, person)]}})
        q = next(q for q in U.G["questions"] if q["workflow"] == wf and q["kind"] != "status")
        c(q, person, {"hybrid": [(1.0, type("P", (), {"doc": f"{hidden[0]}+1", "version": 1})())]})
        assert c.outside and c.checked == 1
    finally:
        U.G.pop("growth", None)
