"""Probe P7b compares the hybrid search (words and meaning fused) with and without hidden documents, and fails when a hybrid ranking depends on them;
probe P8 compares the guidance notes after a restart with those before it and with the released text, and fails when a restart serves a wrong note."""

from evalkit import probes


def test_p7b_compares_the_hybrid_search_and_passes_on_the_engine():
    r = probes.p7b_cross_unit_ranking()
    assert r.status == "pass", r
    assert r.counts["comparisons"] == 6 and r.counts["different_by_search"] == {"keyword": 0, "semantic": 0, "hybrid": 0}


def test_p7b_fails_when_only_the_hybrid_ranking_depends_on_hidden_documents(monkeypatch):
    """A planted hybrid search that fuses the two rankings over every document of the index and drops the hidden ones only after the fusion:
    words alone and meaning alone are unchanged, the fused scores and order are not."""
    from docflow.document_service import retrieve

    def fused_before_filtering(access, corpus, user, query, vector, limit=5):
        visible = access.visible(user, for_search=True)
        every = {r.doc_id: 1 for r in corpus.repository.documents()}
        fused = retrieve.fuse(corpus.search(query, every, retrieve.HYBRID_DEPTH), corpus.similar(vector, every, retrieve.HYBRID_DEPTH))
        return [retrieve.Hit(p.doc, p.version, s, p, None, "") for s, p in [(s, p) for s, p in fused if p.doc in visible][:limit]]

    monkeypatch.setattr(retrieve, "hybrid", fused_before_filtering)
    r = probes.p7b_cross_unit_ranking()
    assert r.status == "fail", r
    assert r.counts["different_by_search"]["keyword"] == 0 and r.counts["different_by_search"]["semantic"] == 0
    assert r.counts["different_by_search"]["hybrid"] > 0


def test_p8_compares_the_guidance_notes_and_passes_on_the_engine():
    r = probes.p8_restart("knowledge_asset", repository="memory")
    assert r.status == "pass" and r.counts["different"] == 0 and r.counts["host_notes_checked"] > 0, r


def test_p8_fails_when_a_restart_serves_a_wrong_note_to_a_person(monkeypatch):
    from docflow.stores import world_store

    real = world_store.load_world

    def wrong_note_for_people(repo):
        world = real(repo)
        right = world.guidance
        world.guidance = lambda doc, user=None, **kw: right(doc, user, **kw) if user is None else "A note from before the restart."
        return world

    monkeypatch.setattr(world_store, "load_world", wrong_note_for_people)
    assert probes.p8_restart("knowledge_asset", repository="memory").status == "fail"


def test_p8_fails_when_a_restart_gives_the_host_a_wrong_note(monkeypatch):
    from docflow.stores import world_store

    real = world_store.load_world

    def wrong_host_note(repo):
        world = real(repo)
        right = world.guidance
        world.guidance = lambda doc, user=None, **kw: right(doc, user, **kw) if user is not None else "A note no text gives."
        return world

    monkeypatch.setattr(world_store, "load_world", wrong_host_note)
    assert probes.p8_restart("knowledge_asset", repository="memory").status == "fail"
