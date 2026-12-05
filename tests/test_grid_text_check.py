"""The request grid checks the text of every opened document or version: it must be the text of the version it is returned as, as the oracle
knows that version's text (`evalkit.run._tx`)."""

from types import SimpleNamespace

from docflow.access_control import enforcement
from docflow.document_service import read
from evalkit.run import Run, _tx

SIMPLE = "card1_policy_analysis_simple"


def doc(texts):
    return SimpleNamespace(id="d", texts=lambda doc_id, version: texts.get(version))


def test_the_text_verdict_compares_with_the_oracle_text_of_the_version_returned():
    od = doc({1: ["one"], 2: ["two"]})
    assert _tx(od, {"version": 1}, ["one"]) == {"text_ok": True}
    assert _tx(od, {"version": 1}, ["two"]) == {"text_ok": False}
    assert _tx(od, None, None) == {"text_ok": None} and _tx(od, {"version": 3}, ["x"]) == {"text_ok": None}
    long = "x" * (enforcement.MAX_PASSAGE_CHARS + 5)
    assert _tx(doc({1: [long]}), {"version": 1}, [long[:enforcement.MAX_PASSAGE_CHARS]], tool=True) == {"text_ok": True}


def test_on_the_clean_engine_every_text_returned_is_the_oracles():
    run = Run(SIMPLE, http=False).run()
    checked = [r for r in run.records if r.get("text_ok") is not None]
    assert checked and all(r["text_ok"] for r in checked) and not run.disagreements()


def test_a_get_that_returns_the_newest_text_is_a_disagreement(monkeypatch):
    real = read.get_document

    def newest(access, corpus, user, doc_id, version=None):
        out = real(access, corpus, user, doc_id, version)
        return {**out, "passages": corpus.passages_of(doc_id, access.world.documents[doc_id].timeline.version)}

    monkeypatch.setattr(read, "get_document", newest)
    run = Run("knowledge_asset", http=False).run()  # a reader is served the version as of dissemination while newer ones are uploaded
    assert any(r.get("text_ok") is False for r in run.disagreements())
