"""The oracle reads the texts of the set's versions from the data files itself (evalkit.oracle.texts), not from the system's index. A
signature is given to the system over the system's texts; the oracle checks it against the files' texts. So the two agree while the index
holds the files' passages in their order, and an index that changes a version's passages (here: their order) makes every oracle that replays
a signed document refuse that step."""

from pathlib import Path

import pytest

from evalkit import corpus as C
from evalkit import known as K
from evalkit.oracle.texts import FileTexts, file_texts

ROOT = Path(__file__).parent.parent
WF = "card7_official_document"


@pytest.fixture(scope="module")
def setup():
    corpus, manifest = K.load(ROOT / "eval/data/documents", ROOT / "eval/data/same_topic_memos")
    return corpus, C.build(manifest, corpus, workflows=[WF])


def test_the_oracle_s_texts_are_the_files_and_the_set_s_corpus_holds_the_same(setup):
    corpus, _ = setup
    texts = file_texts()
    keys = set(corpus.by_version)
    assert keys and keys == set(texts._texts)
    for doc, version in keys:
        assert texts(doc, version) == corpus.texts(doc, version), (doc, version)
    assert texts("no-such-document", 1) is None


def test_the_reader_orders_a_version_s_passages_by_their_number(tmp_path):
    (tmp_path / "chunks.jsonl").write_text('{"doc": "d", "version": 1, "seq": 1, "content": "second"}\n{"doc": "d", "version": 1, "seq": 0, "content": "first"}\n')
    assert FileTexts([tmp_path])("d", 1) == ["first", "second"]


def _signed(b):
    """A document of the workflow whose history holds a signature over a version of two passages or more."""
    world = b.worlds[WF]
    for doc in world.documents.values():
        signed = [e for e in doc.timeline.entries if e[0] == "evidence"]
        if signed and any(len(world.texts(doc.id, v) or []) >= 2 for v in range(1, doc.timeline.version + 1)):
            return doc.id
    raise AssertionError("no signed document with a version of two passages")


def _oracles(b, doc_id):
    """The four places that replay a document of the set through the oracle: E5's known answers, E6's context leaks, E7's world and the
    concurrency rig. Each raises ValueError when the oracle refuses a step of the document."""
    from evalkit.e6.context_leaks import Oracle
    from evalkit.e7.world import WfOracle

    people = {}
    for sp in b.specs.values():
        people.update(sp.people)
    e6 = Oracle.__new__(Oracle)
    e6.b, e6._wf, e6._doc = b, {}, {}
    return {"known": lambda: K._oracle_doc(b, WF, doc_id), "e6": lambda: e6._oracle_doc(WF, doc_id),
            "e7": lambda: WfOracle(b, WF)._od(doc_id)}


@pytest.mark.parametrize("place", ["known", "e6", "e7"])
def test_each_oracle_replays_the_set_s_signed_documents(setup, place):
    _, b = setup
    _oracles(b, _signed(b))[place]()


NAMES = {"known": "E5 known answers", "e6": "E6 context leaks", "e7": "E7 world"}


@pytest.mark.parametrize("place", ["known", "e6", "e7"])
def test_each_oracle_refuses_a_signature_over_passages_the_system_reordered(setup, place, monkeypatch):
    _, b = setup
    doc_id = _signed(b)
    world = b.worlds[WF]
    held = world.texts
    monkeypatch.setattr(world, "texts", lambda d, v: None if held(d, v) is None else list(reversed(held(d, v))))
    with pytest.raises(ValueError, match=rf"the oracle refuses a step of \S+ \({NAMES[place]}\)"):
        _oracles(b, doc_id)[place]()


def test_e7_s_world_is_built_and_its_oracle_replays_every_document_of_a_workflow_that_signs():
    """E7 builds one world per workflow over the base corpus (the texts a signer is given); its oracle replays each document, signed
    ones included."""
    from evalkit.e7.world import Shared

    sh = Shared(only=[WF])
    o = sh.oracle[WF]
    for doc in sorted(o.b.placed):
        o._od(doc)
    assert o.b.placed and any(e[0] == "evidence" for d in sh.worlds[WF].documents.values() for e in d.timeline.entries)


def _rows_of(b, doc_id):
    """The manifest row of one document, as the concurrency source makes it, and the people of its world."""
    from evalkit.concurrency.source import E5Source

    rows = E5Source(None, None, None)._make_rows(b)
    people = {}
    for sp in b.specs.values():
        people.update(sp.people)
    return [r for r in rows if r["doc"] == doc_id], people


def test_the_concurrency_oracle_replays_the_set_s_signed_document_from_its_manifest_row_and_agrees_with_the_system_s_signatures(setup):
    """The concurrency oracle binds each signature step to the digest of the text FILES (never to the system's texts): it replays the signed document from its
    manifest row, and the signature the system holds over its own texts has the same digest."""
    from evalkit.concurrency.rig import OracleWorld

    _, b = setup
    doc_id = _signed(b)
    rows, people = _rows_of(b, doc_id)
    orc = OracleWorld.from_manifest(rows, people)
    assert orc.signature_problems(b.worlds[WF]) == []
    assert any(e[0] == "evidence" for e in b.worlds[WF].documents[doc_id].timeline.entries)


def test_the_concurrency_oracle_finds_a_signature_over_passages_that_the_text_files_hold_in_another_order(setup, tmp_path):
    """The reordering is planted in what the oracle reads: the text file of the signed document with the numbers of its passages swapped (first with last).
    The oracle's digest of the signed version is then not the digest the system's signature holds, and the check at the start names the document."""
    import gzip
    import json

    from evalkit.concurrency.rig import OracleWorld
    from evalkit.concurrency.source import DATA

    _, b = setup
    doc_id = _signed(b)
    world = b.worlds[WF]
    rows, people = _rows_of(b, doc_id)
    assert len(rows) == 1
    src = DATA / rows[0]["text_file"]
    planted = tmp_path / "chunks.jsonl"
    lines = [json.loads(l) for l in (gzip.open(src, "rt", encoding="utf-8") if src.suffix == ".gz" else open(src, encoding="utf-8")) if l.strip()]
    mine = [r for r in lines if r["doc"] == doc_id]
    by_version = {}
    for r in mine:
        by_version.setdefault(int(r["version"]), []).append(r)
    for rs in by_version.values():
        seqs = sorted(int(r["seq"]) for r in rs)
        swap = {seqs[0]: seqs[-1], seqs[-1]: seqs[0]}
        for r in rs:
            r["seq"] = swap.get(int(r["seq"]), int(r["seq"]))
    planted.write_text("\n".join(json.dumps(r) for r in mine) + "\n", encoding="utf-8")
    rows[0] = {**rows[0], "text_file": str(planted)}  # DATA / an absolute path is that path
    assert OracleWorld.from_manifest([{**rows[0], "text_file": rows[0]["text_file"]}], people).signature_problems(world), "the reordered files were not found out"
    clean, people = _rows_of(b, doc_id)
    assert OracleWorld.from_manifest(clean, people).signature_problems(world) == []
