"""The expected answer of a version question when the asker reads a version outside the compared pair: the value in that version's aligned sentence, read from the corpus."""

from docflow.stores.search_index import Corpus

from evalkit import retrieval_utility as U


def corpus_of(*versions):
    c = Corpus([], __import__("array").array("f"))
    for v, text in versions:
        c.add("d", v, [text], None)
    return c


Q = {"kind": "version", "doc": "d", "answer_a": "10%", "answer_b": "12%", "pair": {"a": 1, "b": 2, "sent_a": "Pasal 5. Denda keterlambatan sebesar 10% per bulan dari tagihan yang belum dibayar.", "sent_b": "Pasal 5. Denda keterlambatan sebesar 12% per bulan dari tagihan yang belum dibayar."}}


def test_a_version_in_the_pair_keeps_its_answer_and_a_third_version_with_the_same_value_gets_answer_b():
    c = corpus_of((1, "Pasal 5. Denda keterlambatan sebesar 10% per bulan dari tagihan yang belum dibayar."), (2, "Pasal 5. Denda keterlambatan sebesar 12% per bulan dari tagihan yang belum dibayar."), (3, "Bab 1. Pasal 5. Denda keterlambatan sebesar 12% per bulan dari tagihan yang belum dibayar. Pasal 6."))
    assert U.expected(Q, c, 1) == "10%" and U.expected(Q, c, 2) == "12%"
    assert U.expected(Q, c, 3) == "12%"


def test_a_third_version_with_a_third_value_gets_that_value_and_an_unfound_one_gets_none():
    c = corpus_of((3, "Bab 1. Pasal 5. Denda keterlambatan sebesar 15% per bulan dari tagihan yang belum dibayar. Pasal 6."))
    assert U.expected(Q, c, 3) == "15%"
    assert U.expected(Q, corpus_of((3, "Isi lain sama sekali.")), 3) is None


def test_a_content_question_is_unchanged():
    assert U.expected({"kind": "content", "answer": "41,7%"}, corpus_of(), 2) == "41,7%"


def test_the_two_version_questions_whose_third_version_holds_a_third_value_get_that_value():
    import json
    from pathlib import Path

    import pytest

    root = Path(__file__).resolve().parents[1]
    if not (root / "eval/data/regulations/chunks.jsonl").exists():
        pytest.skip("the regulation corpus is not in this checkout")
    questions = {q["id"]: q for q in json.loads((root / "eval/data/questions/questions.json").read_text())}
    corpus = Corpus.load(root / "eval/data/regulations", embeddings=False)
    assert U.norm(U.expected(questions["v1310"], corpus, 3)) == "2,5% per bulan"                         # the pair holds 2,0% and 0,5%
    assert U.norm(U.expected(questions["v1316"], corpus, 3)) == "direktorat pengelolaan risiko keuangan negara"   # the pair holds Pembiayaan Syariah and Surat Utang Negara
    assert U.expected(questions["v1310"], corpus, 1) == "2,0% per bulan" and U.expected(questions["v1310"], corpus, 2) == "0,5% per bulan"


def test_a_value_only_in_the_other_version_is_stale_and_a_value_in_the_served_version_is_not():
    c = corpus_of((1, "Denda sebesar 10% per bulan."), (2, "Denda sebesar 12% per bulan."), (3, "Denda sebesar 12% per bulan, bukan 10%a."))
    q = {"kind": "version", "doc": "d", "answer_a": "10%", "answer_b": "12%"}
    assert U.stale_values(q, c, 1) == ["12%"] and U.stale_values(q, c, 2) == ["10%"]
    assert U.stale_values(q, c, 3) == ["10%"]                                  # "10%a" does not hold the token 10%: a match must end at a non-word character
    assert U.stale_values({"kind": "content", "answer": "x"}, c, 1) == []
    assert U.whole("12%", "denda 12% per") and not U.whole("2%", "denda 12% per") and not U.whole("12", "denda 120% per")


def test_the_stale_value_line_counts_only_passages_of_another_version_of_the_target_document():
    from types import SimpleNamespace as P

    hit = lambda doc, version, text: (1.0, P(doc=doc, version=version, content=text))
    assert U.stale_in_top([hit("d", 2, "Denda 12% per bulan")], "d", 1, ["12%"])            # another version of the target holds the value
    assert not U.stale_in_top([hit("x", 2, "Denda 12% per bulan")], "d", 1, ["12%"])        # another document holding the same token is not a stale value
    assert not U.stale_in_top([hit("d", 1, "Denda 12% per bulan")], "d", 1, ["12%"])        # the served version itself
    assert not U.stale_in_top([hit("d", 2, "Denda 12% per bulan")], "d", 1, [])             # no stale value: the value is also in the served version
    assert not U.stale_in_top([hit("d", 2, "Denda 120% per bulan")], "d", 1, ["12%"])       # a whole token only
