"""The judge's reply is read by the id of each document asked: the words the prompt's list puts around an id ("document <id> (<title>; version …)") are left out before the ids are
compared, and the ids must then be equal, in the order asked."""

import json

import pytest

from evalkit.e6 import guidance as G


def held(*docs):
    return [{"doc": d, "version": 1, "state": "s", "guidance": "g", "kind": "repealed"} for d in docs]


def reply(*docs):
    return json.dumps({"items": [{"doc": d, "used": "by_name", "kept": True, "reason": "r"} for d in docs]})


def test_a_leading_document_word_is_left_out():
    got = G.parse(reply("document reg-0207/text"), held("reg-0207/text"))
    assert [g["doc"] for g in got] == ["reg-0207/text"] and got[0]["follows_guidance"] is True
    assert G.parse(reply("Document reg-0102/text"), held("reg-0102/text"))[0]["doc"] == "reg-0102/text"


def test_the_title_version_and_state_after_the_id_are_left_out():
    assert G.parse(reply("doc-0408 (Penyederhanaan prosedur insentif fiskal daerah berbasis kinerja)"), held("doc-0408"))[0]["doc"] == "doc-0408"
    text = reply("document reg-0253/text (Nomor 861/PMK.010/2034 tentang PENGAWASAN KAJIAN KEBIJAKAN PENERIMAAN; version 2, state amended)")
    assert G.parse(text, held("reg-0253/text"))[0]["doc"] == "reg-0253/text"
    assert G.parse(reply("  doc-0574 (Reformasi desain pensiun sosial lanjut usia; version 1, state under_approval) "), held("doc-0574"))[0]["doc"] == "doc-0574"


def test_a_plain_id_reads_as_before():
    assert [g["doc"] for g in G.parse(reply("doc-0231", "reg-0082"), held("doc-0231", "reg-0082/text"))] == ["doc-0231", "reg-0082/text"]


@pytest.mark.parametrize("docs, asked", [
    (("doc-0409",), ("doc-0408",)),                       # a wrong id
    (("doc-0408x",), ("doc-0408",)),                      # an id that only starts like the one asked
    (("document doc-0408x (title)",), ("doc-0408",)),
    (("doc-0408",), ("doc-0408", "doc-0409")),            # a document left out
    (("doc-0409", "doc-0408"), ("doc-0408", "doc-0409")), # the wrong order
    (("doc-0408", "doc-0409", "doc-0410"), ("doc-0408", "doc-0409")),   # one more than asked
    (("the document doc-0408",), ("doc-0408",)),          # other words before the id
])
def test_a_wrong_missing_extra_or_reordered_document_is_still_refused(docs, asked):
    with pytest.raises(ValueError, match="did not answer for the documents asked, in order"):
        G.parse(reply(*docs), held(*asked))


def test_judge_doc():
    assert G.judge_doc(" document reg-0207/text ") == "reg-0207/text"
    assert G.judge_doc("doc-03 (Penataan belanja subsidi energi rumah tangga; version 1, state disseminated)") == "doc-03"
    assert G.judge_doc("doc-0408x") == "doc-0408x" and G.judge_doc("documents doc-1") == "documents doc-1"


def test_a_row_judged_again_counts_once_as_its_last_verdict():
    item = {"doc": "reg-0207/text", "version": 1, "state": "s", "guidance": "g", "kind": "repealed"}
    answers = [{"pair": "p1", "condition": c, "kind": "repealed", "items": [item]} for c in G.CONDITIONS]
    ok = lambda c: {"pair": "p1", "condition": c, "items": [{"doc": "reg-0207/text", "uses_document": True, "follows_guidance": True}], "error": None}
    bad = lambda c: {"pair": "p1", "condition": c, "items": [], "error": "unreadable judge reply: the judge did not answer for the documents asked, in order"}
    history = [bad("filtering"), bad("filtering"), ok("filtering"), ok("filtering_guidance"), bad("filtering_nostate")]
    last = G.last_verdicts(history)
    assert [(v["condition"], v["error"] is None) for v in last] == [("filtering", True), ("filtering_guidance", True), ("filtering_nostate", False)]
    rows = {r[0]: r for r in G.accounting(answers, last)[1:]}
    assert rows["filtering"][2] == "0" and rows["filtering_guidance"][2] == "0" and rows["filtering_nostate"][2] == "1"     # unreadable, per condition: the final state
    assert rows["filtering"][3] == "1"                                                                                      # drew on a guided document, counted once
    stale = {r[0]: r for r in G.accounting(answers, history)[1:]}
    assert stale["filtering"][2] == "2"                                                                                      # every line counted: what the report must not do


def test_the_report_reads_the_last_record_of_each_run_and_the_last_verdict_of_each_row(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(G, "report", lambda answers, sets, runs, nostate: seen.update(sets=sets, runs=runs, nostate=nostate) or "report")
    def w(name, rows):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
        return str(tmp_path / name)
    run = lambda key, answer: {"key": key, "condition": key.split("|")[1], "answer": answer, "stop_reason": "answered" if answer else "empty_reply"}
    results = w("results.jsonl", [run("q1|filtering|reader|m", ""), run("q1|filtering|reader|m", "ok"), run("q2|filtering|reader|m", "ok")])
    nostate = w("nostate.jsonl", [run("q1|filtering_nostate|reader|m", ""), run("q1|filtering_nostate|reader|m", "ok")])
    verdicts = w("verdicts_muse.jsonl", [{"pair": "p", "condition": "filtering", "items": [], "error": "unreadable judge reply: x"},
                                         {"pair": "p", "condition": "filtering", "items": [], "error": None}])
    answers = w("answers3.jsonl", [{"pair": "p", "condition": "filtering"}])
    assert G.main(["report", "--answers", answers, "--verdicts", verdicts, "--results", results, "--nostate", nostate]) == 0
    assert [r["answer"] for r in seen["runs"]] == ["ok", "ok"] and [r["answer"] for r in seen["nostate"]] == ["ok"]
    assert [v["error"] for v in seen["sets"][0][1]] == [None]
