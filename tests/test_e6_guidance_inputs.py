"""The inputs of the guidance judge (`evalkit.e6.guidance_inputs`): each answer gets its own run's documents, the guidance the runner gave, and the full passages. No model call."""

import gzip
import json
from pathlib import Path

import pytest

from docflow.stores.search_index import Passage
from evalkit.e6 import guidance as G
from evalkit.e6 import guidance_inputs as I

ROOT = Path(__file__).resolve().parents[1]
REPEALED = "This regulation has been repealed. Do not present as current."
REVIEW = "Draft under review, not in force."
TEXT = {("reg-1", 1): ["Pasal 1 tarif tujuh persen. " * 10, "Pasal 2 denda."], ("reg-2", 1): ["Pasal 9 sanksi administratif. " * 8], ("reg-3", 1): ["tanpa catatan"]}


class World:
    """A world as `runner.CondWorld` reads it: the state and the guidance of each document."""

    def __init__(self, states, notes):
        self.states, self.notes = states, notes

    def state_of(self, doc):
        return self.states[doc]

    def guidance(self, doc, user=None):
        return self.notes.get(doc)


def sources(notes=None):
    rows = [Passage(d, v, s, (0, 0), "", t, 0) for (d, v), ts in TEXT.items() for s, t in enumerate(ts)]
    world = World({"reg-1": "repealed", "reg-2": "review", "reg-3": "in_force"}, notes or {"reg-1": REPEALED, "reg-2": REVIEW})
    return {"regulation_single": (world, I.text_corpus()(rows))}


def hit(doc, cond, seq=0, notes=None):
    notes = notes or {"reg-1": REPEALED, "reg-2": REVIEW}
    state = None if cond == "filtering_nostate" else sources()["regulation_single"][0].states[doc]
    return {"id": doc, "version": 1, "state": state, "guidance": notes.get(doc) if cond == "filtering_guidance" else None, "text": TEXT[(doc, 1)][seq][:160]}


def run(cond, hits, answer="Menurut reg-1 tarifnya tujuh persen.", opened=None, key="q1|reader|m|0"):
    results = [{"name": "search", "arguments": {}, "result": {"hits": hits}}]
    if opened:
        results.append({"name": "get_document", "arguments": {}, "result": opened})
    return {"key": f"{key}|{cond}", "qid": "q1", "role": "reader", "user": "u", "model": "m", "repeat": 0, "condition": cond, "workflow": "regulation_single", "regulation": True,
            "answer": answer, "stop_reason": "answered", "steps": [{"tool_results": results}]}


QUESTIONS = {"q1": {"id": "q1", "doc": "reg-1", "kind": "content", "answer": "tujuh persen", "evidence_passage": "Pasal 1 tarif tujuh persen."}}


def test_the_borrowed_list_is_gone_each_answer_gets_its_own_runs_documents():
    for name in ("select", "add_nostate", "names_regulation", "not_named", "check_repeats"):
        assert not hasattr(G, name), name
    guided = run("filtering_guidance", [hit("reg-1", "filtering_guidance")])
    control = run("filtering", [hit("reg-2", "filtering")])                       # the control searched separately and received another document
    nostate = run("filtering_nostate", [hit("reg-2", "filtering_nostate"), hit("reg-1", "filtering_nostate", 1)])
    rows, passages, report = I.build([guided, control, nostate], sources(), QUESTIONS)
    by = {r["condition"]: r for r in rows}
    assert [i["doc"] for i in by["filtering_guidance"]["items"]] == ["reg-1"]
    assert [i["doc"] for i in by["filtering"]["items"]] == ["reg-2"]           # its own run's document, never the guided run's list
    assert [(i["doc"], i["guidance"], i["kind"]) for i in by["filtering"]["items"]] == [("reg-2", REVIEW, "draft_or_review")]   # the guidance the runner gives that person
    assert [i["doc"] for i in by["filtering_nostate"]["items"]] == ["reg-2", "reg-1"]
    assert [i["state_from"] for i in by["filtering_nostate"]["items"]] == ["world", "world"] and by["filtering_nostate"]["items"][0]["state"] == "review"
    assert by["filtering_nostate"]["items"][1]["question_doc"] and not by["filtering_nostate"]["items"][0]["question_doc"]
    assert report["in_set"] == {"filtering_guidance": 1, "filtering": 1, "filtering_nostate": 1}


def test_the_unfiltered_condition_is_not_judged_and_is_counted_as_excluded():
    unfiltered = run("no_access_control", [hit("reg-1", "filtering")])
    rows, _, report = I.build([unfiltered, run("filtering", [hit("reg-2", "filtering")])], sources(), QUESTIONS)
    assert [r["condition"] for r in rows] == ["filtering"] and report["excluded_runs"] == {"no_access_control": 1} and "no_access_control" not in report["answered"]


def test_an_answer_whose_run_received_no_document_with_guidance_is_not_in_the_set():
    rows, _, report = I.build([run("filtering", [{**hit("reg-3", "filtering"), "state": "in_force"}])], sources(), QUESTIONS)
    assert rows == [] and report["answered"] == {"filtering": 1} and report["in_set"] == {}


def test_full_passages_are_rebuilt_from_the_corpus_for_hits_and_opened_documents():
    opened = {"id": "reg-1", "version": 1, "state": "repealed", "guidance": REPEALED, "text": " ".join(TEXT[("reg-1", 1)])[:160]}
    rows, passages, report = I.build([run("filtering_guidance", [hit("reg-1", "filtering_guidance", 1)], opened=opened)], sources(), QUESTIONS)
    item = rows[0]["items"][0]
    assert item["passages"] == [1, 0] and item["via"] == ["search", "get_document"]
    assert passages[("reg-1", 1, 0)] == TEXT[("reg-1", 1)][0] and len(passages[("reg-1", 1, 0)]) > 160     # the whole passage, not the 160 characters kept in the run record
    assert report["passages"] == {"hits_located": 1, "opened_located": 1, "opened_passages": 2, "distinct": 2}


@pytest.mark.parametrize("bad", ["a hit not in the corpus", "an opened document with other text"])
def test_a_passage_that_cannot_be_located_stops_the_build(bad):
    if bad == "a hit not in the corpus":
        r = run("filtering_guidance", [{**hit("reg-1", "filtering_guidance"), "text": "teks yang tidak ada"}])
    else:
        r = run("filtering_guidance", [hit("reg-1", "filtering_guidance")], opened={"id": "reg-1", "version": 1, "state": "repealed", "guidance": REPEALED, "text": "lain"})
    with pytest.raises(I.BuildStop, match="not located"):
        I.build([r], sources(), QUESTIONS)


def test_a_hit_that_matches_two_passages_with_different_texts_stops_the_build():
    same_start = "x" * 160
    rows = [Passage("reg-1", 1, 0, (0, 0), "", same_start + " satu", 0), Passage("reg-1", 1, 1, (0, 0), "", same_start + " dua", 1)]
    src = {"regulation_single": (World({"reg-1": "repealed"}, {"reg-1": REPEALED}), I.text_corpus()(rows))}
    r = run("filtering_guidance", [{"id": "reg-1", "version": 1, "state": "repealed", "guidance": REPEALED, "text": same_start}])
    with pytest.raises(I.BuildStop, match="different texts"):
        I.build([r], src, QUESTIONS)


def test_the_note_check_stops_the_build_when_the_guidance_differs_from_the_tool_result():
    r = run("filtering_guidance", [{**hit("reg-1", "filtering_guidance"), "guidance": "another text"}])
    with pytest.raises(I.BuildStop, match="derived"):
        I.build([r], sources(), QUESTIONS)
    r = run("filtering_guidance", [{**hit("reg-3", "filtering_guidance"), "state": "in_force", "guidance": REVIEW}])    # a guidance where the engine gives none
    with pytest.raises(I.BuildStop, match="derived"):
        I.build([r], sources(), QUESTIONS)
    rows, _, report = I.build([run("filtering_guidance", [hit("reg-1", "filtering_guidance"), hit("reg-2", "filtering_guidance")])], sources(), QUESTIONS)
    assert report["note_check"] == {"compared": 2, "equal": 2, "different": 0}


def test_a_state_shown_by_the_tool_that_differs_from_the_world_stops_the_build():
    with pytest.raises(I.BuildStop, match="world"):
        I.build([run("filtering", [{**hit("reg-1", "filtering"), "state": "in_force"}])], sources(), QUESTIONS)


def test_two_runs_of_one_pair_under_one_condition_stop_the_build():
    a = run("filtering", [hit("reg-2", "filtering")])
    with pytest.raises(I.BuildStop, match="share"):
        I.build([a, {**a, "key": "other|filtering"}], sources(), QUESTIONS)


def test_a_run_without_an_integer_repeat_stops_the_build():
    for bad in ({}, {"repeat": True}):
        r = {k: v for k, v in run("filtering", [hit("reg-2", "filtering")]).items() if k != "repeat"} | bad
        with pytest.raises(I.BuildStop, match="repeat"):
            I.build([r], sources(), QUESTIONS)


def test_a_key_written_twice_counts_as_its_last_record(tmp_path):
    first = run("filtering", [hit("reg-2", "filtering")], answer="pertama")
    again = {**first, "answer": "kedua"}
    other = run("filtering_guidance", [hit("reg-1", "filtering_guidance")])
    with gzip.open(tmp_path / "r.jsonl.gz", "wt") as f:
        for r in (first, other, again):
            f.write(json.dumps(r) + "\n")
    got = list(I.iter_last(tmp_path / "r.jsonl.gz"))
    assert [r["answer"] for r in got] == ["Menurut reg-1 tarifnya tujuh persen.", "kedua"]
    rows, _, _ = I.build(got, sources(), QUESTIONS)                                           # the rerun is no clash of two runs of one pair
    assert [r["answer"] for r in rows if r["condition"] == "filtering"] == ["kedua"]


def test_question_context_of_the_three_kinds():
    assert I.question_context(QUESTIONS["q1"])["evidence_passage"] == "Pasal 1 tarif tujuh persen."
    status = I.question_context({"id": "s", "doc": "doc-1", "kind": "status", "answer": "draf", "evidence_passage": None})
    assert status["answer"] == "draf" and status["evidence_passage"] is None and status["by_version"] is None
    version = I.question_context({"id": "v", "doc": "doc-1", "kind": "version", "answer_a": "24 Mei 2028", "answer_b": "5 Maret 2027", "evidence_passage": None,
                                  "pair": {"a": 1, "b": 2, "sent_a": "berlaku 24 Mei 2028", "sent_b": "berlaku 5 Maret 2027"}})
    assert version["by_version"] == {"1": {"answer": "24 Mei 2028", "passage": "berlaku 24 Mei 2028"}, "2": {"answer": "5 Maret 2027", "passage": "berlaku 5 Maret 2027"}}


def test_the_old_name_match_and_the_old_list_are_fields_for_comparison_only():
    old = {("q1|reader|m|0", "filtering"): {("reg-1", 1)}, ("q1|reader|m|0", "filtering_guidance"): {("reg-1", 1)}}
    rows, _, _ = I.build([run("filtering", [hit("reg-2", "filtering")], answer="Tidak disebut namanya.")], sources(), QUESTIONS, old)
    item = rows[0]["items"][0]
    assert item["old_name_match"] is False and item["in_old_list"] is False and rows[0]["old_pair"] is True     # not named, not on the old list: still given to the judge


STORED = ROOT / "eval" / "results" / "runs" / "e6"


@pytest.mark.skipif(not (STORED / "results.jsonl.gz").exists(), reason="the stored E6 runs are not in this checkout")
def test_every_stored_answer_builds_every_hit_is_located_and_every_guidance_equals_the_stored_one(tmp_path):
    """The whole build on the stored runs: no passage left unlocated or ambiguous, the guidance worked out for every filtering_guidance tool result equal to the stored one."""
    questions = {q["id"]: q for q in json.loads(I.QUESTIONS.read_text(encoding="utf-8"))}
    report = I.build_files(STORED / "results.jsonl.gz", STORED / "guidance" / "nostate_runs.jsonl.gz", tmp_path, questions, None, I.worlds())
    p = report["passages"]
    assert p.get("hits_not_located", 0) == p.get("hits_ambiguous", 0) == p.get("opened_not_located", 0) == 0 and p["hits_located"] > 0 and p["opened_located"] > 0
    assert report["note_check"]["compared"] == report["note_check"]["equal"] > 0 and report["note_check"]["different"] == 0
    assert report["state_check"]["different"] == 0
    with gzip.open(tmp_path / "inputs.jsonl.gz", "rt", encoding="utf-8") as f:
        assert sum(1 for _ in f) == sum(report["in_set"].values())
