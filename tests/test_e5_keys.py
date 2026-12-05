"""The stable keys of the E5 numbers: `numbers` of retrieval_utility (per condition) and of e5_stats, the CSV files, and RETRIEVAL_UTILITY_KEYS.md / E5_STATS_KEYS.md that document every key pattern."""

import array
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from docflow.stores.search_index import DIMS, Corpus

from evalkit import numbers_out as N
from evalkit import retrieval_utility as U

DOC = Path(U.__file__).with_name("RETRIEVAL_UTILITY_KEYS.md")
ASKERS = ("same unit", "another unit of the same organization", "another organization", "outsider", "outside the unit")
PLACE = {**{c: "{condition}" for c in U.CONDITIONS}, **{g: "{group}" for g in U.GROUPS}, **{f: "{form}" for f in U.FORMS}, **{m: "{mode}" for m in U.MODES}, **{m: "{metric}" for m in U.METRICS},
         **{N.slug(a.split(":")[0]): "{asker}" for a in ASKERS}, "content": "{kind}", "version": "{kind}", "k": "{stat}", "n": "{stat}", "share": "{stat}"}


def row(i, regulation, form, mode, asker="same unit", kind="content", hidden=None, stale=None, evidence=True, passages=(10, 10)):
    r = {"id": f"q{i}", "kind": kind, "regulation": regulation, "workflow": "w", "asker": asker, "form": form, "role": "question", "mode": mode, "evidence_scored": evidence,
         "visible_passages": passages[0], "scope_passages": passages[1]}
    for k in U.KS:
        v = (i + k) % 2 == 0
        r.update({f"doc_recall@{k}": v, f"doc_precision@{k}": v / k, f"doc_recall_readable@{k}": v, f"doc_precision_readable@{k}": v / k})
        if evidence:
            r.update({f"evidence_recall@{k}": v, f"evidence_precision@{k}": v / k, f"evidence_recall_readable@{k}": v, f"evidence_precision_readable@{k}": v / k})
    if hidden is not None:
        r["hidden_in_top10"] = hidden
    if stale is not None and kind == "version":
        r["stale_value_in_top10"] = stale
    return r


def synthetic(with_flags=True, passages=(10, 10)):
    rows = [row(i, reg, form, mode, asker=ASKERS[i % 5], kind="version" if i % 3 == 0 else "content", hidden=(i % 4 == 0) if with_flags else None, stale=(i % 2 == 0) if with_flags else None, passages=passages)
            for i in range(12) for reg in (False, True) for form in U.FORMS for mode in U.MODES]
    return {"condition": "every_version", "alignment": {}, "rows": rows, "questions": 14, "status_not_scored": 2, "seconds": 1.0}


def test_the_key_patterns_of_the_numbers_equal_the_patterns_in_the_md():
    got = set()
    for cond in U.CONDITIONS:
        got |= N.patterns(U.numbers(synthetic(with_flags=cond != "access_control"), cond), PLACE)
    got |= N.patterns(U.numbers({**synthetic(), "rows": [{k: v for k, v in r.items() if k not in ("visible_passages", "scope_passages")} for r in synthetic()["rows"]]}, "newest_version"), PLACE)
    assert got - N.documented(DOC) == set(), "keys that RETRIEVAL_UTILITY_KEYS.md does not list"
    assert N.documented(DOC) - got == set(), "patterns listed in RETRIEVAL_UTILITY_KEYS.md that no key has"


def test_the_numbers_are_the_means_counts_and_medians_of_the_rows():
    n = U.numbers(synthetic(passages=(7, 40)), "every_version")
    base = "e5.every_version"
    assert (n[f"{base}.n_questions"], n[f"{base}.n_status_questions_not_scored"], n[f"{base}.n_questions_scored"], n[f"{base}.n_rows"]) == (14, 2, 12, 12 * 2 * 2 * 3)
    assert n[f"{base}.n_question_asker_pairs"] == 12 and n[f"{base}.askers.same_unit.n_question_asker_pairs"] == 3 and n[f"{base}.kind.version.n_questions"] == 4
    c = f"{base}.cell.working_documents.original.hybrid"
    assert n[f"{c}.n_rows"] == 12 and n[f"{c}.n_questions"] == 12 and n[f"{c}.doc_recall@5"] == 0.5 and n[f"{c}.doc_precision@5"] == pytest.approx(0.1) and n[f"{c}.evidence_recall_readable@10"] == 0.5
    assert (n[f"{c}.hidden_in_top10.k"], n[f"{c}.hidden_in_top10.n"], n[f"{c}.hidden_in_top10.share"]) == (3, 12, 0.25)
    assert (n[f"{c}.stale_value_in_top10.k"], n[f"{c}.stale_value_in_top10.n"]) == (2, 4)      # version questions only: q0, q3, q6, q9, of which q0 and q6 are even
    assert n[f"{base}.scope.all.median_visible_passages"] == 7.0 and n[f"{base}.scope.regulations.median_scope_passages"] == 40.0 and n[f"{base}.scope.all.n_question_asker_pairs"] == 12


def test_a_missing_flag_metric_or_passage_count_is_null_with_a_reason_and_no_value_is_nan():
    res = synthetic(with_flags=False)
    res["rows"] = [{k: v for k, v in r.items() if k not in ("visible_passages", "scope_passages")} for r in res["rows"]]
    n = U.numbers(res, "access_control")
    c = "e5.access_control.cell.regulations.paraphrase.keyword"
    assert n[f"{c}.hidden_in_top10.share"] is None and n[f"{c}.hidden_in_top10.n"] == 0 and n[f"{c}.hidden_in_top10.share.reason"]
    assert n["e5.access_control.scope.all.median_visible_passages"] is None and n["e5.access_control.scope.all.median_visible_passages.reason"]
    res = synthetic()
    res["rows"] = [r for r in res["rows"] if r["mode"] != "keyword"]
    n = U.numbers(res, "every_version")
    assert n["e5.every_version.cell.all.original.keyword.doc_recall@5"] is None and n["e5.every_version.cell.all.original.keyword.n_rows"] == 0
    for k, v in n.items():
        assert v is None or isinstance(v, (bool, int, float, str)) and not (isinstance(v, float) and not math.isfinite(v)), k
        if v is None:
            assert n[k + ".reason"], k
    with pytest.raises(ValueError):
        U.numbers(res, "latest")


def test_write_numbers_next_to_a_stored_file_and_the_cli_reads_the_condition(tmp_path):
    p = tmp_path / "utility-latest.json"
    p.write_text(json.dumps(synthetic()))
    U.main(["--numbers", str(p)])          # the condition is in the file
    j = json.loads((tmp_path / "utility-latest_numbers.json").read_text())["numbers"]
    assert [r["key"] for r in csv.DictReader((tmp_path / "utility-latest_numbers.csv").open())] == list(j) and j["e5.every_version.n_rows"] == 144
    old = {k: v for k, v in synthetic().items() if k != "condition"}
    p.write_text(json.dumps(old))
    with pytest.raises(SystemExit):
        U.main(["--numbers", str(p)])
    U.main(["--numbers", str(p), "--condition", "newest_version"])
    assert "e5.newest_version.n_rows" in json.loads((tmp_path / "utility-latest_numbers.json").read_text())["numbers"]


def vec(i):
    v = [0.0] * DIMS
    v[i] = 1.0
    return v


@pytest.fixture()
def fake(monkeypatch):
    """One asker who may read d1 v1 and d2 v1; the corpus also holds d1 v2 (the document's current version) and d3."""
    c = Corpus([], array.array("f"))
    c.add("d1", 1, ["alpha beta evidence", "gamma"], [vec(0), vec(1)])
    c.add("d1", 2, ["alpha beta changed", "gamma"], [vec(2), vec(3)])
    c.add("d2", 1, ["delta alpha"], [vec(4)])
    c.add("d3", 1, ["epsilon", "alpha zeta"], [vec(5), vec(6)])
    docs = {d: SimpleNamespace(timeline=SimpleNamespace(version=v)) for d, v in (("d1", 2), ("d2", 1), ("d3", 1))}
    world = SimpleNamespace(visible=lambda user, for_search=False: {"d1": 1, "d2": 1}, documents=docs)
    q = {"id": "q1", "kind": "content", "workflow": "w", "doc": "d1", "text": "alpha beta", "answer": "evidence", "paraphrases": ["alpha"]}
    monkeypatch.setattr(U, "G", {"questions": [q], "vec": {("q1", "question"): vec(0), ("q1", "paraphrase.0"): vec(0)}, "syn": ({"w": world}, c, {}), "reg": (None, None, {})})
    monkeypatch.setattr(U, "askers", lambda q_: [("same unit", "u", world, c)])
    monkeypatch.setenv("DOCFLOW_STORE", "memory")  # the world here is a stand-in, not a World: the rows are checked on the corpus, whatever DATABASE_URL says
    U._NEWEST.clear()
    U._ALL.clear()
    yield q
    U._NEWEST.clear()
    U._ALL.clear()


def test_every_row_holds_the_passages_the_asker_may_read_and_the_passages_the_search_scored(fake, monkeypatch):
    rows = U.one(0)
    assert {(r["visible_passages"], r["scope_passages"]) for r in rows} == {(3, 3)}                # access control: the scope is what the asker may read
    monkeypatch.setattr(U, "NO_FILTER", True)
    assert {(r["visible_passages"], r["scope_passages"]) for r in U.one(0)} == {(3, 7)}           # every version of every document
    monkeypatch.setattr(U, "NO_FILTER", False)
    monkeypatch.setattr(U, "LATEST_ONLY", True)
    assert {(r["visible_passages"], r["scope_passages"]) for r in U.one(0)} == {(3, 5)}           # d1 v2, d2 v1, d3 v1
