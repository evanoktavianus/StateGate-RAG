"""One definition of the mutation score (evalkit.mutate.DEFINITION, score_of): evalkit.report counts exactly as evalkit.mutate writes it, crash kills in
the score, harness faults left out and counted; an older file with unclassed crashes is refused."""

import json

import pytest

from evalkit import mutate, report


def mut_file(tmp_path, wf="w_test"):
    records = [{"hash": "k1", "op": "o", "desc": "d", "status": "killed", "killed_by_suite": True, "killed_by_crash": False, "killed": True},
               {"hash": "s1", "op": "o", "desc": "d", "status": "survived", "killed_by_suite": False, "killed_by_crash": False, "killed": False},
               {"hash": "c1", "op": "o", "desc": "d", "status": "crashed", "killed_by_suite": False, "killed_by_crash": True, "killed": True}]
    crashed = [{"hash": "c1", "op": "o", "desc": "d", "crash": "boom", "crash_class": "crash_kill"},
               {"hash": "f1", "op": "o", "desc": "d", "crash": "boom", "crash_class": "harness_fault"}]
    s = mutate.score_of(records, crashed)
    total = {"judged": 2, "crash_kills": 1, "harness_faults": 1, "killed_by_suite": 1, "killed": s["killed"], "denominator": s["denominator"], "score": s["score"],
             "definition": mutate.DEFINITION}
    d = {"workflow": wf, "records": records, "crashed": crashed, "total": total, "total_mutants": 9, "sample_size": 4, "sampled": True,
         "baseline_reps": [["k1", "c1"], ["c1"]]}
    (tmp_path / f"mut-{wf}.json").write_text(json.dumps(d))
    (tmp_path / f"{wf}.json").write_text(json.dumps({"records": [], "summary": {}}))
    return d


def test_the_score_counts_crash_kills_and_leaves_out_harness_faults(tmp_path):
    d = mut_file(tmp_path)
    assert mutate.score_of(d["records"], d["crashed"]) == {"killed": 2, "denominator": 3, "score": 0.667}


def test_report_counts_as_mutate_writes(tmp_path):
    d = mut_file(tmp_path)
    a = report.adjusted(d, "w_test")
    assert (a["judged"], a["killed"], a["score"]) == (d["total"]["denominator"], d["total"]["killed"], d["total"]["score"]) == (3, 2, 0.667)
    assert a["definition"] == mutate.DEFINITION and (a["crash_kills"], a["harness_faults"]) == (1, 1)
    assert [s["hash"] for s in a["survivors"]] == ["s1"]  # a crash kill is not a survivor
    row = report.per_workflow_row(tmp_path, "w_test")
    assert (row["mutants"], row["killed"], row["mutation_score"], row["crash_kills"], row["harness_faults"]) == (3, 2, 0.667, 1, 1)


def test_planted_an_older_file_with_unclassed_crashes_is_refused(tmp_path):
    d = mut_file(tmp_path)
    d["crashed"] = [{"hash": "c1", "crash": "boom"}]
    with pytest.raises(SystemExit, match="not classed"):
        report.adjusted(d, "w_test")


def test_an_older_file_without_crashes_counts_as_before(tmp_path):
    records = [{"hash": "a", "killed_by_suite": True}, {"hash": "b", "killed_by_suite": False}]
    assert mutate.score_of(records, []) == {"killed": 1, "denominator": 2, "score": 0.5}
