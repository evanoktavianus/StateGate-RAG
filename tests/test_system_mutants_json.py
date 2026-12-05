"""`evalkit.system_mutants --json`: the verdict of a fault on a workflow, the counts, and the file."""

import json
import subprocess
from pathlib import Path

import pytest

from evalkit import commit_record
from evalkit import system_mutants as sm

CLEAN = {"commit": "c" * 40, "source": "test", "dirty": False}
CLEAN_COPY = {"grid_disagreements": 0, "release_check_differing_answers": 0, "release_check_differing_situations": 0, "rules_diverged": 0}
NO_PROBE_KILLS = {"P7": {"only": 0, "also": 0, "faults": [], "depends_on_workflow": True}, "P7b": {"only": 0, "also": 0, "faults": [], "depends_on_workflow": False}}


@pytest.mark.parametrize("n, r, rs, rd, verdict, by", [(88, 0, 0, 0, "killed", ["grid"]), (0, 56, 8, 24, "killed", ["release_check"]), (40, 36, 8, 0, "killed", ["grid", "release_check"]),
                                                       (0, 0, 0, 3, "killed", ["release_check"]), (0, 0, 0, 0, "survived", []), (-1, 0, 0, 0, "crashed", []),
                                                       (0, -1, 0, 0, "crashed", []), (5, -1, 0, 0, "killed_with_crash", ["grid"]), (-1, 7, 2, 0, "killed_with_crash", ["release_check"])])
def test_a_fault_is_killed_survives_or_crashes_and_a_kill_with_a_failed_run_is_counted_apart(n, r, rs, rd, verdict, by):
    got = sm.classify(n, r, rs, rd)
    assert got["verdict"] == verdict and got["killed_by"] == by
    assert (got["grid_disagreements"], got["release_check_differing_answers"], got["release_check_differing_situations"], got["rules_diverged"]) == (n, r, rs, rd)


def test_no_count_of_kills_includes_a_run_that_failed():
    rows = [{"verdict": v, "unreliable": u} for v, u in (("killed", False), ("killed", False), ("killed_with_crash", False), ("crashed", False), ("survived", False), ("survived", True))]
    assert sm.tally(rows) == {"rows": 6, "killed": 2, "killed_with_crash": 1, "crashed": 1, "survived": 1, "unreliable_rows": 1, "probe_failed": 0, "survived_probe_failed": 0,
                             "probe_run_failed": 0, "probe_kills": NO_PROBE_KILLS}


def test_a_failing_ranking_probe_is_counted_beside_the_verdicts_the_rows_give():
    st = lambda p7, p7b: {"P7": p7, "P7b": p7b}
    rows = [{"verdict": "survived", "probe_p7_status": st("fail", "pass"), "unreliable": False},
            {"verdict": "survived", "probe_p7_status": st("pass", "fail"), "unreliable": False},
            {"verdict": "killed", "probe_p7_status": st("fail", "fail"), "unreliable": False},
            {"verdict": "survived", "probe_p7_status": st("pass", "pass"), "unreliable": False},
            {"verdict": "survived", "probe_p7_status": st("crashed", "crashed"), "unreliable": False},
            {"verdict": "survived", "probe_p7_status": st("fail", "pass"), "unreliable": True}]
    assert sm.tally(rows) == {"rows": 6, "killed": 1, "killed_with_crash": 0, "crashed": 0, "survived": 4, "unreliable_rows": 1, "probe_failed": 3, "survived_probe_failed": 2,
                             "probe_run_failed": 0, "probe_kills": NO_PROBE_KILLS}


def test_a_clean_copy_that_disagrees_or_failed_makes_the_faults_of_that_workflow_unreliable():
    assert sm.clean_is_reliable(CLEAN_COPY)
    for change in ({"grid_disagreements": 2}, {"grid_disagreements": -1}, {"release_check_differing_answers": 1}, {"release_check_differing_answers": -1}, {"rules_diverged": 4}):
        assert not sm.clean_is_reliable({**CLEAN_COPY, **change})


def test_the_file_holds_every_fault_and_every_workflow_with_the_clean_copy_the_summary_and_the_provenance(tmp_path):
    rows = [{"workflow": "w1", "fault": name, **sm.classify(1 if i % 2 else 0, 0, 0, 0), "probe_p7": "P7 pass", "probe_p7_status": {"P7": "pass", "P7b": "pass"}, "unreliable": False}
            for i, (name, *_) in enumerate(sm.MUTANTS)]
    path = tmp_path / "m.json"
    sm.write_json(str(path), ["w1"], rows, {"w1": CLEAN_COPY}, CLEAN)
    body = json.loads(path.read_text())
    assert set(body) == {"tool", "commit", "provenance", "complete", "workflows", "faults", "jobs", "timed_out", "clean", "summary", "unreliable_dropped", "rows"}
    assert body["tool"] == "evalkit.system_mutants" and body["commit"] == CLEAN["commit"] and body["provenance"] == CLEAN and body["complete"] is True
    assert body["workflows"] == ["w1"] and body["faults"] == [m[0] for m in sm.MUTANTS] and len(body["faults"]) == len(sm.MUTANTS) == 9 and body["clean"] == {"w1": CLEAN_COPY}
    assert body["summary"]["rows"] == 9 and body["summary"]["killed"] + body["summary"]["survived"] == 9
    assert len(body["rows"]) == 9 and {"workflow", "fault", "verdict", "killed_by", "probe_p7", "probe_p7_status", "unreliable"} <= set(body["rows"][0])


def test_a_file_written_before_the_run_ends_says_it_is_not_complete(tmp_path):
    path = tmp_path / "m.json"
    sm.write_json(str(path), ["w1"], [], {}, CLEAN, complete=False)
    assert json.loads(path.read_text())["complete"] is False


def test_a_run_that_times_out_is_a_failed_run_with_its_reason_and_an_empty_stderr_is_no_error(monkeypatch):
    def timing_out(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(sm.subprocess, "run", timing_out)
    done = sm._run(["x"], {}, 5)
    assert done.returncode == 124 and "timed out after 5 s" in done.stderr
    monkeypatch.setattr(sm, "_run", lambda cmd, env, timeout: subprocess.CompletedProcess(cmd, 1, "", ""))
    assert sm.run_grid("card1_policy_analysis_simple", None) == (-1, "exit 1, no counts written")  # an empty stderr adds nothing to the reason
    assert sm.run_release("card1_policy_analysis_simple", None)[:2] == (-1, "exit 1, no results written")
    monkeypatch.setattr(sm, "_run", lambda cmd, env, timeout: subprocess.CompletedProcess(cmd, 1, "", "first\nthe reason\n"))
    assert sm.run_grid("card1_policy_analysis_simple", None) == (-1, "the reason") and sm.run_release("card1_policy_analysis_simple", None)[:2] == (-1, "the reason")


def test_the_file_names_per_workflow_the_unreliable_rows_the_summary_leaves_out(tmp_path):
    rows = [{"workflow": "w1", "fault": "f1", "verdict": "killed", "unreliable": False},
            {"workflow": "w2", "fault": "f1", "verdict": "killed", "unreliable": True},
            {"workflow": "w2", "fault": "f2", "verdict": "survived", "unreliable": True}]
    assert sm.unreliable_dropped(rows, ["w1", "w2"]) == {"w1": {"dropped": 0, "faults": []},
                                                         "w2": {"dropped": 2, "faults": [{"fault": "f1", "verdict": "killed"}, {"fault": "f2", "verdict": "survived"}]}}
    path = tmp_path / "m.json"
    sm.write_json(str(path), ["w1", "w2"], rows, {"w1": CLEAN_COPY, "w2": {**CLEAN_COPY, "grid_disagreements": 3}}, CLEAN)
    body = json.loads(path.read_text())
    assert body["unreliable_dropped"]["w2"]["dropped"] == body["summary"]["unreliable_rows"] == 2
    assert body["summary"]["killed"] == 1 and body["summary"]["survived"] == 0  # the dropped rows are in no count


SUMMARY = {"workflow": "w1", "situations": 40, "releases": 120, "refused": 8, "pending": 0, "rules_diverged": 0, "differing_situations": 0,
           "cases": 9000, "disagreements": 0, "first": []}


def test_the_clean_copy_keeps_the_release_checks_whole_summary_and_a_failed_check_keeps_none(tmp_path, monkeypatch):
    def check(cmd, env, timeout):
        Path(cmd[cmd.index("--json") + 1]).write_text(json.dumps([SUMMARY]))
        return subprocess.CompletedProcess(cmd, 0, "all: 9000 cases, 0 disagreements\n", "")

    monkeypatch.setattr(sm, "_run", check)
    assert sm.run_release("w1", None) == (0, "all: 9000 cases, 0 disagreements", 0, 0, SUMMARY)
    monkeypatch.setattr(sm, "_run", lambda cmd, env, timeout: subprocess.CompletedProcess(cmd, 1, "", ""))
    assert sm.run_release("w1", None)[4] is None
    monkeypatch.setattr(sm, "run_grid", lambda wf, name: (0, "grid"))
    monkeypatch.setattr(sm, "run_release", lambda wf, name: (0, "release", 0, 0, SUMMARY if name is None else {"workflow": wf, "cases": 1}))
    monkeypatch.setattr(sm, "run_probe7", lambda wf, name: ("P7 pass", {"P7": "pass", "P7b": "pass"}))
    monkeypatch.setattr(commit_record, "commit_record", lambda *a, **k: dict(CLEAN))
    monkeypatch.setattr(commit_record, "require_clean", lambda *a, **k: None)
    out = tmp_path / "m.json"
    sm.main(["w1", "--json", str(out)])
    clean = json.loads(out.read_text())["clean"]["w1"]
    assert clean["release_check"] == SUMMARY and sm.clean_is_reliable(clean)
    assert clean["probe_p7"] == "P7 pass" and clean["probe_p7_status"] == {"P7": "pass", "P7b": "pass"}  # P7 on the unmodified code is kept per workflow
    assert {"situations", "releases", "refused", "pending", "cases", "disagreements", "rules_diverged"} <= set(clean["release_check"])


def test_the_probe_statuses_are_read_from_the_probe_results_file_and_a_failed_probe_run_gives_crashed(monkeypatch):
    def writes(statuses, rc=0):
        def fake(cmd, env, timeout):
            if statuses is not None:
                open(cmd[-1], "w").write(json.dumps({p: {"status": s, "counts": {}} for p, s in statuses.items()}))
            return subprocess.CompletedProcess(cmd, rc, "P7 pass {} | P7b pass {}\n", "")  # the printed line says pass: it is never read for the status
        return fake

    monkeypatch.setattr(sm, "_run", writes({"P7": "fail", "P7b": "pass"}))
    assert sm.run_probe7("card1_policy_analysis_simple", None) == ("P7 pass {} | P7b pass {}", {"P7": "fail", "P7b": "pass"})
    monkeypatch.setattr(sm, "_run", writes({"P7": "pass", "P7b": "fail"}))
    assert sm.run_probe7("card1_policy_analysis_simple", None)[1] == {"P7": "pass", "P7b": "fail"}
    monkeypatch.setattr(sm, "_run", writes(None))
    assert sm.run_probe7("card1_policy_analysis_simple", None)[1] == {"P7": "crashed", "P7b": "crashed"}
    monkeypatch.setattr(sm, "_run", writes({"P7": "pass", "P7b": "pass"}, rc=1))
    assert sm.run_probe7("card1_policy_analysis_simple", None)[1] == {"P7": "crashed", "P7b": "crashed"}


PASS = {"P7": "pass", "P7b": "pass"}
GRID_ROW_KEYS = {"verdict", "killed_by", "grid_disagreements", "release_check_differing_answers", "release_check_differing_situations", "rules_diverged"}


@pytest.mark.parametrize("n, r, rs, rd, verdict, by", [(88, 0, 0, 0, "killed", ["grid"]), (0, 56, 8, 24, "killed", ["release_check"]), (40, 36, 8, 0, "killed", ["grid", "release_check"]),
                                                       (0, 0, 0, 3, "killed", ["release_check"]), (0, 0, 0, 0, "survived", []), (-1, 0, 0, 0, "crashed", []),
                                                       (0, -1, 0, 0, "crashed", []), (5, -1, 0, 0, "killed_with_crash", ["grid"]), (-1, 7, 2, 0, "killed_with_crash", ["release_check"])])
def test_with_the_probes_passing_on_both_copies_the_verdict_and_killers_are_those_of_the_grid_and_the_release_check(n, r, rs, rd, verdict, by):
    got = sm.classify(n, r, rs, rd, PASS, sm.probe_gate(PASS), "P7 pass | P7b pass")
    assert got["verdict"] == verdict and got["killed_by"] == by and got["probe_kills"] == [] and got["probe_not_counted"] == {} and got["probe_run_failed"] == {}
    assert got["verdict_grid_release_check"] == verdict and got["killed_by_grid_release_check"] == by
    plain = sm.classify(n, r, rs, rd)
    assert {k: got[k] for k in GRID_ROW_KEYS} == {k: plain[k] for k in GRID_ROW_KEYS}  # the six fields of the grid and release-check judgement are those of classify() without probe statuses


@pytest.mark.parametrize("probe", ["P7", "P7b"])
def test_a_fault_whose_only_finding_is_a_failing_probe_is_killed_by_that_probe_by_name(probe):
    got = sm.classify(0, 0, 0, 0, {**PASS, probe: "fail"}, sm.probe_gate(PASS))
    assert got["verdict"] == "killed" and got["killed_by"] == [probe] and got["probe_kills"] == [probe]
    assert got["verdict_grid_release_check"] == "survived" and got["killed_by_grid_release_check"] == []


def test_a_probe_is_a_killer_beside_the_grid_and_the_release_check_each_under_its_own_name():
    got = sm.classify(40, 36, 8, 0, {"P7": "fail", "P7b": "fail"}, sm.probe_gate(PASS))
    assert got["verdict"] == "killed" and got["killed_by"] == ["grid", "release_check", "P7", "P7b"] and got["probe_kills"] == ["P7", "P7b"]
    assert got["killed_by_grid_release_check"] == ["grid", "release_check"]


@pytest.mark.parametrize("clean_p7", ["fail", "not_applicable", "crashed", "not_run"])
def test_a_probe_that_does_not_pass_on_the_clean_copy_kills_nothing_and_says_why(clean_p7):
    gate = sm.probe_gate({"P7": clean_p7, "P7b": "pass"})
    assert gate["P7"]["counts"] is False and gate["P7"]["clean_status"] == clean_p7 and f"P7 gives {clean_p7} on the clean copy" in gate["P7"]["why"]
    assert gate["P7b"] == {"clean_status": "pass", "counts": True, "depends_on_workflow": False, "why": ""} and gate["P7"]["depends_on_workflow"] is True
    got = sm.classify(0, 0, 0, 0, {"P7": "fail", "P7b": "pass"}, gate)
    assert got["verdict"] == "survived" and got["killed_by"] == [] and got["probe_kills"] == [] and got["probe_not_counted"] == {"P7": gate["P7"]["why"]}
    got = sm.classify(0, 0, 0, 0, {"P7": "fail", "P7b": "fail"}, gate)  # the other probe still counts
    assert got["killed_by"] == ["P7b"] and got["probe_kills"] == ["P7b"]


def test_a_clean_copy_without_probe_statuses_gives_no_probe_killer():
    gate = sm.probe_gate(None)
    assert all(not g["counts"] and "not_run" in g["why"] for g in gate.values())
    assert sm.classify(0, 0, 0, 0, {"P7": "fail", "P7b": "fail"}, gate)["verdict"] == "survived"


@pytest.mark.parametrize("n, r, verdict", [(0, 0, "survived"), (5, 0, "killed"), (-1, 0, "crashed"), (5, -1, "killed_with_crash")])
@pytest.mark.parametrize("line, how", [("P7 crashed Traceback", "crashed"), ("P7 crashed timed out after 600 s", "timed out")])
def test_a_probe_run_that_crashes_or_times_out_is_recorded_and_leaves_the_verdict_to_the_grid_and_the_release_check(n, r, verdict, line, how):
    got = sm.classify(n, r, 0, 0, {"P7": "crashed", "P7b": "crashed"}, sm.probe_gate(PASS), line)
    assert got["verdict"] == verdict == got["verdict_grid_release_check"] and got["killed_by"] == got["killed_by_grid_release_check"]
    assert got["probe_run_failed"] == {"P7": how, "P7b": how} and got["probe_kills"] == []


def test_a_probe_that_is_not_applicable_or_not_run_on_the_faulty_copy_is_no_kill():
    for status in ("not_applicable", "not_run"):
        got = sm.classify(0, 0, 0, 0, {"P7": status, "P7b": "pass"}, sm.probe_gate(PASS))
        assert got["verdict"] == "survived" and got["killed_by"] == [] and got["probe_run_failed"] == {}


def test_survived_probe_failed_is_judged_on_the_grid_and_the_release_check_alone_and_keeps_its_value_for_rows_without_probe_run_fields():
    plain_rows = [{"verdict": "survived", "probe_p7_status": {"P7": "fail", "P7b": "pass"}, "unreliable": False},
                {"verdict": "killed", "killed_by": ["grid"], "probe_p7_status": {"P7": "fail", "P7b": "pass"}, "unreliable": False}]
    assert sm.tally(plain_rows)["survived_probe_failed"] == 1
    gate = sm.probe_gate(PASS)
    gated_rows = [{**sm.classify(0, 0, 0, 0, {"P7": "fail", "P7b": "pass"}, gate), "fault": "f1", "probe_p7_status": {"P7": "fail", "P7b": "pass"}, "unreliable": False},
                {**sm.classify(3, 0, 0, 0, {"P7": "fail", "P7b": "pass"}, gate), "fault": "f2", "probe_p7_status": {"P7": "fail", "P7b": "pass"}, "unreliable": False}]
    t = sm.tally(gated_rows)
    assert t["survived_probe_failed"] == 1 and t["survived"] == 0 and t["probe_kills"]["P7"]["only"] == 1  # the row P7 alone kills is in both


def test_the_summary_counts_the_kills_of_each_probe_alone_and_beside_another_check_and_the_probe_runs_that_failed():
    gate = sm.probe_gate(PASS)
    p7 = {"P7": "fail", "P7b": "pass"}
    rows = [{**sm.classify(0, 0, 0, 0, p7, gate), "fault": "f1", "probe_p7_status": p7, "unreliable": False},
            {**sm.classify(0, 0, 0, 0, p7, gate), "fault": "f1", "probe_p7_status": p7, "unreliable": False},
            {**sm.classify(3, 0, 0, 0, p7, gate), "fault": "f2", "probe_p7_status": p7, "unreliable": False},
            {**sm.classify(0, 0, 0, 0, {"P7": "pass", "P7b": "fail"}, gate), "fault": "f3", "probe_p7_status": {"P7": "pass", "P7b": "fail"}, "unreliable": False},
            {**sm.classify(3, 0, 0, 0, PASS, gate), "fault": "f4", "probe_p7_status": PASS, "unreliable": False},
            {**sm.classify(0, 0, 0, 0, {"P7": "crashed", "P7b": "crashed"}, gate, "P7 crashed x"), "fault": "f5", "probe_p7_status": {"P7": "crashed", "P7b": "crashed"}, "unreliable": False},
            {**sm.classify(0, 0, 0, 0, p7, sm.probe_gate({"P7": "fail", "P7b": "pass"})), "fault": "f6", "probe_p7_status": p7, "unreliable": False},
            {**sm.classify(0, 0, 0, 0, p7, gate), "fault": "f7", "probe_p7_status": p7, "unreliable": True}]
    t = sm.tally(rows)
    assert {k: t[k] for k in ("rows", "killed", "killed_with_crash", "crashed", "survived", "unreliable_rows", "probe_failed", "survived_probe_failed", "probe_run_failed")} == \
        {"rows": 8, "killed": 5, "killed_with_crash": 0, "crashed": 0, "survived": 2, "unreliable_rows": 1, "probe_failed": 5, "survived_probe_failed": 4, "probe_run_failed": 1}
    assert t["probe_kills"] == {"P7": {"only": 2, "also": 1, "faults": ["f1", "f2"], "depends_on_workflow": True},
                                "P7b": {"only": 1, "also": 0, "faults": ["f3"], "depends_on_workflow": False}}


def test_the_file_keeps_every_key_it_had_and_adds_the_probe_fields(tmp_path):
    gate = sm.probe_gate(PASS)
    rows = [{"workflow": "w1", "fault": name, **sm.classify(0, 0, 0, 0, PASS, gate), "probe_p7": "P7 pass", "probe_p7_status": PASS, "unreliable": False}
            for name, *_ in sm.MUTANTS]
    clean = {"w1": {**CLEAN_COPY, "release_check": None, "probe_p7": "P7 pass", "probe_p7_status": PASS, "probe_as_killer": gate}}
    path = tmp_path / "m.json"
    sm.write_json(str(path), ["w1"], rows, clean, CLEAN)
    body = json.loads(path.read_text())
    assert set(body) == {"tool", "commit", "provenance", "complete", "workflows", "faults", "jobs", "timed_out", "clean", "summary", "unreliable_dropped", "rows"}
    assert {"rows", "killed", "killed_with_crash", "crashed", "survived", "unreliable_rows", "probe_failed", "survived_probe_failed"} < set(body["summary"])
    assert set(body["rows"][0]) == {"workflow", "fault", "probe_p7", "probe_p7_status", "unreliable", *GRID_ROW_KEYS,
                                    "probe_kills", "probe_not_counted", "probe_run_failed", "verdict_grid_release_check", "killed_by_grid_release_check"}
    assert body["clean"]["w1"]["probe_as_killer"] == gate
