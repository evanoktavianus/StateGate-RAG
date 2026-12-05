"""The merge of the planted-fault runs made one fault to a machine."""

import json

import pytest

from evalkit import merge_faults as mf
from evalkit import planted_faults as pf

WORKFLOWS = ["card1_policy_analysis_simple", "regulation_single"]
EXPECTED = [f for f in pf.FAULTS if f != "m0"]


def clean_control():
    return {"what": "nothing (control)", "tests_failing": {"count": 0, "names": []}, "tests_failing_again": {"count": 0, "names": []}, "caught": None, "replay_disagreements": {w: 0 for w in WORKFLOWS}}


def machine(fault, commit="abc", clean=True, control=None):
    result = {"m0": control or clean_control(), fault: {"what": pf.FAULTS[fault][0], "tests_failing": {"count": 2, "names": ["t"]}, "tests_failing_again": {"count": 2, "names": ["t"]}, "caught": True, "replay_disagreements": {w: 0 for w in WORKFLOWS}}}
    return result, {"commit": commit, "tree_clean": clean, "faults": [fault], "workflows": WORKFLOWS, "paths": 30}


def all_machines(**kw):
    return [machine(f) for f in EXPECTED]


def test_every_fault_once_with_a_clean_control_on_one_commit_is_all_well():
    merged = mf.merge(all_machines(), EXPECTED)
    assert merged["problems"] == [] and list(merged["faults"]) == sorted(EXPECTED, key=lambda f: int(f[1:])) and merged["commit"] == "abc"
    assert all(r["reliable"] for r in merged["faults"].values())


def test_a_machine_that_ran_two_faults_or_none_is_a_problem():
    runs = all_machines()
    two = ({**runs[0][0], EXPECTED[1]: runs[1][0][EXPECTED[1]]}, runs[0][1])
    assert mf.merge([two, *runs[2:]], EXPECTED)["problems"]
    assert mf.merge([({"m0": clean_control()}, runs[0][1]), *runs[1:]], EXPECTED)["problems"]


def test_a_missing_a_doubled_and_an_unknown_fault_are_problems():
    runs = all_machines()
    assert mf.merge(runs[1:], EXPECTED)["problems"]
    assert mf.merge(runs + [runs[0]], EXPECTED)["problems"]
    assert mf.merge(runs, EXPECTED[:-1])["problems"]


def test_a_control_that_is_not_clean_marks_that_fault_unreliable_and_fails_the_merge():
    runs = all_machines()
    dirty = clean_control()
    dirty["tests_failing_again"] = {"count": 1, "names": ["t"]}
    runs[3] = machine(EXPECTED[3], control=dirty)
    merged = mf.merge(runs, EXPECTED)
    assert merged["problems"] and [f for f, r in merged["faults"].items() if not r["reliable"]] == [EXPECTED[3]]
    disagreeing = clean_control()
    disagreeing["replay_disagreements"] = {WORKFLOWS[0]: 1, WORKFLOWS[1]: 0}
    runs[3] = machine(EXPECTED[3], control=disagreeing)
    assert not mf.merge(runs, EXPECTED)["faults"][EXPECTED[3]]["reliable"]


def test_a_mix_of_commits_an_unknown_commit_and_an_unclean_tree_are_problems():
    runs = all_machines()
    assert mf.merge(runs[:-1] + [machine(EXPECTED[-1], commit="def")], EXPECTED)["problems"]
    assert mf.merge(runs[:-1] + [machine(EXPECTED[-1], commit=None)], EXPECTED)["problems"]
    assert mf.merge(runs[:-1] + [machine(EXPECTED[-1], clean=False)], EXPECTED)["problems"]


def test_the_command_reads_the_directories_and_exits_1_on_a_problem(tmp_path, capsys):
    dirs = []
    for i, (result, meta) in enumerate(all_machines()):
        d = tmp_path / f"m{i}"
        d.mkdir()
        (d / "planted_faults.json").write_text(json.dumps(result))
        (d / "planted_meta.json").write_text(json.dumps(meta))
        dirs.append(str(d))
    with pytest.raises(SystemExit) as ok:
        mf.main([*dirs, "--json", str(tmp_path / "merged.json")])
    assert ok.value.code == 0 and json.loads((tmp_path / "merged.json").read_text())["problems"] == []
    with pytest.raises(SystemExit) as bad:
        mf.main(dirs[1:])
    assert bad.value.code == 1 and "PROBLEM" in capsys.readouterr().out


def test_a_cell_the_replay_does_not_catch_fails_the_merge():
    runs = all_machines()
    result, meta = runs[0]
    fault = EXPECTED[0]
    result[fault]["cells"] = {WORKFLOWS[0]: {"verdict": "NOT CAUGHT", "reason": "the fault applies here and the replay noticed nothing"},
                              WORKFLOWS[1]: {"verdict": "not applicable", "reason": "r"}}
    assert any("NOT CAUGHT" in p for p in mf.merge(runs, EXPECTED)["problems"])
    result[fault]["cells"][WORKFLOWS[0]] = {"verdict": "caught", "reason": None}
    assert mf.merge(runs, EXPECTED)["problems"] == []
