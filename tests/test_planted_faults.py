"""The planted faults: each applies to the host as it is, and a run from inside a planted copy uses the planted code."""

from __future__ import annotations

from pathlib import Path

import pytest

from evalkit import planted_faults as pf

ROOT = Path(__file__).resolve().parent.parent


def test_every_fault_applies_once_to_the_host_and_parses():
    source = (ROOT / pf.HOST).read_text(encoding="utf-8")
    for name in pf.FAULTS:
        text = pf.planted_text(source, name)
        assert text.rstrip().endswith(f"{pf.MARKER} {name}")
        assert (text.removesuffix(f"\n{pf.MARKER} {name}\n") == source) == (name == "m0")
    assert source.count("with self.world.reading():") > 1 and "with self.world.reading():" not in pf.planted_text(source, "m9")


def test_a_fault_whose_text_is_not_in_the_host_is_refused():
    with pytest.raises(ValueError):
        pf.planted_text("class Host: pass\n", "m3")


@pytest.mark.parametrize("name", ["m0", "m3"])
def test_a_run_from_inside_the_planted_copy_imports_the_planted_host(tmp_path, name):
    tree = pf.plant(ROOT, tmp_path / name, name)
    assert pf.probe(tree, name)
    assert f"{pf.MARKER} {name}" in (tree / pf.HOST).read_text(encoding="utf-8")


def test_a_session_that_is_pointed_at_the_unplanted_source_is_stopped(tmp_path):
    tree = pf.plant(ROOT, tmp_path / "m3", "m3")
    assert not pf.probe(tree, "m3", src=ROOT / "src")  # the tree that is not planted, first on the path


def test_the_probe_fails_when_the_host_that_runs_is_not_the_planted_one(tmp_path):
    tree = pf.plant(ROOT, tmp_path / "m3", "m3")
    host = tree / pf.HOST
    host.write_text(host.read_text(encoding="utf-8").replace(f"{pf.MARKER} m3", ""), encoding="utf-8")  # the code under test is not marked
    assert not pf.probe(tree, "m3")


def test_a_fault_whose_name_ends_the_name_of_another_is_not_taken_for_it(tmp_path):
    tree = pf.plant(ROOT, tmp_path / "m10", "m10")
    assert pf.probe(tree, "m10") and not pf.probe(tree, "m1")  # the marker is compared whole, not as a part of the text


def test_a_run_that_does_not_end_is_reported_as_timed_out(tmp_path, monkeypatch):
    monkeypatch.setattr(pf, "TIMEOUT_SECONDS", 1)
    done = pf.run_in(tmp_path, "-c", "import time; time.sleep(30)", timeout=1)
    assert done.returncode == 124 and done.stdout == "timed out"


@pytest.mark.parametrize("code", [2, 3, 4, 5])
def test_a_test_run_that_did_not_run_the_tests_is_an_error_and_not_zero_failing(tmp_path, monkeypatch, code):
    import subprocess

    monkeypatch.setattr(pf, "pytest_in", lambda *a, **k: subprocess.CompletedProcess([], code, "no tests ran", ""))
    with pytest.raises(pf.RunError):
        pf.tests_noticing(tmp_path, "m3")


def test_a_test_run_with_failures_is_counted_and_one_without_is_zero(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setattr(pf, "pytest_in", lambda *a, **k: subprocess.CompletedProcess([], 1, "3 failed, 5 passed in 1s", ""))
    assert pf.tests_noticing(tmp_path, "m3")["count"] == 3
    monkeypatch.setattr(pf, "pytest_in", lambda *a, **k: subprocess.CompletedProcess([], 0, "8 passed in 1s", ""))
    assert pf.tests_noticing(tmp_path, "m3")["count"] == 0


def test_the_names_of_the_failing_tests_are_recorded(tmp_path, monkeypatch):
    import subprocess

    out = "FAILED tests/test_a.py::test_one - assert 1\nFAILED tests/test_b.py::test_two\n2 failed, 5 passed in 1s"
    monkeypatch.setattr(pf, "pytest_in", lambda *a, **k: subprocess.CompletedProcess([], 1, out, ""))
    assert pf.tests_noticing(tmp_path, "m3") == {"count": 2, "names": ["tests/test_a.py::test_one", "tests/test_b.py::test_two"]}


def test_a_replay_that_ended_badly_or_left_no_result_is_an_error_and_not_a_number(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setattr(pf, "run_in", lambda *a, **k: subprocess.CompletedProcess([], 0, "", ""))  # the probe passes; no JSON is written
    with pytest.raises(pf.RunError):
        pf.replay_noticing(tmp_path, ["card1_policy_analysis_simple"], 1, "m3")
    calls = []

    def run_in(tree, *argv, **kw):
        calls.append(argv)
        return subprocess.CompletedProcess([], 0 if len(calls) == 1 else 2, "", "")

    monkeypatch.setattr(pf, "run_in", run_in)
    with pytest.raises(pf.RunError):
        pf.replay_noticing(tmp_path, ["card1_policy_analysis_simple"], 1, "m3")


def test_a_fault_is_caught_only_when_the_same_tests_fail_twice_and_none_of_them_fails_without_the_fault():
    twice = {"count": 1, "names": ["tests/test_a.py::test_one"]}
    assert pf.caught(twice, twice, set())
    assert not pf.caught(twice, {"count": 1, "names": ["tests/test_a.py::test_two"]}, set())  # a failure that comes and goes
    assert not pf.caught(twice, {"count": 0, "names": []}, set())
    assert not pf.caught(twice, twice, {"tests/test_a.py::test_one"})  # the copy with no fault fails it too
    assert not pf.caught({"count": 0, "names": []}, {"count": 0, "names": []}, set())
    assert not pf.caught("timed out", twice, set())


def test_a_test_that_errors_is_recorded_like_one_that_fails_and_the_run_asks_for_both(tmp_path, monkeypatch):
    import subprocess

    seen = []
    out = "FAILED tests/test_a.py::test_one - assert 1\nERROR tests/test_b.py::test_two - RuntimeError\n1 failed, 1 error, 5 passed in 1s"

    def pytest_in(tree, name, *args, **kwargs):
        seen.append(args)
        return subprocess.CompletedProcess([], 1, out, "")

    monkeypatch.setattr(pf, "pytest_in", pytest_in)
    result = pf.tests_noticing(tmp_path, "m3")
    assert "-rfE" in seen[0]  # pytest is asked to list the errors as well as the failures
    assert result == {"count": 2, "names": ["tests/test_a.py::test_one", "tests/test_b.py::test_two"]}
    assert pf.caught(result, result, set())


# ── every workflow, and the cells: caught, or not applicable with a reason ──

def test_the_faults_are_replayed_on_every_workflow_by_default_and_every_fault_has_a_rule_for_where_the_replay_reaches_it():
    from evalkit.paths import WORKFLOWS

    assert pf.WORKFLOWS == list(WORKFLOWS) and len(pf.WORKFLOWS) == 8
    assert set(pf.REPLAY_REACH) == set(pf.FAULTS) - {"m0"}
    for name, rule in pf.REPLAY_REACH.items():
        assert rule is None or callable(rule) or (isinstance(rule, str) and rule.strip())


def report(disagreements=0, step_findings=0, unexpected=0, channels=None, served_older=0, right_changed=0):
    return [{"workflow": "w", "records": 10, "by_channel": {c: {"n": n} for c, n in (channels or {"get": 5}).items()}, "disagreements": disagreements,
             "step_findings": [{"what": "x"}] * step_findings, "unexpected_statuses": [("p", 500)] * unexpected, "digest_check_disagreements": 0,
             "served_older": served_older, "right_changed": right_changed}]


def test_a_replay_that_could_not_create_the_document_notices_the_fault_though_it_has_no_disagreement():
    assert pf.noticed(report(step_findings=3))["noticed"] == 3  # the API refused every creation: no record, no disagreement, still noticed
    assert pf.noticed(report(unexpected=2))["noticed"] == 2
    assert pf.noticed(report())["noticed"] == 0


def test_a_cell_is_caught_not_applicable_or_a_problem():
    control = pf.noticed(report())
    assert pf.cell("m3", pf.noticed(report(disagreements=4)), control)["verdict"] == "caught"
    assert pf.cell("m3", "timed out", control)["verdict"] == "caught"  # a host that hangs is noticed
    assert pf.cell("m3", pf.noticed(report()), control)["verdict"] == "NOT CAUGHT"  # planted: a fault that applies and is not noticed
    na = pf.cell("m31", pf.noticed(report()), control)
    assert na["verdict"] == "not applicable" and na["reason"] == pf.REPLAY_REACH["m31"]
    assert pf.cell("m31", pf.noticed(report(disagreements=1)), control)["verdict"] == "WRONG REASON"  # said not to apply, yet noticed


def test_where_a_fault_applies_is_read_from_the_control_replay_of_the_same_workflow():
    no_rule = pf.noticed(report(channels={"get": 5, "create_for_other": 3}))  # only a workflow with no creation rule has these records
    with_rule = pf.noticed(report(channels={"get": 5, "create": 3}))
    assert pf.reach("m5", no_rule) is None and "creation rule" in pf.reach("m5", with_rule)
    assert pf.reach("m2", pf.noticed(report(served_older=2))) is None and pf.reach("m2", pf.noticed(report())) is not None
    assert pf.reach("m34", pf.noticed(report(right_changed=1))) is None and pf.reach("m34", pf.noticed(report())) is not None


def test_the_facts_of_a_replay_are_read_from_its_records():
    from types import SimpleNamespace

    from evalkit.http_replay import right_changed, served_older

    def rec(index, channel, want, state="s", target="d"):
        return {"path": "p", "index": index, "person": "a", "state": state, "channel": channel, "want": want, "target": target}

    records = [rec(0, "get_version", [], target="d@1"), rec(0, "get", [("d", 1)]),
               rec(1, "get_version", [], target="d@1"), rec(1, "get_version", [], target="d@2"), rec(1, "get", [("d", 1)]),  # served 1 of 2
               rec(2, "get_version", [], target="d@2"), rec(2, "get", [])]  # same state, same newest, the right is gone
    run = SimpleNamespace(records=records)
    assert served_older(run) == 1 and right_changed(run) == 1
    assert right_changed(SimpleNamespace(records=records[:5])) == 0  # the newest changed between the two opens: not the same situation


def test_a_fault_no_test_catches_and_a_cell_that_is_not_caught_are_problems():
    ok = {"what": "", "caught": True, "cells": {"w": {"verdict": "caught", "reason": None}, "v": {"verdict": "not applicable", "reason": "r"}}}
    assert pf.problems({"m0": {"caught": None}, "m3": ok}) == []
    assert pf.problems({"m3": {**ok, "caught": False}})
    assert pf.problems({"m3": {**ok, "cells": {"w": {"verdict": "NOT CAUGHT", "reason": "x"}}}})


def test_a_run_refuses_a_fault_with_no_rule_for_the_workflows(tmp_path, monkeypatch):
    monkeypatch.setitem(pf.FAULTS, "m99", ("a fault with no rule", []))
    with pytest.raises(ValueError):
        pf.run(ROOT, tmp_path, ["m99"], ["card2_policy_analysis_individual"], 1)


@pytest.mark.parametrize("workflow", ["card2_policy_analysis_individual", "policy_analysis_team_single"])
def test_a_fault_planted_in_the_host_is_caught_by_the_replay_of_a_workflow_added_to_the_run(tmp_path, workflow):
    pytest.importorskip("fastapi")
    control = pf.replay_noticing(pf.plant(ROOT, tmp_path / "m0", "m0"), [workflow], 1, "m0")[workflow]
    planted = pf.replay_noticing(pf.plant(ROOT, tmp_path / "m3", "m3"), [workflow], 1, "m3")[workflow]
    assert control["noticed"] == 0 and control["records"] > 0
    assert planted["noticed"] > 0 and pf.cell("m3", planted, control)["verdict"] == "caught"


def test_a_run_prints_a_progress_line_for_the_control_and_each_fault(tmp_path, monkeypatch, capsys):
    """The job guard reads `PROGRESS n/N seconds`: n counts the control and the faults of the run."""
    monkeypatch.setattr(pf, "plant", lambda source, dest, name: dest)
    monkeypatch.setattr(pf, "probe", lambda tree, name: True)
    monkeypatch.setattr(pf, "tests_noticing", lambda tree, name: {"count": 0, "names": []})
    monkeypatch.setattr(pf, "replay_noticing", lambda tree, workflows, paths, name, jobs: {w: "x" for w in workflows})
    monkeypatch.setattr(pf, "count_of", lambda r: 0)
    monkeypatch.setattr(pf, "cell", lambda name, replay, control: {"verdict": "caught", "reason": None})
    pf.run(tmp_path, tmp_path / "o", ["m1", "m2"], ["card1_policy_analysis_simple"], 5)
    got = [l.rsplit(" ", 1)[0] for l in capsys.readouterr().out.splitlines() if l.startswith("PROGRESS")]
    assert got == ["PROGRESS 1/3", "PROGRESS 2/3", "PROGRESS 3/3"]
