"""`evalkit.system_mutants --jobs N`: the runs go at once, and the lines, the rows and every file written (the partial ones too) are the same as with
one job, whatever order the runs finish in; a failure reaches the caller at once and stops the runs not yet started; each run sees only its own
fault; N is bounded by the CPUs; a run that times out is named and makes the exit status 3."""

import json
import os
import threading
import time
from pathlib import Path

import pytest

from evalkit import commit_record as cr
from evalkit import system_mutants as sm

CLEAN = {"commit": "c" * 40, "source": "test", "dirty": False}
NAMES = [m[0] for m in sm.MUTANTS]


def _fake(monkeypatch, clean_grid=None, active=None, started=None, fail_at=None, grid_text=None, probe_text=None, probe_fail=None, probe_runs=None):
    """Runs that finish in the reverse of the order they are started in (the clean copy last), with counts and probe texts that depend on the
    workflow and the fault. `clean_grid` maps a workflow to its clean copy's grid count; `fail_at` (workflow, fault) makes that grid raise; `probe_fail` is one
    (workflow, fault) or a set of them where P7 fails; `probe_runs` maps (workflow, fault) to the (line, statuses) its probe run gives."""
    monkeypatch.setattr(cr, "commit_record", lambda *a, **k: dict(CLEAN))
    monkeypatch.setattr(cr, "require_clean", lambda *a, **k: None)
    monkeypatch.setattr(sm, "_cpus", lambda: 64)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("DOCFLOW_STORE", raising=False)
    order = {None: len(NAMES) + 1, **{n: len(NAMES) - i for i, n in enumerate(NAMES)}}

    def wait(wf, name, check):
        if started is not None:
            started.append((wf, name, check))
        if active is not None:
            with active["lock"]:
                active["now"] += 1
                active["most"] = max(active["most"], active["now"])
        time.sleep(0.01 * order[name])
        if active is not None:
            with active["lock"]:
                active["now"] -= 1

    def grid(wf, name):
        wait(wf, name, "grid")
        if fail_at == (wf, name):
            raise SystemExit(f"{name}: the patch matches 0 times")
        if grid_text:
            return -1, grid_text
        if name is None:
            return (clean_grid or {}).get(wf, 0), f"grid {wf} clean"
        return (NAMES.index(name) + len(wf)) % 3, f"grid {wf} {name}"

    def release(wf, name):
        wait(wf, name, "release_check")
        return (0 if name is None else (NAMES.index(name) + len(wf)) % 2), f"release {wf} {name}", 1, 0, {"workflow": wf, "cases": len(wf)}

    fails = probe_fail if isinstance(probe_fail, set) else {probe_fail}

    def probe(wf, name):
        wait(wf, name, "probe")
        if (wf, name) in (probe_runs or {}):
            return probe_runs[wf, name]
        return probe_text or f"P7 pass {wf} {name}", {"P7": "fail" if (wf, name) in fails else "pass", "P7b": "pass"}

    monkeypatch.setattr(sm, "run_grid", grid)
    monkeypatch.setattr(sm, "run_release", release)
    monkeypatch.setattr(sm, "run_probe7", probe)


def _files(monkeypatch):
    """Every file write_json makes, in order, as its text."""
    written, real = [], sm.write_json

    def keep(path, *a, **k):
        real(path, *a, **k)
        written.append(Path(path).read_text())
    monkeypatch.setattr(sm, "write_json", keep)
    return written


def _run(tmp_path, capsys, jobs, workflows=("w1", "w22")):
    out = tmp_path / f"m{jobs}.json"
    sm.main([*workflows, "--json", str(out), "--jobs", str(jobs)])
    return capsys.readouterr().out, json.loads(out.read_text())


def test_many_jobs_give_the_same_lines_rows_and_every_file_as_one_job_although_the_runs_finish_in_reverse(tmp_path, capsys, monkeypatch):
    _fake(monkeypatch)
    files = _files(monkeypatch)
    one_out, one = _run(tmp_path, capsys, 1)
    one_files, files[:] = list(files), []
    many_out, many = _run(tmp_path, capsys, 8)
    assert many_out == one_out and {**many, "jobs": 1} == one and many["jobs"] == 8 and one["jobs"] == 1
    assert [{**json.loads(f), "jobs": 1} for f in files] == [json.loads(f) for f in one_files]  # the partial files too, one per row, in order
    assert {json.loads(f)["jobs"] for f in files} == {8} and {json.loads(f)["jobs"] for f in one_files} == {1}
    assert [json.loads(f)["complete"] for f in files] == [False] * (2 * len(NAMES)) + [True]
    assert [len(json.loads(f)["rows"]) for f in files] == list(range(1, 2 * len(NAMES) + 1)) + [2 * len(NAMES)]
    assert [(r["workflow"], r["fault"]) for r in many["rows"]] == [(w, n) for w in ("w1", "w22") for n in NAMES]
    assert many["timed_out"] == [] and many["summary"]["rows"] == 2 * len(NAMES)


def test_each_row_holds_the_probe_and_counts_of_its_own_workflow_and_fault_and_the_clean_copy_runs_its_own_probe(tmp_path, capsys, monkeypatch):
    started = []
    _fake(monkeypatch, started=started)
    _, body = _run(tmp_path, capsys, 8)
    for row in body["rows"]:
        assert row["probe_p7"] == f"P7 pass {row['workflow']} {row['fault']}"
        assert row["grid_disagreements"] == (NAMES.index(row["fault"]) + len(row["workflow"])) % 3
    assert sorted(s[0] for s in started if s[1] is None and s[2] == "probe") == sorted({s[0] for s in started})  # the clean copy's own P7 runs once per workflow, and no fault is mixed into it
    assert sorted(started, key=str) == sorted([(w, None, c) for w in ("w1", "w22") for c in ("grid", "release_check", "probe")]
                                     + [(w, n, c) for w in ("w1", "w22") for n in NAMES for c in ("grid", "release_check", "probe")], key=str)


def test_runs_go_at_once_with_many_jobs_and_one_at_a_time_with_one(tmp_path, capsys, monkeypatch):
    for jobs, most in ((1, 1), (6, 6)):
        active = {"lock": threading.Lock(), "now": 0, "most": 0}
        _fake(monkeypatch, active=active)
        _run(tmp_path, capsys, jobs, workflows=("w1",))
        assert active["most"] == most, (jobs, active["most"])


@pytest.mark.parametrize("jobs", [1, 8])
def test_the_clean_copy_of_each_workflow_decides_only_its_own_rows_even_when_it_finishes_last(tmp_path, capsys, monkeypatch, jobs):
    _fake(monkeypatch, clean_grid={"w22": 3})
    out, body = _run(tmp_path, capsys, jobs)
    assert body["clean"]["w1"]["grid_disagreements"] == 0 and body["clean"]["w22"]["grid_disagreements"] == 3
    assert [r["unreliable"] for r in body["rows"]] == [False] * len(NAMES) + [True] * len(NAMES)
    assert body["summary"]["unreliable_rows"] == len(NAMES)
    lines = out.splitlines()
    assert not lines[0].endswith("unreliable)") and lines[len(NAMES) + 1].endswith("its faults are unreliable)")


@pytest.mark.parametrize("jobs", [1, 4])
def test_a_failure_reaches_the_caller_leaves_a_partial_file_and_stops_the_runs_not_yet_started(tmp_path, capsys, monkeypatch, jobs):
    started = []
    _fake(monkeypatch, started=started, fail_at=("w1", NAMES[3]))
    out = tmp_path / "m.json"
    with pytest.raises(SystemExit, match="the patch matches 0 times"):
        sm.main(["w1", "w22", "--json", str(out), "--jobs", str(jobs)])
    body = json.loads(out.read_text())
    assert body["complete"] is False and [r["fault"] for r in body["rows"]] == NAMES[:3]
    seen = len(started)
    time.sleep(0.5)
    assert len(started) == seen  # nothing starts after the failure reached the caller
    assert seen < 2 + 3 * len(NAMES) and not [s for s in started if s[0] == "w22"]


def test_a_run_that_times_out_is_named_in_the_file_and_in_every_partial_file_and_makes_the_exit_status_3(tmp_path, capsys, monkeypatch):
    _fake(monkeypatch, grid_text="timed out after 1800 s")
    files = _files(monkeypatch)
    out = tmp_path / "m.json"
    with pytest.raises(SystemExit) as stop:
        sm.main(["w1", "--json", str(out), "--jobs", "4"])
    assert stop.value.code == 3
    body = json.loads(out.read_text())
    assert body["complete"] is True and len(body["timed_out"]) == 1 + len(NAMES)
    assert body["timed_out"][0] == {"workflow": "w1", "fault": None, "check": "grid"} and body["timed_out"][1]["fault"] == NAMES[0]
    assert "runs timed out" in capsys.readouterr().out
    partial = [json.loads(f) for f in files[:-1]]
    assert [len(p["timed_out"]) for p in partial] == [2 + i for i in range(len(NAMES))]  # the clean copy and each fault so far
    assert all(p["complete"] is False for p in partial)


def test_a_probe_that_times_out_is_named_too(tmp_path, capsys, monkeypatch):
    _fake(monkeypatch, probe_text="P7 crashed timed out after 600 s")
    out = tmp_path / "m.json"
    with pytest.raises(SystemExit) as stop:
        sm.main(["w1", "--json", str(out), "--jobs", "4"])
    assert stop.value.code == 3
    assert json.loads(out.read_text())["timed_out"] == [{"workflow": "w1", "fault": n, "check": "probe"} for n in (None, *NAMES)]  # the clean copy's own probe is a run too


def test_jobs_may_equal_the_cpus_but_not_exceed_them(tmp_path, capsys, monkeypatch):
    _fake(monkeypatch)
    monkeypatch.setattr(sm, "_cpus", lambda: 8)
    _, body = _run(tmp_path, capsys, 8, workflows=("w1",))
    assert body["jobs"] == 8 and body["complete"] is True
    with pytest.raises(SystemExit, match="more than the 8 CPUs"):
        _run(tmp_path, capsys, 9, workflows=("w1",))


def test_two_runs_at_once_each_see_only_their_own_fault(monkeypatch):
    """Each run works on its own copy of src with only its fault in it, while another run with another fault is going."""
    both = threading.Barrier(2, timeout=60)
    names = ("stale_decision_cache", "pooled_keyword_statistics")
    news = {n: new for n, rel, old, new in sm.MUTANTS if n in names}
    files = {n: rel for n, rel, old, new in sm.MUTANTS if n in names}

    def fake_run(cmd, env, timeout):
        src = Path(env["PYTHONPATH"].split(":")[0])
        both.wait()  # both copies exist and are patched now
        mine = [n for n in names if news[n] in (src.parent / files[n]).read_text(encoding="utf-8")]
        counts = src.parent / "counts.json"
        counts.write_text(json.dumps({"disagreements": 100 + names.index(mine[0]) if len(mine) == 1 else -50}))
        return sm.subprocess.CompletedProcess(cmd, 0, "ok", "")

    monkeypatch.setattr(sm, "_run", fake_run)
    with sm.ThreadPoolExecutor(max_workers=2) as pool:
        got = [f.result() for f in [pool.submit(sm.run_grid, "w1", n) for n in names]]
    assert [g[0] for g in got] == [100, 101]


@pytest.mark.parametrize("argv, message", [(["--jobs"], "whole number"), (["--jobs", "x"], "whole number"), (["--jobs", "0"], "whole number"),
                                           (["--jobs", "65"], "more than the 64 CPUs"), (["--json"], "needs a file name")])
def test_a_wrong_option_prints_the_usage_and_jobs_may_not_be_more_than_the_cpus(monkeypatch, argv, message):
    _fake(monkeypatch)
    with pytest.raises(SystemExit) as stop:
        sm.main(["w1", *argv])
    assert message in str(stop.value) and "usage:" in str(stop.value)


def test_many_jobs_refuse_any_database_url_even_with_the_memory_store_and_one_job_does_not(tmp_path, capsys, monkeypatch):
    """The grid and probe P7b choose their store from DATABASE_URL alone, so DOCFLOW_STORE=memory does not keep them off the database."""
    _fake(monkeypatch)
    monkeypatch.setenv("DATABASE_URL", "dbname=x")
    for store in (None, "memory"):
        if store:
            monkeypatch.setenv("DOCFLOW_STORE", store)
        with pytest.raises(SystemExit, match="unset DATABASE_URL"):
            _run(tmp_path, capsys, 2)
    _, body = _run(tmp_path, capsys, 1, workflows=("w1",))
    assert body["complete"] is True and body["jobs"] == 1


def test_the_cpus_are_the_ones_this_process_may_use():
    if hasattr(os, "sched_getaffinity"):
        assert sm._cpus() == len(os.sched_getaffinity(0))
    else:
        assert sm._cpus() == os.cpu_count()


def test_each_row_holds_the_probe_statuses_of_its_own_workflow_and_fault(tmp_path, capsys, monkeypatch):
    survivor = next(n for n in NAMES if (NAMES.index(n) + len("w22")) % 3 == 0 and (NAMES.index(n) + len("w22")) % 2 == 0)
    _fake(monkeypatch, probe_fail=("w22", survivor))
    _, body = _run(tmp_path, capsys, 8)
    for row in body["rows"]:
        want = "fail" if (row["workflow"], row["fault"]) == ("w22", survivor) else "pass"
        assert row["probe_p7_status"] == {"P7": want, "P7b": "pass"}
    row = next(r for r in body["rows"] if (r["workflow"], r["fault"]) == ("w22", survivor))
    assert row["verdict"] == "killed" and row["killed_by"] == ["P7"] and row["probe_kills"] == ["P7"]  # P7 passes on the clean copy of w22
    assert row["verdict_grid_release_check"] == "survived" and row["killed_by_grid_release_check"] == []
    assert body["summary"]["probe_failed"] == 1 and body["summary"]["survived_probe_failed"] == 1
    assert body["summary"]["probe_kills"]["P7"] == {"only": 1, "also": 0, "faults": [survivor], "depends_on_workflow": True}
    assert body["clean"]["w22"]["probe_as_killer"]["P7"] == {"clean_status": "pass", "counts": True, "depends_on_workflow": True, "why": ""}


def _survivor(wf):
    """A fault that the fake grid and release check both leave at 0 on workflow `wf`."""
    return next(n for n in NAMES if (NAMES.index(n) + len(wf)) % 3 == 0 and (NAMES.index(n) + len(wf)) % 2 == 0)


def test_a_probe_that_fails_on_the_clean_copy_kills_nothing_on_that_workflow_and_the_file_and_the_lines_say_why(tmp_path, capsys, monkeypatch):
    survivor = _survivor("w22")
    _fake(monkeypatch, probe_fail={("w22", None), ("w22", survivor), ("w1", survivor)})
    out, body = _run(tmp_path, capsys, 8)
    gate = body["clean"]["w22"]["probe_as_killer"]
    assert gate["P7"]["counts"] is False and gate["P7"]["clean_status"] == "fail" and gate["P7b"]["counts"] is True
    row = next(r for r in body["rows"] if (r["workflow"], r["fault"]) == ("w22", survivor))
    assert row["verdict"] == "survived" and row["killed_by"] == [] and row["probe_not_counted"] == {"P7": gate["P7"]["why"]}
    other = next(r for r in body["rows"] if (r["workflow"], r["fault"]) == ("w1", survivor))  # the clean copy of w1 passes P7: there the failure kills
    assert "P7" in other["killed_by"] and other["probe_not_counted"] == {}
    assert "KILLED by P7 (P7 fails here and passes on the clean copy)" in next(l for l in out.splitlines() if l.startswith(f"w1: {survivor} ->"))
    assert "KILLED by" not in next(l for l in out.splitlines() if l.startswith(f"w22: {survivor} ->"))
    assert all(r["probe_not_counted"] == {"P7": gate["P7"]["why"]} for r in body["rows"] if r["workflow"] == "w22")
    assert gate["P7"]["why"] in next(l for l in out.splitlines() if l.startswith("w22: clean copy"))


@pytest.mark.parametrize("line, statuses, recorded", [("P7 crashed Traceback (most recent call last)", {"P7": "crashed", "P7b": "crashed"}, {"P7": "crashed", "P7b": "crashed"}),
                                                      ("P7 crashed timed out after 600 s", {"P7": "crashed", "P7b": "crashed"}, {"P7": "timed out", "P7b": "timed out"}),
                                                      ("P7 not_run {} | P7b not_run {}", {"P7": "not_run", "P7b": "not_run"}, {})])
def test_a_probe_run_that_crashes_times_out_or_is_not_run_on_a_faulty_copy_leaves_the_verdict_to_the_grid_and_the_release_check(tmp_path, capsys, monkeypatch, line, statuses, recorded):
    survivor, killed = _survivor("w1"), NAMES[0]  # the fake grid gives NAMES[0] on w1 (0 + 2) % 3 = 2 disagreements
    _fake(monkeypatch, probe_runs={("w1", survivor): (line, statuses), ("w1", killed): (line, statuses)})
    out = tmp_path / "m.json"
    try:
        sm.main(["w1", "--json", str(out), "--jobs", "4"])
    except SystemExit as stop:
        assert stop.code == 3 and recorded.get("P7") == "timed out"  # a probe that times out is named in timed_out and makes the exit status 3
    lines = capsys.readouterr().out.splitlines()
    body = json.loads(out.read_text())
    rows = {r["fault"]: r for r in body["rows"]}
    assert rows[survivor]["verdict"] == "survived" and rows[survivor]["killed_by"] == []
    assert rows[killed]["verdict"] == "killed" and rows[killed]["killed_by"] == ["grid"] + (["release_check"] if rows[killed]["release_check_differing_answers"] else [])
    for f in (survivor, killed):
        assert rows[f]["verdict"] == rows[f]["verdict_grid_release_check"] and rows[f]["probe_run_failed"] == recorded and rows[f]["probe_kills"] == []
    assert body["summary"]["probe_run_failed"] == (2 if recorded else 0) and body["summary"]["crashed"] == 0 and body["summary"]["killed_with_crash"] == 0
    survivor_line = next(l for l in lines if l.startswith(f"w1: {survivor} ->"))
    assert survivor_line.startswith(f"w1: {survivor} -> survived") and ("not a kill and not a failed run" in survivor_line) == bool(recorded)
    if recorded.get("P7") == "timed out":
        assert {"workflow": "w1", "fault": survivor, "check": "probe"} in body["timed_out"]
