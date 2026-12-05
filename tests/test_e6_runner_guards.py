"""The runner's stop causes: the exact set it can write to STOP.json (cost is not one of them), the `plan` guard (a run outside the plan, more runs than the plan has) and the `stalled` guard (no run finished for STALL_SECONDS while a run is in flight), with a fake clock."""

import io
import json
import queue
import re
import time
from pathlib import Path

import pytest

from evalkit.e6 import runner as R
from test_e6_reservation import FAKE, SHA, fake_runner

E6 = Path(R.__file__).parent


def make(tmp_path, n=4, clock=time.time, **over):
    cfg = {"out": str(tmp_path / "out"), "scripted": True, "workers": 1, "threads": 5, "cap": 100.0, "start": 3, "max": 3, "hold": True, "models": ["m"], "module": "fake_guard", "monitor_seconds": 0.05,
           "config_sha": SHA, "config": {"models": {"m": {"provider": "P", "estimate_usd_per_run": 0.05}}}, **over}
    return R.Runner([{"key": f"k{i}", "model": "m"} for i in range(n)], tmp_path / "out", cfg, lambda: {}, clock=clock)


def record(key, **over):
    return {"key": key, "qid": key, "condition": "filtering", "role": "reader", "model": "m", "user": "u", "repeat": 0, "stop_reason": "answered", "answer_now": False, "steps": [], "calls": 1, "cost": 0.01,
            "prompt_tokens": 1, "completion_tokens": 1, "seconds": 0.0, "config_sha": SHA, "providers": ["P"], "answer": "a", "events": [], "finished": time.time(), **over}


# ── the set of stop causes ──

def test_the_stop_causes_are_exactly_the_ones_the_runner_can_write():
    assert set(R.STOP_CAUSES) == {"run_failures", "harness_error", "worker_died", "memory", "disk", "plan", "stalled", "cost_missing", "error_rate", "provider"}
    assert "spending" not in R.STOP_CAUSES and len(R.STOP_CAUSES) == len(set(R.STOP_CAUSES))


def test_every_cause_in_the_code_that_stops_a_run_is_in_the_set_and_none_is_spending():
    found = set()
    for name in ("runner.py", "runcheck.py", "spend.py", "nostate.py"):
        found |= set(re.findall(r'"cause": "([a-z_]+)"', (E6 / name).read_text()))
    assert found and found <= set(R.STOP_CAUSES) and "spending" not in found
    assert found == set(R.STOP_CAUSES)                                               # every cause of the set is written somewhere


# ── a record without a usable cost ──

@pytest.mark.parametrize("bad", [None, float("nan"), -1.0, "0.1"])
def test_a_record_without_a_usable_cost_stops_the_runner_with_cost_missing_and_does_not_crash(tmp_path, bad):
    r = make(tmp_path)
    r.inflight = 1
    r.dispatched_keys.add("k0")
    with open(tmp_path / "out" / "results.jsonl", "a") as f:
        r.accept(record("k0", cost=bad), f)
    assert r.stop["cause"] == "cost_missing" and r.new_finished == 0 and r.spent_new == 0.0 and r.projected_extra() == 0.0


# ── guard A: the plan ──

def test_a_run_outside_the_plan_is_a_plan_stop_and_a_run_of_the_plan_is_not(tmp_path):
    r = make(tmp_path)
    assert r.plan_stop("k0", False)["cause"] == "plan"       # a record for a run of the plan that was never handed out
    r.dispatched_keys.add("k0")
    assert r.plan_stop("k0", False) is None and r.plan_stop("k3", True) is None
    assert r.plan_stop("zzz", False)["cause"] == "plan" and r.plan_stop("zzz", True)["cause"] == "plan"


def test_more_runs_handed_out_than_the_plan_has_is_a_plan_stop(tmp_path):
    r = make(tmp_path, n=4)
    r.handed_out = 3
    assert r.plan_stop("k0", True) is None                                           # the fourth run of four
    r.handed_out = 4
    assert r.plan_stop("k0", True)["cause"] == "plan" and "more runs" in r.plan_stop("k0", True)["detail"]


def test_dispatch_hands_out_no_run_outside_the_plan_and_stops(tmp_path):
    r = make(tmp_path)
    r.todo.insert(0, {"key": "intruder", "model": "m"})
    q = queue.Queue()
    r.dispatch(q)
    assert r.stop["cause"] == "plan" and q.empty() and r.handed_out == 0


def test_a_record_of_a_run_outside_the_plan_is_not_written_and_stops(tmp_path):
    r = make(tmp_path)
    r.inflight = 1
    with open(tmp_path / "out" / "results.jsonl", "a") as f:
        r.accept(record("intruder"), f)
    assert r.stop["cause"] == "plan" and (tmp_path / "out" / "results.jsonl").read_text() == ""


def test_a_normal_run_and_a_restart_do_not_trigger_the_plan_guard(tmp_path, monkeypatch):
    summary, rows = fake_runner(tmp_path, monkeypatch, "fake_guard_a", cost=0.001, n=30, cap=100.0)
    assert summary["stop"] is None and len(rows) == 30
    r = R.Runner([{"key": f"k{i}", "model": "m"} for i in range(40)], tmp_path / "out", {"out": str(tmp_path / "out"), "scripted": True, "workers": 1, "threads": 5, "cap": 100.0, "start": 5, "max": 5, "hold": True,
                 "models": ["m"], "module": "fake_guard_a", "monitor_seconds": 0.05, "config_sha": SHA, "config": {"models": {"m": {"provider": "P", "estimate_usd_per_run": 0.05}}}}, lambda: {})
    assert len(r.todo) == 10                                                         # the 30 finished runs are not handed out again
    summary = r.run()
    assert summary["stop"] is None and r.handed_out == 10


# ── guard D: a stalled run ──

def test_ten_minutes_without_a_finished_run_while_one_is_in_flight_is_a_stalled_stop(tmp_path):
    t = [1000.0]
    r = make(tmp_path, clock=lambda: t[0])
    assert R.STALL_SECONDS == 600
    r.inflight = 1
    r.progress_at = 1000.0
    t[0] = 1000.0 + 599
    assert r.stalled(t[0]) is None
    t[0] = 1000.0 + 600
    got = r.stalled(t[0])
    assert got["cause"] == "stalled" and "600" in got["detail"]
    r.check(t[0], 0.0)
    assert r.stop["cause"] == "stalled"


def test_nothing_in_flight_is_never_stalled(tmp_path):
    r = make(tmp_path, clock=lambda: 10 ** 6)
    r.progress_at = 0.0
    assert r.inflight == 0 and r.stalled(10 ** 6) is None


def test_a_finished_run_resets_the_stall_timer_and_a_dispatch_to_an_idle_runner_starts_it(tmp_path):
    t = [0.0]
    r = make(tmp_path, clock=lambda: t[0])
    q = queue.Queue()
    t[0] = 5000.0
    r.dispatch(q)                                                                    # idle for a long time, then a run is handed out: the timer starts now
    assert r.inflight == 3 and r.progress_at == 5000.0 and r.stalled(5000.0 + 599) is None
    t[0] = 5500.0
    with open(tmp_path / "out" / "results.jsonl", "a") as f:
        r.accept(record("k0"), f)
    assert r.progress_at == 5500.0 and r.stalled(5500.0 + 599) is None and r.stalled(5500.0 + 600)["cause"] == "stalled"


def test_a_hung_worker_is_given_the_grace_then_left_unfinished_and_the_runner_ends_with_stalled(tmp_path, monkeypatch):
    (tmp_path / "fake_guard.py").write_text(FAKE.replace('time.sleep(float(os.environ.get("FAKE_SLEEP", "0.05")))', 'time.sleep(20 if run["key"] == "k0" else 0.0)'))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("FAKE_COST", "0.001")
    monkeypatch.setenv("FAKE_SHA", SHA)
    t0 = time.time()
    r = make(tmp_path, n=1, clock=lambda: 1000.0 + (time.time() - t0) * 1000)        # a thousand times faster than the wall clock: ten minutes pass in 0.6 s
    summary = r.run()
    assert summary["stop"]["cause"] == "stalled" and summary["finished"] == 0
    assert time.time() - t0 < 15                                                     # the hung worker did not hold the runner up for its 20 s


# ── the plan guard on a resume and on repeated hand-outs ──

def resumed(tmp_path, monkeypatch, finished=9, total=10):
    """A folder where `finished` of the `total` runs of the plan are done, and a Runner for the whole plan: it has `total - finished` runs left to do."""
    fake_runner(tmp_path, monkeypatch, "fake_guard_r", cost=0.001, n=finished, cap=100.0)
    cfg = {"out": str(tmp_path / "out"), "scripted": True, "workers": 1, "threads": 5, "cap": 100.0, "start": 5, "max": 5, "hold": True, "models": ["m"], "module": "fake_guard_r", "monitor_seconds": 0.05,
           "config_sha": SHA, "config": {"models": {"m": {"provider": "P", "estimate_usd_per_run": 0.05}}}}
    return R.Runner([{"key": f"k{i}", "model": "m"} for i in range(total)], tmp_path / "out", cfg, lambda: {})


def test_the_bound_on_a_resume_is_the_runs_left_not_the_size_of_the_plan(tmp_path, monkeypatch):
    r = resumed(tmp_path, monkeypatch)
    assert [x["key"] for x in r.todo] == ["k9"] and r.bound == 1
    r.todo = [{"key": f"k{i}", "model": "m"} for i in range(10)]                     # a fault: ten different runs handed out, one is left to do
    q = queue.Queue()
    r.target = 10
    r.dispatch(q)
    assert r.stop["cause"] == "plan" and "1 left to do" in r.stop["detail"] and q.qsize() == 1 and r.handed_out == 1


def test_the_same_run_handed_out_ten_times_on_a_resume_is_a_plan_stop_after_the_first(tmp_path, monkeypatch):
    r = resumed(tmp_path, monkeypatch)
    r.todo = [{"key": "k0", "model": "m"} for _ in range(10)]                        # one run left, handed out ten times by a fault
    q = queue.Queue()
    r.target = 10
    r.dispatch(q)
    assert r.stop["cause"] == "plan" and q.qsize() == 1 and r.handed_out == 1


def test_a_key_handed_out_twice_is_a_plan_stop(tmp_path):
    r = make(tmp_path, n=4)
    r.todo = [{"key": "k0", "model": "m"}, {"key": "k1", "model": "m"}, {"key": "k0", "model": "m"}]
    q = queue.Queue()
    r.dispatch(q)
    assert r.stop["cause"] == "plan" and "already handed out" in r.stop["detail"] and q.qsize() == 2


def test_a_second_record_for_a_key_is_a_plan_stop_and_is_not_written(tmp_path):
    r = make(tmp_path)
    r.inflight = 2
    r.dispatched_keys.add("k0")
    path = tmp_path / "out" / "results.jsonl"
    with open(path, "a") as f:
        r.accept(record("k0"), f)
        assert r.stop is None
        r.accept(record("k0", answer="second"), f)
    assert r.stop["cause"] == "plan" and "second record" in r.stop["detail"]
    written = [json.loads(l) for l in path.read_text().splitlines()]
    assert [w["key"] for w in written] == ["k0"] and written[0]["answer"] == "a"


def test_a_resume_that_runs_the_runs_left_is_not_stopped(tmp_path, monkeypatch):
    r = resumed(tmp_path, monkeypatch)
    summary = r.run()
    rows = [json.loads(l) for l in (tmp_path / "out" / "results.jsonl").read_text().splitlines()]
    assert summary["stop"] is None and r.handed_out == 1 and len(rows) == 10 and sorted(x["key"] for x in rows) == sorted(f"k{i}" for i in range(10))


def test_a_normal_first_pass_and_a_second_pass_over_a_model_error_run_are_not_stopped(tmp_path, monkeypatch):
    (tmp_path / "fake_guard_s.py").write_text(FAKE.replace('"stop_reason": "answered"', '"stop_reason": ("model_error" if first else "answered")')
                                              .replace('    cost = float(os.environ["FAKE_COST"])', '    cost = float(os.environ["FAKE_COST"])\n    first = run["key"] == "k3" and not os.path.exists(os.environ["FAKE_FLAG"])\n    if run["key"] == "k3":\n        open(os.environ["FAKE_FLAG"], "a").close()'))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("FAKE_COST", "0.001")
    monkeypatch.setenv("FAKE_SHA", SHA)
    monkeypatch.setenv("FAKE_FLAG", str(tmp_path / "k3.flag"))
    out = tmp_path / "out"
    cfg = {"out": str(out), "scripted": True, "workers": 1, "threads": 5, "cap": 100.0, "start": 4, "max": 4, "hold": True, "models": ["m"], "module": "fake_guard_s", "monitor_seconds": 0.05,
           "config_sha": SHA, "config": {"models": {"m": {"provider": "P", "estimate_usd_per_run": 0.05}}}}
    plan = [{"key": f"k{i}", "model": "m"} for i in range(8)]
    final = R.run_with_second_pass(plan, cfg, lambda: {})
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
    assert final["stop"] is None and final["second_pass"] == {"runs": 1, "still_unfinished": 0}                       # k3 is handed out again by the second Runner, which is legitimate
    assert [r["key"] for r in rows].count("k3") == 2 and len(rows) == 9


def test_a_record_for_a_key_of_the_plan_that_this_runner_never_handed_out_is_refused_and_not_written(tmp_path):
    r = make(tmp_path)
    r.inflight = 1
    path = tmp_path / "out" / "results.jsonl"
    with open(path, "a") as f:
        r.accept(record("k2"), f)                                                    # k2 is in the plan but was not handed out in this start
    assert r.stop["cause"] == "plan" and "never handed out" in r.stop["detail"] and path.read_text() == ""


def test_a_record_for_a_run_this_runner_handed_out_is_accepted(tmp_path):
    r = make(tmp_path)
    q = queue.Queue()
    r.dispatch(q)
    handed = [q.get()["key"] for _ in range(q.qsize())]
    path = tmp_path / "out" / "results.jsonl"
    with open(path, "a") as f:
        for key in handed:
            r.accept(record(key), f)
    assert r.stop is None and [json.loads(l)["key"] for l in path.read_text().splitlines()] == handed and len(handed) == 3
