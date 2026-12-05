"""The cost target `cap_usd` only warns (once) and is written to TARGET_PASSED.json when the total spend, or the projected spend, reaches it: the runner and the no-state arm go on (no run is held back); the stop rules of the records and the stop deadline."""

import json
import sys
import time

import pytest

from evalkit.e6 import runner as R
from test_e6_spend import fake_world, nostate_inputs
from evalkit.e6 import nostate as N

FAKE = '''
import json, os, time
def make_services(src): return {}
def execute(run, clients, services):
    time.sleep(float(os.environ.get("FAKE_SLEEP", "0.05")))
    cost = float(os.environ["FAKE_COST"])
    return {"key": run["key"], "qid": run["key"], "condition": "filtering", "role": "reader", "model": "m", "user": "u", "repeat": 0, "stop_reason": "answered", "answer_now": False,
            "steps": [{"usage": {"cost_usd": cost}}], "calls": 1, "cost": cost, "prompt_tokens": 1, "completion_tokens": 1, "seconds": 0.0, "config_sha": os.environ["FAKE_SHA"],
            "providers": [os.environ.get("FAKE_PROVIDER", "P")], "answer": "a", "events": [], "finished": time.time()}
'''
SHA = "s" * 64


def fake_runner(tmp_path, monkeypatch, name, cost, n, cap, estimate=0.05, **over):
    (tmp_path / f"{name}.py").write_text(FAKE)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("FAKE_COST", str(cost))
    monkeypatch.setenv("FAKE_SHA", SHA)
    out = tmp_path / "out"
    cfg = {"out": str(out), "scripted": True, "workers": 2, "threads": 25, "cap": cap, "start": 50, "max": 50, "hold": True, "models": ["m"], "module": name, "monitor_seconds": 0.05,
           "config_sha": SHA, "config": {"models": {"m": {"provider": "P", "estimate_usd_per_run": estimate}}}, **over}
    plan = [{"key": f"k{i}", "model": "m"} for i in range(n)]
    summary = R.Runner(plan, out, cfg, lambda: {}).run()
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
    return summary, rows


def test_the_target_does_not_stop_the_runner_it_warns_and_writes_the_marker(tmp_path, monkeypatch, capsys):
    summary, rows = fake_runner(tmp_path, monkeypatch, "fake_res_a", cost=0.05, n=100, cap=1.0, estimate=0.001)      # 100 x 0.05 = 5.0 against a target of 1.0
    total = sum(r["cost"] for r in rows)
    m = json.loads((tmp_path / "out" / "TARGET_PASSED.json").read_text())
    assert summary["stop"] is None and len(rows) == 100 and total > 4.9
    assert m["projected"]["spent"] < 1.0 <= m["spent"]["spent"] and m["projected"]["projected"] >= 1.0 and m["spent"]["source"] == "runner" and m["spent"]["target"] == 1.0
    out = capsys.readouterr().out
    assert out.count("WARNING: the spend, ") == 1 and out.count("is projected to reach") == 1 and "the run goes on" in out


def test_the_runner_goes_on_while_the_total_is_under_the_target_whatever_the_estimate(tmp_path, monkeypatch):
    summary, rows = fake_runner(tmp_path, monkeypatch, "fake_res_c", cost=0.05, n=60, cap=100.0, estimate=0.0001)
    assert len(rows) == 60 and summary["stop"] is None and not (tmp_path / "out" / "TARGET_PASSED.json").exists()


def test_a_runner_started_with_the_target_already_reached_runs_everything_and_marks_it(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    (out / "results.jsonl").write_text(json.dumps({"key": "old", "cost": 1.0}) + "\n")
    summary, rows = fake_runner(tmp_path, monkeypatch, "fake_res_d", cost=0.001, n=5, cap=0.5)
    assert len([r for r in rows if r["key"] != "old"]) == 5 and summary["stop"] is None and json.loads((out / "TARGET_PASSED.json").read_text())["spent"]["spent"] >= 1.0


# ── nostate ──
def nostate_reserving(tmp_path, monkeypatch, cost, cap, n=100, estimate=0.05):
    argv, folder = nostate_inputs(tmp_path, n, cap=cap)
    cfg = json.loads((tmp_path / "cfg.json").read_text())
    cfg["models"] = {"m": {"provider": "Relace", "estimate_usd_per_run": estimate}}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    fake_world(monkeypatch, cost)
    real = R.execute

    def slow(*a):
        time.sleep(0.05)
        return real(*a)
    monkeypatch.setattr(R, "execute", slow)
    argv[argv.index("--workers") + 1] = "50"
    code = N.main(argv)
    rows = [json.loads(l) for l in (folder / "nostate_results.jsonl").read_text().splitlines()] if (folder / "nostate_results.jsonl").exists() else []
    return code, rows


def test_the_target_does_not_stop_the_no_state_arm_it_warns_and_writes_the_marker(tmp_path, monkeypatch, capsys):
    code, rows = nostate_reserving(tmp_path, monkeypatch, cost=0.05, cap=1.0, estimate=0.001)
    found = list(tmp_path.rglob("TARGET_PASSED.json"))
    m = json.loads(found[0].read_text()) if len(found) == 1 else None
    assert code == 0 and len(rows) == 100 and "WARNING: the spend" in capsys.readouterr().out and m and m["spent"]["source"] == "nostate"


def test_the_no_state_arm_runs_everything_while_the_total_is_under_the_target(tmp_path, monkeypatch):
    code, rows = nostate_reserving(tmp_path, monkeypatch, cost=0.001, cap=1.0, n=60)
    assert len(rows) == 60 and code == 0


# ── the stop rules of the records and the stop deadline ──
def test_the_runner_applies_the_stop_rules_to_each_record(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PROVIDER", "Elsewhere")                                        # the pinned provider is P
    summary, rows = fake_runner(tmp_path, monkeypatch, "fake_res_e", cost=0.001, n=200, cap=100.0, estimate=0.001, start=4, max=4, threads=2)
    assert summary["stop"]["cause"] == "provider" and len(rows) < 200


def test_a_run_in_flight_when_the_stop_comes_is_given_time_to_finish_and_is_kept(tmp_path, monkeypatch):
    (tmp_path / "fake_res_f.py").write_text(FAKE.replace('time.sleep(float(os.environ.get("FAKE_SLEEP", "0.05")))', 'time.sleep(2.5 if run["key"] == "slow" else 0.0)')
                                            .replace('os.environ.get("FAKE_PROVIDER", "P")', '"Elsewhere" if run["key"] == "fast" else "P"'))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("FAKE_COST", "0.001")
    monkeypatch.setenv("FAKE_SHA", SHA)
    out = tmp_path / "out"
    cfg = {"out": str(out), "scripted": True, "workers": 1, "threads": 2, "cap": 100.0, "start": 2, "max": 2, "hold": True, "models": ["m"], "module": "fake_res_f", "monitor_seconds": 0.05,
           "config_sha": SHA, "config": {"models": {"m": {"provider": "P", "estimate_usd_per_run": 0.001}}}}
    summary = R.Runner([{"key": "fast", "model": "m"}, {"key": "slow", "model": "m"}], out, cfg, lambda: {}).run()
    keys = [json.loads(l)["key"] for l in (out / "results.jsonl").read_text().splitlines()]
    assert summary["stop"]["cause"] == "provider" and sorted(keys) == ["fast", "slow"]      # the slow run ended after the stop and its record is kept
    assert R.STOP_GRACE_SECONDS == 60
