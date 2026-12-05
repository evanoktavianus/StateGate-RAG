"""The cost factor (a mean cost over `cost_factor` times the estimate) is a warning, never a stop, in the runner and the no-state arm; the no-state arm starts no run once it sees the ceiling."""

import json

import pytest

from evalkit.e6 import nostate as N
from evalkit.e6 import runcheck
from evalkit.e6 import spend
from test_e6_spend import fake_world, nostate_inputs
from test_e6_runner_stages import run_stage, stage_plan


@pytest.fixture(autouse=True)
def no_extra_folders():
    spend.count_spend_in([])
    yield
    spend.count_spend_in([])


def test_the_cost_factor_never_stops_the_stop_rules_and_warns_once_per_model():
    stops = runcheck.Stops({}, {"m": 0.001, "n": 0.001}, cap=1000, window=5, cost_factor=1.5)
    rec = lambda i, model: {"key": f"k{i}", "model": model, "stop_reason": "answered", "providers": [], "cost": 0.05}
    got = [stops.add(rec(i, "m")) for i in range(300)] + [stops.add(rec(i, "n")) for i in range(300)]
    assert got == [None] * 600
    assert len(stops.take_warnings()) == 2 and stops.take_warnings() == []


def test_a_runner_whose_runs_cost_far_over_the_estimate_goes_on_and_warns_once(tmp_path, monkeypatch, capsys):
    summary, recs, out = run_stage(tmp_path, monkeypatch, "fake_cw_a", stage_plan("a", 30, 1), cap=100.0, cost=0.05, config={"models": {"m": {"provider": "P", "estimate_usd_per_run": 0.001}}, "window": 5, "cost_factor": 1.5})
    text = capsys.readouterr().out
    assert summary["stop"] is None and len(recs) == 30                                         # 50 times the estimate: nothing stops
    assert text.count("WARNING: the mean cost of the last 5 runs of m") == 1


def test_a_no_state_arm_whose_runs_cost_far_over_the_estimate_goes_on_and_warns_once(tmp_path, monkeypatch, capsys):
    argv, folder = nostate_inputs(tmp_path, 8, cap=100.0)
    cfg = json.loads((tmp_path / "cfg.json").read_text())
    cfg["models"] = {"m": {"provider": "Relace", "estimate_usd_per_run": 0.001}}
    cfg["window"], cfg["cost_factor"] = 5, 1.5
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    fake_world(monkeypatch, 0.05)
    assert N.main(argv) == 0
    recs = [json.loads(l) for l in (folder / "nostate_results.jsonl").read_text().splitlines()]
    assert len(recs) == 8 and capsys.readouterr().out.count("WARNING: the mean cost of the last 5 runs of m") == 1


def test_the_no_state_arm_starts_no_run_once_the_spend_cannot_be_counted(tmp_path, monkeypatch, capsys):
    argv, folder = nostate_inputs(tmp_path, 6, cap=100.0)
    fake_world(monkeypatch, 0.001)
    real, calls = spend.check_cap, []

    def uncountable_after_start(*a, **k):
        calls.append(1)
        return None if len(calls) == 1 else {"cause": "cost_missing", "detail": "the spend cannot be counted: another source wrote a record without a cost"}    # the start check passes, the next one fails
    monkeypatch.setattr(spend, "check_cap", uncountable_after_start)
    assert N.main(argv) == 1
    assert not (folder / "nostate_results.jsonl").exists() or (folder / "nostate_results.jsonl").read_text() == ""
    assert "STOP cost_missing" in capsys.readouterr().out
