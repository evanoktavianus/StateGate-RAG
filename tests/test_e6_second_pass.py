"""The run's second pass over runs without a finished record, and the concurrency ramp by a step of the configuration."""

import json
from types import SimpleNamespace

from evalkit.e6 import runcheck, runner

CFG = "c" * 64


def rec(key, **kw):
    r = {"key": key, "qid": "q", "condition": "filtering", "role": "reader", "model": "m", "repeat": 0, "user": "u", "stop_reason": "answered", "answer_now": False,
         "steps": [{"step": 1, "usage": {"prompt_tokens": 1}, "error": None}], "calls": 1, "cost": 0.001, "prompt_tokens": 1, "completion_tokens": 1, "seconds": 1, "config_sha": CFG,
         "providers": ["Relace"], "answer": "ya"}
    r.update(kw)
    return r


class FakeRunner:
    """Stands in for Runner: `passes` is a list of (todo, stop) for each instance, in order; every run() appends records to the shared results file."""

    instances: list = []

    def __init__(self, plan, out, cfg, source):
        FakeRunner.instances.append(self)
        self.results_path, self.n = out / "results.jsonl", len(FakeRunner.instances)
        self.todo = FakeRunner.script[self.n - 1][0]

    def run(self):
        with open(self.results_path, "a") as f:
            for k in self.todo:
                runcheck.append_record(f, rec(k) if FakeRunner.script[self.n - 1][2] else rec(k, stop_reason="model_error", providers=[], answer=None))
        return {"finished": len(self.todo), "total": 3, "spent": 0.0, "seconds": 1, "target_history": [], "stop": FakeRunner.script[self.n - 1][1]}


def setup(monkeypatch, tmp_path, script):
    FakeRunner.instances, FakeRunner.script = [], script
    monkeypatch.setattr(runner, "Runner", FakeRunner)
    (tmp_path / "results.jsonl").write_text(json.dumps(rec("a")) + "\n")
    return [{"key": k} for k in ("a", "b", "c")], {"out": str(tmp_path), "config": {"x": 1}, "config_sha": CFG, "keep_answers": True}


def test_runs_without_a_finished_record_are_run_once_more_and_the_report_counts_them(monkeypatch, tmp_path):
    plan, cfg = setup(monkeypatch, tmp_path, [(["b", "c"], None, False), (["b", "c"], None, True)])      # the first pass leaves b and c as model_error, the second finishes them
    out = runner.run_with_second_pass(plan, cfg, None)
    assert len(FakeRunner.instances) == 2 and out["second_pass"] == {"runs": 2, "still_unfinished": 0} and out["first_pass"]["finished"] == 2
    assert json.loads((tmp_path / "DONE.json").read_text())["second_pass"] == {"runs": 2, "still_unfinished": 0}      # the report on disk is the merged one


def test_a_second_pass_that_does_not_help_reports_what_is_still_unfinished(monkeypatch, tmp_path):
    plan, cfg = setup(monkeypatch, tmp_path, [(["b", "c"], None, False), (["b", "c"], None, False)])
    assert runner.run_with_second_pass(plan, cfg, None)["second_pass"]["still_unfinished"] == 2


def test_there_is_no_second_pass_after_a_stop_without_a_configuration_or_without_work(monkeypatch, tmp_path):
    plan, cfg = setup(monkeypatch, tmp_path, [(["b"], {"cause": "provider"}, False), ([], None, True)])
    assert "second_pass" not in runner.run_with_second_pass(plan, cfg, None) and len(FakeRunner.instances) == 1
    plan, cfg = setup(monkeypatch, tmp_path, [(["b"], None, True), (["c"], None, True)])
    assert "second_pass" not in runner.run_with_second_pass(plan, {**cfg, "config": None}, None) and len(FakeRunner.instances) == 1
    plan, cfg = setup(monkeypatch, tmp_path, [(["b"], None, True), ([], None, True)])
    assert "second_pass" not in runner.run_with_second_pass(plan, cfg, None) and len(FakeRunner.instances) == 2


def test_the_ramp_moves_by_the_step_of_the_configuration_and_goes_down_on_refusals():
    def state(events, target=300):
        return SimpleNamespace(cfg={"hold": False, "ramp_seconds": 0, "start": 100, "max": 3000, "ramp_step": 200}, last_ramp=0.0, events=events, target=target, history=[], inflight=0, finished=0, spent=0.0)

    now = 1000.0
    s = state([])
    runner.Runner.ramp(s, now, 0.2)
    assert s.target == 500                                                                    # up by 200
    s = state([(now - 1, "ok", 10, 1, False)] * 5)                                            # 5 refused of 50 attempts: 10%
    runner.Runner.ramp(s, now, 0.2)
    assert s.target == 100                                                                    # down by 200, never under 100
    s = state([], target=2900)
    runner.Runner.ramp(s, now, 0.2)
    assert s.target == 3000                                                                   # not over the maximum


def test_the_ramp_down_floor_is_100_or_the_start_and_never_above_the_maximum():
    def state(target, start, top):
        return SimpleNamespace(cfg={"hold": False, "ramp_seconds": 0, "start": start, "max": top, "ramp_step": 10}, last_ramp=0.0, events=[(999.0, "ok", 10, 1, False)] * 5, target=target, history=[], inflight=0, finished=0, spent=0.0)

    s = state(25, 20, 40)
    runner.Runner.ramp(s, 1000.0, 0.2)
    assert s.target == 20                                                                    # a start under 100 is the floor
    s = state(40, 20, 40)
    runner.Runner.ramp(s, 1000.0, 0.9)
    assert s.target == 30
    s = state(45, 500, 40)                                                                   # a start above the max: the floor is the max
    runner.Runner.ramp(s, 1000.0, 0.9)
    assert s.target == 40
    s = state(300, 300, 1000)                                                                # production values: 300 -> 290 with a step of 10, and the floor is 100
    runner.Runner.ramp(s, 1000.0, 0.9)
    assert s.target == 290
    s = state(105, 300, 1000)
    runner.Runner.ramp(s, 1000.0, 0.9)
    assert s.target == 100
