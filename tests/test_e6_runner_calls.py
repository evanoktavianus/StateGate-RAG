"""What the runner records about calls: the missing cost, the call counts, the ramp that sees refusals as they happen, the size of the connection pools."""

import json
import multiprocessing as mp
import threading
import time

import pytest

from evalkit import utility
from evalkit.e6 import runner

WF = "knowledge_asset"


@pytest.fixture(scope="module")
def setup():
    world, corpus, oracle, spec = utility.build(WF, 8)
    person = next(p for p in sorted(spec.people) if 0 < sum(od.access(p) is not None for od in oracle.values()) < len(oracle))
    return world, corpus, person


def make_runs(setup, n):
    return [{"key": f"q{i}|filtering|r|m", "qid": f"q{i}", "kind": "content", "workflow": WF, "state": "x", "regulation": False, "condition": "filtering", "role": "r", "model": "m",
             "question": "Berapa kode referensi dokumen itu?", "user": setup[2], "category": "c"} for i in range(n)]


def go(setup, tmp_path, runs, **over):
    cfg = {"out": str(tmp_path), "scripted": True, "workers": 2, "threads": 2, "cap": 10, "start": 4, "max": 4, "models": ["m"], "latency": 0.0, "fail_rate": 0.0, "ramp_seconds": 1000,
           "monitor_seconds": 0.05, "keep_answers": True, **over}
    return runner.Runner(runs, tmp_path, cfg, lambda: {WF: (setup[0], setup[1])}).run()


def rows(tmp_path):
    return [json.loads(l) for l in open(tmp_path / "results.jsonl")]


class NoCost(runner.C.ScriptedTransport):
    def post(self, path, body):
        out = super().post(path, body)
        out["usage"].pop("cost")
        return out


def test_a_reply_without_cost_marks_the_record(setup, tmp_path, monkeypatch):
    go(setup, tmp_path / "with", make_runs(setup, 2))
    assert all(not r.get("cost_missing") and r["cost"] > 0 for r in rows(tmp_path / "with"))
    monkeypatch.setattr(runner.C, "ScriptedTransport", NoCost)
    go(setup, tmp_path / "without", make_runs(setup, 2))
    assert all(r["cost_missing"] is True and r["cost"] == 0.0 for r in rows(tmp_path / "without"))


def test_the_record_holds_the_call_counts_and_the_marker_sums_them(setup, tmp_path):
    runs = make_runs(setup, 3)
    go(setup, tmp_path, runs)
    for r in rows(tmp_path):
        assert r["call_counts"] == {"calls": 2, "attempts": 2, "refused_attempts": 0, "retries": 0, "refused_calls": 0, "other_failed_calls": 0} and "events" not in r
    assert runner.totals_from_records(tmp_path / "results.jsonl")["call_counts"]["calls"] == 6


def test_the_counts_split_refusals_retries_and_other_failures():
    events = [{"outcome": "ok", "attempts": 3, "refused_attempts": 2, "refused": False}, {"outcome": "failed", "attempts": 6, "refused_attempts": 6, "refused": True},
              {"outcome": "failed", "attempts": 3, "refused_attempts": 0, "refused": False}]
    assert runner.call_counts(events) == {"calls": 3, "attempts": 12, "refused_attempts": 8, "retries": 9, "refused_calls": 1, "other_failed_calls": 1}


SEEN = mp.get_context("fork").Event()      # set by the test once the ramp has looked at the refusals; the second call of every run waits for it


class Refusing(runner.C.ScriptedTransport):
    """Every call has used 25 attempts, 14 of them refused (56%); the second call of a run (the one after the tool result) does not return until `SEEN` is set, so no run ends before the ramp has looked."""

    def post(self, path, body):
        out = super().post(path, body)
        if any(m.get("role") == "tool" for m in body["messages"]):
            SEEN.wait(30)
        runner.C.CTX.last_meta = {"attempts": 25, "refused_attempts": 14, "seconds": 0.0, "provider": "scripted"}
        return out


def test_the_ramp_sees_the_refusals_while_the_runs_are_still_going(setup, tmp_path, monkeypatch):
    monkeypatch.setattr(runner.C, "ScriptedTransport", Refusing)
    SEEN.clear()
    cfg = {"out": str(tmp_path), "scripted": True, "workers": 2, "threads": 200, "cap": 10, "start": 300, "max": 400, "models": ["m"], "latency": 0.0, "fail_rate": 0.0, "ramp_seconds": 0.05,
           "monitor_seconds": 0.05, "keep_answers": True, "hold": False, "ramp_step": 100}
    r = runner.Runner(make_runs(setup, 8), tmp_path, cfg, lambda: {WF: (setup[0], setup[1])})

    def release():
        deadline = time.time() + 30
        while time.time() < deadline and not any(h["refused_rate"] > 0 for h in r.history):
            time.sleep(0.01)
        SEEN.set()

    watcher = threading.Thread(target=release)
    watcher.start()
    s = r.run()
    watcher.join()
    seen = [h for h in s["target_history"] if h["refused_rate"] > 0]
    assert seen, "the ramp never saw a refusal while runs were in flight"
    first = seen[0]
    assert first["refused_rate"] > 0.5 and first["inflight"] > 0 and first["target"] == max(100, first["was"] - 100)   # refusals: it goes down by a step, never up
    assert all(100 <= h["target"] <= 400 for h in s["target_history"]) and s["finished"] == 8


def test_the_calls_are_stamped_with_the_time_they_ended():
    got = []

    class Slow:
        def chat(self, *a, **k):
            runner.C.events().append({"t": 0.0, "outcome": "ok", "attempts": 1, "refused_attempts": 0, "refused": False})
            time.sleep(0.2)

    runner.C.CTX.events = []
    before = time.time()
    runner.TappedClient(Slow(), got.append).chat()
    assert got[0][0] >= before + 0.2 - 0.001 and got[0][1:] == ("ok", 1, 0, False)


def test_the_pool_of_a_worker_covers_its_share_of_the_runs_in_flight():
    cfg = {"workers": 24, "start": 300, "max": 1000}
    assert runner.pool_size(cfg) == 42 + runner.POOL_MARGIN and runner.pool_error(cfg) is None
    assert runner.pool_size({"workers": 3, "start": 1, "max": 10}) == 4 + runner.POOL_MARGIN
    assert "under the 1000 runs in flight" in runner.pool_error({**cfg, "pool": 30})                       # 24 x 30 = 720
    assert runner.pool_error({**cfg, "pool": 42}) is None


def test_the_clients_get_that_pool_and_the_runner_refuses_a_pool_that_is_too_small(setup, tmp_path, monkeypatch):
    seen = []

    class Http:
        def __init__(self, key, calllog, **kw):
            seen.append(kw["pool"])

    monkeypatch.setattr(runner.C, "HttpTransport", Http)
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    cfg = {"scripted": False, "workers": 24, "start": 300, "max": 1000, "attempts": 3, "refusal_attempts": 6}
    runner.build_clients(cfg, ["m"], runner.C.CallLog(tmp_path / "c.jsonl"))
    assert seen == [42 + runner.POOL_MARGIN]
    with pytest.raises(ValueError, match="runs in flight"):
        go(setup, tmp_path / "x", make_runs(setup, 1), workers=2, start=300, max=1000, pool=10)
