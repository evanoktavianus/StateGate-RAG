"""The run-once safety of the E6 runner, checked with the scripted model: provider and configuration hash on every record, atomic writes, restart, stop rules, configuration flags.
No call to the model service."""

import json

import pytest

from evalkit import utility
from evalkit.e6 import runcheck, runner

WF = "knowledge_asset"
SHA = "abc123"


@pytest.fixture(scope="module")
def setup():
    world, corpus, oracle, spec = utility.build(WF, 8)
    person = next(p for p in sorted(spec.people) if 0 < sum(od.access(p) is not None for od in oracle.values()) < len(oracle))
    return world, corpus, person


def make_runs(setup, n, cond="filtering"):
    person = setup[2]
    return [{"key": f"q{i}|{cond}|non_reader|m", "qid": f"q{i}", "kind": "content", "workflow": WF, "state": "x", "regulation": False, "condition": cond, "role": "non_reader", "model": "m",
             "question": "Berapa kode referensi dokumen itu?", "user": person, "category": "c"} for i in range(n)]


def go(setup, tmp_path, runs, **over):
    world, corpus, _ = setup
    cfg = {"out": str(tmp_path), "scripted": True, "workers": 2, "threads": 2, "cap": 10, "start": 4, "max": 4, "models": ["m"], "latency": 0.0, "fail_rate": 0.0, "ramp_seconds": 1000,
           "monitor_seconds": 0.05, "config_sha": SHA, **over}
    runner.CONFIG_SHA = cfg["config_sha"]
    return runner.Runner(runs, tmp_path, cfg, lambda: {WF: (world, corpus)}).run()


def rows(tmp_path):
    return [json.loads(l) for l in open(tmp_path / "results.jsonl")]


def record(key="k", model="m", cost=0.01, stop_reason="answered", providers=("Relace",), config=SHA):
    return {"key": key, "qid": "q", "condition": "filtering", "role": "r", "model": model, "repeat": 0, "user": "u", "stop_reason": stop_reason, "answer_now": False, "answer": "ya",
            "steps": [{"usage": {"cost_usd": cost}}], "calls": 1, "cost": cost, "prompt_tokens": 1, "completion_tokens": 1, "seconds": 1.0, "config_sha": config, "providers": list(providers)}


def test_records_carry_the_configuration_hash_and_the_provider(setup, tmp_path):
    s = go(setup, tmp_path, make_runs(setup, 4))
    assert s["stop"] is None and s["config_sha"] == SHA and s["providers"] == {"scripted": 4}
    for r in rows(tmp_path):
        assert r["config_sha"] == SHA and r["providers"] == ["scripted"]
        assert runcheck.problems(r, SHA, answers_kept=False) == []


def test_a_restart_skips_only_valid_finished_records(setup, tmp_path):
    runs = make_runs(setup, 5)
    go(setup, tmp_path, runs[:1])
    good = rows(tmp_path)[0]
    other = {**good, "key": runs[1]["key"], "config_sha": "another"}
    failed = {**good, "key": runs[2]["key"], "stop_reason": "model_error", "providers": []}
    with open(tmp_path / "results.jsonl", "w") as f:
        for r in (good, other, failed):
            f.write(json.dumps(r) + "\n")
        f.write(json.dumps({**good, "key": runs[3]["key"]})[:60])  # cut by a crash, no newline
    s = go(setup, tmp_path, runs)
    text = (tmp_path / "results.jsonl").read_text()
    assert text.endswith("\n")
    keys = []
    for line in text.splitlines():
        try:
            keys.append(json.loads(line)["key"])
        except json.JSONDecodeError:
            keys.append(None)
    assert keys.count(runs[0]["key"]) == 1                       # the valid record was not run again
    assert all(keys.count(r["key"]) >= 1 for r in runs[1:])      # the others were
    assert s["runs_rerun"] == 2 and s["stop"] is None
    done, _ = runcheck.finished_keys(tmp_path / "results.jsonl", SHA, answers_kept=False)
    assert done == {r["key"] for r in runs}


def test_the_provider_stop():
    stops = runcheck.Stops({"m": "Relace"}, {}, cap=100)
    assert stops.add(record(providers=("Relace",))) is None
    assert stops.add(record(providers=("scripted",)))["cause"] == "provider"
    assert stops.add(record(providers=()))["cause"] == "provider"
    assert runcheck.Stops({}, {}, cap=100).add(record(providers=("scripted",))) is None


def test_the_error_rate_and_spend_stops_and_the_cost_warning():
    stops = runcheck.Stops({}, {"m": 0.01}, cap=1000)
    got = [stops.add(record(f"k{i}", cost=0.016)) for i in range(100)]
    assert got == [None] * 100 and len(stops.take_warnings()) == 1                                # the cost factor warns and never stops
    stops = runcheck.Stops({}, {}, cap=1000)
    got = [stops.add(record(f"k{i}", stop_reason="model_error" if i in (10, 50, 90) else "answered")) for i in range(100)]
    assert got[99]["cause"] == "error_rate" and not any(got[:99])
    stops = runcheck.Stops({}, {}, cap=0.05)
    assert [stops.add(record(f"k{i}", cost=0.02)) for i in range(3)] == [None] * 3 and len(stops.take_warnings()) == 1     # past the cost target: a warning, no stop


def test_append_record_leaves_a_complete_line(tmp_path):
    p = tmp_path / "r.jsonl"
    with open(p, "a") as f:
        runcheck.append_record(f, record("a"))
        assert p.read_text().endswith("\n") and json.loads(p.read_text())["key"] == "a"
        runcheck.append_record(f, record("b"))
    assert [json.loads(l)["key"] for l in p.read_text().splitlines()] == ["a", "b"]


def test_a_run_that_ends_in_model_error_is_a_counted_record(setup, tmp_path):
    s = go(setup, tmp_path, make_runs(setup, 3), fail_rate=1.0)
    rs = rows(tmp_path)
    assert len(rs) == 3 and all(r["stop_reason"] == "model_error" and r["calls"] >= 1 and r["providers"] == [] for r in rs)
    assert all(runcheck.problems(r, SHA, answers_kept=False) == [] for r in rs)
    assert s["model_error_runs"] == 3 and s["finished"] == 3 and s["providers"] == {}
    s = go(setup, tmp_path, make_runs(setup, 3))  # a restart runs them again
    assert s["runs_rerun"] == 3 and s["model_error_runs"] == 0


def test_a_failed_call_is_logged_without_a_provider(setup, tmp_path):
    go(setup, tmp_path, make_runs(setup, 1), fail_rate=1.0)
    calls = [json.loads(l) for p in (tmp_path / "calls").glob("calls-*.jsonl") for l in open(p)]
    assert calls and all(c["outcome"] == "failed" and c["provider"] is None for c in calls)


def test_flags_that_the_configuration_decides_are_refused(tmp_path):
    for flag in (["--cap", "5"], ["--provider", "Relace"], ["--answer-now"]):
        with pytest.raises(SystemExit) as e:
            runner.main(["--plan", "x.json", "--config", "c.json", *flag])
        assert e.value.code == 2
    assert runner.conflicts(["--plan", "x.json", "--cap", "5"]) is None


def test_the_configuration_sets_the_run(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"cap_usd": 3, "cap_slices": {"runner": 2, "nostate": 0.5, "judges": {}}, "step_limit": 5, "answer_now": True, "attempts": 8, "temperature": 0.2, "seed": 7, "window": 10,
                             "models": {"m": {"provider": "Relace", "max_tokens": 123, "estimate_usd_per_run": 0.01}}}))
    cfg = runner.apply_config({"scripted": True, "cap": 99}, p)
    assert cfg["cap"] == 3 and cfg["step_limit"] == 5 and cfg["answer_now"] and cfg["attempts"] == 3 and cfg["config_sha"] == runcheck.load_config(p)[1]
    stops = runner.stops_for(cfg)
    assert stops.pinned == {"m": ["Relace"]} and stops.estimate == {"m": 0.01} and stops.window == 10 and stops.cap == 3
    c = runner.build_clients(cfg, ["m"], runner.C.CallLog(tmp_path / "calls.jsonl"))["m"]
    assert (c.settings.max_tokens, c.settings.temperature, c.seed) == (123, 0.2, 7)


def test_records_and_summary_carry_the_cap_and_the_concurrency_and_a_raised_cap_is_resumed_without_rerunning(setup, tmp_path):
    runs = make_runs(setup, 6)
    s1 = go(setup, tmp_path, runs[:3], cap=7.5, start=3, max=4, ramp_step=2)
    assert s1["cap_usd"] == 7.5 and s1["concurrency"] == {"start": 3, "step": 2, "max": 4, "seconds": 1000}
    for r in rows(tmp_path):
        assert r["cap_usd"] == 7.5 and r["concurrency"]["start"] == 3 and r["concurrency"]["max"] == 4 and r["concurrency"]["target"] == 3
        assert runcheck.problems(r, SHA, answers_kept=False) == []
    s2 = go(setup, tmp_path, runs, cap=12.5, start=3, max=4, ramp_step=2)                  # the same configuration hash, a higher cap
    assert s2["runs_rerun"] == 0 and s2["finished"] == 6 and len(rows(tmp_path)) == 6      # the finished runs are not run again
    runner.begin_run(tmp_path, "p" * 64)
    runner.write_marker(tmp_path, s2, tmp_path / "results.jsonl")
    done = json.loads((tmp_path / "DONE.json").read_text())
    assert done["cap_usd"] == 12.5 and done["cap_usd_seen"] == [7.5, 12.5] and len(done["concurrency_seen"]) == 1 and "target" not in done["concurrency_seen"][0]


def test_the_limits_of_a_run_come_from_its_configuration_file(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"cap_usd": 3, "cap_slices": {"runner": 2, "nostate": 0.5, "judges": {}}, "keep_answers": True, "concurrency": {"start": 20, "step": 5, "max": 40, "seconds": 7}}))
    cfg = runner.apply_config({"scripted": False}, p)
    assert runner.limits_of(cfg) == {"cap_usd": 3.0, "concurrency": {"start": 20, "step": 5, "max": 40, "seconds": 7}}
    p.write_text(json.dumps({"cap_usd": 99, "cap_slices": {"runner": 2, "nostate": 0.5, "judges": {}}, "keep_answers": True, "concurrency": {"start": 1, "step": 1, "max": 2, "seconds": 1}}))
    assert runner.apply_config({"scripted": False}, p)["config_sha"] == cfg["config_sha"]
