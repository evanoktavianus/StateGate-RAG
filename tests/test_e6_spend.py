"""One spending total for a run folder: the runner's results, the no-state results and the judge ledger count together against the one cap."""

import gzip
import json
import math
import threading

import pytest

from evalkit import retrieval_utility as U
from evalkit import utility
from evalkit.e6 import nostate as N
from evalkit.e6 import runcheck, runner, spend
from evalkit.e6 import runner as R

WF = "knowledge_asset"


def lines(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def seed(folder, runner_cost=0.0, nostate_cost=0.0, judge_cost=0.0):
    """Costs already on disk: one record in each results file and one ledger line."""
    folder.mkdir(parents=True, exist_ok=True)
    if runner_cost:
        lines(folder / "results.jsonl", [{"key": "old-r", "cost": runner_cost}])
    if nostate_cost:
        lines(folder / "nostate_results.jsonl", [{"key": "old-n", "cost": nostate_cost}])
    if judge_cost:
        spend.record_judge_call(folder, "gate", judge_cost, key="old-j")


# ── the module ──
def test_the_total_sums_the_three_files(tmp_path):
    seed(tmp_path, 1.25, 0.5, 0.125)
    assert spend.total_spent(tmp_path) == pytest.approx(1.875)
    b = spend.breakdown(tmp_path)
    assert (b["runner"], b["nostate"], b["judges"], b["total"]) == (1.25, 0.5, {"gate": 0.125}, pytest.approx(1.875))
    assert b["record_sum"] == {"runner": 1.25, "nostate": 0.5, "judges": {"gate": 0.125}} and b["calllog_sum"] == {"runner": 0.0, "nostate": 0.0, "judges": {}}


def test_an_empty_folder_has_spent_nothing(tmp_path):
    assert spend.total_spent(tmp_path) == 0.0 and spend.total_spent(tmp_path / "missing") == 0.0


def test_every_record_counts_in_each_results_file_a_rerun_is_another_paid_attempt(tmp_path):
    lines(tmp_path / "results.jsonl", [{"key": "a", "cost": 5.0}, {"key": "b", "cost": 1.0}, {"key": "a", "cost": 2.0}])
    lines(tmp_path / "nostate_results.jsonl", [{"key": "a", "cost": 7.0}, {"key": "a", "cost": 0.5}])    # the same key in the other file is another run
    assert spend.breakdown(tmp_path)["runner"] == 8.0 and spend.breakdown(tmp_path)["nostate"] == 7.5


def test_every_ledger_line_counts_even_with_the_same_key(tmp_path):
    spend.record_judge_call(tmp_path, "gate", 0.25, key="k")
    spend.record_judge_call(tmp_path, "gate", 0.25, key="k")
    spend.record_judge_call(tmp_path, "follow", 0.5)
    assert spend.breakdown(tmp_path)["judges"] == {"gate": 0.5, "follow": 0.5} and spend.total_spent(tmp_path) == 1.0


def test_a_ledger_line_has_the_judge_the_cost_the_key_and_a_time(tmp_path):
    spend.record_judge_call(tmp_path, "gate", 0.125, key="q1")
    row = json.loads((tmp_path / "judge_spend.jsonl").read_text())
    assert set(row) == {"judge", "cost", "key", "t"} and (row["judge"], row["cost"], row["key"]) == ("gate", 0.125, "q1") and row["t"] > 0


@pytest.mark.parametrize("cost", [None, float("nan"), float("inf"), -0.01, True, "0.1"])
def test_a_judge_call_without_a_usable_cost_raises_and_writes_nothing(tmp_path, cost):
    with pytest.raises(spend.SpendError):
        spend.record_judge_call(tmp_path, "gate", cost)
    assert not (tmp_path / "judge_spend.jsonl").exists()


@pytest.mark.parametrize("bad", [{"key": "k"}, {"key": "k", "cost": None}, {"key": "k", "cost": float("nan")}, {"key": "k", "cost": -1.0}, {"key": "k", "cost": 0.1, "cost_missing": True},
                                 {"key": "k", "cost": "0.1"}])
@pytest.mark.parametrize("name", ["results.jsonl", "nostate_results.jsonl", "judge_spend.jsonl"])
def test_a_record_without_a_usable_cost_makes_the_total_raise(tmp_path, name, bad):
    lines(tmp_path / name, [{"key": "ok", "judge": "gate", "cost": 0.1}, {"judge": "gate", **bad}])
    with pytest.raises(spend.SpendError):
        spend.total_spent(tmp_path)
    stop = spend.check_cap(tmp_path, 1000.0)
    assert stop["cause"] == "cost_missing" and "cannot be counted" in stop["detail"]


def test_a_cost_of_zero_is_a_cost(tmp_path):
    lines(tmp_path / "results.jsonl", [{"key": "k", "cost": 0}])
    assert spend.total_spent(tmp_path) == 0.0


def test_a_cut_line_is_not_counted_in_results_and_a_complete_line_that_is_not_json_raises_in_the_ledger(tmp_path):
    (tmp_path / "results.jsonl").write_text(json.dumps({"key": "a", "cost": 1.0}) + '\n{"key": "b", "cos\n' + json.dumps({"key": "c", "cost": 2.0}) + '\n{"key": "d", "cost": 9')
    assert spend.total_spent(tmp_path) == 3.0
    (tmp_path / "judge_spend.jsonl").write_text('{"judge": "gate", "cost": 1.0, "key": null, "t": 1}\n{"judge": "gate", "co\n')
    with pytest.raises(spend.SpendError):
        spend.total_spent(tmp_path)


def test_the_total_follows_a_file_that_grows_and_one_that_is_replaced(tmp_path):
    p = tmp_path / "results.jsonl"
    lines(p, [{"key": "a", "cost": 1.0}])
    assert spend.total_spent(tmp_path) == 1.0
    lines(p, [{"key": "b", "cost": 2.0}, {"key": "a", "cost": 4.0}])
    assert spend.total_spent(tmp_path) == 7.0                       # every record counts
    p.write_text(json.dumps({"key": "z", "cost": 0.5, "pad": "x" * 400}) + "\n")           # the file is rewritten, shorter and different
    assert spend.total_spent(tmp_path) == 0.5
    p.unlink()
    assert spend.total_spent(tmp_path) == 0.0


def test_a_file_cut_back_to_an_earlier_prefix_is_counted_as_it_now_is(tmp_path):
    p = tmp_path / "results.jsonl"
    lines(p, [{"key": "a", "cost": 1.0, "pad": "x" * 300}, {"key": "b", "cost": 2.0}, {"key": "c", "cost": 4.0}])     # the first line is longer than what identifies the file
    assert spend.total_spent(tmp_path) == 7.0
    first = p.read_text().splitlines(keepends=True)[:2]
    p.write_text("".join(first))
    assert spend.total_spent(tmp_path) == 3.0


def test_a_failed_read_does_not_count_twice_what_it_read(tmp_path):
    spend.record_judge_call(tmp_path, "gate", 1.0)
    lines(tmp_path / "judge_spend.jsonl", [{"judge": "gate", "cost": 2.0}, {"judge": "gate"}])
    for _ in range(2):
        with pytest.raises(spend.SpendError):
            spend.total_spent(tmp_path)
    (tmp_path / "judge_spend.jsonl").write_text((tmp_path / "judge_spend.jsonl").read_text().splitlines()[0] + "\n" + json.dumps({"judge": "gate", "cost": 2.0}) + "\n")
    assert spend.total_spent(tmp_path) == 3.0


def test_the_target_is_shared_by_the_three_sources_and_only_marks(tmp_path):
    cap = 10.0
    seed(tmp_path, 6.0)
    assert spend.check_cap(tmp_path, cap) is None and spend.target_marker(tmp_path) is None
    seed(tmp_path, 0, 3.0)
    assert spend.check_cap(tmp_path, cap) is None and spend.target_marker(tmp_path) is None      # 60% + 30%
    spend.record_judge_call(tmp_path, "gate", 2.0)
    assert spend.check_cap(tmp_path, cap) is None                                                # + 20%: no stop
    m = spend.target_marker(tmp_path)["spent"]
    assert m["spent"] == 11.0 and m["target"] == cap and m["source"] == "runner"


def test_a_projected_spend_at_the_target_is_marked_as_projected_and_not_as_spent(tmp_path):
    seed(tmp_path, 6.0)
    assert spend.check_cap(tmp_path, 10.0, extra_usd=3.9) is None and spend.target_marker(tmp_path) is None
    assert spend.check_cap(tmp_path, 10.0, extra_usd=4.0, who="nostate") is None
    m = spend.target_marker(tmp_path)
    assert set(m) == {"projected"} and m["projected"]["projected"] == 10.0 and m["projected"]["spent"] == 6.0 and m["projected"]["source"] == "nostate"
    assert spend.check_cap(tmp_path, 10.0, extra_usd=9.0) is None and spend.target_marker(tmp_path) == m       # written once per kind


def test_each_source_alone_under_the_target_leaves_no_marker(tmp_path):
    for i, (r, n, j) in enumerate([(9.9, 0, 0), (0, 9.9, 0), (0, 0, 9.9)]):
        seed(tmp_path / str(i), r, n, j)
        assert spend.check_cap(tmp_path / str(i), 10.0) is None and spend.target_marker(tmp_path / str(i)) is None


# ── Stops ──
def test_stops_start_from_the_spend_on_disk_and_warn_at_the_target_summed_over_all_three(tmp_path):
    seed(tmp_path, 0.6, 0.3, 0.05)
    s = runcheck.Stops({}, {}, 1.0, spend_total=lambda: spend.total_spent(tmp_path))
    assert s.spent == pytest.approx(0.95)
    rec = {"key": "k", "model": "m", "stop_reason": "answered", "providers": [], "cost": 0.02}
    lines(tmp_path / "results.jsonl", [rec])
    assert s.add(rec) is None and s.spent == pytest.approx(0.97)
    spend.record_judge_call(tmp_path, "follow", 0.04)                  # a judge spends meanwhile
    lines(tmp_path / "results.jsonl", [{**rec, "key": "k2"}])
    # by hand: runner records 0.6 (old-r) + 0.02 (k) + 0.02 (k2) = 0.64; no-state 0.3; judge ledger 0.05 (old-j) + 0.04 (follow) = 0.09; 0.64 + 0.3 + 0.09 = 1.03
    assert s.add({**rec, "key": "k2"}) is None and s.take_warnings() == ["WARNING: spent 1.0300 USD, the cost target (cap_usd) is 1; the run goes on"]
    assert s.add({**rec, "key": "k3"}) is None and s.take_warnings() == []                          # said once


def test_stops_stop_when_the_spend_cannot_be_read(tmp_path):
    lines(tmp_path / "results.jsonl", [{"key": "x", "cost": None}])
    s = runcheck.Stops({}, {}, 1.0, spend_total=lambda: spend.total_spent(tmp_path))
    got = s.add({"key": "k", "model": "m", "stop_reason": "answered", "providers": [], "cost": 0.0})
    assert got["cause"] == "cost_missing" and "cannot be counted" in got["detail"]


def test_stops_without_a_total_start_from_the_base_they_are_given():
    s = runcheck.Stops({}, {}, 1.0, spent_base=0.9)
    assert s.spent == 0.9
    assert s.add({"key": "k", "model": "m", "stop_reason": "answered", "providers": [], "cost": 0.2}) is None and "target" in s.take_warnings()[0]


def test_the_provider_is_compared_without_regard_to_case():
    pin = {"m": "Relace"}
    rec = {"key": "k", "model": "m", "stop_reason": "answered", "cost": 0.0}
    assert runcheck.Stops(pin, {}, 9).add({**rec, "providers": ["relace"]}) is None and runcheck.Stops(pin, {}, 9).add({**rec, "providers": ["RELACE"]}) is None
    assert runcheck.Stops(pin, {}, 9).add({**rec, "providers": ["Relacex"]})["cause"] == "provider"
    cfg = {"cap": 9.0, "config": {"models": {"m": {"provider": "Relace"}}}}
    assert runner.stops_for(cfg).add({**rec, "providers": ["relace"]}) is None


# ── the runner ──
@pytest.fixture(scope="module")
def world():
    w, corpus, oracle, spec = utility.build(WF, 8)
    person = next(p for p in sorted(spec.people) if 0 < sum(od.access(p) is not None for od in oracle.values()) < len(oracle))
    return w, corpus, person


def make_runs(world, n):
    return [{"key": f"q{i}|filtering|r|m", "qid": f"q{i}", "kind": "content", "workflow": WF, "state": "x", "regulation": False, "condition": "filtering", "role": "r", "model": "m",
             "question": "Berapa kode referensi dokumen itu?", "user": world[2], "category": "c"} for i in range(n)]


def go(world, folder, runs, **over):
    cfg = {"out": str(folder), "scripted": True, "workers": 1, "threads": 2, "cap": 100.0, "start": 2, "max": 2, "models": ["m"], "latency": 0.0, "fail_rate": 0.0, "ramp_seconds": 1000,
           "monitor_seconds": 0.05, "keep_answers": True, **over}
    return runner.Runner(runs, folder, cfg, lambda: {WF: (world[0], world[1])}).run()


def one_run_cost(world, tmp_path):
    go(world, tmp_path / "probe", make_runs(world, 1))
    return json.loads((tmp_path / "probe" / "results.jsonl").read_text())["cost"]


def test_a_restart_remembers_the_spend_of_all_three_files_and_goes_on_past_the_shared_target(world, tmp_path):
    c = one_run_cost(world, tmp_path)
    folder = tmp_path / "run"
    seed(folder, 0.6 * 1.0, 0.3 * 1.0, 0.1 * 1.0 - 0.5 * c)           # everything but half a run's cost is already spent
    s = go(world, folder, make_runs(world, 8), cap=1.0)
    assert s["stop"] is None and s["finished"] == 8 and spend.target_marker(folder)["spent"]["spent"] >= 1.0
    assert spend.total_spent(folder) >= 1.0 and s["spent"] == pytest.approx(spend.total_spent(folder), abs=1e-4)


def test_a_restart_with_the_target_already_reached_runs_everything_and_marks_it(world, tmp_path):
    folder = tmp_path / "run"
    seed(folder, 0.5, 0.3, 0.2)
    s = go(world, folder, make_runs(world, 4), cap=1.0)
    assert s["stop"] is None and s["finished"] == 4 and spend.target_marker(folder)["spent"]["spent"] == 1.0


def test_the_summary_spent_starts_from_what_the_folder_holds(world, tmp_path):
    folder = tmp_path / "run"
    seed(folder, 1.0, 2.0, 4.0)
    s = go(world, folder, make_runs(world, 2), cap=100.0)
    assert s["spent"] == pytest.approx(spend.total_spent(folder), abs=1e-4) and spend.total_spent(folder) > 7.0 and s["stop"] is None


def test_a_restart_with_an_uncountable_cost_in_the_folder_refuses_to_start(world, tmp_path):
    lines(tmp_path / "judge_spend.jsonl", [{"judge": "gate", "cost": None}])
    with pytest.raises(spend.SpendError):
        go(world, tmp_path, make_runs(world, 1))


def test_the_periodic_check_marks_the_target_when_a_judge_spends_while_no_run_ends(world, tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    cfg = {"out": str(folder), "scripted": True, "workers": 1, "threads": 2, "cap": 1.0, "start": 2, "max": 2, "models": ["m"], "keep_answers": True}
    r = runner.Runner(make_runs(world, 2), folder, cfg, lambda: {WF: (world[0], world[1])})
    r.check(0.0, 0.0)
    assert r.stop is None
    spend.record_judge_call(folder, "gate", 1.0)
    r.check(0.0, 0.0)
    assert r.stop is None and r.spent == 1.0 and spend.target_marker(folder)["spent"]["spent"] == 1.0


def test_a_judge_spending_during_the_run_is_counted_and_marks_the_target_but_does_not_stop_it(world, tmp_path, monkeypatch):
    folder = tmp_path / "run"
    c = one_run_cost(world, tmp_path)
    real = runner.Runner.accept
    done = []

    def accept(self, res, f):
        real(self, res, f)
        if not done:                                                   # after the first record a judge spends the rest of the cap
            done.append(1)
            spend.record_judge_call(folder, "gate", 1.0)
    monkeypatch.setattr(runner.Runner, "accept", accept)
    s = go(world, folder, make_runs(world, 8), cap=1.0 + 0.5 * c, workers=1, threads=2, start=2, max=2)
    assert s["stop"] is None and s["finished"] == 8 and spend.target_marker(folder)["spent"]["source"] in ("runner",)
    assert s["spent"] == pytest.approx(spend.total_spent(folder), abs=1e-4) and s["spent"] >= 1.0       # the summary counts what the judge spent too


def test_the_sample_results_file_is_the_one_counted(world, tmp_path):
    lines(tmp_path / "results-sample.jsonl", [{"key": "old", "cost": 5.0}])
    s = go(world, tmp_path, make_runs(world, 1), results="results-sample.jsonl", cap=100.0)
    assert s["spent"] >= 5.0 and spend.total_spent(tmp_path, results_name="results-sample.jsonl") > 5.0 and spend.total_spent(tmp_path) == spend.total_spent(tmp_path, results_name="results-sample.jsonl")


# ── workers x threads ──
def test_the_threads_must_cover_the_runs_in_flight():
    cfg = {"workers": 24, "threads": 24, "start": 300, "max": 1000}
    assert "24 workers x 24 threads is 576, under the 1000 runs in flight" == runner.threads_error(cfg)
    assert runner.threads_error({**cfg, "threads": 42}) is None and runner.threads_error({**cfg, "workers": 40, "threads": 25}) is None
    assert runner.threads_error({**cfg, "threads": 41, "workers": 24}) is not None             # 984


def test_the_runner_refuses_to_construct_with_too_few_threads(world, tmp_path):
    with pytest.raises(ValueError, match="threads"):
        go(world, tmp_path, make_runs(world, 1), workers=1, threads=2, start=4, max=4)


def test_main_exits_2_with_a_message_when_the_threads_are_too_few(tmp_path, capsys):
    plan = tmp_path / "plan.json"
    plan.write_text("[]")
    example = runner.Path(runner.__file__).parent / "e6_config.example.json"
    with pytest.raises(SystemExit) as e:
        runner.main(["--plan", str(plan), "--out", str(tmp_path), "--config", str(example), "--workers", "24", "--threads", "24"])
    assert e.value.code == 2 and "24 workers x 24 threads" in capsys.readouterr().out


# ── nostate ──
CFG = {"keep_answers": True, "answer_now": False, "step_limit": 8, "models": {"m": {"provider": "Relace"}}}


def nostate_inputs(tmp_path, n, cap):
    answers = tmp_path / "answers.jsonl.gz"
    with gzip.open(answers, "wt", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps({"pair": f"q{i}|reader|m|0", "condition": "filtering"}) + "\n")
    plan = [{"key": f"q{i}|filtering|reader|m|0", "qid": f"q{i}", "condition": "filtering", "role": "reader", "model": "m", "user": "u", "workflow": "w", "regulation": False,
             "question": "q?", "repeat": 0} for i in range(n)]
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    slices = {"runner": cap * 1e-12, "nostate": cap * (1 - 1e-12), "judges": {}}                  # the arm's slice is the whole cap bar a sliver: the shared total is what stops it
    (tmp_path / "cfg.json").write_text(json.dumps({**CFG, "cap_usd": cap, "cap_slices": slices}))
    folder = tmp_path / "run"
    folder.mkdir(exist_ok=True)
    R.begin_run(folder, "p" * 64)
    return ["--plan", str(tmp_path / "plan.json"), "--answers", str(answers), "--out", str(folder / "nostate_results.jsonl"), "--config", str(tmp_path / "cfg.json"), "--workers", "1"], folder


def fake_world(monkeypatch, cost):
    monkeypatch.setattr(U, "setup", lambda: None)
    monkeypatch.setattr(U, "G", {"syn": ({"w": object()}, "corpus"), "reg": (object(), "corpus")})
    monkeypatch.setattr(N, "DocumentService", lambda *a, **k: object())
    monkeypatch.setattr(N.pgstore, "wrap", lambda *a, **k: None)
    monkeypatch.setattr(R, "CondWorld", lambda world, cond: None)
    monkeypatch.setattr(R, "build_clients", lambda cfg, models, calllog, pool=80: {m: object() for m in models})

    def execute(run, clients, services):
        return {"key": run["key"], "qid": run["qid"], "condition": run["condition"], "role": run["role"], "model": run["model"], "user": run["user"], "repeat": run["repeat"],
                "stop_reason": "answered", "answer_now": False, "steps": [{"step": 1, "usage": {"prompt_tokens": 1}, "error": None}], "calls": 1, "cost": cost, "prompt_tokens": 1,
                "completion_tokens": 1, "seconds": 0.1, "config_sha": R.CONFIG_SHA, "providers": ["Relace"], "answer": "jawaban", "events": [], "finished": True}
    monkeypatch.setattr(R, "execute", execute)


def test_nostate_remembers_the_runner_and_the_judges_and_goes_on_past_the_shared_target(tmp_path, monkeypatch):
    argv, folder = nostate_inputs(tmp_path, 6, cap=1.0)
    fake_world(monkeypatch, 0.25)
    seed(folder, 0.3, 0.2, 0.2)                                       # 0.7 of 1.0 on disk before the arm starts; two runs of 0.25 reach 1.2
    assert N.main(argv) == 0
    rows = (folder / "nostate_results.jsonl").read_text().splitlines()
    assert len(rows) == 6 + 1                                         # the seeded record and all six runs
    assert json.loads((folder / N.MARKER).read_text())["stopped"] is False and spend.target_marker(folder)["spent"]["source"] == "nostate"


def test_nostate_counts_its_own_earlier_records_after_a_restart(tmp_path, monkeypatch):
    argv, folder = nostate_inputs(tmp_path, 8, cap=1.0)
    fake_world(monkeypatch, 0.25)
    seed(folder, 0, 0.5)
    assert N.main(argv) == 0 and len((folder / "nostate_results.jsonl").read_text().splitlines()) == 1 + 8


def test_nostate_with_the_target_already_reached_warns_and_runs_everything(tmp_path, monkeypatch, capsys):
    argv, folder = nostate_inputs(tmp_path, 3, cap=1.0)
    fake_world(monkeypatch, 0.25)
    seed(folder, 0.5, 0.0, 0.5)
    assert N.main(argv) == 0
    assert "WARNING: the spend" in capsys.readouterr().out and len((folder / "nostate_results.jsonl").read_text().splitlines()) == 3 and json.loads((folder / N.MARKER).read_text())["stopped"] is False


def test_nostate_refuses_to_start_when_a_cost_in_the_folder_cannot_be_counted(tmp_path, monkeypatch, capsys):
    argv, folder = nostate_inputs(tmp_path, 3, cap=1.0)
    fake_world(monkeypatch, 0.25)
    lines(folder / "results.jsonl", [{"key": "x", "cost": None}])
    assert N.main(argv) == 2 and "cannot be counted" in capsys.readouterr().out and not (folder / "nostate_results.jsonl").exists()


# ── a line that is being written ──
def test_an_unterminated_last_line_in_the_ledger_is_not_counted_yet_and_is_taken_when_it_is_complete(tmp_path):
    spend.record_judge_call(tmp_path, "gate", 1.0)
    path = tmp_path / "judge_spend.jsonl"
    with open(path, "ab") as f:
        f.write(b'{"judge": "gate", "cost": 2.5, "key": nu')
    assert spend.total_spent(tmp_path) == 1.0 and spend.check_cap(tmp_path, 1.5) is None       # no error, not counted, no stop
    with open(path, "ab") as f:
        f.write(b'll, "t": 1}\n')
    assert spend.total_spent(tmp_path) == 3.5 and spend.check_cap(tmp_path, 3.0) is None and spend.target_marker(tmp_path)["spent"]["spent"] == 3.5
    with open(path, "ab") as f:
        f.write(b'{"judge": "gate", "cost": 4.')                                                  # cut again, after a read that found the file whole
    assert spend.total_spent(tmp_path) == 3.5


def test_a_ledger_line_that_is_complete_but_not_json_or_has_no_cost_still_raises(tmp_path):
    path = tmp_path / "judge_spend.jsonl"
    path.write_text('{"judge": "gate", "cost": 1.0}\n{"judge": "gate", "co\n')
    with pytest.raises(spend.SpendError):
        spend.total_spent(tmp_path)
    assert spend.check_cap(tmp_path, 100)["cause"] == "cost_missing"
    path.write_text('{"judge": "gate", "cost": 1.0}\n{"judge": "gate"}\n')
    with pytest.raises(spend.SpendError):
        spend.total_spent(tmp_path)


def test_a_line_cut_by_a_kill_is_joined_by_the_next_line_and_raises(tmp_path):
    path = tmp_path / "judge_spend.jsonl"
    with open(path, "ab") as f:
        f.write(b'{"judge": "gate", "cost": 2.5, "ke')
    assert spend.total_spent(tmp_path) == 0.0
    spend.record_judge_call(tmp_path, "gate", 1.0)
    with pytest.raises(spend.SpendError):
        spend.total_spent(tmp_path)


def test_32_writers_and_a_reader_never_see_a_cut_line(tmp_path):
    n_threads, per = 32, 400                                                                      # 12,800 lines
    costs = [0.25 * (1 + (i % 7)) for i in range(per)]                                          # exactly representable: the sum is exact
    errors, reads, stop = [], [0], threading.Event()

    def writer(t):
        try:
            for i in range(per):
                spend.record_judge_call(tmp_path, f"j{t % 3}", costs[i], key=f"{t}-{i}")
                if spend.check_cap(tmp_path, 10 ** 9) is not None:                              # the writer's own check after its write
                    errors.append("a spending stop from a read")
        except Exception as e:
            errors.append(repr(e))

    def reader():
        last = 0.0
        while not stop.is_set():
            try:
                total = spend.total_spent(tmp_path)
            except Exception as e:
                errors.append(repr(e))
                return
            if total < last:
                errors.append("the total went down")
            last, reads[0] = total, reads[0] + 1

    r = threading.Thread(target=reader)
    ws = [threading.Thread(target=writer, args=(t,)) for t in range(n_threads)]
    r.start()
    [w.start() for w in ws]
    [w.join() for w in ws]
    stop.set()
    r.join()
    assert errors == [] and reads[0] > 0
    assert len((tmp_path / "judge_spend.jsonl").read_text().splitlines()) == n_threads * per
    assert spend.total_spent(tmp_path) == n_threads * sum(costs)
