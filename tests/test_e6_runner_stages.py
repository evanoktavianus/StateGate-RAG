"""The stages run into one folder: the runner and the no-state arm take a stage plan, never run or pay for a finished record of an earlier stage, stamp `stage`, and count the spend of the whole folder (and of the pilot's folder)."""

import gzip
import json

import pytest

from evalkit.e6 import nostate as N
from evalkit.e6 import runner as R
from evalkit.e6 import runcheck as rc
from evalkit.e6 import spend
from test_e6_nostate import CFG, fake_world, plan_entry
from test_e6_reservation import FAKE, SHA


@pytest.fixture(autouse=True)
def no_extra_folders():
    spend.count_spend_in([])
    yield
    spend.count_spend_in([])


def stage_plan(prefix, n, stage):
    return [{"key": f"{prefix}{i}", "model": "m", "stage": stage} for i in range(n)]


def run_stage(tmp_path, monkeypatch, name, plan, cap=100.0, cost=0.01, out_name="out", config=None):
    (tmp_path / f"{name}.py").write_text(FAKE)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("FAKE_COST", str(cost))
    monkeypatch.setenv("FAKE_SHA", SHA)
    out = tmp_path / out_name
    cfg = {"out": str(out), "scripted": True, "workers": 1, "threads": 1, "cap": cap, "start": 1, "max": 1, "hold": True, "models": ["m"], "module": name, "monitor_seconds": 0.05, "config_sha": SHA,
           "config": config or {"models": {"m": {"provider": "P"}}}, "cap_slices": {"runner": 1000.0}, "plan_sha": "p" * 64}
    summary = R.run_with_second_pass(plan, cfg, lambda: {})
    records = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()] if (out / "results.jsonl").exists() else []
    return summary, records, out


# ── the runner ──

def test_stage_two_in_the_same_folder_runs_nothing_of_stage_one_again_and_pays_for_nothing_twice(tmp_path, monkeypatch):
    s1, s2 = stage_plan("a", 3, 1), stage_plan("b", 2, 2)
    summary, recs, out = run_stage(tmp_path, monkeypatch, "fake_st_a", s1)
    first_id = json.loads((out / "RUN_ID.json").read_text())
    assert [r["stage"] for r in recs] == [1, 1, 1] and first_id["stage"] == 1 and json.loads((out / "DONE.json").read_text())["stage_records"] == 3
    spent = spend.total_spent(out)
    summary, recs, out = run_stage(tmp_path, monkeypatch, "fake_st_a", s2)
    second_id = json.loads((out / "RUN_ID.json").read_text())
    assert second_id["run_id"] != first_id["run_id"] and second_id["stage"] == 2                                 # a new run id at every stage start
    assert sorted((r["key"], r["stage"]) for r in recs) == [("a0", 1), ("a1", 1), ("a2", 1), ("b0", 2), ("b1", 2)]   # the sum is stage 1 + stage 2, each key once
    done = json.loads((out / "DONE.json").read_text())
    assert done["run_id"] == second_id["run_id"] and done["stage"] == 2 and done["stage_records"] == 2 and done["records"] == 5 and done["stage_spent"] == pytest.approx(0.02)
    assert spend.total_spent(out) == pytest.approx(spent + 0.02)                                                 # only stage 2 was paid
    summary, recs, out = run_stage(tmp_path, monkeypatch, "fake_st_a", s1)                                       # stage 1 started again: all of it is finished, nothing is run or paid
    assert len(recs) == 5 and spend.total_spent(out) == pytest.approx(spent + 0.02) and summary["finished"] == 3


def test_a_stage_start_clears_the_markers_of_the_stage_before(tmp_path, monkeypatch):
    out = tmp_path / "out"
    run_stage(tmp_path, monkeypatch, "fake_st_b", stage_plan("a", 2, 1))
    assert (out / "DONE.json").exists() and (out / "RUN_ID.json").exists()
    (out / "NOSTATE_DONE.json").write_text(json.dumps({"run_id": "old"}))
    seen = {}
    real = R.Runner

    class Peek(real):
        def __init__(self, *a, **k):
            seen.setdefault("markers", sorted(p.name for p in out.glob("*.json")))
            super().__init__(*a, **k)
    monkeypatch.setattr(R, "Runner", Peek)
    run_stage(tmp_path, monkeypatch, "fake_st_b", stage_plan("b", 1, 2))
    assert seen["markers"] == ["RUN_ID.json"]                                                                      # no marker of stage 1 is there when stage 2 starts


def test_the_target_applies_to_the_whole_run_across_stages_and_only_warns(tmp_path, monkeypatch, capsys):
    summary, recs, out = run_stage(tmp_path, monkeypatch, "fake_st_c", stage_plan("a", 3, 1), cap=0.35, cost=0.1)    # 0.3 spent, the ceiling 0.35 not reached
    assert summary["stop"] is None
    summary, recs, out = run_stage(tmp_path, monkeypatch, "fake_st_c", stage_plan("b", 5, 2), cap=0.35, cost=0.1)
    assert summary["stop"] is None and len([r for r in recs if r["stage"] == 2]) == 5                              # stage 1's money counted: stage 2 passed the target and went on
    m = spend.target_marker(out)
    assert m["spent"]["target"] == 0.35 and 0.35 <= m["spent"]["spent"] < 0.8 and not (out / "STOP.json").exists()


def test_a_plan_that_mixes_stages_or_has_them_on_some_entries_is_refused(tmp_path, capsys):
    assert R.plan_stage([{"stage": 1}, {"stage": 1}]) == 1 and R.plan_stage([{"key": "a"}]) is None and R.plan_stage([]) is None
    for plan in ([{"stage": 1}, {"stage": 2}], [{"stage": 1}, {"key": "x"}], [{"stage": -1}], [{"stage": "1"}]):
        with pytest.raises(ValueError):
            R.plan_stage(plan)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps([{"key": "a", "model": "m", "stage": 1}, {"key": "b", "model": "m", "stage": 2}]))
    with pytest.raises(SystemExit) as e:
        R.main(["--plan", str(path), "--out", str(tmp_path / "out"), "--scripted", "--keep-answers"])
    assert e.value.code == 2 and "mixes stages" in capsys.readouterr().out and not (tmp_path / "out" / "RUN_ID.json").exists()


def test_the_record_validity_check_accepts_a_stage_and_refuses_a_wrong_one():
    rec = {"key": "k", "qid": "q", "condition": "c", "role": "r", "model": "m", "user": "u", "repeat": 0, "stop_reason": "answered", "answer_now": False, "steps": [{"usage": {"prompt_tokens": 1}}], "calls": 1, "cost": 0.1,
           "prompt_tokens": 1, "completion_tokens": 1, "seconds": 1, "config_sha": "s", "providers": ["P"], "answer": "a"}
    assert rc.problems({**rec, "stage": 0}, "s") == [] and rc.problems({**rec, "stage": 3}, "s") == [] and rc.problems(rec, "s") == []
    assert rc.problems({**rec, "stage": "1"}, "s") and rc.problems({**rec, "stage": -1}, "s") and rc.problems({**rec, "stage": True}, "s")


# ── the pilot's spend ──

def test_the_pilots_folder_counts_in_every_source_and_a_missing_folder_is_refused(tmp_path):
    pilot, main = tmp_path / "pilot", tmp_path / "main"
    pilot.mkdir(), main.mkdir()
    (pilot / "results.jsonl").write_text(json.dumps({"key": "p", "cost": 0.2}) + "\n")
    (pilot / "nostate_results.jsonl").write_text(json.dumps({"key": "n", "cost": 0.05}) + "\n")
    spend.record_judge_call(pilot, "muse", 0.1, "j")
    (main / "results.jsonl").write_text(json.dumps({"key": "k", "cost": 0.3}) + "\n")
    assert spend.total_spent(main) == pytest.approx(0.3)
    assert spend.count_spend_in([pilot]) == [pilot.resolve()]
    assert spend.spent_by(main) == {"runner": pytest.approx(0.5), "nostate": pytest.approx(0.05), "judge:muse": pytest.approx(0.1)}
    assert spend.total_spent(main) == pytest.approx(0.65) and spend.total_spent(pilot) == pytest.approx(0.35)       # the pilot's folder itself is not counted twice
    assert spend.check_cap(main, 0.7) is None and spend.target_marker(main) is None                                  # 0.65 spent: under the target
    assert spend.check_cap(main, 0.6) is None and spend.target_marker(main)["spent"]["spent"] == pytest.approx(0.65)     # the pilot's money counts towards the target
    with pytest.raises(spend.SpendError, match="no such folder"):
        spend.count_spend_in([tmp_path / "typo"])
    spend.count_spend_in([])
    assert spend.total_spent(main) == pytest.approx(0.3)


def test_the_runner_counts_the_pilots_spend_towards_the_target(tmp_path, monkeypatch):
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    (pilot / "results.jsonl").write_text(json.dumps({"key": "p", "cost": 0.3}) + "\n")
    spend.count_spend_in([pilot])
    summary, recs, out = run_stage(tmp_path, monkeypatch, "fake_st_d", stage_plan("a", 6, 1), cap=0.35, cost=0.1)
    assert summary["stop"] is None and len(recs) == 6 and spend.target_marker(out)["spent"]["spent"] >= 0.35         # 0.3 of the pilot + one run of 0.1 reached 0.35; the runner went on


def test_the_runner_refuses_a_mistyped_pilot_folder(tmp_path, capsys):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps([{"key": "a", "model": "m", "stage": 1}]))
    with pytest.raises(SystemExit) as e:
        R.main(["--plan", str(path), "--out", str(tmp_path / "out"), "--scripted", "--keep-answers", "--count-spend-in", str(tmp_path / "typo")])
    assert e.value.code == 2 and "no such folder" in capsys.readouterr().out and not (tmp_path / "out" / "RUN_ID.json").exists()


# ── the no-state arm ──

def nostate_stage(tmp_path, stage, plan, pairs):
    answers = tmp_path / f"answers{stage}.jsonl.gz"
    with gzip.open(answers, "wt", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps({"pair": p, "condition": "filtering"}) + "\n")
    plan_path = tmp_path / f"plan{stage}.json"
    plan_path.write_text(json.dumps([{**e, "stage": stage} for e in plan]))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(CFG))
    folder = tmp_path / "run"
    folder.mkdir(exist_ok=True)
    R.begin_run(folder, "p" * 64, stage=stage)
    return ["--plan", str(plan_path), "--answers", str(answers), "--out", str(folder / "nostate_results.jsonl"), "--config", str(cfg), "--workers", "1"], folder


def test_the_no_state_arm_of_stage_two_asks_only_its_pairs_and_keeps_the_records_of_stage_one(tmp_path, monkeypatch):
    fake_world(monkeypatch, tmp_path)
    argv, folder = nostate_stage(tmp_path, 1, [plan_entry("q1")], ["q1|reader|m|0"])
    assert N.main(argv) == 0
    assert json.loads((folder / N.MARKER).read_text())["stage"] == 1
    argv, folder = nostate_stage(tmp_path, 2, [plan_entry("q2"), plan_entry("q3")], ["q1|reader|m|0", "q2|reader|m|0", "q3|reader|m|0"])   # the answers of stage 1's question are in the file too
    assert N.main(argv) == 0
    recs = [json.loads(l) for l in (folder / "nostate_results.jsonl").read_text().splitlines()]
    assert sorted((r["qid"], r["stage"]) for r in recs) == [("q1", 1), ("q2", 2), ("q3", 2)]                       # q1 was not asked again
    marker = json.loads((folder / N.MARKER).read_text())
    assert marker["stage"] == 2 and marker["planned"] == 2 and marker["finished"] == 2 and marker["run_id"] == R.read_run_id(folder)["run_id"]


def test_the_no_state_arm_refuses_a_plan_of_another_stage_than_the_runs_folder_names(tmp_path, monkeypatch, capsys):
    fake_world(monkeypatch, tmp_path)
    argv, folder = nostate_stage(tmp_path, 2, [plan_entry("q2")], ["q2|reader|m|0"])
    R.begin_run(folder, "p" * 64, stage=1)                                                                          # the folder's runner is of stage 1
    assert N.main(argv) == 2 and "names stage 1" in capsys.readouterr().out and not (folder / "nostate_results.jsonl").exists()


def test_a_stage_plan_with_a_pair_missing_from_its_own_questions_is_still_refused(tmp_path, monkeypatch, capsys):
    fake_world(monkeypatch, tmp_path)
    argv, folder = nostate_stage(tmp_path, 2, [plan_entry("q2")], ["q2|reader|m|0", "q2|non_reader|m|0"])           # q2's second pair has no filtering run in the plan
    assert N.main(argv) == 2 and "1 of the 2 pair" in capsys.readouterr().out
