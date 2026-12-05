"""Spend that has no record is counted from the call logs: the runner's and nostate's spend is the larger of its record sum and its call-log sum."""

import json

import pytest

from evalkit.e6 import spend as S


def write(path, rows, raw_tail=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + raw_tail)


def call(cost, outcome="ok", key="k"):
    return {"key": key, "step": 1, "model": "m", "outcome": outcome, "cost": cost}


def test_records_5_and_call_logs_15_count_15(tmp_path):
    write(tmp_path / "results.jsonl", [{"key": "a", "cost": 2.0}, {"key": "b", "cost": 3.0}])
    write(tmp_path / "calls" / "calls-1.jsonl", [call(5.0), call(10.0)])
    b = S.breakdown(tmp_path)
    assert b["runner"] == 15.0 and b["record_sum"]["runner"] == 5.0 and b["calllog_sum"]["runner"] == 15.0 and b["total"] == 15.0
    assert S.total_spent(tmp_path) == 15.0
    assert S.check_cap(tmp_path, 16.0) is None and S.target_marker(tmp_path) is None and S.check_cap(tmp_path, 10.0) is None and S.target_marker(tmp_path)["spent"]["spent"] == 15.0   # the target check uses the larger sum


def test_a_cut_record_line_whose_call_is_in_the_log_is_counted(tmp_path):
    (tmp_path / "results.jsonl").write_text(json.dumps({"key": "a", "cost": 1.0}) + "\n" + json.dumps({"key": "b", "cost": 2.0})[:20] + "\n")
    write(tmp_path / "calls" / "calls-7.jsonl", [call(1.0, key="a"), call(2.0, key="b")])
    assert S.total_spent(tmp_path) == 3.0


def test_the_records_win_when_they_are_larger_and_failed_calls_are_not_paid(tmp_path):
    write(tmp_path / "results.jsonl", [{"key": "a", "cost": 4.0}])
    write(tmp_path / "calls" / "calls-1.jsonl", [call(1.0), {"key": "a", "outcome": "failed", "error": "503"}])
    b = S.breakdown(tmp_path)
    assert b["runner"] == 4.0 and b["calllog_sum"]["runner"] == 1.0


def test_calls_that_ended_in_cutoff_or_empty_are_paid_and_counted(tmp_path):
    write(tmp_path / "calls" / "calls-1.jsonl", [call(1.0), call(0.5, "cutoff"), call(0.25, "empty")])
    assert S.total_spent(tmp_path) == 1.75


def test_nostate_logs_go_to_the_nostate_spend_and_judge_logs_are_not_counted_twice(tmp_path):
    write(tmp_path / "nostate_results.jsonl", [{"key": "a", "cost": 1.0}])
    write(tmp_path / "calls" / "nostate-2.jsonl", [call(6.0)])
    write(tmp_path / "calls" / "calls-1.jsonl", [call(2.0)])
    write(tmp_path / "calls" / "judge-muse-3.jsonl", [call(0.25)])
    S.record_judge_call(tmp_path, "muse", 0.5)
    b = S.breakdown(tmp_path)
    assert (b["runner"], b["nostate"], b["judges"], b["total"]) == (2.0, 6.0, {"muse": 0.5}, 8.5)


def test_an_ok_call_without_a_usable_cost_is_an_error(tmp_path):
    for bad in (None, "x", -1.0, float("nan")):
        write(tmp_path / "calls" / "calls-1.jsonl", [call(1.0), call(bad)])
        S._state.clear()
        with pytest.raises(S.SpendError):
            S.total_spent(tmp_path)
    write(tmp_path / "calls" / "calls-1.jsonl", [call(1.0), {"key": "k", "outcome": "ok"}])
    S._state.clear()
    with pytest.raises(S.SpendError):
        S.total_spent(tmp_path)
    assert S.check_cap(tmp_path, 100.0)["cause"] == "cost_missing"


def test_a_call_log_grows_and_a_row_still_being_written_waits_for_its_newline(tmp_path):
    p = tmp_path / "calls" / "calls-1.jsonl"
    write(p, [call(1.0)])
    assert S.total_spent(tmp_path) == 1.0
    with open(p, "a") as f:
        f.write(json.dumps(call(2.0)))                     # no newline yet
    assert S.total_spent(tmp_path) == 1.0
    with open(p, "a") as f:
        f.write("\n" + "{\"key\": \"cut\", \"outc")        # the next row is cut by a kill
    assert S.total_spent(tmp_path) == 3.0


def test_the_target_check_marks_call_log_spend_alone(tmp_path):
    write(tmp_path / "calls" / "calls-1.jsonl", [call(2.0)])
    assert S.check_cap(tmp_path, 2.0) is None and S.target_marker(tmp_path)["spent"]["spent"] == 2.0


def test_a_judge_killed_between_its_reply_and_its_ledger_write_is_counted_from_its_call_log(tmp_path):
    S.record_judge_call(tmp_path, "muse", 0.5)
    write(tmp_path / "calls" / "judge-muse-3.jsonl", [call(0.5), call(0.7)])                 # the second reply was paid, its ledger line never written
    write(tmp_path / "calls" / "judge-glm-3.jsonl", [call(0.1)])                              # a judge with no ledger line at all
    write(tmp_path / "calls" / "judge-muse-9.jsonl", [call(0.2)])                              # a second process of the same judge
    b = S.breakdown(tmp_path)
    assert b["judges"] == {"glm": 0.1, "muse": 1.4} and b["record_sum"]["judges"] == {"muse": 0.5} and b["calllog_sum"]["judges"] == {"glm": 0.1, "muse": 1.4}
    assert S.total_spent(tmp_path) == pytest.approx(1.5)
    assert S.check_cap(tmp_path, 1.5) is None and S.target_marker(tmp_path)["spent"]["spent"] == pytest.approx(1.5)


def test_a_judge_name_with_a_dash_is_read_from_its_call_log_file_name(tmp_path):
    write(tmp_path / "calls" / "judge-glm-flash-4242.jsonl", [call(0.4)])
    assert S.breakdown(tmp_path)["judges"] == {"glm-flash": 0.4}


@pytest.mark.parametrize("way,files", [
    ("a run dropped at the stop deadline: calls logged, no record", {"calls/calls-1.jsonl": [call(0.3)]}),
    ("a harness error: no record, calls logged", {"calls/calls-2.jsonl": [call(0.3), call(0.3)]}),
    ("an exception of nostate: no record, calls logged", {"calls/nostate-3.jsonl": [call(0.3)]}),
])
def test_every_way_a_paid_call_has_no_record_is_counted(tmp_path, way, files):
    for name, rows in files.items():
        write(tmp_path / name, rows)
    assert S.total_spent(tmp_path) == pytest.approx(0.3 * sum(len(r) for r in files.values())), way


def test_the_pilot_sample_results_and_the_nostate_sample_count_in_the_total(tmp_path):
    write(tmp_path / "results.jsonl", [{"key": "a", "cost": 1.0}])
    write(tmp_path / "results-sample.jsonl", [{"key": "b", "cost": 2.0}])
    write(tmp_path / "nostate_results-sample.jsonl", [{"key": "c", "cost": 4.0}])
    b = S.breakdown(tmp_path)
    assert (b["runner"], b["nostate"], b["total"]) == (3.0, 4.0, 7.0)
