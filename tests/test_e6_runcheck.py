"""The validity of an E6 run record, the reading of a results file for a restart, the configuration hash and the stop rules. No model call, no network."""

import json

import pytest

from evalkit.e6 import runcheck as R

CFG = "c" * 64


def record(key="q1|filtering|reader|m", **kw):
    r = {"key": key, "qid": "q1", "condition": "filtering", "role": "reader", "model": "m", "repeat": 0, "user": "u", "stop_reason": "answered", "answer_now": False,
         "steps": [{"step": 1, "usage": {"prompt_tokens": 10}, "error": None, "tool_results": []}], "calls": 1, "cost": 0.001, "prompt_tokens": 10, "completion_tokens": 5,
         "seconds": 1.5, "config_sha": CFG, "providers": ["Relace"], "answer": "jawaban"}
    r.update(kw)
    return r


def test_a_complete_record_has_no_problems_and_each_defect_is_named():
    assert R.problems(record(), CFG) == []
    assert any("missing field config_sha" in p for p in R.problems({k: v for k, v in record().items() if k != "config_sha"}))
    assert any("wrong type" in p for p in R.problems(record(cost="0.001")))
    assert any("wrong type" in p for p in R.problems(record(calls=True)))                   # a bool is not a count
    assert any("unknown stop_reason" in p for p in R.problems(record(stop_reason="done")))
    assert any("another configuration" in p for p in R.problems(record(config_sha="d" * 64), CFG))
    assert any("holds none" in p for p in R.problems(record(answer="  ")))
    assert any("holds none" in p for p in R.problems({k: v for k, v in record().items() if k != "answer"}))
    assert any("answer-now" in p for p in R.problems(record(stop_reason="step_limit_then_answered", answer_now=False)))
    assert any("no provider" in p for p in R.problems(record(providers=[])))
    assert any("do not match" in p for p in R.problems(record(calls=3)))
    assert R.problems({k: v for k, v in record().items() if k != "answer"}, answers_kept=False) == []     # a run that does not keep answers


def test_a_model_error_record_is_complete_but_not_finished():
    r = record(stop_reason="model_error", providers=[], answer=None, steps=[{"step": 1, "error": "HTTP 503"}], calls=1)
    assert R.problems(r, CFG) == [] and not R.is_finished(r, CFG)
    assert R.is_finished(record(), CFG)
    assert not R.is_finished(record(stop_reason="answered", answer=""), CFG)


def test_the_config_hash_depends_on_the_content_and_not_on_the_order_of_keys(tmp_path):
    a, b = {"x": 1, "y": {"p": [1, 2], "q": "é"}}, {"y": {"q": "é", "p": [1, 2]}, "x": 1}
    assert R.config_sha(a) == R.config_sha(b) != R.config_sha({**a, "x": 2})
    f = tmp_path / "c.json"
    f.write_text(json.dumps(a, indent=2))
    cfg, sha = R.load_config(f)
    assert cfg == a and sha == R.config_sha(a) and len(sha) == 64
    assert R.sha256_file(f) == R.sha256_text(f.read_text())


def test_a_results_file_is_read_without_its_unfinished_last_line(tmp_path):
    f = tmp_path / "results.jsonl"
    f.write_text(json.dumps(record("a")) + "\n" + json.dumps(record("b")) + "\n" + '{"key": "c", "qid"')
    records, notes = R.read_results(f)
    assert [r["key"] for r in records] == ["a", "b"] and any("no newline" in n for n in notes)
    f.write_text(json.dumps(record("a")) + "\nnot json\n" + json.dumps(record("b")) + "\n")
    records, notes = R.read_results(f)
    assert [r["key"] for r in records] == ["a", "b"] and any("line 2 is not JSON" in n for n in notes)
    assert R.read_results(tmp_path / "absent.jsonl") == ([], [])


def test_a_restart_skips_only_finished_valid_records_of_the_same_configuration(tmp_path):
    f = tmp_path / "results.jsonl"
    rows = [record("ok"), record("other-config", config_sha="d" * 64), record("failed", stop_reason="model_error", providers=[], answer=None, steps=[{"step": 1, "error": "x"}]),
            record("empty", answer=""), record("late", stop_reason="step_limit_then_answered", answer_now=True),
            record("again", answer=""), record("again")]                                           # the last record of a key counts
    f.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"key": "cut')
    keys, notes = R.finished_keys(f, CFG)
    assert keys == {"ok", "late", "again"}
    text = " | ".join(notes)
    assert "other-config" in text and "failed: ended in model_error and is run again" in text and "empty" in text


def test_append_record_leaves_a_complete_line_on_disk(tmp_path):
    f = tmp_path / "r.jsonl"
    with open(f, "a", encoding="utf-8") as h:
        R.append_record(h, record("a"))
        assert f.read_text().endswith("\n")                                                       # readable by another process before the file is closed
        R.append_record(h, record("b"))
    assert [r["key"] for r in R.read_results(f)[0]] == ["a", "b"]


def stops(**kw):
    return R.Stops({"m": "Relace"}, {"m": 0.001}, kw.pop("cap", 25.0), **kw)


def test_a_provider_other_than_the_pinned_one_or_none_stops_the_run():
    s = stops()
    assert s.add(record()) is None
    assert s.add(record("b", providers=["Other"]))["cause"] == "provider"
    assert s.add(record("c", providers=["Relace", "Other"]))["cause"] == "provider"
    assert s.add(record("d", providers=[]))["cause"] == "provider"
    assert s.add(record("e", stop_reason="model_error", providers=[])) is None                   # a failed run never reached a provider
    assert stops().add({**record(), "model": "unpinned"}) is None                                 # no pin for that model


def test_the_error_window_stops_when_more_than_two_percent_of_100_runs_fail():
    s = stops()
    for i in range(97):
        assert s.add(record(f"k{i}")) is None
    failed = lambda i: record(f"f{i}", stop_reason="model_error", providers=[])
    assert s.add(failed(0)) is None and s.add(failed(1)) is None                                  # 2 of 99: not over 2%
    stop = s.add(failed(2))                                                                       # 3 of 100
    assert stop and stop["cause"] == "error_rate"
    s2 = stops()
    for i in range(99):
        s2.add(failed(i) if i < 5 else record(f"k{i}"))                                           # fewer than 100 runs: no window yet
    assert s2.add(record("last")) is not None                                                     # 5 of 100 over 2%


def test_the_cost_rule_compares_the_mean_of_100_runs_with_one_and_a_half_times_the_estimate():
    s = stops()
    for i in range(99):
        assert s.add(record(f"a{i}", cost=0.0015)) is None                                        # exactly 1.5x: allowed
    assert s.add(record("a99", cost=0.0015)) is None
    s = stops()
    for i in range(99):
        s.add(record(f"b{i}", cost=0.002))
    assert s.add(record("b99", cost=0.002)) is None                                            # a cost over 1.5x is a warning, never a stop
    warned = s.take_warnings()
    assert len(warned) == 1 and warned[0].startswith("WARNING") and "0.00200" in warned[0] and "the run goes on" in warned[0]
    assert s.take_warnings() == [] and s.add(record("b100", cost=0.002)) is None and s.take_warnings() == []   # once per model
    s = stops()
    for i in range(100):
        s.add(record(f"c{i}", cost=0.0001))                                                        # cheap runs never stop it
    assert s.spent == pytest.approx(0.01)


def test_the_cost_target_warns_once_when_reached_or_passed_and_never_stops_the_run():
    s = stops(cap=0.0025)
    assert s.add(record("a", cost=0.001)) is None and s.add(record("b", cost=0.001)) is None and s.take_warnings() == []       # 0.002 is under 0.0025
    assert s.add(record("c", cost=0.001)) is None
    assert len(s.take_warnings()) == 1                                                                                          # 0.003 is above it
    assert s.add(record("d", cost=0.001)) is None and s.take_warnings() == []                                                   # said once
    s = stops(cap=0.002)
    assert s.add(record("a", cost=0.001)) is None and s.take_warnings() == []
    assert s.add(record("b", cost=0.001)) is None and len(s.take_warnings()) == 1                                               # a spend equal to the target warns (>=)


@pytest.mark.parametrize("bad", [dict(cost_missing=True), dict(cost=-0.001), dict(cost=float("nan")), dict(cost=None), dict(cost=float("inf"))])
def test_a_record_without_a_usable_cost_is_a_problem_and_not_finished(bad):
    r = record(**bad)
    assert R.problems(r, CFG) and not R.is_finished(r, CFG)
    assert any("cost" in p for p in R.problems(r, CFG))


def test_a_record_without_the_cost_field_is_a_problem():
    r = {k: v for k, v in record().items() if k != "cost"}
    assert any("missing field cost" in p for p in R.problems(r, CFG))


@pytest.mark.parametrize("bad", [dict(cost_missing=True), dict(cost=None), dict(cost=float("nan")), dict(cost=-1.0)])
def test_the_stop_rules_stop_on_a_record_without_a_usable_cost(bad):
    s = stops()
    stop = s.add(record("x", **bad))
    assert stop and stop["cause"] == "cost_missing" and s.spent == 0.0
    assert stops().add(record("y", cost=0.0)) is None                       # a cost of zero that was reported is a cost


def test_the_provider_name_compares_without_regard_to_case_and_a_model_error_run_is_checked():
    s = stops()
    assert s.add(record(providers=["relace"])) is None
    assert s.add(record("b", stop_reason="model_error", providers=["Other"], answer=None))["cause"] == "provider"
    assert s.add(record("c", stop_reason="model_error", providers=["RELACE"], answer=None)) is None


def test_the_config_sha_leaves_out_the_cap_and_the_concurrency_and_nothing_else():
    a = {"cap_usd": 28, "concurrency": {"start": 300, "step": 100, "max": 1000, "seconds": 30}, "step_limit": 8, "models": {"m": {"provider": "P"}}, "judges": {"j": {"provider": "Q"}}}
    sha = R.config_sha(a)
    assert R.config_sha({**a, "cap_usd": 40, "concurrency": {"start": 20, "step": 10, "max": 40, "seconds": 5}}) == sha
    assert R.config_sha({k: v for k, v in a.items() if k not in ("cap_usd", "concurrency")}) == sha
    for changed in ({"step_limit": 9}, {"models": {"m": {"provider": "Other"}}}, {"judges": {"j": {"provider": "Other"}}}, {"extra": 1}):
        assert R.config_sha({**a, **changed}) != sha, changed


def test_a_restart_with_another_cap_or_concurrency_skips_the_finished_runs_and_another_step_limit_does_not(tmp_path):
    a = {"cap_usd": 1, "concurrency": {"start": 1}, "step_limit": 8}
    f = tmp_path / "results.jsonl"
    f.write_text(json.dumps(record("a", config_sha=R.config_sha(a))) + "\n")
    assert R.finished_keys(f, R.config_sha({**a, "cap_usd": 5, "concurrency": {"start": 9}}))[0] == {"a"}
    assert R.finished_keys(f, R.config_sha({**a, "step_limit": 9}))[0] == set()


def test_the_limits_fields_are_optional_and_checked_when_present():
    assert R.problems(record(), CFG) == []
    assert R.problems(record(cap_usd=28, concurrency={"start": 300, "step": 100, "max": 1000, "seconds": 30, "target": 400}), CFG) == []
    for bad in ({"cap_usd": "28"}, {"cap_usd": True}, {"cap_usd": -1}, {"cap_usd": float("nan")}, {"concurrency": 300}, {"concurrency": {"start": "300"}}):
        assert any("wrong type" in p for p in R.problems(record(**bad), CFG)), bad


def test_the_limits_seen_in_the_records_are_listed_once_each_without_the_target():
    rows = [record("a", cap_usd=5, concurrency={"start": 1, "target": 1}), record("b", cap_usd=5, concurrency={"start": 1, "target": 2}), record("c", cap_usd=9, concurrency={"start": 2}), record("old")]
    assert R.limits_seen(rows) == {"cap_usd_seen": [5, 9], "concurrency_seen": [{"start": 1}, {"start": 2}]}


def test_a_run_that_ended_without_an_answer_is_complete_but_run_again():
    empty = record("e", stop_reason="empty_reply", answer=None)
    limit = record("l", stop_reason="step_limit_then_empty", answer=None, answer_now=True)
    for r in (empty, limit):
        assert not R.is_finished(r, CFG)
    assert R.is_finished(record("s", stop_reason="step_limit_then_answered", answer_now=True), CFG)       # an answer given at the step limit is finished
    assert set(R.RUN_AGAIN) == {"model_error", "empty_reply", "step_limit_then_empty"}


def test_a_restart_runs_again_the_runs_without_an_answer_and_keeps_the_last_record(tmp_path):
    f = tmp_path / "results.jsonl"
    rows = [record("a"), record("b", stop_reason="empty_reply", answer=None), record("c", stop_reason="step_limit_then_empty", answer=None, answer_now=True),
            record("d", stop_reason="empty_reply", answer=None), record("d")]           # d: an empty reply, then a run with an answer
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    keys, notes = R.finished_keys(f, CFG)
    text = "\n".join(notes)
    assert keys == {"a", "d"} and "b: ended in empty_reply and is run again" in text and "c: ended in step_limit_then_empty and is run again" in text
