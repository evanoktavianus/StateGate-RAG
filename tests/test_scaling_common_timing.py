"""The timing helpers of `evalkit.scaling.common`: the interval over questions with all their askers, the committed question sample of every world,
the recorded settings of a run, the turned order of the arms with a warm-up, and the line through every size."""

import pytest

from evalkit.scaling import common


def test_the_interval_resamples_questions_with_all_their_askers():
    import random
    # three questions with two askers each; a resample takes whole questions, so every value comes in a pair of equal ones
    xs, groups = [1, 1, 2, 2, 9, 9], ["q1", "q1", "q2", "q2", "q3", "q3"]
    rng = random.Random(7)
    for _ in range(200):
        r = common.resample(xs, groups, rng)
        assert len(r) == 6 and all(r.count(v) % 2 == 0 for v in set(r))
    with pytest.raises(SystemExit):
        common.median_ci(xs, groups[:-1])


def test_every_world_is_timed_on_its_committed_question_sample():
    import inspect
    assert common.SAMPLE_PAIRS == 60 and common.SAMPLE_SEED == 20261122 and common.SAMPLE_KINDS == ("content", "version")
    # no other way to pick the pairs: E5World takes only the world, whose committed sample it checks
    assert not hasattr(common, "PAIRS") and list(inspect.signature(common.E5World).parameters) == ["name"]


def test_every_run_records_the_settings_that_change_its_sample(monkeypatch):
    monkeypatch.setenv("SCALING_PAIR_SLICE", "0:10")
    assert common.machine()["scaling_settings"]["SCALING_PAIR_SLICE"] == "0:10"


def test_each_pair_runs_its_arms_in_a_turned_order_and_every_timing_has_a_warm_up():
    assert [common.rotated("abc", i) for i in range(4)] == [list("abc"), list("bca"), list("cab"), list("abc")]
    calls = []
    common.timed(lambda: calls.append(1))
    assert len(calls) == common.REPEATS + 1


def test_the_line_through_every_size_and_its_residuals():
    slope, icept, resid = common.fit([1, 2, 3, 4], [3, 5, 7, 10])
    assert round(slope, 6) == 2.3 and round(icept, 6) == 0.5 and [round(e, 6) for e in resid] == [0.2, -0.1, -0.4, 0.3]


