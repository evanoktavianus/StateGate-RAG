"""Statistics of the document-cost test: percentile, bootstrap over whole questions, log-log slope."""
import math
import random

import pytest

from evalkit.doccost import stats


def test_p95_is_the_nearest_rank():
    xs = list(range(1, 101))
    assert stats.p95(xs) == 95
    assert stats.p95([3.0]) == 3.0
    assert stats.p95(list(range(1, 21))) == 19


def test_a_resample_takes_whole_questions():
    groups = ["a"] * 3 + ["b"] * 2 + ["c"]
    rng = random.Random(0)
    for _ in range(50):
        idx = stats.resample_index(groups, rng)
        drawn = [groups[i] for i in idx]
        for g in set(drawn):
            assert drawn.count(g) % groups.count(g) == 0  # every draw of a question brings all its values


def test_the_summary_interval_holds_the_median_and_is_reproducible():
    rng = random.Random(1)
    values = [rng.lognormvariate(0, 0.3) for _ in range(150)]
    groups = [i // 5 for i in range(150)]
    s = stats.summary(values, groups)
    assert s["median_ci95"][0] <= s["median"] <= s["median_ci95"][1]
    assert s["p95_ci95"][0] <= s["p95"] <= s["p95_ci95"][1]
    assert s["n"] == 150 and s["questions"] == 30
    assert stats.summary(values, groups) == s


def test_one_question_gives_no_spread():
    s = stats.summary([1.0, 2.0, 3.0], ["q", "q", "q"])
    assert s["median_ci95"] == [2.0, 2.0]


@pytest.mark.parametrize("power", [1.0, 0.5, 2.0])
def test_the_slope_of_a_power_law_is_its_power(power):
    docs = [1000, 10000, 100000]
    rng = random.Random(2)
    base = {q: rng.uniform(1, 2) for q in range(20)}
    series = []
    for n in docs:
        groups = [q for q in range(20) for _ in range(5)]
        values = [base[q] * (n / 1000) ** power * rng.uniform(0.98, 1.02) for q in groups]
        series.append((values, groups))
    s = stats.loglog_slope(docs, series)
    assert abs(s["slope"] - power) < 0.02
    assert s["slope_ci95"][0] <= s["slope"] <= s["slope_ci95"][1]
    assert s["sizes"] == 3


def test_two_sizes_give_the_log_ratio():
    s = stats.loglog_slope([10, 100], [([1.0, 1.0], ["a", "b"]), ([10.0, 10.0], ["a", "b"])])
    assert math.isclose(s["slope"], 1.0)


def test_one_size_has_no_slope():
    with pytest.raises(ValueError):
        stats.loglog_slope([10, 10], [([1.0], ["a"]), ([2.0], ["a"])])


def test_precision_is_over_pair_medians_and_keeps_questions_together():
    vals = [1.0, 100.0, 1.0, 2.0, 2.0, 2.0]  # pair a1: repetitions 1, 100, 1 -> median 1
    groups = ["a", "a", "a", "b", "b", "b"]
    pairs_of = ["a1", "a1", "a1", "b1", "b1", "b1"]
    p = stats.precision(vals, groups, pairs_of)
    assert p["pairs"] == 2 and p["questions"] == 2
    assert p["median_over_pairs"] == 1.5
    assert p["ci95"][0] >= 1.0 and p["ci95"][1] <= 2.0
    assert math.isclose(p["half_width_pct_of_median"], 100 * p["half_width"] / 1.5)


def test_pair_values_come_first_and_askers_are_resampled_whole():
    vals = [1.0, 3.0, 2.0, 10.0, 10.0, 12.0, 5.0, 5.0, 5.0]
    pairs_of = ["p1"] * 3 + ["p2"] * 3 + ["p3"] * 3
    askers = ["a"] * 6 + ["b"] * 3
    s = stats.pair_summary(vals, pairs_of, askers)
    assert s["pair_values"] == [2.0, 10.0, 5.0] and s["median"] == 5.0
    assert s["pairs"] == 3 and s["askers"] == 2 and s["requests"] == 9
    # resampling askers draws a (2, 10) and b (5) whole: the median of any such draw is one of 2, 5, 6, 7.5, 10
    assert set(s["ci95_by"]["askers"]) <= {2.0, 5.0, 6.0, 7.5, 10.0}
    widths = {k: v[1] - v[0] for k, v in s["ci95_by"].items()}
    assert set(widths) == {"askers", "questions", "both"} and widths[s["margin_by"]] == max(widths.values())
    assert s["slowest_5pct_requests"][0]["pair"] == "p2" and s["p95_over"] == "requests"


def test_growth_is_the_median_of_paired_ratios():
    small = {"p1": 1.0, "p2": 2.0, "p3": 4.0}
    large = {"p1": 10.0, "p2": 20.0, "p3": 40.0, "p4": 1.0}
    r = stats.paired_ratio(small, large, {"p1": "a", "p2": "a", "p3": "b", "p4": "c"})
    assert r["ratio"] == 10.0 and r["ratio_ci95"] == [10.0, 10.0] and r["pairs"] == 3
