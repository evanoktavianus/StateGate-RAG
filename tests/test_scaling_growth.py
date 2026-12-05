"""How the scaling tables word the growth of a series with the size (eval/evalkit/scaling/common.py): the log-log slope through
every size with a 95% interval (questions resampled), "linear" only where the interval covers 1, no slope from two sizes, and the
breadth table's two sizes read as a ratio in every workflow, not as a growth."""
import pytest

from evalkit.scaling.common import describe_growth, growth_lines, growth_series, loglog_slope, summary_ms

SIZES = [1, 10, 30, 60]
GROUPS = [f"q{i // 2}" for i in range(20)]  # two askers per question


def series(power: float, noise: float = 0.0) -> list[dict]:
    """The summary at each size of pairs whose time is base * size ** power, each pair its own base, with a small spread per pair."""
    return [summary_ms([(2.0 + i) * x ** power * (1 + noise * ((i * 7 + j) % 5 - 2) / 2) for i in range(20)], GROUPS)
            for j, x in enumerate(SIZES)]


def test_a_series_in_proportion_to_the_size_is_linear():
    g = loglog_slope(SIZES, series(1.0))
    assert g["slope"] == 1.0 and g["slope_ci95"] == [1.0, 1.0] and g["linear"] is True
    assert describe_growth(g).startswith("linear in the size (slope 1.0 [1.0, 1.0])")


def test_a_series_a_little_slower_than_the_size_is_not_called_linear():
    # 7.0-7.4x at 10, 23-24x at 30, 50-52x at 60 copies: about size ** 0.96
    g = loglog_slope(SIZES, series(0.96, noise=0.01))
    assert abs(g["slope"] - 0.96) < 0.01 and g["slope_ci95"][1] < 1 and g["linear"] is False
    text = describe_growth(g)
    assert "not linear" in text and not text.startswith("linear") and f"size^{g['slope']}" in text


def test_the_interval_resamples_questions_and_takes_them_at_every_size():
    noisy = series(1.0, noise=0.3)
    g = loglog_slope(SIZES, noisy)
    lo, hi = g["slope_ci95"]
    assert lo < g["slope"] < hi and hi - lo > 0  # pairs that differ between sizes widen the interval
    assert loglog_slope(SIZES, noisy) == g  # seed 1: the same interval every time


def test_no_slope_from_two_sizes_or_from_different_pairs():
    with pytest.raises(ValueError, match="at least 3 different sizes"):
        loglog_slope([1, 10], series(1.0)[:2])
    other = series(1.0)
    other[2] = summary_ms(other[2]["values_ms"], [f"r{i}" for i in range(20)])
    with pytest.raises(ValueError, match="not over the same pairs"):
        loglog_slope(SIZES, other)
    with pytest.raises(ValueError, match="no logarithm"):
        loglog_slope(SIZES, [summary_ms([0.0] * 20, GROUPS)] + series(1.0)[1:])


def timing_result(sizes=SIZES) -> dict:
    lin, sub = series(1.0), series(0.9)
    return {"study": "timing", "sizes": [{"copies": x, "visible_first_ms": lin[i], "arms": {"reference": {"keyword_ms": sub[i]}}}
                                         for i, x in enumerate(SIZES) if x in sizes]}


def test_the_table_words_each_series_by_its_interval():
    lines = growth_lines(timing_result())
    assert any(line.startswith("- visible_first_ms (x = copies): linear in the size") for line in lines)
    sub = [line for line in lines if line.startswith("- arms.reference.keyword_ms (x = copies)")]
    assert len(sub) == 1 and "not linear" in sub[0] and "size^0.9 " in sub[0]


def test_a_result_with_two_sizes_gets_no_growth_line():
    assert growth_series(timing_result([1, 10]))["visible_first_ms (x = copies)"][0] == [1, 10]
    assert growth_lines(timing_result([1, 10])) == []


def test_the_histories_and_people_series_take_their_own_sizes():
    lin = series(1.0)
    hist = {"study": "histories", "runs": [{"variant": "A", "multiplier": m, "multiplier_effective": e, "keyword_ms": lin[i]}
                                           for i, (m, e) in enumerate(((1, 1.0), (10, 10.0), (30, 30.0), (60, 60.0)))]}
    assert growth_series(hist)["variant A: keyword_ms (x = multiplier reached)"][0] == [1.0, 10.0, 30.0, 60.0]
    people = {"study": "people", "sizes": [{"copies": 1, **{f"p{n}": {"people": n, "visible_first_ms": lin[i]} for i, n in enumerate(SIZES)}}]}
    assert growth_series(people)["1 copies: visible_first_ms (x = people)"][0] == SIZES


