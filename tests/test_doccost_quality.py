"""The search-quality scorer of the union collection (evalkit.doccost.quality_score) and its tables (evalkit.doccost.quality_tables)."""
import json

from evalkit.doccost import quality_score as qs, quality_tables as qt


def test_bands_cut_at_one_five_and_twenty_percent():
    assert [qs.band_of(x) for x in (0.0, 0.0099, 0.01, 0.049, 0.05, 0.199, 0.20, 0.9)] == \
        ["0%-1%", "0%-1%", "1%-5%", "1%-5%", "5%-20%", "5%-20%", ">=20%", ">=20%"]


def test_an_interval_of_equal_values_is_that_value_and_one_value_has_none():
    lo_hi, by = qs.interval([0.5] * 6, ["a", "a", "b", "b", "c", "c"], ["q1", "q2", "q1", "q2", "q3", "q3"], resamples=200)
    assert lo_hi == [0.5, 0.5] and by in ("askers", "questions", "both")
    assert qs.interval([1.0], ["a"], ["q"], resamples=200) == ([None, None], None)


def test_an_interval_is_the_widest_of_the_three_resamplings_and_holds_the_mean():
    vals = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    askers = ["a", "a", "b", "b", "c", "c", "d", "d"]
    questions = ["q1", "q2", "q3", "q4", "q1", "q2", "q3", "q4"]
    (lo, hi), by = qs.interval(vals, askers, questions, resamples=500)
    assert lo <= sum(vals) / len(vals) <= hi and by in ("askers", "questions", "both")
    assert qs.interval(vals, askers, questions, resamples=500) == ([lo, hi], by)  # seed 1: the same every time


def _score(size="x1"):
    table = []
    for band in ("all",):
        for search in qt.SEARCHES:
            for arm in qt.ARMS:
                for m in qt.MEAS:
                    table.append({"band": band, "search": search, "arm": arm, "measure": m, "mean": 0.5, "ci95": [0.4, 0.6]})
            for arm in qt.ARMS[1:]:
                for m in qt.MEAS:
                    table.append({"band": band, "search": search, "arm": f"access_control minus {arm}", "measure": m, "mean": 0.0,
                                  "ci95": [None, None], "pairs_up": 1, "pairs_down": 2})
    eq = {a: {"requests": 6, "equal": 6 if a == "only_permitted" else 1} for a in qt.ARMS[1:]}
    checks = {"rows_equal_to_access_control": eq, "access_control_rows_equal_in_the_three_passes": True,
              "newest_version_rows_not_newest": {"not_newest": 0, "rows": 60}, "every_version_rows_of_an_older_version": {"older": 7, "rows": 60},
              "failures": {"allowed": 0, "latest": 0, "every": 0}}
    return {"size": size, "pairs": 2, "questions": 2, "askers": 2, "excluded_questions": [], "checks": checks, "table": table,
            "bands": {"0%-1%": {"pairs": 0, "questions": 0, "askers": 0}}}


def test_the_tables_name_each_size_the_equal_rows_and_every_search(tmp_path):
    p = tmp_path / "score_x1.json"
    p.write_text(json.dumps(_score()))
    out = tmp_path / "q.md"
    qt.main([str(out), str(p)])
    text = out.read_text()
    assert "## x1" in text and "only the passages the asker may read 6 of 6" in text and "newest version, no access control 1 of 6" in text
    assert all(f"### x1, {s} search" in text for s in qt.SEARCHES)
    assert "| with access control | 0.500 [0.400, 0.600]" in text and "0.000 (1 up / 2 down)" in text
    assert "failed requests: 0" in text
