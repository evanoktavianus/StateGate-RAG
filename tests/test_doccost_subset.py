"""The first N of the fixed list against all, from one run: the subset is taken by list position, never by row order; the per-group
and reweighted views; a view the rows cannot give is said to be missing."""
import random

import pytest

from evalkit.doccost import httpclient, subset


def rep(v, p):
    out = {k: v for k in httpclient.HTTP_STAGES["keyword"]}
    out.update(plain_request=v, staged_equals_plain=True, status_ok=True, **{"pass": p})
    return out


def make(n=12, third=True):
    listed = [{"question": f"q{i}", "asker": f"p{i % 5}", "workflow": f"w{i % 2}", "third": (i % 3 if third else None)} for i in range(n)]
    # each pair's time is its list position: the first entries are the fastest
    rows = [{**p, "channels": {"keyword": [rep(0.001 * (i + 1), k) for k in range(3)]}} for i, p in enumerate(listed)]
    run = {"settings": {"channels": ["keyword"]}, "collection": {"documents": 10}, "per_pair": rows, "size": "t", "provenance": {"code": {"commit": "c"}}}
    return run, listed


def test_the_first_entries_are_taken_by_list_position_not_by_row_order():
    run, listed = make()
    random.Random(3).shuffle(run["per_pair"])
    sub = subset.first_rows(run["per_pair"], listed, 4, "pair")
    assert [r["question"] for r in sub] == ["q0", "q1", "q2", "q3"]
    rep_ = subset.check_subset(run, 4, "pair", listed)
    row = next(r for r in rep_["rows"] if r["view"].startswith("(i)") and r["measure"] == "e_request")
    assert row["n_first"] == 4 and row["n_all"] == 12 and abs(row["median_first"] - 2.5) < 1e-9 and abs(row["median_all"] - 6.5) < 1e-9
    assert row["inside"] is False  # all pairs are slower than the first four's interval


def test_by_question_takes_the_first_questions_of_the_list():
    run, listed = make()
    extra = [{**r, "asker": "other"} for r in run["per_pair"]]  # the same questions asked by a second person
    run["per_pair"] = extra + run["per_pair"]
    sub = subset.first_rows(run["per_pair"], listed, 3, "question")
    assert sorted({r["question"] for r in sub}) == ["q0", "q1", "q2"] and len(sub) == 6


def test_a_row_outside_the_list_is_an_error():
    run, listed = make()
    with pytest.raises(ValueError):
        subset.first_rows(run["per_pair"], listed[1:], 4, "pair")


def test_group_views_and_reweighting():
    run, listed = make(12)
    rep_ = subset.check_subset(run, 6, "pair", listed)
    views = set(rep_["views"])
    assert any(v.startswith("(ii) per third") for v in views) and any(v.startswith("(ii) per workflow") for v in views)
    assert any(v.startswith("(iii)") and "third" in v for v in views) and any(v.startswith("(iii)") and "workflow" in v for v in views)
    assert set(rep_["mix"]) == {"third", "workflow"} and rep_["mix"]["third"]["first"]["0"]["pairs"] == 2
    assert rep_["decide"]["views"] and all(v.startswith(("(ii)", "(iii)")) for v in rep_["decide"]["views"])
    assert "Mix by third" in subset.markdown(rep_)


def test_a_view_the_rows_cannot_give_is_said_to_be_missing():
    run, listed = make(12, third=False)
    rep_ = subset.check_subset(run, 6, "pair", listed)
    assert any("per third" in n and "not available" in n for n in rep_["notes"])
    assert not any("third" in v for v in rep_["views"])


def test_weighted_median():
    assert subset.weighted_median([1, 2, 3], [1, 1, 1]) == 2
    assert subset.weighted_median([1, 2, 3], [0, 0, 1]) == 3


def test_slices_cover_every_entry_once_and_stay_mixed():
    entries = list(range(504))
    n = 3
    parts = [entries[k::n] for k in range(n)]
    assert sorted(x for p in parts for x in p) == entries and sum(len(p) for p in parts) == 504
    assert all(not (set(a) & set(b)) for i, a in enumerate(parts) for b in parts[i + 1:])
    assert httpclient.slice_of("2/3") == (2, 3)
    with pytest.raises(ValueError):
        httpclient.slice_of("3/3")


def _saved(sl, rows):
    return {"header": {"size": "t", "collection": {"documents": 10}, "settings": {"interface": "http", "channels": ["keyword"], "slice": sl, "machine": f"m{sl[0]}"}},
            "tail": {"failures": [], "skipped": [], "timed_seconds": 1.0, "channels": ["keyword"], "references": [], "plans": {}},
            "rows": rows, "blocks": [{"block": 0, "complete": True}], "failures": [], "resumes": []}


def test_the_records_of_several_machines_make_one_run():
    run, listed = make(6)
    rows = run["per_pair"]
    merged = httpclient.merge_saved([_saved("0/2", rows[0::2]), _saved("1/2", rows[1::2])])
    assert len(merged["rows"]) == 6 and {r["machine"] for r in merged["rows"]} == {"m0", "m1"}
    assert merged["header"]["settings"]["slices"] == ["0/2", "1/2"] and len(merged["blocks"]) == 2 and merged["tail"]["timed_seconds"] == 2.0
    with pytest.raises(ValueError):  # a slice missing
        httpclient.merge_saved([_saved("0/3", rows[0::3]), _saved("1/3", rows[1::3])])
    with pytest.raises(ValueError):  # the same pair in two slices
        httpclient.merge_saved([_saved("0/2", rows[0::2]), _saved("1/2", rows[0::2])])
    other = _saved("1/2", rows[1::2])
    other["header"]["settings"]["channels"] = ["vector"]
    with pytest.raises(ValueError):  # different settings
        httpclient.merge_saved([_saved("0/2", rows[0::2]), other])


def test_groups_can_be_the_askers():
    run, listed = make(12)
    rep_ = subset.check_subset(run, 6, "pair", listed, groups=("asker",))
    assert rep_["groups"] == ["asker"] and set(rep_["mix"]) == {"asker"}
    assert any(v.startswith("(ii) per asker") for v in rep_["views"]) and not any("third" in v for v in rep_["views"])
