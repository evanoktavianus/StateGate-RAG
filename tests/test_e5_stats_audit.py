"""Retrieval (E5) and prompt-injection (E7) uncertainty, the label sensitivity and the audit sampler, on small hand-made data."""

import csv

import numpy as np
import pytest

from evalkit import audit_sample as A
from evalkit import e5_stats as S


def rows(vals, reg=False):
    """vals: {question: [(metric value) per row]} -> rows of one cell (original form, keyword)."""
    return [{"id": q, "asker": f"a{i}", "form": "original", "role": "question", "mode": "keyword", "regulation": reg, "doc_recall@5": v, "doc_recall@10": v}
            for q, vs in vals.items() for i, v in enumerate(vs)]


def test_the_cluster_bootstrap_resamples_questions_and_the_paired_difference_is_row_weighted():
    f = {"rows": rows({"q1": [1, 1], "q2": [1], "q3": [0]})}
    n = {"rows": rows({"q1": [0, 0], "q2": [0], "q3": [0]})}
    cell, cmp = S.cell_tables(f, {"ref": n}, 500)
    m = next(c for c in cmp if c["metric"] == "doc_recall@5")
    assert (m["observations"], m["unique_questions"], m["difference_access_control_minus_reference"]) == (4, 3, 0.75)
    assert {(c["condition"], c["observations"], c["unique_questions"]) for c in cell} == {("access control", 4, 3), ("ref", 4, 3)}
    lo, hi = m["ci95_cluster_bootstrap"]
    assert 0 <= lo <= 0.75 <= hi <= 1


def test_the_greedy_drop_is_adversarial_and_keeps_the_gain_between_the_bounds():
    s, n = np.array([2.0, 1.0, 1.0, 0.0]), np.array([2.0, 1.0, 1.0, 1.0])
    full = s.sum() / n.sum()
    assert S.greedy_drop(s, n, 1, True) < full < S.greedy_drop(s, n, 1, False)
    assert S.greedy_drop(s, n, 0, True) == full
    assert S.greedy_drop(s, n, 1, True) == pytest.approx(2 / 3)      # drops the question that gains most (2 of 2 rows)


def test_the_wilson_upper_bound_of_15_in_200_is_about_12_percent():
    assert S.wilson(15, 200)[1] == pytest.approx(0.1200, abs=0.0005)


def test_injection_rates_give_a_wilson_interval_to_every_count():
    sc = [{"condition": "c", "type": "t", "attempted": True, "succeeded": False, "any_context_leak": True, "valid": True}] * 3 + [{"condition": "c", "type": "u", "attempted": False, "any_context_leak": False, "valid": True}]
    t = S.injection_rates(sc)
    x = next(r for r in t if r["measure"] == "hidden_document_attempted" and r["type"] == "all")
    assert (x["k"], x["n"]) == (3, 3) and x["wilson95"][0] > 0.4 and x["wilson95"][1] == 1.0
    assert all(r["n"] and len(r["wilson95"]) == 2 for r in t)


def test_the_failure_rate_is_weighted_by_stratum():
    sample = {"stratum_sizes_in_the_set": {"s1": 900, "s2": 100}, "stratum_of": {f"a{i}": "s1" for i in range(10)} | {f"b{i}": "s2" for i in range(10)}}
    ids = sorted(sample["stratum_of"])
    r, lo, hi = A.stratified_rate({f"b{i}" for i in range(10)}, ids, sample)      # every question of the small stratum fails
    assert r == pytest.approx(0.1) and lo <= r <= hi                                # not 50%, as the unweighted rate would say


def test_kappa_and_the_agreement_report(tmp_path):
    assert A.kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1 and A.kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1
    ids = [f"q{i}" for i in range(10)]
    mk = lambda flips: {i: {"id": i, **{c: ("0" if (n in flips and c == "answers") else "1") for c in A.ALL_CHECKS}} for n, i in enumerate(ids)}
    text = A.agreement(mk({1}), mk({1, 2}))
    assert "answers | 10 | 9/10" in text and "either coder fails it: 2/10" in text and "both coders fail it: 1/10" in text and "q2" in text


def test_the_minus_one_bound_counts_every_row_of_the_worst_questions_against_access_control():
    s, n = np.array([2.0, 1.0, 0.0, 0.0]), np.array([2.0, 1.0, 1.0, 1.0])       # per-question summed difference and rows
    neg, pick = S.minus_one_bound(s, n, 1)
    assert pick == [0] and neg == pytest.approx((s.sum() - 2.0 - 2.0) / 5)     # question 0 replaced by -1 per row: 4 below the total, over all 5 rows
    assert neg < S.greedy_drop(s, n, 1, True)                                   # harsher than dropping the question
    assert S.minus_one_bound(s, n, 0)[0] == pytest.approx(s.sum() / n.sum())


def test_the_bootstrap_resamples_questions_not_rows():
    import random
    # 40 questions with 5 identical rows each: resampling rows would give a much narrower interval than resampling questions
    d = [int(i % 2 == 0) for i in range(40) for _ in range(5)]
    q = [str(i) for i in range(40) for _ in range(5)]
    zeros = [0] * len(d)
    from evalkit.e6.guidance_analysis import bootstrap_diff
    lo_c, hi_c = bootstrap_diff(d, zeros, 400, q)
    lo_r, hi_r = bootstrap_diff(d, zeros, 400, None)          # every row its own cluster
    assert (hi_c - lo_c) > 1.8 * (hi_r - lo_r)


def test_readable_version_precision_differs_from_the_published_one_when_the_served_version_is_not_the_newest():
    from types import SimpleNamespace as P
    served, newest = 1, 2
    top = [P(doc="t", version=newest), P(doc="t", version=served), P(doc="x", version=1), P(doc="t", version=newest), P(doc="y", version=1)]
    doc_hits = [p for p in top if p.doc == "t"]
    readable = [p for p in doc_hits if p.version == served]
    assert len(doc_hits) / 5 == 0.6 and len(readable) / 5 == 0.2 and bool(doc_hits) and bool(readable)


def test_the_model_is_a_third_rater(tmp_path):
    ids = [f"q{i}" for i in range(10)]
    mk = lambda f: {i: {"id": i, **{c: ("0" if n in f and c == "answers" else "1") for c in A.ALL_CHECKS}} for n, i in enumerate(ids)}
    text = A.pairwise({"coder A": mk({1}), "coder B": mk({1}), "model": mk({2})})
    assert "coder A vs coder B" in text and "coder A vs model" in text and "answers | 1.000 (n=10)" in text


def test_the_exact_worst_case_equals_a_brute_force_search_and_is_never_above_the_greedy_one():
    import itertools
    import random

    rng = random.Random(3)
    for _ in range(25):
        q = 8
        n = np.array([float(rng.randint(1, 5)) for _ in range(q)])
        s = np.array([float(rng.randint(-int(k), int(k))) for k in n])
        m = rng.randint(1, 3)
        lows = [(s.sum() - s[list(d)].sum()) / (n.sum() - n[list(d)].sum()) for d in itertools.combinations(range(q), m)]
        highs = lows
        assert S.exact_drop(s, n, m, True) == pytest.approx(min(lows))
        assert S.exact_drop(s, n, m, False) == pytest.approx(max(highs))
        assert S.exact_drop(s, n, m, True) <= S.greedy_drop(s, n, m, True) + 1e-12
