"""Statistics of the timed requests: median and 95th percentile with a bootstrap interval that resamples whole questions, and the log-log
slope of a stage against the number of documents across sizes, with an interval from the same resampling.

Every value is one timed request (one pair, one mode, one side, one repetition). `groups` gives the question of each value: a resample
draws questions with replacement and takes every value of each drawn question (its askers and repetitions are not independent)."""
from __future__ import annotations

import math
import random
import statistics
from statistics import median

BOOTSTRAP = 2000
SEED = 1


def p95(xs: list[float]) -> float:
    """The 95th percentile by nearest rank: the value at place ceil(0.95 n) of the sorted values (1-based)."""
    s = sorted(xs)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


def _by_group(groups: list) -> tuple[list, dict]:
    by: dict = {}
    for i, g in enumerate(groups):
        by.setdefault(g, []).append(i)
    return sorted(by, key=str), by


def resample_index(groups: list, rng: random.Random) -> list[int]:
    """The places of one resample: whole groups drawn with replacement, all values of each."""
    labels, by = _by_group(groups)
    return [i for g in rng.choices(labels, k=len(labels)) for i in by[g]]


def summary(values: list[float], groups: list, resamples: int = BOOTSTRAP, seed: int = SEED) -> dict:
    """Median and 95th percentile of `values` (milliseconds) with 95% bootstrap intervals resampling whole groups."""
    if not values:
        return {"n": 0}
    if len(groups) != len(values):
        raise ValueError("one group label per value")
    rng = random.Random(seed)
    meds, p95s = [], []
    for _ in range(resamples):
        idx = resample_index(groups, rng)
        xs = [values[i] for i in idx]
        meds.append(statistics.median(xs))
        p95s.append(p95(xs))
    meds.sort()
    p95s.sort()
    lo, hi = int(0.025 * resamples), int(0.975 * resamples) - 1
    return {"n": len(values), "questions": len(set(groups)), "median": statistics.median(values), "median_ci95": [meds[lo], meds[hi]],
            "p95": p95(values), "p95_ci95": [p95s[lo], p95s[hi]], "min": min(values), "max": max(values)}


def fit_slope(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else float("nan")


def loglog_slope(docs: list[int], series: list[tuple[list[float], list]], resamples: int = BOOTSTRAP, seed: int = SEED) -> dict:
    """Least-squares slope of log(median) against log(number of documents) through every size, with a 95% interval.

    `series[i]` is (values, groups) at size `docs[i]`. A resample draws the questions once (from those present at every size) and takes
    their values at every size. Needs at least two different sizes; with two it is the log ratio of the medians over the log ratio of
    the sizes, and `sizes` says how many points it rests on."""
    if len(docs) != len(series) or len(set(docs)) < 2:
        raise ValueError(f"a slope needs at least two different sizes, got {sorted(set(docs))}")
    common = set(series[0][1])
    for _, g in series[1:]:
        common &= set(g)
    if not common:
        raise ValueError("no question is present at every size")
    labels = sorted(common, key=str)
    places = [{lab: [i for i, g in enumerate(gs) if g == lab] for lab in labels} for _, gs in series]
    lx = [math.log(d) for d in docs]

    def slope(drawn: list) -> float:
        meds = []
        for (vals, _), where in zip(series, places):
            xs = [vals[i] for lab in drawn for i in where[lab]]
            m = statistics.median(xs)
            if m <= 0:
                raise ValueError(f"a median of {m} has no logarithm")
            meds.append(math.log(m))
        return fit_slope(lx, meds)

    rng = random.Random(seed)
    draws = sorted(slope(rng.choices(labels, k=len(labels))) for _ in range(resamples))
    return {"slope": slope(labels), "slope_ci95": [draws[int(0.025 * resamples)], draws[int(0.975 * resamples) - 1]],
            "sizes": len(set(docs)), "documents": list(docs), "questions": len(labels)}


DIFFERENCES = ("access_adds", "access_adds_enforcing", "normal_minus_reference_server_totals", "instrumentation", "tool_minus_direct")  # measures that are a difference of two requests: their median may be near zero
RULE = "every test and every size times the same first 120 entries of the fixed list (one warm-up, three timed repetitions); the precision is reported, nothing is decided from it"


def pair_medians(values: list[float], groups: list, pair_of: list) -> tuple[list[float], list]:
    """The median of each pair's repetitions, in the order the pairs first appear, with each pair's question."""
    by: dict = {}
    q: dict = {}
    for v, g, p in zip(values, groups, pair_of):
        by.setdefault(p, []).append(v)
        q[p] = g
    return [statistics.median(v) for v in by.values()], [q[p] for p in by]


def precision(values: list[float], groups: list, pair_of: list, normal_median: float | None = None, resamples: int = BOOTSTRAP, seed: int = SEED) -> dict:
    """The median over pairs (each pair its repetitions' median), its 95% bootstrap interval resampling whole questions, and the half-width
    of the interval in the measure's unit and as a percentage of the median; with `normal_median` (the normal request's median over pairs,
    for a difference) also as a percentage of that."""
    meds, qs = pair_medians(values, groups, pair_of)
    rng = random.Random(seed)
    draws = sorted(statistics.median([meds[i] for i in resample_index(qs, rng)]) for _ in range(resamples))
    lo, hi = draws[int(0.025 * resamples)], draws[int(0.975 * resamples) - 1]
    m = statistics.median(meds)
    half = (hi - lo) / 2
    out = {"pairs": len(meds), "questions": len(set(qs)), "median_over_pairs": m, "ci95": [lo, hi], "half_width": half,
           "half_width_pct_of_median": (100 * half / abs(m)) if m else None}
    if normal_median:
        out["half_width_pct_of_normal_request"] = 100 * half / abs(normal_median)
    return out


def within(p: dict, measure: str, target_pct: float) -> tuple[bool, float | None]:
    """Whether a measure's precision meets the target: the half-width as a percentage of its own median, or, for a difference, of the
    normal request's median."""
    pct = p.get("half_width_pct_of_normal_request") if measure in DIFFERENCES else p.get("half_width_pct_of_median")
    return (pct is not None and pct <= target_pct), pct


DEFINITIONS = ("A value is one question-asker pair: the median of its timed passes, per channel and per measure, each pass's figure "
               "computed request by request first (a part such as enforcing = normal request - reference request - checking is computed "
               "for each request of the same question and pass, then its median taken; never as a difference of medians). The reported median "
               "is the median of the pair values; its 95% interval comes from bootstraps (2000 resamples, seed 1) that resample whole "
               "askers, whole questions, and both independently; the widest of the three is reported. The 95-of-100 figure (p95) is over "
               "the individual timed requests and is descriptive only, with the slowest 5% of requests listed. Medians and p95 of the parts do not add up to those of the whole. Growth between sizes is the median of the "
               "per-pair ratios of the larger size's value to the smaller's, with the same bootstrap; the log-log slope is a second view.")


def pair_values(values: list[float], pair_of: list, asker_of: list) -> tuple[list, list[float], list]:
    """(pair ids, the median of each pair's values, each pair's asker), pairs in the order they first appear."""
    by: dict = {}
    who: dict = {}
    for v, p, a in zip(values, pair_of, asker_of):
        by.setdefault(p, []).append(v)
        who[p] = a
    ids = list(by)
    return ids, [statistics.median(by[p]) for p in ids], [who[p] for p in ids]


def _asker_bootstrap(vals: list[float], askers: list, stat, resamples: int = BOOTSTRAP, seed: int = SEED) -> list[float]:
    rng = random.Random(seed)
    return sorted(stat([vals[i] for i in resample_index(askers, rng)]) for _ in range(resamples))


def _two_way(vals: list[float], askers: list, questions: list, resamples: int = BOOTSTRAP, seed: int = SEED) -> list[float]:
    """Medians of resamples that draw askers and questions independently, each with replacement: a pair is taken as many times as
    its asker was drawn times its question was drawn."""
    rng = random.Random(seed)
    la, lq = sorted(set(askers), key=str), sorted(set(questions), key=str)
    out = []
    for _ in range(resamples):
        ca, cq = {}, {}
        for x in rng.choices(la, k=len(la)):
            ca[x] = ca.get(x, 0) + 1
        for x in rng.choices(lq, k=len(lq)):
            cq[x] = cq.get(x, 0) + 1
        xs = [v for v, a, q in zip(vals, askers, questions) for _ in range(ca.get(a, 0) * cq.get(q, 0))]
        if xs:
            out.append(statistics.median(xs))
    return sorted(out)


def pair_summary(values: list[float], pair_of: list, asker_of: list, normal_median: float | None = None, question_of: list | None = None,
                 unit: str = "ms", resamples: int = BOOTSTRAP) -> dict:
    """The statistics of one measure (DEFINITIONS). The 95% interval of the median is computed three ways, resampling whole askers,
    whole questions, and both independently; the widest is the margin reported (`median_ci95`, its way in `margin_by`)."""
    ids, vals, askers = pair_values(values, pair_of, asker_of)
    qmap = dict(zip(pair_of, question_of)) if question_of is not None else {p: p for p in ids}
    questions = [qmap[p] for p in ids]
    ways = {"askers": _asker_bootstrap(vals, askers, statistics.median, resamples),
            "questions": _asker_bootstrap(vals, questions, statistics.median, resamples),
            "both": _two_way(vals, askers, questions, resamples)}
    cis = {k: [d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]] for k, d in ways.items() if d}
    widest = max(cis, key=lambda k: cis[k][1] - cis[k][0])
    lo, hi = cis[widest]
    m = statistics.median(vals)
    half = (hi - lo) / 2
    order = sorted(range(len(values)), key=lambda i: -values[i])
    slow = [{"pair": pair_of[i], "asker": asker_of[i], "value": values[i]} for i in order[:max(1, math.ceil(0.05 * len(values)))]]
    out = {"median": m, "median_ci95": [lo, hi], "margin_by": widest, "ci95_by": cis, "half_width": half,
           "half_width_pct_of_median": (100 * half / abs(m)) if m else None,
           "p95": p95(values), "p95_over": "requests", "slowest_5pct_requests": slow, "min": min(vals), "max": max(vals), "n": len(vals), "pairs": len(vals),
           "askers": len(set(askers)), "questions": len(set(questions)), "requests": len(values), "unit": unit,
           "pair_ids": ids, "pair_values": vals, "pair_askers": askers}
    if normal_median:
        out["half_width_pct_of_normal_request"] = 100 * half / abs(normal_median)
    out["precision"] = {k: out[k] for k in ("median", "median_ci95", "margin_by", "half_width", "half_width_pct_of_median", "pairs", "askers", "questions")}
    out["precision"]["median_over_pairs"] = m
    if normal_median:
        out["precision"]["half_width_pct_of_normal_request"] = out["half_width_pct_of_normal_request"]
    return out


def paired_ratio(small: dict, large: dict, asker_of: dict, resamples: int = BOOTSTRAP) -> dict:
    """The median over the pairs present at both sizes of value(large) / value(small), with a 95% interval resampling askers."""
    ids = [p for p in small if p in large and small[p] > 0]
    if not ids:
        return {"ratio": None, "why": "no pair with a positive value at both sizes"}
    r = [large[p] / small[p] for p in ids]
    askers = [asker_of[p] for p in ids]
    draws = _asker_bootstrap(r, askers, statistics.median, resamples)
    return {"ratio": statistics.median(r), "ratio_ci95": [draws[int(0.025 * resamples)], draws[int(0.975 * resamples) - 1]],
            "pairs": len(ids), "askers": len(set(askers))}
