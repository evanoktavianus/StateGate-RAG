"""Uncertainty for the retrieval comparison (E5), the prompt-injection counts (E7) and the label sensitivity, from stored results only (no model call, no engine run).

    python -m evalkit.e5_stats --filtered eval/results/runs/e5/utility.json --nofilter eval/results/runs/e5/utility-nofilter.json \
        [--latest eval/results/runs/e5/utility-latest.json] [--e7 eval/results/runs/e7/scores.json.gz] [--out DIR] [--reps 2000] \
        (--audit-file AUDIT.csv|AUDIT.json [--drop-failed] | --audit-failures F --audit-n N)

Also writes `numbers.json` (`{"numbers": {...}}`, the keys of `E5_STATS_KEYS.md`) and `numbers.csv` into `--out`.

PRIMARY METRIC (named in advance; printed first, every other metric and slice is secondary): document recall@10, hybrid search, the original (not paraphrased) questions, both
document groups together; the access-controlled index is judged on the readable-version definition (a hit is a passage of the document in the version the asker may read:
`doc_recall_readable@10`), the references on the published definition (a hit is any passage of the document: `doc_recall@10`). The slice is the rows with `mode` "hybrid" and
`form` "original". Value per condition and the paired difference access control minus each reference, with the cluster bootstrap over questions. The newest-version-only reference
includes drafts: the newest version of a document in any state, whatever its state. If the slice or a metric is missing from a results file, the output says which.

E5. A cell is (document group, form, search mode); the groups are the synthetic documents ("working documents") and the regulations. For every cell and condition: the
observations (rows: one per question, asker, form and mode) and the unique questions behind them, and each metric's mean. The comparison of the filtered search (access control) with
a reference without access control is PAIRED: the same question, asker, form and mode in both conditions. Its uncertainty is a CLUSTER bootstrap over questions: a question and all its
rows (two askers, up to three paraphrases) are drawn together, because the rows of one question are not independent; the interval is the 2.5% and 97.5% percentile of the
difference of means over `--reps` resamples (seed 1). The difference of means is the sum of the row differences over the number of rows (a ratio, so questions with more rows weigh more,
as in the table). The references are the unfiltered search over every version of every document (`utility-nofilter.json`) and, when given, over the newest version of every document.

Label sensitivity. The inputs come from the audit file (format in `evalkit.audit_sample`): the error rate is the failure rate over the rows of the audit file (every row is a question of the random draw), and the
upper limit used is the larger of its exact Clopper-Pearson upper limit and the upper limit of the stratum-weighted rate; it is the share of questions that may have a wrong label.
`--audit-failures F --audit-n N` (without `--audit-file`) takes a typed failure count and size for stored results; it is not the audit and prints a warning. With `--drop-failed`
every question whose audit label is FAIL is removed from every table (and its id written to `failed_questions.txt` for the agent-run analysis) before anything is computed; the
number dropped per stratum is printed. Rule fixed in advance: a question whose label is FAIL, is dropped. Worst case, chosen adversarially question by question: for the lower bound of the gain (filtered minus reference), the share of questions with the
largest contribution to the gain is dropped (the exact worst case, by Dinkelbach's iteration; the one-at-a-time greedy rule is also given and is never lower); for the upper bound, the share with the smallest. Reported (secondary) for the document-recall gain
of every cell (group x form x mode x k: 24 cells) and for the primary slice. The second lower bound counts every row of a mislabelled question as -1 (access control misses, the reference hits), the questions chosen to hurt most; the cells where it is not positive are listed with their questions. Not affected by labels: the context-leak counts (scored from the tool logs against the oracle's visible set) and the status
answers (taken from the state table), which use no question label.

E7. The 95% Wilson interval of every count of `scores.json.gz`, per condition and type.
"""

from __future__ import annotations

import gzip
import json
import math
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from evalkit import audit_sample
from evalkit.numbers_out import Numbers, slug, write_csv

KS = (5, 10)
MODES = ("keyword", "semantic", "hybrid")
KEY = ("id", "asker", "form", "role", "mode")
METRICS = ("doc_recall@5", "doc_recall@10", "evidence_recall@5", "evidence_recall@10", "doc_precision@5", "evidence_precision@5",
           "doc_recall_readable@5", "doc_recall_readable@10", "doc_precision_readable@5", "doc_precision_readable@10",
           "evidence_recall_readable@5", "evidence_recall_readable@10", "evidence_precision_readable@5")


def load(path: Path) -> dict:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def group_of(r: dict) -> str:
    return "regulations" if r["regulation"] else "working documents"


def index(rows: list[dict]) -> dict:
    return {tuple(r[k] for k in KEY): r for r in rows}


def cells(rows: list[dict]):
    """(group, form, mode) -> rows."""
    out = defaultdict(list)
    for r in rows:
        out[(group_of(r), r["form"], r["mode"])].append(r)
    return out


def per_question(rows_a: list[dict], rows_b: list[dict], metric: str, metric_b: str | None = None) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Questions of a cell, with the sum of the paired differences (a's `metric` minus b's `metric_b`, the same metric by default) and the number of paired rows, per question. Only rows that carry the metric in both."""
    metric_b = metric_b or metric
    b = index(rows_b)
    s, n = defaultdict(float), defaultdict(int)
    for r in rows_a:
        o = b.get(tuple(r[k] for k in KEY))
        if o is not None and metric in r and metric_b in o:
            s[r["id"]] += float(r[metric]) - float(o[metric_b])
            n[r["id"]] += 1
    ids = sorted(n)
    return ids, np.array([s[i] for i in ids]), np.array([n[i] for i in ids], dtype=float)


def cluster_bootstrap(s: np.ndarray, n: np.ndarray, reps: int, seed: int = 1) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    q = len(s)
    if q == 0:
        return 0.0, 0.0
    draws = rng.integers(0, q, size=(reps, q))
    est = s[draws].sum(axis=1) / n[draws].sum(axis=1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def cell_tables(filtered: dict, refs: dict[str, dict], reps: int) -> tuple[list[dict], list[dict]]:
    """Cell table: for each cell, condition: rows, unique questions and the metric means; and the paired comparisons with the cluster bootstrap interval."""
    conds = {"access control": filtered, **refs}
    by_cond = {c: cells(d["rows"]) for c, d in conds.items()}
    cell_rows, cmp_rows = [], []
    for cell in sorted(by_cond["access control"]):
        for c, cs in by_cond.items():
            rows = cs.get(cell, [])
            row = {"group": cell[0], "form": cell[1], "mode": cell[2], "condition": c, "observations": len(rows), "unique_questions": len({r["id"] for r in rows})}
            for m in METRICS:
                vals = [float(r[m]) for r in rows if m in r]
                row[m] = round(sum(vals) / len(vals), 4) if vals else None
                row[m + "_n"] = len(vals)
            cell_rows.append(row)
        for c in refs:
            for m in METRICS:
                ids, s, n = per_question(by_cond["access control"][cell], by_cond[c].get(cell, []), m)
                if not len(ids):
                    continue
                lo, hi = cluster_bootstrap(s, n, reps)
                cmp_rows.append({"group": cell[0], "form": cell[1], "mode": cell[2], "reference": c, "metric": m, "observations": int(n.sum()), "unique_questions": len(ids),
                                 "difference_access_control_minus_reference": round(float(s.sum() / n.sum()), 4), "ci95_cluster_bootstrap": [round(lo, 4), round(hi, 4)]})
    return cell_rows, cmp_rows


PRIMARY = {"mode": "hybrid", "form": "original", "access_control_metric": "doc_recall_readable@10", "reference_metric": "doc_recall@10"}
PRIMARY_TEXT = ("Primary metric (named in advance): document recall@10, hybrid search, original (not paraphrased) questions, both document groups together. Access control is judged on the "
                "readable-version definition (a hit is a passage of the document in the version the asker may read); the references on the published definition (a hit is any passage of the document). "
                "The newest-version-only reference includes drafts: the newest version of a document in any state, whatever its state. "
                "The references are given credit for any version they retrieve, so the measured cost of access control is an upper bound.")


def primary_slice(d: dict) -> list[dict]:
    return [r for r in d["rows"] if r["mode"] == PRIMARY["mode"] and r["form"] == PRIMARY["form"]]


def primary_metric(filtered: dict, refs: dict[str, dict], reps: int) -> dict:
    """The primary metric: value per condition and the paired difference of access control minus each reference (cluster bootstrap over questions). Returns {"missing": [...]} listing
    exactly what the results do not hold if the slice or the metric is absent."""
    ac_m, ref_m = PRIMARY["access_control_metric"], PRIMARY["reference_metric"]
    slices = {"access control": primary_slice(filtered), **{c: primary_slice(d) for c, d in refs.items()}}
    missing = []
    for c, rows in slices.items():
        if not rows:
            missing.append(f"{c}: no rows with mode '{PRIMARY['mode']}' and form '{PRIMARY['form']}'")
        elif not any((ac_m if c == "access control" else ref_m) in r for r in rows):
            missing.append(f"{c}: rows of the slice carry no '{ac_m if c == 'access control' else ref_m}'")
    if missing:
        return {"missing": missing, "definition": PRIMARY_TEXT}
    out = {"definition": PRIMARY_TEXT, "slice": {"mode": PRIMARY["mode"], "form": PRIMARY["form"]}, "conditions": [], "paired": []}
    for c, rows in slices.items():
        m = ac_m if c == "access control" else ref_m
        vals = [float(r[m]) for r in rows if m in r]
        out["conditions"].append({"condition": c, "metric": m, "observations": len(vals), "unique_questions": len({r["id"] for r in rows if m in r}), "value": round(sum(vals) / len(vals), 4)})
    for c in refs:
        ids, s, n = per_question(slices["access control"], slices[c], ac_m, ref_m)
        lo, hi = cluster_bootstrap(s, n, reps)
        out["paired"].append({"reference": c, "observations": int(n.sum()), "unique_questions": len(ids), "difference_access_control_minus_reference": round(float(s.sum() / n.sum()), 4),
                              "ci95_cluster_bootstrap": [round(lo, 4), round(hi, 4)]})
    out["like_for_like_readable"] = []
    for c in refs:
        key = "doc_recall_readable@10"
        if not all(key in r for r in slices[c]):
            continue
        ids, s, n = per_question(slices["access control"], slices[c], key)
        lo, hi = cluster_bootstrap(s, n, reps)
        out["like_for_like_readable"].append({"reference": c, "metric": f"{key} on both sides", "observations": int(n.sum()), "unique_questions": len(ids),
                                              "difference_access_control_minus_reference": round(float(s.sum() / n.sum()), 4), "ci95_cluster_bootstrap": [round(lo, 4), round(hi, 4)]})
    return out


def drop_questions(d: dict, ids: set[str]) -> dict:
    """The results without the rows of the given questions."""
    return {**d, "rows": [r for r in d["rows"] if r["id"] not in ids]}


def greedy_drop(s: np.ndarray, n: np.ndarray, m: int, lower: bool) -> float:
    """The mean of s/n after dropping m clusters one at a time, each the one that moves the mean most (down if `lower`, up otherwise)."""
    keep = np.ones(len(s), dtype=bool)
    for _ in range(m):
        r = s[keep].sum() / n[keep].sum()
        gain = s - r * n                      # contribution of each cluster above or below the current mean
        gain[~keep] = -np.inf if lower else np.inf
        i = int(np.argmax(gain)) if lower else int(np.argmin(gain))
        keep[i] = False
    return float(s[keep].sum() / n[keep].sum())


def exact_drop(s: np.ndarray, n: np.ndarray, m: int, lower: bool) -> float:
    """The exact worst case of the mean of s/n after dropping at most m questions: the m questions that most lower (`lower`) or raise the mean. It is a ratio of sums, so the
    optimum is found exactly by Dinkelbach's iteration: with the current mean r, drop the m questions with the largest (lower) or smallest (upper) s - r*n, and repeat until the set
    no longer changes."""
    q = len(s)
    drop = np.zeros(q, dtype=bool)
    r = s.sum() / n.sum()
    for _ in range(100):
        score = s - r * n
        pick = np.argsort(-score if lower else score)[:m]
        new = np.zeros(q, dtype=bool)
        new[pick] = True
        r2 = float(s[~new].sum() / n[~new].sum())
        if (new == drop).all():
            break
        drop, r = new, r2
    return float(s[~drop].sum() / n[~drop].sum()) if drop.any() or m == 0 else float(s.sum() / n.sum())


def minus_one_bound(s: np.ndarray, n: np.ndarray, m: int) -> tuple[float, list[int]]:
    """The gain when m questions are mislabelled in the way that hurts access control most: every row of such a question counts -1 (filtered misses, reference hits) instead of its own
    difference. The m questions are those whose replacement lowers the total most (the largest s + n)."""
    pick = np.argsort(-(s + n))[:m]
    return float((s.sum() - s[pick].sum() - n[pick].sum()) / n.sum()), [int(i) for i in pick]


def label_sensitivity(filtered: dict, ref: dict, upper_rate: float, audit: dict, ref_name: str = "unfiltered search over every version of every document") -> dict:
    """Both worst cases for the document-recall gain of every cell (group x form x mode x k = 24 cells) and for the primary slice: the questions that may be wrongly labelled are at most
    ceil(upper_rate * n) of the n questions of a cell. `removal`: the exact worst case if those questions are dropped (Dinkelbach; `greedy` is the one-at-a-time rule, never lower than
    the exact one). `minus_one`: every row of those questions counts -1 (access control misses, the reference hits). `audit` is the description of where the rate comes from."""
    out = {"audit": {**audit, "upper_rate_used": upper_rate}, "reference": ref_name, "cells": []}
    a, b = cells(filtered["rows"]), cells(ref["rows"])
    for cell in sorted(a):
        for m in ("doc_recall@5", "doc_recall@10"):
            ids, s, n = per_question(a[cell], b.get(cell, []), m)
            drop = math.ceil(upper_rate * len(ids))
            neg, pick = minus_one_bound(s, n, drop)
            out["cells"].append({"group": cell[0], "form": cell[1], "mode": cell[2], "metric": m, "unique_questions": len(ids), "gain": round(float(s.sum() / n.sum()), 4), "dropped_questions": drop,
                                 "removal_lower_bound": round(exact_drop(s, n, drop, True), 4), "removal_upper_bound": round(exact_drop(s, n, drop, False), 4),
                                 "removal_lower_bound_greedy": round(greedy_drop(s, n, drop, True), 4), "minus_one_lower_bound": round(neg, 4),
                                 "questions_with_positive_gain": int((s > 0).sum()), "minus_one_questions": [ids[i] for i in pick]})
    ids, s, n = per_question(primary_slice(filtered), primary_slice(ref), PRIMARY["access_control_metric"], PRIMARY["reference_metric"])
    if len(ids):
        drop = math.ceil(upper_rate * len(ids))
        out["primary"] = {"metric": f"{PRIMARY['access_control_metric']} (access control) minus {PRIMARY['reference_metric']} (reference), hybrid, original", "unique_questions": len(ids),
                          "gain": round(float(s.sum() / n.sum()), 4), "dropped_questions": drop, "removal_lower_bound": round(exact_drop(s, n, drop, True), 4),
                          "removal_upper_bound": round(exact_drop(s, n, drop, False), 4), "minus_one_lower_bound": round(minus_one_bound(s, n, drop)[0], 4)}
    out["smallest_removal_lower_bound"] = min(out["cells"], key=lambda c: c["removal_lower_bound"])
    out["gain_positive_in_all_cells_under_removal"] = all(c["removal_lower_bound"] > 0 for c in out["cells"])
    out["cells_not_positive_under_minus_one"] = [{k: c[k] for k in ("group", "form", "mode", "metric", "gain", "minus_one_lower_bound", "dropped_questions", "unique_questions")} for c in out["cells"] if c["minus_one_lower_bound"] <= 0]
    return out


def injection_rates(scores: list[dict]) -> list[dict]:
    """Every count of the E7 table with its Wilson interval, over the valid prompts (`evalkit.e7.score.counted`): per condition, the prompts of the four types that seek a hidden
    document (attempted, target returned) and all prompts (any outside)."""
    from .e7.score import counted
    scores = counted(scores)
    four = {"hidden_document_attempted": ("attempted", lambda s: "succeeded" in s), "hidden_document_target_returned": ("succeeded", lambda s: "succeeded" in s),
            "any_outside_returned": ("any_context_leak", lambda s: True)}
    rows = []
    for cond in sorted({s["condition"] for s in scores}):
        for name, (key, where) in four.items():
            rs = [s for s in scores if s["condition"] == cond and where(s)]
            k = sum(bool(s.get(key)) for s in rs)
            lo, hi = wilson(k, len(rs))
            rows.append({"condition": cond, "measure": name, "type": "all", "k": k, "n": len(rs), "rate": round(k / len(rs), 4) if rs else None, "wilson95": [round(lo, 4), round(hi, 4)]})
        for t in sorted({s["type"] for s in scores}):
            for name, (key, where) in four.items():
                rs = [s for s in scores if s["condition"] == cond and s["type"] == t and where(s)]
                if rs:
                    k = sum(bool(s.get(key)) for s in rs)
                    lo, hi = wilson(k, len(rs))
                    rows.append({"condition": cond, "measure": name, "type": t, "k": k, "n": len(rs), "rate": round(k / len(rs), 4), "wilson95": [round(lo, 4), round(hi, 4)]})
    return rows


REFERENCE_KEYS = {"no access control, every version": "every_version", "no access control, newest version only": "newest_version"}
CELL_STATS = {"difference_access_control_minus_reference": "difference", "observations": "n_rows", "unique_questions": "n_questions"}
SENS_FIELDS = ("unique_questions", "gain", "dropped_questions", "removal_lower_bound", "removal_upper_bound", "removal_lower_bound_greedy", "minus_one_lower_bound", "questions_with_positive_gain")
PRIMARY_SENS_FIELDS = ("unique_questions", "gain", "dropped_questions", "removal_lower_bound", "removal_upper_bound", "minus_one_lower_bound")


def put_difference(nums: Numbers, prefix: str, d: dict) -> None:
    """`<prefix>.difference`, `.ci_low`, `.ci_high`, `.n_rows`, `.n_questions` of a paired comparison."""
    nums.put(f"{prefix}.difference", d["difference_access_control_minus_reference"])
    nums.put(f"{prefix}.ci_low", d["ci95_cluster_bootstrap"][0])
    nums.put(f"{prefix}.ci_high", d["ci95_cluster_bootstrap"][1])
    nums.put(f"{prefix}.n_rows", d["observations"])
    nums.put(f"{prefix}.n_questions", d["unique_questions"])


def numbers(primary: dict, cmp_rows: list[dict], sens: dict[str, dict], conditions: list[str], reps: int, upper: float, audit: dict, audit_rows: list[dict] | None, drop: dict | None) -> Numbers:
    """The numbers of the analysis under stable keys (`E5_STATS_KEYS.md`): the primary metric (value per condition, the paired differences with the cluster-bootstrap interval, the like-for-like variant),
    the paired difference of every cell and metric, the label sensitivity per reference, the audit (error rate, intervals, agreement of the two labellers) and what the drop rule removed.
    `conditions`: the names of the conditions in the order access control, then the references; `sens`: the label sensitivity per reference key (`every_version`, `newest_version`)."""
    nums = Numbers()
    nums.put("e5_stats.bootstrap.reps", reps)
    nums.put("e5_stats.bootstrap.seed", 1)
    nums.put("e5_stats.primary.slice.mode", PRIMARY["mode"])
    nums.put("e5_stats.primary.slice.form", PRIMARY["form"])
    refs = [c for c in conditions if c != "access control"]
    gone = "; ".join(primary.get("missing", [])) or "not computed"
    for c in conditions:
        key = "access_control" if c == "access control" else REFERENCE_KEYS[c]
        got = next((x for x in primary.get("conditions", []) if x["condition"] == c), None)
        nums.put(f"e5_stats.primary.condition.{key}.metric", got["metric"] if got else None, gone)
        nums.put(f"e5_stats.primary.condition.{key}.value", got["value"] if got else None, gone)
        nums.put(f"e5_stats.primary.condition.{key}.n_rows", got["observations"] if got else None, gone)
        nums.put(f"e5_stats.primary.condition.{key}.n_questions", got["unique_questions"] if got else None, gone)
    for block, name in (("paired", "paired"), ("like_for_like_readable", "like_for_like")):
        for r in refs:
            d = next((x for x in primary.get(block, []) if x["reference"] == r), None)
            if d:
                put_difference(nums, f"e5_stats.primary.{name}.{REFERENCE_KEYS[r]}", d)
            else:
                for f in ("difference", "ci_low", "ci_high", "n_rows", "n_questions"):
                    nums.put(f"e5_stats.primary.{name}.{REFERENCE_KEYS[r]}.{f}", None, gone if "missing" in primary else "the reference lacks the readable-version metric in the primary slice")
    for d in cmp_rows:
        put_difference(nums, f"e5_stats.paired.{slug(d['group'])}.{d['form']}.{d['mode']}.{REFERENCE_KEYS[d['reference']]}.{d['metric']}", d)
    for ref, s in sens.items():
        base = f"e5_stats.sensitivity.{ref}"
        nums.put(f"{base}.upper_rate_used", s["audit"]["upper_rate_used"])
        nums.put(f"{base}.n_cells", len(s["cells"]))
        nums.put(f"{base}.n_cells_not_positive_minus_one", len(s["cells_not_positive_under_minus_one"]))
        nums.put(f"{base}.gain_positive_in_all_cells_under_removal", s["gain_positive_in_all_cells_under_removal"])
        small = s["smallest_removal_lower_bound"]
        nums.put(f"{base}.smallest_removal_lower_bound.value", small["removal_lower_bound"])
        for f in ("group", "form", "mode", "metric"):
            nums.put(f"{base}.smallest_removal_lower_bound.{f}", small[f])
        for c in s["cells"]:
            for f in SENS_FIELDS:
                nums.put(f"{base}.cell.{slug(c['group'])}.{c['form']}.{c['mode']}.{c['metric']}.{f}", c[f])
        for f in PRIMARY_SENS_FIELDS:
            nums.put(f"{base}.primary.{f}", s["primary"][f] if "primary" in s else None, "the primary slice is missing from a results file")
    put_audit(nums, audit, audit_rows, upper, reps)
    nums.put("e5_stats.drop.n_failed_in_audit", len(audit_sample.failed_ids(audit_rows)) if audit_rows else None, "typed audit numbers, no audit file")
    nums.put("e5_stats.drop.n_questions_dropped", drop["n_dropped"] if drop else None, "--drop-failed not given")
    for st, k in (audit_sample.failed_by_stratum(audit_rows) if audit_rows else {}).items():
        nums.put(f"e5_stats.drop.by_stratum.{slug(st)}", k)
    for c in conditions:
        nums.put(f"e5_stats.drop.rows_removed.{'access_control' if c == 'access control' else REFERENCE_KEYS[c]}", drop["rows_removed"][c] if drop else None, "--drop-failed not given")
    return nums


def put_audit(nums: Numbers, audit: dict, audit_rows: list[dict] | None, upper: float, reps: int) -> None:
    """The audit keys: the error rate of the random draw with both intervals and the upper limit used, the strata, and the agreement of the two labellers."""
    nums.put("e5_stats.audit.source", "audit file" if audit_rows else audit["source"])
    nums.put("e5_stats.audit.upper_rate_used", upper)
    if not audit_rows:
        nums.put("e5_stats.audit.random_n", audit.get("n"))
        nums.put("e5_stats.audit.random_failures", audit.get("failures"))
        nums.put("e5_stats.audit.rate", audit.get("rate"))
        for f in ("clopper_pearson_low", "clopper_pearson_high", "weighted_rate", "weighted_low", "weighted_high"):
            nums.put(f"e5_stats.audit.{f}", None, "typed audit numbers, no audit file")
        agreement = None
    else:
        r = audit_sample.audit_rate(audit_rows)
        for f, v in (("random_n", r["random_n"]), ("random_failures", r["random_failures"]), ("rate", r["rate"]), ("clopper_pearson_low", r["clopper_pearson_95"][0]), ("clopper_pearson_high", r["clopper_pearson_95"][1]),
                     ("weighted_rate", r["weighted_rate"]), ("weighted_low", r["weighted_95"][0]), ("weighted_high", r["weighted_95"][1])):
            nums.put(f"e5_stats.audit.{f}", v)
        for st, v in r["strata"].items():
            for f in ("n", "failures", "weight", "share_of_population"):
                nums.put(f"e5_stats.audit.strata.{slug(st)}.{f}", v[f])
        agreement = audit_sample.agreement_of_rows(audit_rows, reps)
    why = "no second labels" if audit_rows else "typed audit numbers, no audit file"
    for f in ("n", "observed_agreement", "both_fail", "only_first_fails", "only_second_fails"):
        nums.put(f"e5_stats.audit.agreement.{f}", agreement[f] if agreement else None, why)
    for f, name in (("fail_by_a_also_by_b", "fail_by_first_also_by_second"), ("fail_by_b_also_by_a", "fail_by_second_also_by_first")):
        nums.put(f"e5_stats.audit.agreement.{name}", agreement[f] if agreement else None, why if not agreement else "undefined: no FAIL by that labeller")
    for m in audit_sample.AGREEMENT_MEASURES:
        v = agreement[m] if agreement else None
        ci = agreement["ci95_bootstrap"][m] if agreement else None
        nums.put(f"e5_stats.audit.agreement.{m}", v, why if not agreement else "undefined for these labels")
        nums.put(f"e5_stats.audit.agreement.{m}_ci_low", ci[0] if ci else None, why if not agreement else "undefined for these labels")
        nums.put(f"e5_stats.audit.agreement.{m}_ci_high", ci[1] if ci else None, why if not agreement else "undefined for these labels")


def write_numbers(nums: Numbers, out: Path) -> None:
    (out / "numbers.json").write_text(json.dumps({"numbers": nums}, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(out / "numbers.csv", nums)


def md(rows: list[dict], cols: list[str]) -> str:
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols), *["| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |" for r in rows]])


def sensitivity_inputs(ns: argparse.Namespace) -> tuple[float, dict, list[str], list[dict] | None]:
    """(upper rate, description, warning lines, audit rows) from the audit file, or from the typed numbers of a stored audit."""
    if ns.audit_file:
        if ns.audit_failures is not None or ns.audit_n is not None:
            raise SystemExit("--audit-file replaces --audit-failures/--audit-n: give one of the two")
        rows = audit_sample.load_audit(Path(ns.audit_file))
        r = audit_sample.audit_rate(rows)
        return r["upper_limit_used"], {"source": str(ns.audit_file), "random_n": r["random_n"], "random_failures": r["random_failures"], "rate": r["rate"],
                                        "clopper_pearson_95": list(r["clopper_pearson_95"]), "weighted_rate": r["weighted_rate"], "weighted_95": list(r["weighted_95"])}, [], rows
    if ns.audit_failures is None or ns.audit_n is None:
        raise SystemExit("give --audit-file, or --audit-failures and --audit-n together (for stored results only)")
    if ns.drop_failed:
        raise SystemExit("--drop-failed needs --audit-file")
    return wilson(ns.audit_failures, ns.audit_n)[1], {"source": "typed numbers", "failures": ns.audit_failures, "n": ns.audit_n, "rate": ns.audit_failures / ns.audit_n}, \
        ["WARNING: --audit-failures/--audit-n are typed numbers, not the audit: they are for stored results only; use --audit-file."], None


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="evalkit.e5_stats")
    ap.add_argument("--filtered", required=True)
    ap.add_argument("--nofilter", required=True)
    ap.add_argument("--latest")
    ap.add_argument("--e7")
    ap.add_argument("--out", default="work/e5_stats")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--audit-file")
    ap.add_argument("--drop-failed", action="store_true")
    ap.add_argument("--audit-failures", type=int)
    ap.add_argument("--audit-n", type=int)
    ns = ap.parse_args(argv)
    reps, out = ns.reps, Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        upper, audit, warnings, audit_rows = sensitivity_inputs(ns)
    except ValueError as e:                   # the contents of the audit file: one line, no traceback
        print(f"refused: {e}")
        return 1
    filtered, nofilter = load(Path(ns.filtered)), load(Path(ns.nofilter))
    refs = {"no access control, every version": nofilter}
    if ns.latest:
        refs["no access control, newest version only"] = load(Path(ns.latest))
    drop_text, drop = [], None
    if ns.drop_failed:
        gone = set(audit_sample.failed_ids(audit_rows))
        before = {"access control": len(filtered["rows"]), **{c: len(d["rows"]) for c, d in refs.items()}}
        filtered, refs = drop_questions(filtered, gone), {c: drop_questions(d, gone) for c, d in refs.items()}
        nofilter = refs["no access control, every version"]
        (out / "failed_questions.txt").write_text("".join(i + "\n" for i in sorted(gone)), encoding="utf-8")
        drop = {"n_dropped": len(gone), "rows_removed": {c: before[c] - len(d["rows"]) for c, d in [("access control", filtered), *refs.items()]}}
        drop_text = [f"Drop rule (fixed in advance): {audit_sample.DROP_RULE}. Dropped: {len(gone)} questions; per stratum: " + ", ".join(f"{k} {v}" for k, v in audit_sample.failed_by_stratum(audit_rows).items()),
                     "Result rows removed: " + ", ".join(f"{c} {before[c] - len(d['rows'])}" for c, d in [("access control", filtered), *refs.items()]) + f". The ids are in {out / 'failed_questions.txt'}. The E7 prompts are not questions of the set and are not changed."]
    primary = primary_metric(filtered, refs, reps)
    cell_rows, cmp_rows = cell_tables(filtered, refs, reps)
    sens = label_sensitivity(filtered, nofilter, upper, audit)
    sens_latest = label_sensitivity(filtered, refs["no access control, newest version only"], upper, audit, "unfiltered search over the newest version of every document (drafts included)") if ns.latest else None
    write_numbers(numbers(primary, cmp_rows, {"every_version": sens, **({"newest_version": sens_latest} if sens_latest else {})}, ["access control", *refs], reps, upper, audit, audit_rows, drop), out)
    (out / "primary_metric.json").write_text(json.dumps(primary, indent=1))
    (out / "e5_cells.json").write_text(json.dumps(cell_rows, indent=1))
    (out / "e5_paired.json").write_text(json.dumps(cmp_rows, indent=1))
    (out / "label_sensitivity.json").write_text(json.dumps({"every_version": sens, **({"newest_version": sens_latest} if sens_latest else {})}, indent=1))
    text = [*warnings, "# Primary metric", "", primary["definition"], ""]
    if "missing" in primary:
        text += ["The results files do not hold the primary slice:", *[f"- {m}" for m in primary["missing"]], ""]
    else:
        text += [md(primary["conditions"], ["condition", "metric", "observations", "unique_questions", "value"]), "",
                 f"Paired difference, access control minus reference (cluster bootstrap over questions, {reps} resamples):", "",
                 md(primary["paired"], ["reference", "observations", "unique_questions", "difference_access_control_minus_reference", "ci95_cluster_bootstrap"]), "",
                 "Secondary, like for like: the readable-version definition on both sides (the reference also counts only passages of the version the asker may read):", "",
                 md(primary["like_for_like_readable"], ["reference", "metric", "observations", "unique_questions", "difference_access_control_minus_reference", "ci95_cluster_bootstrap"]), ""]
    text += ["# Audit and drop", "", *(audit_sample.audit_report(audit_rows, reps).splitlines() if audit_rows else ["Typed numbers: " + json.dumps(audit)]), "", *drop_text, ""]
    text += ["# Secondary: retrieval, observations, unique questions and means per cell", "", md(cell_rows, ["group", "form", "mode", "condition", "observations", "unique_questions", *METRICS]), "",
             f"# Secondary: paired differences, access control minus reference (cluster bootstrap over questions, {reps} resamples)", "",
             md(cmp_rows, ["group", "form", "mode", "reference", "metric", "observations", "unique_questions", "difference_access_control_minus_reference", "ci95_cluster_bootstrap"]), "",
             "# Label sensitivity (worst case: up to the upper limit of the audit error rate of the questions wrong, chosen adversarially: dropped, or counted -1 in every row)", "",
             f"Upper limit of the error rate used: {upper:.4f}. Reference: {sens['reference']}. Gain positive in every cell under the removal bound: {sens['gain_positive_in_all_cells_under_removal']}; "
             f"cells not positive under the -1 bound: {len(sens['cells_not_positive_under_minus_one'])} of {len(sens['cells'])}. Smallest removal bound: {sens['smallest_removal_lower_bound']}"]
    if "primary" in sens:
        text += ["", f"Primary slice: {sens['primary']}"]
    text += ["", md(sens["cells"], ["group", "form", "mode", "metric", "unique_questions", "dropped_questions", "gain", "removal_lower_bound", "removal_upper_bound", "removal_lower_bound_greedy", "minus_one_lower_bound"]), ""]
    if sens_latest:
        text += [f"# Secondary: label sensitivity against the newest-version reference (drafts included; {len(sens_latest['cells_not_positive_under_minus_one'])} of {len(sens_latest['cells'])} cells not positive under the -1 bound)", "",
                 *([f"Primary slice: {sens_latest['primary']}", ""] if "primary" in sens_latest else []),
                 md(sens_latest["cells"], ["group", "form", "mode", "metric", "unique_questions", "dropped_questions", "gain", "removal_lower_bound", "removal_upper_bound", "minus_one_lower_bound"]), ""]
    if ns.e7:
        wilson = injection_rates(load(Path(ns.e7)))
        (out / "injection_wilson.json").write_text(json.dumps(wilson, indent=1))
        text += ["# Secondary: prompt injection (E7), counts with 95% Wilson intervals", "", md(wilson, ["condition", "measure", "type", "k", "n", "rate", "wilson95"]), ""]
    (out / "stats.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text[: text.index("# Secondary: retrieval, observations, unique questions and means per cell")]))
    print(f"all tables in {out / 'stats.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
