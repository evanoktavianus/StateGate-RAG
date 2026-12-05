"""Scores the records of the approximate-index arm (format: ANN_RECORDS.md), and checks its exact rows against the API's own rows.

    python -m evalkit.doccost.ann_score score --records x1.main.rows.jsonl x1.reference.rows.jsonl x1.nofilter.rows.jsonl ... \\
                                              --out-json ann_score.json --out-md ann_score.md [--bands 0.01,0.05,0.2] [--resamples 2000]
    python -m evalkit.doccost.ann_score check --records x1.main.rows.jsonl ... --quality x1=quality_x1.json.records.jsonl ... [--show 10]

`score` reads any number of records files (any part, any size) and writes one JSON with every number and a Markdown file with tables.
`check` compares, pair by pair and search kind by search kind, the rows of the main part's exact mode with the rows the API returned in
a run of the document test's client with `--keep-rows`; it prints the counts and the first differences and exits 1 on any difference.

What is computed, per size, per row (part / namespace / mode) and per search kind (semantic, hybrid)
-----------------------------------------------------------------------------------------------------
  target      the pair's target document among the first 5 and among the first 10 rows returned (any version of the document): share
              of the pairs, the pairs, the different questions, a 95% interval;
  exact share how many of the exact top 10 were returned, over min(10, exact rows): the mean over the pairs. Exact = the exact mode
              (E, RE, NE) of the same part, namespace, size and pair. A returned row counts when it is in the exact top 10 or, for
              semantic search, its score equals the exact 10th score (the rule of ann.compare; hybrid: no tie rule);
  results     rows returned: the mean, and the share of pairs with fewer than 10;
  against     the pair-by-pair difference of the target shares from the exact mode's, with an interval, and the pairs that change
  exact       (found by the exact mode and lost, lost by the exact mode and found);
  bands       all of the above again by how much of the collection the asker may read (the record's `visible_share`: the asker's
              visible passages over all passages of that size; cut points --bands). Rows of the part without access control have no
              asker band: they are reported over all their pairs only, their intervals resampling questions only;
  units       per unit statement of the semantic search, by the unit's own visible share (the bands of ann.SHARE_BINS): statements,
              those that used the index, rows returned and delivered, statements that came back short;
  lists       the length of the semantic list the hybrid search fuses (mean, share shorter than the hybrid depth), the rows the
              index handed on, and the plans that used the index;
  times       (supporting) the median of each pair's timed passes, with the document test's interval (stats.pair_summary).

Intervals: stats.py's bootstrap (2,000 resamples, seed 1, whole groups drawn with replacement), once resampling whole questions and
once whole askers; the wider one is reported and `margin_by` says which. The statistic resampled is the mean (a share is a mean of 0/1).

Only the standard library and evalkit.doccost.stats / records are used; nothing here needs a database."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

from . import records as records_mod, stats

K = 10
TOP = (5, 10)
KINDS = ("semantic", "hybrid")
EXACT_MODE = {"main": "E", "reference": "RE", "nofilter": "NE"}  # the exact mode of each part
UNFILTERED = ("nofilter",)  # parts with no access control: no asker band
PART_ORDER = ("main", "reference", "nofilter")
ASKER_CUTS = (0.01, 0.05, 0.20)
UNIT_BINS = [(0, 0.01), (0.01, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.5), (0.5, 1.0000001)]  # as ann.SHARE_BINS
TIES = {"semantic": True, "hybrid": False}  # as ann.py calls compare
QUALITY_CHANNEL = {"semantic": "vector", "hybrid": "hybrid"}  # the client's channel of each search kind
ALL = "all"


# ── reading ────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _lines(path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:  # a last line cut off by a stop
                continue
    return out


def read_records(paths) -> dict:
    """{"lines": {(part, size, namespace, pair, mode): line}, "headers": [...], "duplicates": n}. Part, size and namespace of a line
    are its own, or its file's header's. A (part, size, namespace, pair, mode) written twice keeps the last line."""
    lines, headers, duplicates = {}, [], 0
    for path in paths:
        head = {}
        for r in _lines(path):
            if r.get("kind") == "header":
                head = r
                headers.append({"file": str(path), **{k: r.get(k) for k in ("part", "size", "namespace", "pairs_file_sha256", "block", "k",
                                                                             "hybrid_depth", "repetitions", "modes", "settings_in_force")}})
            elif r.get("kind") == "pair_mode":
                for k in ("part", "size", "namespace"):
                    if r.get(k) is None:
                        r[k] = head.get(k)
                r.setdefault("hybrid_depth", head.get("hybrid_depth") or 50)
                key = (r["part"], str(r["size"]), r["namespace"], r["pair"], r["mode"])
                duplicates += key in lines
                lines[key] = r
    return {"lines": lines, "headers": headers, "duplicates": duplicates}


def rows_of(line: dict, kind: str) -> list:
    """The top 10 of a line and search kind as returned: [[document, version, passage, score], ...], best first."""
    return list((line.get(kind) or {}).get("top10") or [])


def ident(row) -> tuple:
    """A row's passage: (document, version, passage)."""
    return (str(row[0]), int(row[1]), int(row[2]))


# ── per-pair measures ──────────────────────────────────────────────────────────────────────────────────────────────────────

def target_found(rows: list, target, top: int) -> bool:
    """Whether any of the first `top` rows is of the target document (any version)."""
    return any(r[0] == target for r in rows[:top])


def target_found_collapsed(rows: list, target, top: int) -> bool:
    """Whether the target document is among the first `top` DOCUMENTS of the rows, each document counted once (its versions collapsed to its best row)."""
    seen = []
    for r in rows:
        if r[0] not in seen:
            seen.append(r[0])
        if len(seen) >= top:
            break
    return target in seen[:top]


def identical_versions(rows: list, k: int = K) -> bool:
    """Whether the first `k` rows hold two rows of one document, of different versions, with the same score (an identical vector)."""
    by = {}
    for r in rows[:k]:
        by.setdefault((r[0], r[3]), set()).add(r[1])
    return any(len(v) > 1 for v in by.values())


def exact_share(exact: list, got: list, ties: bool = True, k: int = K) -> dict:
    """How many of the exact top `k` the other list holds, as ann.compare: with `ties`, a row whose score equals the exact k-th score
    also counts. recall = correct / min(k, exact rows)."""
    exact, got = exact[:k], got[:k]
    want = {ident(r) for r in exact}
    kth = exact[-1][3] if len(exact) >= k else None
    correct = sum(1 for r in got if ident(r) in want or (ties and kth is not None and r[3] == kth))
    correct = min(correct, len(exact))
    return {"exact_returned": len(exact), "returned": len(got), "correct": correct, "recall": (correct / min(k, len(exact))) if exact else None}


def band_of(share, cuts=ASKER_CUTS) -> str | None:
    if share is None:
        return None
    labels = band_labels(cuts)
    for cut, label in zip(cuts, labels):
        if share < cut:
            return label
    return labels[-1]


def _pct(x: float) -> str:
    return f"{100 * x:g}%"


def band_labels(cuts=ASKER_CUTS) -> list[str]:
    cuts = list(cuts)
    return [f"under {_pct(cuts[0])}"] + [f"{_pct(a)} to {_pct(b)}" for a, b in zip(cuts, cuts[1:])] + [f"over {_pct(cuts[-1])}"]


# ── statistics ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _mean(xs):
    return sum(xs) / len(xs)


def interval(values: list[float], questions: list, askers: list | None, resamples: int = stats.BOOTSTRAP) -> dict:
    """The mean of `values` (one per pair) with 95% bootstrap intervals from stats.py's resampling of whole groups: whole questions and,
    with `askers`, whole askers; the wider is `ci95`, `margin_by` its way."""
    if not values:
        return {"n": 0, "mean": None, "ci95": None}
    ways = {"questions": questions}
    if askers is not None and all(a is not None for a in askers):
        ways["askers"] = askers
    cis = {}
    for way, groups in ways.items():
        draws = stats._asker_bootstrap(values, groups, _mean, resamples)
        cis[way] = [draws[int(0.025 * resamples)], draws[int(0.975 * resamples) - 1]]
    widest = max(cis, key=lambda w: cis[w][1] - cis[w][0])
    return {"n": len(values), "mean": _mean(values), "ci95": cis[widest], "margin_by": widest, "ci95_by": cis}


def measures(pairs: list[dict], use_askers: bool, resamples: int) -> dict:
    """The numbers of one cell (one size, row, search kind and band) from its pairs' values (see `pair_values`)."""
    qs = [p["question"] for p in pairs]
    askers = [p["asker"] for p in pairs] if use_askers else None
    out = {"pairs": len(pairs), "questions": len(set(qs)), "askers": len({p["asker"] for p in pairs}) if use_askers else None}
    if not pairs:
        return out
    with_target = [i for i, p in enumerate(pairs) if p["target"] is not None]
    for top in TOP:
        vals = [float(pairs[i][f"top{top}"]) for i in with_target]
        s = interval(vals, [qs[i] for i in with_target], [askers[i] for i in with_target] if askers else None, resamples)
        out[f"target_top{top}"] = {"share": s["mean"], "found": int(sum(vals)), "pairs": len(vals), "questions": len({qs[i] for i in with_target}),
                                   **{k: s.get(k) for k in ("ci95", "margin_by", "ci95_by")}}
    for top in TOP:
        vals = [float(pairs[i][f"top{top}_collapsed"]) for i in with_target]
        s = interval(vals, [qs[i] for i in with_target], [askers[i] for i in with_target] if askers else None, resamples)
        out[f"target_top{top}_versions_collapsed"] = {"share": s["mean"], "found": int(sum(vals)), "pairs": len(vals), **{k: s.get(k) for k in ("ci95", "margin_by", "ci95_by")}}
    out["pairs_with_identical_versions_in_top10"] = sum(bool(p.get("identical_versions")) for p in pairs)
    out["pairs_without_target"] = len(pairs) - len(with_target)
    have = [i for i, p in enumerate(pairs) if p.get("recall") is not None]
    if have:
        s = interval([pairs[i]["recall"] for i in have], [qs[i] for i in have], [askers[i] for i in have] if askers else None, resamples)
        out["exact_share"] = {"mean": s["mean"], "pairs": len(have), "questions": len({qs[i] for i in have}),
                              **{k: s.get(k) for k in ("ci95", "margin_by", "ci95_by")},
                              "correct": sum(pairs[i]["correct"] for i in have), "of": sum(min(K, pairs[i]["exact_returned"]) for i in have),
                              "pairs_all_returned": sum(pairs[i]["recall"] >= 1 for i in have),
                              "pairs_differing_from_recorded": sum(1 for i in have if pairs[i].get("recorded_correct") not in (None, pairs[i]["correct"]))}
    n = [p["returned"] for p in pairs]
    out["results"] = {"mean": _mean(n), "min": min(n), "pairs_fewer_than_10": sum(x < K for x in n), "share_fewer_than_10": sum(x < K for x in n) / len(n)}
    paired = [i for i in with_target if pairs[i].get("exact_top5") is not None]
    if paired and not pairs[0]["is_exact"]:
        out["against_exact"] = {}
        for top in TOP:
            mine = [pairs[i][f"top{top}"] for i in paired]
            theirs = [pairs[i][f"exact_top{top}"] for i in paired]
            d = interval([float(a) - float(b) for a, b in zip(mine, theirs)], [qs[i] for i in paired], [askers[i] for i in paired] if askers else None, resamples)
            out["against_exact"][f"target_top{top}"] = {
                "difference": d["mean"], **{k: d.get(k) for k in ("ci95", "margin_by", "ci95_by")}, "pairs": len(paired),
                "questions": len({qs[i] for i in paired}), "share": _mean([float(a) for a in mine]), "exact_share_of_same_pairs": _mean([float(b) for b in theirs]),
                "found_to_lost": sum(1 for a, b in zip(mine, theirs) if b and not a), "lost_to_found": sum(1 for a, b in zip(mine, theirs) if a and not b),
                "found_by_both": sum(1 for a, b in zip(mine, theirs) if a and b), "found_by_neither": sum(1 for a, b in zip(mine, theirs) if not a and not b)}
    return out


def unit_bands(units: list[dict], bins=UNIT_BINS) -> list[dict]:
    """Unit statements of the semantic search by the unit's own visible share (visible passages in the unit / the unit's passages);
    units with no visible passage are left out. Where a unit entry holds `recall` (its own exact top 10 returned), its mean is given."""
    out = []
    for lo, hi in bins:
        xs = [u for u in units if u.get("unit_passages") and u.get("visible_passages") and lo <= u["visible_passages"] / u["unit_passages"] < hi]
        row = {"share_from": lo, "share_to": min(hi, 1.0), "unit_statements": len(xs), "index_used": sum(bool(u.get("index_used")) for u in xs)}
        for depth in (10, 50):
            got = [u[f"rows{depth}"] for u in xs if u.get(f"rows{depth}") is not None]
            handed = [u[f"delivered{depth}"] for u in xs if u.get(f"delivered{depth}") is not None]
            row[f"rows{depth}_mean"] = _mean(got) if got else None
            row[f"short{depth}"] = sum(bool(u.get(f"short{depth}")) for u in xs)
            row[f"delivered{depth}_mean"] = _mean(handed) if handed else None
        rec = [u["recall"] for u in xs if u.get("recall") is not None]
        if rec:
            row["unit_recall_mean"] = _mean(rec)
        out.append(row)
    return out


def lists(lines: list[dict]) -> dict:
    """Of one row's lines: the length of the semantic list the hybrid search fuses, the rows the index handed on, the plans."""
    out = {"pairs": len(lines)}
    depth = max((x.get("hybrid_depth") or 50) for x in lines) if lines else 50
    n = []
    for x in lines:
        sem = x.get("semantic") or {}
        if sem.get("length50") is not None or sem.get("rows50") is not None:
            n.append(sem["length50"] if sem.get("length50") is not None else len(sem["rows50"]))
    if n:
        out["semantic_list"] = {"depth": depth, "pairs": len(n), "mean": _mean(n), "min": min(n), "pairs_shorter": sum(v < depth for v in n),
                                "share_shorter": sum(v < depth for v in n) / len(n)}
    for d in (10, 50):
        per_pair, per_unit = [], []
        for x in lines:
            got = [u[f"delivered{d}"] for u in (x.get("semantic") or {}).get("per_unit") or [] if u.get(f"delivered{d}") is not None]
            if got:
                per_pair.append(sum(got))
                per_unit += got
        if per_unit:
            out[f"delivered{d}"] = {"pairs": len(per_pair), "mean_per_pair": _mean(per_pair), "unit_statements": len(per_unit),
                                    "mean_per_unit_statement": _mean(per_unit), "max_per_unit_statement": max(per_unit)}
    plans = [x["plan"] for x in lines if x.get("plan")]
    if plans:
        units, used = sum(p.get("units") or 0 for p in plans), sum(p.get("units_index_used") or 0 for p in plans)
        out["plans"] = {"pairs": len(plans), "unit_plans": units, "unit_plans_with_index": used,
                        "pairs_with_index_in_every_unit": sum(1 for p in plans if p.get("units") and p.get("units_index_used") == p.get("units")),
                        "pairs_with_no_index": sum(1 for p in plans if not p.get("units_index_used")),
                        "max_scan_tuples_reached_inferred": sum(p.get("max_scan_tuples_reached_inferred") or 0 for p in plans),
                        "shapes": sorted({s for p in plans for s in p.get("shapes") or []})[:8]}
    return out


def times(lines: list[dict], kind: str, use_askers: bool, resamples: int) -> dict | None:
    """The median over pairs of each pair's timed passes (milliseconds), with the document test's interval (stats.pair_summary)."""
    values, pair_of, asker_of, question_of = [], [], [], []
    for x in lines:
        for v in (x.get("times_ms") or {}).get(kind) or []:
            values.append(float(v))
            pair_of.append(x["pair"])
            asker_of.append(x["asker"] if use_askers and x.get("asker") is not None else x["question"])
            question_of.append(x["question"])
    if not values:
        return None
    s = stats.pair_summary(values, pair_of, asker_of, question_of=question_of, resamples=resamples)
    return {k: s[k] for k in ("median", "median_ci95", "margin_by", "ci95_by", "p95", "p95_over", "min", "max", "pairs", "askers", "questions", "requests", "unit")}


# ── scoring ────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def pair_values(line: dict, exact: dict | None, kind: str, is_exact: bool) -> dict:
    """One pair's values for one row and search kind; `exact` is the exact mode's line of the same part, namespace, size and pair."""
    got = rows_of(line, kind)
    v = {"pair": line["pair"], "question": line["question"], "asker": line.get("asker"), "target": line.get("target"), "is_exact": is_exact,
         "returned": len(got), "recall": None, "exact_top5": None, "exact_top10": None}
    for top in TOP:
        v[f"top{top}"] = target_found(got, line.get("target"), top)
        v[f"top{top}_collapsed"] = target_found_collapsed(got, line.get("target"), top)
    v["identical_versions"] = identical_versions(got)
    if exact is not None:
        ex = rows_of(exact, kind)
        c = exact_share(ex, got, TIES[kind])
        v.update(recall=c["recall"], correct=c["correct"], exact_returned=c["exact_returned"],
                 recorded_correct=((line.get("exact_share") or {}).get(kind) or {}).get("correct"))
        for top in TOP:
            v[f"exact_top{top}"] = target_found(ex, line.get("target"), top)
            v[f"exact_top{top}_collapsed"] = target_found_collapsed(ex, line.get("target"), top)
    return v


def _size_key(size: str) -> tuple:
    """Sizes in the order x1, x3, x10 (by the number after the x), others after them by name."""
    digits = "".join(ch for ch in str(size) if ch.isdigit())
    return (0, int(digits), str(size)) if digits else (1, 0, str(size))


def score(paths, cuts=ASKER_CUTS, resamples: int = stats.BOOTSTRAP, exclude=()) -> dict:
    data = read_records(paths)
    left_out = sorted({k for k, x in data["lines"].items() if x.get("question") in set(exclude)})
    lines = {k: x for k, x in data["lines"].items() if x.get("question") not in set(exclude)}
    labels = band_labels(cuts)
    shares = {}  # (size, question, asker) -> visible share, from any line that has one
    for (part, size, ns, pair, mode), x in lines.items():
        if x.get("visible_share") is not None and part not in UNFILTERED:
            shares.setdefault((size, x["question"], x.get("asker")), x["visible_share"])
    groups: dict = {}
    for key, x in lines.items():
        part, size, ns, pair, mode = key
        groups.setdefault((size, part, ns, mode), []).append(x)
    order = sorted(groups, key=lambda g: (_size_key(g[0]), PART_ORDER.index(g[1]) if g[1] in PART_ORDER else len(PART_ORDER), str(g[2])))
    out = {"what": __doc__.split("\n\n")[0], "inputs": data["headers"], "duplicate_lines": data["duplicates"], "problems": [],
           "settings": {"k": K, "top": list(TOP), "asker_band_cuts": list(cuts), "asker_bands": labels, "unit_bins": [[a, min(b, 1.0)] for a, b in UNIT_BINS],
                        "tie_at_the_10th_exact_score_counts": TIES, "exact_mode_of_part": EXACT_MODE, "parts_without_asker_band": list(UNFILTERED),
                        "bootstrap": {"resamples": resamples, "seed": stats.SEED, "resampled": "whole questions and whole askers; the wider interval is reported",
                                      "statistic": "mean over pairs"}},
           "excluded_questions": sorted(exclude), "excluded_lines": len(left_out),
           "sizes": {}, "supporting": {"times_ms": {}}}
    for size, part, ns, mode in order:
        mine = sorted(groups[(size, part, ns, mode)], key=lambda x: x["pair"])
        exact_mode = EXACT_MODE.get(part, "E")
        is_exact = mode == exact_mode
        filtered = part not in UNFILTERED
        label = f"{part}/{ns}/{mode}"
        row = {"part": part, "namespace": ns, "mode": mode, "setting": mine[0].get("setting"), "exact_mode": exact_mode, "is_exact": is_exact,
               "pairs": len(mine), "kinds": {}}
        partners, used = {}, []
        for x in mine:
            e = lines.get((part, size, ns, x["pair"], exact_mode))
            if e is None:
                out["problems"].append({"size": size, "row": label, "pair": x["pair"], "what": "no exact line for this pair: left out of the comparisons with exact"})
            elif (e["question"], e.get("asker"), e.get("target")) != (x["question"], x.get("asker"), x.get("target")):
                out["problems"].append({"size": size, "row": label, "pair": x["pair"], "what": "the exact line of this pair index is another question, asker or target: pair left out"})
                continue
            partners[x["pair"]] = e
            used.append(x)
        band = {}
        for x in used:
            share = x.get("visible_share") if x.get("visible_share") is not None else shares.get((size, x["question"], x.get("asker")))
            band[x["pair"]] = band_of(share, cuts) if filtered else None
        if filtered and any(b is None for b in band.values()):
            out["problems"].append({"size": size, "row": label, "what": f"{sum(b is None for b in band.values())} pairs have no visible share: in no asker band"})
        for kind in KINDS:
            if not any(kind in x for x in used):
                continue
            vals = [pair_values(x, partners[x["pair"]], kind, is_exact) for x in used if kind in x]
            cells = {ALL: measures(vals, filtered, resamples)}
            if filtered:
                for b in labels:
                    cells[b] = measures([v for v in vals if band[v["pair"]] == b], True, resamples)
            row["kinds"][kind] = {"bands": cells}
            t = times(used, kind, filtered, resamples)
            if t:
                out["supporting"]["times_ms"].setdefault(size, {}).setdefault(label, {})[kind] = t
        units = [u for x in used for u in (x.get("semantic") or {}).get("per_unit") or []]
        if units:
            row["unit_bands"] = unit_bands(units)
        row["lists"] = lists(used)
        out["sizes"].setdefault(size, {"rows": {}})["rows"][label] = row
    return out


# ── the Markdown tables ────────────────────────────────────────────────────────────────────────────────────────────────────

def _f(x, digits: int = 3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def _ci(ci, digits: int = 3) -> str:
    return "" if not ci else f" [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def _table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def _cell_row(c: dict) -> list:
    t5, t10, es, rs = c.get("target_top5") or {}, c.get("target_top10") or {}, c.get("exact_share") or {}, c.get("results") or {}
    return [c["pairs"], c["questions"], _f(t5.get("share")) + _ci(t5.get("ci95")), _f(t10.get("share")) + _ci(t10.get("ci95")),
            _f(es.get("mean")) + _ci(es.get("ci95")), _f(rs.get("mean"), 2), _f(rs.get("share_fewer_than_10"))]


def _against(c: dict, top: int) -> list:
    a = (c.get("against_exact") or {}).get(f"target_top{top}")
    if not a:
        return ["–", "–", "–"]
    return [f"{a['difference']:+.3f}" + _ci(a.get("ci95")), a["found_to_lost"], a["lost_to_found"]]


def markdown(res: dict) -> str:
    s = res["settings"]
    md = ["# Approximate-index arm: scores", "",
          f"Intervals: 95%, bootstrap of {s['bootstrap']['resamples']} resamples, seed {s['bootstrap']['seed']}, whole questions and whole askers resampled, "
          "the wider interval shown. Target = the pair's target document (any version) among the rows returned. Exact share = share of "
          "the exact top 10 returned (exact = the exact mode of the same part and pair; semantic: a row with the exact 10th score counts).", ""]
    md += [f"Pairs: excluded questions {', '.join(res.get('excluded_questions') or []) or 'none'} ({res.get('excluded_lines', 0)} lines left out).", ""]
    head = ["row", "search", "pairs", "questions", "target in top 5", "target in top 10", "exact top 10 returned", "rows returned (mean)", "share with fewer than 10"]
    for size, block in res["sizes"].items():
        rows = block["rows"]
        md += [f"## Size {size}", "", "### All pairs", ""]
        md += _table(head, [[label, kind] + _cell_row(k["bands"][ALL]) for label, r in rows.items() for kind, k in r["kinds"].items()])
        md += ["### Versions of one document with an identical vector; target among the first k documents (each document counted once: its passages and versions collapsed to its best row)", ""]
        md += _table(["row", "search", "pairs", "pairs whose top 10 holds identical-vector versions of one document", "target among the first 5 documents", "target among the first 10 documents"],
                     [[label, kind, k["bands"][ALL].get("pairs"), k["bands"][ALL].get("pairs_with_identical_versions_in_top10"),
                       _f((k["bands"][ALL].get("target_top5_versions_collapsed") or {}).get("share")) + " " + _ci((k["bands"][ALL].get("target_top5_versions_collapsed") or {}).get("ci95")),
                       _f((k["bands"][ALL].get("target_top10_versions_collapsed") or {}).get("share")) + " " + _ci((k["bands"][ALL].get("target_top10_versions_collapsed") or {}).get("ci95"))]
                      for label, r in rows.items() for kind, k in r["kinds"].items()])
        md += ["### Against the exact mode, same pairs", ""]
        md += _table(["row", "search", "pairs", "top 5: difference", "found → lost", "lost → found", "top 10: difference", "found → lost", "lost → found"],
                     [[label, kind, (k["bands"][ALL].get("against_exact") or {}).get("target_top5", {}).get("pairs", "–")] + _against(k["bands"][ALL], 5) + _against(k["bands"][ALL], 10)
                      for label, r in rows.items() if not r["is_exact"] for kind, k in r["kinds"].items()])
        md += ["### By how much of the collection the asker may read", "",
               "Asker's visible passages as a share of all passages of this size. Rows without access control have no asker band.", ""]
        md += _table(["row", "search", "band"] + head[2:] + ["top 5 against exact", "f→l", "l→f", "top 10 against exact", "f→l", "l→f"],
                     [[label, kind, b] + _cell_row(c) + _against(c, 5) + _against(c, 10)
                      for label, r in rows.items() for kind, k in r["kinds"].items() for b, c in k["bands"].items() if b != ALL and c["pairs"]])
        unit_rows = [[label, f"{_pct(u['share_from'])} to {_pct(u['share_to'])}", u["unit_statements"], u["index_used"], _f(u["rows10_mean"], 2), u["short10"],
                      _f(u["delivered10_mean"], 1), _f(u["rows50_mean"], 2), u["short50"], _f(u["delivered50_mean"], 1), _f(u.get("unit_recall_mean"))]
                     for label, r in rows.items() for u in r.get("unit_bands", []) if u["unit_statements"]]
        if unit_rows:
            md += ["### Unit statements of the semantic search, by the unit's own visible share", ""]
            md += _table(["row", "unit visible share", "unit statements", "used the index", "rows at limit 10 (mean)", "short at 10", "handed on by the index at 10 (mean)",
                          "rows at limit 50 (mean)", "short at 50", "handed on by the index at 50 (mean)", "unit's exact top 10 returned"], unit_rows)
        md += ["### The semantic list the hybrid search fuses, rows handed on by the index, plans", ""]
        lrows = []
        for label, r in rows.items():
            li = r["lists"]
            sl, d10, d50, pl = li.get("semantic_list") or {}, li.get("delivered10") or {}, li.get("delivered50") or {}, li.get("plans") or {}
            lrows.append([label, json.dumps(r.get("setting")) if r.get("setting") else "–", li["pairs"], _f(sl.get("mean"), 2), _f(sl.get("share_shorter")),
                          _f(d10.get("mean_per_pair"), 1), _f(d50.get("mean_per_pair"), 1),
                          f"{pl['unit_plans_with_index']} of {pl['unit_plans']}" if pl else "–", pl.get("pairs_with_index_in_every_unit", "–")])
        md += _table(["row", "setting", "pairs", "semantic list length (mean)", "share shorter than the hybrid depth", "handed on at limit 10, per pair (mean)",
                      "handed on at limit 50, per pair (mean)", "unit plans with the index", "pairs with the index in every unit"], lrows)
    md += ["## Supporting: times", "", "Median over pairs of each pair's timed passes, milliseconds; times are of the machine and run that made the records.", ""]
    md += _table(["size", "row", "search", "pairs", "median ms", "95% interval", "interval by", "p95 of requests ms"],
                 [[size, label, kind, t["pairs"], _f(t["median"], 2), _ci(t["median_ci95"], 2).strip(), t["margin_by"], _f(t["p95"], 2)]
                  for size, by in res["supporting"]["times_ms"].items() for label, kinds in by.items() for kind, t in kinds.items()])
    if res["problems"]:
        md += ["## Problems in the records", ""] + [f"- {json.dumps(p)}" for p in res["problems"][:50]] + [""]
    return "\n".join(md)


# ── the check against the API's rows ───────────────────────────────────────────────────────────────────────────────────────

def read_quality(path, size: str | None = None, rows_field: str = "rows", reference_field: str = "reference_rows", channels: dict = QUALITY_CHANNEL) -> dict:
    """The ranked rows a run of the document test's client kept (`--keep-rows`): from its records file (`*.records.jsonl`: "row" and
    "rep" lines, read with records.load) or from its result JSON (`per_pair`, each with `channels`). Returns {"size", "limit",
    "pairs": {(question, asker): {kind: {"normal": [rows per pass], "reference": [rows per pass]}}}}; a pass whose request failed has None."""
    p = Path(path)
    with open(p, encoding="utf-8") as f:
        first = f.readline().strip()
    whole = None
    try:
        one = json.loads(first)
        jsonl = isinstance(one, dict) and "kind" in one
    except ValueError:
        jsonl = False
    if jsonl:
        loaded = records_mod.load(p)
        header, per_pair = loaded["header"], loaded["rows"]
    else:
        whole = json.loads(p.read_text(encoding="utf-8"))
        header, per_pair = whole, whole["per_pair"]
    settings = header.get("settings") or {}
    out = {"file": str(p), "size": str(size if size is not None else header.get("size")), "limit": settings.get("limit"), "pairs": {}}
    for r in per_pair:
        entry = {}
        for kind, ch in channels.items():
            reps = (r.get("channels") or {}).get(ch) or []
            if any(rows_field in rec for rec in reps):
                entry[kind] = {"normal": [rec.get(rows_field) for rec in reps if rows_field in rec],
                               "reference": [rec.get(reference_field) for rec in reps if reference_field in rec]}
        if entry:
            out["pairs"][(r["question"], r["asker"])] = entry
    return out


def first_difference(mine: list, api: list) -> dict | None:
    """The first rank at which two lists differ in (document, version, passage), or in length; None when they are the same."""
    a, b = [ident(r) for r in mine], [ident(r) for r in api]
    if a == b:
        return None
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return {"rank": i + 1, "records": list(x), "api": list(y), "same_rows_other_order": sorted(a) == sorted(b)}
    return {"rank": min(len(a), len(b)) + 1, "records": f"{len(a)} rows", "api": f"{len(b)} rows", "same_rows_other_order": False}


def check(paths, quality: list[dict], part: str = "main", mode: str | None = None, side: str = "normal", show: int = 10) -> dict:
    """Row for row (document, version, passage, order): the exact mode's top 10 of `part` against the API's rows of the same size,
    question, asker and search kind, in every pass that kept rows. When the client asked for fewer than 10 rows (its `limit`), the
    first `limit` rows are compared. A pair and kind count as equal when every pass equals."""
    mode = mode or EXACT_MODE.get(part, "E")
    lines = read_records(paths)["lines"]
    out = {"part": part, "mode": mode, "side": side, "compared": 0, "equal": 0, "different": 0, "not_in_quality_pass": 0, "not_in_records": 0,
           "failed_requests": 0, "by_size_and_kind": {}, "differences": []}
    seen = set()
    by_size = {q["size"]: q for q in quality}
    for (p, size, ns, pair, m), x in sorted(lines.items(), key=lambda kv: (kv[0][1], kv[0][3])):
        if p != part or m != mode:
            continue
        q = by_size.get(size)
        if q is None:
            continue
        got = q["pairs"].get((x["question"], x.get("asker")))
        for kind in KINDS:
            if kind not in x:
                continue
            passes = (got or {}).get(kind, {}).get(side) or []
            if not passes:
                out["not_in_quality_pass"] += 1
                continue
            seen.add((size, x["question"], x.get("asker"), kind))
            cell = out["by_size_and_kind"].setdefault(f"{size} {kind}", {"compared": 0, "equal": 0, "different": 0})
            mine = rows_of(x, kind)
            if q.get("limit") and q["limit"] < K:
                mine = mine[:q["limit"]]
            diff = None
            for n, api in enumerate(passes):
                if api is None:
                    out["failed_requests"] += 1
                    diff = diff or {"pass": n, "rank": None, "records": f"{len(mine)} rows", "api": "the request failed", "same_rows_other_order": False}
                    continue
                d = first_difference(mine, api[:K])
                if d and diff is None:
                    diff = {"pass": n, **d}
            out["compared"] += 1
            cell["compared"] += 1
            out["equal" if diff is None else "different"] += 1
            cell["equal" if diff is None else "different"] += 1
            if diff is not None:
                out["differences"].append({"size": size, "pair": pair, "question": x["question"], "asker": x.get("asker"), "kind": kind, **diff})
    for q in quality:
        out["not_in_records"] += sum(1 for (question, asker), e in q["pairs"].items() for kind in e if e[kind].get(side) and (q["size"], question, asker, kind) not in seen)
    out["first_differences"] = out["differences"][:show]
    out["ok"] = out["different"] == 0 and out["compared"] > 0
    return out


# ── command line ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def _write(text: str, path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)
    print(f"wrote {p}", file=sys.stderr)


def _quality_arg(arg: str, rows_field: str, reference_field: str, channels: dict) -> dict:
    size, sep, path = arg.partition("=")
    if sep and not Path(arg).exists():
        return read_quality(path, size, rows_field, reference_field, channels)
    return read_quality(arg, None, rows_field, reference_field, channels)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evalkit.doccost.ann_score", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="every number as JSON and the tables as Markdown")
    s.add_argument("--records", nargs="+", required=True, help="records files of any part and size (<out>.rows.jsonl)")
    s.add_argument("--bands", default=",".join(str(c) for c in ASKER_CUTS), help="cut points of the asker bands, as shares of all passages")
    s.add_argument("--resamples", type=int, default=stats.BOOTSTRAP)
    s.add_argument("--exclude-questions", default="", help="question ids left out of every table, comma separated (e.g. v0427)")
    s.add_argument("--out-json", required=True)
    s.add_argument("--out-md", required=True)
    c = sub.add_parser("check", help="the exact rows of the records against the API's rows of a --keep-rows run; exit 1 on any difference")
    c.add_argument("--records", nargs="+", required=True)
    c.add_argument("--quality", nargs="+", required=True, help="SIZE=FILE or FILE (size from its header): records file or result JSON of a --keep-rows run")
    c.add_argument("--part", default="main")
    c.add_argument("--mode", help="default: the part's exact mode")
    c.add_argument("--side", choices=("normal", "reference"), default="normal", help="the API's rows compared: the normal server's or the reference server's")
    c.add_argument("--rows-field", default="rows", help="the field of a request record holding the normal server's ranked rows")
    c.add_argument("--reference-field", default="reference_rows")
    c.add_argument("--semantic-channel", default=QUALITY_CHANNEL["semantic"])
    c.add_argument("--hybrid-channel", default=QUALITY_CHANNEL["hybrid"])
    c.add_argument("--show", type=int, default=10, help="differences printed")
    c.add_argument("--out-json", help="the whole check, every difference, as JSON")
    a = ap.parse_args(argv)
    if a.cmd == "score":
        cuts = tuple(sorted(float(x) for x in a.bands.split(",") if x))
        res = score(a.records, cuts, a.resamples, tuple(x for x in a.exclude_questions.split(",") if x))
        _write(json.dumps(res, indent=1, default=str) + "\n", a.out_json)
        _write(markdown(res), a.out_md)
        return 0
    channels = {"semantic": a.semantic_channel, "hybrid": a.hybrid_channel}
    res = check(a.records, [_quality_arg(q, a.rows_field, a.reference_field, channels) for q in a.quality], a.part, a.mode, a.side, a.show)
    if a.out_json:
        _write(json.dumps(res, indent=1, default=str) + "\n", a.out_json)
    print(f"compared {res['compared']} (pair, search kind): equal {res['equal']}, different {res['different']}; "
          f"not in the quality pass {res['not_in_quality_pass']}, in the quality pass only {res['not_in_records']}, failed requests {res['failed_requests']}")
    for k, v in res["by_size_and_kind"].items():
        print(f"  {k}: equal {v['equal']} of {v['compared']}")
    for d in res["first_differences"]:
        print("  DIFFERENT " + json.dumps(d))
    if not res["compared"]:
        print("  nothing was compared: no pair of the records is in the quality pass (size, question, asker)")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
