"""Scores of the runs with the HNSW index, measured through the API (`http-run --keep-rows --record-vector-plans`, normal side only),
against the exact rows of the same pairs: the access-control rows of the quality pass of the same size (result JSON of an
`http-run --keep-rows`, the collection without an index).

    python -m evalkit.doccost.hnsw_score --exact x1=quality_x1_allowed.json ... --runs x1:none=doc_x1hnsw0.json x1:40=doc_x1hnsw40.json ...
                                         --out-json hnsw_score.json --out-md hnsw_score.md [--resamples 2000]

Per size, setting (ef_search, or "none" for the run without the index) and search kind (vector, hybrid):
  target      the pair's target document among the first 5 and 10 rows (any version), share of the pairs with a 95% interval
              (pairs resampled);
  exact share of the exact top 10 that the run returned: rows of the exact top 10 found among the run's rows, over min(10, exact rows),
              the mean over the pairs (vector: a row also counts when its score equals the exact 10th score);
  results     rows returned: the mean, and the pairs with fewer than 10;
  index       pairs whose statements' plans (for these values / generic) scanned the index at least once (from the run's record);
  rows check  pairs whose rows equal the exact rows; of the pairs whose plans never scanned the index, those whose rows differ (must be
              0);
  time        the whole request's median with its interval (from the run's summary), and the pair-by-pair ratio against the run without
              the index of the same size.
Only the standard library is used; nothing here needs a database."""
from __future__ import annotations

import argparse
import json
import random
import statistics as S
from pathlib import Path

KINDS = ("vector", "hybrid")
K = 10


def _pairs(run: dict) -> dict:
    return {(r["question"], r["asker"]): r for r in run["per_pair"]}


def _rows(row: dict, ch: str):
    reps = [x for x in row["channels"].get(ch, []) if "rows" in x]
    return reps[0]["rows"] if reps else None


def _key(r):
    return (r[0], r[1], r[2])


def _ci(values: list, rnd, resamples: int):
    if len(values) < 2:
        return [None, None]
    ms = sorted(sum(rnd.choice(values) for _ in values) / len(values) for _ in range(resamples))
    return [ms[int(0.025 * resamples)], ms[int(0.975 * resamples) - 1]]


def score(exact: dict, runs: dict, resamples: int = 2000) -> dict:
    """exact: {size: quality result JSON}; runs: {(size, setting): run result JSON}."""
    rnd = random.Random(1)
    out = {"rule": "exact rows: the quality pass's access-control rows of the same pair and search kind (collection without an index)",
           "cells": []}
    for (size, setting), run in sorted(runs.items(), key=lambda kv: (kv[0][0], -1 if kv[0][1] == "none" else int(kv[0][1]))):
        ex = _pairs(exact[size])
        base = runs.get((size, "none"))
        for ch in KINDS:
            t5, t10, share, nrows, short, used, equal, unused_differ, ratios = [], [], [], [], 0, 0, 0, 0, []
            for key, row in _pairs(run).items():
                got, want = _rows(row, ch), _rows(ex[key], ch) if key in ex else None
                if got is None or want is None:
                    continue
                target = row["target"]
                t5.append(float(any(r[0] == target for r in got[:5])))
                t10.append(float(any(r[0] == target for r in got[:10])))
                top = want[:K]
                cut = top[-1][3] if top else None
                found = {_key(r) for r in got[:K]}
                hit = sum(1 for r in top if _key(r) in found)
                if ch == "vector" and cut is not None:  # a returned row tied with the exact 10th score counts as one of the exact top 10
                    extra = sum(1 for r in got[:K] if _key(r) not in {_key(x) for x in top} and r[3] == cut)
                    hit = min(len(top), hit + extra)
                share.append(hit / max(1, min(K, len(top))))
                nrows.append(len(got))
                short += len(got) < K
                plans = (row.get("vector_plans") or {}).get(ch) or {}
                with_index = (plans.get("custom_with_index") or 0) + (plans.get("generic_with_index") or 0) > 0
                used += with_index
                same = [_key(r) for r in got] == [_key(r) for r in want]
                equal += same
                unused_differ += (not with_index and not same)
                if base is not None and setting != "none":
                    b = _pairs(base).get(key)
                    if b is not None:
                        mb = [x["e_request"] for x in b["channels"].get(ch, []) if "e_request" in x]
                        mr = [x["e_request"] for x in row["channels"].get(ch, []) if "e_request" in x]
                        if mb and mr:
                            ratios.append(S.median(mr) / S.median(mb))
            if not t10:
                continue
            m = run["summary"].get(ch, {}).get("e_request", {})
            cell = {"size": size, "setting": setting, "search": ch, "pairs": len(t10),
                    "target_top5": sum(t5) / len(t5), "target_top5_ci95": _ci(t5, rnd, resamples),
                    "target_top10": sum(t10) / len(t10), "target_top10_ci95": _ci(t10, rnd, resamples),
                    "exact_share": sum(share) / len(share), "exact_share_ci95": _ci(share, rnd, resamples),
                    "rows_mean": sum(nrows) / len(nrows), "pairs_short": short,
                    "pairs_plan_with_index": used, "pairs_rows_equal_exact": equal, "pairs_without_index_rows_differ": unused_differ,
                    "time_median_ms": m.get("median"), "time_ci95": m.get("median_ci95"),
                    "index": run.get("hnsw", {})}
            if ratios:
                bs = sorted(S.median(rnd.choice(ratios) for _ in ratios) for _ in range(resamples))
                cell["time_ratio_to_no_index"] = S.median(ratios)
                cell["time_ratio_ci95"] = [bs[int(0.025 * resamples)], bs[int(0.975 * resamples) - 1]]
            out["cells"].append(cell)
    return out


def markdown(res: dict) -> str:
    f = lambda v, ci: f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci and ci[0] is not None else f"{v:.3f}"
    lines = ["# HNSW index through the API", "", res["rule"] + ".", "",
             "| size | ef_search | search | pairs | target top 5 | target top 10 | exact share | rows (mean) | short | plan with index | rows = exact | no index but rows differ | time ms [95%] | time / no index [95%] |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in res["cells"]:
        t = f"{c['time_median_ms']:.1f} [{c['time_ci95'][0]:.1f}, {c['time_ci95'][1]:.1f}]" if c.get("time_ci95") else ""
        r = f"{c['time_ratio_to_no_index']:.3f} [{c['time_ratio_ci95'][0]:.3f}, {c['time_ratio_ci95'][1]:.3f}]" if "time_ratio_to_no_index" in c else ""
        lines.append(f"| {c['size']} | {c['setting']} | {c['search']} | {c['pairs']} | {f(c['target_top5'], c['target_top5_ci95'])} | "
                     f"{f(c['target_top10'], c['target_top10_ci95'])} | {f(c['exact_share'], c['exact_share_ci95'])} | {c['rows_mean']:.1f} | "
                     f"{c['pairs_short']} | {c['pairs_plan_with_index']} | {c['pairs_rows_equal_exact']} | {c['pairs_without_index_rows_differ']} | {t} | {r} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evalkit.doccost.hnsw_score", description=__doc__.split("\n\n")[0])
    ap.add_argument("--exact", nargs="+", required=True, help="SIZE=quality result JSON")
    ap.add_argument("--runs", nargs="+", required=True, help="SIZE:SETTING=run result JSON (SETTING: none, or the ef_search)")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--resamples", type=int, default=2000)
    a = ap.parse_args(argv)
    exact = {s: json.loads(Path(p).read_text()) for s, p in (x.split("=", 1) for x in a.exact)}
    runs = {}
    for x in a.runs:
        label, p = x.split("=", 1)
        size, setting = label.split(":", 1)
        runs[(size, setting)] = json.loads(Path(p).read_text())
    res = score(exact, runs, a.resamples)
    Path(a.out_json).write_text(json.dumps(res, indent=1))
    Path(a.out_md).write_text(markdown(res))
    print(f"wrote {a.out_json} and {a.out_md}: {len(res['cells'])} cells")


if __name__ == "__main__":
    main()
