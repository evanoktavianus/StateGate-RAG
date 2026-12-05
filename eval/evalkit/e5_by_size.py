"""The retrieval comparison at every repository size, from stored results only (one results set per size; no engine run, no model call).

    python -m evalkit.e5_by_size --size 0 DIR0 --size 1 DIR1 ... [--out DIR] [--reps 2000]

Each DIR holds the three result files of one size, written by `retrieval_utility` (with `--growth k` for x k): `utility.json` (access
control), `utility-latest.json` (no access control, the newest version of every document of the corpus) and `utility-nofilter.json` (no
access control, every version). The per-file statistics stay those of `evalkit.e5_stats`; this module only lines the sizes up.

The measure is the primary metric of `e5_stats` (document recall@10; access control on the readable-version definition, the references on
the published one), on the original questions, for each search mode and document group (both groups, working documents, regulations).
The MAIN comparison is access control against the newest-version reference; the every-version reference is secondary. Per size: the value
of each arm, the paired difference access control minus each reference with the cluster bootstrap over questions (as e5_stats: a question
and all its rows drawn together, the 2.5% and 97.5% percentiles of `--reps` resamples, seed 1), and the median number of passages each arm
scored (`scope_passages`). The growth of the paired difference is the difference at x k minus the difference at x0, with a cluster
bootstrap over the questions asked at both sizes (each draw takes the same questions at both sizes). The absolute recall at a grown size
is the recall of the original answer document among growing distractors.

Writes `by_size.json`, `growth.json` and `by_size.md` into `--out`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

from evalkit.e5_scale import ISLAND_R_MIN, RECALL_LABEL, Stop, island_cells, island_check
from evalkit.e5_stats import PRIMARY, load, per_question

FILES = {"access control": "utility.json", "newest version": "utility-latest.json", "every version": "utility-nofilter.json"}
REFERENCES = ("newest version", "every version")  # main first
FILES_SUB = {"access control": "utility-sub.json", "newest version": "utility-latest-sub.json", "every version": "utility-nofilter-sub.json"}  # arm Y of the substitution control, if run
ROLE = {"newest version": "main", "every version": "secondary"}
GROUPS = {"all": lambda r: True, "working documents": lambda r: not r["regulation"], "regulations": lambda r: r["regulation"]}
MODES = ("hybrid", "keyword", "semantic")


def metric(cond: str) -> str:
    return PRIMARY["access_control_metric"] if cond == "access control" else PRIMARY["reference_metric"]


def slice_rows(d: dict, group: str, mode: str) -> list[dict]:
    keep = GROUPS[group]
    return [r for r in d["rows"] if r["form"] == PRIMARY["form"] and r["mode"] == mode and keep(r)]


def bootstrap(s: np.ndarray, n: np.ndarray, reps: int, seed: int = 1) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(s), size=(reps, len(s)))
    est = s[draws].sum(axis=1) / n[draws].sum(axis=1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def joint_bootstrap(a: tuple, b: tuple, reps: int, seed: int = 1) -> dict:
    """The difference of two paired differences (b minus a), each a ratio of per-question sums, with the questions held by both drawn
    together: one resample takes the same questions at both sizes."""
    ids_a, s_a, n_a = a
    ids_b, s_b, n_b = b
    common = sorted(set(ids_a) & set(ids_b))
    ia, ib = {q: i for i, q in enumerate(ids_a)}, {q: i for i, q in enumerate(ids_b)}
    sa, na = s_a[[ia[q] for q in common]], n_a[[ia[q] for q in common]]
    sb, nb = s_b[[ib[q] for q in common]], n_b[[ib[q] for q in common]]
    if not common:
        return {"questions_both": 0}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(common), size=(reps, len(common)))
    est = sb[draws].sum(axis=1) / nb[draws].sum(axis=1) - sa[draws].sum(axis=1) / na[draws].sum(axis=1)
    return {"questions_both": len(common), "questions_only_first": len(set(ids_a) - set(ids_b)), "questions_only_second": len(set(ids_b) - set(ids_a)),
            "growth": round(float(sb.sum() / nb.sum() - sa.sum() / na.sum()), 4), "ci95_cluster_bootstrap": [round(float(np.percentile(est, 2.5)), 4), round(float(np.percentile(est, 97.5)), 4)]}


def check_size(k: int, sets: dict) -> None:
    """Each file of the set is of its condition and of size k (a file without `size` is a stored x0 run)."""
    want = {"access control": "access_control", "newest version": "newest_version", "every version": "every_version"}
    for c, d in sets.items():
        if d.get("condition") not in (None, want[c]):
            raise ValueError(f"x{k}: the {c} file holds condition {d.get('condition')!r}")
        if d.get("size", 0) != k:
            raise ValueError(f"x{k}: the {c} file is of size x{d.get('size', 0)}")
    digests = {d.get("growth", {}).get("digest") for d in sets.values()}
    if len(digests) > 1:
        raise ValueError(f"x{k}: the three files come from different allocations ({sorted(map(str, digests))})")


def check_substitution(k: int, sets: dict, subs: dict) -> None:
    """Each file of arm Y is of its condition and size k, from the same allocation as arm X, and holds the substitution control's record."""
    check_size(k, subs)
    for c, d in subs.items():
        if not d.get("substitution"):
            raise ValueError(f"x{k}: the {c} substitution file does not hold the substitution control's record")
        if d.get("growth", {}).get("digest") != sets[c].get("growth", {}).get("digest"):
            raise ValueError(f"x{k}: the {c} substitution file comes from another allocation than its original")


def by_size(sizes: dict[int, dict], reps: int, subs: dict[int, dict] | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    """(rows of the by-size table, rows of the growth of the paired difference, one row per size of what the run checked)."""
    table, growth, runs = [], [], []
    paired: dict = {}
    for k in sorted(sizes):
        sets = sizes[k]
        check_size(k, sets)
        if (subs or {}).get(k):
            check_substitution(k, sets, subs[k])
        ac = sets["access control"]
        runs.append({"size": k, "growth_digest": ac.get("growth", {}).get("digest"), "oracle_check": ac.get("oracle_check"),
                     "max_visible_share_gap_points": (ac.get("visible_share") or {}).get("max_gap_points"),
                     **({"substitution": {c: d.get("substitution") for c, d in subs[k].items()}} if (subs or {}).get(k) else {}),
                     **{f"median_scope_passages_{c.replace(' ', '_')}": _median([r for r in d["rows"] if r["form"] == PRIMARY["form"]]) for c, d in sets.items()}})
        arms = {**sets, **{f"{c}: substitution": d for c, d in (subs or {}).get(k, {}).items()}}
        isl = {a: island_check(island_cells(d["rows"]), f"{a} x{k}") for a, d in arms.items()}  # stops on an island at this size
        runs[-1]["island"] = {a: cells for a, cells in isl.items() if cells}
        for group in GROUPS:
            for mode in MODES:
                rows = {c: slice_rows(d, group, mode) for c, d in sets.items()}
                row = {"size": k, "group": group, "mode": mode, "form": PRIMARY["form"]}
                for c, rs in rows.items():
                    vals = [float(r[metric(c)]) for r in rs if metric(c) in r]
                    row[f"{c}: value"] = round(sum(vals) / len(vals), 4) if vals else None
                    row[f"{c}: rows"] = len(vals)
                    row[f"{c}: median scope passages"] = _median(rs)
                for ref in REFERENCES:
                    ids, s, n = per_question(rows["access control"], rows[ref], metric("access control"), metric(ref))
                    paired[(k, group, mode, ref)] = (ids, s, n)
                    if len(ids):
                        lo, hi = bootstrap(s, n, reps)
                        row[f"minus {ref} ({ROLE[ref]})"] = round(float(s.sum() / n.sum()), 4)
                        row[f"minus {ref}: ci95"] = [round(lo, 4), round(hi, 4)]
                        row[f"minus {ref}: questions"] = len(ids)
                for c, d in (subs or {}).get(k, {}).items():  # arm Y beside arm X: the value, and Y minus X paired by question (cluster bootstrap)
                    ys = slice_rows(d, group, mode)
                    vals = [float(r[metric(c)]) for r in ys if metric(c) in r]
                    row[f"{c}: substitution value"] = round(sum(vals) / len(vals), 4) if vals else None
                    row[f"{c}: substitution rows"] = len(vals)
                    row[f"{c}: substitution median scope passages"] = _median(ys)
                    ids, s_, n_ = per_question(ys, rows[c], metric(c))
                    if len(ids):
                        lo, hi = bootstrap(s_, n_, reps)
                        row[f"{c}: substitution minus original"] = round(float(s_.sum() / n_.sum()), 4)
                        row[f"{c}: substitution minus original: ci95"] = [round(lo, 4), round(hi, 4)]
                table.append(row)
                if k != min(sizes):
                    for ref in REFERENCES:
                        a, b = paired.get((min(sizes), group, mode, ref)), paired[(k, group, mode, ref)]
                        if a is not None and len(a[0]) and len(b[0]):
                            growth.append({"size": k, "from_size": min(sizes), "group": group, "mode": mode, "reference": ref, "role": ROLE[ref], **joint_bootstrap(a, b, reps)})
    check_island_growth(runs)
    return table, growth, runs


def check_island_growth(runs: list[dict]) -> None:
    """Across sizes: for every arm, mode and form, the generated share of the top 10 at the largest size must be above the one at the smallest size that holds generated documents
    (x2: x1 holds none, so its share is 0 by construction and any growth would pass); otherwise the generated documents do not come nearer to the questions as the repository
    grows (an island, or a repository that does not grow): the run stops."""
    have = [r for r in runs if r.get("island") and r.get("size", 0) >= 2]
    if len(have) < 2:
        return
    lo, hi = have[0], have[-1]
    for arm, cells in hi["island"].items():
        before = {(c["mode"], c["form"]): c for c in lo["island"].get(arm, [])}
        for c in cells:
            b = before.get((c["mode"], c["form"]))
            if b is not None and not c["generated_top10"] > b["generated_top10"]:
                raise Stop(f"island: {arm}, {c['mode']}, {c['form']}: the generated share of the top 10 at x{hi['size']} ({c['generated_top10']:.4f}) is not above the one at x{lo['size']} ({b['generated_top10']:.4f}); "
                           "a strange result: hunt the cause, no wording", {"size_low": lo["size"], "size_high": hi["size"], "cell_low": b, "cell_high": c})


def island_rows(runs: list[dict]) -> list[dict]:
    """The island table: one row per size, arm, mode and form."""
    return [{"size": r["size"], "arm": a, **c} for r in runs for a, cells in (r.get("island") or {}).items() for c in cells]


def _median(rows: list[dict]):
    vals = [r["scope_passages"] for r in rows if "scope_passages" in r]
    return statistics.median(vals) if vals else None


def md(rows: list[dict], cols: list[str]) -> str:
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols), *["| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |" for r in rows]])


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="evalkit.e5_by_size")
    ap.add_argument("--size", nargs=2, action="append", metavar=("K", "DIR"), required=True)
    ap.add_argument("--out", default="work/e5_by_size")
    ap.add_argument("--reps", type=int, default=2000)
    ns = ap.parse_args(argv)
    sizes: dict = {}
    subs: dict = {}
    for k, d in ns.size:
        if int(k) in sizes:
            raise SystemExit(f"size {k} given twice")
        sizes[int(k)] = {c: load(Path(d) / f) for c, f in FILES.items()}
        have = [c for c, f in FILES_SUB.items() if (Path(d) / f).exists()]
        if have and len(have) != len(FILES_SUB):
            raise SystemExit(f"x{k}: substitution files for {have} only; the control is run on all three arms")
        if have:
            subs[int(k)] = {c: load(Path(d) / f) for c, f in FILES_SUB.items()}
    try:
        table, growth, runs = by_size(sizes, ns.reps, subs)
    except Stop as stop:
        Path(ns.out).mkdir(parents=True, exist_ok=True)
        (Path(ns.out) / "by_size_STOP.json").write_text(json.dumps(stop.report, indent=1, default=str))
        raise SystemExit(f"STOP: {stop}")
    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    isl = island_rows(runs)
    (out / "by_size.json").write_text(json.dumps({"recall_label": RECALL_LABEL, "primary": PRIMARY, "reps": ns.reps, "island_r_min": ISLAND_R_MIN, "runs": runs, "table": table, "island": isl}, indent=1))
    (out / "growth.json").write_text(json.dumps({"reps": ns.reps, "growth": growth}, indent=1))
    cols = ["size", "group", "mode", "access control: value", "newest version: value", "every version: value", "minus newest version (main)", "minus newest version: ci95",
            "minus every version (secondary)", "minus every version: ci95", "access control: median scope passages", "newest version: median scope passages", "every version: median scope passages"]
    if subs:
        cols += [f"{c}: substitution{x}" for c in FILES for x in (" value", " minus original", " minus original: ci95")]
    text = [f"# Retrieval by repository size (original questions; absolute recall: {RECALL_LABEL})", "", md(table, cols), "",
            "# Growth of the paired difference (x k minus the smallest size; cluster bootstrap over the questions of both sizes)", "",
            md(growth, ["size", "from_size", "group", "mode", "reference", "role", "questions_both", "growth", "ci95_cluster_bootstrap"]), "",
            "# Checks per size", "", md(runs, [c for c in (list(runs[0]) if runs else []) if c not in ("island", "substitution")]), "",
            f"# Do the generated documents enter the neighbourhood of the questions? (r = (generated share of the top k / generated share of the passages the asker may see) / (real non-gold share of the top k / real non-gold share of the passages the asker may see); stop if r(10) < {ISLAND_R_MIN}, or the generated top-10 share at the largest size is not above the smallest's; n/a: a denominator is 0)", "",
            md(isl, ["size", "arm", "mode", "form", "rows", "questions", "generated_share_of_scope", "real_nongold_share_of_scope", "generated_top1", "r1", "generated_top5", "r5", "generated_top10", "r10", "questions_with_generated_above_gold"]), ""]
    (out / "by_size.md").write_text("\n".join(text))
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
