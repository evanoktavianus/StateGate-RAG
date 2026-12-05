"""Summary of a merged refusal-timing study (the output of `merge_timing --out DIR`): every case with its reading of the rule (cases.csv), the counts the
study reports, the calibration of the controls and the control bar C per world, and the numbers of the reporting sentence.

    python -m evalkit.timing_study_summary MERGED_DIR OUT_PREFIX

Groups: a case key is route/level/label; the label is h4, h50, h500, h2000 (the first state's documents by entries) or a state name (one document in
that state; `under_approval` in the multistate world). Routes: open, open_version, upload, act_* (actions), keyword, semantic, hybrid, list, and any
other route that is in the files. `faster` = a difference with the hidden document faster (gap < 0)."""

import collections
import csv
import json
import statistics
import sys
from pathlib import Path


def route_kind(route):
    return "action" if route.startswith("act_") else route


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2 or argv[0] in ("-h", "--help"):
        raise SystemExit("usage: python -m evalkit.timing_study_summary MERGED_DIR OUT_PREFIX")
    merged, prefix = Path(argv[0]), argv[1]
    rows, controls, cal, bars = [], [], None, {}
    for f in sorted(merged.glob("timing_*.json")):
        d = json.loads(f.read_text())
        w = f.name[len("timing_"):-len(".json")]
        if d.get("control"):
            for k, v in d.items():
                if isinstance(v, dict) and "gap_ms" in v:
                    lo, hi = v["gap_ci95_ms"]
                    controls.append({"world": w, "case": k, "gap_ms": v["gap_ms"], "lo": lo, "hi": hi, "excl": lo > 0 or hi < 0})
            continue
        if "rule" not in d:
            continue
        bars[w] = d.get("control_max_abs_gap_ms")
        cal = d.get("family", {}).get("calibration", cal)
        for k, r in d["rule"].items():
            c = d[k]
            route, level, label = k.split("/")
            lo, hi = c["gap_ci95_ms"]
            rows.append({"world": w, "case": k, "route": route, "kind": route_kind(route), "level": level, "label": label,
                         "gap_ms": round(c["gap_ms"], 4), "lo": round(lo, 4), "hi": round(hi, 4), "C": round(r["control_max_abs_gap_ms"], 4),
                         "smallest_process_gap_ms": round(r["smallest_process_gap_ms"], 4), "one_sign": r["process_gaps_one_sign"],
                         "ci_excludes_zero": r["interval_excludes_zero_on_that_side"], "conditions_met": r["conditions_met"], "p_difference": r["p_difference"],
                         "p_equivalence": r["p_equivalence"], "holm_difference": r["holm_difference"], "holm_equivalence": r["holm_equivalence"],
                         "verdict": r["verdict"], "verdict_pooled": r.get("verdict_pooled")})
    with open(prefix + "_cases.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    out = []
    V = collections.Counter(r["verdict"] for r in rows)
    out.append(f"cases {len(rows)}; verdicts {dict(V)}; holm_difference true {sum(r['holm_difference'] for r in rows)}; holm_equivalence true {sum(r['holm_equivalence'] for r in rows)}")
    per_world = collections.Counter(r["world"] for r in rows)
    out.append("cases per world: " + json.dumps(dict(per_world)))
    out.append("calibration (family): " + json.dumps(cal))
    out.append(f"control cases {len(controls)}; their 95 % intervals excluding 0: {sum(c['excl'] for c in controls)}")
    out.append("control bar C per world (ms): " + json.dumps({w: round(c, 4) for w, c in bars.items()}))
    worst = sorted(controls, key=lambda c: -abs(c["gap_ms"]))[:5]
    out.append("largest control gaps: " + "; ".join(f"{c['world']} {c['case']} {c['gap_ms']:+.4f} [{c['lo']:+.4f},{c['hi']:+.4f}]" for c in worst))
    diff = [r for r in rows if r["verdict"] == "difference"]
    slower, faster = [r for r in diff if r["gap_ms"] > 0], [r for r in diff if r["gap_ms"] < 0]
    out.append(f"difference: {len(diff)} (hidden slower {len(slower)}, hidden faster {len(faster)})")

    def rng(rs):
        return f"{min(r['gap_ms'] for r in rs):.2f}-{max(r['gap_ms'] for r in rs):.2f} ms" if rs else "none"

    by_label = collections.defaultdict(list)
    for r in slower:
        by_label[r["label"] if r["label"] in ("h4", "h50", "h500", "h2000") else "state:" + r["label"]].append(r)
    for lab, rs in sorted(by_label.items()):
        out.append(f"  slower at {lab}: {len(rs)}, gaps {rng(rs)}; by kind {dict(collections.Counter(r['kind'] for r in rs))}; by level {dict(collections.Counter(r['level'] for r in rs))}")
        if lab.startswith("state:") or lab == "h500":
            out += [f"    {r['world']} {r['case']} {r['gap_ms']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}] C {r['C']}" for r in rs]
    tab = collections.Counter((r["kind"], r["level"], r["label"] if r["label"].startswith("h") and r["label"][1:].isdigit() else "state") for r in slower)
    out.append("slower by route kind, level, history or state: " + json.dumps({"/".join(k): n for k, n in sorted(tab.items())}))
    if faster:
        out.append("faster: " + "; ".join(f"{r['world']} {r['case']} {r['gap_ms']:+.4f}" for r in faster))
    und = [r for r in rows if r["verdict"].startswith("undecided")]
    ul = [max(abs(r["lo"]), abs(r["hi"])) for r in und]
    out.append(f"undecided: {len(und)}; control bar C over the worlds up to {max(bars.values()):.2f} ms; upper limit of |gap| (interval end) median {statistics.median(ul):.2f} ms, max {max(ul):.2f} ms" if und else "undecided: 0")
    ex = [r for r in und if r["lo"] > 0 or r["hi"] < 0]
    exs, exf = [r for r in ex if r["gap_ms"] > 0], [r for r in ex if r["gap_ms"] < 0]
    out.append(f"undecided with an uncorrected interval excluding 0: {len(ex)}: hidden slower {len(exs)} (up to {max([r['gap_ms'] for r in exs] or [0]):.2f} ms; "
               f"{sum(r['label'] == 'h500' for r in exs)} at h500, {sum(r['label'] == 'h50' for r in exs)} at h50, {sum(r['label'] == 'h4' for r in exs)} at h4, {sum(r['label'] == 'h2000' for r in exs)} at h2000), "
               f"hidden faster {len(exf)} (by up to {max([-r['gap_ms'] for r in exf] or [0]):.2f} ms)")
    out.append(f"equivalent within ±0.1 ms: {V.get('equivalent within ±0.1 ms', 0)}")
    odd = [r for r in rows if r["holm_difference"] and r["verdict"] != "difference"]
    out.append(f"Holm difference but not 'difference' ({len(odd)}): " + "; ".join(f"{r['world']} {r['case']} {r['gap_ms']:+.4f} smallest {r['smallest_process_gap_ms']} C {r['C']}" for r in odd))
    Path(prefix + "_summary.txt").write_text("\n".join(out) + "\n")
    with open(prefix + "_controls.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(controls[0]))
        wr.writeheader()
        wr.writerows(controls)
    print("\n".join(out))


if __name__ == "__main__":
    main()
