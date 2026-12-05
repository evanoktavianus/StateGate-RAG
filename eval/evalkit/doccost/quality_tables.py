"""Markdown tables of the union quality scores (score_x1.json, score_x3.json, score_x10.json).

python -m evalkit.doccost.quality_tables OUT.md SCORE.json ..."""
import json
import sys
ARMS = ("access_control", "only_permitted", "newest_version", "every_version")
NAMES = {"access_control": "with access control", "only_permitted": "only the passages the asker may read",
         "newest_version": "newest version, no access control", "every_version": "every version, no access control"}
MEAS = ("doc_recall@5", "doc_recall@10", "doc_recall_readable@5", "doc_recall_readable@10", "doc_precision@10", "doc_precision_readable@10", "hidden_in_top10")
SEARCHES = ("keyword", "semantic", "hybrid")


def cell(r):
    lo, hi = r["ci95"]
    return f"{r['mean']:.3f}" if lo is None else f"{r['mean']:.3f} [{lo:.3f}, {hi:.3f}]"


def find(s, band, search, arm, m):
    for r in s["table"]:
        if r["band"] == band and r["search"] == search and r["arm"] == arm and r["measure"] == m:
            return r
    return None


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    out_path, paths = argv[0], argv[1:]
    scores = [json.load(open(p)) for p in paths]
    lines = ["# Search quality on the union collection", "",
             "Untimed passes of the 120 fixed pairs, top 10 kept per search; scored as retrieval_utility scores. Four exact searches: "
             + "; ".join(f"**{NAMES[a]}**" for a in ARMS) + ". Plain measures count a passage of the target document in any version; "
             "readable measures count only the version the asker may read. Intervals: 95%, the widest of resampling whole askers, whole "
             "questions, or both (2,000 resamples). Differences are pair by pair, access control minus the other search; up / down = pairs "
             "whose value is higher / lower with access control.", ""]
    for s in scores:
        size = s["size"]
        c = s["checks"]
        lines += [f"## {size}", "", f"Pairs {s['pairs']}, questions {s['questions']}, askers {s['askers']}; excluded questions: "
                  f"{', '.join(s['excluded_questions']) or 'none'}.", ""]
        eq = c["rows_equal_to_access_control"]
        lines += ["Requests whose rows equal the access-control rows: " + "; ".join(f"{NAMES[a]} {eq[a]['equal']} of {eq[a]['requests']}" for a in ARMS[1:]) + ".", ""]
        lines += [f"Checks: access-control rows equal in the three passes: {c['access_control_rows_equal_in_the_three_passes']}; newest-version rows "
                  f"not of the newest version: {c['newest_version_rows_not_newest']['not_newest']} of {c['newest_version_rows_not_newest']['rows']}; every-version "
                  f"rows of an older version: {c['every_version_rows_of_an_older_version']['older']} of {c['every_version_rows_of_an_older_version']['rows']}; "
                  f"failed requests: {sum(c['failures'].values())}.", ""]
        for search in SEARCHES:
            lines += [f"### {size}, {search} search", "", "| search | " + " | ".join(MEAS) + " |", "|---|" + "---|" * len(MEAS)]
            for a in ARMS:
                lines.append(f"| {NAMES[a]} | " + " | ".join(cell(find(s, "all", search, a, m)) for m in MEAS) + " |")
            for a in ARMS[1:]:
                row = []
                for m in MEAS:
                    r = find(s, "all", search, f"access_control minus {a}", m)
                    row.append(f"{cell(r)} ({r['pairs_up']} up / {r['pairs_down']} down)")
                lines.append(f"| access control minus {NAMES[a]} | " + " | ".join(row) + " |")
            lines.append("")
        lines += [f"### {size}, by the share of the collection the asker may read", "",
                  "Bands: " + "; ".join(f"{b}: {v['pairs']} pairs, {v['questions']} questions, {v['askers']} askers" for b, v in s["bands"].items()) + ".", "",
                  "| band | search | measure | " + " | ".join(NAMES[a] for a in ARMS) + " | " + " | ".join(f"minus {NAMES[a]}" for a in ARMS[1:]) + " |",
                  "|---|---|---|" + "---|" * (2 * len(ARMS) - 1)]
        for b, v in s["bands"].items():
            if not v["pairs"]:
                continue
            for search in SEARCHES:
                for m in ("doc_recall@10", "doc_recall_readable@10", "hidden_in_top10"):
                    vals = [cell(find(s, b, search, a, m)) for a in ARMS]
                    diffs = []
                    for a in ARMS[1:]:
                        r = find(s, b, search, f"access_control minus {a}", m)
                        diffs.append(f"{cell(r)} ({r['pairs_up']}/{r['pairs_down']})")
                    lines.append(f"| {b} ({v['pairs']}) | {search} | {m} | " + " | ".join(vals) + " | " + " | ".join(diffs) + " |")
        lines.append("")
    open(out_path, "w").write("\n".join(lines) + "\n")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
