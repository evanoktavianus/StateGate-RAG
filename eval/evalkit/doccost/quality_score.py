"""Search quality on the union collection from the ranked rows kept by three untimed passes of the fixed pairs (one per reference
side), scored as evalkit.retrieval_utility scores: document recall@k and document precision@k against each pair's target, and their
readable-version variants (only passages of the version the asker may read count), for k = 5 and 10. A row counts for the plain
measures when it is a passage of the target document in any version; for the readable variants only when it is of the version the
asker may read.

Four exact searches, each a row of the table:
  access_control   the normal server: the collection, with the asker's visible list (rows of any of the three passes; they are equal)
  only_permitted   the asker's permitted-only namespace (the reference of the document test), searched whole, no visible list
  newest_version   the newest-version namespace, searched whole, no access control
  every_version    the collection, searched whole, no access control, every version
For each search other than access control: the requests whose rows equal the access-control rows, and the pair-by-pair difference
access control minus that search, with the pairs whose value goes up and down.

Bands: the same rows again by how much of the collection the asker may read (visible passages of the asker over all passages of that
size; cut points 1%, 5%, 20%).

python -m evalkit.doccost.quality_score DSN FILES SIZE ALLOWED.json LATEST.json EVERY.json OUT.json [RESAMPLES] [--exclude Q1,Q2]
--exclude leaves the named questions out of every table (none by default). Times in the input files are not used."""
import json
import random
import sys

from evalkit.doccost import collection, pairs as P, store

CUTS = (0.01, 0.05, 0.20)  # the asker bands: share of the collection the asker may read


def band_of(share):
    lo = 0.0
    for c in CUTS:
        if share < c:
            return f"{lo:.0%}-{c:.0%}"
        lo = c
    return f">={CUTS[-1]:.0%}"


def interval(values, askers, questions, _rnd=None, resamples: int = 2000):
    """95% interval of the mean: the widest of whole askers, whole questions, and both, resampled (seed 1 for every interval, so equal
    values give equal intervals)."""
    rnd = random.Random(1)
    def boot(groups_of):
        by = {}
        for v, g in zip(values, groups_of):
            by.setdefault(g, []).append(v)
        ks = list(by)
        ms = []
        for _ in range(resamples):
            pick = [by[rnd.choice(ks)] for _ in ks]
            flat = [v for grp in pick for v in grp]
            ms.append(sum(flat) / len(flat))
        ms.sort()
        return [ms[int(0.025 * resamples)], ms[int(0.975 * resamples) - 1]]

    def both():
        by_a, by_q = {}, {}
        for i, (a, q) in enumerate(zip(askers, questions)):
            by_a.setdefault(a, set()).add(i); by_q.setdefault(q, set()).add(i)
        ka, kq = list(by_a), list(by_q)
        ms = []
        for _ in range(resamples):
            wa = {}
            for a in (rnd.choice(ka) for _ in ka):
                wa[a] = wa.get(a, 0) + 1
            wq = {}
            for q in (rnd.choice(kq) for _ in kq):
                wq[q] = wq.get(q, 0) + 1
            num = den = 0.0
            for v, a, q in zip(values, askers, questions):
                w = wa.get(a, 0) * wq.get(q, 0)
                num += w * v; den += w
            if den:
                ms.append(num / den)
        ms.sort()
        n = len(ms)
        return [ms[int(0.025 * n)], ms[int(0.975 * n) - 1]]
    if len(values) < 2:
        return [None, None], None
    ways = {"askers": boot(askers), "questions": boot(questions), "both": both()}
    widest = max(ways, key=lambda k: ways[k][1] - ways[k][0])
    return ways[widest], widest




def main(argv=None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    exclude = set()
    if "--exclude" in args:
        i = args.index("--exclude")
        exclude = {q for q in args[i + 1].split(",") if q}
        del args[i:i + 2]
    dsn, files, size, f_allowed, f_latest, f_every, out_path = args[:7]
    resamples = int(args[7]) if len(args) > 7 else 2000
    runs = {k: json.load(open(p)) for k, p in (("allowed", f_allowed), ("latest", f_latest), ("every", f_every))}
    KS = (5, 10)
    MODES = {"keyword": "keyword", "vector": "semantic", "hybrid": "hybrid"}
    ARMS = ("access_control", "only_permitted", "newest_version", "every_version")
    qs = P.question_set()
    world = collection.load(dsn, "union", files).world
    conn = store.connect(dsn)


    def namespace_versions(ns):
        units = store.unit_schemas(conn, ns)
        out = {}
        for sch in (units.values() if isinstance(units, dict) else units):
            for d, v in conn.execute(f'SELECT doc_id, version FROM "{sch}".versions').fetchall():
                out.setdefault(d, set()).add(int(v))
        return out


    counts = {ns: store.counts(conn, ns) for ns in ("union", "union_latest")}
    latest = namespace_versions("union_latest")
    checks = {"namespace_rows": counts, "latest_documents_with_more_than_one_version": sum(len(v) > 1 for v in latest.values())}
    newest = {d: max(v) for d, v in latest.items()}
    every_versions = namespace_versions("union")
    checks["latest_is_the_highest_version_of_every_document"] = {"documents": len(every_versions),
                                                                  "differing": sum(newest.get(d) != max(v) for d, v in every_versions.items())}


    def rows_of(run, ref):
        out = {}
        for r in run["per_pair"]:
            for ch in MODES:
                rec = r["channels"][ch][0]
                out[(r["question"], r["asker"], ch)] = rec["reference_rows" if ref else "rows"]
        return out


    normal = {k: rows_of(v, False) for k, v in runs.items()}
    checks["access_control_rows_equal_in_the_three_passes"] = normal["allowed"] == normal["latest"] == normal["every"]
    arms = {"access_control": normal["allowed"], "only_permitted": rows_of(runs["allowed"], True),
            "newest_version": rows_of(runs["latest"], True), "every_version": rows_of(runs["every"], True)}
    not_newest = [(k, d, v) for k, rows in arms["newest_version"].items() for d, v, _, _ in rows if newest.get(d) != v]
    checks["newest_version_rows_not_newest"] = {"rows": sum(len(r) for r in arms["newest_version"].values()), "not_newest": len(not_newest), "first": not_newest[:5]}
    old_rows = sum(1 for rows in arms["every_version"].values() for d, v, _, _ in rows if newest.get(d) != v)
    checks["every_version_rows_of_an_older_version"] = {"rows": sum(len(r) for r in arms["every_version"].values()), "older": old_rows}
    checks["failures"] = {k: len(v["failures"]) for k, v in runs.items()}

    total_passages = counts["union"]["chunks"]
    pairs_all = [(r["question"], r["asker"], r["target"], r["target_find_version"], r["visible_passages_here"] / total_passages)
                 for r in runs["allowed"]["per_pair"]]
    pairs = [p for p in pairs_all if p[0] not in exclude]
    keys = [(q, a, ch) for q, a, *_ in pairs for ch in MODES]
    equal_to_ac = {arm: {"requests": len(keys), "equal": sum(arms[arm][k] == arms["access_control"][k] for k in keys)} for arm in ARMS[1:]}
    checks["rows_equal_to_access_control"] = equal_to_ac
    vis_cache = {}




    BANDS = [band_of(x) for x in (0.0, 0.01, 0.05, 0.20)]


    def scored(arm, ch):
        out = []
        for q, a, target, served, share in pairs:
            rows = arms[arm][(q, a, ch)] or []
            if a not in vis_cache:
                vis_cache[a] = world.visible(a, for_search=True)
            vis = vis_cache[a]
            rec = {"question": q, "asker": a, "kind": qs[q].get("kind"), "visible_share": share, "band": band_of(share)}
            for k in KS:
                top = rows[:k]
                hits = [x for x in top if x[0] == target]
                readable = [x for x in hits if x[1] == served]
                rec[f"doc_recall@{k}"] = float(bool(hits))
                rec[f"doc_precision@{k}"] = len(hits) / k
                rec[f"doc_recall_readable@{k}"] = float(bool(readable))
                rec[f"doc_precision_readable@{k}"] = len(readable) / k
            rec["hidden_in_top10"] = float(any(vis.get(d) != v for d, v, _, _ in rows[:10]))
            out.append(rec)
        return out


    MEASURES = [f"doc_recall@{k}" for k in KS] + [f"doc_precision@{k}" for k in KS] + [f"doc_recall_readable@{k}" for k in KS] + [f"doc_precision_readable@{k}" for k in KS] + ["hidden_in_top10"]
    rnd = random.Random(1)
    table = []
    scored_all = {(arm, ch): scored(arm, ch) for arm in ARMS for ch in MODES}


    def add_rows(band, pick):
        for ch in MODES:
            for arm in ARMS:
                s = [r for r in scored_all[(arm, ch)] if pick(r)]
                if not s:
                    continue
                askers = [r["asker"] for r in s]; questions = [r["question"] for r in s]
                for m in MEASURES:
                    vals = [r[m] for r in s]
                    ci, by = interval(vals, askers, questions, rnd, resamples)
                    table.append({"size": size, "band": band, "search": MODES[ch], "arm": arm, "measure": m, "mean": sum(vals) / len(vals), "ci95": ci,
                                  "ci_by": by, "pairs": len(vals), "questions": len(set(questions)), "askers": len(set(askers))})
            for other in ARMS[1:]:  # paired difference: access control minus the other search, pair by pair
                both = [(x, y) for x, y in zip(scored_all[("access_control", ch)], scored_all[(other, ch)]) if pick(x)]
                if not both:
                    continue
                askers = [x["asker"] for x, _ in both]; questions = [x["question"] for x, _ in both]
                for m in MEASURES:
                    diffs = [x[m] - y[m] for x, y in both]
                    ci, by = interval(diffs, askers, questions, rnd, resamples)
                    table.append({"size": size, "band": band, "search": MODES[ch], "arm": f"access_control minus {other}", "measure": m,
                                  "mean": sum(diffs) / len(diffs), "ci95": ci, "ci_by": by, "pairs": len(diffs), "questions": len(set(questions)),
                                  "askers": len(set(askers)), "pairs_up": sum(d > 0 for d in diffs), "pairs_down": sum(d < 0 for d in diffs)})


    add_rows("all", lambda r: True)
    for b in BANDS:
        add_rows(b, lambda r, b=b: r["band"] == b)
    band_counts = {b: {"pairs": sum(1 for p in pairs if band_of(p[4]) == b), "questions": len({p[0] for p in pairs if band_of(p[4]) == b}),
                       "askers": len({p[1] for p in pairs if band_of(p[4]) == b})} for b in BANDS}
    json.dump({"size": size, "untimed": "times from these passes are not used", "excluded_questions": sorted(exclude),
               "pairs": len(pairs), "questions": len({p[0] for p in pairs}), "askers": len({p[1] for p in pairs}),
               "every_version_counts": "a row counts for doc_recall and doc_precision when it is a passage of the target document in any version; "
                                       "the readable variants count only the version the asker may read",
               "visible_share": "visible passages of the asker at this size over all passages of the collection at this size",
               "bands": band_counts, "checks": checks, "table": table, "per_pair": {f"{arm}|{ch}": scored_all[(arm, ch)] for arm in ARMS for ch in MODES},
               "inputs": {k: {"file": p, "commit": runs[k]["provenance"]["code"]["commit"], "engine": runs[k]["provenance"]["engine"]} for k, p in (("allowed", f_allowed), ("latest", f_latest), ("every", f_every))}},
              open(out_path, "w"), indent=1, default=str)
    print(json.dumps({"pairs": len(pairs), "bands": band_counts, "checks": checks}, default=str)[:2500])


if __name__ == "__main__":
    main()
