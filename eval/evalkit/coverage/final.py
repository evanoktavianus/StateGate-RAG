"""The final run: every set of every workflow through the grid, split over worker processes, one result file per set, a merged table, a store-agreement summary.

    python -m evalkit.coverage.final --out DIR [--repo postgres|memory] [--workers N] [--workflows a,b] [--only standard,returns,mixed,variants,moves,splits]
                                     [--agree-every K] [--limit-walks M] [--walks DIR] [--resume] [--diagnose]

The walks are made once (`suite.build_sets`), written to `DIR/walks/` with a manifest of hashes (or read from `--walks DIR`, made by an earlier run), and
the hash over all of them goes into the provenance. Every set is one job: its worker reads the set's file and makes no walks. Jobs are handed out largest first to `--workers` processes. A job runs the set's walks on `--repo`; the grid
makes a fresh PostgreSQL namespace for every walk and drops it after it (evalkit.run.Run._store), so jobs share the database without sharing data.
`DATABASE_URL` must be set for postgres.

Store agreement: with `--agree-every K` (default 10) every K-th walk of each set (by position: stratified over the set, the same walks every time) is run again
on the other store, and every request must have the same expected answer, returned answer, existence check and guidance (`evalkit.run.same_answers`).
K = 1 compares every walk (the whole run twice).

A table and summary are written only for a clean run: every set present, made by this code from these walk files, no error, no disagreement with the oracle, no difference between the
stores (`--diagnose` writes them anyway, marked NOT A RESULT).

Output in DIR: `sets/<workflow>__<set>.json` (counts, disagreements with the oracle, step findings, store comparison, seconds, and the hashes of the
decision keys), `table.md` and `summary.json` (written by `--merge`, also done at the end; with the 95% Wilson upper bound of the disagreements over the
distinct decisions of each workflow and of all workflows, next to the bound over the requests, `upper_bounds`). With `--resume` a set whose result exists and was made from the same walk file, the same code, the same store and the same options is not run again; any other result is made again. `--out` must be empty without `--resume`, and a merge refuses results of sets that are not part of the run, missing ones and ones not made by this code from these walk files.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

from .. import model as model_mod
from ..paths import WORKFLOWS
from ..run import same_answers
from . import provenance
from . import walkfile
from .suite import build_sets, make_run

KINDS = ("standard", "returns", "mixed", "variants", "moves", "splits")


def kind_of(label: str) -> str:
    return ("standard" if label == "standard" else "mixed" if label == "returns:mixed" else "returns" if label.startswith("returns")
            else "variants" if label.startswith("variant") else "splits" if label.startswith("splits") else "moves")


fname = walkfile.fname


def digest(key) -> str:
    return hashlib.sha1(repr(key).encode()).hexdigest()[:16]


def job(args: tuple) -> dict:
    """One set. An exception does not stop the run: it is the set's result, `error`, and counts as a failed set."""
    try:
        return _job(args)
    except Exception as e:  # noqa: BLE001
        workflow, label, repo, every, limit, walks_dir, out = args
        res = {"workflow": workflow, "set": label, "kind": kind_of(label), "repo": repo, "walks": 0, "situations": 0, "requests": 0, "channels": {}, "decisions": 0, "disagreements": 0,
               "step_findings": [], "first_disagreements": [], "decision_hashes": [], "error": f"{type(e).__name__}: {e}"[:300], "seconds": 0}
        Path(out, "sets").mkdir(parents=True, exist_ok=True)
        Path(out, "sets", fname(workflow, label)).write_text(json.dumps(res))
        return {k: v for k, v in res.items() if k not in ("decision_hashes", "probe_decision_hashes")}


def is_probe(dkey: tuple) -> bool:
    """Whether a decision is the request for the version number that does not exist (kept apart from the decisions about the versions that do)."""
    return dkey[-1] == "open@missing"


def made_from(walks_dir, file: str, repo: str, every: int, limit: int | None) -> dict:
    """What a set result was made from: the walk file (its hash in the manifest), the code, the store and the options. A result is used again only if all of these are the same."""
    row = next(r for r in json.loads((Path(walks_dir) / "manifest.json").read_text()) if r["file"] == file)
    return {"walk_file_sha256": row["sha256"], "code_sha256": provenance.code_hash()["sha256"], "agree_every": every, "limit": limit}


def result_is_current(path: Path, walks_dir, file: str, repo: str, every: int, limit: int | None) -> bool:
    """Whether the set result at `path` exists and was made from this walk file, this code, this store and these options."""
    if not path.exists():
        return False
    r = json.loads(path.read_text())
    want = made_from(walks_dir, file, repo, every, limit)
    return not r.get("error") and r.get("repo") == repo and all(r.get(k) == v for k, v in want.items())


def _job(args: tuple) -> dict:
    workflow, label, repo, every, limit, walks_dir, out = args
    t0 = time.time()
    cs = walkfile.read_checked(Path(walks_dir), fname(workflow, label))
    walks = cs.walks[:limit] if limit else cs.walks
    run = make_run(workflow, cs, walks, repo=repo, http=True).run()  # every refused open is also asked through /ask (Run._ask_refused); a difference counts as a disagreement
    bad = run.disagreements()
    res = {"workflow": workflow, "set": label, "kind": kind_of(label), "repo": repo, "walks": len(walks), "situations": sum(len(w.steps) + 1 for w in walks),
           "requests": len(run.records), "channels": run.by_channel(), "decisions": sum(not is_probe(k) for k in run.decisions), "probe_decisions": sum(is_probe(k) for k in run.decisions), "disagreements": len(bad), "step_findings": run.step_findings,
           "ask_checks": run.ask_checks, "ask_disagreements": sum(not f["agree"] for f in run.http_findings),
           "first_disagreements": [{k: r[k] for k in ("path", "index", "person", "channel", "target", "want", "got", "state")} for r in bad[:5]],
           "decision_hashes": sorted(digest(k) for k in run.decisions if not is_probe(k)), "probe_decision_hashes": sorted(digest(k) for k in run.decisions if is_probe(k)), **made_from(walks_dir, fname(workflow, label), repo, every, limit)}
    if every:
        other = "memory" if repo == "postgres" else "postgres"
        sample = walks[::every]
        a = make_run(workflow, cs, sample, repo=repo).run()
        b = make_run(workflow, cs, sample, repo=other).run()
        diff = same_answers(a, b)
        res["store_agreement"] = {"compared_with": other, "walks": len(sample), "requests": len(a.records), "other_requests": len(b.records), "differences": len(diff), "first": diff[:3]}
    res["seconds"] = round(time.time() - t0, 1)
    Path(out, "sets").mkdir(parents=True, exist_ok=True)
    Path(out, "sets", fname(workflow, label)).write_text(json.dumps(res))
    return {k: v for k, v in res.items() if k not in ("decision_hashes", "probe_decision_hashes")}


def expected_files(prov: dict) -> list[str]:
    """The set result files of the run `prov` describes: the sets with walks of its walk directory, under the filters it was run with."""
    w = prov["walks"]
    only = set(w["filters"]["only"]) if w["filters"]["only"] else None
    return sorted(r["file"] for r in walkfile.verify(Path(w["directory"])) if r["workflow"] in w["filters"]["workflows"] and (only is None or kind_of(r["set"]) in only) and r["walks"] > 0)


def upper_bounds(rows: list[dict], per_wf: dict[str, set]) -> dict:
    """The 95% Wilson upper bound (`report.wilson_upper`, as `evalkit.decisions` gives it for the request grid) of the disagreements over the walk sets'
    distinct decisions, next to the bound over the requests: per workflow and over all workflows. A distinct decision is that of `evalkit.decisions.DEFINITION`:
    the decision keys of `coverage.run` (`dkey`), each once within its workflow over all sets; the requests for a version number that does
    not exist are counted apart, not here. The sets record disagreements per request, not per decision: where a workflow has any, the bound over decisions is
    not given (None), never guessed."""
    from ..decisions import DEFINITION
    from ..report import wilson_upper

    def one(n_dec: int, n_req: int, k: int) -> dict:
        return {"distinct_decisions": n_dec, "requests": n_req, "disagreeing_requests": k,
                "upper_over_decisions": wilson_upper(0, n_dec) if k == 0 else None, "upper_over_requests": wilson_upper(k, n_req)}

    by_wf = {w: one(len(per_wf[w]), sum(r["requests"] for r in rows if r["workflow"] == w), sum(r["disagreements"] for r in rows if r["workflow"] == w))
             for w in per_wf}
    allw = one(sum(v["distinct_decisions"] for v in by_wf.values()), sum(v["requests"] for v in by_wf.values()), sum(v["disagreeing_requests"] for v in by_wf.values()))
    return {"definition": DEFINITION, "by_workflow": by_wf, "all_workflows": allw}


def bound_lines(b: dict) -> list[str]:
    pct = lambda x: "not given (disagreements are recorded per request)" if x is None else f"{x:.4%}"
    out = ["", "95% upper bound (Wilson) of the disagreements over the distinct decisions, and over the requests (scale only: the decisions are not independent). "
           "Distinct decisions: " + b["definition"], "",
           "| workflow | distinct decisions | requests | disagreeing requests | upper bound over distinct decisions | upper bound over requests |", "|---|---|---|---|---|---|"]
    for w, v in [*b["by_workflow"].items(), ("all workflows", b["all_workflows"])]:
        out.append(f"| {w} | {v['distinct_decisions']:,} | {v['requests']:,} | {v['disagreeing_requests']:,} | {pct(v['upper_over_decisions'])} | {pct(v['upper_over_requests'])} |")
    return out


def merge(out: Path, prov: dict | None = None, diagnose: bool = False) -> dict:
    """The table and summary of a run. A result is written only for a run whose provenance is known, that has exactly the sets it should, each made by this code from these walk
    files, and in which no set errored or disagreed with the oracle and the two stores agreed. With `diagnose` a run that fails the last of these is written, marked NOT A RESULT."""
    prov_file = out / "provenance.json"
    prov = prov or (json.loads(prov_file.read_text()) if prov_file.exists() else None)
    if prov is None:
        raise RuntimeError(f"{out}/provenance.json is missing: a run whose code and walk files are not known is not a result")
    found = {p.name: p for p in (out / "sets").glob("*.json")}
    want = set(expected_files(prov))  # the results of this run and no others, all made by this code from these walk files
    if set(found) - want:
        raise RuntimeError(f"results of sets that are not part of this run: {sorted(set(found) - want)[:3]}")
    if want - set(found):
        raise RuntimeError(f"results missing for {len(want - set(found))} sets, first {sorted(want - set(found))[0]}")
    walk_hash = {r["file"]: r["sha256"] for r in walkfile.verify(Path(prov["walks"]["directory"]))}  # each result against the hash of ITS walk file
    loaded = {n: json.loads(p.read_text()) for n, p in found.items()}
    stale = sorted(n for n, r in loaded.items() if not r.get("error") and (r.get("code_sha256") != prov["code"]["sha256"] or r.get("walk_file_sha256") != walk_hash[n]))
    if stale:
        raise RuntimeError(f"{len(stale)} set results were not made by this code from these walk files, first {stale[0]}")
    problems = [f"{r['workflow']} {r['set']}: " + (f"error {r['error']}" if r.get("error") else f"{r['disagreements']} disagreeing requests, {len(r['step_findings'])} step findings")
                for r in loaded.values() if r.get("error") or r["disagreements"] or r["step_findings"]]
    problems += [f"{r['workflow']} {r['set']}: the two stores differ ({r['store_agreement']['differences']} requests, request counts {r['store_agreement']['requests']} and {r['store_agreement']['other_requests']})"
                 for r in loaded.values() if "store_agreement" in r and (r["store_agreement"]["differences"] or r["store_agreement"]["requests"] != r["store_agreement"]["other_requests"])]
    if problems and not diagnose:
        raise RuntimeError(f"{len(problems)} sets are not clean, so there is no result (use diagnose to write the table anyway): " + "; ".join(problems[:3]))
    rows = [json.loads(p.read_text()) for p in sorted(found.values())]
    order = {w: i for i, w in enumerate(WORKFLOWS)}
    rows.sort(key=lambda r: (order.get(r["workflow"], 99), KINDS.index(r["kind"]), r["set"]))
    lines = ["| workflow | set kind | sets | distinct decisions | requests | situations | walks | sets with disagreements | step findings |", "|---|---|---|---|---|---|---|---|---|"]
    total = defaultdict(int)
    per_wf, probe_wf = defaultdict(set), defaultdict(set)
    for w in dict.fromkeys(r["workflow"] for r in rows):
        mine = [r for r in rows if r["workflow"] == w]
        for k in KINDS:
            rs = [r for r in mine if r["kind"] == k]
            if rs:
                kind_hashes = set().union(*(set(r["decision_hashes"]) for r in rs))  # each decision once within the kind of set
                lines.append(f"| {w} | {k} | {len(rs)} | {len(kind_hashes):,} | {sum(r['requests'] for r in rs):,} | {sum(r['situations'] for r in rs):,} | {sum(r['walks'] for r in rs):,} | "
                             f"{sum(r['disagreements'] > 0 for r in rs)} | {sum(len(r['step_findings']) for r in rs)} |")
        for r in mine:
            per_wf[w] |= set(r["decision_hashes"])
            probe_wf[w] |= set(r["probe_decision_hashes"])
        lines.append(f"| {w} | **all** | {len(mine)} | **{len(per_wf[w]):,}** | {sum(r['requests'] for r in mine):,} | {sum(r['situations'] for r in mine):,} | {sum(r['walks'] for r in mine):,} | "
                     f"{sum(r['disagreements'] > 0 for r in mine)} | {sum(len(r['step_findings']) for r in mine)} |")
        for k in ("walks", "situations", "requests", "disagreements"):
            total[k] += sum(r[k] for r in mine)
    total["distinct_decisions"] = sum(len(v) for v in per_wf.values())
    agree = [r["store_agreement"] for r in rows if "store_agreement" in r]
    store = {"sets_compared": len(agree), "walks": sum(a["walks"] for a in agree), "requests": sum(a["requests"] for a in agree),
             "differences": sum(a["differences"] for a in agree), "request_count_mismatch": sum(a["requests"] != a["other_requests"] for a in agree),
             "first": [a["first"] for a in agree if a["differences"]][:3]}
    total["distinct_decisions_by_workflow"] = {w: len(v) for w, v in per_wf.items()}
    total["distinct_probe_decisions"] = sum(len(v) for v in probe_wf.values())
    total["distinct_probe_decisions_by_workflow"] = {w: len(v) for w, v in probe_wf.items()}
    bounds = upper_bounds(rows, per_wf)
    total["upper_bounds"] = bounds
    lines += ["", f"Total: {total['distinct_decisions']:,} distinct decisions (each decision once within its workflow, summed over workflows; the requests for a version number that does not exist are not counted here), "
              f"{total['requests']:,} requests, {total['situations']:,} situations, {total['walks']:,} walks, {total['disagreements']:,} disagreeing requests.",
              f"The request for the version number that does not exist (the newest plus one), counted on its own: {total['distinct_probe_decisions']:,} distinct decisions "
              "(" + ", ".join(f"{w} {n:,}" for w, n in total["distinct_probe_decisions_by_workflow"].items()) + ").", "",
              f"Store agreement: {store['sets_compared']} sets, {store['walks']:,} walks, {store['requests']:,} requests run on both stores: {store['differences']} differences, "
              f"{store['request_count_mismatch']} sets with different request counts."]
    lines += bound_lines(bounds)
    failed = [f"{r['workflow']} {r['set']}: {r['error']}" for r in rows if r.get("error")]
    nowalk = out / "sets_without_walks.json"
    lines += ["", "Sets with no walk (not run; the workflow has no second cycle back into its upload state, or no way back): " + ("; ".join(json.loads(nowalk.read_text())) if nowalk.exists() else "not recorded")]
    lines += ["", "Sets that stopped with an error (not counted above): " + ("; ".join(failed) if failed else "none")]
    bad = [f"{r['workflow']} {r['set']}: {r['disagreements']}" for r in rows if r["disagreements"]]
    lines += ["", "Sets with disagreements: " + ("; ".join(bad) if bad else "none"), f"Repositories: {sorted({r['repo'] for r in rows})}; run time of the jobs: {sum(r['seconds'] for r in rows):,.0f} s of CPU-bound work in total."]
    if problems:
        lines = ["**NOT A RESULT: " + str(len(problems)) + " sets are not clean (" + "; ".join(problems[:5]) + ")**", ""] + lines
    (out / "table.md").write_text("\n".join(lines) + "\n")
    if prov:
        lines += ["", provenance.describe(prov)]
        if prov["git"].get("dirty_files"):
            lines += ["Dirty files: " + ", ".join(prov["git"]["dirty_files"])]
    (out / "table.md").write_text("\n".join(lines) + "\n")
    summary = {"result": not problems, "problems": problems, "provenance": prov, "totals": dict(total), "store_agreement": store,
               "sets": [{k: v for k, v in r.items() if k not in ("decision_hashes", "probe_decision_hashes")} for r in rows]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv: list[str]) -> None:
    os.environ["STATEGATE_PATHS_CACHE"] = "off"  # a released result is made with every path set made afresh, as in a fresh clone
    args = list(argv)
    opt = {"--out": None, "--repo": "postgres", "--workers": "4", "--workflows": None, "--only": None, "--agree-every": "10", "--limit-walks": None, "--walks": None}
    for k in opt:
        if k in args:
            i = args.index(k)
            opt[k] = args[i + 1]
            del args[i : i + 2]
    resume, merge_only, diagnose = "--resume" in args, "--merge" in args, "--diagnose" in args
    out = Path(opt["--out"])
    if merge_only:
        print(merge(out, diagnose=diagnose)["totals"])
        return
    if opt["--repo"] == "postgres" and not os.environ.get("DATABASE_URL"):
        sys.exit("DATABASE_URL is not set")
    only = set(opt["--only"].split(",")) if opt["--only"] else None
    names = opt["--workflows"].split(",") if opt["--workflows"] else WORKFLOWS
    out.mkdir(parents=True, exist_ok=True)
    walks_dir = Path(opt["--walks"]) if opt["--walks"] else out / "walks"
    if not opt["--walks"]:  # the walks are made once, here, and every worker reads its set from the file
        rows = []
        for w in names:
            rows += walkfile.write(walks_dir, w, build_sets(w, only))
        (walks_dir / "manifest.json").write_text(json.dumps(rows, indent=1))
    rows = json.loads((walks_dir / "manifest.json").read_text())
    rows = [r for r in rows if r["workflow"] in names and (only is None or kind_of(r["set"]) in only)]
    empty = [f"{r['workflow']} {r['set']}" for r in rows if r["walks"] == 0]
    (out / "sets_without_walks.json").write_text(json.dumps(empty, indent=1))
    rows = [r for r in rows if r["walks"] > 0]
    if not resume and any((out / "sets").glob("*.json")):
        sys.exit(f"{out}/sets already holds set results: give --resume to use the ones made by this code from these walks, or an empty --out")
    jobs = []
    for r in rows:
        if resume and result_is_current(out / "sets" / r["file"], walks_dir, r["file"], opt["--repo"], int(opt["--agree-every"]), int(opt["--limit-walks"]) if opt["--limit-walks"] else None):
            continue
        size = sum(len(w["steps"]) + 1 for w in json.loads((walks_dir / r["file"]).read_bytes())["walks"])
        jobs.append((size, (r["workflow"], r["set"], opt["--repo"], int(opt["--agree-every"]), int(opt["--limit-walks"]) if opt["--limit-walks"] else None, str(walks_dir), str(out))))
    jobs.sort(key=lambda j: -j[0])  # largest first
    prov = provenance.collect()
    prov["walks"] = {"sets": len(rows), "walks": sum(r["walks"] for r in rows), "sha256": walkfile.manifest_hash(walks_dir), "directory": str(walks_dir),
                     "filters": {"only": sorted(only) if only else None, "workflows": names}}
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(provenance.describe(prov), flush=True)
    print(f"{len(jobs)} sets, {opt['--workers']} workers, repo {opt['--repo']}, out {out}", flush=True)
    t0, done = time.time(), 0
    with mp.get_context("spawn").Pool(int(opt["--workers"])) as pool:
        for r in pool.imap_unordered(job, [j for _, j in jobs]):
            done += 1
            sa = r.get("store_agreement", {})
            if r.get("error"):
                print(f"[{done}/{len(jobs)}] {r['workflow']} {r['set']}: ERROR {r['error']}", flush=True)
                continue
            print(f"[{done}/{len(jobs)} {time.time() - t0:.0f} s] {r['workflow']} {r['set']}: {r['requests']} requests, {r['decisions']} decisions, {r['disagreements']} disagreements, "
                  f"store differences {sa.get('differences', '-')}, {r['seconds']} s", flush=True)
    s = merge(out, prov, diagnose=diagnose)
    print(json.dumps(s["totals"]), json.dumps(s["store_agreement"]))


if __name__ == "__main__":
    main(sys.argv[1:])
