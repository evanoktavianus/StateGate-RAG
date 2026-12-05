"""Runs the mutants that survived the standard suite on the coverage walks, split into jobs that can run on many processes or machines.

A job is one mutant on one slice of one set of walks; a set with more than `SLICE_WALKS` walks is cut into slices (walk `i` is in slice `i` modulo the number of
slices). For every slice there is also a job without a mutant, the original workflow. Every person of the cast is asked. The merge decides (see `kill.verdict`): a slice
kills a mutant if the mutant has a request that differs from the oracle or refuses a step the original accepts; a mutant is killed if any slice kills it; a slice
on which the original itself disagrees with the oracle, or on which a surviving mutant was asked another number of requests than the original, stops the merge.

    python -m evalkit.coverage.survivors list  --walks DIR [--all] [--only kinds] --verdicts FILE                       number of jobs
    python -m evalkit.coverage.survivors run   --walks DIR [--all] [--only kinds] --verdicts FILE [--shard I/N] [--workers W] --out FILE
    python -m evalkit.coverage.survivors merge --walks DIR [--all] [--only kinds] --verdicts FILE [--partial] --out FILE SHARD.json ...
    python -m evalkit.coverage.survivors table MERGED.json                                              the table of a complete merge
    python -m evalkit.coverage.survivors scores --merged MERGED.json --verdicts FILE [--runs DIR]       the raw score and the score without the equivalent mutants (see `scores`)

A merge is complete only if it covers every set with walks of the manifest (no `--only` that leaves any out, in particular the person-move sets) and was run with `--all`;
otherwise `merge` refuses unless `--partial` is given, and the file it writes says `complete: false`, `all`, `kinds` and the sets left out. `table` refuses an incomplete merge.

`DIR` holds the walk files and `manifest.json` that `evalkit.coverage.final` writes. `--verdicts FILE` (required) lists the mutants to run, `{workflow: {hash: {verdict, desc}}}`: the published
survivors are in `eval/results/survivor_verdicts.json`. Without `--all` the ones whose verdict is `equivalent` are left out; with it every mutant listed is run. `--only` limits the set kinds (standard, returns, mixed, variants, moves); the default is all of them. Sets with
no walk are not jobs.

The jobs are listed in one fixed order (workflow, mutant, set file, slice; the original first). `--shard I/N` takes the jobs whose position is I modulo N, so the N shards
together run every job exactly once. `merge` reads the N shard files and refuses to write a result if a shard is missing or repeated, if the shards disagree about N, about
`--all` or `--only`, or about the hash of the walk files (one hash over the whole manifest, the bytes of every file checked), if a job is missing, repeated or not expected,
if any job ended in an error, or in the two cases above.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

from .. import mutate
from ..worlds import load_spec
from . import provenance, walkfile, verdicts as verdicts_mod
from .final import kind_of
from .kill import RequestCountDiffers, summarise, verdict
from .suite import make_run

SLICE_WALKS = 20  # a set with more walks than this is cut into slices of about this many


class MergeError(Exception):
    pass


# ── the jobs ──
def manifest(walks_dir: Path) -> list[dict]:
    return json.loads((Path(walks_dir) / "manifest.json").read_text())


def slices_of(walks: int) -> int:
    return max(1, -(-walks // SLICE_WALKS))


def jobs(walks_dir: Path, every: bool = False, kinds: set[str] | None = None, verdicts: dict | None = None) -> list[dict]:
    """Every job, in the fixed order: [{id, workflow, hash (None: the original), file, set, slice: [k, m]}]."""
    if verdicts is None:
        raise ValueError("the list of mutants to run is required")
    rows = manifest(walks_dir)
    out = []
    for wf in sorted(verdicts):
        mutants = sorted(h for h, v in verdicts[wf].items() if every or v["verdict"] != "equivalent")
        if not mutants:
            continue
        files = sorted((r["file"], r["set"], r["walks"]) for r in rows if r["workflow"] == wf and r["walks"] > 0 and (kinds is None or kind_of(r["set"]) in kinds))
        for h in [None, *mutants]:
            for f, s, n in files:
                m = slices_of(n)
                for k in range(m):
                    out.append({"id": f"{wf}:{h or 'original'}:{f}:{k}/{m}", "workflow": wf, "hash": h, "file": f, "set": s, "slice": [k, m]})
    return out


def shard_of(all_jobs: list[dict], index: int, count: int) -> list[dict]:
    return [j for i, j in enumerate(all_jobs) if i % count == index]


# ── one job ──
_TEXTS: dict[str, dict[str, str]] = {}


def run_job(walks_dir: Path, rows: dict[str, dict], job: dict) -> dict:
    t0 = time.time()
    try:
        data = (Path(walks_dir) / job["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != rows[job["file"]]["sha256"]:
            raise ValueError(f"{job['file']} differs from the manifest")
        wf = job["workflow"]
        machine = None
        if job["hash"] is not None:
            if wf not in _TEXTS:
                _TEXTS[wf] = {m["hash"]: m["text"] for m in mutate.generate_mutants(load_spec(wf).workflow_path) if "hash" in m}
            machine = mutate.load_mutant(_TEXTS[wf][job["hash"]])
        cs = walkfile.from_json(json.loads(data))
        k, m = job["slice"]
        run = make_run(wf, cs, cs.walks[k::m], everyone=True, fast=machine is not None, **({"machine": machine} if machine else {})).run()
        return {"id": job["id"], **summarise(run), "seconds": round(time.time() - t0, 2)}
    except Exception as e:  # noqa: BLE001 - an error is the job's result; merge refuses to count it
        return {"id": job["id"], "error": f"{type(e).__name__}: {e}"[:300], "seconds": round(time.time() - t0, 2)}


def _worker(args: tuple) -> dict:
    return run_job(*args)


def _line(n: int, total: int, r: dict) -> str:
    what = "error " + r["error"] if "error" in r else ("differs" if r["bad"] or r["step_findings"] else "same")
    return f"[{n}/{total}] {r['id']}: {what} ({r['seconds']} s)"


def progress_line(line: str, total: int, t_start: float) -> str:
    """`PROGRESS n/N seconds`, the line a job guard reads, for the line `[n/N] ...` that `run` reports when a job ends."""
    return f"PROGRESS {line[1:line.index('/')]}/{total} {time.time() - t_start:.0f}"


def run(walks_dir: Path, mine: list[dict], workers: int = 1, progress=print) -> list[dict]:
    rows = {r["file"]: r for r in manifest(walks_dir)}
    tasks = [(walks_dir, rows, j) for j in mine]
    out = []
    if workers > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(workers) as pool:
            for r in pool.imap_unordered(_worker, tasks):
                out.append(r)
                progress(_line(len(out), len(tasks), r))
    else:
        for t in tasks:
            r = _worker(t)
            out.append(r)
            progress(_line(len(out), len(tasks), r))
    return out


# ── the shard file and the merge ──
def verdicts_hash(verdicts: dict) -> str:
    """The hash of the list of mutants a run was asked to run (`{workflow: {hash: {...}}}`)."""
    plain = {wf: {h: {k: v for k, v in e.items() if k != "independent"} for h, e in d.items()} for wf, d in verdicts.items()}  # an independent judgment does not change which mutants a run is for
    return hashlib.sha256(json.dumps(plain, sort_keys=True).encode()).hexdigest()


def shard_file(walks_hash: str, index: int, count: int, results: list[dict], every: bool, kinds: set[str] | None, verdicts_sha256: str, code_sha256: str) -> dict:
    return {"shard": index, "of": count, "walk_set_sha256": walks_hash, "verdicts_sha256": verdicts_sha256, "code_sha256": code_sha256, "all": every, "kinds": sorted(kinds) if kinds else None, "results": results}


def left_out(rows: list[dict], kinds: set[str] | None) -> list[str]:
    """The sets with walks that a run limited to `kinds` does not cover."""
    return sorted(f"{r['workflow']} {r['set']}" for r in rows if r["walks"] > 0 and kinds is not None and kind_of(r["set"]) not in kinds)


def merge_shards(shards: list[dict], expected: list[dict], walks_hash: str, verdicts: dict, every: bool, kinds: set[str] | None,
                 rows: list[dict], partial: bool = False) -> dict:
    """The combined result, or `MergeError`. `expected` is the full job list (`jobs`); `rows` the manifest (to say what a limited run leaves out)."""
    if not shards:
        raise MergeError("no shard files")
    count = {s["of"] for s in shards}
    if len(count) != 1:
        raise MergeError(f"the shards were made for different numbers of shards: {sorted(count)}")
    n = count.pop()
    seen = [s["shard"] for s in shards]
    if sorted(seen) != list(range(n)):
        missing = sorted(set(range(n)) - set(seen))
        raise MergeError(f"shards missing: {missing}" if missing else f"a shard is given twice: {sorted(x for x in seen if seen.count(x) > 1)}")
    for s in shards:
        if bool(s["all"]) != every or (set(s["kinds"]) if s["kinds"] else None) != kinds:
            raise MergeError(f"shard {s['shard']} was run with --all {bool(s['all'])} and --only {s['kinds']}, the merge with --all {every} and --only {sorted(kinds) if kinds else None}")
    codes = {s.get("code_sha256") for s in shards}
    if len(codes) != 1 or None in codes:
        raise MergeError("the shards were not all made by the same code")
    vh = verdicts_hash(verdicts)
    if {s.get("verdicts_sha256") for s in shards} != {vh}:
        raise MergeError("the shards were not all made for the list of mutants this merge is given")
    bad = sorted({s["walk_set_sha256"] for s in shards} | {walks_hash})
    if len(bad) != 1:
        raise MergeError(f"the shards and the walk files do not have the same walk-set hash: {bad}")
    got: dict[str, dict] = {}
    for s in shards:
        for r in s["results"]:
            if r["id"] in got:
                raise MergeError(f"job {r['id']} is in more than one shard")
            got[r["id"]] = r
    want = {j["id"] for j in expected}
    if want - set(got):
        raise MergeError(f"{len(want - set(got))} jobs missing, first: {sorted(want - set(got))[0]}")
    if set(got) - want:
        raise MergeError(f"{len(set(got) - want)} jobs that were not expected, first: {sorted(set(got) - want)[0]}")
    errors = [r for r in got.values() if "error" in r]
    if errors:
        raise MergeError(f"{len(errors)} jobs ended in an error, first: {errors[0]['id']}: {errors[0]['error']}")
    original = {(j["file"], tuple(j["slice"])): got[j["id"]] for j in expected if j["hash"] is None}
    unclean = sorted(f"{f} slice {k[0]}/{k[1]}: {r['bad']} requests, {r['step_findings']} steps, first {r['first'][:1]}" for (f, k), r in original.items() if r["bad"] or r["step_findings"])
    if unclean:
        raise MergeError(f"the original workflow disagrees with the oracle on {len(unclean)} slices, so no mutant is counted on them: " + "; ".join(unclean[:5]))
    mutants: dict[str, dict] = {}
    for j in expected:
        if j["hash"] is None:
            continue
        m = mutants.setdefault(f"{j['workflow']}:{j['hash']}", {"workflow": j["workflow"], "hash": j["hash"], "killed": False, "killed_by": [], "jobs": 0})
        m["jobs"] += 1
        where = f"{j['file']} slice {j['slice'][0]}/{j['slice'][1]}"
        if (j["file"], tuple(j["slice"])) not in original:
            raise MergeError(f"there is no job of the original workflow for {where}")
        try:
            v = verdict(original[(j["file"], tuple(j["slice"]))], got[j["id"]], where)
        except RequestCountDiffers as e:
            raise MergeError(f"{j['id']}: {e}") from e
        if v == "killed":
            m["killed"] = True
            m["killed_by"].append(f"{j['set']} {j['slice'][0]}/{j['slice'][1]}")
    for m in mutants.values():
        v = verdicts[m["workflow"]][m["hash"]]
        m["verdict_before"], m["desc"] = v["verdict"], v["desc"]
    out_sets = left_out(rows, kinds)
    complete = every and not out_sets
    if not complete and not partial:
        raise MergeError("this merge is not complete (" + ("not run with --all; " if not every else "") + (f"{len(out_sets)} sets with walks left out by --only, e.g. {out_sets[0]}; " if out_sets else "") + "give --partial to write it as a partial result)")
    return {"walk_set_sha256": walks_hash, "verdicts_sha256": vh, "code_sha256": next(iter(codes)), "shards": n, "jobs": len(got), "mutants": mutants, "killed": sum(m["killed"] for m in mutants.values()),
            "mutants_total": len(mutants), "requests": sum(r.get("requests", 0) for r in got.values()),
            "all": every, "kinds": sorted(kinds) if kinds else None, "left_out_sets": out_sets, "complete": complete}


def table(merged: dict) -> str:
    """The table of a complete merge: per workflow, the mutants run and the ones killed on the full sets. Refuses a partial merge."""
    if not merged.get("complete"):
        raise MergeError(f"this merge is partial (all={merged.get('all')}, kinds={merged.get('kinds')}, {len(merged.get('left_out_sets') or [])} sets left out): it is not a result")
    rows = {}
    for m in merged["mutants"].values():
        r = rows.setdefault(m["workflow"], {"mutants": 0, "killed": 0})
        r["mutants"] += 1
        r["killed"] += m["killed"]
    lines = ["| workflow | mutants | killed on the full sets |", "|---|---|---|"]
    lines += [f"| {w} | {r['mutants']} | {r['killed']} |" for w, r in sorted(rows.items())]
    lines.append(f"| all | {sum(r['mutants'] for r in rows.values())} | {sum(r['killed'] for r in rows.values())} |")
    return "\n".join(lines) + f"\n\nFull sets (every set with walks, person moves included), {merged['jobs']} jobs, walk hash {merged['walk_set_sha256'][:16]}."


# ── command line ──
def _opts(args: list[str]) -> dict:
    o = {"--walks": None, "--out": None, "--only": None, "--shard": None, "--workers": "1", "--verdicts": None}
    rest = []
    i = 0
    while i < len(args):
        if args[i] in o:
            o[args[i]] = args[i + 1]
            i += 2
        elif args[i] in ("--all", "--partial"):
            o[args[i]] = True
            i += 1
        else:
            rest.append(args[i])
            i += 1
    o["rest"] = rest
    return o


def main(argv: list[str]) -> None:
    if argv and argv[0] == "scores":
        from . import scores

        sys.exit(scores.main(argv[1:]))
    cmd, o = argv[0], _opts(argv[1:])
    if cmd == "table":  # needs the merged file only, no walk files
        if len(o["rest"]) != 1:
            sys.exit("table needs one argument: the merged file (MERGED.json)")
        try:
            print(table(json.loads(Path(o["rest"][0]).read_text())))
        except MergeError as e:
            sys.exit(str(e))
        return
    if cmd not in ("list", "run", "merge"):
        sys.exit(f"unknown command {cmd!r}: list, run, merge, table or scores")
    if not o["--walks"]:
        sys.exit(f"{cmd} needs --walks DIR: the walk files and manifest.json that evalkit.coverage.final writes")
    every = bool(o.get("--all"))
    kinds = set(o["--only"].split(",")) if o["--only"] else None
    walks = Path(o["--walks"])
    if cmd in ("list", "run", "merge") and not o["--verdicts"]:
        sys.exit("--verdicts FILE is required: the list of the mutants to run ({workflow: {hash: {verdict, desc}}}); the stored survivors are in eval/results/survivor_verdicts.json")
    verdicts = json.loads(Path(o["--verdicts"]).read_text()) if o["--verdicts"] else {}  # {workflow: {hash: {verdict, desc}}}: the mutants to run
    if cmd in ("list", "run", "merge"):
        verdicts_mod.require_current(verdicts)  # a list made for other workflow files names mutants that do not exist
    all_jobs = jobs(walks, every, kinds, verdicts)
    if cmd == "list":
        mutant_jobs = [j for j in all_jobs if j["hash"] is not None]
        print(f"{len(all_jobs)} jobs: {len(mutant_jobs)} of {len({(j['workflow'], j['hash']) for j in mutant_jobs})} mutants, {len(all_jobs) - len(mutant_jobs)} of the original")
        return
    if cmd == "run":
        index, count = (int(x) for x in o["--shard"].split("/")) if o["--shard"] else (0, 1)
        mine = shard_of(all_jobs, index, count)
        print(f"shard {index}/{count}: {len(mine)} of {len(all_jobs)} jobs", flush=True)
        t_start = time.time()
        results = run(walks, mine, int(o["--workers"]), lambda m: print(m, "\n" + progress_line(m, len(mine), t_start), flush=True))
        Path(o["--out"]).write_text(json.dumps(shard_file(walkfile.manifest_hash(walks), index, count, results, every, kinds, verdicts_hash(verdicts), provenance.code_hash()["sha256"]), indent=1))
        print(f"{sum('error' in r for r in results)} errors")
        return
    if cmd == "merge":
        shards = [json.loads(Path(p).read_text()) for p in o["rest"]]
        res = merge_shards(shards, all_jobs, walkfile.manifest_hash(walks), verdicts, every, kinds, manifest(walks), bool(o.get("--partial")))
        Path(o["--out"]).write_text(json.dumps(res, indent=1, sort_keys=True))
        for m in sorted(res["mutants"].values(), key=lambda m: (m["workflow"], m["hash"])):
            print(f"{'KILLED  ' if m['killed'] else 'SURVIVES'} {m['workflow']} {m['hash']} [{m['verdict_before']}] {m['desc']}  by {m['killed_by'][:4]}")
        print(f"{res['killed']} of {res['mutants_total']} mutants killed; {res['jobs']} jobs, {res['shards']} shards, {res['requests']:,} requests; "
              + ("COMPLETE: all mutants, every set with walks" if res["complete"] else f"PARTIAL: all={res['all']}, kinds={res['kinds']}, {len(res['left_out_sets'])} sets left out"))
        return


if __name__ == "__main__":
    main(sys.argv[1:])
