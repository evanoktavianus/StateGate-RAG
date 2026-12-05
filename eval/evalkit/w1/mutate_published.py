"""The published sample (`eval/results/published_sample`) on the current workflow files, and the survivors run on the further walk sets on several processes.

    python -m evalkit.w1.mutate_published <workflow> --seed N [--limit K] [--cache dir] [--json file] [--md file] [--new-walks [--workers N]] [--published FILE [--carry-over]]

The same analysis as `python -m evalkit.mutate` (`analyse` below is that function with two additions), so a result has the same form and `evalkit.coverage.scores` reads it.

`--published FILE` (a JSON object with `records`, the operator and description of every mutant of the published sample of this workflow) carries that sample over to the current workflow file:
each published mutant that is still a mutant of the file is kept, each one that no longer is one is replaced by one new mutant of the same operator (`carry_over_published`); the result's
`published_sample` says how many were kept, which no longer apply and what was drawn instead. With `--limit` equal to the size of the published sample the run is that sample; without
`--limit` (the whole population) it is only reported how the published sample sits in the population. `--workers N` (with `--new-walks`) runs the survivors on the further walk sets on N
processes (the same answers as one). `--carry-over` only prints the report (population, kept, no longer applies, drawn) and runs nothing.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

from .. import random_baseline
from ..coverage import provenance
from ..mutate import (DEFINITION, NOT_EXPRESSIBLE, OriginalDisagrees, clean_crash, differs, generate_mutants, key_of, load_mutant, score_of, stratified_sample, to_markdown)
from ..run import Run

REPS = 30


class PublishedMismatch(ValueError):
    """The published sample cannot be carried over unambiguously to the current workflow file."""


def carry_over_published(work: list[dict], published: list[dict], seed: int) -> tuple[list[dict], dict]:
    """The published sample on the current workflow file: every published mutant that is still a mutant of the file (the same operator and the same changed rule, before and
    after) is kept under its new hash; each one that is no longer a mutant of it is replaced by one new mutant of the same operator (any other operator when that one has no mutant
    left), drawn with `seed` from the mutants not yet in the sample, in the order of their hashes. Returns the sample and a report of what was kept, what no longer applies and
    what was drawn instead."""
    by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for m in work:
        by_key[(m["op"], m["desc"])].append(m)
    kept, gone, used = [], [], set()
    for r in published:
        found = by_key.get((r["op"], r["desc"]), [])
        if len(found) > 1:
            raise PublishedMismatch(f"the published mutant {r['op']}: {r['desc']} matches {len(found)} mutants of the current file")
        if not found:
            gone.append(r)
        elif found[0]["hash"] in used:
            raise PublishedMismatch(f"two published mutants match the same current mutant: {r['op']}: {r['desc']}")
        else:
            kept.append(found[0])
            used.add(found[0]["hash"])
    rng = random.Random(seed)
    drawn = []
    for r in gone:
        free = sorted((m for m in work if m["hash"] not in used), key=lambda m: m["hash"])
        same = [m for m in free if m["op"] == r["op"]]
        pick = rng.choice(same or free) if (same or free) else None
        if pick is None:
            continue
        used.add(pick["hash"])
        drawn.append({"replaces": {"op": r["op"], "desc": r["desc"]}, "op": pick["op"], "desc": pick["desc"], "hash": pick["hash"], "same_operator": bool(same)})
    sample = kept + [next(m for m in work if m["hash"] == d["hash"]) for d in drawn]
    report = {"published": len(published), "kept": len(kept), "no_longer_applies": [{"op": r["op"], "desc": r["desc"]} for r in gone], "drawn": drawn,
              "population_not_in_published": len({m["hash"] for m in work} - {m["hash"] for m in kept})}
    return sample, report


_KILL = None


def _init_kill(workflow: str) -> None:
    """In a worker process: the walk sets and the original's answers on them, made once (`evalkit.coverage.mutation.extra_kill_for`)."""
    global _KILL
    _KILL = __import__("evalkit.coverage.mutation", fromlist=["x"]).extra_kill_for(workflow)


def _kill_one(text: str) -> bool:
    return bool(_KILL(load_mutant(text)))


def _in_workers():
    """Stands for `extra_kill` when the survivors are run in worker processes: it says which sets they are run on, and is never called."""
    from ..coverage.mutation import DEFAULT_KINDS

    def kill(machine) -> bool:
        raise RuntimeError("the survivors are run in the worker processes")

    kill.sets = "suite sets without person moves: " + ", ".join(sorted(DEFAULT_KINDS))
    return kill


def loadable_mutants(workflow_path: Path) -> list[dict]:
    """The mutants of a workflow file; one the engine will not load is invalid (found before the sample is drawn, so a sample holds only mutants that can be judged)."""
    mutants = generate_mutants(workflow_path)
    for m in mutants:
        if m["status"] == "pending":
            try:
                load_mutant(m["text"])
            except Exception as e:
                m.update(status="invalid", why=str(e)[:200])
    return mutants


def analyse(workflow: str, seed: int = 0, limit: int | None = None, cache: Path | None = None, progress=None, extra_kill=None, published: list[dict] | None = None, kill_workers: int = 1, progress_kill=None) -> dict:
    """`published` (the records of the published sample of this workflow: operator and description of each mutant) makes the sample that sample on the current file, see `carry_over_published`;
    without a `limit` the whole population is run and the report only says how the published sample sits in it.
    `extra_kill(machine) -> bool`, if given, is asked about every judged mutant the suite does not kill: it runs the mutant on further walks (evalkit.coverage) and says whether any request differs. Those mutants count as killed too (`killed_by_new_walks`)."""
    t0 = time.time()
    base_run = Run(workflow, http=False).run()
    pool_run = Run(workflow, http=False, ps=base_run.ps, everyone=True).run()
    for what, run in (("the suite", base_run), ("the pool of every person", pool_run)):  # a mutant is judged against an original that agrees with the oracle, or not at all
        bad = [r for r in run.records if differs(r)]
        if bad or run.step_findings:
            raise OriginalDisagrees(f"the original workflow disagrees with the oracle on {what}: {len(bad)} requests, {len(run.step_findings)} steps")
    suite = {key_of(r) for r in base_run.records}
    ps = base_run.ps
    mutants = loadable_mutants(base_run.spec.workflow_path)
    work = [m for m in mutants if m["status"] not in ("invalid", "equivalent", "duplicate")]
    population = len(work)
    carried = None
    if published is not None:
        if limit and limit != len(published):
            raise PublishedMismatch(f"--limit {limit} is not the size of the published sample ({len(published)})")
        if limit and len(work) > limit:
            work, carried = carry_over_published(work, published, seed)
        else:
            carried = carry_over_published(work, published, seed)[1]
            carried["drawn"] = []  # the whole population is run: nothing is drawn
    elif limit and len(work) > limit:
        work = stratified_sample(work, limit, seed)
    cache = Path(cache) if cache else None
    cfile = (cache / f"{workflow}.json") if cache else None
    done = json.loads(cfile.read_text()) if cfile and cfile.exists() else {}
    salt = hashlib.md5(json.dumps([p.to_json() for p in ps.paths], sort_keys=True, default=str).encode()).hexdigest()[:10]  # a verdict is for these paths: other paths, other verdicts
    for n, m in enumerate(work, 1):
        ck = f"{m['hash']}:{salt}"
        if ck in done:
            m.update(done[ck])
            continue
        try:
            machine = load_mutant(m["text"])
        except Exception as e:
            m.update(status="invalid", why=str(e)[:200])
            done[ck] = {k: m[k] for k in ("status", "why")}
            continue
        try:
            run = Run(workflow, http=False, ps=ps, machine=machine, everyone=True).run()
            diff = sorted({key_of(r) for r in run.records if differs(r)})
            steps = run.step_findings
            res = {"status": "killed" if (diff or steps) else "survived", "differing": [list(k) for k in diff], "step_findings": steps, "requests": len(run.records)}
        except Exception as e:  # classed below: a crash kill if the unmutated workflow does not crash under the same harness, else a harness fault
            res = {"status": "crashed", "differing": [], "step_findings": [], "crash": f"{type(e).__name__}: {e}"[:200], "requests": 0}
        m.update(res)
        done[ck] = res
        if progress:
            progress(n, len(work), m)
    if cfile:
        cfile.parent.mkdir(parents=True, exist_ok=True)
        cfile.write_text(json.dumps(done))
    # the pool of requests, for the baseline
    pool = {key_of(r) for r in pool_run.records}
    pool_list = sorted(pool)
    suite_keys = suite & pool
    judged = [m for m in work if m["status"] in ("killed", "survived")]
    killed_by_suite = {}
    differing = {}
    for m in judged:
        d = {tuple(k) for k in m.get("differing", [])}
        for f in m.get("step_findings", []):  # a situation the mutant cannot reach differs in every request from it onward
            if "path" in f:
                d |= {k for k in pool if k[0] == f["path"] and k[1] >= f["index"]}
        differing[m["hash"]] = d
        killed_by_suite[m["hash"]] = bool(d & suite_keys) or (m["status"] == "killed" and not d)
    new_walks: dict[str, bool] = {}
    if extra_kill is not None:
        todo = [m for m in judged if not killed_by_suite[m["hash"]]]
        if kill_workers > 1 and todo:  # every survivor is run on the further walk sets by itself: the same answers as one process, on `kill_workers` processes
            import multiprocessing as mp

            with mp.get_context("spawn").Pool(min(kill_workers, len(todo)), initializer=_init_kill, initargs=(workflow,)) as pool:
                for n, (m, killed) in enumerate(zip(todo, pool.imap(_kill_one, [m["text"] for m in todo], chunksize=1)), 1):
                    new_walks[m["hash"]] = killed
                    killed_by_suite[m["hash"]] = killed
                    if progress_kill:
                        progress_kill(n, len(todo), m)
        else:
            for n, m in enumerate(todo, 1):
                new_walks[m["hash"]] = bool(extra_kill(load_mutant(m["text"])))
                killed_by_suite[m["hash"]] = new_walks[m["hash"]]
                if progress_kill:
                    progress_kill(n, len(todo), m)
    crashes = [m for m in work if m["status"] == "crashed"]
    clean_error = clean_crash(workflow, ps, base_run.spec.workflow_path) if crashes else None  # asked once: the unmutated workflow is the same for every mutant
    for m in crashes:
        m["crash_class"] = "harness_fault" if clean_error else "crash_kill"
    crash_kills = [m for m in crashes if m["crash_class"] == "crash_kill"]
    size = len(suite_keys)
    reps = random_baseline.repetitions(pool_list, size, {m["hash"]: differing[m["hash"]] for m in judged}, seed, REPS)
    for r in reps:  # a crash kill is killed by any request set: it counts as killed in every repetition of the baseline too
        r.update({m["hash"]: True for m in crash_kills})
    counted = judged + crash_kills  # the mutants in the denominator
    killed = {**killed_by_suite, **{m["hash"]: True for m in crash_kills}}
    ops = defaultdict(lambda: {"generated": 0, "invalid": 0, "equivalent": 0, "judged": 0, "crash_kills": 0, "harness_faults": 0, "killed": 0, "killed_by_suite": 0,
                               "denominator": 0, "survivors": []})
    for m in mutants:
        o = ops[m["op"]]
        o["generated"] += 1
        if m["status"] in ("invalid",):
            o["invalid"] += 1
        elif m["status"] in ("equivalent", "duplicate"):
            o["equivalent"] += 1
    for m in crashes:
        ops[m["op"]]["crash_kills" if m["crash_class"] == "crash_kill" else "harness_faults"] += 1
    for m in judged:
        o = ops[m["op"]]
        o["judged"] += 1
        o["killed_by_suite"] += killed_by_suite[m["hash"]]
        if m["status"] == "survived":
            o["survivors"].append(m["desc"])
    for op, o in ops.items():
        o["killed"] = o["killed_by_suite"] + o["crash_kills"]
        o["denominator"] = o["judged"] + o["crash_kills"]
        hs = [m["hash"] for m in counted if m["op"] == op]
        scores = [sum(r[h] for h in hs) / len(hs) for r in reps] if hs else []
        o["score"] = round(o["killed"] / o["denominator"], 3) if o["denominator"] else None
        o["baseline_mean"] = round(sum(scores) / len(scores), 3) if scores else None
        o["baseline_range"] = [round(min(scores), 3), round(max(scores), 3)] if scores else None
    records = [{"hash": m["hash"], "op": m["op"], "desc": m["desc"], "status": m["status"], "killed_by_suite": killed_by_suite.get(m["hash"], False),
                "killed_by_crash": m.get("crash_class") == "crash_kill", "killed": killed[m["hash"]], "killed_by_new_walks": new_walks.get(m["hash"], False)} for m in counted]
    s = score_of(records)
    total = {"generated": len(mutants), "invalid": sum(o["invalid"] for o in ops.values()), "equivalent": sum(o["equivalent"] for o in ops.values()),
             "judged": len(judged), "crash_kills": len(crash_kills), "harness_faults": len(crashes) - len(crash_kills),
             "killed_by_suite": sum(killed_by_suite.values()), "killed": s["killed"], "denominator": s["denominator"], "score": s["score"], "definition": DEFINITION}
    allscores = [sum(r[m["hash"]] for m in counted) / len(counted) for r in reps] if counted else []
    total["baseline_mean"] = round(sum(allscores) / len(allscores), 3) if allscores else None
    total["baseline_range"] = [round(min(allscores), 3), round(max(allscores), 3)] if allscores else None
    crashed = [{"hash": m["hash"], "op": m["op"], "desc": m["desc"], "crash": m.get("crash", ""), "crash_class": m["crash_class"]} for m in crashes]
    return {"records": records, "baseline_reps": [[h for h, v in r.items() if v] for r in reps], "sample_size": len(work), "total_mutants": len(mutants),
            "workflow": workflow, "seed": seed, "limit": limit, "seconds": round(time.time() - t0, 1), "suite_requests": size, "pool_requests": len(pool_list),
            "by_operator": dict(ops), "total": total, "not_expressible": NOT_EXPRESSIBLE,
            "survivors": [{"op": m["op"], "desc": m["desc"], "hash": m["hash"]} for m in judged if m["status"] == "survived"],
            "new_walks": extra_kill is not None, "killed_by_new_walks": sum(new_walks.values()), "crashed": crashed,
            "clean_run_crash": clean_error, "harness_faults": [c for c in crashed if c["crash_class"] == "harness_fault"],
            "new_walks_sets": getattr(extra_kill, "sets", None),
            "mutants_judged": len(judged), "sampled": bool(limit), "population": population, "published_sample": carried,
            "workflow_sha256": hashlib.sha256(Path(base_run.spec.workflow_path).read_bytes()).hexdigest(), "code_sha256": provenance.code_hash()["sha256"]}



def main(argv: list[str]) -> None:
    args = list(argv)
    opts = {"--seed": "0", "--limit": None, "--cache": None, "--json": None, "--md": None, "--published": None, "--workers": "1"}
    carry_only = "--carry-over" in args  # only report how the published sample (--published) sits on the current workflow file; nothing is run
    if carry_only:
        args.remove("--carry-over")
    new_walks = "--new-walks" in args  # also run the survivors on the walks of evalkit.coverage (repeated returns, wider cast, moves)
    if new_walks:
        args.remove("--new-walks")
    for k in list(opts):
        if k in args:
            i = args.index(k)
            opts[k] = args[i + 1]
            del args[i : i + 2]
    published = json.loads(Path(opts["--published"]).read_text())["records"] if opts["--published"] else None
    if carry_only:  # no run: how the published sample sits on the current file
        from ..worlds import load_spec

        work = [m for m in loadable_mutants(load_spec(args[0]).workflow_path) if m["status"] not in ("invalid", "equivalent", "duplicate")]
        _, rep = carry_over_published(work, published, int(opts["--seed"]))
        print(json.dumps({"workflow": args[0], "population": len(work), **rep}, indent=1))
        return
    t_start, units = time.time(), {"first": 0}
    res = analyse(args[0], int(opts["--seed"]), int(opts["--limit"]) if opts["--limit"] else None, opts["--cache"], published=published,
                  progress=lambda n, N, m: (units.update(first=N), print(f"  {n}/{N} {m['op']} {m['status']}\nPROGRESS {n}/{N} {time.time() - t_start:.0f}", flush=True))[0],
                  extra_kill=__import__("evalkit.coverage.mutation", fromlist=["x"]).extra_kill_for(args[0]) if new_walks and int(opts["--workers"]) <= 1 else _in_workers() if new_walks else None,
                  kill_workers=int(opts["--workers"]) if new_walks else 1,
                  progress_kill=lambda n, N, m: print(f"PROGRESS {units['first'] + n}/{units['first'] + N} {time.time() - t_start:.0f}", flush=True))  # one count over both parts
    text = to_markdown(res)
    print(text)
    if opts["--json"]:
        Path(opts["--json"]).write_text(json.dumps(res, indent=1))
    if opts["--md"]:
        Path(opts["--md"]).write_text(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
