"""Mutation analysis of a workflow policy.

The policy (the YAML) is mutated, never the engine: one mutant per application site of each operator. Each mutant is written to a temporary
directory and loaded; one that does not load is "invalid, discarded". The request grid (`evalkit.run`) is run against the mutant with the
oracle left on the ORIGINAL policy; a mutant is killed if any answer differs. The grid is run over every person of the cast (the pool); the
suite is the one-per-person-class grid, and a random baseline draws request sets of the suite's size from the pool, 30 times.
The score is counted one way (`DEFINITION`, `score_of`), here, in evalkit.report and in evalkit.coverage.scores: a run that crashed on a mutant is a kill only
when the same harness on the unmutated workflow does not crash; otherwise it is a harness fault, left out of the score, listed and counted.

    python -m evalkit.mutate <workflow> --seed N [--limit K] [--cache dir] [--json file] [--md file] [--new-walks]
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import yaml

from docflow import Machine
from docflow.stores.workflow_definitions import _Loader

from . import paths as paths_mod
from . import random_baseline
from .coverage import provenance
from .run import Run

REPS = 30
EXTRA_WHO = ("public", "everyone", "unit", "organization")
VALUE_TERMS = ("position", "group", "assigned", "role")


DEFINITION = ("mutation score = killed / denominator, where denominator = judged (a run that ended: killed or survived) + crash kills, and killed = killed by "
              "the suite + crash kills. A run that crashed on a mutant is a crash kill only if the same harness on the unmutated workflow does not crash, so "
              "the mutant caused the crash; a crash that also happens on the unmutated workflow is a harness fault: left out of the score, listed and counted.")


def score_of(records: list[dict], crashed: list[dict] | None = None) -> dict:
    """The one count of the mutation score (DEFINITION) over the records of a mutation file: each record is a mutant in the denominator, killed when
    `killed` is true (a file written before crashes were classed has `killed_by_suite` only, and no crash in it may be unclassed)."""
    if any("crash_class" not in c for c in crashed or []):
        raise SystemExit("the mutation file has crashes that are not classed as crash kills or harness faults: run evalkit.mutate again")
    killed = sum(bool(r["killed"] if "killed" in r else r["killed_by_suite"]) for r in records)
    return {"killed": killed, "denominator": len(records), "score": round(killed / len(records), 3) if records else None}


def clean_crash(workflow: str, ps, workflow_path) -> str | None:
    """The error of the same harness run as a mutant's (the same paths, every person, a machine passed in) on the UNMUTATED workflow, or None when it does not crash."""
    try:
        Run(workflow, http=False, ps=ps, machine=load_mutant(Path(workflow_path).read_text(encoding="utf-8")), everyone=True).run()
    except Exception as e:
        return f"{type(e).__name__}: {e}"[:200]
    return None


class OriginalDisagrees(Exception):
    """The original workflow disagrees with the oracle: no mutant can be judged against it."""


def key_of(r: dict) -> tuple:
    return (r["path"], r["index"], r["person"], r["channel"], str(r["target"]))


def differs(r: dict) -> bool:
    return (not r["agree"]) or bool(r.get("existence_leak")) or r.get("guidance_ok") is False or r.get("state_ok") is False


def _list(x):
    return list(x) if isinstance(x, list) else [x]


def _terms(who):
    """Every term of a who value, descending into `all`: (container list, index) pairs are not needed, so yields the dicts/strings with a path."""
    def walk(node, path):
        if isinstance(node, list):
            for i, t in enumerate(node):
                yield from walk(t, path + (i,))
        else:
            yield path, node
            if isinstance(node, dict) and "all" in node:
                yield from walk(node["all"], path + ("all",))
    yield from walk(who, ())


def _used(raw: dict) -> dict[str, list]:
    """The values of each value-term the workflow uses anywhere, for swaps."""
    out = defaultdict(set)
    def scan(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in VALUE_TERMS and isinstance(v, (str, list)):
                    out[k].update(_list(v))
                scan(v)
        elif isinstance(x, list):
            for v in x:
                scan(v)
    scan(raw.get("states"))
    scan(raw.get("create"))
    for st in (raw.get("states") or {}).values():
        for t in ((st or {}).get("on") or {}).values():
            for n in (t or {}).get("assign") or {}:
                out["assigned"].add(n)
    return {k: sorted(v) for k, v in out.items()}


def sites(raw: dict):
    """Yields (operator, description, mutate) where mutate(copy_of_raw) edits it in place."""
    states = raw.get("states") or {}
    names = list(states)
    used = _used(raw)
    attrs = {k: (v or {}).get("values") for k, v in (raw.get("attributes") or {}).items()}

    def rule_list(r, s):
        return r["states"][s].setdefault("access", [])

    for s, st in states.items():
        st = st or {}
        rules = st.get("access") or []
        for i, rule in enumerate(rules):
            tag = f"{s}.access[{i}]"
            who = _list(rule.get("who", []))
            # widen who
            for extra in EXTRA_WHO:
                if extra not in who:
                    yield "widen_who", f"{tag}: add {extra}", (lambda r, s=s, i=i, e=extra: r["states"][s]["access"][i].__setitem__("who", _list(r["states"][s]["access"][i]["who"]) + [e]))
            # narrow who
            if len(who) >= 2:
                for j, t in enumerate(who):
                    yield "narrow_who", f"{tag}: remove term {j} ({json.dumps(t)})", (lambda r, s=s, i=i, j=j: _del(r["states"][s]["access"][i], "who", j))
            # swap a value
            for path, t in _terms(rule.get("who", [])):
                if isinstance(t, dict):
                    for k in VALUE_TERMS:
                        if k in t and isinstance(t[k], str):
                            for other in used.get(k, []):
                                if other != t[k]:
                                    yield "swap", f"{tag}: {k} {t[k]} -> {other}", (lambda r, s=s, i=i, p=path, k=k, o=other: _node(r["states"][s]["access"][i]["who"], p).__setitem__(k, o))
                elif t in ("unit", "organization"):
                    other = "organization" if t == "unit" else "unit"
                    yield "swap", f"{tag}: {t} -> {other}", (lambda r, s=s, i=i, p=path, o=other: _put(r["states"][s]["access"][i], "who", p, o))
            # flip role
            if "role" in rule:
                for new in ("none", "viewer", "editor", "contributor"):
                    if new != rule["role"]:
                        yield "flip_role", f"{tag}: role {rule['role']} -> {new}", (lambda r, s=s, i=i, n=new: r["states"][s]["access"][i].__setitem__("role", n))
            # change version
            options = ["latest", "nothing"] + [{"from": n} for n in names]
            for field in ("serve", "find"):
                if field in rule:
                    for o in options:
                        if o != rule[field]:
                            yield "change_version", f"{tag}: {field} {json.dumps(rule[field])} -> {json.dumps(o)}", (lambda r, s=s, i=i, f=field, o=o: r["states"][s]["access"][i].__setitem__(f, copy.deepcopy(o)))
                elif field == "find":
                    for o in options:
                        if o != rule.get("serve"):
                            yield "change_version", f"{tag}: find (absent, = serve) -> {json.dumps(o)}", (lambda r, s=s, i=i, o=o: r["states"][s]["access"][i].__setitem__("find", copy.deepcopy(o)))
            # drop rule, condition
            yield "drop_rule", f"{tag}: delete", (lambda r, s=s, i=i: r["states"][s]["access"].pop(i))
            if "when" in rule:
                yield "condition", f"{tag}: remove when {json.dumps(rule['when'])}", (lambda r, s=s, i=i: r["states"][s]["access"][i].pop("when"))
                for name, val in rule["when"].items():
                    pool = attrs.get(name) or _choices(raw, name)
                    for other in pool or []:
                        if other != val:
                            yield "condition", f"{tag}: when {name}={val} -> {other}", (lambda r, s=s, i=i, n=name, o=other: r["states"][s]["access"][i]["when"].__setitem__(n, o))
        for i in range(len(rules) - 1):
            yield "reorder_rules", f"{s}.access: swap {i} and {i+1}", (lambda r, s=s, i=i: _swap(r["states"][s]["access"], i))
        # transitions
        on = st.get("on") or {}
        for a, t in on.items():
            tag = f"{s}.on.{a}"
            if not isinstance(t, dict):
                continue
            if "by" in t:
                yield "transition_guard", f"{tag}: remove by", (lambda r, s=s, a=a: r["states"][s]["on"][a].pop("by"))
                yield "transition_guard", f"{tag}: widen by to anyone", (lambda r, s=s, a=a: r["states"][s]["on"][a].__setitem__("by", "anyone"))
                by = _list(t["by"])
                if len(by) >= 2:
                    for j in range(len(by)):
                        yield "transition_guard", f"{tag}: narrow by, remove term {j}", (lambda r, s=s, a=a, j=j: _del(r["states"][s]["on"][a], "by", j))
                elif by != ["author"]:
                    yield "transition_guard", f"{tag}: narrow by to author", (lambda r, s=s, a=a: r["states"][s]["on"][a].__setitem__("by", "author"))
            if "requires" in t:
                yield "transition_guard", f"{tag}: remove requires", (lambda r, s=s, a=a: r["states"][s]["on"][a].pop("requires"))
            for n, rule in (t.get("assign") or {}).items():
                if isinstance(rule, dict) and "min" in rule:
                    yield "transition_guard", f"{tag}: remove assign.{n}.min", (lambda r, s=s, a=a, n=n: r["states"][s]["on"][a]["assign"][n].pop("min"))
            if "to" in t and "event" not in t:
                for o in names:
                    if o != t["to"]:
                        yield "wrong_target", f"{tag}: to {t['to']} -> {o}", (lambda r, s=s, a=a, o=o: r["states"][s]["on"][a].__setitem__("to", o))
        # upload
        if "upload" in on:
            yield "upload", f"{s}: remove upload", (lambda r, s=s: r["states"][s]["on"].pop("upload"))
        elif on is not None:
            yield "upload", f"{s}: add upload", (lambda r, s=s: r["states"][s].setdefault("on", {}).__setitem__("upload", {"to": s, "by": "author"}))
    yield "default_flip", "default_access", (lambda r: r.__setitem__("default_access", "own" if r.get("default_access", "deny") == "deny" else "deny"))


def _choices(raw: dict, name: str) -> list:
    for st in (raw.get("states") or {}).values():
        for t in ((st or {}).get("on") or {}).values():
            if isinstance(t, dict) and name in (t.get("choose") or {}):
                return list(t["choose"][name])
    return []


def _node(who, path):
    for p in path[:-1]:
        who = who[p] if not isinstance(who, dict) or p != "all" else who["all"]
    return who[path[-1]] if isinstance(who, list) else who


def _put(rule, field, path, value):
    who = rule[field]
    if not isinstance(who, list):
        rule[field] = value
        return
    node = who
    for p in path[:-1]:
        node = node[p] if p != "all" else node["all"]
    node[path[-1]] = value


def _del(d, field, j):
    v = _list(d[field])
    del v[j]
    d[field] = v


def _swap(lst, i):
    lst[i], lst[i + 1] = lst[i + 1], lst[i]


NOT_EXPRESSIBLE = ["negate: the language has no 'everyone except X' term, so the operator has no application site (skipped, stated here)"]


def dump(raw: dict) -> str:
    return yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)


def load_raw(path: Path) -> dict:
    return yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)


def generate_mutants(workflow_path: Path) -> list[dict]:
    raw = load_raw(workflow_path)
    base = dump(raw)
    out, seen = [], {}
    for op, desc, fn in sites(raw):
        m = copy.deepcopy(raw)
        try:
            fn(m)
            text = dump(m)
        except Exception as e:  # a site that cannot be applied
            out.append({"op": op, "desc": desc, "status": "invalid", "why": f"site not applicable: {e}"})
            continue
        h = hashlib.sha256(text.encode()).hexdigest()[:16]
        rec = {"op": op, "desc": desc, "hash": h, "text": text}
        if text == base:
            rec["status"] = "equivalent"
            rec["why"] = "the mutated policy is identical to the original"
        elif h in seen:
            rec["status"] = "duplicate"
            rec["why"] = f"same policy as {seen[h]}"
        else:
            seen[h] = desc
            rec["status"] = "pending"
        out.append(rec)
    return out


def load_mutant(text: str):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "mutant.yml"
        p.write_text(text, encoding="utf-8")
        return Machine.load(p)


def stratified_sample(work: list[dict], k: int, seed: int) -> list[dict]:
    """k mutants, spread over the operators in proportion to their number (largest remainder), but at least one from every operator while k allows; drawn with `seed`."""
    rng = random.Random(seed)
    by_op: dict[str, list[dict]] = defaultdict(list)
    for m in work:
        by_op[m["op"]].append(m)
    ops = sorted(by_op)
    quota = {o: len(by_op[o]) * k / len(work) for o in ops}
    take = {o: int(quota[o]) for o in ops}
    for o in sorted(ops, key=lambda o: (-(quota[o] - take[o]), o))[: k - sum(take.values())]:
        take[o] += 1
    if k >= len(ops):  # the floor of one: moved from the operators with the most surplus over their share
        for o in [o for o in ops if take[o] == 0]:
            donor = max((d for d in ops if take[d] > 1), key=lambda d: (take[d] - quota[d], d))
            take[donor] -= 1
            take[o] = 1
    out = []
    for o in ops:
        out += rng.sample(by_op[o], take[o])
    return out


def analyse(workflow: str, seed: int = 0, limit: int | None = None, cache: Path | None = None, progress=None, extra_kill=None) -> dict:
    """`extra_kill(machine) -> bool`, if given, is asked about every judged mutant the suite does not kill: it runs the mutant on further walks (evalkit.coverage) and says whether any request differs. Those mutants count as killed too (`killed_by_new_walks`)."""
    t0 = time.time()
    base_run = Run(workflow, http=False).run()
    pool_run = Run(workflow, http=False, ps=base_run.ps, everyone=True).run()
    for what, run in (("the suite", base_run), ("the pool of every person", pool_run)):  # a mutant is judged against an original that agrees with the oracle, or not at all
        bad = [r for r in run.records if differs(r)]
        if bad or run.step_findings:
            raise OriginalDisagrees(f"the original workflow disagrees with the oracle on {what}: {len(bad)} requests, {len(run.step_findings)} steps")
    suite = {key_of(r) for r in base_run.records}
    ps = base_run.ps
    mutants = generate_mutants(base_run.spec.workflow_path)
    for m in mutants:  # a mutant the engine will not load is invalid; found before the sample is drawn, so the sample holds only mutants that can be judged
        if m["status"] == "pending":
            try:
                load_mutant(m["text"])
            except Exception as e:
                m.update(status="invalid", why=str(e)[:200])
    work = [m for m in mutants if m["status"] not in ("invalid", "equivalent", "duplicate")]
    population = len(work)
    if limit and len(work) > limit:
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
        for m in judged:
            if not killed_by_suite[m["hash"]]:
                new_walks[m["hash"]] = bool(extra_kill(load_mutant(m["text"])))
                killed_by_suite[m["hash"]] = new_walks[m["hash"]]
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
            "mutants_judged": len(judged), "sampled": bool(limit), "population": population,
            "workflow_sha256": hashlib.sha256(Path(base_run.spec.workflow_path).read_bytes()).hexdigest(), "code_sha256": provenance.code_hash()["sha256"]}


def to_markdown(r: dict) -> str:
    t = r["total"]
    out = [f"### {r['workflow']}" + (f" (a sample of {r['sample_size']} of {r['total_mutants']} mutants, seed {r['seed']})" if r["sampled"] else ""), "",
           f"seed {r['seed']}, limit {r['limit']}, {r['seconds']} s; suite {r['suite_requests']} requests (one person per class), pool {r['pool_requests']} requests (every person of the cast).", "",
           "| operator | generated | invalid | equivalent | judged | crash kills | harness faults | killed by the suite | killed | denominator | mutation score | random baseline mean | baseline range |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for op, o in sorted(r["by_operator"].items()):
        out.append(f"| {op} | {o['generated']} | {o['invalid']} | {o['equivalent']} | {o['judged']} | {o['crash_kills']} | {o['harness_faults']} | {o['killed_by_suite']} | {o['killed']} | {o['denominator']} | {o['score']} | {o['baseline_mean']} | {o['baseline_range']} |")
    out.append(f"| **all** | {t['generated']} | {t['invalid']} | {t['equivalent']} | {t['judged']} | {t['crash_kills']} | {t['harness_faults']} | {t['killed_by_suite']} | {t['killed']} | {t['denominator']} | {t['score']} | {t['baseline_mean']} | {t['baseline_range']} |")
    out += ["", DEFINITION + " Judged = valid mutants not identical to the original whose run ended. A survivor is counted as non-equivalent until a person says otherwise (so the score is a lower bound). Equivalent here = the mutated YAML is identical to the original or to an earlier mutant.", "",
            "Survivors (survived the full pool; each needs a human look):", ""]
    out += [f"- {s['op']}: {s['desc']}" for s in r["survivors"]] or ["- none"]
    if r.get("new_walks"):
        out += ["", f"Also killed on the coverage suite sets ({r.get('new_walks_sets') or 'not named'}; these are not the full sets: the person-move sets are run by `evalkit.coverage.survivors`): {r.get('killed_by_new_walks', 0)}"]
    crashed = r.get("crashed") or []
    kills = [c for c in crashed if c.get("crash_class") == "crash_kill"]
    faults = [c for c in crashed if c.get("crash_class") != "crash_kill"]
    out += ["", f"Runs that crashed on the mutant while the unmutated workflow does not (crash kills, in the score): {len(kills)}"] + [f"- {c['op']}: {c['desc']}: {c['crash']}" for c in kills]
    out += ["", f"Runs that crashed on the mutant and on the unmutated workflow too (harness faults, left out of the score): {len(faults)}"] + [f"- {c['op']}: {c['desc']}: {c['crash']}" for c in faults]
    if r.get("clean_run_crash"):
        out += [f"The unmutated workflow under the same harness: {r['clean_run_crash']}"]
    out += ["", "Not expressible: " + "; ".join(r["not_expressible"])]
    return "\n".join(out)


def main(argv: list[str]) -> None:
    args = list(argv)
    opts = {"--seed": "0", "--limit": None, "--cache": None, "--json": None, "--md": None}
    new_walks = "--new-walks" in args  # also run the survivors on the walks of evalkit.coverage (repeated returns, wider cast, moves)
    if new_walks:
        args.remove("--new-walks")
    for k in list(opts):
        if k in args:
            i = args.index(k)
            opts[k] = args[i + 1]
            del args[i : i + 2]
    res = analyse(args[0], int(opts["--seed"]), int(opts["--limit"]) if opts["--limit"] else None, opts["--cache"],
                  progress=lambda n, N, m: print(f"  {n}/{N} {m['op']} {m['status']}", file=sys.stderr),
                  extra_kill=__import__("evalkit.coverage.mutation", fromlist=["x"]).extra_kill_for(args[0]) if new_walks else None)
    text = to_markdown(res)
    print(text)
    if opts["--json"]:
        Path(opts["--json"]).write_text(json.dumps(res, indent=1))
    if opts["--md"]:
        Path(opts["--md"]).write_text(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
