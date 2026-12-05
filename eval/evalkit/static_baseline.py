"""A state-blind access-control baseline, scored on the stored request grids. No engine run, no model call.

A state-blind policy gives each person class of a workflow file one fixed outcome for every state of the document: refuse, serve the newest version (as the unrestricted run
serves it), or serve one fixed version number k (served only: a request that names another version gets nothing). It cannot depend on the state, so it cannot serve the version as of a state. Only read requests count (list, open, open version,
the three searches, and the agent tools); actions are guarded transitions, not reads.

    python -m evalkit.static_baseline [--out eval/results/runs/static_baseline/static.json] [--md table.md]

Also writes `numbers` (the flat dotted keys of `STATIC_KEYS.md`) into the result and `numbers.csv` next to it.

For every read request the stored grid has the oracle's answer (`want`), and the stored run with the access check switched off has what an allow-everything policy returns
(`got`). A policy that serves the newest version returns that second answer for the class's requests; one that refuses returns nothing; one that serves version k returns the
same documents at version k (a document with fewer than k versions returns nothing); a request that names a version (`get_version`, `tool_get_version`) gets the
document only if it names k, nothing otherwise. Each outcome is scored exactly as the grid scores a request (`Run._record`): a wrongful
allow (something returned that the oracle does not allow), a wrongful denial (something the oracle allows is missing) and a wrong version (the right document at another
version; it counts in the other two as well, as in the grid).

Policies, per (workflow file, person class):
  permissive                             serve the newest version if the oracle lets the class open the document in some situation
  restrictive                            serve the newest version only if the oracle lets the class open the document in every situation
  best state-blind (allow or deny only)  refuse or serve the newest version, whichever gives the fewer failed requests over the class's reads
  best state-blind                       per class, the fixed outcome with the fewest failed requests: refuse, the newest version, or version k for every k that occurs in
                                         the workflow's grid. Chosen with hindsight of the oracle, so it is a lower bound for policies that give each class one fixed outcome,
                                         not for access control in general. Ties: the newest version, then refusal, then the lowest k. The run stops if any class fails
                                         more requests than under the allow-or-deny version.
The class opens the document, in the oracle's terms, when the `get` request of its situation wants it.
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .numbers_out import Numbers, slug, write_csv
from .paths import WORKFLOWS

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "eval" / "results" / "runs"
from .run import READ  # noqa: E402  (every read channel of the grid)
ALLOW_DENY = "best state-blind (allow or deny only)"
BEST = "best state-blind"
POLICIES = ("permissive", "restrictive", ALLOW_DENY, BEST)


def load(path: Path):
    if path.exists():
        return json.loads(path.read_text())
    return json.loads(gzip.open(path.with_name(path.name + ".gz"), "rt", encoding="utf-8").read())


def score(want, got) -> tuple[bool, bool, bool]:
    """(wrongful allow, wrongful denial, wrong version), as `Run._record` computes them."""
    w, g = {tuple(x) for x in want}, {tuple(x) for x in got}
    wrong_version = any(d == d2 and v != v2 for d, v in g - w for d2, v2 in w - g)
    return bool(g - w), bool(w - g), wrong_version


VERSION_CHANNELS = ("get_version", "tool_get_version")  # the request names a version


def serve_version(got, k: int, channel: str = "get") -> list:
    """What a policy that serves only version k returns where the unrestricted run returns `got`.
    A request that names a version (`get_version`, `tool_get_version`): the document at version k if the request names k, nothing for any other version.
    Every other request (list, get, searches): the unrestricted run returns the newest version v, and the policy returns the document at version k if it has one (k <= v)."""
    if channel in VERSION_CHANNELS:
        return [[d, v] for d, v in got if v == k]
    return [[d, k] for d, v in got if k <= v]


def grid(workflow: str) -> tuple[list[dict], list[dict]]:
    d = RUNS / ("e1" if workflow == WORKFLOWS[0] else "e2")
    own, off = load(d / f"{workflow}.json")["records"], load(d / f"{workflow}.baseline.json")["records"]
    key = lambda r: (r["path"], r["index"], r["class"], r["person"], r["channel"], str(r["target"]))
    assert [key(r) for r in own] == [key(r) for r in off] and all(a["want"] == b["want"] for a, b in zip(own, off)), f"{workflow}: the two runs do not line up"
    pairs = [(a, b) for a, b in zip(own, off) if a["channel"] in READ]
    return [a for a, _ in pairs], [b for _, b in pairs]


def tally(rows: list[tuple[bool, bool, bool]]) -> dict:
    return {"requests": len(rows), "wrongful_allow": sum(r[0] for r in rows), "wrongful_denial": sum(r[1] for r in rows), "wrong_version": sum(r[2] for r in rows),
            "failed_requests": sum(r[0] or r[1] for r in rows)}


def outcome_name(o) -> str:
    return "refuse" if o is False else "newest" if o is True else f"version {o}"


def returned(outcome, off_got, channel: str = "get"):
    """What one fixed outcome returns for a request: True = the newest version (what the unrestricted run returns), False = nothing, an int = only that version."""
    return off_got if outcome is True else [] if outcome is False else serve_version(off_got, outcome, channel)


def best_outcome(own: list[dict], off: list[dict], idx: list[int], ks: list[int]) -> tuple[object, int]:
    """The fixed outcome of one class with the fewest failed requests, and its number of failed requests. Candidates in the order of the tie-break."""
    cands = [True, False, *ks]  # a list, not dict keys: True == 1 and False == 0 would merge with versions 1 and 0
    fails = [sum(score(own[i]["want"], returned(o, off[i]["got"], own[i]["channel"]))[:2] != (False, False) for i in idx) for o in cands]
    j = min(range(len(cands)), key=lambda j: fails[j])  # the first of equal values: newest, refuse, then the lowest k
    return cands[j], fails[j]


def _requests(workflow: str) -> tuple[list[dict], int]:
    """The read requests of one workflow from the two stored files alone, with their own reader of the files (no code shared with `grid`, `load` or `best_outcome`): each request of the
    access-control run is joined to the same request of the filter-off run by its key, not by position. Returns the requests and the highest version number that appears anywhere
    (answers and requested versions). A request is {class, person, channel, target, requested (the version it names, or None), want, newest}: `want` is the oracle's answer and
    `newest` what the unrestricted run returned."""
    import os

    def read(path: str):
        if os.path.exists(path):
            return json.load(open(path, encoding="utf-8"))
        return json.load(gzip.open(path + ".gz", "rt", encoding="utf-8"))

    folder = os.path.join(str(RUNS), "e1" if os.path.exists(os.path.join(str(RUNS), "e1", workflow + ".json")) or os.path.exists(os.path.join(str(RUNS), "e1", workflow + ".json.gz")) else "e2")
    with_filter, without = read(os.path.join(folder, workflow + ".json"))["records"], read(os.path.join(folder, workflow + ".baseline.json"))["records"]
    key = lambda r: (r["path"], r["index"], r["class"], r["person"], r["channel"], str(r["target"]))
    other: dict = {}
    for r in without:
        assert key(r) not in other, f"{workflow}: duplicate request {key(r)}"
        other[key(r)] = r
    out, top = [], 1
    for r in with_filter:
        if r["channel"] not in READ:
            continue
        o = other[key(r)]
        assert o["want"] == r["want"], f"{workflow}: the two runs disagree on the oracle's answer for {key(r)}"
        target = str(r["target"])
        asked = int(target.rsplit("@", 1)[1]) if r["channel"] in VERSION_CHANNELS and "@" in target else None
        want, newest = frozenset(map(tuple, r["want"])), frozenset(map(tuple, o["got"]))
        out.append({"path": r["path"], "index": r["index"], "state": r["state"], "class": r["class"], "person": r["person"], "channel": r["channel"], "target": target, "requested": asked, "want": want, "newest": newest})
        top = max([top, *[v for _, v in (*want, *newest)], *([asked] if asked else [])])
    return out, top


def _answer(request: dict, outcome, rule: str) -> frozenset:
    """What a fixed outcome returns for a request, written from the definitions: `newest` returns what the unrestricted run returned; `refuse` nothing; an integer k serves only version k.
    A request that names version j: with `refuse_other` it is answered (as the unrestricted run answered it) only if j == k, otherwise nothing; with `serve_unrestricted` it is answered
    as the unrestricted run answered it; with `newest_only_k_le_v` the document at version k is returned if k <= the version the unrestricted run returned. Any other request returns
    each document at version k if the unrestricted run returned it at version k or higher."""
    if outcome == "newest":
        return request["newest"]
    if outcome == "refuse":
        return frozenset()
    if request["requested"] is not None:
        if rule == "refuse_other":
            return request["newest"] if request["requested"] == outcome else frozenset()
        if rule == "serve_unrestricted":
            return request["newest"]
    return frozenset((d, outcome) for d, v in request["newest"] if v >= outcome)


GROUPINGS = {"class": lambda r: (r["class"],), "class x channel": lambda r: (r["class"], r["channel"]), "person": lambda r: (r["class"], r["person"]),
             "person x channel": lambda r: (r["class"], r["person"], r["channel"]), "person x document x channel x named version": lambda r: (r["class"], r["person"], r["channel"], r["target"])}


def lattice(workflow: str, rule: str = "refuse_other") -> dict:
    """Failed read requests of the best state-blind policy at every grain, from the coarsest to the finest. A state-blind policy gives one fixed answer to every request of a group, whatever
    the state of the document. Two sets of fixed answers: `fixed outcomes` (refuse, the newest version, or one version k, as above) and `any fixed answer` (the single most frequent
    oracle answer of the group, which is the least any state-blind policy can fail on that group). Groups: the person class, the class and the channel, the person, the person and the
    channel, and the person, the document, the channel and the version the request names (the finest grouping that uses no state). The best answer of each group is chosen with the
    oracle's answers in hand."""
    requests, top = _requests(workflow)
    out: dict = {"reads": len(requests)}
    for name, group in GROUPINGS.items():
        groups: dict = defaultdict(list)
        for r in requests:
            groups[group(r)].append(r)
        fixed = anyfix = either = 0
        for rs in groups.values():
            f = min(sum(_answer(r, o, rule) != r["want"] for r in rs) for o in ("newest", "refuse", *range(1, top + 1)))
            a = len(rs) - max(Counter(r["want"] for r in rs).values())
            fixed, anyfix, either = fixed + f, anyfix + a, either + min(f, a)
        out[name] = {"groups": len(groups), "fixed_outcomes": fixed, "any_fixed_answer": anyfix, "either": either}
    return out


def recount(workflow: str, rule: str = "refuse_other") -> dict:
    """The best fixed outcome per person class, counted from the stored files with their own reader and their own rules (`_requests`, `_answer`); it checks `one_workflow`'s
    class-level result, not the choice of version rule."""
    requests, top = _requests(workflow)
    groups: dict = defaultdict(list)
    for r in requests:
        groups[r["class"]].append(r)
    return {c: min(sum(_answer(r, o, rule) != r["want"] for r in rs) for o in ("newest", "refuse", *range(1, top + 1))) for c, rs in groups.items()}


def one_workflow(workflow: str) -> dict:
    own, off = grid(workflow)
    by_class: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(own):
        by_class[r["class"]].append(i)
    opens = {c: [bool(own[i]["want"]) for i in idx if own[i]["channel"] == "get"] for c, idx in by_class.items()}
    versions = {c: {tuple(map(tuple, own[i]["want"])) for i in idx if own[i]["channel"] == "get"} for c, idx in by_class.items()}
    ks = sorted({v for r in (*own, *off) for _, v in (*r["want"], *r["got"])})  # every version number that occurs
    decision = {"permissive": {}, "restrictive": {}, ALLOW_DENY: {}, BEST: {}}
    choices, improved = {}, {}
    for c, idx in by_class.items():
        decision["permissive"][c] = any(opens[c])
        decision["restrictive"][c] = all(opens[c])
        ad_fails = {allow: sum(score(own[i]["want"], off[i]["got"] if allow else [])[:2] != (False, False) for i in idx) for allow in (True, False)}
        decision[ALLOW_DENY][c] = ad_fails[True] <= ad_fails[False]  # a tie allows: the newest version at least serves a reader
        decision[BEST][c], best_fails = best_outcome(own, off, idx, ks)
        ad_best = ad_fails[decision[ALLOW_DENY][c]]
        assert best_fails <= ad_best, f"{workflow}, class {c}: the best fixed outcome fails {best_fails} requests, the allow-or-deny best {ad_best}"
        choices[c] = {"outcome": outcome_name(decision[BEST][c]), "failed_requests": best_fails, "requests": len(idx), "allow_or_deny_failed_requests": ad_best}
        if best_fails < ad_best:
            improved[c] = {"from": ad_best, "to": best_fails, "outcome": outcome_name(decision[BEST][c])}
    recounted = recount(workflow)
    assert {c: x["failed_requests"] for c, x in choices.items()} == recounted, f"{workflow}: the best outcome per class disagrees with the independent recount"
    out = {"read_requests": len(own), "classes": len(by_class)}
    out["stategate"] = tally([score(r["want"], r["got"]) for r in own])
    for p in POLICIES:
        out[p] = tally([score(own[i]["want"], returned(decision[p][own[i]["class"]], off[i]["got"], own[i]["channel"])) for i in range(len(own))])
        out[p]["classes_allowed"] = sum(decision[p][c] is not False for c in by_class)
    out["best_state_blind_choices"] = choices
    out["best_state_blind_choice_counts"] = {n: sum(v["outcome"] == n for v in choices.values()) for n in sorted({v["outcome"] for v in choices.values()})}
    out["classes_better_than_allow_or_deny"] = improved
    changing = [c for c in by_class if len(set(opens[c])) > 1]  # opens in some situations and not in others
    changing_any = [c for c in by_class if len(versions[c]) > 1]  # the answer to `get` differs between situations (opened or not, or which version)
    out["classes_whose_access_changes"] = len(changing)
    out["classes_whose_access_or_version_changes"] = len(changing_any)
    out["share_changes"] = round(len(changing) / len(by_class), 3)
    out["share_changes_access_or_version"] = round(len(changing_any) / len(by_class), 3)
    return out


POLICY_KEYS = {"stategate": "stategate", "permissive": "permissive", "restrictive": "restrictive", ALLOW_DENY: "best_state_blind_allow_or_deny", BEST: "best_state_blind"}
TALLY = ("requests", "wrongful_allow", "wrongful_denial", "wrong_version", "failed_requests")
RELATIONS = {"same-org owning-unit": "owning_unit", "same-org other-unit": "same_org_other_unit", "other-org other-unit": "other_org", "no-org no-unit": "no_org"}


def asker_relation(person_class: str) -> str:
    """The relation of the asker to the owning unit that a person class names: its first words, with the author counted as in the owning unit."""
    for prefix, name in RELATIONS.items():
        if person_class.startswith(prefix) or person_class.startswith("author " + prefix):
            return name
    raise ValueError(f"the person class {person_class!r} names no relation to the owning unit")


def leak_by_asker_unit() -> dict:
    """Without access control, the share of requests whose answer holds something the oracle does not allow (the grid's `leak` flag of the filter-off run), by the asker's relation to the
    owning unit, over every request of the grids (`all_requests`: actions and creations included) and over the read requests only (`reads`). {scope: {relation: [leaking requests, requests]}}."""
    out = {scope: {name: [0, 0] for name in RELATIONS.values()} for scope in ("all_requests", "reads")}
    for w in WORKFLOWS:
        d = RUNS / ("e1" if w == WORKFLOWS[0] else "e2")
        for r in load(d / f"{w}.baseline.json")["records"]:
            for scope in ("all_requests", "reads"):
                if scope == "all_requests" or r["channel"] in READ:
                    cell = out[scope][asker_relation(r["class"])]
                    cell[0] += bool(r["leak"])
                    cell[1] += 1
    return out


def numbers(res: dict) -> Numbers:
    """Every count of the state-blind baseline under a stable key (`STATIC_KEYS.md`), for all workflow files together (`all`) and for each, from the result `main` builds."""
    nums = Numbers()
    nums.put("static.sanity_checks.passed", res["sanity_checks"]["passed"])
    nums.put("static.sanity_checks.n_problems", len(res["sanity_checks"]["problems"]))
    for rule, n in res["other_definitions_of_serving_version_k"].items():
        nums.put(f"static.other_definitions_of_serving_version_k.{rule}.failed_requests", n)
    for scope, v in {"all": res["all"], **res["workflows"]}.items():
        base = f"static.{scope}"
        nums.put(f"{base}.read_requests", v["read_requests"])
        nums.put(f"{base}.classes", v["classes"])
        nums.put(f"{base}.classes_whose_access_changes", v["classes_whose_access_changes"])
        nums.put(f"{base}.classes_whose_access_or_version_changes", v["classes_whose_access_or_version_changes"])
        nums.put(f"{base}.share_classes_whose_access_changes", v["share_changes"])
        nums.put(f"{base}.share_classes_whose_access_or_version_changes", v["share_changes_access_or_version"])
        nums.put(f"{base}.classes_better_than_allow_or_deny", v["classes_better_than_allow_or_deny"] if scope == "all" else len(v["classes_better_than_allow_or_deny"]))
        for p, name in POLICY_KEYS.items():
            for f in TALLY:
                nums.put(f"{base}.policy.{name}.{f}", v[p][f])
            nums.put_ratio(f"{base}.policy.{name}.share_failed", v[p]["failed_requests"], v[p]["requests"])
            if p != "stategate":
                nums.put(f"{base}.policy.{name}.classes_allowed", v[p]["classes_allowed"])
        for outcome, n in v["best_state_blind_choice_counts"].items():
            nums.put(f"{base}.best_state_blind_choice.{slug(outcome)}", n)
    for scope, v in res["lattice"].items():
        nums.put(f"static.lattice.{scope}.n_reads", v["reads"])
        for g in GROUPINGS:
            for f in ("groups", "fixed_outcomes", "any_fixed_answer", "either"):
                nums.put(f"static.lattice.{scope}.{slug(g)}.{f}", v[g][f])
            nums.put_ratio(f"static.lattice.{scope}.{slug(g)}.share_either", v[g]["either"], v["reads"])
    for scope, rel in res["leak_by_asker_unit"].items():
        for name, (leaks, n) in rel.items():
            nums.put(f"static.leak_by_asker_unit.{scope}.{name}.leaking_requests", leaks)
            nums.put(f"static.leak_by_asker_unit.{scope}.{name}.requests", n)
            nums.put_ratio(f"static.leak_by_asker_unit.{scope}.{name}.share_leaking", leaks, n)
        shares = [k / n for k, n in rel.values() if n]
        nums.put(f"static.leak_by_asker_unit.{scope}.min_share", min(shares) if shares else None, "no requests")
        nums.put(f"static.leak_by_asker_unit.{scope}.max_share", max(shares) if shares else None, "no requests")
    return nums


def main(argv: list[str]) -> int:
    args = dict(zip(argv[::2], argv[1::2]))
    res = {"workflows": {w: one_workflow(w) for w in WORKFLOWS}}
    total = {"read_requests": sum(v["read_requests"] for v in res["workflows"].values()), "classes": sum(v["classes"] for v in res["workflows"].values())}
    for p in ("stategate", *POLICIES):
        total[p] = {k: sum(v[p][k] for v in res["workflows"].values()) for k in res["workflows"][WORKFLOWS[0]][p]}
    for k in ("classes_whose_access_changes", "classes_whose_access_or_version_changes"):
        total[k] = sum(v[k] for v in res["workflows"].values())
    total["share_changes"] = round(total["classes_whose_access_changes"] / total["classes"], 3)
    total["share_changes_access_or_version"] = round(total["classes_whose_access_or_version_changes"] / total["classes"], 3)
    total["best_state_blind_choice_counts"] = {n: sum(v["best_state_blind_choice_counts"].get(n, 0) for v in res["workflows"].values()) for n in sorted({n for v in res["workflows"].values() for n in v["best_state_blind_choice_counts"]})}
    total["classes_better_than_allow_or_deny"] = sum(len(v["classes_better_than_allow_or_deny"]) for v in res["workflows"].values())
    res["all"] = total
    res["other_definitions_of_serving_version_k"] = {rule: sum(sum(recount(w, rule).values()) for w in WORKFLOWS) for rule in ("serve_unrestricted", "newest_only_k_le_v")}
    res["lattice"] = {w: lattice(w) for w in WORKFLOWS}
    res["lattice"]["all"] = {"reads": sum(v["reads"] for v in res["lattice"].values())}
    for g in GROUPINGS:
        res["lattice"]["all"][g] = {k: sum(res["lattice"][w][g][k] for w in WORKFLOWS) for k in ("groups", "fixed_outcomes", "any_fixed_answer", "either")}
    res["strongest_state_blind_policy"] = "the better of a fixed outcome and a fixed answer per person, document, channel and named version (the finest grouping, field `either`): the least any state-blind policy can fail"
    res["rule_used"] = "refuse_other: a policy that serves version k refuses a request that names another version j (the strongest baseline)"
    res["leak_by_asker_unit"] = leak_by_asker_unit()
    bad = []
    for name, v in [*res["workflows"].items(), ("all", total)]:
        if v["stategate"]["failed_requests"] or v["stategate"]["wrong_version"]:
            bad.append(f"{name}: StateGate has errors {v['stategate']}")
        for p in ("permissive", "restrictive", ALLOW_DENY):
            if v[BEST]["failed_requests"] > v[p]["failed_requests"]:
                bad.append(f"{name}: {BEST} ({v[BEST]['failed_requests']}) has more failed requests than {p} ({v[p]['failed_requests']})")
    res["sanity_checks"] = {"passed": not bad, "problems": bad}
    out = Path(args.get("--out", RUNS / "static_baseline" / "static.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    res["numbers"] = numbers(res)
    out.write_text(json.dumps(res, indent=1))
    write_csv(out.with_name("numbers.csv"), res["numbers"])
    lines = ["| workflow | read requests | classes | classes whose access changes | " + " | ".join(f"{p}: allow / denial / version" for p in (*POLICIES, "stategate")) + " | failed requests: allow-or-deny best → best fixed outcome | outcomes picked |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in [*res["workflows"].items(), ("All", total)]:
        cells = [f"{v[p]['wrongful_allow']} / {v[p]['wrongful_denial']} / {v[p]['wrong_version']}" for p in (*POLICIES, "stategate")]
        picked = ", ".join(f"{n}: {c}" for n, c in v["best_state_blind_choice_counts"].items())
        lines.append(f"| {name} | {v['read_requests']:,} | {v['classes']} | {v['classes_whose_access_changes']} ({v['share_changes']:.0%}) | " + " | ".join(cells)
                     + f" | {v[ALLOW_DENY]['failed_requests']:,} → {v[BEST]['failed_requests']:,} | {picked} |")
    text = "\n".join(lines)
    if "--md" in args:
        Path(args["--md"]).write_text(text + "\n")
    print(text)
    for name, v in res["workflows"].items():
        for c, x in v["classes_better_than_allow_or_deny"].items():
            print(f"better than allow-or-deny: {name}, class {c}: {x['from']} → {x['to']} failed requests ({x['outcome']})")
    print("state-blind lattice, failed read requests over all workflows (fixed outcomes / any fixed answer / the better of the two per group):")
    for g in GROUPINGS:
        a = res["lattice"]["all"][g]
        print(f"  {g:44} {a['groups']:6} groups  {a['fixed_outcomes']:6} / {a['any_fixed_answer']:6} / {a['either']:6}")
    print("sanity checks:", "passed" if not bad else "FAILED\n  " + "\n  ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
