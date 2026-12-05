"""Bounded search, with the separately written oracle (eval/evalkit/oracle), for a situation in which a mutated workflow file gives a
different answer than the original one.

usage (from the repository root, PYTHONPATH=src:eval):
    python -m evalkit.equiv_search <workflow> <out.json> [--moves N] [--cap NODES] [--mutants h1,h2,...] [--wider] [--slot-combos N]
    python -m evalkit.equiv_search summarize <record.json> <out.json> ...     the stored record: per mutant searched, its workflow, hash, set,
                                                                               whether it is a claim of eval/results/survivor_verdicts.json or a
                                                                               control, the situations and capped creations of the run that searched
                                                                               it, and the result

The mutants are made again from the workflow file by every set of the mutation run (`evalkit.mutation_tables.SETS`: the sample from the
operators of `evalkit.mutate`, the sets S1, S2 and S2E from `evalkit.mutate_more`) and named by their hash.

Beside the histories (below), these are compared:
  creation   the creation is compared too: every creation input of the bound is tried on the original and on each mutant that edits the
             file outside a state (create, attributes, initial). The inputs of the bound are made from the original's `create`; the inputs made the same way from a
             mutant's `create` (its pool of people, its min, max and odd) are tried as well, for the comparison only (no history follows them).
  creators   people of any unit that a mutant's `create.by` allows to create and the original's does not (up to two, chosen to differ) create
             a document for the first author, for the creation comparison only.
             A creation difference counts when one file accepts and the other refuses, or both accept into different initial states; when
             both refuse for different reasons it is kept as a difference in the reason only.
  probes     in every situation, the inputs made the same way from a mutant's own action (its pool, min, max, odd, requirement type) are
             tried on both files as well, for the comparison only (no history follows them).
  probes are made from every combination over the slots (no limit of 12), since no history follows them.
  --cap N    in the search of one creation, once N situations have been taken from its queue no new situation is added; the situations
             queued by then are still taken and compared, so a creation that reaches the cap compares N situations and those queued before
             it stopped adding (the record names the value `queue_closes_after_situations_per_creation`; default 6000).
  --slot-combos N  at most N combinations over the slots for the inputs that drive histories (default 12).
  --wider    a wider bound: a slot that allows three people without needing three or an odd number is
             also filled with three people, and a slot that needs at least three is also filled with four (an even number).
  The stored record eval/results/equivalence_search.json was made with --moves 1 --cap 20000, without --wider and with 12
             combinations (its `bound`).

What is searched, per workflow:
  cast       a synthetic cast, the product of: unit (U1 = the document's unit, U2, none), organization (O1 = the workspace's, O2, none),
             one position or none (every position the workflow names, and every value an attribute compared with a position may take),
             groups (none, each group the workflow names or a document's group may take; for groups named together, both), and a workspace
             role (none or viewer). These people are on top of the slots: anyone of the cast can be named where the rules allow.
  creation   every combination of: the author (two people of U1/O1 the creation allows: with and without a workspace role), the values of
             each attribute (all allowed values, or a small set: a group g1 and `none`, units U1 and U2, the post `kepala_bagian`), each
             slot filled with one of up to three people of the allowed pool chosen to differ as much as possible, a pair, and, where the
             slot needs three or an odd number, two triples and one five; `invited`: nobody or one person.
  history    breadth-first over every action of the state (actors: everyone the `by` covers, at most four, slot holders and the author
             first), every option of a choice, every slot input as above, valid signatures, outside events, uploads, and person moves
             (the author, the slot holders and the invited: unit, organization, positions or groups changed to another value of the
             cast's domains), at most N moves per history (default 1). Situations are merged when every answer the oracle can give from
             them onwards is the same (state; the newest version and the version as of each state, as ranks; choices; slots; the
             approvals and votes of the current round; the cast of the people who can move; moves used).
  compared   in every situation, for each mutant that changes the current state's access rules: every person's opened version,
             found version and (when either is not nothing) guidance; for each mutant that changes the state's actions: the oracle's
             decision on every action tried there by every actor with every input.
  difference a mutant shows a difference (`found`) when, in some situation, a person's answers differ, or an action or a creation that
             one file accepts the other refuses, or both accept it into another state or version. When both refuse for different reasons
             (an accepted decision of the oracle carries no reason: `oracle.doc.YES`) and nothing else differs, the mutant shows a difference in the reason of a refusal only (`found_reason_only`), kept apart.
  actors     the actors of a state are taken under the original and under every mutant of the run that is still without a difference,
             so the situations searched can depend on which mutants a run holds.
"""

from __future__ import annotations

import copy
import itertools
import json
import re
import sys
import time
from collections import deque
from pathlib import Path

import yaml

from evalkit import mutate, mutate_more as MM, mutation_tables
from evalkit.oracle import who as W
from evalkit.oracle.doc import Cast, Doc, Person, version_sha
from evalkit.oracle.policy import Loader, counts_people, from_dict, load_policy

STATE_IN_DESC = re.compile(r"(?:^|[\s:])([A-Za-z_][A-Za-z0-9_]*)\.(access|on)\b")
UNITS = ("U1", "U2", None)
ORGS = ("O1", "O2", None)
MOVE_UNITS = ("U1", "U2", "U3", None)
DOC_GROUPS = ("g1",)  # the group a document is made for; `none` is tried as well
POSTS = ("kepala_bagian",)


# ── the workflow's words ──
def terms_of(policy) -> tuple[set, set]:
    pos, grp = set(), set()

    def walk(t):
        if isinstance(t, list):
            for x in t:
                walk(x)
        elif isinstance(t, dict):
            for k, v in t.items():
                if k == "position":
                    pos.update(str(x).lower() for x in (v if isinstance(v, list) else [v]))
                elif k == "group":
                    grp.update(str(x).lower() for x in (v if isinstance(v, list) else [v]))
                elif k == "all":
                    walk(v)
                elif k in ("from", "except", "by", "who"):
                    walk(v)
    for s in policy.states:
        for r in policy.access_rules(s):
            walk(r.get("who"))
        for t in policy.actions(s).values():
            walk((t or {}).get("by"))
            for a in ((t or {}).get("assign") or {}).values():
                walk(a.get("from")); walk(a.get("except"))
    if policy.create:
        walk(policy.create.get("by"))
        for a in (policy.create.get("assign") or {}).values():
            walk(a.get("from")); walk(a.get("except"))
    return pos, grp


def make_cast(policy) -> tuple[dict, dict]:
    pos, grp = terms_of(policy)
    positions = sorted(pos | set(POSTS if "recipient_post" in policy.attributes else ()))
    groups = sorted(grp | set(DOC_GROUPS if "group" in policy.attributes else ()) | ({"g2"} if "group" in policy.attributes else set()))
    group_opts = [()] + [(g,) for g in groups]
    if len(grp) >= 2:
        group_opts += [tuple(sorted(grp))]
    people, members = {}, {}
    n = 0
    for unit, org, p, g, role in itertools.product(UNITS, ORGS, [()] + [(x,) for x in positions], group_opts, (None, "viewer")):
        n += 1
        pid = f"p{n:03d}"
        people[pid] = {"unit": unit, "org": org, "positions": list(p), "groups": list(g)}
        if role:
            members[pid] = role
    return people, members, positions, groups, group_opts


def person_desc(people, members, pid) -> str:
    p = people[pid]
    return f"{pid}(unit={p['unit']}, org={p['org']}, positions={p['positions']}, groups={p['groups']}, workspace_role={members.get(pid)})"


# ── choosing among many people ──
def diverse(pids: list[str], cast: Cast, k: int, prefer=()) -> list[str]:
    """Up to k people, the preferred first, then each next the one that differs most from those taken."""
    out = [p for p in prefer if p in pids][:k]
    feat = lambda p: (cast[p].unit, cast[p].org, cast[p].positions, cast[p].groups)
    rest = [p for p in pids if p not in out]
    while rest and len(out) < k:
        best = max(rest, key=lambda p: (sum(a != b for q in out for a, b in zip(feat(p), feat(q))), -pids.index(p)))
        out.append(best)
        rest.remove(best)
    return out


WIDER = False  # --wider: three people where a slot allows three (min below 3, not odd); four where a slot needs at least three


SLOT_COMBOS = 12  # at most this many combinations over the slots (--slot-combos)


def assign_options(doc: Doc, rules: dict, prefer=(), limit: int | None = -1) -> list[dict]:
    """Inputs for the slots of `rules`: per slot a few sets of people from its pool, combined over the slots (at most SLOT_COMBOS; `limit`
    None: all combinations)."""
    per = []
    for name, rule in sorted(rules.items()):
        pool = [p.id for p in doc.cast.values() if W.covers(rule["from"], p, doc, "act", doc.policy.default_access)
                and not (rule.get("except") is not None and W.covers(rule["except"], p, doc, "act", doc.policy.default_access))]
        lo, hi, odd = rule.get("min", 1), rule.get("max"), rule.get("odd")
        picks = diverse(pool, doc.cast, 5, prefer)
        opts = []
        if lo == 0:
            opts.append([])
        if odd or lo >= 3:
            if len(picks) >= 3:
                opts += [picks[:3], picks[1:4] if len(picks) >= 4 else picks[:3]]
            if len(picks) >= 5:
                opts.append(picks[:5])
            if WIDER and len(picks) >= 4:
                opts.append(picks[:4])
        else:
            opts += [[p] for p in picks[:3]]
            if (hi is None or hi >= 2) and len(picks) >= 2:
                opts.append(picks[:2])
            if WIDER and (hi is None or hi >= 3) and len(picks) >= 3:
                opts.append(picks[:3])
        uniq = []
        for o in opts:
            if o not in uniq and len(o) >= lo and (hi is None or len(o) <= hi):
                uniq.append(o)
        per.append([(name, o) for o in uniq] or [(name, [])])
    out = [dict(c) for c in itertools.product(*per)] if per else [{}]
    limit = SLOT_COMBOS if limit == -1 else limit
    return out if limit is None else out[:limit]


# ── situations ──
def snapshot_key(doc: Doc, movers: tuple, moves_used: int) -> tuple:
    states = list(doc.policy.states)
    vals = [doc.version] + [doc.arrived(s) for s in states]
    ranks = {v: i for i, v in enumerate(sorted({v for v in vals if v is not None}))}
    tail = []
    for e in reversed(doc.entries):
        if e[0] not in ("given", "evidence"):
            break
        tail.append(e)
    return (doc.state, tuple(None if v is None else ranks[v] for v in vals), tuple(sorted((k, str(v)) for k, v in doc.choices.items())),
            tuple(sorted(doc.assigned.items())), tuple(sorted(tail)), tuple((m, doc.cast[m]) for m in movers), moves_used)


def clone(doc: Doc) -> Doc:
    d = copy.copy(doc)
    d.entries = list(doc.entries)
    d.cast = Cast(dict(doc.cast))
    return d


def view(doc: Doc, policy) -> Doc:
    d = copy.copy(doc)
    d.policy = policy
    return d


def answers(doc: Doc, pid: str) -> tuple:
    a, f = doc.access(pid), doc.access(pid, find=True)
    g = doc.guidance(pid) if (a is not None or f is not None) else None
    return (a, f, g)


def step_inputs(doc: Doc, t: dict, limit: int | None = -1) -> list[dict]:
    base_opts = assign_options(doc, t.get("assign") or {}, limit=limit) if t.get("assign") else [{}]
    out = []
    for b in base_opts:
        chooses = list((t.get("choose") or {}).items())
        for combo in itertools.product(*[[(n, o) for o in opts] for n, opts in chooses]) if chooses else [()]:
            inp = dict(b)
            inp.update(dict(combo))
            req = t.get("requires")
            if isinstance(req, dict) and req.get("type") == "signature":
                inp["signature"] = {"ref": "sig", "digest": version_sha(doc.texts(doc.id, doc.version))}
            out.append(inp)
    return out


def actors_for(doc: Doc, by, pols, movers) -> list[str]:
    views = [(view(doc, pol), pol.default_access) for pol in pols]
    cov = [p.id for p in doc.cast.values() if any(W.covers(by, p, v, "act", da) for v, da in views)]
    pref = [m for m in movers if m in cov]
    rest = [p for p in cov if p not in pref]
    return (pref + diverse(rest, doc.cast, 2))[:4]


def candidate_steps(doc: Doc, pols, movers) -> list[tuple]:
    """(kind, actor, action, input, event, probe) for the actions of the state under any of the policies. The inputs of the first policy that
    has the action (the original where it has it) drive the histories; the other inputs, made from a mutant's own
    action, are probes (compared, not followed)."""
    out = []
    actions = {}
    tpol = {}
    for pol in pols:
        for a, t in pol.actions(doc.state).items():
            actions.setdefault(a, []).append(t or {})
            tpol.setdefault(a, []).append(pol)
    for a, ts in actions.items():
        t0 = ts[0]
        if any(t.get("event") is not None for t in ts):
            for ev in {t.get("event") for t in ts if t.get("event") is not None}:
                out.append(("event", None, a, {}, ev, False))
            continue
        bys = [t.get("by") for t in ts]
        actors = []
        for by in bys:
            for p in actors_for(doc, by, pols, movers):
                if p not in actors:
                    actors.append(p)
        base = step_inputs(doc, t0)
        for inp in base:
            for p in actors:
                out.append(("act", p, a, inp, None, False))
        extra = []
        for t, pol in zip(ts[1:], tpol[a][1:]):
            for inp in step_inputs(view(doc, pol), t, limit=None):
                if inp not in base and inp not in extra:
                    extra.append(inp)
        for inp in extra:
            for p in actors:
                out.append(("act", p, a, inp, None, True))
    return out


def move_options(doc: Doc, movers, positions, group_opts) -> list[tuple]:
    out = []
    for m in movers:
        p = doc.cast[m]
        for u in MOVE_UNITS:
            if u != p.unit:
                out.append((m, {"unit": u}))
        for o in ORGS:
            if o != p.org:
                out.append((m, {"org": o}))
        for x in [()] + [(y,) for y in positions]:
            if tuple(x) != p.positions:
                out.append((m, {"positions": list(x)}))
        for g in group_opts:
            if tuple(g) != p.groups:
                out.append((m, {"groups": list(g)}))
    return out


def creations(policy, people, members, cast, ws, mutant_policies=()) -> list[dict]:
    rule = policy.create
    authors = [pid for pid, p in people.items() if p["unit"] == "U1" and p["org"] == "O1"]
    if rule is not None:
        probe = Doc(policy, cast, ws, "O1", "d", authors[0])
        authors = [a for a in authors if W.covers(rule.get("by"), cast[a], probe, "act", policy.default_access)]
    with_role = [a for a in authors if a in members][:1]
    without = [a for a in authors if a not in members][:1]
    owners = with_role + without
    probe_creators = []  # people a mutant's `create.by` allows to create and the original's does not, any unit: compared only
    if rule is not None and owners:
        pr0 = Doc(policy, cast, ws, "O1", "d", owners[0])
        for op in mutant_policies:
            if op.create is None:
                continue
            pr = Doc(op, cast, ws, "O1", "d", owners[0])
            extra = [p for p in people if W.covers(op.create.get("by"), cast[p], pr, "act", op.default_access)
                     and not W.covers(rule.get("by"), cast[p], pr0, "act", policy.default_access)]
            for p in diverse(extra, cast, 2):
                if p not in probe_creators:
                    probe_creators.append(p)
    out = []
    attr_names = list((rule or {}).get("set") or [])
    domains = []
    for n in attr_names:
        vals = (policy.attributes.get(n) or {}).get("values")
        if vals is None:
            vals = {"group": ["g1", "none"], "requesting_unit": ["U2", "U1"], "recipient_unit": ["U2", "U1"], "recipient_post": list(POSTS)}.get(n, ["v1"])
        domains.append([(n, v) for v in vals])
    for owner in owners:
        probe = Doc(policy, cast, ws, "O1", "d", owner)
        slot_opts = assign_options(probe, (rule or {}).get("assign") or {}) if rule else [{}]
        probe_slots = []
        for op in mutant_policies:  # the slot inputs made from a mutant's `create`: compared only
            if op.create:
                for o in assign_options(view(probe, op), op.create.get("assign") or {}, limit=None):  # every combination: probes are not followed
                    if o not in slot_opts and o not in probe_slots:
                        probe_slots.append(o)
        inv_opts = [[]]
        if any(isinstance(r.get("who"), (str, list, dict)) and "invited" in json.dumps(r.get("who")) for s in policy.states for r in policy.access_rules(s)):
            others = [p for p in people if p != owner]
            inv_opts.append(diverse(others, cast, 1, ()))
        for attrs in itertools.product(*domains) if domains else [()]:
            for slots in slot_opts + probe_slots:
                for inv in inv_opts:
                    out.append({"owner": owner, "creator": None, "assign": slots, "attrs": dict(attrs), "invited": inv, "probe": slots in probe_slots and slots not in slot_opts})
            if owner == owners[0]:
                for cr in probe_creators:  # the document's author stays the first author; another person creates it
                    out.append({"owner": owner, "creator": cr, "assign": slot_opts[0], "attrs": dict(attrs), "invited": [], "probe": True})
    return out


def all_mutants(wf_path: Path) -> dict:
    """Every runnable mutant of every set of the mutation run (`mutation_tables.SETS`), by hash (the first set that makes it)."""
    out = {}
    for s in mutation_tables.SETS:
        for m in (mutate.generate_mutants(wf_path) if s == "sample" else MM.generate_set(s, wf_path)):
            if m.get("status") == "pending" and m.get("hash"):
                out.setdefault(m["hash"], {**m, "set": s})
    return out


def creation_outcome(policy, cast, ws, c):
    d = Doc.create(policy, Cast(dict(cast)), ws, "O1", "d", c["owner"], c.get("creator"), c["assign"] or None, c["attrs"] or None, c["invited"])
    return (d, ("accepted", d.state)) if isinstance(d, Doc) else (None, ("refused", d.reason))


def run(workflow: str, out_path: str, max_moves: int = 1, cap: int = 6000, only: set | None = None) -> dict:
    root = Path.cwd()
    wf_path = root / "workflows" / f"{workflow}.yml"
    orig = load_policy(wf_path)
    muts = []
    for m in all_mutants(wf_path).values():
        if only and m["hash"] not in only:
            continue
        st = STATE_IN_DESC.search(m["desc"])
        up = re.match(r"([A-Za-z_][A-Za-z0-9_]*): (?:add|remove) upload", m["desc"])
        muts.append({"hash": m["hash"], "set": m["set"], "op": m["op"], "desc": m["desc"], "state": st.group(1) if st else (up.group(1) if up else None),
                     "part": st.group(2) if st else ("on" if up else "all"),
                     "policy": from_dict(yaml.load(m["text"], Loader=Loader))})
    if only:
        missing = only - {m["hash"] for m in muts}
        if missing:
            raise SystemExit(f"not mutants of {wf_path}: {sorted(missing)}")
    people, members, positions, groups, group_opts = make_cast(orig)
    cast = Cast.from_people(people)
    ws = {"members": members, "org": "O1"}
    found: dict[str, dict] = {}
    weak: dict[str, dict] = {}  # a difference only in the reason of a refusal (both refuse); `found` holds the first other difference
    stats = {"creations": 0, "situations": 0, "capped_creations": 0, "steps_tried": 0, "comparisons": 0, "max_depth": 0}
    t0 = time.time()
    pols_on = {}
    outside = [m for m in muts if m["state"] is None]  # mutants that edit the file outside a state: their creation is compared
    stats["creation_inputs"] = stats["creation_probes"] = 0
    for c in creations(orig, people, members, cast, ws, [m["policy"] for m in outside]):
        stats["creation_inputs"] += 1
        stats["creation_probes"] += bool(c["probe"])
        d, o0 = creation_outcome(orig, cast, ws, c)
        for m in outside:
            if m["hash"] in found:
                continue
            _, o1 = creation_outcome(m["policy"], cast, ws, c)
            if o0 != o1:
                rec = {"creation": c, "history": [], "state": None, "original": list(o0), "mutant": list(o1),
                                    "what": "creation decision (accepted and the initial state, or refused and the reason)"}
                if not (o0[0] == o1[0] == "refused"):  # accepted against refused, or both accepted into another initial state
                    found[m["hash"]] = rec
                else:
                    weak.setdefault(m["hash"], rec)
        if d is None or c["probe"]:
            continue
        stats["creations"] += 1
        movers = tuple(dict.fromkeys([c["owner"], *[p for ids in c["assign"].values() for p in ids], *c["invited"]]))
        queue = deque([(d, (), 0)])
        seen = {snapshot_key(d, movers, 0)}
        n = 0
        while queue:
            doc, hist, used = queue.popleft()
            n += 1
            stats["situations"] += 1
            stats["max_depth"] = max(stats["max_depth"], len(hist))
            here = [m for m in muts if m["state"] in (doc.state, None) and m["hash"] not in found]
            acc = [m for m in here if m["part"] in ("access", "all")]
            if acc:
                base = {pid: answers(doc, pid) for pid in doc.cast}
                for m in acc:
                    mv = view(doc, m["policy"])
                    for pid in doc.cast:
                        stats["comparisons"] += 1
                        got = answers(mv, pid)
                        if got != base[pid]:
                            found[m["hash"]] = {"creation": c, "history": list(hist), "person": pid, "person_now": person_desc(
                                {k: {"unit": v.unit, "org": v.org, "positions": list(v.positions), "groups": list(v.groups)} for k, v in doc.cast.items()}, members, pid),
                                "state": doc.state, "original": base[pid], "mutant": got, "what": "answers (opened version, found version, guidance)"}
                            break
            pols = [orig] + [m["policy"] for m in here if m["part"] in ("on", "all")]
            steps = candidate_steps(doc, pols, movers)
            for kind, actor, action, inp, ev, probe in steps:
                stats["steps_tried"] += 1
                d0 = doc.decide(actor, action, inp, ev)
                for m in here:
                    if m["part"] not in ("on", "all") or m["hash"] in found:
                        continue
                    mvd = view(doc, m["policy"])
                    d1 = mvd.decide(actor, action, inp, ev)
                    after = None
                    if d0.allowed and d1.allowed:
                        a0, a1 = clone(doc), clone(mvd)
                        a0.apply(actor, action, inp, ev); a1.apply(actor, action, inp, ev)
                        if (a0.state, a0.version) != (a1.state, a1.version):
                            after = [[a0.state, a0.version], [a1.state, a1.version]]
                    if (d0.allowed, d0.reason) != (d1.allowed, d1.reason) or after:
                        rec = {"creation": c, "history": list(hist), "state": doc.state, "step": [actor, action, inp, ev], "probe": probe,
                                            "original": [d0.allowed, d0.reason], "mutant": [d1.allowed, d1.reason], "after": after, "what": "decision on an action, or where it leads"}
                        if d0.allowed != d1.allowed or after:
                            found[m["hash"]] = rec
                        else:  # both refuse, for different reasons: kept, and the search goes on for an accept/refuse difference
                            weak.setdefault(m["hash"], rec)
                if probe or not d0.allowed or n >= cap:
                    continue
                nd = clone(doc)
                nd.apply(actor, action, inp, ev)
                k = snapshot_key(nd, movers, used)
                if k not in seen:
                    seen.add(k)
                    queue.append((nd, hist + (["act", actor, action, inp, ev],), used))
            if used < max_moves and n < cap:
                for pid, ch in move_options(doc, movers, positions, group_opts):
                    nd = clone(doc)
                    nd.move(pid, **ch)
                    k = snapshot_key(nd, movers, used + 1)
                    if k not in seen:
                        seen.add(k)
                        queue.append((nd, hist + (["move", pid, ch],), used + 1))
        if n >= cap:
            stats["capped_creations"] += 1
    res = {"workflow": workflow, "bound": {"max_moves": max_moves, "cap_situations_per_creation": cap, "wider": WIDER, "slot_combos": SLOT_COMBOS, "cast_size": len(people),
                                          "positions": positions, "groups": groups, "units": list(UNITS), "move_units": list(MOVE_UNITS), "orgs": list(ORGS)},
           "stats": stats, "seconds": round(time.time() - t0, 1), "people": people, "workspace_members": members,
           "mutants": [{k: m[k] for k in ("hash", "set", "op", "desc", "state", "part")} | {"found": found.get(m["hash"]), "found_reason_only": weak.get(m["hash"])} for m in muts]}
    Path(out_path).write_text(json.dumps(res, indent=1, default=str))
    return res


def summarize(record: str, outs: list[str], verdicts: str = "eval/results/survivor_verdicts.json",
              results: str = "eval/results/runs/mutation/results.csv") -> dict:
    """The stored record of the search outputs `outs`: the bound, and one row per claim of `verdicts` and per control (a mutant `results`
    gives as killed), with the set the mutation run gives it in `results`. Refused: a missing `results`; a mutant searched in two outputs of one
    workflow; a mutant searched that is neither a claim nor killed; a claim or a killed mutant that no output searched."""
    import csv
    claims = json.loads(Path(verdicts).read_text())
    if not Path(results).exists():
        raise SystemExit(f"{results} is missing: the controls and the sets come from it")
    run_rows = list(csv.DictReader(open(results)))
    run_set = {(r["workflow"], r["id"]): r["set"] for r in run_rows}
    killed = {(r["workflow"], r["id"]) for r in run_rows if r["result"] == "killed"}
    wanted = killed | {(w, h) for w, hs in claims.items() for h in hs}
    rows, seen, bounds = [], set(), set()
    for f in outs:
        r = json.loads(Path(f).read_text())
        b = r["bound"]
        bounds.add((b["max_moves"], b["cap_situations_per_creation"], b["wider"], b["slot_combos"]))
        for m in r["mutants"]:
            key = (r["workflow"], m["hash"])
            if key in seen:
                raise SystemExit(f"{key} is in more than one output")
            if key not in wanted:
                raise SystemExit(f"{key} is neither a claim of {verdicts} nor a killed mutant of {results}")
            seen.add(key)
            rows.append({"workflow": r["workflow"], "hash": m["hash"], "set": run_set.get(key, m["set"]), "kind": "claim" if m["hash"] in claims.get(r["workflow"], {}) else "control",
                         "situations_of_run": r["stats"]["situations"], "capped_creations_of_run": r["stats"]["capped_creations"],
                         "result": "difference" if m["found"] else ("difference in the reason of a refusal only" if m.get("found_reason_only") else "no difference")})
    left = sorted(wanted - seen)
    if left:
        raise SystemExit(f"{len(left)} claims or killed mutants have no row (first: {left[:3]})")
    if len(bounds) != 1:
        raise SystemExit(f"the outputs were made with different bounds: {sorted(bounds)}")
    mv, cap, wider, combos = bounds.pop()
    rows.sort(key=lambda x: (x["kind"], x["workflow"], x["hash"]))
    out = {"bound": {"max_moves": mv, "queue_closes_after_situations_per_creation": cap, "wider": wider, "slot_combos": combos},
           "counts": {k: {"mutants": sum(x["kind"] == k for x in rows), "difference": sum(x["kind"] == k and x["result"] == "difference" for x in rows),
                          "reason_only": sum(x["kind"] == k and x["result"] == "difference in the reason of a refusal only" for x in rows)}
                      for k in ("claim", "control")},
           "rows": rows}
    Path(record).write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__" and sys.argv[1:2] == ["summarize"]:
    print(json.dumps(summarize(sys.argv[2], sys.argv[3:])["counts"]))
    raise SystemExit(0)


if __name__ == "__main__":
    a = sys.argv[1:]
    wf, out = a[0], a[1]
    mv = int(a[a.index("--moves") + 1]) if "--moves" in a else 1
    cap = int(a[a.index("--cap") + 1]) if "--cap" in a else 6000
    only = set(a[a.index("--mutants") + 1].split(",")) if "--mutants" in a else None
    WIDER = "--wider" in a
    SLOT_COMBOS = int(a[a.index("--slot-combos") + 1]) if "--slot-combos" in a else 12
    r = run(wf, out, mv, cap, only)
    print(wf, json.dumps(r["stats"]), r["seconds"], "s;", sum(1 for m in r["mutants"] if m["found"]), "of", len(r["mutants"]), "with a difference;", sum(1 for m in r["mutants"] if not m["found"] and m["found_reason_only"]), "more differ only in the reason of a refusal", flush=True)
