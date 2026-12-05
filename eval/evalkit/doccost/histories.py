"""Cost against the length of histories: the x1 collection with every document's history lengthened by loops of real workflow actions.

Loops (`loops`): for a workflow and a document's attributes and choices, the shortest run of actions from a state back to the same state,
each action one a person takes with nothing else to give: no upload (no new version, no new passage), no outside event, no requirement
(no approval count, no signature), no people to name, no choice to make, and one the document's attributes and choices allow (its
`when` and `unless`). A state no such run leads back to has no loop.

Lengthening (`lengthen`, method "walk"): each document's walk is rebuilt from its creation through `World.act`: every stored action is
taken again, by the person (or outside event) the history records for it, with the inputs its entries record (the people named, the
choice made, the signature given), each checked to append exactly the stored entries. At the earliest state on the path that has a loop
(and where a round leaves what decides access unchanged), the loop is taken round after round, by people the workflow permits (the
people chosen on the document first, then everyone, in the world's order), so that the walk, finished along the original path, holds at
least `multiplier` times the original entries. The same uploads at the same points: no new version and no new passage. The rebuilt
document must end as the original in everything that decides access (state, newest version, people chosen, choices, the version at the
last arrival in every state an access rule serves `from`, the last entry); otherwise, or when no action reproduces a stored entry, the
document is instead lengthened in its present state (method "append", counted apart). A document is left unchanged, and counted with
the reason, when no state on its path has a loop, when the last entries of its history are a part
of an action still waiting for more people (a loop would end that round), when nobody may take an action of the loop, or when one round
of the loop changes what decides access: the state, the newest version, the people chosen, the choices made, or the version at which
the document last arrived in any state an access rule of its workflow serves `from` (`access_signature`). After the first round every further round
repeats it exactly, so what one round leaves equal stays equal. No entry is written by hand, and nothing is written to the repository:
the passages and versions the searches read are the x1 collection's.

Checks (`same_access`, `oracle_check`): every person finds and opens exactly the same documents and versions before and after; and the
independent oracle (eval/evalkit/oracle, which shares no code with the engine) is given each sampled document's original history and
the same walk of (person, action), must accept every action, must arrive at the same new entries, and must give a sample of persons the
answers the engine gives."""
from __future__ import annotations

import random
import statistics
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

from . import record

UPLOAD = "upload"
WORKFLOWS = record.ROOT / "workflows"
FIXTURES = record.ROOT / "tests" / "fixtures"  # the small workflows of the unit tests
WORKFLOW_DIRS = [WORKFLOWS, FIXTURES]  # where the oracle reads a workflow's file (a server given --workflow-dir reads there first)


def _simple(t, choices: dict) -> bool:
    return t.event is None and t.requires is None and not t.assign and not t.choose and t.applies(choices)


def guard_kind(machine, choices: dict) -> dict:
    """The document's attributes and choices that the workflow's `when` and `unless` name, with the values they name."""
    named: dict[str, set] = {}
    for actions in machine.states.values():
        for t in actions.values():
            for guard in (t.when, t.unless):
                for name, values in guard.items():
                    named.setdefault(name, set()).update(values)
    return {n: choices[n] for n in sorted(named) if choices.get(n) in named[n]}


def loops(machine, choices: dict | None = None) -> dict[str, tuple[str, ...]]:
    """For each state, the shortest run of loop actions that leads back to it (states with none are left out)."""
    choices = {} if choices is None else choices
    out = {}
    for start in machine.states:
        seen, queue = {start}, deque([(start, ())])
        while queue and start not in out:
            state, path = queue.popleft()
            for action, t in sorted(machine.states[state].items()):
                if action == UPLOAD or t.to == state or not _simple(t, choices):
                    continue
                if t.to == start:
                    out[start] = (*path, action)
                    break
                if t.to not in seen:
                    seen.add(t.to)
                    queue.append((t.to, (*path, action)))
    return out


def from_states(machine, state: str | None = None) -> tuple[str, ...]:
    """Every state an access rule (of `state`, or of any state) serves or finds `from`."""
    out = set()
    for s in ([state] if state is not None else machine.states):
        for rule in machine.access_rules(s):
            for sel in (rule.serve, rule.find):
                if sel and sel[0] == "from":
                    out.add(sel[1])
    return tuple(sorted(out))


def pending_part(timeline) -> bool:
    return bool(timeline.entries) and timeline.entries[-1][0] in ("given", "evidence")


def access_signature(timeline) -> tuple:
    """Everything of a history that an access decision reads, now or in any state the document may come to: the state, the newest
    version, the people chosen, the choices, and the version at the last arrival in every state that an access rule of the workflow
    serves or finds `from` ("the version as of entering a state"; no rule reads it for any other state)."""
    return (timeline.state, timeline.version, tuple(sorted(timeline.assigned().items())), tuple(sorted(timeline.choices().items())),
            tuple(timeline.version_at(s) for s in from_states(timeline.machine)))


def _actor(world, doc_id: str, action: str) -> str | None:
    """A person the workflow lets take `action` where the document stands (its chosen people first), tried on the timeline, nothing kept."""
    from docflow import Refused

    doc = world.documents[doc_id]
    ctx = world.context(doc, with_digest=False)
    for user in [*sorted(doc.timeline.assigned_everyone()), *world.users]:
        if user not in world.users:
            continue
        try:
            doc.timeline.act(action, replace(ctx, actor=world.person(user, doc.workspace)))
        except Refused:
            continue
        return user
    return None


class _Undo(Exception):
    pass


def _keep(doc) -> tuple:
    return doc.timeline, list(doc.shas), list(doc.actors)


def _put_back(doc, kept) -> None:
    doc.timeline, doc.shas, doc.actors = kept[0], list(kept[1]), list(kept[2])


def _loop_of(world, doc, found: dict):
    m = world.workflows[doc.workflow]
    kind = guard_kind(m, doc.timeline.choices())
    key = (doc.workflow, tuple(kind.items()))
    if key not in found:
        found[key] = loops(m, kind)
    return found[key].get(doc.timeline.state)


def _go_round(world, doc_id: str, loop, rounds_for, steps: list) -> int:
    """Takes the document round `loop`: one round, checked to leave what decides access unchanged, then as many more as
    `rounds_for(entries per round)` says. Raises _Undo (the caller puts the document back) when nobody may act or access would change."""
    from docflow import Refused

    doc = world.documents[doc_id]
    if pending_part(doc.timeline):
        raise _Undo("a part of an action is waiting for more people")
    before, n0 = access_signature(doc.timeline), len(doc.timeline.entries)
    actors = []
    try:
        for action in loop:
            user = _actor(world, doc_id, action)
            if user is None:
                raise _Undo("nobody may take an action of the loop")
            world.act(doc_id, user, action)
            actors.append(user)
    except Refused:
        raise _Undo("nobody may take an action of the loop") from None
    if access_signature(doc.timeline) != before:
        raise _Undo("a round of the loop changes what decides access")
    steps += [(u, a, {}, None) for a, u in zip(loop, actors)]
    more = rounds_for(len(doc.timeline.entries) - n0) - 1
    for _ in range(max(0, more)):
        try:
            for action, user in zip(loop, actors):
                world.act(doc_id, user, action)
        except Refused:
            raise _Undo("an action of a later round was refused") from None
        steps += [(u, a, {}, None) for a, u in zip(loop, actors)]
    return 1 + max(0, more)


def _inputs(t, upcoming: list) -> dict:
    """What an action of transition `t` was given, read from the entries it appended: the people it named, the choice it made, the
    signature it carried (only for an action whose requirement reads the signature: the engine refuses an input an action does not
    declare, and a later entry's signature belongs to a later action)."""
    from docflow.access_control.access_policy_engine import requirements

    inp = {}
    for name in t.assign:
        e = next((e for e in upcoming if e[0] == "assigned" and e[1] == name), None)
        if e is not None:
            inp[name] = list(e[2])
    for name in t.choose:
        e = next((e for e in upcoming if e[0] == "chose" and e[1] == name), None)
        if e is not None:
            inp[name] = e[2]
    ev = next((e for e in upcoming if e[0] == "evidence"), None) if requirements.reads_digest(t.requires) else None
    if ev is not None and isinstance(ev[3], dict) and "ref" in ev[3]:
        inp["signature"] = {"ref": ev[3]["ref"], "digest": ev[3]["digest"]}
    return inp


def _replay_one(world, doc_id: str, original, actors: list, pos: int) -> tuple[int, tuple]:
    """Takes the action that appended original.entries[pos:...]: tries each action of the state, with the inputs read from the
    entries, by the person (or outside event) that took it, through World.act, until one appends exactly the original's next entries."""
    from docflow import Refused

    doc = world.documents[doc_id]
    who = actors[pos] if pos < len(actors) else None
    event = who[len("event:"):] if isinstance(who, str) and who.startswith("event:") else None
    user = doc.owner if event else who
    upcoming = list(original.entries[pos:pos + 12])
    for action, t in sorted(world.workflows[doc.workflow].states[doc.timeline.state].items()):
        if (t.event is not None) != (event is not None) or (event is not None and t.event != event):
            continue
        kept = _keep(doc)
        n0 = len(doc.timeline.entries)
        inp = _inputs(t, upcoming)
        try:
            world.act(doc_id, user, action, input=inp, **({"event": event} if event else {}))
        except Refused:
            continue
        added = doc.timeline.entries[n0:]
        if added and tuple(added) == tuple(original.entries[pos:pos + len(added)]):
            return len(added), (user, action, inp, event)
        _put_back(doc, kept)
    raise _Undo(f"no action reproduces entry {pos} of the stored history")


def creation_length(timeline) -> int:
    """The entries the creation made: up to the first state entry."""
    return next(i for i, e in enumerate(timeline.entries) if e[0] == "state") + 1


def rebuild(world, doc_id: str, original, actors: list, shas: list, multiplier: int, found: dict) -> dict:
    """The document's walk rebuilt from its creation, with the loop taken at the EARLIEST state on its path that has one and where a
    round leaves what decides access unchanged (the first such arrival), round after round, then the rest of the original path. Raises _Undo when the walk cannot be rebuilt or the end is
    not the original's in everything that decides access."""
    from docflow.stores.state_history import Timeline

    doc = world.documents[doc_id]
    k = creation_length(original)
    doc.timeline, doc.shas, doc.actors = Timeline(original.machine, original.entries[:k]), list(shas[:k]), list(actors[:k])
    steps: list = []
    target = multiplier * len(original.entries)
    looped = None
    pos = k
    while True:
        if looped is None:
            loop = _loop_of(world, doc, found)
            if loop is not None and not pending_part(doc.timeline):
                remaining = len(original.entries) - pos
                state, here, n_steps = doc.timeline.state, _keep(doc), len(steps)
                try:
                    n_here = len(doc.timeline.entries)
                    rounds = _go_round(world, doc_id, loop, lambda per: -(-(target - n_here - remaining) // per) if per else 1, steps)
                    looped = {"state": state, "loop": list(loop), "rounds": rounds}
                except _Undo:  # not here: a later looping state on the path is tried
                    _put_back(doc, here)
                    del steps[n_steps:]
        if pos >= len(original.entries):
            break
        n, step = _replay_one(world, doc_id, original, actors, pos)
        steps.append(step)
        pos += n
    if looped is None:
        raise _Undo("no state on its path has a loop whose round leaves access unchanged")
    end, want = doc.timeline, original
    same = access_signature(end) == access_signature(want) and end.entries[-1] == want.entries[-1]
    if not same:
        raise _Undo("the rebuilt walk does not end as the original in what decides access")
    return {"method": "walk", "start": k, "steps": steps, **looped}


def lengthen(world, multiplier: int, method: str = "walk", only=None, texts=None) -> dict:
    """Lengthens every document it can (module docstring), or only those of `only`. `method` "walk": the walk rebuilt from creation with
    loops at the earliest looping state on its path; a document whose walk cannot be rebuilt is lengthened in its present state
    instead ("append"), and the count of each is reported. `method` "append": loops in the present state only."""
    if not isinstance(multiplier, int) or multiplier < 1:
        raise ValueError("a whole multiplier of at least 1")
    if method not in ("walk", "append"):
        raise ValueError(method)
    t0 = time.perf_counter()
    if texts is not None:
        world.texts = texts  # what a signature binds to: a walk rebuilt from creation signs again
    original = {d: doc.timeline for d, doc in world.documents.items()}
    found: dict = {}
    done = {"multiplier": multiplier, "method": method, "lengthened": {}, "unchanged": {}, "by_method": {"walk": 0, "append": 0}, "walk_failures": {},
            "actions": 0, "walks": {}, "per_document_seconds": {}}

    def count(where: str, doc, reason: str | None = None) -> None:
        key = f"{doc.workflow}" + (f" / {reason}" if reason else "")
        done[where][key] = done[where].get(key, 0) + 1

    for doc_id, doc in world.documents.items():
        if multiplier == 1 or (only is not None and doc_id not in only):
            count("unchanged", doc, "multiplier 1" if multiplier == 1 else "not in the subset")
            continue
        t = time.perf_counter()
        kept = _keep(doc)
        walk = None
        if method == "walk":
            try:
                walk = rebuild(world, doc_id, original[doc_id], kept[2], kept[1], multiplier, found)
            except _Undo as why:
                _put_back(doc, kept)
                done["walk_failures"][f"{doc.workflow} / {why}"] = done["walk_failures"].get(f"{doc.workflow} / {why}", 0) + 1
        if walk is None:
            loop = _loop_of(world, doc, found)
            if loop is None:
                count("unchanged", doc, "no loop on its path" if method == "walk" else "no loop from this state")
                continue
            steps: list = []
            try:
                target = multiplier * len(original[doc_id].entries)
                rounds = _go_round(world, doc_id, loop, lambda per: -(-(target - len(original[doc_id].entries)) // per) if per else 1, steps)
            except _Undo as why:
                _put_back(doc, kept)
                count("unchanged", doc, str(why))
                continue
            walk = {"method": "append", "start": len(original[doc_id].entries), "steps": steps, "state": doc.timeline.state, "loop": list(loop), "rounds": rounds}
        done["by_method"][walk["method"]] += 1
        done["actions"] += len(walk["steps"])
        done["walks"][doc_id] = walk
        done["per_document_seconds"][doc_id] = time.perf_counter() - t
        count("lengthened", doc, walk["method"])
    done["build_seconds"] = round(time.perf_counter() - t0, 1)
    secs = list(done.pop("per_document_seconds").values())
    done["seconds_per_lengthened_document"] = {"mean": statistics.fmean(secs), "max": max(secs)} if secs else None
    done["entries"] = entry_stats(world)
    done["entries_before"] = entry_stats(world, original)
    return done


def entry_stats(world, timelines: dict | None = None) -> dict:
    n = [len(t.entries) for t in (timelines or {d: doc.timeline for d, doc in world.documents.items()}).values()]
    out = {"documents": len(n), "total": sum(n), "mean": statistics.fmean(n), "median": statistics.median(n), "max": max(n), "min": min(n)}
    if len(n) > 1:  # the distribution of entries per document
        tenths, quarters = statistics.quantiles(n, n=10, method="inclusive"), statistics.quantiles(n, n=4, method="inclusive")
        out.update(p10=tenths[0], p25=quarters[0], p75=quarters[2], p90=tenths[8])
    return out


def visible_sets(world, people=None) -> dict:
    return {p: (world.visible(p, for_search=True), world.visible(p, for_search=False)) for p in (people or sorted(world.users))}


def same_access(before: dict, world) -> dict:
    """Every person of `before` finds and opens the same documents at the same versions now."""
    t = time.perf_counter()
    bad = []
    for p, (find, open_) in before.items():
        f2, o2 = world.visible(p, for_search=True), world.visible(p, for_search=False)
        if f2 != find or o2 != open_:
            bad.append({"person": p, "find_differs": sorted(set(find.items()) ^ set(f2.items()))[:5], "open_differs": sorted(set(open_.items()) ^ set(o2.items()))[:5]})
    return {"people": len(before), "mismatches": len(bad), "first": bad[:10], "ok": not bad, "seconds": round(time.perf_counter() - t, 1)}


# ── the independent oracle ───────────────────────────────────────────────────────────────────────────────────────────────────

def _oracle_doc(world, doc_id: str, entries, policies: dict):
    from evalkit.oracle import Cast, Doc, Person, load_policy

    doc = world.documents[doc_id]
    if doc.workflow not in policies:
        path = next(p for p in (d / f"{doc.workflow}.yml" for d in WORKFLOW_DIRS) if p.exists())
        policies[doc.workflow] = load_policy(path)
    if "cast" not in policies:
        policies["cast"] = Cast({u.id: Person(u.id, u.org, u.unit, tuple(u.groups), tuple(u.positions), dict(u.attrs), bool(u.org_admin)) for u in world.users.values()})
    ws = world.workspaces[doc.workspace]
    o = Doc(policies[doc.workflow], policies["cast"], {"members": dict(ws.members), "group_roles": dict(ws.group_roles)}, ws.org, doc_id, doc.owner, doc.invited)
    o.unit = world.unit_of(doc)
    o.entries = [tuple(tuple(x) if isinstance(x, list) else x for x in e) for e in entries]
    return o


def oracle_sample(done: dict, world, per_group: int = 3, seed: int = 1) -> list[str]:
    """Up to `per_group` lengthened documents of every (workflow, state looped in, method) there is."""
    rng = random.Random(seed)
    groups: dict = {}
    for d in sorted(done["walks"]):
        w = done["walks"][d]
        groups.setdefault((world.documents[d].workflow, w["state"], w["method"]), []).append(d)
    out = []
    for key in sorted(groups):
        ds = groups[key]
        out += rng.sample(ds, min(per_group, len(ds)))
    return out


def oracle_check(world, done: dict, originals: dict, docs: list[str], people: list[str]) -> dict:
    """For each document of `docs`: the oracle, seeded with the entries the walk starts from (the creation, or the whole original history
    for a walk appended in the present state), takes the same steps (person or outside event, action, inputs); every step must be
    accepted, the oracle's history must end as the engine's, and its answer (find and open) for each of `people` must be the engine's."""
    t = time.perf_counter()
    policies: dict = {}
    refused, entry_mismatch, answers, mismatched = [], [], 0, []
    for d in docs:
        walk = done["walks"][d]
        o = _oracle_doc(world, d, originals[d].entries[: walk["start"]], policies)
        o.texts = lambda doc_id, version: world.texts(doc_id, version)
        for user, action, inp, event in walk["steps"]:
            got = o.apply(user, action, dict(inp), event)
            if not got.allowed:
                refused.append({"doc": d, "action": action, "by": user, "reason": got.reason})
        engine = [tuple(tuple(x) if isinstance(x, list) else x for x in e) for e in world.documents[d].timeline.entries]
        mine = [e if e[0] != "evidence" else e[:3] for e in o.entries]
        if mine != [e if e[0] != "evidence" else e[:3] for e in engine]:
            entry_mismatch.append(d)
        for p in people:
            for find in (True, False):
                answers += 1
                a, b = o.access(p, find=find), world.readable_version(d, p, for_search=find)
                if a != b:
                    mismatched.append({"doc": d, "person": p, "find": find, "oracle": a, "engine": b})
    return {"documents": len(docs), "people": len(people), "answers_compared": answers, "answer_mismatches": len(mismatched), "first_mismatches": mismatched[:10],
            "actions_refused_by_oracle": len(refused), "first_refused": refused[:10], "entry_mismatches": entry_mismatch[:10],
            "methods": {m: sum(1 for d in docs if done["walks"][d]["method"] == m) for m in ("walk", "append")},
            "ok": not mismatched and not refused and not entry_mismatch, "seconds": round(time.perf_counter() - t, 1)}


def oracle_people(world, n: int, seed: int = 1, also=()) -> list[str]:
    rng = random.Random(seed)
    people = sorted(world.users)
    return sorted(set(rng.sample(people, min(n, len(people)))) | set(a for a in also if a in world.users))


def subset(world, n: int, first=(), seed: int = 1) -> set[str]:
    """`n` documents for a pilot: those of `first` (the pairs' open documents) that are in the world, then, round by round, one more of
    every workflow that has a loop in some state (seeded order), until `n`."""
    rng = random.Random(seed)
    looping = {name for name, m in world.workflows.items() if loops(m) or any(loops(m, {k: v}) for k, vs in _guards(m).items() for v in vs)}
    pick = [d for d in dict.fromkeys(first) if d in world.documents][:n]
    pools = {w: sorted(d for d, doc in world.documents.items() if doc.workflow == w and d not in pick) for w in sorted(looping)}
    for w in pools:
        rng.shuffle(pools[w])
    while len(pick) < n and any(pools.values()):
        for w in pools:
            if pools[w] and len(pick) < n:
                pick.append(pools[w].pop())
    return set(pick)


def _guards(machine) -> dict:
    named: dict[str, set] = {}
    for actions in machine.states.values():
        for t in actions.values():
            for guard in (t.when, t.unless):
                for name, values in guard.items():
                    named.setdefault(name, set()).update(values)
    return named


def oracle_decisions(world, per_group: int = 2, people: int = 40, seed: int = 1) -> dict:
    """The engine's decisions (finding and opening) against the independent oracle's, for a fixed sample of ORIGINAL documents (not
    copies) covering every (workflow, state) and a fixed sample of persons; the oracle reads the document's stored history as it is."""
    from .copies import original_of

    t = time.perf_counter()
    rng = random.Random(seed)
    groups: dict = {}
    for d, doc in sorted(world.documents.items()):
        if original_of(d)[1] == 0:
            groups.setdefault((doc.workflow, doc.timeline.state), []).append(d)
    docs = [d for key in sorted(groups) for d in rng.sample(groups[key], min(per_group, len(groups[key])))]
    who = oracle_people(world, people, seed)
    policies: dict = {}
    compared, bad = 0, []
    for d in docs:
        o = _oracle_doc(world, d, world.documents[d].timeline.entries, policies)
        for p in who:
            for find in (True, False):
                compared += 1
                a, b = o.access(p, find=find), world.readable_version(d, p, for_search=find)
                if a != b:
                    bad.append({"doc": d, "person": p, "find": find, "oracle": a, "engine": b})
    return {"documents": len(docs), "groups": len(groups), "people": len(who), "decisions_compared": compared, "mismatches": len(bad),
            "first_mismatches": bad[:10], "ok": not bad, "seconds": round(time.perf_counter() - t, 1)}
