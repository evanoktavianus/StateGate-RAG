"""The walks this package adds, made by driving the real engine (`Sim`) and keeping every step it accepted.

returns   `return_walks`: for every state that takes an upload and every way back into it (a cycle of the graph), the document goes round the cycle
          twice with an upload before each return and one after, then moves on to every other state it can reach, with every option of
          every choice made on the way. So the version the document had when it last entered a state differs from the newest version,
          and from the version it had when it last entered any other state.
moves     `moved_walks`: a standard walk with one person's move put in at every distinct situation of it, the rest of the walk carried on
          as far as the engine accepts it, and the reverse move at the end. A move is a step with the action `@move`.
splits    `split_walks`: where the members vote between two actions (the committee approves or requests changes, each by a majority), a
          standard walk up to the first situation where both votes are open, then a split vote: a majority less one on each side, then
          the last member decides, once for each side.

Nothing here decides who may read what: that is the grid's job, against the oracle.
"""

from __future__ import annotations

from ..model import Edge, Model
from ..oracle import who as who_mod
from ..oracle import Cast, Doc
from ..oracle.policy import load_policy
from ..paths import Path_, _drop_prefixes
from ..replay import Sim, Step, Unfireable, snapshot
from ..worlds import Spec, build_world
from docflow.support.model import Refused
from .spec import Move

MOVE = "@move"
NEWER_UPLOADS = 2  # the document goes round each cycle this many times, uploading before every return


def move_step(person: str, changes: dict) -> Step:
    return Step(None, MOVE, {"person": person, **changes})


def apply_move(world, person: str, changes: dict) -> None:
    """The host call: the person is known again with the new unit, organization, groups or positions (`World.add_user` replaces what it held)."""
    u = world.users[person]
    world.add_user(person, org=changes["org"] if "org" in changes else u.org, groups=changes["groups"] if "groups" in changes else u.groups,
                   org_admin=u.org_admin, unit=changes["unit"] if "unit" in changes else u.unit,
                   positions=changes["positions"] if "positions" in changes else u.positions, attrs=u.attrs)


def changes_of(step: Step) -> dict:
    return {k: v for k, v in step.input.items() if k != "person"}


def replay(spec: Spec, model: Model, attrs: dict, steps: list[Step], path_id: str = "path", store=None):
    """`evalkit.replay.replay` with moves: yields (situation, live world) after the creation and after each step; a refusal raises `Unfireable`."""
    world = build_world(spec, attrs, model.machine, store)
    yield snapshot(world, spec, path_id, 0, steps), world
    for i, s in enumerate(steps, 1):
        if s.action == MOVE:
            apply_move(world, s.input["person"], changes_of(s))
        elif s.event is not None:
            if world.fire_event(spec.doc_id, s.action, s.event) is None:
                raise Unfireable(f"step {i} {s.action} by the host was rejected: {world.log[-1]['reason']}")
        else:
            try:
                world.act(spec.doc_id, s.actor, s.action, input=s.input)
            except Refused as r:
                raise Unfireable(f"step {i} {s.action} by {s.actor} was refused: {r.reason}") from r
        yield snapshot(world, spec, path_id, i, steps), world


def accepted(spec: Spec, model: Model, attrs: dict, steps: list[Step]) -> int:
    """How many leading steps the engine accepts."""
    n = 0
    try:
        for sit, _ in replay(spec, model, attrs, steps):
            n = sit.index
    except Unfireable:
        pass
    return n


# ── the oracle's reading of a walk, for the keys of distinct situations (never the engine's) ──
def oracle_doc(spec: Spec, policy, cast: Cast, attrs: dict) -> Doc:
    ws = spec.workspaces[spec.workspace]
    assign = {k: v for k, v in spec.assign.items() if policy.create and k in (policy.create.get("assign") or {})}
    od = Doc.create(policy, cast, ws, ws.get("org"), spec.doc_id, spec.owner, spec.creator, assign or None, attrs or None, spec.invited)
    if not isinstance(od, Doc):
        raise ValueError(f"the oracle refuses to create the document: {od.reason}")
    return od


def situation_key(od: Doc, states) -> tuple:
    """What a decision about this document reads: where it stands, the version as of each state, the choices, the people named, the approvals given."""
    return (od.state, od.version, tuple(od.arrived(s) for s in states), tuple(sorted((k, str(v)) for k, v in od.choices.items())),
            tuple(sorted(od.assigned.items())), tuple(sorted((a, tuple(sorted(od.given(a)))) for a in od.available())),
            tuple(sorted(od.invited)), od.owner, od.unit)


def keys_of(spec: Spec, model: Model, attrs: dict, steps: list[Step], policy=None) -> list[tuple]:
    """The situation key after the creation and after each step the oracle accepts (stops at the first it refuses). `policy`: the oracle's reading of the workflow file, if already made."""
    policy = policy or load_policy(spec.workflow_path)
    od = oracle_doc(spec, policy, Cast.from_people(spec.people), attrs)
    out = [situation_key(od, model.states)]
    for s in steps:
        if s.action == MOVE:
            od.move(s.input["person"], **changes_of(s))
        elif not od.apply(s.actor, s.action, s.input, s.event).allowed:
            break
        out.append(situation_key(od, model.states))
    return out


# ── 1. repeated returns ──
def _cycles(model: Model, u: str) -> list[list[Edge]]:
    """The ways back into `u`: a route from `u` to a state x (not entering `u` on the way), then an action of x that leads to `u`. Uploads are not part of a cycle."""
    out = []
    for x in model.states:
        if x == u:
            continue
        for f in model.edges_from(x):
            if f.to == u and f.action != "upload":
                out += [[*r, f] for r in model.routes(u, x, 2)]
    uniq = {tuple(e.key for e in c): c for c in out}
    return list(uniq.values())


def route_limits(model: Model, big: int = 50) -> dict:
    """How many routes `return_walks` leaves out: it takes the shortest route into each upload state, two routes round each cycle, and the shortest route on to each
    state. The counts are of other routes that exist (up to `big` per pair of states); 0 everywhere means the walks use every route."""
    head = cyc = tail = 0
    for u in {e.state for e in model.edges if e.action == "upload"}:
        head += max(0, len(model.routes(model.initial, u, big)) - 1)
        for x in model.states:
            if x != u and any(f.to == u and f.action != "upload" for f in model.edges_from(x)):
                cyc += max(0, len(model.routes(u, x, big)) - 2)
        for t in model.states:
            if t != u:
                tail += max(0, len(model.routes(u, t, big)) - 1)
    return {"head_routes_not_used": head, "cycle_routes_not_used": cyc, "tail_routes_not_used": tail}


def _choosers(model: Model) -> list[tuple[Edge, str]]:
    """(action, option) for every option of every choice an action makes without leaving its state."""
    return [(e, o) for e in model.edges if e.to == e.state and e.choose for _, opts in e.choose for o in opts]


def _with_choice(model: Model, route: list[Edge], chooser: tuple[Edge, str] | None) -> list[tuple[Edge, str | None]] | None:
    """The route as steps, with the chosen option made on every arrival in the state that makes the choice; None if the route never enters that state."""
    if chooser is None:
        return [(e, None) for e in route]
    edge, option = chooser
    ops, state, hit = [], model.initial, False
    if state == edge.state:
        ops.append((edge, option))
        hit = True
    for e in route:
        ops.append((e, None))
        if e.to == edge.state and e.state != edge.state:
            ops.append((edge, option))
            hit = True
    return ops if hit else None


def return_walks(spec: Spec, model: Model, prefix: str, mixed: bool = False) -> tuple[list[Path_], dict[str, str]]:
    """(walks, why the ones that could not be made could not). Walk ids are `<prefix>#001`…

    By default the document goes round one cycle twice. With `mixed` it goes round two different cycles through the same upload state, one after the other
    (every ordered pair), with an upload before each return and one after: its history then holds more than one different older version. A workflow with
    one cycle back into its upload state has no mixed walk (card 1 has no way back at all; the regulation has one: review to working draft). The walks take the
    shortest route into the upload state, two routes round each cycle and the shortest route on to each state; `route_limits` counts the routes left out."""
    base = spec.variants()[0]
    out: list[Path_] = []
    notes: dict[str, str] = {}
    seen: set = set()
    for up in [e for e in model.edges if e.action == "upload"]:
        u = up.state
        head = model.routes(model.initial, u, 1)
        if not head:
            continue
        cycles = _cycles(model, u)
        plans = [(f"{' > '.join(e.action for e in c)} x{NEWER_UPLOADS}", c, c) for c in cycles] if not mixed else \
                [(f"{' > '.join(e.action for e in a)}, then {' > '.join(e.action for e in b)}", a, b) for a in cycles for b in cycles if [e.key for e in a] != [e.key for e in b]]
        for name, first_cycle, second_cycle in plans:
            body = [up, *first_cycle, up, *second_cycle, up]
            for target in model.states:
                tails = [] if target == u else model.routes(u, target, 1)
                if target != u and not tails:
                    continue
                for chooser in [None, *_choosers(model)]:
                    ops = _with_choice(model, head[0] + body + (tails[0] if tails else []), chooser)
                    if ops is None:
                        continue
                    label = f"upload+return via {name} in {u}, then on to {target}" + (f", {chooser[0].action}={chooser[1]}" if chooser else "")
                    sim = Sim(spec, model, base)
                    try:
                        for e, o in ops:
                            sim.fire(e, o)
                    except Unfireable as err:
                        notes[label] = err.reason
                        continue
                    k = tuple((s.actor, s.action, repr(s.input), s.event) for s in sim.steps)
                    if k in seen:
                        continue
                    seen.add(k)
                    out.append(Path_(f"{prefix}#{len(out) + 1:03d}", base, sim.steps, sim.firings, label))
    kept = _drop_prefixes(out)
    return [Path_(f"{prefix}#{i:03d}", p.attrs, p.steps, p.firings, p.why) for i, p in enumerate(kept, 1)], notes


def _has(spec: Spec, person: str, field: str, value) -> bool:
    have = spec.people[person].get(field)
    return list(have or []) == value if field in ("groups", "positions") else have == value


# ── 4. a person moves partway through a walk ──
def moved_walks(spec: Spec, model: Model, base: list[Path_], moves: list[Move], prefix: str, back: bool = True) -> list[Path_]:
    """For each move, and each distinct situation (by `situation_key`) in the walks `base`: the walk up to there, the move, the rest of
    the walk as far as the engine accepts it, and (with `back`) the reverse move at the end. A walk the move cannot change (the person
    already has those values) is not made."""
    out: list[Path_] = []
    seen: set = set()
    policy = load_policy(spec.workflow_path)
    for m in moves:
        if all(_has(spec, m.person, k, v) for k, v in m.changes.items()):
            continue  # the person already has these values: nothing would change
        for p in base:
            for i, key in enumerate(keys_of(spec, model, p.attrs, p.steps, policy)):
                if (m.name, tuple(sorted(p.attrs.items())), key) in seen:
                    continue
                seen.add((m.name, tuple(sorted(p.attrs.items())), key))
                steps = [*p.steps[:i], move_step(m.person, m.changes), *p.steps[i:]]
                n = accepted(spec, model, p.attrs, steps)
                steps = steps[:n]
                if back:
                    steps.append(move_step(m.person, m.reverse(spec)))
                out.append(Path_(f"{prefix}:{m.name}#{len(out) + 1:03d}", p.attrs, steps, [], f"{m.name} after {i} steps of {p.id}"))
    return out


def split_walks(spec: Spec, model: Model, base: list[Path_], prefix: str) -> list[Path_]:
    """For each state where two or more actions require approvals, and each set of attributes: the first walk of `base` that reaches a
    situation in it where every member may cast either vote, carried on with a split vote. The members are those the first vote action
    names (`by`), in the order of the cast; with n of them and a majority m, m-1 vote for the first action, m-1 for the second, and member
    2m-1 decides: one walk for each side. A split the engine does not accept to the end is not made."""
    policy = load_policy(spec.workflow_path)
    out: list[Path_] = []
    seen: set = set()
    for p in base:
        cast = Cast.from_people(spec.people)
        od = oracle_doc(spec, policy, cast, p.attrs)
        for i, step in enumerate([*p.steps, None]):
            acts = policy.actions(od.state)
            votes = [a for a, t in acts.items() if (t.get("requires") or {}).get("type") == "approval"]
            key = (od.state, tuple(sorted(p.attrs.items())))
            if len(votes) >= 2 and key not in seen and not od.voted():
                first, second = votes[0], votes[1]
                t = acts[first]
                voters = [pid for pid in spec.people if who_mod.covers(t.get("by"), cast[pid], od, "act", policy.default_access)]
                need = od._needed(t["requires"], t)
                if len(voters) >= 2 * need - 1 and all(od.decide(voters[0], a).allowed for a in (first, second)):
                    seen.add(key)
                    split = [Step(v, first) for v in voters[: need - 1]] + [Step(v, second) for v in voters[need - 1 : 2 * need - 2]]
                    for decide in (first, second):
                        steps = [*p.steps[:i], *split, Step(voters[2 * need - 2], decide)]
                        if accepted(spec, model, p.attrs, steps) == len(steps):
                            out.append(Path_(f"{prefix}#{len(out) + 1:03d}", p.attrs, steps, [],
                                             f"{len(voters)} members split {need - 1} to {need - 1} in {od.state} after {i} steps of {p.id}; {decide} decides"))
            if step is None or step.action == MOVE:
                break
            od.apply(step.actor, step.action, step.input, step.event)
    return out
