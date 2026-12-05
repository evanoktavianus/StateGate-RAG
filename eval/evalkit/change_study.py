"""Change study: one edit to one workflow file. What changes in the answers for the documents under it once they follow the
edited version, and is that the change written down for the edit?

    python -m evalkit.change_study <workflow> <original.yml> <edited.yml> [--expected rules.json] [--json out.json] [--walks standard|coverage]
    python -m evalkit.change_study --table <workflow> <table.json> [--json out.json] [--walks standard|coverage]
    python -m evalkit.change_study --cast <workflow>          (the people of the cast, to write expectations against)

Run from a copy of the repository whose workflows/<workflow>.yml is the EDITED file (so the cast is extended for its who-terms);
the original file is given explicitly. Nothing in src/ is touched.

Replay comparison. Every situation (after creation and after each step) of every path of the ORIGINAL file's request-grid walk is
replayed with the original version. Each distinct history (its entries and who it was opened to) is read by the original and by the
edited version, as it would be once the documents follow the edited version: a history does not depend on the version that wrote
it. In each situation the original version runs in a world built with it (the same people, workspaces and histories), and the
edited version runs in a copy of that world after the engine has released it: released by one known person and approved by another.
Reads, guidance and actions are answered by those worlds; the rules of an action (slots, options, events) are read from each version's
rules. Where the engine refuses the release (`release_refused`, with
its reasons: for example, parts of an action the edit changes are half collected), the release is made at the latest point the engine
allows, the history without its trailing parts, and the same people give the same parts again under the edited version (each
`given` part as a request of that action with the grid's input; the `evidence` entries are then written by the engine); where the
engine writes the same entries, the history is compared ("after_replay"), otherwise it is counted as not reachable after a release,
with the part, who gave it and its answer (`not_reachable`). A not-reachable history is checked by that answer: it must be one of the
history's expected rows (the person, the action, the answer after the edit), and a not-reachable history with no expected row is an
unexpected difference (`replay_checked`, `rows_checked_by_replay`). Every other expected row of such a history must come from a rule
that declares it cannot occur after a release (`unreachable_after_release: true` with an `unreachable_reason`; counted as
`rows_declared_unreachable`); an expected row neither checked nor declared makes the change unequal (`replay_mismatches`). A history with no point to release at is not observable; an expected row
there cannot be checked and makes the change unequal. `histories_compared` counts the four. A change with no expected, measured or
replay-checked row is "not tested", not equal. Lists of rows in the check (`unexpected`, `missing`, `not_reachable`, `not_observable`,
`replay_mismatches`) keep the first 50; their `_n` fields give the full counts.
One row is written for every answer that differs:

    open, find          the version the person opens / a search shows them: none, latest, or the number of an older version (v1, v2 ...)
    guidance            the text an agent is told, where the person receives the document under both versions
    guidance(new reader) the text a person who receives nothing under the original receives under the edited version
    action:<a>[<c>=<o>] for every action either version has in this state, for every option of its choice: refused, pending or the
                        state it leads to, with the entries it writes (people named, options and attributes recorded, parts given,
                        evidence; "version" for a new version, without its number); "event_only" where that version lets only an outside
                        event take the action; the input is the one the grid gives a valid request under each version
    action:<a>@original the original version's request (its input) sent to the edited version, where the two inputs differ
    event:<a>           per history, where an action is taken by a person in one version and only by an outside event in the other
    slot:<a>.<n>        who may be named in slot n of action a (candidates, min, max, odd), per history
    options:<a>.<n>     the options of choice n of action a
    create              for every attribute variant of the walk and every person: refused, or the state the new document starts in
                        with the entries written at creation
    create.slot:<n>, create.set   who may be named at creation; the attributes the creator must give

With `--walks coverage` the replay takes, for the base document and every variant of the coverage package (`evalkit.coverage`),
its standard, return and moved walks (a move changes a person's unit, positions or groups mid-walk); a history is then also told
apart by the people's records, carries its variant (`variant` among its attributes) and creation is compared per variant. A variant's
`checks` (requests the coverage package adds in a state) are sent to both versions and compared as `check:<action>` rows.
Rules may name people by tokens read from each history (`UNIT:`, `POS:`, `GROUP:`, `ORG:`, `ASSIGNED:<slot>`, `AUTHOR`, `INVITED`, `ALL`, joined by
`&`, `!` to leave people out; `UNIT:@doc` is the document's unit, `GROUP:@group` the group its attribute names), put `{person}`,
`{first:<token>}` or `{ids:<token>}` in a value, test the person (`self_pending:<action>`, `not_self_pending:<action>`), and say `"walks": "coverage"` to be
read only with the coverage walks.

The document's unit (`UNIT:@doc`) is its owner's unit when it was created, from the fixture. Where the engine has another unit for
the document (its author has moved, in an engine that moves the unit with the author), `unit_attribution` expands the rules again
with the engine's unit: the differences that then disappear are explained by the unit definition, and every other difference stays
unexplained, in whatever history it is. This is a diagnosis only: a change passes only when it is equal.

Answers that are refusals under both versions are not rows (the request grid scores accepted or refused); their number is
reported, as is the number of actions taken only by an outside event in both versions (not compared).

Edited who-terms. For every who-expression that differs between the versions (an access rule's `who`, an action's `by`, a slot's `from`
and `except`, the same at creation), each of its terms in either version is tested against every person of every history in that
state (or at creation): `edited_terms_never_exercised` lists the terms that no history and person make true. A change to such a term
cannot show in the comparison.

A row is (history, attributes and choices of the document, state, person, what, before, after, kind). The expected change is a list
of rules (state, document attributes or choices, conditions on the history, people, what, before, after; a before or after value
`asof:<state>` stands for the version the document had when it last entered that state). Each rule is expanded over the same
distinct histories, so expected and measured rows, and so their number per pattern, are compared exactly. For every rule the number
of histories it matched is reported; a rule that matches none is not tested by the walks.

Table check (--table). For a new workflow file, or the new parts of an edited one: every distinct history of the file's own walk, in
the states the table checks, against a table of expected answers: for every person the version opened and found and the guidance
where the document is received; for every action, its full result for the people listed (the state it leads to and the entries it
writes) and a refusal for everyone else; actions of the table missing from the file and actions of the file missing from the table;
and creation.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from docflow.access_control.access_policy_engine import machine as machine_mod
from docflow.access_control.access_policy_engine import who as whomod
from docflow.access_control.access_policy_engine.access import readable_version, resolve
from docflow.access_control.access_policy_engine.machine import Machine
from docflow.stores.state_history import Timeline
from docflow.support.model import Context, Refused

from . import model as model_mod
from . import paths as paths_mod
from docflow.stores.documents import Document
from docflow.stores.world import World
from docflow.stores.workflow_releases import sha256_text
from docflow.stores.world_store import approve_pending

from .people import extend, policy_terms
from .replay import input_for
from .run import clone_world
from .worlds import build_cast, load_spec

NONE = "none"


def _label(v, tl: Timeline) -> str:
    return NONE if v is None else "latest" if v == tl.version else f"v{v}"


def _guidance(tl: Timeline, person, ctx) -> str:
    rule = resolve(tl, person, ctx)
    return tl.machine.guidance_for(tl.state, tl.choices(), rule.guidance if rule else None) or NONE


def _entries(new_entries) -> str:
    out = []
    for e in new_entries:
        if e[0] == "state":
            continue
        if e[0] == "version":
            out.append("version")
        elif e[0] == "assigned":
            out.append(f"asg:{e[1]}={','.join(e[2])}")
        elif e[0] == "chose":
            out.append(f"cho:{e[1]}={e[2]}")
        elif e[0] == "given":
            out.append(f"giv:{e[1]}={e[2]}")
        elif e[0] == "evidence":
            out.append(f"evd:{e[1]}={e[2]}")
        else:
            out.append(repr(e))
    return ";".join(out)


def _copy_doc(d: Document, timeline: Timeline | None = None) -> Document:
    """The same document with its own lists (an action appends to `shas` and `actors`), optionally with another timeline."""
    return Document(d.id, d.workspace, d.owner, d.workflow, timeline or d.timeline, set(d.invited), list(d.shas), list(d.actors), unit=d.unit)


def _clone(world: World) -> World:
    """A world that can take an action without changing `world`: its documents and their lists are its own."""
    w = clone_world(world)
    w.documents = {k: _copy_doc(d) for k, d in world.documents.items()}
    return w


def _situation(world: World, name: str, machine: Machine, text: str, history: tuple | None = None) -> World:
    """The situation's people, workspaces and documents in a world built with version `text` of workflow `name` (`machine`, read from
    it): a world without a repository runs the version it was built with. Documents of other workflows are kept as they are.
    `history` (document id, entries) gives one document an earlier point of its own history."""
    w = World({name: machine})
    w.orgs, w.users, w.workspaces, w.digest = set(world.orgs), dict(world.users), dict(world.workspaces), world.digest
    sha = sha256_text(text)
    w.released[name] = {"sha256": sha, "text": text}
    w.versions[name] = {sha: text}
    for d in world.documents.values():
        entries = history[1] if history and d.id == history[0] else d.timeline.entries
        w.documents[d.id] = _copy_doc(d, Timeline(machine, entries) if d.workflow == name else None)
    return w


def _trailing_parts(entries) -> int:
    """How many entries at the end of a history are people's parts of an action not yet complete (`given`, `evidence`)."""
    n = 0
    for e in reversed(entries):
        if e[0] not in ("given", "evidence"):
            break
        n += 1
    return n


def _replayed(world: World, name: str, machine: Machine, text: str, new_text: str, spec, model, entries) -> tuple[World | None, dict]:
    """For a history whose release the engine refuses because parts of an action are half collected: the release at the latest point
    the engine allows (the history without its trailing parts), then the same people give the same parts again under the edited
    version (`world.act`, with the grid's input). (world, {"outcome": "replayed"}) when the engine writes the same entries;
    (None, {"outcome": "not_reachable", part, by, action, answer}) when a part is answered otherwise (refused, or the action is
    completed or changed); (None, {"outcome": "not_observable", reasons}) when there is no such point or that release is refused too."""
    k = _trailing_parts(entries)
    if k == 0:
        return None, {"outcome": "not_observable", "reasons": ["no parts to give again"]}
    w, reasons = _released(world, name, machine, text, new_text, history=(spec.doc_id, entries[:-k]))
    if w is None:
        return None, {"outcome": "not_observable", "reasons": reasons}
    parts = [e for e in entries[-k:] if e[0] == "given"]
    for i, (_, action, who) in enumerate(parts, 1):
        tl = w.documents[spec.doc_id].timeline
        state, n = tl.state, len(tl.entries)
        try:
            inp = input_for(model, w, spec, model.edge(state, action), None)
        except Exception as error:  # noqa: BLE001 - no valid request for this part under the edited version: say so, never guess one
            return None, {"outcome": "not_reachable", "part": i, "by": who, "action": action, "answer": f"no_input:{type(error).__name__}"}
        try:
            w.act(spec.doc_id, who, action, input=inp)
        except Refused as r:
            return None, {"outcome": "not_reachable", "part": i, "by": who, "action": action, "answer": f"refused:{r.reason}"}
        after = w.documents[spec.doc_id].timeline
        if after.state != state or list(after.entries) != list(entries[:len(after.entries)]):
            return None, {"outcome": "not_reachable", "part": i, "by": who, "action": action,
                          "answer": f"to:{after.state}|{_entries(after.entries[n:])}"}
    if list(w.documents[spec.doc_id].timeline.entries) != list(entries):
        return None, {"outcome": "not_reachable", "part": len(parts), "by": "-", "action": "-", "answer": "other entries"}
    return w, {"outcome": "replayed"}


def _approve(w: World, name: str, report: dict, approver: str) -> dict:
    """A second known person approves the pending release of `report`, as the engine's approval call asks."""
    return approve_pending(w, name, report["release_id"], by=approver)


def _released(world: World, name: str, machine: Machine, text: str, new_text: str, history: tuple | None = None) -> tuple[World | None, list[str]]:
    """(world, reasons): the situation under version `text` (`_situation`, a world of its own: a release changes its registry and
    logs), after version `new_text` is released through the engine's own path: released by one known person and, when it is kept
    pending, approved by another (`_approve`). None and the engine's reasons when the release is refused or not approved."""
    w = _situation(world, name, machine, text, history)
    people = sorted(w.users)
    by, approver = people[0], people[1]
    # the host names who may release and who may approve (the engine's person record: <id>@example.test)
    w.set_release_rights(release_by={"user": f"{by}@example.test"}, approve_by={"user": f"{approver}@example.test"})
    report = w.release(name, by=by, text=new_text)
    if report["status"] == "refused":
        return None, list(report["reasons"])
    if report["status"] == "pending":
        approved = _approve(w, name, report, approver)
        if approved["status"] != "accepted":
            return None, [f"approval {approved['status']}"] + list(approved.get("reasons") or [])
    return w, []


def _attempt(vworld, spec, user: str, action: str, inp: dict) -> str:
    """`action` taken by `user` in a copy of `vworld`, the situation's world under one version."""
    w = _clone(vworld)
    before = w.documents[spec.doc_id].timeline
    state, n = before.state, len(before.entries)
    try:
        w.act(spec.doc_id, user, action, input=inp)
    except Refused as r:
        return f"refused:{r.reason}"
    after = w.documents[spec.doc_id].timeline
    written = _entries(after.entries[n:])
    if after.state == state and after.entries[-1][0] == "given":
        return f"pending|{written}"
    return f"to:{after.state}|{written}"


def _input(vworld, spec, model, action: str, option):
    """The input the grid gives a valid request for `action` under this version (`vworld`), or None if the version has no such action."""
    w = _clone(vworld)
    state = w.documents[spec.doc_id].timeline.state
    try:
        e = model.edge(state, action)
    except StopIteration:
        return None, None
    try:
        return e, input_for(model, w, spec, e, option)
    except Exception as error:  # noqa: BLE001 - no valid input can be made under this version
        return e, {"__no_input__": type(error).__name__}


def _refused(v: str) -> bool:
    return v.startswith("refused") or v in ("absent", "event_only")


def _kind(what: str, before: str, after: str) -> str:
    if what in ("open", "find"):
        return "gain" if before == NONE else "lose" if after == NONE else "version"
    if what == "guidance":
        return "change"
    if what == "guidance(new reader)":
        return "new reader guidance"
    if what.startswith(("slot:", "options:", "create.", "event:")):
        return "rule change"
    if what.endswith("@original"):
        return "request format changed" if not _refused(before) and _refused(after) else (
            "refused->accepted" if _refused(before) else "effect")
    if not _refused(before) and _refused(after):
        return "accepted->refused"
    if _refused(before) and not _refused(after):
        return "refused->accepted"
    return "effect"


def _slot_value(t, name, members, ctx) -> str:
    if t is None or name not in t.assign:
        return "absent"
    rule = t.assign[name]
    ids = sorted(p.id for p in machine_mod.candidates(rule, members, ctx))
    return f"from={','.join(ids)};min={rule.min};max={rule.max};odd={rule.odd}"


def _attrs_key(choices: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(choices.items()))


def _create(spec, machine: Machine, name: str, variant: dict) -> dict:
    """For every person of the cast: refused, or the state the new document starts in with the entries written at creation."""
    out = {}
    w = build_cast(spec, machine)
    for i, user in enumerate(sorted(w.users)):
        assign = {k: list(x) for k, x in spec.assign.items() if machine.create and k in machine.create.assign}
        try:
            doc = w.add_document(f"probe{i}", spec.workspace, spec.owner, name, creator=user, assign=assign or None,
                                 attrs=dict(variant) if machine.create else None)
            out[user] = f"to:{doc.timeline.state}|{_entries(doc.timeline.entries)}"
        except Refused as r:
            out[user] = f"refused:{r.reason}"
    return out


def _who_locations(m: Machine) -> dict:
    """Every who-expression of a workflow by place, with the mode it is read in (access rules: "access"; acting and being named: "act")."""
    out = {}
    for state, rules in m.access.items():
        for i, r in enumerate(rules):
            out[(state, f"access[{i}].who")] = (r.who, "access")
    for state, actions in m.states.items():
        for action, t in actions.items():
            out[(state, f"{action}.by")] = (t.by, "act")
            for slot, a in t.assign.items():
                out[(state, f"{action}.assign.{slot}.from")] = (a.from_, "act")
                out[(state, f"{action}.assign.{slot}.except")] = (a.except_, "act")
    if m.create is not None:
        out[("create", "by")] = (m.create.by, "act")
        for slot, a in m.create.assign.items():
            out[("create", f"assign.{slot}.from")] = (a.from_, "act")
            out[("create", f"assign.{slot}.except")] = (a.except_, "act")
    return out


def _term_text(t) -> str:
    if t.kind == "all":
        return "all[" + ", ".join(_term_text(p) for p in t.parts) + "]"
    if t.pairs:
        return f"{t.kind}:" + ",".join(f"{k}={'|'.join(v)}" for k, v in t.pairs)
    return t.kind + (":" + ",".join(t.values) if t.values else "")


def _people(world) -> dict:
    """Each person as the world knows them at this situation (a move changes a record)."""
    return {u.id: {"org": u.org, "unit": u.unit, "positions": list(u.positions), "groups": list(u.groups)} for u in world.users.values()}


def _sources(name: str, spec, old: Machine, walks: str, raised: list | None = None):
    """(prefix, spec, variant label, situations, checks) to replay. A coverage walk that raises while it is replayed is added to
    `raised` (the caller fails on any). `standard`: the request-grid walks of the original file.
    `coverage`: as the coverage package's own suite (`evalkit.coverage.suite`) makes them: for the base document and every variant,
    the standard and the return walks, and the moved walks over them; for the base document also the mixed return walks (two
    different cycles through one upload state). Walks are replayed with the package's replay (which applies a person's move); a
    variant's `checks` (extra requests in a state) are returned with it. A variant's cast keeps its own order (`first`), which decides
    who gives the first part of an action and whom an action names."""
    if walks == "standard":
        ps = paths_mod.generate(name, spec=spec)
        return [("", spec, "", ((p.id, sit.index, world) for p in ps.paths for sit, world in paths_mod.situations(ps, p)), [])]
    if walks != "coverage":
        raise ValueError(f"walks is standard or coverage, got {walks!r}")
    from .coverage import spec as cov_spec, walks as cov_walks  # the coverage package

    raised = [] if raised is None else raised
    # The coverage package builds its base cast with `load_spec`, from the workflow file in the tree, which in a run copy is the
    # edited one; the study's cast (`spec`) is built from both versions' terms, as for the standard walks. Give it that cast.
    own = cov_spec.load_spec
    cov_spec.load_spec = lambda w: spec if w == name else own(w)
    try:
        cov = cov_spec.load(name)
    finally:
        cov_spec.load_spec = own
    out = []
    for vname, vs in [(None, cov.base), *cov.variants.items()]:
        order = [*vs.people, *(k for k in spec.people if k not in vs.people)]
        sp = replace(vs, workflow_file=spec.workflow_file, workspaces=spec.workspaces,
                     people={k: vs.people.get(k, spec.people.get(k)) for k in order})
        model = model_mod.from_machine(name, old)
        std = paths_mod.generate(name, spec=sp).paths
        ret, _ = cov_walks.return_walks(sp, model, "ret")
        mixed = cov_walks.return_walks(sp, model, "mix", mixed=True)[0] if vname is None else []
        mv = cov_walks.moved_walks(sp, model, [*std, *ret], [m for m in cov.moves if m.variant == vname], "mv")

        def gen(sp=sp, model=model, walks_=(*std, *ret, *mixed, *mv)):
            for p in walks_:
                try:
                    for sit, world in cov_walks.replay(sp, model, p.attrs, p.steps, p.id):
                        yield p.id, sit.index, world
                except Exception as error:  # noqa: BLE001 - counted, and the study then fails (the walks are made by the engine)
                    raised.append(f"{p.id}: {type(error).__name__}: {error}")
        label = vname or "base"
        out.append((f"{label}:", sp, label, gen(), list(cov.checks.get(vname, [])) if vname else []))
    return out


@contextmanager
def cast_of(name: str, original: Path):
    """The world a before-file is replayed in. A before-file kept in `fixtures/` (`base_<name>.yml`) is replayed in the cast kept beside it
    (`world_<name>.yml` and `scenario_<name>.yml`, as the workflow was when the file was written); without them the study stops, since the
    repository's world may not fit the file. Any other before-file is replayed in the repository's world."""
    if original.name != f"base_{name}.yml":
        yield
        return
    world, scenario = original.parent / f"world_{name}.yml", original.parent / f"scenario_{name}.yml"
    if not (world.is_file() and scenario.is_file()):
        raise ValueError(f"the before-file {original} has no frozen world: {world.name} and {scenario.name} must be beside it")
    from . import people as people_mod
    from .coverage import spec as cov_spec
    from . import worlds as worlds_mod

    with tempfile.TemporaryDirectory() as tmp:
        for f in (world, scenario):
            shutil.copy(f, Path(tmp) / f.name)
        shutil.copy(world, Path(tmp) / f"{name}.yml")
        old = (worlds_mod.WORLDS, cov_spec.WORLDS, people_mod.WORLDS)
        worlds_mod.WORLDS = cov_spec.WORLDS = people_mod.WORLDS = Path(tmp)
        try:
            yield
        finally:
            worlds_mod.WORLDS, cov_spec.WORLDS, people_mod.WORLDS = old


def study(name: str, original: Path, edited: Path, walks: str = "standard") -> dict:
    with cast_of(name, original):
        return _study(name, original, edited, walks)


def _study(name: str, original: Path, edited: Path, walks: str = "standard") -> dict:
    old, new = Machine.load(original), Machine.load(edited)
    texts = {"old": original.read_text(encoding="utf-8"), "new": edited.read_text(encoding="utf-8")}
    spec = load_spec(name)  # cast extended for the edited file's terms (workflows/<name>.yml is the edited file here)
    extend(spec, policy_terms(original))  # and for the original's
    spec = replace(spec, workflow_file=original)
    walks_raised: list = []
    sources = _sources(name, spec, old, walks, walks_raised)
    create_specs = [(p, sp, label) for p, sp, label, _, _ in sources]
    models = {"old": model_mod.from_machine(name, old), "new": model_mod.from_machine(name, new)}
    machines = {"old": old, "new": new}
    rows, compared, seen, skipped = [], Counter(), {}, Counter()
    histories: dict[str, dict] = {}
    states_missing = Counter()
    release_refused = Counter()  # histories, by state, in which the engine refuses to release the edited version
    outcomes = Counter()  # how each history was compared: direct, after_replay, not_reachable, not_observable
    # who-expressions that differ between the versions, and which of their terms any history and person makes true
    lo, ln = _who_locations(old), _who_locations(new)
    edited = {loc: [(v, t) for v, w in (("original", lo.get(loc)), ("edited", ln.get(loc))) if w and w[0] for t in w[0]]
              for loc in set(lo) | set(ln) if repr(lo.get(loc)) != repr(ln.get(loc))}
    mode_of = {loc: (ln.get(loc) or lo.get(loc))[1] for loc in edited}
    true_for: dict = {(loc, v, _term_text(t)): False for loc, terms in edited.items() for v, t in terms}  # a term in a state the walks never reach stays False

    def exercise(loc_state, ctx_, persons):
        for loc, terms in edited.items():
            if loc[0] != loc_state:
                continue
            for v, t in terms:
                k = (loc, v, _term_text(t))
                if not true_for.get(k):
                    true_for[k] = any(whomod.covers((t,), p, ctx_, mode_of[loc]) for p in persons)


    def add(hid, attrs, state, person, what, b, a):
        rows.append({"history": hid, "attrs": attrs, "state": state, "person": person, "what": what, "before": b, "after": a,
                     "kind": _kind(what, b, a)})

    def action_row(hid, attrs, state, user, what, b, a):
        compared["action"] += 1
        if b == a:
            return
        if b.startswith("refused") and a.startswith("refused"):
            skipped["refused_both_reason_differs"] += 1  # refused under both, only the reason differs
        elif _refused(b) and _refused(a):
            skipped["refused_both"] += 1
        else:
            add(hid, attrs, state, user, what, b, a)

    for prefix, sp, vlabel, gen, checks in sources:
        for path_id, idx, world in gen:
            doc = world.documents[sp.doc_id]
            entries = doc.timeline.entries
            key = (prefix, repr(entries), tuple(sorted(doc.invited)), repr(sorted(_people(world).items())) if walks == "coverage" else None)  # the people's records (not the engine's token, which holds an object id)
            if key in seen:  # the same history again (paths share their beginnings): counted once
                continue
            hid = f"{prefix}{path_id}@{idx}"
            seen[key] = hid
            t_old, t_new = Timeline(old, entries), Timeline(new, entries)
            state = t_old.state
            choices = dict(t_old.choices(), **({"variant": vlabel} if walks == "coverage" else {}))
            attrs = _attrs_key(choices)
            histories[hid] = {"state": state, "attrs": choices, "version": t_old.version, "assigned": {k: list(v) for k, v in t_old.assigned().items()},
                              "people": _people(world),
                              "at": {s: t_old.version_at(s) for s in old.states}, "pending": {a: t_old.given(a) for a in old.actions(state)}}
            if state not in new.states:
                states_missing[state] += 1
                continue
            ctx = world.context(doc)
            members = world.members(doc.workspace)
            # this situation under each version: the original as built, the edited one after the engine has released it
            v_old = _situation(world, name, old, texts["old"])
            v_new, refused = _released(world, name, old, texts["old"], texts["new"])
            how = "direct"
            if v_new is None:  # the engine refuses this release here (e.g. parts of a changed action half collected)
                histories[hid]["release_refused"] = refused[:3]
                release_refused[state] += 1
                v_new, out = _replayed(world, name, old, texts["old"], texts["new"], sp, models["new"], entries)
                how = "after_replay" if v_new is not None else out["outcome"]
                histories[hid]["replay"] = out
            histories[hid]["compared_as"] = how
            outcomes[how] += 1
            if v_new is None:  # not reachable after a release, or not observable: counted, not compared
                continue
            created_unit = sp.people.get(doc.owner, {}).get("unit")  # the document's unit: its owner's at creation, from the fixture
            histories[hid].update(owner=doc.owner, doc_unit=created_unit, engine_unit=ctx.unit, author_moved=world.users[doc.owner].unit != created_unit,
                                  invited=sorted(doc.invited))
            actx = replace(ctx, assigned=t_old.assigned(), choices=t_old.choices())
            exercise(state, actx, [world.person(u, doc.workspace) for u in world.users])
            actions = sorted(set(old.actions(state)) | set(new.actions(state)))
            # rules of the actions themselves (who may be named, the options, who takes them), once per history
            for action in actions:
                to, tn = old.transition(state, action), new.transition(state, action)
                for slot in sorted(set(to.assign if to else {}) | set(tn.assign if tn else {})):
                    b, a = _slot_value(to, slot, members, actx), _slot_value(tn, slot, members, actx)
                    compared["rule"] += 1
                    if b != a:
                        add(hid, attrs, state, "-", f"slot:{action}.{slot}", b, a)
                for choice in sorted(set(to.choose if to else {}) | set(tn.choose if tn else {})):
                    b = ",".join(to.choose[choice]) if to and choice in to.choose else "absent"
                    a = ",".join(tn.choose[choice]) if tn and choice in tn.choose else "absent"
                    compared["rule"] += 1
                    if b != a:
                        add(hid, attrs, state, "-", f"options:{action}.{choice}", b, a)
                if to is not None and tn is not None:
                    b = f"event:{to.event}" if to.event else "person"
                    a = f"event:{tn.event}" if tn.event else "person"
                    compared["rule"] += 1
                    if b != a:
                        add(hid, attrs, state, "-", f"event:{action}", b, a)
            for user in sorted(world.users):
                person = world.person(user, doc.workspace)
                vw = {"old": v_old, "new": v_new}  # each version's world: the edited one as the engine released it
                o = {v: w.readable_version(sp.doc_id, user) for v, w in vw.items()}
                f = {v: w.readable_version(sp.doc_id, user, for_search=True) for v, w in vw.items()}
                for what, d in (("open", o), ("find", f)):
                    b, a = _label(d["old"], t_old), _label(d["new"], t_new)
                    compared["read"] += 1
                    if b != a:
                        add(hid, attrs, state, user, what, b, a)
                got_b = o["old"] is not None or f["old"] is not None
                got_a = o["new"] is not None or f["new"] is not None
                gb, ga = (v_old.guidance(sp.doc_id, user) or NONE), (v_new.guidance(sp.doc_id, user) or NONE)
                if got_b and got_a:
                    compared["read"] += 1
                    if gb != ga:
                        add(hid, attrs, state, user, "guidance", gb, ga)
                elif got_a and not got_b and ga != NONE:
                    compared["read"] += 1
                    add(hid, attrs, state, user, "guidance(new reader)", "-", ga)
                for action in actions:
                    to, tn = old.transition(state, action), new.transition(state, action)
                    ev_old, ev_new = bool(to and to.event), bool(tn and tn.event)
                    if ev_old and ev_new:
                        skipped["event_only_both"] += 1  # taken only by an outside event in both versions: not compared
                        continue
                    opts = {}
                    for t in (to, tn):
                        for c, options in (t.choose.items() if t else ()):
                            opts.setdefault(c, [])
                            opts[c] += [x for x in options if x not in opts[c]]
                    variants = [(None, None)] if not opts else [(c, x) for c, xs in sorted(opts.items()) for x in xs]
                    for choice, option in variants:
                        what = f"action:{action}" + (f"[{choice}={option}]" if choice else "")
                        e_old, in_old = (None, None) if ev_old else _input(v_old, sp, models["old"], action, option)
                        e_new, in_new = (None, None) if ev_new else _input(v_new, sp, models["new"], action, option)
                        # an option a version does not offer is a request that version cannot take (input_for would fall back to another option)
                        if choice and to is not None and option not in to.choose.get(choice, ()):
                            e_old, in_old = None, None
                        if choice and tn is not None and option not in tn.choose.get(choice, ()):
                            if e_old is not None:  # the original request with this option, sent to the edited version
                                b0 = _attempt(v_old, sp, user, action, in_old)
                                a2 = _attempt(v_new, sp, user, action, in_old)
                                action_row(hid, attrs, state, user, what + "@original", b0, a2)
                            continue
                        b = "event_only" if ev_old else "absent" if e_old is None else _attempt(v_old, sp, user, action, in_old)
                        a = "event_only" if ev_new else "absent" if e_new is None else _attempt(v_new, sp, user, action, in_new)
                        action_row(hid, attrs, state, user, what, b, a)
                        if e_old is not None and e_new is not None and in_old != in_new:
                            a2 = _attempt(v_new, sp, user, action, in_old)
                            action_row(hid, attrs, state, user, what + "@original", b, a2)
            for c in checks:  # a variant's extra requests in this state (coverage walks), under both versions
                if c.get("state") not in (None, state):
                    continue
                inp = dict(c.get("input") or {})
                b = _attempt(v_old, sp, c["by"], c["action"], inp)
                a = _attempt(v_new, sp, c["by"], c["action"], inp)
                action_row(hid, attrs, state, c["by"], f"check:{c['action']}", b, a)
    # creation: every attribute variant of the walk, every person of the cast (with coverage walks: for every variant document)
    for prefix, sp, vlabel in create_specs:
      for variant in sp.variants():
        cattrs = dict(variant, **({"variant": vlabel} if walks == "coverage" else {}))
        attrs = _attrs_key(cattrs)
        hid = f"create:{prefix}{_attrs_key(variant)}"
        histories[hid] = {"state": "create", "attrs": cattrs, "assigned": {}, "owner": sp.owner, "doc_unit": sp.people.get(sp.owner, {}).get("unit"), "people": {pid: {"org": p.get("org"), "unit": p.get("unit"),
                          "positions": list(p.get("positions", ())), "groups": list(p.get("groups", ()))} for pid, p in sp.people.items()}}
        results = {}
        for v, m in machines.items():
            w = build_cast(sp, m)
            owner = w.users[sp.owner]
            ctx = Context(author_id=sp.owner, unit=owner.unit, members=w.members(sp.workspace))
            exercise("create", ctx, [w.person(u, sp.workspace) for u in w.users])
            if m.create is not None:
                for slot in sorted(m.create.assign):
                    results[(v, f"create.slot:{slot}")] = _slot_value(m.create, slot, w.members(sp.workspace), ctx)
                results[(v, "create.set")] = ";".join(f"{n}={','.join(m.attributes.get(n) or ['any'])}" for n in m.create.set)
            for user, result in _create(sp, m, name, variant).items():
                results[(v, "create", user)] = result
        for k in sorted({k[1:] for k in results}):
            b, a = results.get(("old", *k), "absent"), results.get(("new", *k), "absent")
            compared["create"] += 1
            if b == a:
                continue
            if b.startswith("refused") and a.startswith("refused"):
                skipped["refused_both_reason_differs"] += 1
                continue
            add(hid, attrs, "create", k[1] if len(k) > 1 else "-", k[0], b, a)
    if walks_raised:  # a walk the engine made that the original version cannot replay: the histories would be incomplete
        raise RuntimeError(f"{len(walks_raised)} walk(s) could not be replayed with the original version: {walks_raised[:3]}")
    return {"workflow": name, "walks": walks, "distinct_histories": len(seen), "walks_raised": 0,
            "histories_by_state": dict(Counter(h["state"] for h in histories.values())),
            "compared": dict(compared), "skipped": dict(skipped), "differences": len(rows),
            "differences_by_what": dict(Counter(r["what"].split("[")[0].split("@")[0].split(":")[0] for r in rows)),
            "states_missing_in_edited": dict(states_missing),
            "release_refused": dict(release_refused),
            "histories_compared": {k: outcomes.get(k, 0) for k in ("direct", "after_replay", "not_reachable", "not_observable")},
            "not_reachable": [{"history": hid, **h["replay"]} for hid, h in histories.items() if h.get("compared_as") == "not_reachable"],
            "edited_terms": [{"where": f"{k[0][0]} {k[0][1]}", "version": k[1], "term": k[2], "true_for_someone": bool(n)} for k, n in sorted(true_for.items(), key=repr)],
            "edited_terms_never_exercised": [f"{k[0][0]} {k[0][1]} ({k[1]}): {k[2]}" for k, n in sorted(true_for.items(), key=repr) if not n],
            "patterns": _patterns(rows), "rows": rows, "histories": histories}


def _patterns(rows) -> list:
    c = Counter((r["state"], r["attrs"], r["person"], r["what"], r["before"], r["after"], r["kind"]) for r in rows)
    return [[*k, n] for k, n in sorted(c.items())]


# ── expected changes: rules expanded over the same histories ──

def _holds(cond: str, h: dict) -> bool:
    kind, _, arg = cond.partition(":")
    if kind == "entered":
        return h["at"].get(arg) is not None
    if kind == "not_entered":
        return h["at"].get(arg) is None
    if kind == "newer_than":  # a version newer than the one the document had when it last entered `arg`
        return h["at"].get(arg) is not None and h["version"] > h["at"][arg]
    if kind == "not_newer_than":
        return h["at"].get(arg) is not None and h["version"] == h["at"][arg]
    if kind == "pending":  # pending:<action>=<n>  number of parts recorded
        a, n = arg.split("=")
        return len(h["pending"].get(a, [])) == int(n)
    if kind == "pending_by":  # pending_by:<action>=<person>
        a, p = arg.split("=")
        return p in h["pending"].get(a, [])
    if kind == "not_pending_by":
        a, p = arg.split("=")
        return p not in h["pending"].get(a, [])
    raise ValueError(f"unknown condition {cond!r}")


def _value(v: str, h: dict) -> str:
    """`asof:<state>`: the version the document had when it last entered that state, labelled as reads are."""
    if isinstance(v, str) and v.startswith("asof:"):
        n = h["at"].get(v[5:])
        return NONE if n is None else "latest" if n == h["version"] else f"v{n}"
    return v


def _people_of(token: str, h: dict) -> set:
    """The people a rule names in this history. A person id names that person. Tokens are read from the history's own records (after
    a move, the person's new unit, positions and groups): `UNIT:<u>`, `POS:<p>`, `GROUP:<g>`, `ORG:<o>`, `ASSIGNED:<slot>` (the people
    named in that slot), `AUTHOR`, `INVITED` (the people the document was opened to), `ALL`; joined by `&`, every part must hold."""
    people, out, minus = h.get("people", {}), None, set()
    for part in token.split("&"):
        negate = part.startswith("!")
        part = part[1:] if negate else part
        kind, _, arg = part.partition(":")
        if arg == "@doc":  # the document's unit: its owner's unit when it was created (the fixture), not after a move
            arg = h.get("doc_unit") or ""
        elif arg.startswith("@"):  # the value of the document's attribute or choice of that name
            arg = str(h.get("attrs", {}).get(arg[1:], ""))
        if kind == "UNIT" and arg:
            s = {p for p, r in people.items() if r.get("unit") == arg}
        elif kind == "POS" and arg:
            s = {p for p, r in people.items() if arg.lower() in [x.lower() for x in r.get("positions", ())]}
        elif kind == "GROUP" and arg:
            s = {p for p, r in people.items() if arg.lower() in [x.lower() for x in r.get("groups", ())]}
        elif kind == "ORG" and arg:
            s = {p for p, r in people.items() if r.get("org") == arg}
        elif kind == "ASSIGNED" and arg:
            s = set(h.get("assigned", {}).get(arg, ()))
        elif part == "AUTHOR":
            s = {h.get("owner")} - {None}
        elif part == "INVITED":
            s = set(h.get("invited", ()))
        elif part == "ALL":
            s = set(people)
        elif kind in ("UNIT", "POS", "GROUP", "ORG", "ASSIGNED"):
            s = set()
        else:
            s = {part}
        if negate:
            minus |= s
        else:
            out = s if out is None else out & s
    return (set(people) if out is None else out) - minus


def _fill(value: str, h: dict, person: str) -> str:
    """`{person}`; `{first:<token>}` the first person of the cast (in its order) the token names; `{ids:<token>}` all of them, sorted."""
    import re

    order = list(h.get("people", {}))

    def one(m):
        kind, token = m.group(1), m.group(2)
        named = _people_of(token, h)
        if kind == "first":
            return next((p for p in order if p in named), "")
        return ",".join(sorted(named))
    return re.sub(r"\{(first|ids):([^}]*)\}", one, value.replace("{person}", person))


def _holds_for(cond: str, h: dict, person: str) -> bool:
    """A condition on the person and the history: `self_pending:<action>` (the person's part of it is recorded), `not_self_pending:<action>`."""
    kind, _, arg = cond.partition(":")
    if kind == "self_pending":
        return person in h["pending"].get(arg, [])
    if kind == "not_self_pending":
        return person not in h["pending"].get(arg, [])
    raise ValueError(f"unknown condition {cond!r}")


def expand(rules: list[dict], histories: dict, matched: list | None = None, walks: str = "standard") -> set:
    """Rules with `"walks": "coverage"` are read only when the coverage walks are replayed (their histories exist only there)."""
    out = set()
    for r in rules:
        if r.get("walks", "standard") == "coverage" and walks != "coverage":
            if matched is not None:
                matched.append(None)
            continue
        if r["state"] == "create" and r.get("if"):
            raise ValueError(f"a rule on creation cannot have `if` (it would not be applied): {r}")
        n = 0
        conds = [c for c in r.get("if", []) if not c.startswith(("self_pending", "not_self_pending"))]
        own = [c for c in r.get("if", []) if c.startswith(("self_pending", "not_self_pending"))]
        for hid, h in histories.items():
            if h["state"] != r["state"]:
                continue
            if any(str(h["attrs"].get(k)) not in ([str(x) for x in v] if isinstance(v, list) else [str(v)]) for k, v in r.get("where", {}).items()):
                continue
            if h["state"] != "create" and not all(_holds(c, h) for c in conds):
                continue
            n += 1
            for person in sorted(set().union(*[_people_of(t, h) for t in r["persons"]])):
                if h["state"] != "create" and not all(_holds_for(c, h, person) for c in own):
                    continue
                b, a = _value(r["before"], h), _value(r["after"], h)
                out.add((hid, person, r["what"], _fill(b, h, person), _fill(a, h, person)))
        if matched is not None:
            matched.append(n)
    return out


def compare(result: dict, rules: list[dict]) -> dict:
    got = Counter((r["history"], r["person"], r["what"], r["before"], r["after"]) for r in result["rows"])
    if any(n > 1 for n in got.values()):
        raise AssertionError("a measured row repeats")
    walks = result.get("walks", "standard")
    # Histories not compared: the engine refuses the release and the parts cannot be given again after it the same way
    # (not_reachable), or there is no point to release at (not_observable). Expected rows there are reported apart, never compared.
    as_ = {hid: h.get("compared_as") for hid, h in result["histories"].items()}
    refused = {hid for hid, a in as_.items() if a in ("not_reachable", "not_observable")}
    releasable = {hid: h for hid, h in result["histories"].items() if hid not in refused}
    matched_all: list = []
    want_all = expand(rules, result["histories"], matched_all, walks)
    not_observable = {r for r in want_all if as_.get(r[0]) == "not_observable"}
    not_reachable = {r for r in want_all if as_.get(r[0]) == "not_reachable"}
    matched: list = []
    want = expand(rules, releasable, matched, walks)
    got_s = set(got)
    attrs = {hid: _attrs_key(h["attrs"]) for hid, h in result["histories"].items()}
    state = {hid: h["state"] for hid, h in result["histories"].items()}
    pat = lambda rows: Counter((state[h], attrs[h], p, w, b, a) for h, p, w, b, a in rows)
    pw, pg = pat(want), pat(got_s)
    off = (got_s - want) | (want - got_s)
    # Attribution by cause (a diagnosis, never a pass): the rules are expanded again with the document's unit as the engine has it in
    # each history (`engine_unit`), not as it was at creation. A difference explained by the unit definition disappears; every other
    # difference stays, whichever history it is in.
    engine = {hid: (dict(h, doc_unit=h["engine_unit"]) if "engine_unit" in h else h) for hid, h in releasable.items()}
    want_engine = expand(rules, engine, None, walks)
    left = (got_s - want_engine) | (want_engine - got_s)
    attribution = {"differences": len(off), "explained_by_unit_definition": len(off - left), "unexplained": len(left),
                   "unexplained_rows": sorted(left)[:20], "all_explained": not left}
    # A history not reachable after a release is checked by its replay: the part given again that answered otherwise (who, the
    # action, the answer) must be one of that history's expected rows. A not-reachable history with no expected row is an unexpected
    # difference; expected rows in a not-observable history cannot be checked. Either makes the change unequal.
    # Every other expected row of a not-reachable history must come from a rule that declares it cannot occur after a release
    # (`unreachable_after_release`, with its `unreachable_reason`); an expected row neither checked nor declared makes the change unequal.
    for i, r in enumerate(rules):
        if r.get("unreachable_after_release") and not r.get("unreachable_reason"):
            raise ValueError(f"rule {i} declares unreachable_after_release without an unreachable_reason")
    declared = expand([r for r in rules if r.get("unreachable_after_release")], result["histories"], None, walks)
    by_hist: dict = {}
    for r in want_all:
        by_hist.setdefault(r[0], []).append(r)
    replay_checked, replay_bad, rows_by_replay, rows_declared = 0, [], 0, 0
    for hid, a in as_.items():
        if a != "not_reachable":
            continue
        rp = result["histories"][hid]["replay"]
        rows = by_hist.get(hid, [])
        hit = [r for r in rows if r[1] == rp["by"] and r[2].split("[")[0].split("@")[0] == f"action:{rp['action']}" and r[4] == rp["answer"]]
        if hit:
            replay_checked += 1
            rows_by_replay += len(hit)
        else:
            replay_bad.append((hid, rp["by"], rp["action"], rp["answer"], "no expected row" if not rows else "not the expected answer"))
        for r in rows:
            if r in hit:
                continue
            if r in declared:
                rows_declared += 1
            else:
                replay_bad.append((*r, "expected row neither checked by the part given again nor declared unreachable after a release"))
    ok = want == got_s and not replay_bad and not not_observable
    tested = bool(want or got_s or replay_checked)  # nothing expected, measured or checked by replay: not tested
    return {"equal": tested and ok, "status": "not_tested" if not tested else "equal" if ok else "unequal",
            "replay_checked": replay_checked, "rows_checked_by_replay": rows_by_replay, "rows_declared_unreachable": rows_declared,
            "replay_mismatches_n": len(replay_bad), "replay_mismatches": replay_bad[:50],
            "histories_per_rule": matched, "rules_matching_no_history": [i for i, n in enumerate(matched) if n == 0], "rules_for_coverage_walks_only": [i for i, n in enumerate(matched) if n is None],
            "rules_never_matched": [f"rule {i}: {rules[i]['state']} {rules[i]['what']} {rules[i].get('where', '')} {rules[i].get('if', '')}".strip()
                                    for i, n in enumerate(matched) if n == 0 and not matched_all[i]],
            "rules_not_observable": [f"rule {i}: {rules[i]['state']} {rules[i]['what']} {rules[i].get('where', '')} {rules[i].get('if', '')}".strip()
                                     for i, n in enumerate(matched) if n == 0 and matched_all[i]],
            "histories_compared": dict(Counter(a or "-" for a in as_.values())),
            "not_observable_n": len(not_observable), "not_observable": sorted(not_observable)[:50],
            "not_reachable_n": len(not_reachable), "not_reachable": sorted(not_reachable)[:50],
            "release_refused_reasons": dict(Counter(r.split(": ", 1)[-1] for h in result["histories"].values() for r in h.get("release_refused", []))),
            "expected_rows": len(want), "measured_rows": len(got_s),
            "unexpected": sorted(got_s - want)[:50], "missing": sorted(want - got_s)[:50], "unexpected_n": len(got_s - want), "missing_n": len(want - got_s),
            "unit_attribution": attribution,
            "undistinguished": undistinguished(rules, result["histories"], result.get("walks", "standard")),
            "patterns": [[*k, pw.get(k, 0), pg.get(k, 0)] for k in sorted(set(pw) | set(pg))]}


def undistinguished(rules: list[dict], histories: dict, walks: str = "standard") -> list[str]:
    """Pairs of roles a rule's comparison cannot tell apart: writing the other role in the rule's people (`AUTHOR` for `INVITED`,
    one named slot for another, or the reverse, also inside `&`/`!` tokens) gives the same expected rows on these histories, so a
    wrong role there would not show. Empty rules (no rows) are left out."""
    import re

    slots = sorted({s for h in histories.values() for s in h.get("assigned", {})})
    vocab = ["AUTHOR", "INVITED", *(f"ASSIGNED:{s}" for s in slots)]
    out = []
    for i, r in enumerate(rules):
        if r.get("walks", "standard") == "coverage" and walks != "coverage":
            continue
        base = expand([r], histories, None, walks)
        if not base:
            continue
        used = {a for t in r["persons"] for a in vocab if re.search(rf"(^|[&!]){re.escape(a)}($|&)", t)}
        for a in sorted(used):
            for b in vocab:
                if b == a:
                    continue
                r2 = dict(r, persons=[re.sub(rf"(^|[&!]){re.escape(a)}(?=$|&)", lambda m: m.group(1) + b, t) for t in r["persons"]])
                if expand([r2], histories, None, walks) == base:
                    out.append(f"rule {i} ({r['state']} {r['what']}): {a} ~ {b}")
    return out


# ── table check: a file's own walk against a table of expected answers ──

def _applies(r: dict, state: str, choices: dict) -> bool:
    return r["state"] == state and all(str(choices.get(k)) in ([str(x) for x in v] if isinstance(v, list) else [str(v)])
                                       for k, v in r.get("where", {}).items())


def _expected_slot(r: dict, h: dict) -> str:
    """A slot of the table: `from` and `except` as people or tokens (see `_people_of`), `min`, `max`, `odd`, written as `_slot_value` writes it."""
    ids = set().union(*[_people_of(t, h) for t in r.get("from", [])]) - set().union(*[_people_of(t, h) for t in r.get("except", [])])
    return f"from={','.join(sorted(ids & set(h['people'])))};min={r.get('min', 1)};max={r.get('max')};odd={bool(r.get('odd', False))}"


def _cast_history(sp, attrs: dict) -> dict:
    """The people as the fixture gives them, for creation (no history yet)."""
    people = {pid: {"org": p.get("org"), "unit": p.get("unit"), "positions": list(p.get("positions", ())), "groups": list(p.get("groups", ()))}
              for pid, p in sp.people.items()}
    return {"people": people, "assigned": {}, "owner": sp.owner, "doc_unit": sp.people.get(sp.owner, {}).get("unit"), "invited": list(sp.invited),
            "attrs": attrs, "at": {}, "version": 1}


def table_check(name: str, table: dict, walks: str = "standard") -> dict:
    """Every distinct history of the workflow's own walks (`walks`: the request-grid walks, or with `coverage` the coverage
    package's walks and variants, as `_sources` makes them), in the states the table checks (`check_states`, default every state
    of the file), against `table`:
      `reads`    state, where, persons, open, find, guidance (anyone not listed: none);
      `actions`  state, where, action, options (a choice's options it applies to; left out: every option), persons, to, entries
                 (the full result for those people, `{<choice>}` standing for the option; everyone else refused);
      `slots`    state (or "create"), action, where, slot, from, except, min, max, odd: who may be named;
      `create`   persons, result (`{<attribute>}` standing for the value given at creation);
      `states`   states the walks must visit.
    People are named as in the rules of the replay comparison (`_people_of`), read from each history. Actions and slots of the file
    missing from the table, and of the table missing from the file, are flagged. An action with a choice is checked under every option
    (`options` in a table row); none of the published tables has an action with a choice, so that path is not exercised by them."""
    spec = load_spec(name)
    machine = spec.machine()
    text = spec.workflow_path.read_text(encoding="utf-8")
    model = model_mod.from_machine(name, machine)
    walks_raised: list = []
    sources = _sources(name, spec, machine, walks, walks_raised)
    checked = table.get("check_states") or list(machine.states)
    bad, flags, compared, seen, visited = [], [], Counter(), set(), Counter()
    in_table = {(r["state"], r["action"]) for r in table.get("actions", [])}
    explained: set = set()  # mismatches that disappear when the expectation uses the engine's unit of the document (attribution only)
    slots_in_table = {(r["state"], r.get("action"), r["slot"]) for r in table.get("slots", [])}
    for state in checked:
        if state not in machine.states:
            flags.append(f"state {state!r} of the table is not in the file")
            continue
        for action in machine.actions(state):
            t = machine.transition(state, action)
            if t.event is None and (state, action) not in in_table:
                flags.append(f"{state} → {action}: in the file, not in the table")
    for state in machine.states:  # who an action may name is checked in every state, not only those whose answers the table checks
        for action in machine.actions(state):
            for slot in machine.transition(state, action).assign:
                if (state, action, slot) not in slots_in_table:
                    flags.append(f"{state} → {action}: slot {slot} in the file, not in the table")
    for slot in (machine.create.assign if machine.create else {}):
        if ("create", None, slot) not in slots_in_table:
            flags.append(f"create: slot {slot} in the file, not in the table")
    for state, action in sorted(in_table):
        if machine.transition(state, action) is None:
            flags.append(f"{state} → {action}: in the table, not in the file")
    for state, action, slot in sorted(slots_in_table, key=repr):
        t = machine.create if state == "create" else machine.transition(state, action)
        if t is None or slot not in t.assign:
            flags.append(f"{state} → {action}: slot {slot} in the table, not in the file")

    def names(r, h, user):
        return any(user in _people_of(t, h) for t in r["persons"])

    def expected_read(state, h, user):
        for r in table.get("reads", []):
            if _applies(r, state, h["attrs"]) and names(r, h, user):
                return r
        return {"open": NONE, "find": NONE}

    def expected_action(state, h, action, choice, option, user):
        for r in table.get("actions", []):
            if r["action"] != action or not _applies(r, state, h["attrs"]) or not names(r, h, user):
                continue
            if choice and "options" in r and option not in r["options"]:
                continue
            result = f"to:{r['to']}|{r.get('entries', '')}"
            return result.replace("{" + choice + "}", option) if choice else result
        return None  # refused

    for prefix, sp, vlabel, gen, _checks in sources:
        for path_id, idx, world in gen:
            doc = world.documents[sp.doc_id]
            tl = doc.timeline
            key = (prefix, repr(tl.entries), tuple(sorted(doc.invited)), repr(sorted(_people(world).items())) if walks == "coverage" else None)
            if key in seen:
                continue
            seen.add(key)
            hid, state = f"{prefix}{path_id}@{idx}", tl.state
            visited[state] += 1
            choices = dict(tl.choices(), **({"variant": vlabel} if walks == "coverage" else {}))
            h = {"at": {s: tl.version_at(s) for s in machine.states}, "version": tl.version, "attrs": choices, "people": _people(world),
                 "assigned": {k: list(v) for k, v in tl.assigned().items()}, "owner": doc.owner, "invited": sorted(doc.invited),
                 "doc_unit": sp.people.get(doc.owner, {}).get("unit")}
            ctx = world.context(doc)
            he = dict(h, doc_unit=ctx.unit)  # the same history with the document's unit as the engine has it (for attribution only)
            actx = replace(ctx, assigned=tl.assigned(), choices=tl.choices())
            members = world.members(doc.workspace)
            for r in table.get("slots", []):  # slots in every state the walks visit
                if r["state"] != state or not _applies(r, state, choices):
                    continue
                t = machine.transition(state, r["action"])
                compared["slot"] += 1
                got_s, want_s = _slot_value(t, r["slot"], members, actx), _expected_slot(r, h)
                if got_s != want_s:
                    bad.append([hid, state, "-", f"slot:{r['action']}.{r['slot']}", want_s, got_s])
                    if got_s == _expected_slot(r, he):
                        explained.add(len(bad) - 1)
            if state not in checked:
                continue
            vworld = _situation(world, name, machine, text)  # this situation in a world built with the file's own version
            for user in sorted(world.users):
                person = world.person(user, doc.workspace)
                want, want_e = expected_read(state, h, user), expected_read(state, he, user)
                got = {"open": _label(readable_version(tl, person, ctx), tl), "find": _label(readable_version(tl, person, ctx, for_search=True), tl)}
                for what in ("open", "find"):
                    compared["read"] += 1
                    if got[what] != _value(want[what], h):
                        bad.append([hid, state, user, what, _value(want[what], h), got[what]])
                        if got[what] == _value(want_e[what], he):
                            explained.add(len(bad) - 1)
                if got["open"] != NONE or got["find"] != NONE:
                    compared["read"] += 1
                    g = _guidance(tl, person, ctx)
                    if g != want.get("guidance", NONE):
                        bad.append([hid, state, user, "guidance", want.get("guidance", NONE), g])
                        if g == want_e.get("guidance", NONE):
                            explained.add(len(bad) - 1)
                for action in machine.actions(state):
                    t = machine.transition(state, action)
                    if t.event:
                        continue
                    variants = [(None, None)] if not t.choose else [(c, x) for c, xs in sorted(t.choose.items()) for x in xs]
                    for choice, option in variants:
                        inp = input_for(model, vworld, sp, model.edge(state, action), option)
                        got_a = _attempt(vworld, sp, user, action, inp)
                        want_a = expected_action(state, h, action, choice, option, user)
                        compared["action"] += 1
                        if (want_a is None and not got_a.startswith("refused")) or (want_a is not None and got_a != want_a):
                            what = f"action:{action}" + (f"[{choice}={option}]" if choice else "")
                            bad.append([hid, state, user, what, want_a or "refused", got_a])
                            want_ae = expected_action(state, he, action, choice, option, user)
                            if (want_ae is None and got_a.startswith("refused")) or (want_ae is not None and got_a == want_ae):
                                explained.add(len(bad) - 1)
    if walks_raised:
        raise RuntimeError(f"{len(walks_raised)} walk(s) could not be replayed with the file's own version: {walks_raised[:3]}")
    create = table.get("create", {})
    for prefix, sp, vlabel, _gen, _checks in sources:
        for variant in sp.variants():
            hc = _cast_history(sp, dict(variant, **({"variant": vlabel} if walks == "coverage" else {})))
            allowed = set().union(*[_people_of(x, hc) for x in create.get("persons", [])])
            if machine.create is not None:
                w = build_cast(sp, machine)
                owner = w.users[sp.owner]
                cctx = Context(author_id=sp.owner, unit=owner.unit, members=w.members(sp.workspace))
                for r in table.get("slots", []):
                    if r["state"] != "create" or not _applies(r, "create", hc["attrs"]):
                        continue
                    compared["slot"] += 1
                    got_s, want_s = _slot_value(machine.create, r["slot"], w.members(sp.workspace), cctx), _expected_slot(r, hc)
                    if got_s != want_s:
                        bad.append([f"create:{prefix}{_attrs_key(variant)}", "create", "-", f"create.slot:{r['slot']}", want_s, got_s])
            for user, got_c in _create(sp, machine, name, variant).items():
                compared["create"] += 1
                want_c = create.get("result") if user in allowed else None
                for k, v in variant.items():  # `{attribute}` in the expected result: the value given at creation in this variant
                    want_c = want_c and want_c.replace("{" + k + "}", str(v))
                if want_c is not None:
                    want_c = _fill(want_c, hc, user)
                if (want_c is None and not got_c.startswith("refused")) or (want_c is not None and got_c != want_c):
                    bad.append([f"create:{prefix}{_attrs_key(variant)}", "create", user, "create", want_c or "refused", got_c])
    not_visited = [s for s in table.get("states", []) if visited[s] == 0]
    return {"workflow": name, "walks": walks, "distinct_histories": len(seen), "histories_by_state": dict(visited), "checked_states": checked,
            "states_not_visited": not_visited, "flags": flags, "compared": dict(compared), "mismatches": len(bad), "first_mismatches": bad[:30],
            "unit_attribution": {"differences": len(bad), "explained_by_unit_definition": len(explained), "unexplained": len(bad) - len(explained),
                                 "unexplained_rows": [b for i, b in enumerate(bad) if i not in explained][:20], "all_explained": len(explained) == len(bad)},
            "equal": not bad and not not_visited and not flags}


def main(argv: list[str]) -> None:
    if argv[:1] == ["--table"]:
        walks = argv[argv.index("--walks") + 1] if "--walks" in argv else "standard"
        out = table_check(argv[1], json.loads(Path(argv[2]).read_text(encoding="utf-8")), walks)
        if "--json" in argv:
            Path(argv[argv.index("--json") + 1]).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(out, indent=1, ensure_ascii=False))
        return
    if argv[:1] == ["--cast"]:
        spec = load_spec(argv[1])
        for pid, p in spec.people.items():
            print(pid, json.dumps(p, sort_keys=True))
        return
    name, original, edited = argv[0], Path(argv[1]), Path(argv[2])
    walks = argv[argv.index("--walks") + 1] if "--walks" in argv else "standard"
    out = study(name, original, edited, walks)
    if "--expected" in argv:
        rules = json.loads(Path(argv[argv.index("--expected") + 1]).read_text(encoding="utf-8"))
        out["expected_rules"] = rules
        out["check"] = compare(out, rules)
    if "--json" in argv:
        Path(argv[argv.index("--json") + 1]).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    brief = {k: v for k, v in out.items() if k not in ("rows", "expected_rules", "histories", "patterns")}
    if "check" in brief:
        brief["check"] = {k: v for k, v in brief["check"].items() if k != "patterns"}
    print(json.dumps(brief, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
