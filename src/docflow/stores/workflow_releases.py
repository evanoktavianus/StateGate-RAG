"""Releasing a new version of a workflow to the documents already under it.

A workflow file that is saved is only staged (`workflow_files.WorkflowFiles`): nothing a person sees changes. A version goes
live only through `World.release`, and then every document under that workflow follows it at once, new and old alike.
Nothing in a document's history is changed or migrated: where it stands is read off the history (`state_history`), so the
released version is applied to the same history.

A release is refused, and the version in force stays, when the history of a document under the workflow holds something the new
version cannot read (`check`), when the world does not hold every document of the workflow that its repository holds, or when the
person making it may not release. Any difference in what the text says (`rules_changed`: everything but comments and whitespace),
any gain for anyone (`widenings`: a document or a newer version of it, an action, a way out of a state that had none), and the
first release of a workflow are not made at once: the release is kept as PENDING in the release log, and goes live when a
different known person who may approve it approves it (`World.approve_release`). Serving an older version and a change of
guidance are not gains, though a change of guidance still needs the second person.

What a release would change is worked out by `impact`, for every document and every person known: who gains or loses a version,
whose version or guidance changes, what actions they may take, by the same decision functions as every request. It is worked out on a
copy of the world taken under the reader lock (`World._snapshot`), with no lock held, and says which state of the world it is "as of"
(`as_of_seq`). Each row has a `class`: people and documents alike in what the rules read of them (their attributes, their
relation to the document, its state) are of one class, so the report is worked out once for each class.

The second person approves the TEXT that was released: `World.approve_release` takes the digest of that text and refuses any other. The impact
report is shown to the approver by a preview (`dry_run`), as information; the approval does not depend on it and works out no impact. Under the
writer lock the approval makes again the checks the release made (`check`, the documents the repository holds, the rights of both people) and
the swap, and holds it for milliseconds: a request is never held off by the work of a release.

A release is one step: the checked version replaces the old one for every document at once, under the world's writer lock, and
every request (one call of the document service) holds the reader lock from start to end, so no request sees two versions.
Rolling back is releasing an earlier version again, through the same steps. Every attempt, accepted, pending, refused or expired,
is kept in the world's release log, with the state it was worked out as of.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone

from ..access_control.access_policy_engine.access import readable_version, resolve
from ..access_control.access_policy_engine.machine import Machine
from ..access_control.access_policy_engine.who import class_key, covers, reads_identity


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def machine_from_text(text: str) -> Machine:
    """A workflow from its YAML text, read and checked as a file is; raises `InvalidWorkflow` listing every problem."""
    return Machine.from_text(text)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class LockUpgrade(RuntimeError):
    """A thread holding the reader lock asked for the writer lock."""


class ReleaseRefused(Exception):
    """`World.approve_release` did not approve; `report` says why (a plain dict)."""

    def __init__(self, report: dict) -> None:
        super().__init__("; ".join(report.get("reasons", [])) or "refused")
        self.report = report


class RulesDiverged(RuntimeError):
    """The rules a world runs under are not those of its released version text."""


class ReadWriteLock:
    """Many readers at once, or one writer. A writer may take the lock again, and may read, while it holds it (an outside event
    acts inside an action); a reader may read again. A thread that holds only the reader lock must not ask for the writer lock.
    A writer that is waiting goes first: new readers wait behind it (a thread already reading may read again), so a steady stream
    of requests cannot hold off an action or a release for ever.

    Each thread keeps a stack of what it took: "r1" (counted among the readers), "n" (a read inside a read) or "w" (a read inside
    its own write, not counted). A release pops what the matching take pushed, so a read taken inside a write and ended after the
    write has ended is not taken from the count of readers."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._readers = 0
        self._writer: int | None = None
        self._depth = 0
        self._waiting = 0  # writers waiting for the lock
        self._local = threading.local()
        self.on_wait = None  # optional: `on_wait(kind, waited, held)` at the end of every hold ("read" or "write", in seconds)

    def reading(self) -> _Reading:
        return _Reading(self)

    def writing(self) -> _Writing:
        return _Writing(self)

    def _stack(self) -> list:
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = self._local.stack = []
        return stack

    def _acquire_read(self) -> None:
        stack = self._stack()
        if self._writer == threading.get_ident():
            stack.append("w")
        elif "r1" in stack:
            stack.append("n")
        else:
            with self._cond:
                while self._writer is not None or self._waiting:
                    self._cond.wait()
                self._readers += 1
            stack.append("r1")

    def _release_read(self) -> None:
        if self._stack().pop() == "r1":
            with self._cond:
                self._readers -= 1
                assert self._readers >= 0, "more readers released than taken"
                if self._readers == 0:
                    self._cond.notify_all()

    def _acquire_write(self) -> None:
        me = threading.get_ident()
        if "r1" in self._stack() and self._writer != me:
            # it would wait for its own read to end, for ever: no engine path does this (a request only reads), so it is a bug
            raise LockUpgrade("a thread that holds the reader lock cannot take the writer lock (change the world outside the request)")
        with self._cond:
            if self._writer == me:
                self._depth += 1
                return
            self._waiting += 1
            try:
                while self._writer is not None or self._readers:
                    self._cond.wait()
            finally:
                self._waiting -= 1
            self._writer, self._depth = me, 1

    def _release_write(self) -> None:
        with self._cond:
            self._depth -= 1
            if self._depth == 0:
                self._writer = None
                self._cond.notify_all()


class _Reading:
    __slots__ = ("lock", "asked", "got")

    def __init__(self, lock: ReadWriteLock) -> None:
        self.lock = lock

    def __enter__(self) -> None:
        hook = self.lock.on_wait
        if hook is None:
            self.asked = None
            self.lock._acquire_read()
            return
        self.asked = time.perf_counter()
        self.lock._acquire_read()
        self.got = time.perf_counter()

    def __exit__(self, *exc) -> None:
        self.lock._release_read()
        if self.asked is not None and self.lock.on_wait is not None:
            self.lock.on_wait("read", self.got - self.asked, time.perf_counter() - self.got)


class _Writing:
    __slots__ = ("lock", "asked", "got")

    def __init__(self, lock: ReadWriteLock) -> None:
        self.lock = lock

    def __enter__(self) -> None:
        hook = self.lock.on_wait
        if hook is None:
            self.asked = None
            self.lock._acquire_write()
            return
        self.asked = time.perf_counter()
        self.lock._acquire_write()
        self.got = time.perf_counter()

    def __exit__(self, *exc) -> None:
        self.lock._release_write()
        if self.asked is not None and self.lock.on_wait is not None:
            self.lock.on_wait("write", self.got - self.asked, time.perf_counter() - self.got)


# ── What a history holds that a new version must still read ───────────────────────────────────────────────


def _pending(timeline) -> dict[str, list]:
    """The actions with people's parts recorded but not complete: the trailing run of `given` and `evidence` entries."""
    out: dict[str, list] = {}
    for entry in reversed(timeline.entries):
        if entry[0] not in ("given", "evidence"):
            break
        out.setdefault(entry[1], []).append(entry)
    return out


def _same_action(a, b) -> bool:
    """Whether two definitions of an action are the same: where it goes, who may take it (the same set of terms, in any order),
    what it requires, whom it assigns, what it chooses, the outside event that fires it and the attributes it applies to."""
    def key(t):
        return (t.to, None if t.by is None else frozenset(map(repr, t.by)), repr(t.requires), repr(t.assign), repr(t.choose), t.event, repr(t.when), repr(t.unless))
    return a is not None and b is not None and key(a) == key(b)


def check(documents, old: Machine | None, new: Machine) -> list[str]:
    """Why `new` cannot be released to `documents` (the live documents under the workflow), or an empty list.

    (a) a document is in a state the new version does not have;
    (b) a document holds an attribute or choice value the new version does not allow, or names one it does not declare;
    (c) a document has people's parts of an action half collected (approvals, signatures) and that action's definition in the
        document's state (where it goes, who may take it, what it requires, whom it assigns, what it chooses, the outside
        event that fires it) differs, or the action is gone. Only the set of who may take it counts, not its order.
    Nothing else in a history depends on the workflow: which version a `{from: state}` rule serves is read off the history by the
    state's name (`version_at`), the same under any version of the workflow, and a version that names a state it does not have is
    not a valid workflow. Named people the new version does not use are read as before. So nothing more is refused.
    """
    problems: list[str] = []
    declared = dict(new.attributes)
    options = new.choices()
    for doc in documents:
        tl = doc.timeline
        state = tl.state
        if state not in new.states:
            problems.append(f"{doc.id}: is in state {state!r}, which the new version does not have")
            continue
        for name, value in tl.choices().items():
            if name in declared:
                allowed = declared[name]
                if allowed is not None and value not in allowed:
                    problems.append(f"{doc.id}: holds {name} = {value!r}, which the new version does not allow (allowed: {list(allowed)})")
            elif name in options:
                if value not in options[name]:
                    problems.append(f"{doc.id}: holds the choice {name} = {value!r}, which the new version does not offer (options: {options[name]})")
            else:
                problems.append(f"{doc.id}: holds {name} = {value!r}, which the new version does not declare as an attribute or a choice")
        for action, run in _pending(tl).items():
            parts = sum(1 for e in run if e[0] == "given")
            before, after = (old.transition(state, action) if old is not None else None), new.transition(state, action)
            if after is None:
                problems.append(f"{doc.id}: has {parts} part(s) of {action!r} recorded in {state!r}, an action the new version does not accept there")
            elif not _same_action(before, after):
                problems.append(f"{doc.id}: has {parts} part(s) of {action!r} recorded in {state!r}, and the new version changes what that action is (to, who may take it, what it requires, what it assigns or chooses, or the event that fires it)")
    return problems


def rules_changed(old: Machine | None, new: Machine) -> list[str]:
    """What differs between two versions of a workflow. ANY difference in what the text says needs a second person: where a new document
    starts, the name, `default_access`, `create`, the access rules (with their guidance), the transitions of every state, the guidance
    of the states and the attributes with their allowed values. Only comments and whitespace do not. A workflow with no version in force
    (its first release) is a change of everything."""
    if old is None:
        return ["the first release of the workflow"]
    parts = (("name", old.name, new.name), ("where a new document starts", old.initial, new.initial),
             ("default_access", old.default_access, new.default_access), ("create", old.create, new.create),
             ("access rules", old.access, new.access), ("guidance of the states", old.guidance, new.guidance),
             ("attributes and their allowed values", old.attributes, new.attributes),
             ("transitions (where they go, who may take them, what they require, assign or choose, their event)", old.states, new.states))
    return [f"the {what} differ" for what, a, b in parts if a != b]


def widening_rows(impact_: dict) -> list[tuple]:
    """The rows of an impact report that give someone more: (kind, document, person, mode or actions, class), in the order the report has
    them (the digest of a set of rows does not depend on their order, so they are not sorted).
    none (`exits_added`) is a row without a document or person."""
    rows = [("gain", r["doc"], r["person"], r["mode"], r["class"]) for r in impact_["gains"]]
    rows += [("newer", r["doc"], r["person"], r["mode"], r["class"]) for r in impact_["version_changes"]
             if isinstance(r["before"], int) and isinstance(r["after"], int) and r["after"] > r["before"]]
    rows += [("action", r["doc"], r["person"], tuple(r["actions"]), r["class"]) for r in impact_["action_gains"]]
    rows += [("exit", e["state"], "", tuple(e["actions"]), "") for e in impact_["exits_added"]]
    return rows


def widening_classes(rows: list[tuple]) -> list[str]:
    """The classes of the rows (people and documents alike in what the rules read of them are of one class): what a release is said to give."""
    return sorted({r[-1] for r in rows if r[0] != "exit"})


_MASK = (1 << 256) - 1


def rows_digest(rows: list[tuple]) -> str:
    """A fingerprint of exactly these rows, whatever their order: the number of rows and the sum, modulo 2**256, of the SHA-256 of each. It
    is worked out row by row in a Python loop that gives other threads their turn, never in one long call."""
    total = 0
    n = 0
    for n, row in enumerate(rows, 1):
        total = (total + int.from_bytes(hashlib.sha256(repr(row).encode("utf-8")).digest(), "big")) & _MASK
        if n % 2048 == 0:
            time.sleep(0)
    return f"{len(rows)}:{total:064x}"


def normal_id(who) -> str:
    """A person's id as it is compared for being the same person: Unicode-normalised, without invisible characters, trimmed, case-folded."""
    import unicodedata

    text = unicodedata.normalize("NFKC", who if isinstance(who, str) else "")
    return "".join(c for c in text if unicodedata.category(c) != "Cf").strip().casefold()


_id_matters = reads_identity  # the one definition is beside `covers` (who.py)
_base_key = class_key


def _class_of(*parts) -> str:
    """A short name for a kind of change: what happened, to whom as the rules see them (their attributes and their relation to the document),
    in which state of the document. People and documents that are alike in those ways are of one class."""
    import hashlib

    return hashlib.sha1(repr(parts).encode("utf-8")).hexdigest()[:16]


def impact(world, name: str, new: Machine, old: Machine | None = None, *, classes: bool = True) -> dict:
    """For every live document under workflow `name` and every person the world knows: the version they open, the version a
    search finds for them, the guidance they get, and the actions they may take, now and under `new`, with the same decision
    functions as a request. Only the changes are listed, each row with its `class` (see `_class_of`). `exits_added` lists every state
    that has no action today and gets one under `new` (a way out of a final state), whether or not a document is in it now. `old` is the
    version in force.

    Documents with the same history, owner, workspace and invitations share one decision, and so do the people of a document who
    have the same attributes and are not named by it (not its author, not invited, not assigned): the answer is the same, so it is
    made once. `classes=False` decides every person on every document (the same report, slower; it is what the grouping is checked
    against). A workflow that can tell people apart by their address or id is decided person by person."""
    from .state_history import Timeline

    documents = [d for d in world.documents.values() if d.workflow == name]
    per_person = not classes or _id_matters(old, new)
    people: dict[str, list] = {}
    templates: dict = {}
    gains, losses, version_changes, guidance_changes, action_gains, action_losses = [], [], [], [], [], []

    def of(ws: str) -> list:
        if ws not in people:
            people[ws] = [(user, p, _base_key(p)) for user in world.users for p in (world.person(user, ws),)]
        return people[ws]

    def decide(before_tl, after_tl, person, ctx, doc) -> tuple:
        return (readable_version(before_tl, person, ctx, for_search=False), readable_version(after_tl, person, ctx, for_search=False),
                readable_version(before_tl, person, ctx, for_search=True), readable_version(after_tl, person, ctx, for_search=True),
                _guidance(before_tl, person, ctx), _guidance(after_tl, person, ctx),
                _may_take(before_tl, doc, person, ctx), _may_take(after_tl, doc, person, ctx))

    def template(doc) -> list:
        before_tl, after_tl = doc.timeline, Timeline(new, doc.timeline.entries)
        persons = of(doc.workspace)
        ctx = world.read_context(doc)  # the impact reads no requirement and no one but each person: no digest, no people of the workspace
        assigned = before_tl.assigned()
        named = {doc.owner, *doc.invited, *before_tl.assigned_everyone()}
        relation = {u: (u == doc.owner, u in doc.invited, tuple(sorted(r for r, ids in assigned.items() if u in ids))) for u in named}
        state = before_tl.state
        chosen = tuple(sorted(before_tl.choices().items()))  # the choices and attributes the rules read of the document: a secret one is not a public one
        shared: dict = {}
        rows = []
        for user, person, base in persons:
            if per_person or user in named:
                res = decide(before_tl, after_tl, person, ctx, doc)
            else:
                res = shared.get(base)
                if res is None:
                    res = shared[base] = decide(before_tl, after_tl, person, ctx, doc)
            oa, ob, fa, fb, ga, gb, ta, tb = res
            rel = relation.get(user)
            for mode, a, b in (("open", oa, ob), ("find", fa, fb)):
                if a != b:
                    rows.append(("v", user, mode, a, b, _class_of("v", mode, a is None, b is None, isinstance(a, int) and isinstance(b, int) and b > a, state, base, rel, chosen)))
            if ga != gb:
                rows.append(("g", user, ga, gb))
            if tb - ta:
                rows.append(("+", user, state, sorted(tb - ta), _class_of("+", state, sorted(tb - ta), base, rel, chosen)))
            if ta - tb:
                rows.append(("-", user, state, sorted(ta - tb), _class_of("-", state, sorted(ta - tb), base, rel, chosen)))
        return rows

    for doc in documents:
        key = (doc.workspace, doc.owner, repr(doc.timeline.entries), frozenset(doc.invited)) if classes else doc.id
        rows = templates.get(key)
        if rows is None:
            rows = templates[key] = template(doc)
        for kind, user, *rest in rows:
            if kind == "v":
                mode, a, b, cls = rest
                (gains if a is None else losses if b is None else version_changes).append({"doc": doc.id, "person": user, "mode": mode, "before": a, "after": b, "class": cls})
            elif kind == "g":
                guidance_changes.append({"doc": doc.id, "person": user, "before": rest[0], "after": rest[1]})
            else:
                (action_gains if kind == "+" else action_losses).append({"doc": doc.id, "person": user, "state": rest[0], "actions": rest[1], "class": rest[2]})
    exits_added = [{"state": s, "actions": sorted(new.actions(s))} for s in new.states
                   if old is not None and s in old.states and not old.actions(s) and new.actions(s)]
    return {"documents": len(documents), "people": len(world.users), "gains": gains, "losses": losses,
            "version_changes": version_changes, "guidance_changes": guidance_changes,
            "action_gains": action_gains, "action_losses": action_losses, "exits_added": exits_added}


def _may_take(tl, doc, person, ctx) -> frozenset:
    """The actions the person may take on the document where it stands: those of its state whose `by` covers them (an action an
    outside event fires is no person's), with the standing `World.act` asks for first. Whether an action's requirement is met is
    not asked here: that is a condition of taking it, not a right to."""
    m = tl.machine
    if m.default_access != "deny" and person.role is None and person.id not in doc.invited and person.id != doc.owner and person.id not in tl.assigned_everyone():
        return frozenset()
    c = replace(ctx, actor=person, assigned=tl.assigned(), choices=tl.choices())
    return frozenset(a for a, t in m.states.get(tl.state, {}).items() if t.event is None and t.applies(c.choices) and covers(t.by, person, c))


def widenings(report: dict) -> list[str]:
    """Why a release gives someone more than the version in force does (the reasons that need a second person's approval):
    a person newly reaches a document, reaches a newer version of one, or may newly take an action, or a state that had no way
    out gets one. Empty when the release only keeps or narrows what people can do."""
    out: list[str] = []
    if report["gains"]:
        out.append(f"{len(report['gains'])} (document, person, mode) pair(s) gain access")
    newer = [r for r in report["version_changes"] if isinstance(r["before"], int) and isinstance(r["after"], int) and r["after"] > r["before"]]
    if newer:
        out.append(f"{len(newer)} (document, person, mode) pair(s) reach a newer version")
    if report["action_gains"]:
        out.append(f"{len(report['action_gains'])} (document, person) pair(s) may take an action they could not")
    for e in report["exits_added"]:
        out.append(f"state {e['state']!r} had no way out and now has {e['actions']}")
    return out


def _guidance(tl, person, ctx) -> str | None:
    rule = resolve(tl, person, ctx)
    return tl.machine.guidance_for(tl.state, tl.choices(), rule.guidance if rule else None)


def counts(report: dict) -> dict:
    return {k: (len(v) if isinstance(v, list) else v) for k, v in report.items()}
