"""A small world to test workflows in: organizations, people, workspaces, documents under workflows.

Everything the engine leaves to the host lives here, in memory: who has which role in which
workspace, who a document was opened to, and which workflow each document is under. Documents
can be added at any time, each under any workflow in the registry.

    world = World(workflows={"policy": Machine.load(...), "report": Machine.load(...)})
    world.add_org("O1"); world.add_user("u1", org="O1"); world.add_workspace("W1", org="O1", members={"u1": "contributor"})
    world.add_document("d1", workspace="W1", owner="u1", workflow="policy")
    world.act("d1", "u1", "submit", input={"reviewer": ["qa1"]})
    world.readable_version("d1", "someone")

What keeps the rules in force fixed: `World.workflows` is read only, a version goes live only through `release` and `approve_release`,
and the rules a world runs are compared with what its released text says (`verify_rules`) before anything is written to a repository
and before a release. An action (`act`) checks only that each document runs the Machine object released for its workflow, not what that
Machine's rules say. Rules changed in place by code running in the same process (the private part of a frozen mapping, `object.__setattr__`)
are found at the next write to a repository (`world_store`, which calls `verify_rules`) or at the next release (`release` takes a snapshot,
which calls `verify_rules`); a world with no repository finds them only at the next release. Rules change only through a release; changes
made inside the engine's own process are outside what this guards against.

Host code changes people, workspaces and documents only through the world's own operations (`add_user`, `add_workspace`, `add_document`,
`invite`, `act`, and `writing()` around anything else). A change made by writing into `world.users` or `world.documents` directly does not move `seq` and is not written to a store.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone

from ..access_control.access_policy_engine import access as accessmod
from ..access_control.access_policy_engine.access import readable_version, resolve
from ..access_control.access_policy_engine import who as whomod
from ..access_control.access_policy_engine.machine import Machine, digest as rules_digest
from ..access_control.access_policy_engine.who import covers
from ..support.model import NO_GROUP, Context, Person, Refused
from .documents import UNSET, Document
from .people_roles_units import User, Workspace
from .state_history import STAFF_CHANGE, Timeline
from ..support.model import InvalidWorkflow
from .workflow_releases import (ReadWriteLock, ReleaseRefused, RulesDiverged, check as check_release, counts, impact, machine_from_text, normal_id,
                                now, rules_changed, sha256_text, widening_classes, widening_rows, widenings, rows_digest)

ID_CHARACTERS = re.compile(r"[A-Za-z0-9._@-]+")


def _writes(method):
    """After the outermost call of an action that changes the world, give the store the chance to keep it (a `WriteThrough`; see
    world_store.py). A call inside another (an outside event, which acts on the document) is part of
    the outer one. If the call raised and left the world half changed, the store puts it back as the repository holds it.
    The whole call, writing included, holds the world's writer lock: no request (`reading`) runs during it.
    A call that changed nothing a request can see (a refused release, only noted in the release log) sets `self._quiet`: it is
    still written, but is not a new state of the world (`seq` stays, `on_change` is not called)."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock.writing():
            if self._depth == 0:
                self._quiet = False
            self._depth += 1
            try:
                result = method(self, *args, **kwargs)
            except BaseException:
                self._depth -= 1
                if self._depth == 0 and self.store is not None:
                    self.store.recover(self)
                raise
            self._depth -= 1
            if self._depth == 0:
                if self.store is not None:
                    self.store.flush(self)
                if not self._quiet:
                    self.seq += 1  # the world as it now stands is state number `seq`: what a request records it saw
                    if self.on_change is not None:
                        self.on_change(self)  # still under the writer lock: sees exactly state `seq`
            return result

    return wrapper


class _LiveIds:
    """The ids of the documents a world holds now, read under the reader lock when asked for: what a check made on a snapshot compares a repository with."""

    def __init__(self, world) -> None:
        self._world = world

    @property
    def documents(self) -> set[str]:
        with self._world.reading():
            return set(self._world.documents)


# Terms that need a document or a workspace to cover anyone: when a person releases or approves there is none, so they never cover anyone.
_NEEDS_A_DOCUMENT = ("author", "invited", "organization", "unit", "public", "role", "assigned", "same")


def _grant_problem(label: str, term, known_addresses: set[str]) -> str | None:
    """Why a term of the rights to release or approve could never cover anyone (and would silently match nobody), or None. A term that nobody
    matches yet (a group, a position, an attribute or `org_admin` that no known person holds) is accepted: it covers whoever comes to match it."""
    if term.kind in _NEEDS_A_DOCUMENT:
        return (f"{label} names `{term.kind}`, which cannot cover a person who releases or approves: it needs a document or a workspace, and there is none")
    if term.kind == "all":
        return next((p for p in (_grant_problem(label, part, known_addresses) for part in term.parts) if p), None)
    if term.kind == "user":
        for address in term.values:
            if address not in known_addresses:
                return (f"{label} names {address!r}, who is not a known person: a `user` term is the address `<id>@example.test` "
                        "of a person the world already holds (add the person first)")
    return None


def _workflow_view(registry) -> Mapping:
    """What `World.workflows` is: the released workflows by name, to read. The registry it reads is held by the methods of the view, not by an
    attribute of it, and it has no way to release, register or replace a workflow. (Code running in the same process can always get at what a
    function holds; what it changes there is found by `World.verify_rules`, at the next write or release.)"""

    class WorkflowView(Mapping):
        __slots__ = ()

        def __setattr__(self, name, value):
            raise TypeError("the workflows of a world are read only: a version goes live only through `World.release`")

        def __getitem__(self, name):
            return registry[name]

        def __iter__(self):
            return iter(registry)

        def __len__(self) -> int:
            return len(registry)

        def staged(self, name: str):
            """The text of the saved file of `name` that is waiting to be released, or None."""
            return registry.staged(name) if hasattr(registry, "staged") else None

        @property
        def rejected(self) -> dict:
            return dict(getattr(registry, "rejected", {}))

        @property
        def missing(self) -> set:
            return set(getattr(registry, "missing", ()))

    return WorkflowView()


class _Dirty:
    """What has changed since the repository was last brought up to date (`WriteThrough.flush`): the documents, people and workspaces
    that were touched. `full`: everything, until the first flush (or when the world was changed in a way it cannot name)."""

    __slots__ = ("full", "docs", "users", "workspaces")

    def __init__(self, full: bool = False) -> None:
        self.full, self.docs, self.users, self.workspaces = full, set(), set(), set()



def _digest_of(texts) -> str | None:
    from .repository import version_digest

    return None if texts is None else version_digest(texts)

class World:
    def __init__(self, workflows: dict[str, Machine], store=None) -> None:
        self.store, self._depth = store, 0  # a store (world_store.WriteThrough) keeps the repository up to date after every accepted action
        self._lock = ReadWriteLock()  # requests read under it; actions, creations and releases write under it (see `reading`, `release`)
        self.seq = 0  # bumped by every completed change of the world (an accepted action, a creation, a release): requests record it
        self.on_change = None  # called with the world after each change, under the writer lock (a test's way to see every state)
        # The released version of each workflow: name -> Machine, read only (`workflows`). Every document follows the released version
        # of its workflow (its timeline holds that Machine); a new version reaches them only through `release`. A mapping that stages
        # saved files (workflow_files.WorkflowFiles) may be given instead of a dict.
        self._registry = dict(workflows) if isinstance(workflows, dict) else workflows
        self._view = _workflow_view(self._registry)
        self._verified: dict[str, tuple] = {}  # name -> (sha256, digest of the rules that text gives)
        # name -> {"sha256", "text"} of the released version. They are the text the Machine was read from when it was loaded
        # (`Machine.source`), never read again from a file; None only for a Machine built from a dict (no text exists).
        self.released: dict[str, dict] = {}
        self.versions: dict[str, dict[str, str]] = {}  # name -> {sha256: text}: every version known, released or not (for a rollback)
        for n in workflows:
            info = getattr(workflows, "released_info", lambda _n: {"sha256": None, "text": None})(n)
            text = info.get("text") if info.get("text") is not None else workflows[n].source
            self.released[n] = {"sha256": info.get("sha256") or (sha256_text(text) if text is not None else None), "text": text}
            if text is not None:
                self.versions.setdefault(n, {})[self.released[n]["sha256"]] = text
        # every release attempt, accepted, pending or refused, oldest first; each carries `n`, its number in the log (the repository
        # keeps the entries it holds by that number)
        self.release_log: list[dict] = []
        self._recorded: set[str] = set()  # the workflows whose first release is on record (see `first_released`)
        self._rights = {"release": (), "approve": ()}  # who may release and approve (`set_release_rights`): nobody until the host says
        self.pending_ttl = 24 * 3600  # seconds a pending release can be approved for
        self._quiet = False  # see `_writes`
        self._dirty = _Dirty(full=True)  # what a store has still to write: everything until its first flush (see `_touch`)
        self.orgs: set[str] = set()
        self.users: dict[str, User] = {}
        self.workspaces: dict[str, Workspace] = {}
        self.documents: dict[str, Document] = {}
        # what a signature binds to: the digest of the version's text (`version_digest`), read from `texts`, the host's index (the passages
        # of a document's version, in order); a world that knows no text of a version gives no digest, and a signature is then refused
        self.texts = lambda doc_id, version: None
        self.log: list[dict] = []  # every state change an event causes and every rejected event: document, old and new state, trigger, actor

    @property
    def workflows(self):
        """name -> the released Machine of each workflow. Read only: a version goes live only through `release`."""
        return self._view

    def _touch(self, kind: str, key: str) -> None:
        """Notes that a document ("docs"), person ("users") or workspace ("workspaces") has changed: for a store, which has to write only that.
        Called inside a change, before `seq` moves."""
        if self.store is not None and not self._dirty.full:
            getattr(self._dirty, kind).add(key)

    def digest(self, doc_id: str, version: int) -> str | None:
        """The digest of a version's text, read from this world's `texts` (a copy of the world reads its own)."""
        return _digest_of(self.texts(doc_id, version))

    # ── Building the world ─────────────────────────────────────────────

    @_writes
    def add_org(self, org: str) -> None:
        self.orgs.add(org)

    @_writes
    def add_user(self, id: str, org: str | None = None, groups=(), org_admin: bool = False, unit: str | None = None, positions=(), attrs: dict | None = None) -> User:
        """Makes a person known (or replaces what is known of them: their unit, groups, positions). This is a call of the HOST: who may
        create people and move them between units is the host's decision, not the engine's. The engine only reads what it is told.
        A person's id may use only the allowed characters A-Z a-z 0-9 . _ @ - (so that two ids that look alike cannot be two people).
        Replacing what is known of a person is a staff change: an approval it leaves met is completed in the same change (`_after_staff_change`)."""
        if not isinstance(id, str) or not ID_CHARACTERS.fullmatch(id):
            raise ValueError(f"a person's id may use only the allowed characters A-Z a-z 0-9 . _ @ -, got {id!r}")
        same = next((u for u in self.users if u != id and normal_id(u) == normal_id(id)), None)
        if same is not None:
            raise ValueError(f"the person's id {id!r} is the same as the id {same!r} of a known person once case and invisible characters are set aside: "
                             "two people cannot be told apart by the rights and by the two-person rule")
        if any(str(g).strip().lower() == NO_GROUP for g in groups):
            raise ValueError(f"{NO_GROUP!r} is the value of a document made without a group, not the name of a group a person can be in")
        user = User(id, org, tuple(g.lower() for g in groups), org_admin, unit, tuple(p.lower() for p in positions), dict(attrs or {}))
        before = self.users.get(id)
        self.users[id] = user
        if before is not None and before != user:  # a staff change: an approval it completes is made in the same change
            self._after_staff_change(lambda: self.users.__setitem__(id, before))
        self._touch("users", id)
        return user

    @_writes
    def add_workspace(self, id: str, org: str | None, members: dict[str, str] | None = None, group_roles: dict[str, str] | None = None) -> Workspace:
        """Makes a workspace known, or replaces who has which role in it; a replacement is a staff change (see `add_user`)."""
        ws = Workspace(id, org, dict(members or {}), {k.lower(): v for k, v in (group_roles or {}).items()})
        before = self.workspaces.get(id)
        self.workspaces[id] = ws
        if before is not None and before != ws:  # a staff change (who has which role in the workspace): see `add_user`
            self._after_staff_change(lambda: self.workspaces.__setitem__(id, before))
        self._touch("workspaces", id)
        return ws

    def _after_staff_change(self, undo) -> None:
        """A staff change has just been applied (`add_user` or `add_workspace` replacing what was known). Every document with people's parts
        of an action being collected is looked at again: where the requirement is now met, counted over the people the action's `by`
        covers now (`requirements.count_parts`), the action is completed with no person acting (`Timeline.complete_after_staff_change`): the
        same transition, its history marked ("completed", action, the people whose parts met it, "staff_change"), its entries taken by
        `completed:staff_change` (not a person's id: `:` is not allowed in one; not an outside event either). Where it is
        met but cannot be completed so (it assigns people or makes a choice), the round stays where it is and the world's log says why (`not_completed`): it moves on only when someone not yet voting comes under `by`, or another action ends the round.
        All of it runs in the caller's change, under the writer lock, and is written to a store with the staff change in one write. Every new
        history is worked out before any is set; if that fails, `undo` puts the staff change back and the error is raised, so neither is made
        (with a store, a write that fails puts the world back as the repository holds it)."""
        try:
            plans = []
            for doc in self.documents.values():
                entries = doc.timeline.entries
                if not entries or entries[-1][0] not in ("given", "evidence"):
                    continue  # no parts are being collected
                if doc.workflow in self.workflows and doc.timeline.machine is not self.workflows[doc.workflow]:
                    raise RulesDiverged(f"document {doc.id!r} runs rules other than those released for workflow {doc.workflow!r}")
                new, action, why = doc.timeline.complete_after_staff_change(self.context(doc, with_digest=False))
                if action is not None:
                    plans.append((doc, new, action, why))
        except BaseException:
            undo()
            raise
        for doc, new, action, why in plans:
            if new is None:
                self.log.append({"kind": "not_completed", "doc": doc.id, "state": doc.timeline.state, "action": action, "trigger": STAFF_CHANGE, "reason": why})
                continue
            before = doc.timeline.state
            doc.timeline = new
            self._stamp(doc, f"completed:{STAFF_CHANGE}")
            self._touch("docs", doc.id)
            self.log.append({"kind": "state_change", "doc": doc.id, "from": before, "to": new.state, "trigger": STAFF_CHANGE, "action": action, "actor": None})

    @_writes
    def add_document(self, id: str, workspace: str, owner: str, workflow: str, version: int = 1, invited=(),
                     creator: str | None = None, assign: dict | None = None, attrs: dict | None = None) -> Document:
        """Puts a new document under a workflow, in its initial state at `version`. A workflow with `create`
        says who may create one and which people (`assign`) and attributes (`attrs`) they must give. The creator (the owner when not
        named) and the owner must be known people, and everyone invited must be a known person; who may create a document is the
        workflow's `create` rule, not a workspace role. The document's unit is its author's unit now, fixed from here on; the creator is recorded with the first entry of its history."""
        if id in self.documents:
            raise Refused("not_accepted", why=f"a document {id!r} already exists")
        if not self.first_released(workflow):
            raise Refused("not_accepted", why=f"the first release of workflow {workflow!r} has not been approved: no document can be created under it yet")
        made_by = creator or owner
        for who, what in [(owner, "owner"), (made_by, "creator"), *((u, "invited person") for u in invited)]:
            if who not in self.users:
                raise Refused("not_accepted", why=f"the {what} {who!r} is not a known person")
        machine = self.workflows[workflow]
        if machine.create is not None:
            ctx = Context(actor=self.person(made_by, workspace), author_id=owner, unit=self.users[owner].unit,
                          input=dict(assign or {}), members=self.members(workspace))
            machine.check_create(ctx, attrs)
            extra = sorted(set(attrs or {}) - set(machine.create.set))
            if extra:  # a creator gives the attributes `set` names and no others: an unchecked value could still be read by a guard
                raise Refused("attribute_needed", name=extra[0], options=list(machine.create.set), why="the creation sets only the attributes `set` names")
            slots = sorted(set(assign or {}) - set(machine.create.assign))
            if slots:  # a creator names people only for the slots `assign` declares: an undeclared slot would be recorded and read as one
                raise Refused("assignment_invalid", name=slots[0], options=sorted(machine.create.assign), why="the creation names people only for the slots `assign` declares")
        elif assign or attrs:
            raise Refused("not_accepted", why=f"{workflow} has no `create`: it takes no named people or attributes")
        doc = Document(id, workspace, owner, workflow, Timeline.new(machine, version, assign, attrs), set(invited), unit=self.users[owner].unit)
        self._stamp(doc, made_by)
        self.documents[id] = doc
        self._touch("docs", id)
        return doc

    @_writes
    def invite(self, doc_id: str, user: str) -> None:
        """Opens a document to a person (the host's invitation). A change of who is invited is a change of the world, like an action. The
        person must be a known one."""
        if user not in self.users:
            raise Refused("not_accepted", why=f"the invited person {user!r} is not a known person")
        self.documents[doc_id].invited.add(user)
        self._touch("docs", doc_id)

    def unit_of(self, doc: Document) -> str | None:
        """The unit a document belongs to: the one it was created in (its author's then), or the author's current unit for a document built
        by hand."""
        return self.users[doc.owner].unit if doc.unit is UNSET else doc.unit

    @contextmanager
    def writing(self):
        """Held while the world is changed by a call of the host that is not one of the world's own (an upload, a creation made by the host
        itself): no request, action or release runs meanwhile. Entering it from a thread that holds `reading()` raises `LockUpgrade`. It is one
        change of the world like an action: it moves the state number (`seq`), calls `on_change`, writes what the calls inside it touched to a
        store."""
        with self._lock.writing():
            if self._depth == 0:
                self._quiet = False
            self._depth += 1
            try:
                yield
            except BaseException:
                self._depth -= 1
                if self._depth == 0 and self.store is not None:
                    self.store.recover(self)
                raise
            self._depth -= 1
            if self._depth == 0:
                if self.store is not None:
                    self.store.flush(self)
                self.seq += 1
                if self.on_change is not None:
                    self.on_change(self)

    @property
    def lock(self):
        """The world's reader-writer lock. `lock.on_wait`, when set, is called as `on_wait(kind, waited, held)` (kind "read" or "write", both
        in seconds) at the end of every hold, so a harness can time the waits without touching the lock's private parts."""
        return self._lock

    def _stamp(self, doc: Document, actor: str | None) -> None:
        """Records, for every entry just appended to a document's history, the released version of its workflow it is made under and who
        took it."""
        missing = len(doc.timeline.entries) - len(doc.shas)
        if missing > 0:
            doc.shas.extend([self.workflow_sha(doc.workflow)] * missing)
        missing = len(doc.timeline.entries) - len(doc.actors)
        if missing > 0:
            doc.actors.extend([actor] * missing)

    # ── People as the engine sees them ─────────────────────────────────

    def role_in(self, user: str, workspace: str) -> str | None:
        """The strongest role a user has in a workspace: their own, or through a group."""
        ws, u = self.workspaces[workspace], self.users[user]
        order = ("admin", "editor", "contributor", "viewer")
        roles = [r for r in (ws.members.get(user), *(ws.group_roles.get(g) for g in u.groups)) if r]
        return min(roles, key=order.index) if roles else None

    def person(self, user: str, workspace: str) -> Person:
        u, ws = self.users[user], self.workspaces[workspace]
        return Person(
            id=u.id, email=f"{u.id}@example.test", role=self.role_in(user, workspace),
            groups=u.groups, org_admin=u.org_admin, in_org=u.org is not None and u.org == ws.org, unit=u.unit, positions=u.positions, attrs=u.attrs,
        )

    def members(self, workspace: str) -> tuple[Person, ...]:
        """Everyone the host knows, as the workspace sees them: the pool `assign … from` and `pass: all` draw on.
        Who may be chosen is the workflow's to say (`from`, `except`), never the host's."""
        return tuple(self.person(u, workspace) for u in self.users)

    def context(self, doc: Document, *, members: tuple[Person, ...] | None = None, with_digest: bool = True, **kw) -> Context:
        """The context of an action on the document: it holds the people of the workspace (`members`, made here unless given), whom an
        `assign` chooses from and an approval counts. `with_digest=False` leaves out the digest: only a signature reads it, and working it
        out hashes the version's whole text."""
        return Context(
            author_id=doc.owner, members=self.members(doc.workspace) if members is None else members, invited=frozenset(doc.invited),
            unit=self.unit_of(doc), digest=self.digest(doc.id, doc.timeline.version) if with_digest else None, **kw,
        )

    def read_context(self, doc: Document) -> Context:
        """The context of a read decision on the document (who reads which version, the guidance, the actions a person may take): its
        author, who it was opened to and its unit. A read decision reads no one else, so the context holds no people of the workspace and
        no digest."""
        return Context(author_id=doc.owner, invited=frozenset(doc.invited), unit=self.unit_of(doc))

    # ── Acting and reading ─────────────────────────────────────────────

    @_writes
    def act(self, doc_id: str, user: str, action: str, **kw) -> Timeline:
        """Performs `action` as `user`; raises `Refused`, changing nothing."""
        doc = self.documents[doc_id]
        if doc.workflow in self.workflows and doc.timeline.machine is not self.workflows[doc.workflow]:
            raise RulesDiverged(f"document {doc.id!r} runs rules other than those released for workflow {doc.workflow!r}")
        actor = self.person(user, doc.workspace)
        if (doc.timeline.machine.default_access != "deny" and actor.role is None and user not in doc.invited
                and user != doc.owner and user not in doc.timeline.assigned_everyone()):
            raise Refused("not_permitted")  # no standing on this document (under `deny`, standing is the workflow's to give)
        ctx = replace(self.context(doc, with_digest=False, **kw), actor=actor,
                      digest_of=lambda: self.digest(doc.id, doc.timeline.version))  # worked out only by a signature step, after its checks
        doc.timeline = doc.timeline.act(action, ctx)
        self._stamp(doc, f"event:{kw['event']}" if kw.get("event") else user)  # an outside event is no person's: its name is the actor
        self._touch("docs", doc_id)
        return doc.timeline

    def readable_version(self, doc_id: str, user: str, *, for_search: bool = False) -> int | None:
        doc = self.documents[doc_id]
        return readable_version(doc.timeline, self.person(user, doc.workspace), self.read_context(doc), for_search=for_search)

    def state_of(self, doc_id: str) -> str:
        return self.documents[doc_id].timeline.state

    def guidance(self, doc_id: str, user: str | None = None) -> str | None:
        """What an agent is told about the document where it stands, with `{name}` filled in by the last choice made: the text of the
        access rule that covers `user` if that rule has one, else the state's. Without a user (the host's own view), the state's."""
        doc = self.documents[doc_id]
        if user is not None:
            return self.guidance_as(doc_id, self.person(user, doc.workspace))
        tl = doc.timeline
        return tl.machine.guidance_for(tl.state, tl.choices(), None)

    def guidance_as(self, doc_id: str, person: Person) -> str | None:
        """`guidance(doc_id, user)` for `person`, the user as the document's workspace sees them (`person(user, workspace)`)."""
        doc = self.documents[doc_id]
        tl = doc.timeline
        rule = resolve(tl, person, self.read_context(doc))
        return tl.machine.guidance_for(tl.state, tl.choices(), rule.guidance if rule else None)

    @_writes
    def fire_event(self, doc_id: str, action: str, event: str, source: str | None = None) -> Timeline | None:
        """An outside event (a recorded signature, a regulation coming into force), fired by the host, moves a document
        (no person takes it). One its state doesn't leave through is rejected and logged."""
        doc = self.documents[doc_id]
        before = doc.timeline.state
        try:
            self.act(doc_id, doc.owner, action, event=event)
        except Refused as r:
            self.log.append({"kind": "rejected", "doc": doc_id, "state": before, "event": event, "reason": r.reason})
            self._quiet = True  # nothing a request can see has changed: `seq` stays and `on_change` is not called (the rejection is still logged)
            return None
        if doc.timeline.state != before:
            self.log.append({"kind": "state_change", "doc": doc_id, "from": before, "to": doc.timeline.state, "trigger": f"event:{event}", "actor": source})
        return doc.timeline

    # ── Releasing a workflow version ───────────────────────────────────

    def reading(self):
        """Held while one request is answered (one call of the document service): no release, action or creation happens while
        it is held, so every answer of the request comes from one released version of every workflow. Calls of `visible` or
        `readable_version` made directly take no lock: a caller that needs one state of the world holds `reading()` itself.
        `on_change` runs under the writer lock: it must not wait for a request (a thread that reads)."""
        return self._lock.reading()

    def workflow_sha(self, name: str) -> str | None:
        """The sha256 of the released version of a workflow (None while its text is not known)."""
        return self.released.get(name, {}).get("sha256")

    def _log_release(self, entry: dict) -> dict:
        """Adds an attempt to the release log; `n` is its place in the log (the first is 1)."""
        entry["n"] = len(self.release_log) + 1
        self.release_log.append(entry)
        return entry

    def first_released(self, name: str) -> bool:
        """Whether the first release of a workflow is on record. A world with a repository runs a workflow only after its first
        release has been approved (`release`, `approve_release`); a world without one runs the workflows it was built with."""
        return self.store is None or name in self._recorded

    def set_release_rights(self, *, release_by, approve_by) -> None:
        """The host says who may release a version and who may approve one, each as a `who` of the workflow language: `"anyone"` or
        `"everyone"` (both: every known person, whoever they are), `"org_admin"`, `{"position": "workflow_admin"}`, `{"group": "release"}`,
        `{"attr": {...}}`, `{"user": "ana@example.test"}`, `{"all": [...]}`, or a list of those.

        What is refused, with a `ValueError` naming the entry: a term that needs a document or a workspace to cover anyone (`author`,
        `invited`, `organization`, `unit`, `public`, `role`, `assigned`, `same`), because it can never cover a person who releases or
        approves; and a `user` term that is not the address `<id>@example.test` of a person the world already holds (a `user` term names a
        person by that address, as it does in a workflow file; a bare id never matches). What is accepted: a `group`, `position`, `attr` or
        `org_admin` term, or an `all` of terms, that nobody matches yet: it covers whoever comes to match it, so a world may be opened on
        an empty repository with the rights already named, and the people are added later. The rights name addresses, so a person removed
        and added again under the same id holds them again. An empty grant is nobody.

        Until it is called nobody may release or approve. Both are required, and `None` is refused: the host names who. Checked at the release
        and again at the approval, against the people known then. Who a person is comes from the host. The release and the approval must
        be made by two different people (`approve_release`). The call takes the writer lock: made by a thread that holds `reading()` it raises
        `LockUpgrade`."""
        if release_by is None or approve_by is None:
            raise ValueError("name who may release and who may approve (for example 'anyone'); None is not a choice")
        release_by, approve_by = (list(x) if isinstance(x, tuple) else x for x in (release_by, approve_by))  # `()` is nobody, as `[]` is
        problems: list[str] = []
        rights = {"release": whomod.parse(release_by, "release_by", problems), "approve": whomod.parse(approve_by, "approve_by", problems)}
        if problems:
            raise ValueError("; ".join(problems))
        with self._lock.writing():  # under the writer lock: an approval being committed has read the rights, or reads the new ones, never a half-way state
            known = {f"{u}@example.test".lower() for u in self.users}
            for label, who in rights.items():
                for term in who or ():
                    problem = _grant_problem(f"{label}_by", term, known)
                    if problem:
                        raise ValueError(problem)
            self._rights = rights

    @staticmethod
    def _rights_person(u: User) -> Person:
        """A person as the rights see them: no role, no document, not in the organization of anything; their address is `<id>@example.test`."""
        return Person(id=u.id, email=f"{u.id}@example.test", role=None, groups=u.groups, org_admin=u.org_admin, in_org=False, unit=u.unit,
                      positions=u.positions, attrs=u.attrs)

    def _may(self, user: str, kind: str) -> str | None:
        """Why this person may not release (kind "release") or approve (kind "approve") a version, or None."""
        if user not in self.users:
            return f"{user!r} is not a known person"
        person = self._rights_person(self.users[user])
        if not covers(self._rights[kind], person, Context(), "rights"):  # `everyone` here is every known person (set_release_rights)
            return f"{user!r} may not {kind} a workflow version"
        return None

    def _snapshot(self, name: str) -> World:
        """What a release is checked against, copied under the reader lock: the documents of workflow `name` (a timeline is never changed
        in place, so it is shared), the people, the workspaces and the versions. It takes milliseconds; everything after it
        runs on the copy, with no lock, so requests and actions go on."""
        self.verify_rules()  # a release is judged against rules that are those of the released texts (a world with no store included)
        v = World.__new__(World)
        v._registry = dict(self._view)
        v._view = _workflow_view(v._registry)
        v.users, v.orgs, v.digest, v.seq = dict(self.users), set(self.orgs), self.digest, self.seq
        v.workspaces = {k: replace(ws, members=dict(ws.members), group_roles=dict(ws.group_roles)) for k, ws in self.workspaces.items()}
        v.documents = {d.id: Document(d.id, d.workspace, d.owner, d.workflow, d.timeline, set(d.invited), unit=d.unit) for d in self.documents.values() if d.workflow == name}
        v.released = {name: dict(self.released[name])} if name in self.released else {}
        v.versions = {name: dict(self.versions.get(name, {}))}
        return v

    def _find_pending(self, name: str, release_id: int):
        """(entry, state): a release kept as pending, and whether it is still "pending", or "settled" (approved or expired already),
        "replaced" (another version of the workflow has been released since: a rollback does not bring it back) or "timed_out"."""
        entry = next((e for e in self.release_log if e["n"] == release_id and e.get("status") == "pending" and e["workflow"] == name), None)
        if entry is None:
            return None, None
        if any(e.get("release_id") == release_id and (e.get("status") == "expired" or e.get("accepted")) for e in self.release_log):
            return entry, "settled"  # an entry that says accepted but was not made (its write to the repository failed) does not settle it
        if any(e["workflow"] == name and e["n"] > release_id and e.get("accepted") for e in self.release_log):
            return entry, "replaced"
        if (datetime.now(timezone.utc) - datetime.fromisoformat(entry["at"])).total_seconds() > self.pending_ttl:
            return entry, "timed_out"
        return entry, "pending"

    def pending_releases(self, name: str | None = None) -> list[dict]:
        """The releases kept as pending that can still be approved, oldest first."""
        return [e for e in self.release_log if e.get("status") == "pending" and (name is None or e["workflow"] == name)
                and self._find_pending(e["workflow"], e["n"])[1] == "pending"]

    def release(self, name: str, *, by: str, text: str | None = None, sha: str | None = None, dry_run: bool = False, first: bool = False) -> dict:
        """Releases a version of workflow `name` to every document under it, new and old; see workflow_releases.py. The one way a
        version goes live (a saved file, a restart or a store never does it).

        The version is `text`, or the known version `sha` (a rollback is releasing an earlier one), or else what the workflow
        mapping has staged (a saved file). `by` must be a known person who may release (`set_release_rights`). The report has a `status`:
        - refused: it cannot be read, it is the version already in force (a release or rollback that would change nothing), a document's
          history cannot be read under it (`check`), the world does not hold every document of the workflow its repository holds, or the person
          may not release;
        - pending: any part of the rules differs (`rules_changed`), it widens what people can do (`widenings`) or it is the first release
          of the workflow; it is kept in the release log with an id (`release_id`) and nothing changes until a different known person
          who may approve it approves it with `approve_release`;
        - accepted: only comments or whitespace differ, so it is live.
        The checks and the impact report are made on a copy of the world taken under the reader lock, with no lock held, so requests and
        actions are not held off while they run; the report says which state of the world it is "as of" (`as_of_seq`). Under the writer lock
        only `check` is made again, on the world as it is, and the swap. With `dry_run` nothing is changed and nothing is logged.
        Every other attempt is kept in `release_log` (and, with a store, in the repository); only an accepted one is a new state of the
        world (`seq` moves).

        `first=True` makes this the first release of the workflow even in a world built in code with no repository (where the workflows
        it was built with are already in force): it is kept pending until a different person approves it, as in a world with a repository."""
        with self.reading():
            view = self._snapshot(name)
        report, machine, text = self._evaluate(view, name, by, text, sha, dry_run=dry_run, first=first)
        if dry_run:
            return report
        return self._commit_release(name, by, report, machine, text, first)

    def approve_release(self, name: str, release_id: int, *, by: str, text_sha: str | None, dry_run: bool = False) -> dict:
        """A different known person who may approve (`set_release_rights`) approves a pending release (`release_id` as in the report and
        the release log). The approval is of the RULE TEXT: `text_sha` must be the digest of the text that was released (`sha256` in the report
        of `release` and in the release log): hexadecimal, compared after trimming surrounding white space and ignoring case; another digest is
        refused and the release stays pending (the digest is checked before anything else about the release, so a wrong digest never expires it or writes a log entry). The argument has no default, so a call that leaves it out is a `TypeError`;
        a preview (`dry_run=True`) approves nothing and passes `text_sha=None`.

        `dry_run=True` is the preview: the rows of what the release would give people, worked out on a copy of the world with no lock held, as of
        a state (`as_of_seq`); nothing is changed or logged. It is information for the approver (`impact`, `widenings`, `rows_digest`): the
        approval does not depend on it. The approval itself works out no impact: under the writer lock it checks the release, the people and
        the document states, and makes the swap, so the lock is held for milliseconds.

        The release expires, and is logged as such, if another version has been released since, the time allowed (`pending_ttl`) has passed,
        `check` fails, or the person who made it may no longer release. An approval refused because of the person or the digest leaves it
        pending. Each pending release can be approved once. Raises `ReleaseRefused` (its `report` says why) when nothing is approved. Returns a
        plain dict."""
        with self.reading():
            pend, state = self._find_pending(name, release_id)
            view = self._snapshot(name)
        report = {"workflow": name, "release_id": release_id, "approved_by": by, "released_by": None, "sha256": None, "previous_sha256": None,
                  "reasons": [], "status": "refused", "dry_run": dry_run, "as_of_seq": view.seq}
        machine = text = None
        if pend is None or state == "settled":
            report["reasons"].append(f"no pending release {release_id} of {name}")
        else:
            report.update(released_by=pend["released_by"], sha256=pend["sha256"], previous_sha256=pend["previous_sha256"])
            person = self._may(by, "approve")
            if person is not None:
                report["reasons"].append(person)
            elif normal_id(by) == normal_id(pend["released_by"]):
                report["reasons"].append("the release must be approved by a different person from the one who made it")
            elif not dry_run and text_sha is None:
                report["reasons"].append("approve with `text_sha`, the digest of the rule text that is released (`sha256` of the release)")
            elif not dry_run and str(text_sha).strip().lower() != pend["sha256"]:
                report["reasons"].append("`text_sha` is not the digest of the text of this release: the approver approves the text that was released")
            elif state == "replaced":
                report.update(status="expired", reasons=["another version has been released since: this release expired"])
            elif state == "timed_out":
                report.update(status="expired", reasons=["the time allowed for approving this release has passed: it expired"])
            elif self._may(pend["released_by"], "release") is not None:
                report.update(status="expired", reasons=[f"the person who made this release may no longer release: {self._may(pend['released_by'], 'release')}"])
            else:
                checked, machine, text = self._evaluate(view, name, pend["released_by"], None, pend["sha256"], approving=True, with_impact=dry_run)
                if checked["reasons"]:
                    report.update(status="expired", reasons=checked["reasons"])
                elif dry_run:
                    report["impact"] = checked["impact"]
                    report["widenings"] = checked["widenings"]
                    report.update(rows_digest=checked["rows_digest"], status="ready")
                else:
                    report["status"] = "ready"
        if dry_run:
            return {"workflow": name, "release_id": release_id, "status": "preview", "would_approve": report["status"] == "ready", "reasons": report["reasons"],
                    "released_by": report["released_by"], "approved_by": by, "sha256": report["sha256"], "widenings": report.get("widenings", []),
                    "impact": report.get("impact"), "as_of_seq": view.seq, "rows_digest": report.get("rows_digest")}
        result = self._commit_approval(name, release_id, by, report, machine, text)
        if result.get("status") == "expired":  # the expiry is written to the repository by now; the approval still raises
            raise ReleaseRefused(result)
        return result

    def _evaluate(self, view: World, name: str, by: str, text: str | None, sha: str | None, *, dry_run: bool = False, approving: bool = False,
                  with_impact: bool = True, first: bool = False):
        """(report, machine, text) of releasing this version, on the copy `view`. Changes nothing and holds no lock."""
        first = first or not self.first_released(name)
        base = view.workflows.get(name)  # the version in effect (None: none yet)
        old = None if first else base  # what the rules are compared with: nothing, for a first release
        current = None if first else (view.released.get(name) or {}).get("sha256")
        problems: list[str] = []
        machine = None
        if text is None and sha is not None:
            text = view.versions.get(name, {}).get(sha)
            if text is None and hasattr(self._registry, "version_text"):
                text = self._registry.version_text(name, sha)
            if text is None:
                problems.append(f"no version {sha} of {name} is known")
        elif text is None:
            staged = self._registry.staged(name) if hasattr(self._registry, "staged") else None
            if staged is None:
                broken = self._registry.problems_of(name) if hasattr(self._registry, "problems_of") else []
                problems.append(f"the saved file of {name} is not a valid workflow: " + "; ".join(broken) if broken else f"nothing is staged for {name}")
            text = staged
        if text is not None:
            if sha is not None and sha != sha256_text(text):
                problems.append(f"the text given does not have the hash {sha}")
            sha = sha256_text(text)
            if not first and not approving and sha == current:  # a release (or a rollback) of the version in force changes nothing: refused, nothing is swapped or accepted
                problems.append(f"version {sha[:12]} of {name} is the one in force: there is nothing to release")
            try:
                machine = machine_from_text(text)
            except InvalidWorkflow as error:
                problems += [f"the new version is not a valid workflow: {p}" for p in error.problems]
        report = {"workflow": name, "sha256": sha, "previous_sha256": current, "released_by": by, "dry_run": dry_run, "as_of_seq": view.seq}
        if self.store is not None:  # the repository's documents against the world as it is NOW (not as the snapshot was: a document made since is not a missing one)
            missing = self.store.missing_documents(_LiveIds(self), name)
            if missing:
                problems.append(f"the world does not hold {len(missing)} document(s) of {name} that its repository holds (e.g. {missing[0]!r}): "
                                "a release is checked against all of them")
        second: list[str] = []
        wide: list[str] = []
        if machine is not None:
            problems += check_release(list(view.documents.values()), base, machine)
            if with_impact:
                report["impact"] = impact(view, name, machine, old)
                wide = widenings(report["impact"])
                rows = widening_rows(report["impact"])  # worked out here, outside any lock: the commit only copies them into the log
                report["rows_digest"], report["classes"] = rows_digest(rows), widening_classes(rows)
                second = rules_changed(old, machine) + wide
        if not approving:
            who = self._may(by, "release")
            if who is not None:
                problems.append(who)
        report["widenings"] = wide
        report["needs_second_person"] = second
        pending = bool(second) and not approving and not problems
        report["status"] = "refused" if problems else "pending" if pending else "dry_run" if dry_run else "accepted"
        report["accepted"] = report["status"] == "accepted"
        report["reasons"] = problems
        return report, machine, text

    @_writes
    def _commit_release(self, name, by, report, machine, text, first_release: bool = False) -> dict:
        """Under the writer lock, briefly: `check` is made again on the world as it is, the attempt is noted in the log and, if it is
        accepted, the version is swapped in."""
        report = {**report, "reasons": list(report["reasons"])}
        first = first_release or not self.first_released(name)
        base = self.workflows.get(name) if name in self.workflows else None
        if machine is not None and not report["reasons"]:
            report["reasons"] += check_release([d for d in self.documents.values() if d.workflow == name], base, machine)
            if self.store is not None:
                missing = self.store.missing_documents(self, name)
                if missing:
                    report["reasons"].append(f"the world does not hold {len(missing)} document(s) of {name} that its repository holds")
            who = self._may(by, "release")
            if who is not None:
                report["reasons"].append(who)
            current = None if first else self.workflow_sha(name)
            report["previous_sha256"] = current
            if current is not None and report["sha256"] == current:
                report["reasons"].append(f"version {current[:12]} of {name} is the one in force: there is nothing to release")
            if not report["reasons"] and any(e.get("status") == "pending" and e["workflow"] == name and e["sha256"] == report["sha256"]
                                             and e["previous_sha256"] == current and self._find_pending(name, e["n"])[1] == "pending"
                                             for e in self.release_log):
                report["reasons"].append("an identical release is already pending")
            second = rules_changed(None if first else base, machine) + report["widenings"]
            report["needs_second_person"] = second
            report["status"] = "refused" if report["reasons"] else "pending" if second else "accepted"
            report["accepted"] = report["status"] == "accepted"
        if text is not None:  # the text of a version that is not made live is kept as well (the log names it by its hash)
            self.versions.setdefault(name, {})[report["sha256"]] = text
        if report["accepted"]:
            self._swap(name, machine, report["sha256"], text)  # first: if it fails nothing has been logged and the world is as it was
        entry = self._log_release({"at": now(), "workflow": name, "sha256": report["sha256"], "previous_sha256": report["previous_sha256"],
                                   "released_by": by, "approved_by": None, "release_id": None, "status": report["status"], "accepted": report["accepted"],
                                   "reasons": report["reasons"], "widenings": report["widenings"], "needs_second_person": report["needs_second_person"],
                                   "rows_digest": report.get("rows_digest") if report["status"] == "pending" else None, "as_of_seq": report["as_of_seq"],
                                   "widening_classes": report.get("classes") if report["status"] == "pending" else None,
                                   "impact": counts(report["impact"]) if "impact" in report else None})
        report["release_id"] = entry["n"]
        if not report["accepted"]:
            self._quiet = True  # nothing a request can see has changed
        return report

    @_writes
    def _commit_approval(self, name, release_id, by, report, machine, text) -> dict:
        """The approval, under the writer lock, briefly: the release must still be pending, `check` is made again against the documents as they
        are now, the people are looked at again, and the swap is made. The approval is logged as its own entry (`release_id` names the release it
        settles)."""
        pend, state = self._find_pending(name, release_id)
        if report["status"] in ("ready", "expired") and (pend is None or state == "settled"):
            raise ReleaseRefused({k: v for k, v in {**report, "status": "refused", "reasons": [f"no pending release {release_id} of {name}"]}.items() if k != "impact"})
        if report["status"] == "ready":
            base = self.workflows.get(name) if name in self.workflows else None
            problems = check_release([d for d in self.documents.values() if d.workflow == name], base, machine)
            if self.store is not None:
                missing = self.store.missing_documents(self, name)
                if missing:
                    problems.append(f"the world does not hold {len(missing)} document(s) of {name} that its repository holds")
            person = self._may(by, "approve")
            releaser = self._may(pend["released_by"], "release")
            if state != "pending":
                report.update(status="expired", reasons=["this release is no longer pending: it expired"])
            elif problems:
                report.update(status="expired", reasons=problems)
            elif person is not None:
                report.update(status="refused", reasons=[person])
            elif releaser is not None:
                report.update(status="expired", reasons=[f"the person who made this release may no longer release: {releaser}"])
            else:
                report["status"] = "accepted"
        accepted = report["status"] == "accepted"
        if accepted:
            self._swap(name, machine, report["sha256"], text)  # first: if it fails nothing has been logged, the release is still pending and the world is as it was
        if report["status"] in ("accepted", "expired"):  # an approval refused for the person or the digest leaves it pending and is not logged
            self._log_release({"at": now(), "workflow": name, "sha256": report["sha256"], "previous_sha256": report["previous_sha256"],
                               "released_by": report["released_by"], "approved_by": by, "release_id": report["release_id"], "status": report["status"],
                               "accepted": accepted, "reasons": report["reasons"], "widenings": [], "needs_second_person": [],
                               "as_of_seq": report["as_of_seq"]})
        if report["status"] == "expired":  # returned, not raised: an approval that finds the release expired records it as expired, and the
            self._quiet = True               # entry reaches the repository with the call's write; `approve_release` then raises
            return {k: v for k, v in report.items() if k != "impact"}
        if not accepted:
            raise ReleaseRefused({k: v for k, v in report.items() if k != "impact"})
        return {"workflow": name, "release_id": report["release_id"], "sha256": report["sha256"], "released_by": report["released_by"],
                "approved_by": by, "status": "accepted"}

    def _swap(self, name: str, machine: Machine, sha: str, text: str) -> None:
        """The release itself, under the writer lock: the registry, and the timeline of every document under the workflow (the same
        history, the new version), in one step. Everything that
        can fail is done first (the new timelines are all built before anything is changed), and what follows only sets attributes, so a
        failure leaves the world as it was."""
        mine = [doc for doc in self.documents.values() if doc.workflow == name]
        new = [Timeline(machine, doc.timeline.entries) for doc in mine]
        first = name not in self._recorded
        if hasattr(self._registry, "mark_released"):
            self._registry.mark_released(name, machine, sha, text)
        else:
            self._registry[name] = machine
        self.released[name] = {"sha256": sha, "text": text}
        self.versions.setdefault(name, {})[sha] = text
        self._recorded.add(name)
        for doc, timeline in zip(mine, new):
            doc.timeline = timeline
        if first:  # its documents were held back from the repository until this first release: they are written now
            for doc in mine:
                self._touch("docs", doc.id)

    def _set_machine(self, name: str, machine: Machine) -> None:
        """For the store putting the world back as its repository holds it: not a way to change rules."""
        if hasattr(self._registry, "mark_released"):
            self._registry.mark_released(name, machine, self.workflow_sha(name), self.released[name]["text"])
        else:
            self._registry[name] = machine

    def verify_rules(self) -> None:
        """Raises `RulesDiverged` unless every document runs the machine of its workflow, and the rules of that machine are those its released
        text gives. The comparison is of what the rules SAY (`digest`), made every time: the text's own digest is worked out once per
        released version, the machine's each time, so rules changed in place are found whatever object they are held in."""
        for doc in self.documents.values():
            if doc.workflow in self.workflows and doc.timeline.machine is not self.workflows[doc.workflow]:
                raise RulesDiverged(f"document {doc.id!r} runs rules other than those released for workflow {doc.workflow!r}")
        for name, info in self.released.items():
            machine = self.workflows[name] if name in self.workflows else None
            if machine is None or info["text"] is None:
                continue
            kept = self._verified.get(name)
            if kept is None or kept[0] != info["sha256"]:
                kept = self._verified[name] = (info["sha256"], rules_digest(machine_from_text(info["text"])))
            if rules_digest(machine) != kept[1]:
                raise RulesDiverged(f"workflow {name!r}: the rules the world runs are not those of its released version {info['sha256'][:12]}")

    def visible(self, user: str, *, for_search: bool = True) -> dict[str, int]:
        """Every document the user can read, with the version they read: the filter a search applies.

        The answer is the same as calling `readable_version` on every document: every document is decided at every call, from its
        history, who it was opened to, its owner and workspace and what is known now about the user, their workspaces and organizations.
        Nothing is kept from one call to the next. A decision reads the user alone, never the other people of the workspace
        (`read_context`); within one call the user as a workspace sees them is made once per workspace, not once per document, and
        the access rules of each (workspace, workflow, state) are reduced once for that person (`access.plan_for`): the terms that read
        only the person are answered there, and each document's own terms are read from its history (`access.readable_version_planned`).
        The persons and the plans are local to the call.
        """
        decide = self.readable_version
        if getattr(decide, "__func__", None) is not _READABLE_VERSION:  # replaced on this world or its class (a harness baseline, a test): ask it, document by document
            out = {}
            for doc_id in self.documents:
                version = decide(doc_id, user, for_search=for_search)
                if version is not None:
                    out[doc_id] = version
            return out
        plan_for, decide_planned = accessmod.plan_for, accessmod.readable_version_planned
        persons: dict[str, Person] = {}
        plans: dict[tuple, tuple] = {}  # (workspace, id of the workflow's Machine, state) -> (plan, the Machine, kept alive so its id is not reused)
        users = self.users
        out = {}
        for doc_id, doc in self.documents.items():
            ws = doc.workspace
            person = persons.get(ws)
            if person is None:
                person = persons[ws] = self.person(user, ws)
            timeline = doc.timeline
            machine = timeline.machine
            state = timeline.state
            key = (ws, id(machine), state)
            planned = plans.get(key)
            if planned is None:
                planned = plans[key] = (plan_for(machine.access_rules(state), person), machine)
            unit = users[doc.owner].unit if doc.unit is UNSET else doc.unit  # `unit_of`
            version = decide_planned(timeline, planned[0], person, doc.owner, doc.invited, unit, for_search)
            if version is not None:
                out[doc_id] = version
        return out


_READABLE_VERSION = World.readable_version  # the world's own decision: while it is the method in use, `visible` makes the user once per workspace per call and decides with it
GUIDANCE = World.guidance  # the world's own guidance: while it is the method in use, a listing makes the user once per workspace per call (`Enforcement.list_visible`)
