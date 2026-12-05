"""Saving a world to a repository, keeping it there as it changes, and loading one back.

`save_world` writes what the stores hold: people and workspaces, the workflow definitions (the YAML text and its hash),
each document's metadata, their history as append-only events, and every version's content with its
passages. Nothing about where a document stands is written, because it is read off the history: `load_world` rebuilds
the timelines from the events and gets the same states and versions.

Saving twice appends only the events that are new. A world whose history is not an extension of what is stored (an
earlier event differs) is refused, not overwritten.

`WriteThrough` keeps a repository up to date as a world changes: give it to `World(workflows, store=...)`, and after every
accepted action (the outermost call, with whatever it set going) everything that is new is written in one transaction: the new
history entries, the changed metadata, and every new version's row, hash and passages (the file of a new version is written to disk just
before, and removed if the transaction does not commit). An action that is refused
changes nothing and writes nothing. If writing fails, nothing of the action is kept in the repository and the world is rebuilt
from the repository, so the two agree. The content of a new version comes from a function the host gives (`content`); an action
that makes a version the host cannot supply content for is undone (`MissingContent`).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path



from ..access_control.access_policy_engine.machine import Machine
from .documents import Document
from .people_roles_units import User, Workspace
from .repository import UNASSIGNED, DocumentRecord, PassageIn, RepositoryError
from .state_history import Timeline

import sys

from .workflow_releases import machine_from_text, normal_id, now
from .world import World, _Dirty


class HistoryDiverged(RepositoryError):
    pass


class MissingContent(RepositoryError):
    """A version was made that the host gave no content for."""


class WorkflowDiverged(RepositoryError):
    """The world runs a version of a workflow that is not the one the repository holds as released, and no release in the world's log
    explains it: only `World.release` moves the repository's released version, so the write is refused."""


class LogDiverged(RepositoryError):
    """The world's release log does not extend the repository's, entry by entry: the world was not made from the repository's state
    (or another world wrote to it), so nothing it holds can say what is released."""


def _numbered(entries: list[dict]) -> list[dict]:
    """The release log as the repository holds it, each entry with its number `n`, which is its place in the log."""
    return [{**e, "n": i + 1} for i, e in enumerate(entries)]


def _fingerprint(entry: dict) -> tuple:
    return (entry.get("at"), entry.get("workflow"), entry.get("sha256"), entry.get("released_by"), entry.get("approved_by"), entry.get("status"), entry.get("accepted"))


def partition_of(world: World, doc: Document) -> str:
    """The unit whose tables and folder hold a document: its owner's, else the unassigned one."""
    return world.unit_of(doc) or UNASSIGNED


def _encode(entry: tuple) -> list:
    return json.loads(json.dumps(entry))


def _decode(entry: list) -> tuple:
    if entry[0] == "assigned":
        return ("assigned", entry[1], tuple(entry[2]))
    if entry[0] == "completed":
        return ("completed", entry[1], tuple(entry[2]), *entry[3:])
    return tuple(entry)


def versions_of(doc: Document) -> set[int]:
    """The version numbers a document has, read off its history."""
    return {e[1] for e in doc.timeline.entries if e[0] == "version"}


class Writer:
    """Brings a repository up to date with a world: only what is new or changed is written, in one transaction.

    It remembers what it has written (counts of events, the last record of each document, person and workspace), so a
    flush does not read the repository again; those memories are updated only after the transaction has committed."""

    def __init__(self, repo, passages_for) -> None:
        self.repo, self.passages_for = repo, passages_for
        self.events: dict[str, int] = {}
        self.records: dict[tuple, object] = {}
        self.versions: dict[str, set[int]] = {}
        self.units: set[str] | None = None  # what the repository holds, read the first time it is needed
        self.orgs: set[str] = set()
        self.workflows: dict[str, str] = {}  # name -> sha256 of the version the repository holds as released
        self.workflow_versions: set[tuple[str, str]] = set()  # (name, sha256) of every version it keeps
        self.stored_log: list[dict] = []  # the release-log entries the repository holds, oldest first

    def _ready(self) -> None:
        """What the repository already holds of the things that are not per subject (so attaching to a loaded world writes only what is new)."""
        if self.units is None:
            self.units = set(self.repo.units())
            self.orgs = set(self.repo.orgs())
            self.workflows = {name: sha for name, (_, sha) in self.repo.workflows().items()}
            self.workflow_versions = {(name, sha) for name, sha, _ in self.repo.workflow_versions()}
            self.stored_log = _numbered(self.repo.releases())

    def _stored_events(self, unit: str, subject: str, timeline: Timeline) -> int:
        """How many events of this subject the repository holds, read the first time it is seen, with a check that they are a prefix."""
        if subject not in self.events:
            if unit not in self.units:  # a unit the repository has not seen yet holds nothing
                return 0
            stored = [e["entry"] for e in self.repo.events(unit, subject)]
            if [_encode(e) for e in timeline.entries[: len(stored)]] != stored:
                raise HistoryDiverged(f"the history of {subject} differs from the one stored")
            self.events[subject] = len(stored)
        return self.events[subject]

    def _stored_versions(self, unit: str, doc: str) -> set[int]:
        if doc not in self.versions:
            if unit not in self.units:
                return set()
            self.versions[doc] = {v.version for v in self.repo.versions(unit, doc)}
        return self.versions[doc]

    def plan(self, world: World, also=(), dirty=None) -> dict:
        """What is not in the repository yet. Empty when the repository is up to date. With `dirty` (what was touched since the last flush)
        only that is looked at; without it, the whole world is."""
        self._ready()
        world.verify_rules()  # the rules the world runs are those of the released texts that are written with it
        plan: dict = {"workflows": [], "releases": [], "orgs": [], "units": [], "users": [], "workspaces": [], "docs": [], "events": [], "versions": []}
        # Only `World.release` moves the released version: its log entries (an accepted one moves it, the others only keep the text
        # they name) are written in order, and a world whose log does not extend the repository's, entry by entry, is refused.
        # A workflow the repository holds no version of is written only by its first release (an accepted entry), made and approved first.
        if getattr(world._registry, "stored_given", True) is False and self.workflows:
            raise WorkflowDiverged("the workflow files were read without the versions the repository holds (`stored=`), so they cannot tell what is released")
        have = world.release_log
        for i, stored in enumerate(self.stored_log):
            if i >= len(have) or _fingerprint(have[i]) != _fingerprint(stored):
                raise LogDiverged(f"the world's release log does not extend the repository's (entry {i + 1} differs or is missing): "
                                  "this world was not made from the repository's state")
        went_live: set[str] = set()  # the first version of a workflow that goes live goes live by the approval of a second person: its entry names who
        for entry in have:
            if entry.get("accepted"):
                if entry["workflow"] not in went_live and not entry.get("approved_by"):
                    raise LogDiverged(f"the first release of {entry['workflow']!r} that went live has no approval entry: it cannot be written")
                went_live.add(entry["workflow"])
        plan["releases"] = [dict(e) for e in have[len(self.stored_log):]]
        pointer = dict(self.workflows)
        seen = set(self.workflow_versions)
        for entry in plan["releases"]:
            key = (entry["workflow"], entry["sha256"])
            text = world.versions.get(entry["workflow"], {}).get(entry["sha256"])
            if text is not None and key not in seen:
                plan["workflows"].append((*key, text))
                seen.add(key)
            if entry["accepted"]:
                pointer[entry["workflow"]] = entry["sha256"]
        unreleased = set()  # workflows with no first release on record: their documents are not written until it is
        for name in world.workflows:
            if name in pointer:
                info = world.released.get(name) or {"sha256": None}
                if info["sha256"] is not None and pointer[name] != info["sha256"]:
                    raise WorkflowDiverged(f"workflow {name!r}: the world runs version {info['sha256'][:12]}, the repository holds {pointer[name][:12]} as released, "
                                           "and no release in the world's log explains it (only `World.release` changes the released version)")
            else:
                unreleased.add(name)
        plan["orgs"] = [o for o in sorted(world.orgs) if o not in self.orgs]
        if dirty is None:  # everything
            users, workspaces, documents = list(world.users.values()), list(world.workspaces.values()), list(world.documents.values())
        else:  # what has been touched since the last flush
            users = [world.users[u] for u in sorted(dirty.users) if u in world.users]
            workspaces = [world.workspaces[w] for w in sorted(dirty.workspaces) if w in world.workspaces]
            documents = [world.documents[d] for d in sorted(dirty.docs) if d in world.documents]
        documents = [d for d in documents if d.workflow not in unreleased]
        units = [u.unit for u in users if u.unit] + [partition_of(world, d) for d in documents]
        plan["units"] = [u for u in dict.fromkeys([UNASSIGNED, *units]) if u not in self.units]
        plan["users"] = [u for u in users if self.records.get(("user", u.id)) != u]
        plan["workspaces"] = [w for w in workspaces if self.records.get(("workspace", w.id)) != w]
        extra: dict[str, set[int]] = {}
        for doc_id, version in also:
            extra.setdefault(doc_id, set()).add(version)
        for doc in documents:
            unit = partition_of(world, doc)
            record = DocumentRecord(doc.id, unit, doc.workflow, doc.owner, doc.workspace, tuple(sorted(doc.invited)))
            if self.records.get(("doc", doc.id)) != record:
                plan["docs"].append(record)
            stored = self._stored_events(unit, doc.id, doc.timeline)
            if len(doc.timeline.entries) > stored:
                plan["events"].append((unit, doc.id, stored, [_encode(e) for e in doc.timeline.entries[stored:]], doc.timeline))
            wanted = versions_of(doc) | extra.get(doc.id, set())
            plan["versions"] += [(unit, doc.id, v) for v in sorted(wanted - self._stored_versions(unit, doc.id))]
        return plan

    def in_sync(self, world: World, also=(), dirty=None) -> bool:
        return not any(self.plan(world, also, dirty).values())

    def sync(self, world: World, also=(), dirty=None) -> None:
        plan = self.plan(world, also, dirty)
        if not any(plan.values()):
            return
        # the content of every new version is asked for before anything is written, so a version the host cannot supply refuses the action
        content = {}
        for unit, doc_id, version in plan["versions"]:
            passages = self.passages_for(doc_id, version)
            if passages is None:
                raise MissingContent(f"no content for {doc_id} version {version}")
            content[(doc_id, version)] = passages
        repo = self.repo
        with repo.transaction():
            for name, sha, text in plan["workflows"]:
                repo.put_workflow_version(name, text)
            for entry in plan["releases"]:  # in order: an accepted one makes its version the released one
                repo.append_release(entry)
                if entry["accepted"]:
                    repo.release_workflow(entry["workflow"], entry["sha256"])
            for org in plan["orgs"]:
                repo.put_org(org)
            for unit in plan["units"]:
                repo.put_unit(unit)
            for user in plan["users"]:
                repo.put_person(user)
            for workspace in plan["workspaces"]:
                repo.put_workspace(workspace)
            for record in plan["docs"]:
                repo.put_document(record)
            for unit, subject, start, entries, _ in plan["events"]:
                doc = world.documents[subject]
                shas, actors = doc.shas, doc.actors  # the released version each entry was made under and who took it, noted when it was appended
                for offset, entry in enumerate(entries):
                    at = start + offset
                    row = {"entry": entry, "workflow_sha": shas[at] if at < len(shas) else world.workflow_sha(doc.workflow)}
                    if at < len(actors) and actors[at] is not None:
                        row["actor"] = actors[at]
                    repo.append_event(unit, subject, at, row)
            for unit, doc_id, version in plan["versions"]:
                passages = content[(doc_id, version)]
                repo.ingest_version(unit, doc_id, version, "\n\n".join(p.content for p in passages).encode("utf-8"), passages)
        # committed: now it is true that the repository holds these
        for name, sha, _ in plan["workflows"]:
            self.workflow_versions.add((name, sha))
        for entry in plan["releases"]:
            if entry["accepted"]:
                self.workflows[entry["workflow"]] = entry["sha256"]
        self.stored_log.extend(plan["releases"])
        self.orgs.update(plan["orgs"]), self.units.update(plan["units"])
        for user in plan["users"]:
            self.records[("user", user.id)] = replace(user, attrs=dict(user.attrs))
        for workspace in plan["workspaces"]:
            self.records[("workspace", workspace.id)] = replace(workspace, members=dict(workspace.members), group_roles=dict(workspace.group_roles))
        for record in plan["docs"]:
            self.records[("doc", record.doc_id)] = record
        for unit, subject, start, entries, _ in plan["events"]:
            self.events[subject] = start + len(entries)
        for unit, doc_id, version in plan["versions"]:
            self.versions.setdefault(doc_id, set()).add(version)


def save_world(world: World, repo, corpus, *, released_by: str, approved_by: str) -> None:
    """Writes the world to the repository (a workflow's text is the one its Machine was read from). The first release of each workflow
    that has none on record is made by `released_by` and approved by `approved_by` first (`release_all_first_versions`), so it is written
    with the rest; the caller names both people, who need the rights from `world.set_release_rights`."""
    release_all_first_versions(world, by=released_by, approved_by=approved_by)

    def passages_for(doc_id: str, version: int):
        found = corpus.passages_of(doc_id, version)
        if not found:
            return None
        vectors = [tuple(corpus.vector_of(p)) for p in found] if getattr(corpus, "_embeddings", None) is not None else [None] * len(found)
        return [PassageIn(p.seq, tuple(p.pages), p.breadcrumb, p.content, v) for p, v in zip(found, vectors)]

    Writer(repo, passages_for).sync(world, also=list(corpus.by_version))


class WriteThrough:
    """Keeps a repository up to date as a world changes; see the top of this file."""

    def __init__(self, repo, content=None) -> None:
        """`content(doc_id, version)` gives the passages of a new version (or None when the host has none)."""
        if content is not None and not callable(content):
            raise TypeError("`content` must be a function (doc_id, version) -> passages")
        self.repo = repo
        self.writer = Writer(repo, content or (lambda doc_id, version: None))

    def missing_documents(self, world: World, name: str) -> list[str]:
        """The documents under workflow `name` that the repository holds and the world does not: a release is checked against every
        document of the workflow, so it is refused unless the world holds them all."""
        return sorted({r.doc_id for r in self.repo.documents() if r.workflow == name} - set(world.documents))

    def flush(self, world: World) -> None:
        """After an accepted action. Only what the action touched is looked at and written (the whole world, the first time). If it cannot
        be written, nothing of it stays in the repository and the world is rebuilt from it."""
        try:
            self.writer.sync(world, dirty=None if world._dirty.full else world._dirty)
            world._dirty = _Dirty()
        except BaseException as error:
            self.restore(world, error)
            raise

    def recover(self, world: World) -> None:
        """After an action that raised. A refusal changed nothing, and then there is nothing to do; if the action got partway before it
        raised, the world is rebuilt from the repository."""
        try:
            in_sync = self.writer.in_sync(world, dirty=None if world._dirty.full else world._dirty)
        except Exception:  # the world is not even in a state that can be compared (its rules are not the released ones, a half-made change): put it back
            in_sync = False
        if not in_sync:
            self.restore(world)

    def restore(self, world: World, error: BaseException | None = None) -> None:
        fresh = load_world(self.repo)
        world.orgs, world.users, world.workspaces = fresh.orgs, fresh.users, fresh.workspaces
        world.documents = fresh.documents
        # the workflows as the repository holds them: the released version of each, every known version, and the release log
        # (the machine of each is the one parsed from the released text just now, never the one the world held, which may have been changed)
        for name, machine in fresh.workflows.items():
            world.released[name] = fresh.released[name]
            world._set_machine(name, machine)
        world.released = {**world.released, **fresh.released}  # a workflow the repository does not hold yet keeps what the world knows of it
        world._recorded = set(fresh._recorded)
        world._dirty = _Dirty()  # the world is what the repository holds again
        for doc in world.documents.values():  # every document runs the machine of its workflow as the world holds it
            if doc.timeline.machine is not world.workflows[doc.workflow]:
                doc.timeline = Timeline(world.workflows[doc.workflow], doc.timeline.entries)
        for name, known in fresh.versions.items():
            world.versions.setdefault(name, {}).update(known)
        # The attempts the repository does not hold stay in the log: a refused one as it was, an accepted one as not made (the
        # world is back on the version the repository holds), saying why; they are written with the next change that is.
        stored = max((e["n"] for e in fresh.release_log), default=0)
        lost = []
        for entry in world.release_log:
            if entry["n"] > stored:
                if entry["accepted"]:
                    entry = {**entry, "accepted": False, "reasons": [*entry["reasons"], f"not written to the repository, so not made ({error!r})" if error else "not made: the repository does not hold it"]}
                lost.append(entry)
        world.release_log = _numbered([*fresh.release_log, *lost])

    def in_sync(self, world: World) -> bool:
        return self.writer.in_sync(world)


def load_world(repo, files=None, *, release_by=(), approve_by=()) -> World:
    """The world as the repository holds it. Every document follows the RELEASED version of its workflow (the repository's pointer,
    `repo.workflows()`), so a restart gives the answers the live world gave; the other kept versions and the release log come too.
    `files`: a `WorkflowFiles` made with `stored=repo.workflows()`, which stages the saved files (see `open_world`).
    `release_by` and `approve_by`: who may release and who may approve a version (`World.set_release_rights`). The rights belong to the host and
    are not kept in the repository: a world loaded without them has nobody who may release or approve until they are given."""
    stored = repo.workflows()
    workflows = files if files is not None else {name: machine_from_text(text) for name, (text, _) in stored.items()}
    world = World(workflows)
    world.released.update({name: {"sha256": sha, "text": text} for name, (text, sha) in stored.items()})
    world._recorded = set(stored)  # the first release of each of these is on record
    for name, sha, text in repo.workflow_versions():
        world.versions.setdefault(name, {})[sha] = text
    for name, (text, sha) in stored.items():
        world.versions.setdefault(name, {})[sha] = text
    world.release_log = _numbered(repo.releases())
    for name, (text, sha) in stored.items():  # the released version is the one the release log says went live last: a pointer moved by anything else is refused
        accepted = [e for e in world.release_log if e["workflow"] == name and e.get("accepted")]
        if not accepted or accepted[-1]["sha256"] != sha:
            raise LogDiverged(f"the repository's released version of {name!r} ({sha[:12]}) is not the version its release log says went live last "
                              f"({accepted[-1]['sha256'][:12] if accepted else 'none'}): a release that was never approved cannot be the released version")
    world.orgs = set(repo.orgs())
    ids: dict[str, str] = {}
    for user in repo.people():
        if normal_id(user.id) in ids and ids[normal_id(user.id)] != user.id:
            raise RepositoryError(f"the repository holds two people whose ids are the same once case and invisible characters are set aside: "
                                  f"{ids[normal_id(user.id)]!r} and {user.id!r}")
        ids[normal_id(user.id)] = user.id
        world.users[user.id] = user
    for workspace in repo.workspaces():
        world.workspaces[workspace.id] = workspace
    world.set_release_rights(release_by=release_by, approve_by=approve_by)  # after the people are loaded: a `user` term must name one of them
    for r in repo.documents():
        events = repo.events(r.unit, r.doc_id)
        timeline = Timeline(world.workflows[r.workflow], tuple(_decode(e["entry"]) for e in events))
        world.documents[r.doc_id] = Document(r.doc_id, r.workspace, r.owner, r.workflow, timeline, set(r.invited), [sys.intern(s) if s else s for s in (e.get("workflow_sha") for e in events)],
                                             [sys.intern(a) if a else a for a in (e.get("actor") for e in events)], None if r.unit == UNASSIGNED else r.unit)
    return world


def open_world(repo, directory: str | Path | None = None, content=None, *, release_by=(), approve_by=()) -> World:
    """THE way a server starts: the world as the repository holds it, with its workflow files and written through from then on.

    - every document follows the released version the repository holds (a restart changes no rules);
    - a saved file in `directory` that differs from it, or a file of a workflow the repository holds no version of, is only staged:
      `world.release(name, by=...)` makes it a pending release and a second person approves it (`world.approve_release`);
    - the world writes through to the repository from then on (`content` supplies the passages of new versions);
    - `release_by` and `approve_by` say who may release and who may approve (`World.set_release_rights`); they are the host's, not the
      repository's, and nobody may until they are given."""
    from .workflow_files import WorkflowFiles

    files = WorkflowFiles(directory, stored=repo.workflows()) if directory is not None else None
    world = load_world(repo, files, release_by=release_by, approve_by=approve_by)
    world.store = WriteThrough(repo, content)
    world.store.flush(world)
    return world


def release_all_first_versions(world: World, *, by: str, approved_by: str) -> None:
    """For a program that builds a world in code (a test, an evaluation run, an export) and writes it to a repository: makes the first
    release of every workflow of the world that has none on record, as `by`, and approves it as `approved_by`. The caller names both
    people; both must be known people of the world and need the rights given by `world.set_release_rights`. The two entries are in the
    release log with their names. A server does not use this: it releases through `world.release` and a person approves."""
    made = {e["workflow"] for e in world.release_log if e["accepted"]}
    for name in list(world.workflows):
        if name in made:
            continue
        report = world.release(name, by=by, text=world.released[name]["text"], first=True)  # always through an approval, with or without a repository
        if report["status"] == "pending":
            approve_pending(world, name, report["release_id"], by=approved_by)
        elif report["status"] != "accepted":
            raise RepositoryError(f"the first release of {name!r} was refused: {report['reasons']}")


def approve_pending(world: World, name: str, release_id: int, *, by: str) -> dict:
    """For a program that is the approver (a test, an evaluation run): approves the pending release with the digest of the text the release log
    holds for it. A person approving through an interface gives the digest of the text they have read."""
    entry = next((e for e in world.release_log if e["n"] == release_id and e["workflow"] == name and e.get("status") == "pending"), None)
    return world.approve_release(name, release_id, by=by, text_sha=entry["sha256"] if entry else "")
