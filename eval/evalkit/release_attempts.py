"""Release attempts: the wrong ways to release or approve a workflow version, made beside the release check (`evalkit.release_check`), in every
situation of every path of the E2 walk of a workflow (the same paths and situations as the request grid and the release check).

In each situation a set of short scenarios is played twice: once on the engine, on a copy of the live world (its people, workspaces, documents and
histories, as the release check copies it), and once on the INDEPENDENT expected answers of `evalkit.oracle.release_steps`, with the release
rules of `evalkit.oracle.releases` (written without reading the engine). After every release, approval, grant of the rights, dry run and reload
the two are compared: the status (accepted, pending, refused, expired), never the reasons, and the rules in force
(the digest of the text in force, and the rules the engine's documents run against the rules of the text the expected answer says is in force).
Any difference is a disagreement. Nothing here decides what the answer should be: this module only makes the attempts and compares.

The people: the first known person of the world is A, the second B, the third C. A and B may release and approve (the host's rights, given by
`user` terms); C may do neither. V is the "reversed" variant of the release check and V2 its "nothing" variant (same states and actions, other
access and guidance). The scenarios (kinds):

  self_approval          A releases V; A approves it with the right digest
  wrong_digest           A releases V; B approves it with the digest of V2
  no_right               A releases V; C approves it with the right digest (only when the world has a third person)
  right_lost_before_commit
                         A releases V; B approves it with the right digest, and the host takes B's right to approve away after the approval's
                         first check of the person and before its commit (a controlled interleaving made by the step: `lose_right_before_commit`)
  ttl_before             A releases V; B approves it 24 h less 60 s later (a controlled clock)
  ttl_after              A releases V; B approves it 24 h and 60 s later
  replaced               A releases V, then V2; B approves V2, then V
  identical_pending      A releases V, then V again; B approves the first
  incompatible           A releases a version without the state the document is in (the actions into it lead to another state)
  blocking_state         (from the second situation of a path on) A releases, on the documents of the situation before, a version that
                         drops the state the step leads to (or, when the step stays in the state and records a person's part of an action,
                         one that changes that action); the documents then move on to this situation; B approves
  only_initial, only_create, only_default_access, only_attributes, only_access, only_guidance, only_transitions
                         A releases a version that differs from the version in force in that one part; B approves it; A releases the
                         version in force before it again by its hash (a rollback: the same part back as it was)
  rollback               A releases V; B approves it; A releases the original by its hash; B approves that
  missing_at_release     on a world written to a repository and opened from it: the world no longer holds a document the repository holds;
                         A releases V
  missing_at_approval    the same world: A releases V; the world no longer holds the document; B approves it
  reload                 the same world: A releases V, B approves it; A releases V2 (left pending); a world is loaded from the repository
  event_at_person_action the host fires an outside event at each action of the documents' state that the workflow file gives no `event` (an
                         action a person takes); compared by status and by whether the history changed
  approved_twice         A releases V; B approves it; B approves it again
  releaser_lost_right    A releases V; the host gives the right to release to B alone; B approves V
  first_release          a world built over an empty repository, no release of the workflow on record: A releases the workflow's text; B approves
  blocking_before_release_commit, blocking_before_approval_commit
                         as blocking_state, but the documents move on after the release's (or the approval's) evaluation and before its commit
                         (a controlled interleaving, `after_evaluation`)
  comments_meanwhile     A releases V; A releases the text in force with one more comment line; B approves V
  missing_digest         A releases V; B approves it with no digest
  dry_run                A previews a release of V (a dry run); A releases V; B approves it
  rights_refusals        the host grants the rights to `author`, to an unknown address, and to nobody (None) (`RIGHTS_GRANTS`); compared by
                         status and by whether the rights changed
  release_text_in_force  A releases the text in force, by its text
  approved_after_expiry  A releases V; B approves it 24 h and 60 s later (expired), then approves it again
  releaser_lost_right_before_commit
                         A releases V; B approves it, and the host takes A's right to release away after the approval's check and before its
                         commit (`after_evaluation`)
  grants_that_cover      the host grants both rights to `everyone`, to `anyone` and to `org_admin`; compared by status and by the people who
                         then hold each right
  writes_while_diverged  the rules in force are changed in place, so they differ from those released; then, each on a fresh world written
                         through to a repository: a release of V, an approval of a pending V, a rollback, a person change, an invitation, a
                         creation, and a step of the document's state that moves it, records a person's part, or adds a version (where the
                         state has one a person may take with no input), and an outside event declared for an action of the state; each made first with the rules as released (a control); compared
                         by status and by whether the state changed (`write_attempts`)

A scenario that cannot be made in a situation (no third person, no state to drop, a step that changes nothing a version can block) is counted
under `not_made` with its reason, never as a pass.

EXPECTED ANSWERS. `evalkit.oracle.release_steps.ReleaseWorld`, whose release and approval rules are `evalkit.oracle.releases.ReleaseOracle`,
with the open questions Q1-Q15 of the release rules answered in one place (`SETTINGS`, turned into the oracle's `Assumptions` by
`assumptions()`). `play_oracle` plays each scenario on it: its world starts with the text in force released and approved by two people with the
rights and with the documents of the scenario (their histories, the people's records and the workspace of the world file, `Setting`), and each
step of the scenario is a step of it (`play_oracle` lists them). `event_attempts` and `rights_attempts` give the outside event and the grants to
its `Act` and `Rights` steps. A status or text in force the oracle leaves undetermined is counted apart (`undetermined`), never as an agreement
or a disagreement, and the rest of that scenario is not compared. Time: a scenario starts at `T0` for the oracle; the engine reads its own
clock, moved by `clock`.

STORES. `--repo memory` (the default): the repository scenarios (missing_at_release, missing_at_approval, reload) and the fresh world
(first_release) write to an in-memory repository; every other scenario, outside event and grant plays on an in-memory world. `--repo postgres`:
every scenario, outside event and grant plays on a world saved to PostgreSQL (DATABASE_URL; a namespace of its own for each, dropped after it)
and opened from it, so every step writes through to PostgreSQL; the grid's worlds write through to it too; `--pool N` reads through a pool of
N connections. The summary names the store of every kind (`store_of_kind`).

    python -m evalkit.release_attempts [workflow ...] [--brief] [--json out.json] [--kinds a,b,...] [--repo memory|postgres] [--pool N]

Exit status 2 when the expected answers (`evalkit.oracle.releases`, `evalkit.oracle.release_steps`) are not on the tree: no answer can be
compared, and nothing is counted.
"""

from __future__ import annotations

import array
import json
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from docflow.access_control.access_policy_engine.machine import digest as rules_digest
from docflow.stores.state_history import Timeline
from docflow.stores.workflow_definitions import _Loader
from docflow.stores.workflow_releases import ReleaseRefused, RulesDiverged, machine_from_text, sha256_text
from docflow.stores.world import World

from .paths import WORKFLOWS
from .release_check import copy_of, variants
from .run import Run

ROOT = Path(__file__).resolve().parents[2]
ORACLE_MISSING = 2  # the exit status when the expected answers are not on the tree

KINDS = ("self_approval", "wrong_digest", "no_right", "right_lost_before_commit", "ttl_before", "ttl_after", "replaced", "identical_pending", "incompatible", "blocking_state",
         "only_initial", "only_create", "only_default_access", "only_attributes", "only_access", "only_guidance", "only_transitions", "rollback",
         "missing_at_release", "missing_at_approval", "reload", "event_at_person_action", "approved_twice", "releaser_lost_right", "first_release",
         "blocking_before_release_commit", "blocking_before_approval_commit", "comments_meanwhile", "missing_digest", "rights_refusals", "dry_run",
         "release_text_in_force", "grants_that_cover", "writes_while_diverged", "approved_after_expiry", "releaser_lost_right_before_commit")
STEP_KINDS = ("event_at_person_action", "rights_refusals", "grants_that_cover", "writes_while_diverged")  # made by the step itself, not as scenarios
REPOSITORY_KINDS = ("missing_at_release", "missing_at_approval", "reload")


# ── the attempts, as data ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Op:
    """One step of a scenario. `release` (who, text or sha, handle: the name the scenario knows it by), `approve` (who, handle of the release,
    digest: the text_sha given), `clock` (seconds since the start of the scenario), `documents` (the documents move on to these histories),
    `drop_document` (doc), `reload`, `rights` (the host gives the rights anew: `release_by`, `approve_by`), `dry_run` (who, text: a release
    previewed, never made)."""
    kind: str
    who: str | None = None
    text: str | None = None
    sha: str | None = None
    handle: str | None = None
    digest: str | None = None
    seconds: float = 0.0
    documents: dict | None = None
    doc: str | None = None
    revoke: bool = False  # approve: the approver loses the right to approve between the approval's first check and its commit
    revoke_release: str | None = None  # approve: this person (the releaser) loses the right to release between the approval's check and its commit
    during: dict | None = None  # release or approve: the documents move on to these histories after its evaluation, before its commit
    release_by: tuple = ()
    approve_by: tuple = ()


@dataclass
class Scenario:
    kind: str
    ops: list[Op]
    start: dict  # {doc: entries}: the documents at the start
    repository: bool = False
    fresh: bool = False  # a world with an empty repository and no release of the workflow on record


@dataclass
class NotMade:
    kind: str
    why: str


# ── the versions the attempts release (inputs, not answers) ────────────────────────────────────────────


def _load(text: str) -> dict:
    return yaml.load(text, Loader=_Loader)


def _dump(raw: dict) -> str:
    return yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)


def _valid(text: str) -> str | None:
    """The text when the engine's reader takes it as a workflow (an attempt must be a version the engine can read), else None."""
    try:
        machine_from_text(text)
    except Exception:  # noqa: BLE001 - a version that cannot be read is not made
        return None
    return text


def _actions_of(state: dict | None) -> dict:
    state = state or {}
    return state.get("on") or {}


def drop_state(text: str, gone: str, fallback: str) -> str | None:
    """The workflow without state `gone`: every action into it leads to `fallback`, a rule serving the version as of it serves the latest, and
    a workflow that started in it starts in `fallback`. None when the result is not a workflow."""
    raw = _load(text)
    if gone not in (raw.get("states") or {}) or fallback not in raw["states"] or gone == fallback:
        return None
    del raw["states"][gone]
    if raw.get("initial") == gone:
        raw["initial"] = fallback

    def fix(node):
        if isinstance(node, dict):
            if set(node) == {"from"} and node["from"] == gone:
                return "latest"
            return {k: fix(v) for k, v in node.items()}
        if isinstance(node, list):
            return [fix(v) for v in node]
        return node

    for name, state in list(raw["states"].items()):
        state = raw["states"][name] = fix(state or {})
        for t in _actions_of(state).values():
            if isinstance(t, dict) and t.get("to") == gone:
                t["to"] = fallback
    return _valid(_dump(raw))


def change_action(text: str, state: str, action: str) -> str | None:
    """The workflow with action `action` of `state` defined otherwise: an action that needs people's parts needs another number of them (`pass`:
    any or majority to all, all to majority, n to n + 1); any other action leads to another state (the first, in the order of the file, with
    which the version is still a workflow). None when no such version is a workflow."""
    raw = _load(text)
    t = _actions_of((raw.get("states") or {}).get(state)).get(action)
    if not isinstance(t, dict):
        return None
    requires = t.get("requires")
    if isinstance(requires, dict) and requires.get("type") in ("approval", "signature"):
        now = requires.get("pass", "any")
        requires["pass"] = "majority" if now == "all" else now + 1 if isinstance(now, int) and not isinstance(now, bool) else "all"
        return _valid(_dump(raw))
    for to in [s for s in raw["states"] if s != t.get("to")]:
        t["to"] = to
        made = _valid(_dump(raw))
        if made:
            return made
    return None


def only_initial(text: str) -> str | None:
    """Starting in the first other state from which the version is still a workflow (every state reachable)."""
    raw = _load(text)
    for other in [s for s in raw["states"] if s != raw.get("initial")]:
        raw["initial"] = other
        one = _valid(_dump(raw))
        if one:
            return one
    return None


def only_create(text: str) -> str | None:
    """With `create: {by: anyone}` when the workflow has no `create`; else with another `by` (org_admin, or anyone when it was org_admin), or,
    when neither is a workflow, without `create`."""
    raw = _load(text)
    if raw.get("create") is None:
        raw["create"] = {"by": "anyone"}
        return _valid(_dump(raw))
    for by in ("org_admin", "anyone"):
        if raw["create"].get("by") != by:
            one = _load(text)
            one["create"]["by"] = by
            made = _valid(_dump(one))
            if made:
                return made
    del raw["create"]
    return _valid(_dump(raw))


def only_default_access(text: str) -> str | None:
    raw = _load(text)
    raw["default_access"] = "own" if raw.get("default_access", "deny") == "deny" else "deny"
    return _valid(_dump(raw))


def only_attributes(text: str) -> str | None:
    """With one more attribute, any value allowed, that no document holds."""
    raw = _load(text)
    attributes = dict(raw.get("attributes") or {})
    name = "release_attempt_note"
    while name in attributes:
        name += "_"
    attributes[name] = {}
    raw["attributes"] = attributes
    return _valid(_dump(raw))


def only_access(text: str) -> str | None:
    """The access rules alone changed: every rule serves and finds nothing (the release check's "nothing" version)."""
    return _valid(variants(text)["nothing"])


def only_guidance(text: str) -> str | None:
    """The guidance of every state changed (an access rule's own guidance is part of the access rules, and is left as it is)."""
    raw = _load(text)
    for name, state in raw["states"].items():
        state = raw["states"][name] = state or {}
        state["guidance"] = (state.get("guidance") or f"State {name}.") + " (guidance changed)"
    return _valid(_dump(raw))


def only_transitions(text: str) -> str | None:
    """One action defined otherwise (`change_action`): the first, in the order of the file, for which the version is still a workflow."""
    raw = _load(text)
    for state, body in raw["states"].items():
        for action in _actions_of(body):
            made = change_action(text, state, action)
            if made:
                return made
    return None


ONLY = {"only_initial": only_initial, "only_create": only_create, "only_default_access": only_default_access, "only_attributes": only_attributes,
        "only_access": only_access, "only_guidance": only_guidance, "only_transitions": only_transitions}


def _state(entries) -> str | None:
    return next((e[1] for e in reversed(entries) if e[0] == "state"), None)


def _trailing_parts(entries) -> dict:
    """The actions with people's parts in the trailing run of `given` and `evidence` entries, and how many entries each has."""
    out: dict = {}
    for e in reversed(entries):
        if e[0] not in ("given", "evidence"):
            break
        out[e[1]] = out.get(e[1], 0) + 1
    return out


def blocking_version(text: str, before: dict, after: dict) -> tuple[str | None, str]:
    """(version, why): a version that the documents as they were `before` do not block and the documents `after` the step do: the state the
    step leads to dropped, or, when the step stays in the state and records a person's part of an action, that action changed."""
    for doc, entries in after.items():
        old = before.get(doc)
        if old is None or tuple(old) == tuple(entries):
            continue
        s, t = _state(old), _state(entries)
        if t != s:
            v = drop_state(text, t, s)
            return (v, f"drops state {t}") if v else (None, f"a version without state {t} is not a workflow")
        new_parts = {a for a, n in _trailing_parts(entries).items() if n > _trailing_parts(old).get(a, 0)}
        for action in sorted(new_parts):
            v = change_action(text, s, action)
            if v:
                return v, f"changes action {action} of {s}"
        return None, "the step changes neither the state nor a person's part a version can block"
    return None, "the step changes no document"


# ── the scenarios of one situation ─────────────────────────────────────────────────────────────────────


def scenarios(name: str, text: str, people: list[str], entries: dict, before: dict | None, ttl: float, kinds=KINDS) -> tuple[list[Scenario], list[NotMade]]:
    """The scenarios of a situation whose documents have `entries`; `before` holds the documents of the situation before it on the same path
    (None for the first); `ttl` is the time allowed for approving a pending release. People: A, B (may release and approve) and C (may neither)."""
    if len(people) < 2:
        return [], [NotMade(k, "the world has fewer than two people") for k in kinds]
    others = variants(text)
    v, v2 = others["reversed"], others["nothing"]
    sv, sv2, s0 = sha256_text(v), sha256_text(v2), sha256_text(text)
    a, b = people[0], people[1]
    c = people[2] if len(people) > 2 else None
    made: list[Scenario] = []
    skipped: list[NotMade] = []
    rel = lambda who, h, **x: Op("release", who=who, handle=h, **x)  # noqa: E731
    app = lambda who, h, digest: Op("approve", who=who, handle=h, digest=digest)  # noqa: E731

    def add(kind, ops, start=None, repository=False, fresh=False):
        if kind in kinds:
            made.append(Scenario(kind, ops, dict(start if start is not None else entries), repository, fresh))

    def skip(kind, why):
        if kind in kinds:
            skipped.append(NotMade(kind, why))

    add("self_approval", [rel(a, "v", text=v), app(a, "v", sv)])
    add("right_lost_before_commit", [rel(a, "v", text=v), Op("approve", who=b, handle="v", digest=sv, revoke=True)])
    add("wrong_digest", [rel(a, "v", text=v), app(b, "v", sv2)])
    if c is not None:
        add("no_right", [rel(a, "v", text=v), app(c, "v", sv)])
    else:
        skip("no_right", "the world has fewer than three people")
    add("ttl_before", [rel(a, "v", text=v), Op("clock", seconds=ttl - 60), app(b, "v", sv)])
    add("ttl_after", [rel(a, "v", text=v), Op("clock", seconds=ttl + 60), app(b, "v", sv)])
    add("replaced", [rel(a, "v", text=v), rel(a, "v2", text=v2), app(b, "v2", sv2), app(b, "v", sv)])
    add("identical_pending", [rel(a, "v", text=v), rel(a, "again", text=v), app(b, "v", sv)])
    current = {_state(e) for e in entries.values()}
    raw = _load(text)
    if "incompatible" in kinds:
        state = sorted(current)[0] if current else None
        fallback = next((s for s in raw["states"] if s not in current), None)
        bad = drop_state(text, state, fallback) if state and fallback else None
        if bad:
            add("incompatible", [rel(a, "bad", text=bad)])
        else:
            skip("incompatible", "no version without the documents' state can be made")
    blocking = ("blocking_state", "blocking_before_release_commit", "blocking_before_approval_commit")
    if set(blocking) & set(kinds):
        block, why = blocking_version(text, before, entries) if before is not None else (None, "the first situation of a path has no step before it")
        if block:
            sb = sha256_text(block)
            add("blocking_state", [rel(a, "block", text=block), Op("documents", documents=dict(entries)), app(b, "block", sb)], start=before)
            add("blocking_before_release_commit", [Op("release", who=a, handle="block", text=block, during=dict(entries))], start=before)
            add("blocking_before_approval_commit", [rel(a, "block", text=block), Op("approve", who=b, handle="block", digest=sb, during=dict(entries))],
                start=before)
        else:
            for kind in blocking:
                skip(kind, why)
    for kind, make in ONLY.items():
        if kind not in kinds:
            continue
        one = make(text)
        if one is None:
            skip(kind, "a version that differs in that part alone is not a workflow")
            continue
        add(kind, [rel(a, "one", text=one), app(b, "one", sha256_text(one)), rel(a, "back", sha=s0)])
    add("rollback", [rel(a, "v", text=v), app(b, "v", sv), rel(a, "back", sha=s0), app(b, "back", s0)])
    add("approved_twice", [rel(a, "v", text=v), app(b, "v", sv), app(b, "v", sv)])
    add("releaser_lost_right", [rel(a, "v", text=v), Op("rights", release_by=(b,), approve_by=(a, b)), app(b, "v", sv)])
    add("first_release", [rel(a, "first", text=text), app(b, "first", s0)], start={}, fresh=True)
    add("comments_meanwhile", [rel(a, "v", text=v), rel(a, "comment", text=text + "\n# a comment, nothing else\n"), app(b, "v", sv)])
    add("missing_digest", [rel(a, "v", text=v), app(b, "v", None)])
    add("dry_run", [Op("dry_run", who=a, text=v), rel(a, "v", text=v), app(b, "v", sv)])
    add("release_text_in_force", [rel(a, "same", text=text)])
    add("approved_after_expiry", [rel(a, "v", text=v), Op("clock", seconds=ttl + 60), app(b, "v", sv), app(b, "v", sv)])
    add("releaser_lost_right_before_commit", [rel(a, "v", text=v), Op("approve", who=b, handle="v", digest=sv, revoke_release=a)])
    doc = sorted(entries)[0] if entries else None
    if doc is None:
        for kind in REPOSITORY_KINDS:
            skip(kind, "the world holds no document")
    else:
        add("missing_at_release", [Op("drop_document", doc=doc), rel(a, "v", text=v)], repository=True)
        add("missing_at_approval", [rel(a, "v", text=v), Op("drop_document", doc=doc), app(b, "v", sv)], repository=True)
        add("reload", [rel(a, "v", text=v), app(b, "v", sv), rel(a, "v2", text=v2), Op("reload")], repository=True)
    return made, skipped


# ── playing a scenario on the engine ───────────────────────────────────────────────────────────────────


@contextmanager
def clock(seconds: float):
    """The engine's clock (the one the world reads to time a pending release out) moved on by `seconds`; the clock the release log stamps
    an attempt with is not moved, so a release made at the start of the scenario is `seconds` old."""
    import docflow.stores.world as world_module

    real = world_module.datetime

    class Moved(real):
        @classmethod
        def now(cls, tz=None):
            return real.now(tz) + timedelta(seconds=seconds)

    world_module.datetime = Moved
    try:
        yield
    finally:
        world_module.datetime = real


def _terms(ids: list[str]) -> list[dict]:
    return [{"user": f"{u}@example.test"} for u in ids]


def engine_world(live: World, name: str, text: str, start: dict, release_by: list[str], approve_by: list[str]) -> World:
    """A copy of the live world (`release_check.copy_of`) with the documents at `start` and the host's rights given to the named people."""
    machine = machine_from_text(text)
    w = copy_of(live, name, machine, text)
    for doc_id, entries in start.items():
        w.documents[doc_id].timeline = Timeline(machine, tuple(entries))
    w.set_release_rights(release_by=_terms(release_by), approve_by=_terms(approve_by))
    return w


def repository_world(world: World, name: str, a: str, b: str, release_by: list[str], approve_by: list[str], repo=None):
    """(world, repository): `world` written to `repo` (None: a new in-memory repository; its first release made by A and approved by B) and a
    world opened from it, written through from then on."""
    from docflow.stores.repository import InMemoryRepository, PassageIn
    from docflow.stores.search_index import Corpus
    from docflow.stores.world_store import open_world, save_world, versions_of

    from .run import vector_of
    from .worlds import text_of

    repo = repo if repo is not None else InMemoryRepository()
    corpus = Corpus([], array.array("f"))
    for d in world.documents.values():
        for version in sorted(versions_of(d)):
            corpus.add(d.id, version, [text_of(d.id, version)], [vector_of(version)])
    save_world(world, repo, corpus, released_by=a, approved_by=b)
    content = lambda doc, version: [PassageIn(0, (0, 0), "", text_of(doc, version), tuple(vector_of(version)))]  # noqa: E731
    return open_world(repo, content=content, release_by=_terms(release_by), approve_by=_terms(approve_by)), repo


def engine_in_force(world: World, name: str) -> tuple[str | None, str | None]:
    """(the sha256 of the text in force, the digest of the rules the world runs): the registry's rules, or "documents differ" when a document
    of the workflow runs other rules than the registry's; (None, None) while the first release of the workflow is not on record (a world with
    a repository runs a workflow only after it)."""
    if not world.first_released(name):
        return None, None
    machine = world.workflows[name] if name in world.workflows else None
    if machine is None:
        return world.workflow_sha(name), "no rules"
    if any(d.workflow == name and d.timeline.machine is not machine for d in world.documents.values()):
        return world.workflow_sha(name), "documents differ"
    return world.workflow_sha(name), rules_digest(machine)


def after_evaluation(world: World, approving: bool, then) -> None:
    """A controlled interleaving, made from the step and not in the engine: after the next release (`approving` False) or approval (True) this
    world evaluates, and before its commit under the writer lock, `then()` runs (the host taking a right away, a document moving on). The
    world's own `_evaluate` is wrapped on this world object only, once."""
    inner = world._evaluate

    def evaluate(*args, **kwargs):
        out = inner(*args, **kwargs)
        if bool(kwargs.get("approving")) == approving:
            del world._evaluate  # once
            then()
        return out

    world._evaluate = evaluate


def lose_right_before_commit(world: World, who: str, release_by: list[str], approve_by: list[str]) -> None:
    """After the next approval's evaluation (its first check of the person), before its commit: the host takes the right to approve away from `who`."""
    after_evaluation(world, True, lambda: world.set_release_rights(release_by=_terms(release_by), approve_by=_terms([p for p in approve_by if p != who])))


def move_documents(world: World, name: str, documents: dict) -> None:
    for doc_id, entries in documents.items():
        world.documents[doc_id].timeline = Timeline(world.workflows[name], tuple(entries))


def fresh_world(name: str, text: str, people: list[str], release_by: list[str], approve_by: list[str], repo=None) -> World:
    """A world built in code over `repo` (None: a new in-memory repository), empty, written through, with the people and no release of the workflow on record."""
    from docflow.stores.repository import InMemoryRepository, PassageIn
    from docflow.stores.world_store import WriteThrough

    from .run import vector_of
    from .worlds import text_of

    content = lambda doc, version: [PassageIn(0, (0, 0), "", text_of(doc, version), tuple(vector_of(version)))]  # noqa: E731
    w = World({name: machine_from_text(text)}, WriteThrough(repo if repo is not None else InMemoryRepository(), content))
    w.add_org("O1")
    for p in people:
        w.add_user(p, "O1")
    w.set_release_rights(release_by=_terms(release_by), approve_by=_terms(approve_by))
    return w


def _refuses_to_go_on() -> tuple:
    from docflow.stores.world_store import LogDiverged

    return (RulesDiverged, LogDiverged)


REFUSES_TO_GO_ON = _refuses_to_go_on()  # the engine refusing to go on (rules other than those released; a release log its repository cannot take)


def refused_to_go_on(error: Exception) -> str:
    """The status a step gets when the engine refuses to go on, as the release check counts `RulesDiverged`: never an expected answer, so a
    difference (a kill), not an error of the run."""
    return "rules_diverged" if isinstance(error, RulesDiverged) else "log_diverged"


def play_engine(sc: Scenario, live: World, name: str, text: str, release_by: list[str], approve_by: list[str], repository=None) -> list[tuple]:
    """[(op index, status, sha in force, rules digest)] after every release, approval, grant of the rights, dry run and reload of the scenario,
    on the engine. `repository`: a function that gives a new, empty repository (PostgreSQL); when given, every world of the scenario is saved to
    one and opened from it, and it is dropped and closed when the scenario ends. None: the repository scenarios and the fresh world use a new
    in-memory repository, the others an in-memory world."""
    with repositories(repository) as new_repository:
        return _play_engine(sc, live, name, text, release_by, approve_by, new_repository, repository is not None)


@contextmanager
def repositories(repository):
    """A function giving a new repository from `repository` (None: a function giving None, so the caller makes an in-memory one); every
    repository it gave is dropped and closed on the way out."""
    made = []
    try:
        yield (lambda: made.append(repository()) or made[-1]) if repository else (lambda: None)
    finally:
        for repo in made:
            repo.drop_all()
            repo.close()


def stored_world(live: World, name: str, text: str, start: dict, release_by: list[str], approve_by: list[str], new_repository, stored: bool):
    """(world, repository): `engine_world`; with `stored`, that world saved to a new repository from `new_repository` and the world opened
    from it (`repository_world`), so every step writes through to that store."""
    world = engine_world(live, name, text, start, release_by, approve_by)
    if not stored:
        return world, None
    return repository_world(world, name, release_by[0], release_by[1], release_by, approve_by, new_repository())


def _play_engine(sc: Scenario, live: World, name: str, text: str, release_by: list[str], approve_by: list[str], new_repository, stored: bool) -> list[tuple]:
    from docflow.stores.world_store import load_world

    if sc.fresh:
        world = fresh_world(name, text, list(live.users)[:3], release_by, approve_by, new_repository())
        repo = None
    else:
        world, repo = stored_world(live, name, text, sc.start, release_by, approve_by, new_repository, stored or sc.repository)
    rights = (list(release_by), list(approve_by))
    ids: dict = {}
    out = []
    moved = 0.0
    for i, op in enumerate(sc.ops):
        with clock(moved):
            if op.kind == "clock":
                moved = op.seconds
                continue
            if op.kind == "documents":
                move_documents(world, name, op.documents)
                continue
            if op.kind == "drop_document":
                del world.documents[op.doc]
                continue
            if op.during is not None:
                after_evaluation(world, op.kind == "approve", lambda d=op.during: move_documents(world, name, d))
            if op.kind == "rights":
                try:
                    world.set_release_rights(release_by=_terms(list(op.release_by)), approve_by=_terms(list(op.approve_by)))
                    status, rights = "accepted", (list(op.release_by), list(op.approve_by))
                except ValueError:
                    status = "refused"
            elif op.kind == "dry_run":
                try:
                    status = world.release(name, by=op.who, text=op.text, dry_run=True)["status"]
                except REFUSES_TO_GO_ON as e:
                    status = refused_to_go_on(e)
            elif op.kind == "release":
                version = {"text": op.text} if op.text is not None else {"sha": op.sha}
                try:
                    report = world.release(name, by=op.who, **version)
                    status, ids[op.handle] = report["status"], report.get("release_id")
                except REFUSES_TO_GO_ON as e:
                    status, ids[op.handle] = refused_to_go_on(e), None
            elif op.kind == "approve":
                if op.revoke:
                    lose_right_before_commit(world, op.who, *rights)
                if op.revoke_release:
                    after_evaluation(world, True, lambda r=rights, p=op.revoke_release: world.set_release_rights(
                        release_by=_terms([x for x in r[0] if x != p]), approve_by=_terms(r[1])))
                try:
                    world.approve_release(name, ids.get(op.handle), by=op.who, text_sha=op.digest)
                    status = "accepted"
                except ReleaseRefused as e:
                    status = e.report.get("status", "refused")
                except REFUSES_TO_GO_ON as e:
                    status = refused_to_go_on(e)
            elif op.kind == "reload":
                try:
                    world = load_world(repo, release_by=_terms(rights[0]), approve_by=_terms(rights[1]))
                    status = "accepted"
                except REFUSES_TO_GO_ON as e:
                    status = refused_to_go_on(e)
            else:
                raise ValueError(f"unknown step {op.kind!r}")
            out.append((i, status, *engine_in_force(world, name)))
    return out


# ── playing a scenario on the expected answers (`evalkit.oracle.release_steps`) ────────────────────────


T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)  # the time a scenario starts, for the expected answers (the engine reads its own clock)

# The answers to the open questions of the expected answers (Q1-Q15 of `evalkit.oracle.releases.QUESTIONS`), set to the engine's documented
# behaviour. One place; each with the one line it comes from. `assumptions()` turns them into the oracle's `Assumptions`.
SETTINGS = {
    "Q1": ("24 h; an approval later than 24 h after the release finds it expired, one exactly at 24 h does not", "pending releases expire after 24 h, strictly after"),
    "Q2": ("refused", "an identical pending release is refused"),
    "Q3": ("no", "a newer pending release does not end an older one; only an actual release does"),
    "Q4": ("refused", "rights, different-person and digest refusals come first: refused, nothing logged"),
    "Q5": ("refused", "an approval naming a release that is no longer pending is refused"),
    "Q6": ("any difference counts", "`when` and `unless` count; `by` is compared as a set of terms (the oracle's setting also counts a change of the order of "
                                    "the terms of `by` alone, which no attempt here makes)"),
    "Q7": ("terms", "`by` as a set of terms, not of the people they cover"),
    "Q8": ("through the option", "a value set by a `choose` option is declared by the new version through that option"),
    "Q9": ("repository documents missing from the world, at release and at approval",
           "the engine refuses a release, and expires an approval, when the world lacks a document its repository holds; it makes no check of the "
           "other direction (a world document the repository lacks) at release, so the oracle's setting for that is off (no attempt makes one)"),
    "Q10": ("any known version", "a rollback may name any known version, released or only submitted"),
    "Q11": ("refused", "a rollback naming the version in force is refused: nothing is swapped and no accepted entry is logged"),
    "Q12": ("a change", "white space inside guidance is a change of the rules"),
    "Q13": ("UTF-8 bytes", "the digest is the SHA-256 of the text's UTF-8 bytes"),
    "Q14": ("two lists", "who may release and who may approve are two lists"),
    "Q15": ("expires", "a pending release expires when a version that differs only in comments or white space is released meanwhile"),
}
PENDING_LIFETIME = timedelta(hours=24)  # Q1


def assumptions():
    """The oracle's `Assumptions` for SETTINGS (Q7, Q13, Q14 and Q15 are the oracle's own defaults)."""
    from .oracle.releases import Assumptions

    return Assumptions(pending_lifetime=PENDING_LIFETIME, at_limit_expired=False, identical_pending="refused", new_pending_ends_older=False,
                       refusal_before_expiry=True, approve_not_pending="refused", any_difference_counts=True, choose_declares=True,
                       world_not_in_repo_at_release=False, rollback_any_earlier=True, rollback_unreleased=True, rollback_current="refused",
                       value_whitespace_is_layout=False)


@dataclass(frozen=True)
class Setting:
    """What the expected answers are told about the people and the documents, besides the histories: the people's records and the workspace
    of the world file (`evalkit.worlds.load_spec`), and each document's author and the people invited to it; and the creation the world file
    makes (workspace id, author, creator, the people named for the slots of `create`, the base attributes), for a creation attempt."""
    people: dict
    workspace: dict
    documents: dict  # doc -> (author, invited)
    creation: dict = field(default_factory=dict)


def setting_of(live: World, workflow: str) -> Setting:
    from .worlds import load_spec

    spec = load_spec(workflow)
    raw = yaml.load(spec.workflow_path.read_text(encoding="utf-8"), Loader=_Loader)
    slots = ((raw.get("create") or {}).get("assign") or {})
    creation = {"workspace": spec.workspace, "owner": spec.owner, "creator": spec.creator,
                "assign": {k: list(v) for k, v in spec.assign.items() if k in slots}, "attrs": spec.variants()[0]}
    # each document's author and invited people as the world file states them (every document of the grid is the spec's document); the
    # engine world gives only the documents' ids, and a document whose author or invited people differ from the world file stops the check
    stated = (spec.owner, tuple(sorted(spec.invited)))
    docs = {}
    for d in live.documents.values():
        if d.workflow != workflow:
            continue
        if (d.owner, tuple(sorted(d.invited))) != stated:
            raise ValueError(f"{workflow} {d.id}: author or invited people differ from the world file ({d.owner}, {sorted(d.invited)} against {stated})")
        docs[d.id] = stated
    return Setting(spec.people, spec.workspaces[spec.workspace], docs, creation)


def oracle_world(name: str, text: str, people: list[str], release_by: list[str], approve_by: list[str], setting: Setting, docs: dict,
                 fresh: bool = False, repository=None):
    """The expected answers' world (`release_steps.ReleaseWorld`): the known people, the host's grant (the same `user` terms the engine is
    given), and, unless `fresh`, the text in force released by the first person who may release and approved by another who may approve (the
    engine's copy of the world starts with that text in force), then the documents `docs` ({doc: history entries}) under it. `repository`:
    the documents the repository holds (None: those the world holds)."""
    from .oracle import release_steps as rs
    from .oracle import releases as rel
    from .oracle.doc import Cast as PeopleRecords
    from .oracle.doc import Doc

    w = rs.ReleaseWorld(people, _terms(release_by), _terms(approve_by), assumptions(), directory=PeopleRecords.from_people(setting.people))
    w.workspace, w.workspace_org = setting.workspace, setting.workspace.get("org")  # the records and workspace of the world file
    if fresh:
        return w
    seeder = release_by[0]
    seed = [w.step(rel.Release(seeder, name, text, T0 - timedelta(seconds=2), id="seed")),
            w.step(rel.Approve(next(p for p in approve_by if p != seeder), name, "seed", rel.digest(text), T0 - timedelta(seconds=1)))]
    if seed[1].status != rs.ACCEPTED:
        raise RuntimeError(f"the expected answers do not put the text in force at the start: {seed}")
    records = PeopleRecords.from_people(setting.people)
    for doc_id, entries in sorted(docs.items()):
        owner, invited = setting.documents[doc_id]
        d = Doc(None, records, setting.workspace, setting.workspace.get("org"), doc_id, owner, invited)
        d.entries = list(entries)
        w.add(name, d)
    if repository is not None:
        w.set_repository(name, repository)
    return w


def _in_force(w, name: str) -> str | None:
    from .oracle.releases import UNKNOWN

    f = w.releases.in_force().get(name)
    return UNDETERMINED if f == UNKNOWN else f


def _move(w, documents: dict) -> None:
    """The documents of the expected answers' world move on to these histories."""
    for doc_id, entries in documents.items():
        w.docs[doc_id].entries = list(entries)


def play_oracle(sc: Scenario, name: str, text: str, people: list[str], release_by: list[str], approve_by: list[str], setting: Setting) -> list[tuple]:
    """[(op index, status, sha in force)] of the same scenario on the expected answers (`release_steps.ReleaseWorld`, with the release
    rules of `releases.ReleaseOracle`), step for step:
    - a release by text is its `Release`, a release by hash its `Rollback`, an approval its `Approve`;
    - a change of the host's rights is its `Rights` (Grant rights), and so is the approver's right taken away before an approval's commit
      (`revoke`), applied before the approval: its commit reads the rights in the state it commits in (release_steps: "What the commit of an
      approval must read again, in the σ it commits in");
    - documents that move on between a step's evaluation and its commit (`during`) are given to the step as they are at its commit, for the
      same reason;
    - a dry run is its `dry_run`, which leaves its world unchanged;
    - a reload is its `Reload` with the stored rules and release log those the engine wrote (the scenario changes neither);
    - a document dropped from the world is no longer among its documents; the repository still holds it.
    A status or text in force the expected answers leave undetermined is given as "undetermined"."""
    from .oracle import release_steps as rs
    from .oracle import releases as rel

    w = oracle_world(name, text, people, release_by, approve_by, setting, {} if sc.fresh else sc.start, sc.fresh,
                     frozenset(sc.start) if sc.repository else None)
    rights = (list(release_by), list(approve_by))
    ids: dict = {}
    out = []
    at = T0

    def given(status):
        return UNDETERMINED if status == rs.UNDETERMINED else status

    for i, op in enumerate(sc.ops):
        if op.kind == "clock":
            at = T0 + timedelta(seconds=op.seconds)
            continue
        if op.kind == "documents":
            _move(w, op.documents)
            continue
        if op.kind == "drop_document":
            w.docs.pop(op.doc, None)
            w.workflow_of.pop(op.doc, None)
            continue
        if op.during is not None:
            _move(w, op.during)
        if op.kind == "rights":
            a = w.step(rs.Rights(tuple(_terms(list(op.release_by))), tuple(_terms(list(op.approve_by)))))
            if a.status == rs.ACCEPTED:
                rights = (list(op.release_by), list(op.approve_by))
        elif op.kind == "dry_run":
            a = rs.dry_run(w, rel.Release(op.who, name, op.text, at, id=f"s{i}")).answer
        elif op.kind == "release":
            step = (rel.Release(op.who, name, op.text, at, id=f"s{i}") if op.text is not None else rel.Rollback(op.who, name, op.sha, at, id=f"s{i}"))
            a = w.step(step)
            ids[op.handle] = a.verdict.release if a.verdict is not None else None
        elif op.kind == "approve":
            if op.revoke:
                lost = w.step(rs.Rights(tuple(_terms(rights[0])), tuple(_terms([p for p in rights[1] if p != op.who]))))
                if lost.status != rs.ACCEPTED:
                    raise RuntimeError(f"the expected answers refuse the grant that takes the right to approve away: {lost}")
            if op.revoke_release:
                lost = w.step(rs.Rights(tuple(_terms([p for p in rights[0] if p != op.revoke_release])), tuple(_terms(rights[1]))))
                if lost.status != rs.ACCEPTED:
                    raise RuntimeError(f"the expected answers refuse the grant that takes the right to release away: {lost}")
            a = w.step(rel.Approve(op.who, name, ids.get(op.handle), op.digest, at))
        elif op.kind == "reload":
            a = w.step(rs.Reload(name))
        else:
            raise ValueError(f"unknown step {op.kind!r}")
        out.append((i, given(a.status), _in_force(w, name)))
    return out


# ── the comparison ─────────────────────────────────────────────────────────────────────────────────────


UNDETERMINED = "undetermined"


def compare(engine: list[tuple], expected: list[tuple], texts: dict[str, str]) -> tuple[list[dict], int]:
    """(differences, steps left undetermined) between what the engine did and the expected answers, step by step: the status, the sha of the
    text in force, and the rules the engine runs against the rules of the text the expected answer says is in force (`texts`: sha -> text of
    every version the scenario knows). A step one side has and the other has not is a difference too. A step the expected answers leave
    undetermined (status or text in force) is counted apart, and the rest of that scenario is not compared (what follows rests on it)."""
    digests: dict = {}

    def rules_of(sha):
        if sha not in digests:
            digests[sha] = rules_digest(machine_from_text(texts[sha])) if sha in texts else None
        return digests[sha]

    diffs = []
    for k in range(max(len(engine), len(expected))):
        e = engine[k] if k < len(engine) else None
        x = expected[k] if k < len(expected) else None
        if e is None or x is None or e[0] != x[0]:
            diffs.append({"step": (e or x)[0], "engine": e, "expected": x, "what": "the steps compared differ"})
            continue
        if UNDETERMINED in (x[1], x[2]):
            return diffs, len(expected) - k
        what = []
        if e[1] != x[1]:
            what.append(f"status {e[1]} != expected {x[1]}")
        if e[2] != x[2]:
            what.append("the text in force differs")
        if x[2] is not None and e[3] != rules_of(x[2]):  # None: no release of the workflow on record yet (no rules to compare)
            what.append("the rules the engine runs are not those of the text expected in force")
        if what:
            diffs.append({"step": e[0], "engine_status": e[1], "expected_status": x[1], "engine_in_force": (e[2] or "")[:12],
                          "expected_in_force": (x[2] or "")[:12], "what": "; ".join(what)})
    return diffs, 0


# ── an outside event at a person's action ──────────────────────────────────────────────────────────────


EVENT = "release_attempts_outside_event"  # an event no workflow names


def person_actions(workflow: str, state: str) -> list[str]:
    """The actions of `state` the workflow file gives no `event` (read with the oracle's reader of the file, not the engine's): the actions an
    outside event is fired at."""
    from .oracle.policy import load_policy

    policy = load_policy(ROOT / "workflows" / f"{workflow}.yml")
    return sorted(a for a, t in policy.actions(state).items() if not (t or {}).get("event"))


def event_attempts(live: World, name: str, text: str, people: list[str], setting: Setting, repository=None) -> tuple[list[dict], int]:
    """(differences, attempts left undetermined) when the host fires an outside event at each action of the documents' state that the workflow file gives no `event`:
    the engine (`fire_event`) against the expected answers (`release_steps.Act` with the event), by status and by whether the history changed.
    `repository`: as for `play_engine`; each attempt's world is then saved to a new repository of it and opened from it."""
    from .oracle import release_steps as rs

    diffs, open_ = [], 0
    for doc_id, entries in sorted({d.id: tuple(d.timeline.entries) for d in live.documents.values() if d.workflow == name}.items()):
        for action in person_actions(name, _state(entries)):
            with repositories(repository) as new_repository:
                world, _ = stored_world(live, name, text, {}, people[:2], people[:2], new_repository, repository is not None)
                moved = world.fire_event(doc_id, action, EVENT)
                got = ("accepted" if moved is not None else "refused", tuple(world.documents[doc_id].timeline.entries) != entries)
            expected_world = oracle_world(name, text, people, people[:2], people[:2], setting, {doc_id: entries})
            a = expected_world.step(rs.Act(None, doc_id, action, event=EVENT))
            want = (a.status, tuple(expected_world.docs[doc_id].entries) != entries)
            if a.status == rs.UNDETERMINED:
                open_ += 1
                continue
            if got != want:
                diffs.append({"step": 0, "doc": doc_id, "action": action, "engine_status": got[0], "expected_status": want[0],
                              "what": f"outside event: engine {got[0]}, history changed {got[1]}; expected {want[0]}, history changed {want[1]}"})
    return diffs, open_


def event_attempt_count(live: World, name: str) -> int:
    return sum(len(person_actions(name, _state(tuple(d.timeline.entries)))) for d in live.documents.values() if d.workflow == name)


# ── grants of the rights to release and approve ────────────────────────────────────────────────────────


# The grants the host makes (inputs; the expected answer is the oracle's `Rights` step): a term that covers people only through a document, the
# address of no known person, and no grant at all.
RIGHTS_GRANTS = ("author", {"user": "no-such-person@example.test"}, None)


def rights_attempts(live: World, name: str, text: str, people: list[str], setting: Setting, repository=None) -> tuple[list[dict], int]:
    """(differences, grants left undetermined) when the host grants the rights to release and approve as in RIGHTS_GRANTS, each to both lists: the engine
    (`set_release_rights`; a ValueError is a refusal) against the expected answers (`release_steps.Rights`), by status and by whether the
    rights changed. `repository`: as for `event_attempts`."""
    from .oracle import release_steps as rs

    diffs, open_ = [], 0
    for grant in RIGHTS_GRANTS:
        with repositories(repository) as new_repository:
            w, _ = stored_world(live, name, text, {}, people[:2], people[:2], new_repository, repository is not None)
            before = dict(w._rights)
            try:
                w.set_release_rights(release_by=grant, approve_by=grant)
                status = "accepted"
            except ValueError:
                status = "refused"
            got = (status, w._rights != before)
        expected_world = oracle_world(name, text, people, people[:2], people[:2], setting, {})
        rt = expected_world.rt
        terms = None if grant is None else (grant,)
        a = expected_world.step(rs.Rights(terms, terms))
        if a.status == rs.UNDETERMINED:
            open_ += 1
            continue
        want = (a.status, expected_world.rt != rt)
        if got != want:
            diffs.append({"step": 0, "grant": repr(grant), "engine_status": got[0], "expected_status": want[0],
                          "what": f"grant of the rights: engine {got[0]}, rights changed {got[1]}; expected {want[0]}, rights changed {want[1]}"})
    return diffs, open_


# ── grants whose terms cover people without a document ──────────────────────────────────────────────────


COVERING_GRANTS = ("everyone", "anyone", "org_admin")  # grant terms read without a document (inputs; the oracle's `Rights` answers them)


def holders_of(world: World) -> tuple:
    """(who may release, who may approve) in an engine world: the known people `World._may` lets through."""
    return tuple(frozenset(u for u in world.users if world._may(u, kind) is None) for kind in ("release", "approve"))


def grant_cover_attempts(live: World, name: str, text: str, people: list[str], setting: Setting, repository=None) -> tuple[list[dict], int]:
    """(differences, grants left undetermined) when the host grants both rights to each term of COVERING_GRANTS: the engine
    (`set_release_rights`, then who `_may` release and approve) against the expected answers (`release_steps.Rights`, then the people its
    grant covers, `holders`), by status and by the people who hold each right."""
    from .oracle import release_steps as rs

    diffs, open_ = [], 0
    for term in COVERING_GRANTS:
        with repositories(repository) as new_repository:
            w, _ = stored_world(live, name, text, {}, people[:2], people[:2], new_repository, repository is not None)
            try:
                w.set_release_rights(release_by=term, approve_by=term)
                status = "accepted"
            except ValueError:
                status = "refused"
            got = (status, holders_of(w))
        expected_world = oracle_world(name, text, people, people[:2], people[:2], setting, {})
        a = expected_world.step(rs.Rights((term,), (term,)))
        if a.status == rs.UNDETERMINED:
            open_ += 1
            continue
        want = (a.status, tuple(frozenset(expected_world.holders(t)) for t in expected_world.rt))
        if got != want:
            diffs.append({"step": 0, "grant": term, "engine_status": got[0], "expected_status": want[0],
                          "what": f"grant {term}: engine {got[0]}, release {sorted(got[1][0])}, approve {sorted(got[1][1])}; "
                                  f"expected {want[0]}, release {sorted(want[1][0])}, approve {sorted(want[1][1])}"[:600]})
    return diffs, open_


# ── writes while the rules in force differ from those released ─────────────────────────────────────────


NEW_UNIT = "release_attempts_unit"  # the unit a person change moves a person to
NEW_DOC = "release_attempts_new"  # the id of the document a creation attempt makes


def diverge(world: World, name: str, text: str) -> bool:
    """The rules in force of workflow `name` changed in place, past the guard of the engine's frozen mapping, to the access rules of the
    release check's "nothing" version in the first state where those differ (what the engine's own check `verify_rules` is there to
    find). False when no state's access rules differ."""
    other = machine_from_text(variants(text)["nothing"])
    machine = world.workflows[name]
    for state in machine.access:
        if machine.access[state] != other.access.get(state):
            machine.access._d[state] = other.access.get(state)
            return True
    return False


def _engine_state(world: World, name: str) -> tuple:
    return (tuple(sorted((u, repr(r)) for u, r in world.users.items())),
            tuple(sorted((d.id, tuple(d.timeline.entries), tuple(sorted(d.invited))) for d in world.documents.values())),
            world.workflow_sha(name), len(world.pending_releases(name)))


def _oracle_state(w) -> tuple:
    s = w.snapshot()
    return (repr(s["in_force"]), repr(s["releases"]), repr(s["docs"]), repr(sorted((p, repr(r)) for p, r in w.directory.items())),
            repr(sorted((i, sorted(d.invited)) for i, d in w.docs.items())))


def _status_of(call) -> str:
    """The status of an engine write: a report's own status, "accepted" when it returns otherwise, "refused" when it raises a refusal
    (`Refused`, `ReleaseRefused`, `ValueError`) or the engine refuses to go on (`RulesDiverged`, `LogDiverged`)."""
    from docflow.support.model import Refused

    try:
        out = call()
    except (Refused, ReleaseRefused, ValueError, *REFUSES_TO_GO_ON):
        return "refused"
    return out["status"] if isinstance(out, dict) and "status" in out else "accepted"


def write_steps(live: World, name: str, text: str, people: list[str], setting: Setting, doc: str, entries) -> tuple[list[tuple], list]:
    """([(label, engine pre-steps and write, oracle pre-steps and write)], [(label, why not made)]): the writes the specification's closing lines name,
    each made where the world allows it. A release of V, an approval of a pending V, a rollback to the text in force before an approved V,
    a person change (the third known person, or the second, moves to another unit), an invitation (of the last known person), a creation
    (the world file's), and, from the steps of the document's state that the oracle lets a person take with no input, the first that moves
    the state (Move), the first that records a person's part (Pending) and the first that adds a version (Upload); and an outside event declared for an action of
    the state (Event)."""
    from .oracle import release_steps as rs
    from .oracle import releases as rel

    others = variants(text)
    v, s0 = others["reversed"], sha256_text(text)
    sv = sha256_text(v)
    a, b = people[0], people[1]
    moved = people[2] if len(people) > 2 else people[1]
    invitee = people[-1]
    made, skipped = [], []

    def eng_release(w, who, **version):
        return w.release(name, by=who, **version)

    def ora_release(o, who, txt):
        return o.step(rel.Release(who, name, txt, T0, id="pre"))

    made.append(("release", lambda w: [], lambda w: eng_release(w, a, text=v), lambda o: [], lambda o: o.step(rel.Release(a, name, v, T0, id="w"))))

    pending: dict = {}  # the release the approval approves: the one its own pre-step made

    def eng_pending(w):
        r = eng_release(w, a, text=v)
        pending["id"] = r["release_id"]
        return [r]

    def ora_pending(o):
        return [ora_release(o, a, v)]

    made.append(("approve", eng_pending, lambda w: (w.approve_release(name, pending["id"], by=b, text_sha=sv), {"status": "accepted"})[1],
                 ora_pending, lambda o: o.step(rel.Approve(b, name, "pre", sv, T0))))

    def eng_approved(w):
        r = eng_release(w, a, text=v)
        return [r, w.approve_release(name, r["release_id"], by=b, text_sha=sv)] if r["status"] == "pending" else [r]  # a release taken live at once has nothing to approve

    def ora_approved(o):
        return [ora_release(o, a, v), o.step(rel.Approve(b, name, "pre", sv, T0))]

    made.append(("rollback", eng_approved, lambda w: eng_release(w, a, sha=s0), ora_approved, lambda o: o.step(rel.Rollback(a, name, s0, T0, id="w"))))
    u = live.users[moved]
    made.append(("person change", lambda w: [], lambda w: w.add_user(moved, u.org, u.groups, u.org_admin, NEW_UNIT, u.positions, u.attrs),
                 lambda o: [], lambda o: o.step(rs.PersonChange(moved, {"unit": NEW_UNIT}))))
    if invitee in live.documents[doc].invited or invitee == live.documents[doc].owner:
        skipped.append(("invite", "the last known person is the author or already invited"))
    else:
        made.append(("invite", lambda w: [], lambda w: w.invite(doc, invitee), lambda o: [], lambda o: o.step(rs.Invite(doc, invitee))))
    c = setting.creation
    made.append(("create", lambda w: [],
                 lambda w: w.add_document(NEW_DOC, c["workspace"], c["owner"], name, creator=c["creator"], assign=c["assign"] or None,
                                          attrs=c["attrs"] or None),
                 lambda o: [], lambda o: o.step(rs.Create(name, NEW_DOC, c["owner"], c["creator"], dict(c["assign"]), dict(c["attrs"])))))
    # a step of the document's state: the first the oracle lets a person take with no input, of each kind
    probe = oracle_world(name, text, people, people[:2], people[:2], setting, {doc: entries})
    found: dict = {}
    for action in sorted(probe.docs[doc].policy.actions(_state(entries))):
        for p in people:
            trial = oracle_world(name, text, people, people[:2], people[:2], setting, {doc: entries})
            if trial.step(rs.Act(p, doc, action)).status != rs.ACCEPTED:
                continue
            new = trial.docs[doc].entries[len(entries):]
            kind = ("Move" if any(e[0] == "state" for e in new) else "Upload" if any(e[0] == "version" for e in new)
                    else "Pending" if any(e[0] == "given" for e in new) else None)
            if kind and kind not in found:
                found[kind] = (p, action)
            break
    # an outside event declared for an action of the document's state, taken by the oracle with the rules as released
    evented = [(action, (t or {})["event"]) for action, t in sorted(probe.docs[doc].policy.actions(_state(entries)).items()) if (t or {}).get("event")]
    for action, event in evented:
        trial = oracle_world(name, text, people, people[:2], people[:2], setting, {doc: entries})
        if trial.step(rs.Act(None, doc, action, event=event)).status == rs.ACCEPTED:
            made.append((f"Event ({action})", lambda w: [], lambda w, action=action, event=event: _fired(w.fire_event(doc, action, event)),
                         lambda o: [], lambda o, action=action, event=event: o.step(rs.Act(None, doc, action, event=event))))
            break
    else:
        skipped.append(("Event", "no action of the document's state declared for an outside event that the oracle takes"))
    for kind in ("Move", "Pending", "Upload"):
        if kind not in found:
            skipped.append((kind, "no step of that kind that a person may take with no input in the document's state"))
            continue
        p, action = found[kind]
        made.append((f"{kind} ({action})", lambda w: [], lambda w, p=p, action=action: w.act(doc, p, action),
                     lambda o: [], lambda o, p=p, action=action: o.step(rs.Act(p, doc, action))))
    return made, skipped


def _fired(moved) -> dict:
    """The status of an outside event fired by the host: accepted when it moved the document; `fire_event` logs a rejected one and returns None."""
    return {"status": "accepted" if moved is not None else "refused"}


def write_attempts(live: World, name: str, text: str, people: list[str], setting: Setting, repository=None) -> tuple[list[dict], int, list, list]:
    """(differences, writes left undetermined, writes made, writes not made with why) when the rules in force differ from those released.
    Each write is made twice, each time on a fresh world written through to a repository (`repository`, else an in-memory one), and on the
    expected answers: as a control, with the rules as released (expected accepted or pending; a refusal of both makes the write "not
    made"); and after `diverge` on the engine and `release_steps.Diverged` on the oracle (the specification, closing lines: refused, σ′ = σ). Both
    are compared by status and by whether the state changed."""
    from .oracle import release_steps as rs

    doc = sorted(d.id for d in live.documents.values() if d.workflow == name)[0]
    entries = tuple(live.documents[doc].timeline.entries)
    steps, skipped = write_steps(live, name, text, people, setting, doc, entries)
    diffs, open_, made = [], 0, []
    for label, eng_pre, eng_write, ora_pre, ora_write in steps:
        seen = {}
        for diverged in (False, True):
            with repositories(repository) as new_repository:
                w, _ = stored_world(live, name, text, {}, people[:2], people[:2], new_repository, True)
                eng_pre(w)
                if diverged and not diverge(w, name, text):
                    skipped.append((label, "no state whose access rules a changed version differs in"))
                    break
                before = _engine_state(w, name)
                status = _status_of(lambda: eng_write(w))
                got = (status, _engine_state(w, name) != before)
            o = oracle_world(name, text, people, people[:2], people[:2], setting, {doc: entries})
            ora_pre(o)
            if diverged:
                o.step(rs.Diverged(name, "rules"))
            before = _oracle_state(o)
            ans = ora_write(o)
            want = (ans.status, _oracle_state(o) != before)
            seen[diverged] = (got, want)
            if ans.status == rs.UNDETERMINED:
                open_ += 1
                continue
            if not diverged and got[0] == want[0] == "refused":
                skipped.append((label, "refused with the rules as released, on both sides"))
                break
            if got != want:
                diffs.append({"step": 0, "write": label, "diverged": diverged, "engine_status": got[0], "expected_status": want[0],
                              "what": f"{label}{' while the rules differ' if diverged else ' (control)'}: engine {got[0]}, changed {got[1]}; "
                                      f"expected {want[0]}, changed {want[1]}"})
        if len(seen) == 2:
            made.append(label)
    return diffs, open_, made, skipped


# ── the step ───────────────────────────────────────────────────────────────────────────────────────────


def load_oracle() -> None:
    """SystemExit(ORACLE_MISSING) when the expected answers (`evalkit.oracle.releases`, `evalkit.oracle.release_steps`) are not on the tree."""
    import importlib

    try:
        for module in ("releases", "release_steps"):
            importlib.import_module(f"{__package__}.oracle.{module}")
    except ImportError as e:
        raise SystemExit(ORACLE_MISSING) from e


def postgres_repositories(pool: int | None = None):
    """A function that gives a new, empty PostgreSQL repository (DATABASE_URL, a namespace of its own; `pool`: connections for reads)."""
    import os
    import secrets
    import tempfile

    from docflow.stores.postgres_repository import PostgresRepository

    files = Path(tempfile.mkdtemp(prefix="release_attempts_")) / "files"
    return lambda: PostgresRepository(os.environ["DATABASE_URL"], files, namespace="ra" + secrets.token_hex(4), pool_size=pool)


@dataclass
class Attempts:
    """The install hook of a `Run` (called with the live world in every situation) that makes the release attempts of each situation.
    `repo` "postgres": every scenario, outside event and grant plays on a world saved to and opened from PostgreSQL (DATABASE_URL), read through
    a pool of `pool` connections when it is given; "memory": as the module docstring says (STORES)."""
    workflow: str
    kinds: tuple = KINDS
    repo: str = "memory"
    pool: int | None = None
    situations: int = 0
    scenarios: int = 0
    steps: int = 0
    disagreements: int = 0
    undetermined: int = 0
    differing_situations: int = 0
    errors: int = 0
    first: list = field(default_factory=list)
    first_undetermined: list = field(default_factory=list)
    by_kind: dict = field(default_factory=dict)
    not_made: dict = field(default_factory=dict)
    writes: dict = field(default_factory=dict)  # writes_while_diverged: each write made, and in how many situations

    def __post_init__(self) -> None:
        if self.repo not in ("memory", "postgres") or (self.pool is not None and self.repo != "postgres"):
            raise ValueError("repo is memory or postgres; a pool needs postgres")
        self.text = (ROOT / "workflows" / f"{self.workflow}.yml").read_text(encoding="utf-8")
        load_oracle()
        self.repository = postgres_repositories(self.pool) if self.repo == "postgres" else None
        self._prev_world = None
        self._prev_entries = None
        self.ttl = PENDING_LIFETIME.total_seconds()  # Q1: the time an attempt waits is the documented lifetime, not read from the engine

    def _kind(self, kind: str) -> dict:
        return self.by_kind.setdefault(kind, {"scenarios": 0, "steps": 0, "disagreements": 0, "undetermined": 0, "differing_scenarios": 0, "errors": 0})

    def _differ(self, kind: str, diffs: list[dict]) -> None:
        k = self._kind(kind)
        self.disagreements += len(diffs)
        k["disagreements"] += len(diffs)
        k["differing_scenarios"] += 1
        if len(self.first) < 5:
            self.first.append({"kind": kind, **diffs[0]})

    def _error(self, kind: str, e: Exception) -> None:
        self.errors += 1
        self._kind(kind)["errors"] += 1
        if len(self.first) < 5:
            self.first.append({"kind": kind, "error": f"{type(e).__name__}: {e}"[:200]})

    def _single(self, kind: str, count: int, attempt) -> bool:
        """An attempt made by the step itself (STEP_KINDS): `count` attempts, `attempt()` gives (differences, attempts left undetermined), and,
        when `count` is None, the number of attempts as a third value. True when it differs or raises."""
        k = self._kind(kind)
        self.scenarios += 1
        k["scenarios"] += 1
        try:
            got = attempt()
        except Exception as e:  # noqa: BLE001 - an engine that raises is recorded as an error of the run, never as an agreement
            self._error(kind, e)
            return True
        diffs, open_ = got[0], got[1]
        count = got[2] if count is None else count
        self.steps += count - open_
        k["steps"] += count - open_
        self.undetermined += open_
        k["undetermined"] += open_
        if diffs:
            self._differ(kind, diffs)
        return bool(diffs)

    def situation(self, live: World) -> None:
        name = self.workflow
        entries = {d.id: tuple(d.timeline.entries) for d in live.documents.values() if d.workflow == name}
        before = self._prev_entries if live is self._prev_world else None  # the same live world: the next situation of the same path
        self._prev_world, self._prev_entries = live, entries
        self.situations += 1
        people = list(live.users)
        setting = setting_of(live, name)
        made, skipped = scenarios(name, self.text, people, entries, before, self.ttl, self.kinds)
        for s in skipped:
            self.not_made.setdefault(s.kind, {}).setdefault(s.why, 0)
            self.not_made[s.kind][s.why] += 1
        rights = people[:2]
        differs = False
        for sc in made:
            k = self._kind(sc.kind)
            self.scenarios += 1
            k["scenarios"] += 1
            texts = {sha256_text(t): t for t in [self.text, *(op.text for op in sc.ops if op.text)]}
            try:
                got = play_engine(sc, live, name, self.text, rights, rights, self.repository)
            except Exception as e:  # noqa: BLE001 - an engine that raises is recorded as an error of the run, never as an agreement
                self._error(sc.kind, e)
                differs = True
                continue
            want = play_oracle(sc, name, self.text, people, rights, rights, setting)
            diffs, open_ = compare(got, want, texts)
            self.steps += len(want) - open_
            k["steps"] += len(want) - open_
            if open_:
                self.undetermined += open_
                k["undetermined"] += open_
                if len(self.first_undetermined) < 5:
                    self.first_undetermined.append({"kind": sc.kind, "expected": want})
            if diffs:
                differs = True
                self._differ(sc.kind, diffs)
        if "event_at_person_action" in self.kinds and len(people) >= 2:
            n = event_attempt_count(live, name)
            if n:
                differs |= self._single("event_at_person_action", n, lambda: event_attempts(live, name, self.text, people, setting, self.repository))
            else:
                self.not_made.setdefault("event_at_person_action", {}).setdefault("the documents' state has no action a person takes", 0)
                self.not_made["event_at_person_action"]["the documents' state has no action a person takes"] += 1
        if "rights_refusals" in self.kinds and len(people) >= 2:
            differs |= self._single("rights_refusals", len(RIGHTS_GRANTS), lambda: rights_attempts(live, name, self.text, people, setting, self.repository))
        if "grants_that_cover" in self.kinds and len(people) >= 2:
            differs |= self._single("grants_that_cover", len(COVERING_GRANTS), lambda: grant_cover_attempts(live, name, self.text, people, setting, self.repository))
        if "writes_while_diverged" in self.kinds and len(people) >= 2 and any(d.workflow == name for d in live.documents.values()):
            differs |= self._single("writes_while_diverged", None, lambda: self._writes(live, name, people, setting))
        self.differing_situations += differs

    def _writes(self, live: World, name: str, people: list[str], setting: Setting) -> tuple:
        """`write_attempts`, with the writes made and not made counted (`writes`, `not_made`); each write made is two comparisons."""
        diffs, open_, made, skipped = write_attempts(live, name, self.text, people, setting, self.repository)
        for label in made:
            self.writes[label] = self.writes.get(label, 0) + 1
        for label, why in skipped:
            key = f"writes_while_diverged: {label}"
            self.not_made.setdefault(key, {}).setdefault(why, 0)
            self.not_made[key][why] += 1
        return diffs, open_, 2 * len(made)

    def store_of_kind(self) -> dict:
        """Where each kind made played: on PostgreSQL (every kind, with `repo` "postgres"), or on an in-memory repository or world."""
        if self.repo == "postgres":
            where = "postgresql" + (f" (pool {self.pool})" if self.pool else "")
            return {k: where for k in self.kinds}
        stored = (*REPOSITORY_KINDS, "first_release", "writes_while_diverged")
        return {k: "in-memory repository" if k in stored else "in-memory world" for k in self.kinds}

    def summary(self) -> dict:
        return {"workflow": self.workflow, "store": self.repo + (f" (pool {self.pool})" if self.pool else ""), "store_of_kind": self.store_of_kind(),
                "situations": self.situations,
                "scenarios": self.scenarios, "steps": self.steps, "disagreements": self.disagreements, "undetermined": self.undetermined,
                "differing_situations": self.differing_situations, "errors": self.errors, "by_kind": self.by_kind, "not_made": self.not_made,
                "first": self.first, "first_undetermined": self.first_undetermined, "writes": self.writes, "settings": {q: v[0] for q, v in SETTINGS.items()}}


def check(workflow: str, kinds=KINDS, repo: str = "memory", pool: int | None = None) -> dict:
    """The attempts of every situation of the workflow's grid; with `repo` "postgres" the grid's worlds also write through to PostgreSQL."""
    a = Attempts(workflow, kinds=tuple(kinds), repo=repo, pool=pool)
    Run(workflow, http=False, repo=repo, pool=pool, install=a.situation).run()
    return a.summary()


def main(argv: list[str]) -> None:
    args = list(argv)
    opts = {"--json": None, "--kinds": None, "--repo": "memory", "--pool": None}
    for flag in opts:
        if flag in args:
            i = args.index(flag)
            if i + 1 >= len(args):
                raise SystemExit(f"{flag} needs a value")
            opts[flag] = args[i + 1]
            del args[i:i + 2]
    out = opts["--json"]
    kinds = KINDS
    if opts["--kinds"]:
        kinds = tuple(opts["--kinds"].split(","))
        unknown = sorted(set(kinds) - set(KINDS))
        if unknown:
            raise SystemExit(f"not attempt kinds: {unknown}")
    repo, pool = opts["--repo"], int(opts["--pool"]) if opts["--pool"] else None
    if repo not in ("memory", "postgres") or (pool is not None and repo != "postgres"):
        raise SystemExit("--repo is memory or postgres; --pool needs --repo postgres")
    if repo == "postgres" and not __import__("os").environ.get("DATABASE_URL"):
        raise SystemExit("--repo postgres needs DATABASE_URL")
    brief = "--brief" in args
    args = [a for a in args if not a.startswith("--")]
    load_oracle()
    results = [check(wf, kinds, repo, pool) for wf in (args or WORKFLOWS)]
    for r in results:
        print(f"{r['workflow']} [{r['store']}]: {r['situations']} situations, {r['scenarios']} scenarios, {r['steps']} steps compared, {r['disagreements']} disagreements "
              f"in {r['differing_situations']} situations, {r['undetermined']} steps undetermined, {r['errors']} errors"
              + ("" if not r["first"] or brief else f", first: {r['first'][0]}"))
    print(f"all: {sum(r['steps'] for r in results)} steps, {sum(r['disagreements'] for r in results)} disagreements, "
          f"{sum(r['differing_situations'] for r in results)} situations with a difference, {sum(r['undetermined'] for r in results)} undetermined, "
          f"{sum(r['errors'] for r in results)} errors")
    if out:
        Path(out).write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
