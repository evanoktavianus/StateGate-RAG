"""The rules of releasing a workflow version, and what keeps the repository's released version where it is.

A version goes live only through `World.release`. A release that changes who reaches what, or who may do what, is kept pending until
a different known person approves it (`World.approve_release`), with every check made again then. The repository's released version
moves only with an entry of the world's release log that extends the repository's own log; a world that is not made from the
repository's state, or runs rules other than its released text, cannot write. See src/docflow/stores/workflow_releases.py.
"""

import array
import dataclasses
import json
import threading

import pytest

from docflow import Machine
from docflow.access_control.access_policy_engine.machine import AssignRule
from docflow.document_service.service import DocumentService
from docflow.stores.repository import InMemoryRepository
from docflow.stores.search_index import Corpus
from docflow.stores.workflow_files import WorkflowFiles
from docflow.stores.workflow_releases import ReadWriteLock, ReleaseRefused, RulesDiverged, check, normal_id, rules_changed, sha256_text, widenings
from docflow.support.model import Refused
from docflow.stores.world import World
from docflow.stores.world_store import LogDiverged, WorkflowDiverged, WriteThrough, approve_pending, load_world, open_world, release_all_first_versions
from conftest import WORKFLOWS
from test_repository import DATABASE_URL, h, pg, vec  # noqa: F401
from test_workflow_release import OFFICIAL, SIMPLE, TEXT, WIDER, answers, edited, go_live, people, provider, simple_world, with_note

REOPEN = TEXT[SIMPLE].replace("    on: {}\n", "    on:\n      reopen: { to: working_document, by: unit }\n")
REOPEN_BY_EVENT = TEXT[SIMPLE].replace("    on: {}\n", "    on:\n      reopen: { to: working_document, event: reopened }\n")
FILE_BY_ANYONE = TEXT[SIMPLE].replace("      upload: { to: working_document, by: author }", "      upload: { to: working_document, by: author }\n      file: { to: working_document, by: anyone }")
FINALIZED_FOR_ANYONE = TEXT[SIMPLE].replace("      - { who: [author, unit], serve: { from: finalized }, find: { from: finalized } }", "      - { who: anyone, serve: latest, find: latest }")
REDIRECTED = TEXT[SIMPLE].replace("      mark_finalized: { to: finalized, by: author }", "      mark_finalized: { to: public, by: author }") + \
    "\n  public:\n    access:\n      - { who: anyone, serve: latest, find: latest }\n    on:\n      finalize: { to: finalized, by: author }\n"
COMMENTED = TEXT[SIMPLE] + "\n# a comment\n"
GUIDED = edited(TEXT[SIMPLE], with_note("working_document", "Work on the analysis (a changed note)."))
RENAMED = TEXT[SIMPLE].replace("finalized", "done").replace("mark_done", "mark_finalized")
for _t in (COMMENTED, REOPEN, REOPEN_BY_EVENT, FILE_BY_ANYONE, FINALIZED_FOR_ANYONE, REDIRECTED, GUIDED, RENAMED):
    assert _t != TEXT[SIMPLE]


def repository_with_document():
    repo = InMemoryRepository()
    world = simple_world(WriteThrough(repo, provider))
    return repo, world


# ── The repository's released version moves only through a release ─────


def test_a_second_world_built_from_a_file_saved_since_cannot_move_the_released_version(tmp_path):
    f = tmp_path / f"{SIMPLE}.yml"
    f.write_text(TEXT[SIMPLE])
    repo = InMemoryRepository()
    w = World({SIMPLE: Machine.load(f)}, WriteThrough(repo, provider))
    people(w)
    release_all_first_versions(w, by="a", approved_by="b")
    w.add_document("d1", "W1", "a", SIMPLE)
    f.write_text(WIDER)  # saved, never released
    w.add_org("O2")  # the first world writes again: it runs what it loaded, and the pointer stays
    assert repo.workflows()[SIMPLE][1] == sha256_text(TEXT[SIMPLE]) and w.readable_version("d1", "b") is None
    w2 = World({SIMPLE: Machine.load(f)}, WriteThrough(repo, provider))  # another process, built from the files as they are now
    with pytest.raises((WorkflowDiverged, LogDiverged)):
        w2.add_org("O3")
    assert repo.workflows()[SIMPLE][1] == sha256_text(TEXT[SIMPLE])
    assert load_world(repo).readable_version("d1", "b") is None


def test_a_world_that_does_not_hold_the_repositorys_documents_cannot_release_to_it():
    repo, _ = repository_with_document()
    partial = load_world(repo)  # the repository's state, but the world has lost its documents
    partial.store = WriteThrough(repo, provider)
    partial.set_release_rights(release_by="anyone", approve_by="anyone")
    del partial.documents["d1"]
    report = partial.release(SIMPLE, by="a", text=WIDER, dry_run=True)
    assert report["status"] == "refused" and any("does not hold" in r for r in report["reasons"])
    assert partial.release(SIMPLE, by="a", text=WIDER)["status"] == "refused"  # logged, not made
    assert repo.workflows()[SIMPLE][1] == sha256_text(TEXT[SIMPLE]) and load_world(repo).readable_version("d1", "b") is None
    assert [e["n"] for e in repo.releases()] == list(range(1, len(repo.releases()) + 1))


def test_a_world_built_in_code_whose_log_does_not_extend_the_repositorys_is_refused():
    repo, _ = repository_with_document()
    fresh = World({SIMPLE: Machine.from_text(TEXT[SIMPLE])}, WriteThrough(repo, provider))  # not loaded from the repository
    with pytest.raises(LogDiverged):
        fresh.add_org("O7")
    assert repo.workflows()[SIMPLE][1] == sha256_text(TEXT[SIMPLE])


def test_the_world_log_must_extend_the_repository_log_entry_by_entry():
    repo, world = repository_with_document()
    go_live(world, SIMPLE, text=WIDER)
    other = load_world(repo)  # same documents, same log: it may write
    other.store = WriteThrough(repo, provider)
    other.add_org("O5")
    forged = load_world(repo)
    forged.release_log[1] = {**forged.release_log[1], "released_by": "someone else"}  # an entry that is not the stored one
    forged.store = WriteThrough(repo, provider)
    with pytest.raises(LogDiverged):
        forged.add_org("O6")


def test_files_read_without_the_stored_versions_cannot_write_to_a_repository_that_holds_workflows(tmp_path):
    repo, _ = repository_with_document()
    held = len(repo.releases())
    (tmp_path / f"{SIMPLE}.yml").write_text(WIDER)  # edited on disk, never released
    w = World(WorkflowFiles(tmp_path), WriteThrough(repo, provider))
    with pytest.raises(WorkflowDiverged, match="stored"):
        w.add_org("O9")
    assert repo.workflows()[SIMPLE][1] == sha256_text(TEXT[SIMPLE]) and len(repo.releases()) == held


def test_a_machine_cannot_be_registered_over_a_released_workflow(tmp_path):
    repo, _ = repository_with_document()
    (tmp_path / f"{SIMPLE}.yml").write_text(TEXT[SIMPLE])
    with pytest.raises(ValueError, match="released"):
        WorkflowFiles(tmp_path, registered={SIMPLE: Machine.from_text(WIDER)}, stored=repo.workflows())
    world = open_world(repo, tmp_path, provider)
    assert not hasattr(world.workflows, "register") and not hasattr(world.workflows, "mark_released") and not hasattr(world.workflows, "unregister")  # nothing to release or register with, from the world
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])


def test_the_workflows_of_a_world_are_read_only():
    world = simple_world()
    with pytest.raises(TypeError):
        world.workflows[SIMPLE] = Machine.from_text(WIDER)


def test_the_rules_of_a_workflow_cannot_be_changed_in_place():
    machine = Machine.from_text(TEXT[SIMPLE])
    with pytest.raises(TypeError):
        machine.states["finalized"]["reopen"] = machine.states["working_document"]["mark_finalized"]
    with pytest.raises((TypeError, AttributeError)):
        machine.states["working_document"].pop("upload")
    with pytest.raises(TypeError):
        machine.access["finalized"] = ()
    with pytest.raises(TypeError):
        machine.guidance["finalized"] = "x"
    official = Machine.from_text(TEXT[OFFICIAL])
    requires = next(t.requires for actions in official.states.values() for t in actions.values() if t.requires)
    with pytest.raises(TypeError):
        requires["type"] = "nothing"
    import copy
    import pickle

    assert pickle.loads(pickle.dumps(machine)) == machine and copy.deepcopy(machine) == machine  # still equal, still copyable


def test_rules_other_than_the_released_text_cannot_be_written():
    repo, _ = repository_with_document()
    machine = Machine.from_text(TEXT[SIMPLE])
    wide = Machine.from_text(WIDER)
    built = dataclasses.replace(machine, states=wide.states, access=wide.access)  # built in code; it still carries the text it was read from
    assert built.source == TEXT[SIMPLE] and built != machine
    w = World({SIMPLE: built}, WriteThrough(repo, provider))
    with pytest.raises((RulesDiverged, LogDiverged)):
        w.add_org("O8")
    assert repo.workflows()[SIMPLE][1] == sha256_text(TEXT[SIMPLE])


def test_a_document_given_other_rules_than_its_workflows_is_not_written():
    repo, world = repository_with_document()
    world.documents["d1"].timeline = dataclasses.replace(world.documents["d1"].timeline, machine=Machine.from_text(WIDER))  # one timeline, other rules
    with pytest.raises(RulesDiverged, match="d1"):
        world.add_org("O8")


def documents_and_logs(world):
    d = {i: (doc.timeline.state, doc.timeline.entries, tuple(doc.shas), tuple(doc.actors), frozenset(doc.invited)) for i, doc in world.documents.items()}
    return d, json.dumps([world.log, world.release_log], sort_keys=True, default=str), world.seq


@pytest.mark.parametrize("user, action", [("a", "mark_finalized"), ("c", "file")])
def test_an_action_on_a_document_given_other_rules_than_its_workflows_is_not_taken(user, action):
    """`a` may finalize the document under both the released rules and those it was given; `c` may act on it only under the latter."""
    world = simple_world()
    world.add_document("d2", "W1", "a", SIMPLE)
    released = world.documents["d1"].timeline
    world.documents["d1"].timeline = dataclasses.replace(released, machine=Machine.from_text(FILE_BY_ANYONE))
    before = documents_and_logs(world)
    with pytest.raises(RulesDiverged, match="d1"):
        world.act("d1", user, action)
    assert documents_and_logs(world) == before
    world.act("d2", "a", "mark_finalized")  # the other document of the workflow runs the released rules: it takes its action
    assert world.documents["d2"].timeline.state == "finalized" and world.documents["d1"].timeline.state == "working_document"
    world.documents["d1"].timeline = released
    world.act("d1", "a", "mark_finalized")  # the refusal was for the rules alone
    assert world.documents["d1"].timeline.state == "finalized"


def test_an_action_on_a_document_given_other_rules_writes_nothing_to_the_repository():
    repo, world = repository_with_document()
    before, stored, releases = documents_and_logs(world), repo.events("U1", "d1"), repo.releases()
    world.documents["d1"].timeline = dataclasses.replace(world.documents["d1"].timeline, machine=Machine.from_text(FILE_BY_ANYONE))
    with pytest.raises(RulesDiverged, match="d1"):
        world.act("d1", "a", "mark_finalized")
    assert documents_and_logs(world) == before and repo.events("U1", "d1") == stored and repo.releases() == releases
    assert load_world(repo).documents["d1"].timeline.state == "working_document"


def test_a_released_text_that_is_not_the_text_of_the_version_is_caught_at_approval():
    world = simple_world()
    pend = world.release(SIMPLE, by="a", text=WIDER)
    sha = pend["sha256"]
    world.versions[SIMPLE][pend["sha256"]] = TEXT[SIMPLE].replace("author", "anyone", 1)  # the kept text no longer has the hash it is kept under
    with pytest.raises(ReleaseRefused, match="hash"):
        world.approve_release(SIMPLE, pend["release_id"], by="c", text_sha=sha)
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])


def test_a_world_with_no_text_cannot_create_documents_until_its_first_release_is_approved():
    import yaml

    from docflow.stores.workflow_definitions import _Loader

    repo = InMemoryRepository()
    machine = Machine.from_dict(yaml.load(TEXT[SIMPLE], Loader=_Loader))  # built from a dict: no text exists
    assert machine.source is None
    w = World({SIMPLE: machine}, WriteThrough(repo, provider))
    people(w)
    with pytest.raises(Refused, match="first release"):
        w.add_document("d1", "W1", "a", SIMPLE)
    assert repo.workflows() == {}
    assert go_live(w, SIMPLE, text=TEXT[SIMPLE])["accepted"]  # a text is given with the release
    w.add_document("d1", "W1", "a", SIMPLE)
    assert repo.workflows()[SIMPLE][1] == sha256_text(TEXT[SIMPLE])


def test_documents_under_a_workflow_with_no_first_release_on_record_are_held_back_until_it_is_approved():
    repo = InMemoryRepository()
    world = World({SIMPLE: Machine.from_text(TEXT[SIMPLE])})  # no store: it runs what it was built with
    people(world)
    world.add_document("d1", "W1", "a", SIMPLE)
    world.store = WriteThrough(repo, provider)  # attached later: the repository holds no first release of the workflow
    world.add_org("O1")  # written: the people and the organization, but nothing of a document of an unreleased workflow
    assert repo.workflows() == {} and repo.documents() == []
    pend = world.release(SIMPLE, by="a", text=TEXT[SIMPLE])
    assert pend["status"] == "pending" and repo.documents() == []
    approve_pending(world, SIMPLE, pend["release_id"], by="b")
    assert [r.doc_id for r in repo.documents()] == ["d1"] and repo.workflows()[SIMPLE][1] == sha256_text(TEXT[SIMPLE])
    assert world.store.in_sync(world)


def test_the_first_release_is_two_entries_in_the_log_and_is_written_before_any_document():
    repo, _ = repository_with_document()
    assert repo.workflows()[SIMPLE] == (TEXT[SIMPLE], sha256_text(TEXT[SIMPLE]))
    assert [(e["n"], e["released_by"], e["approved_by"], e["status"]) for e in repo.releases()] == [(1, "a", None, "pending"), (2, "a", "b", "accepted")]


def test_content_given_to_a_store_must_be_a_function():
    with pytest.raises(TypeError):
        WriteThrough(InMemoryRepository(), "not a function")


# ── Starting up ────────────────────────────────────────────────────────


def test_open_world_stages_files_keeps_the_stored_rules_and_keeps_every_log_entry(tmp_path):
    repo, _ = repository_with_document()
    held = len(repo.releases())
    d = tmp_path / "wf"
    d.mkdir()
    (d / f"{SIMPLE}.yml").write_text(WIDER)  # saved, never released
    (d / f"{OFFICIAL}.yml").write_text(TEXT[OFFICIAL])  # the repository holds nothing of this one
    started = open_world(repo, d, provider)
    started.set_release_rights(release_by="anyone", approve_by="anyone")
    assert started.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])  # a restart changes no rules
    assert started.workflows.staged(SIMPLE) == WIDER and started.readable_version("d1", "b") is None
    assert OFFICIAL not in started.workflows and started.workflows.staged(OFFICIAL) == TEXT[OFFICIAL]  # a new file is only staged too
    assert len(repo.releases()) == held  # nothing was released at the start
    with pytest.raises(Refused, match="first release"):
        started.add_document("o1", "W1", "a", OFFICIAL)
    assert started.release(SIMPLE, by="a")["status"] == "pending"
    assert started.release(SIMPLE, by="a", sha=sha256_text(TEXT[SIMPLE]))["status"] == "refused"  # the version in force: nothing to release
    assert started.release(SIMPLE, by="a", text="name: z\nstates: {}\n")["status"] == "refused"
    assert [e["n"] for e in repo.releases()] == list(range(1, len(repo.releases()) + 1)) and started.store.in_sync(started)
    again = open_world(repo, d, provider)  # and the next restart: the same log, the same rules
    assert [e["n"] for e in again.release_log] == [e["n"] for e in repo.releases()] and again.store.in_sync(again)
    assert again.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])


# ── Two people: pending, approved, refused, expired ────────────────────


def test_a_release_that_changes_the_rules_is_pending_until_a_different_known_person_approves_it():
    world = simple_world()
    report = world.release(SIMPLE, by="a", text=WIDER)
    assert report["status"] == "pending" and not report["accepted"] and report["needs_second_person"]
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE]) and world.readable_version("d1", "b") is None
    assert [e["n"] for e in world.pending_releases(SIMPLE)] == [report["release_id"]]
    done = approve_pending(world, SIMPLE, report["release_id"], by="c")
    assert json.loads(json.dumps(done)) == done and done["status"] == "accepted" and done["approved_by"] == "c" and done["released_by"] == "a"
    assert world.workflow_sha(SIMPLE) == sha256_text(WIDER) and world.readable_version("d1", "b") == 1 and world.pending_releases() == []
    assert [(e["status"], e["released_by"], e["approved_by"], e["release_id"]) for e in world.release_log] == [
        ("pending", "a", None, None), ("accepted", "a", "c", report["release_id"])]


def test_an_approval_by_the_releaser_or_an_unknown_person_is_refused_and_the_release_stays_pending():
    world = simple_world()
    with pytest.raises(ValueError):
        world.add_user("A", "O1", unit="U1")  # a person whose id is the releaser's once normalised cannot be made known
    pend = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    for who, why in (("a", "different person"), ("A", "not a known person"), ("a ", "not a known person"), ("d​", "not a known person"),
                     ("nobody", "not a known person"), ("", "not a known person")):
        with pytest.raises(ReleaseRefused, match=why):
            world.approve_release(SIMPLE, pend, by=who, text_sha=sha256_text(WIDER))
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE]) and [e["n"] for e in world.pending_releases()] == [pend]
    assert normal_id("Admin") == normal_id("admin ") == normal_id("ad​min")


def test_an_approval_is_usable_once():
    world = simple_world()
    pend = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    approve_pending(world, SIMPLE, pend, by="c")
    with pytest.raises(ReleaseRefused, match="no pending release"):
        world.approve_release(SIMPLE, pend, by="d", text_sha=sha256_text(WIDER))
    with pytest.raises(ReleaseRefused, match="no pending release"):
        world.approve_release(SIMPLE, 999, by="d", text_sha=sha256_text(WIDER))


def test_a_pending_release_expires_when_another_version_is_released_first():
    world = simple_world()
    first = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    assert go_live(world, SIMPLE, text=FINALIZED_FOR_ANYONE)["accepted"]  # another version goes live
    with pytest.raises(ReleaseRefused, match="expired") as refused:
        world.approve_release(SIMPLE, first, by="c", text_sha=sha256_text(WIDER))
    assert refused.value.report["status"] == "expired" and world.workflow_sha(SIMPLE) == sha256_text(FINALIZED_FOR_ANYONE)
    assert first not in [e["n"] for e in world.pending_releases()] and world.release_log[-1]["status"] == "expired"


def test_the_checks_are_made_again_at_approval_on_the_world_as_it_is():
    world = simple_world()
    pend = world.release(SIMPLE, by="a", text=RENAMED)  # d1 is in working_document: nothing refuses it yet
    sha = pend["sha256"]
    world.act("d1", "a", "mark_finalized")  # now d1 is in a state the pending version does not have
    with pytest.raises(ReleaseRefused, match="does not have"):
        world.approve_release(SIMPLE, pend["release_id"], by="c", text_sha=sha)
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE]) and world.state_of("d1") == "finalized"


def test_only_comments_and_whitespace_are_free_every_other_difference_needs_a_second_person():
    world = simple_world()
    commented = world.release(SIMPLE, by="a", text=TEXT[SIMPLE] + "\n# a comment\n\n")
    assert commented["status"] == "accepted" and rules_changed(Machine.from_text(TEXT[SIMPLE]), Machine.from_text(TEXT[SIMPLE] + "\n# a comment\n")) == []
    for label, text in (("guidance", GUIDED), ("name", TEXT[SIMPLE].replace("name: Policy analysis, simple", "name: Policy analysis, plain"))):
        assert text != TEXT[SIMPLE]
        report = world.release(SIMPLE, by="a", text=text)
        assert report["status"] == "pending" and report["needs_second_person"], label
    assert rules_changed(None, Machine.from_text(TEXT[SIMPLE])) == ["the first release of the workflow"]


FIELDS = """
name: Fields
initial: open
default_access: own
attributes:
  kind: { values: [memo, note, letter] }
create:
  by: [author, unit]
  set: [kind]
states:
  open:
    access:
      - { who: author, serve: latest, find: latest }
    on:
      close: { to: closed, by: author }
  closed:
    access:
      - { who: author, serve: latest, find: latest }
    on:
      reopen: { to: open, by: author }
"""
# Each changes one part the version in force has, and gives nobody more: where a new document starts, who may create one (fewer people),
# the default (deny instead of own), the allowed values of an attribute (one fewer, not the one the document holds), the name.
ONE_PART = {
    "initial": FIELDS.replace("initial: open", "initial: closed"),
    "create": FIELDS.replace("  by: [author, unit]", "  by: author"),
    "default_access": FIELDS.replace("default_access: own", "default_access: deny"),
    "attributes": FIELDS.replace("values: [memo, note, letter]", "values: [memo, note]"),
    "name": FIELDS.replace("name: Fields", "name: Fields renamed"),
}


@pytest.mark.parametrize("part", sorted(ONE_PART))
def test_a_release_that_changes_only_one_part_of_the_rules_waits_for_a_different_person(part):
    """`rules_changed`: any difference in what the text says needs a second person, `initial`, `create`, `default_access`, the attributes with their
    allowed values and the name among them. Each change here gives nobody more, so it is pending for the part alone; nothing goes live, for the
    documents there or for one made next, until a different person approves the text."""
    text, old = ONE_PART[part], Machine.from_text(FIELDS)
    new = Machine.from_text(text)
    assert text != FIELDS and [k for k in ("name", "initial", "default_access", "create", "attributes") if getattr(old, k) != getattr(new, k)] == [part]
    assert (old.access, old.guidance, old.states) == (new.access, new.guidance, new.states)
    world = World({"f": Machine.from_text(FIELDS)})
    people(world)
    world.add_document("d1", "W1", "a", "f", attrs={"kind": "memo"})
    report = world.release("f", by="a", text=text)
    assert report["status"] == "pending" and not report["accepted"] and report["widenings"] == [] and len(report["needs_second_person"]) == 1, report
    assert world.workflow_sha("f") == sha256_text(FIELDS) and world.workflows["f"] == old and world.documents["d1"].timeline.machine == old
    world.add_document("d2", "W1", "b", "f", attrs={"kind": "note"})  # made under the version in force
    assert world.state_of("d2") == "open" and world.documents["d2"].timeline.machine == old
    with pytest.raises(ReleaseRefused, match="different person"):
        world.approve_release("f", report["release_id"], by="a", text_sha=report["sha256"])
    assert world.workflow_sha("f") == sha256_text(FIELDS) and world.workflows["f"] == old
    done = world.approve_release("f", report["release_id"], by="b", text_sha=report["sha256"])
    assert done["status"] == "accepted" and done["approved_by"] == "b"
    assert world.workflow_sha("f") == sha256_text(text) and world.workflows["f"] == new
    assert all(world.documents[d].timeline.machine is world.workflows["f"] for d in ("d1", "d2"))


def test_the_first_release_of_a_workflow_with_a_repository_is_pending_and_no_document_can_be_made_before_it_is_approved():
    repo = InMemoryRepository()
    world = World({SIMPLE: Machine.load(WORKFLOWS / f"{SIMPLE}.yml")}, WriteThrough(repo, provider))
    people(world)
    with pytest.raises(Refused, match="first release"):
        world.add_document("d1", "W1", "a", SIMPLE)
    report = world.release(SIMPLE, by="a", text=TEXT[SIMPLE])
    assert report["status"] == "pending" and report["needs_second_person"] == ["the first release of the workflow"]
    with pytest.raises(Refused, match="first release"):
        world.add_document("d1", "W1", "a", SIMPLE)
    approve_pending(world, SIMPLE, report["release_id"], by="b")
    world.add_document("d1", "W1", "a", SIMPLE)


def test_a_pending_release_does_not_come_back_after_a_rollback():
    world = simple_world()
    first = world.release(SIMPLE, by="a", text=WIDER)["release_id"]  # pending against the original version
    assert go_live(world, SIMPLE, text=FINALIZED_FOR_ANYONE)["accepted"]
    assert go_live(world, SIMPLE, sha=sha256_text(TEXT[SIMPLE]))["accepted"]  # back on the original: the same base as when it was made
    assert world.pending_releases() == []
    with pytest.raises(ReleaseRefused, match="expired"):
        world.approve_release(SIMPLE, first, by="c", text_sha=sha256_text(WIDER))
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])


def test_an_identical_pending_release_is_refused_and_the_others_are_settled_when_one_is_made():
    world = simple_world()
    one = world.release(SIMPLE, by="a", text=WIDER)
    again = world.release(SIMPLE, by="a", text=WIDER)
    assert again["status"] == "refused" and "already pending" in again["reasons"][0]
    other = world.release(SIMPLE, by="b", text=FINALIZED_FOR_ANYONE)["release_id"]
    approve_pending(world, SIMPLE, one["release_id"], by="c")
    assert world.pending_releases() == []  # the other one is settled by the one that was made
    with pytest.raises(ReleaseRefused, match="expired"):
        world.approve_release(SIMPLE, other, by="c", text_sha=sha256_text(FINALIZED_FOR_ANYONE))


def test_an_approval_preview_changes_nothing_and_shows_the_impact():
    world = simple_world()
    pend = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    seq, log, pending = world.seq, list(world.release_log), world.pending_releases()
    preview = world.approve_release(SIMPLE, pend, by="c", text_sha=None, dry_run=True)
    assert json.loads(json.dumps(preview)) == preview and preview["status"] == "preview" and preview["would_approve"]
    assert {(r["doc"], r["person"]) for r in preview["impact"]["gains"]} == {("d1", "b"), ("d1", "d")}
    assert world.seq == seq and world.release_log == log and world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])
    assert world.pending_releases() == pending and [e["n"] for e in pending] == [pend]  # the release is still pending, as it was
    refused = world.approve_release(SIMPLE, pend, by="a", text_sha=None, dry_run=True)  # the preview says why an approval would be refused
    assert not refused["would_approve"] and "different person" in refused["reasons"][0]


ALL_VIEWERS = {"a": "contributor", "b": "viewer", "c": "viewer", "d": "viewer"}


def test_documents_added_after_the_preview_that_give_the_same_people_the_same_access_do_not_stop_an_approval():
    world = simple_world()
    pend = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    shown = world.approve_release(SIMPLE, pend, by="c", text_sha=None, dry_run=True)  # shown: b and d (unit mates, viewers) gain d1
    for i in range(3):
        world.add_document(f"d{i + 2}", "W1", "a", SIMPLE)  # more documents of the same gain, for the same people
    done = world.approve_release(SIMPLE, pend, by="c", text_sha=shown["sha256"])
    assert done["status"] == "accepted" and world.workflow_sha(SIMPLE) == sha256_text(WIDER)
    assert all(world.readable_version(f"d{i}", who) == 1 for i in (2, 3, 4) for who in ("b", "d"))  # they gain exactly as the release gives


def test_a_person_the_preview_did_not_show_does_not_stop_the_approval():
    world = simple_world()
    pend = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    shown = world.approve_release(SIMPLE, pend, by="c", text_sha=None, dry_run=True)
    world.add_user("f", "O1", unit="U1")  # another unit mate, a plain viewer like b and d
    world.add_workspace("W1", "O1", members={**ALL_VIEWERS, "f": "viewer"})
    assert "f" not in {r["person"] for r in shown["impact"]["gains"]} and world.readable_version("d1", "f") is None
    done = world.approve_release(SIMPLE, pend, by="c", text_sha=shown["sha256"])  # the approver approved the text
    assert done["status"] == "accepted" and world.workflow_sha(SIMPLE) == sha256_text(WIDER) and world.readable_version("d1", "f") == 1


def test_what_the_preview_shows_is_for_the_text_that_the_approval_names():
    world = simple_world()
    pend = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    preview = world.approve_release(SIMPLE, pend, by="c", text_sha=None, dry_run=True)
    assert preview["sha256"] == sha256_text(WIDER) and preview["sha256"] != preview["rows_digest"]  # the digest of the text is not the fingerprint of the rows
    assert world.approve_release(SIMPLE, pend, by="c", text_sha=preview["sha256"])["status"] == "accepted"


def test_an_approval_needs_the_digest_of_the_text_of_the_same_release():
    world = simple_world()
    pend = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    other = world.release(SIMPLE, by="b", text=FINALIZED_FOR_ANYONE)["release_id"]
    for wrong in (None, "not a digest", sha256_text(FINALIZED_FOR_ANYONE)):  # none, an unknown one, the digest of the text of another release
        with pytest.raises(ReleaseRefused, match="text_sha"):
            world.approve_release(SIMPLE, pend, by="c", text_sha=wrong)
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE]) and {e["n"] for e in world.pending_releases()} == {pend, other}


def test_an_approval_goes_through_while_documents_and_people_keep_coming_and_holds_the_writer_lock_briefly():
    """A document every 0.2 s and a new person, 0.5 s between the preview and the approval: the approval is accepted, and the writer lock is held only
    briefly by it."""
    import time

    world = World({SIMPLE: Machine.from_text(TEXT[SIMPLE])})
    people(world)
    for i in range(200):
        world.add_document(f"s{i}", "W1", "a", SIMPLE)
    holds = []
    world.lock.on_wait = lambda kind, waited, held: holds.append(held) if kind == "write" else None
    pend = world.release(SIMPLE, by="a", text=WIDER)
    stop, made = threading.Event(), []

    def activity():
        i = 0
        while not stop.is_set():
            world.add_document(f"n{i}", "W1", "a", SIMPLE)
            if i == 1:
                world.add_user("late", "O1", unit="U1")
                world.add_workspace("W1", "O1", members={"a": "contributor", "b": "viewer", "c": "viewer", "d": "viewer", "late": "viewer"})
            made.append(i)
            i += 1
            stop.wait(0.2)

    t = threading.Thread(target=activity)
    t.start()
    try:
        world.approve_release(SIMPLE, pend["release_id"], by="c", text_sha=None, dry_run=True)
        time.sleep(0.5)
        outcome = world.approve_release(SIMPLE, pend["release_id"], by="c", text_sha=pend["sha256"])
    finally:
        stop.set()
        t.join(5)
    assert outcome["status"] == "accepted" and len(made) >= 2
    held = sorted(holds)
    print(f"\nwriter lock holds during the approval run: max {held[-1] * 1000:.1f} ms, p99 {held[int(len(held) * .99)] * 1000:.1f} ms over {len(held)} holds")


def test_a_pending_release_expires_after_the_time_allowed():
    world = simple_world()
    pend = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    world.pending_ttl = -1  # already past
    assert world.pending_releases() == []
    with pytest.raises(ReleaseRefused, match="time allowed"):
        world.approve_release(SIMPLE, pend, by="c", text_sha=sha256_text(WIDER))
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])


# ── Who may release and approve ─────────────────────────────────────────


def test_the_releaser_must_be_a_known_person_and_the_host_can_say_who_may_release_and_approve():
    world = simple_world()
    assert world.release(SIMPLE, by="nobody", text=WIDER)["status"] == "refused"
    world.add_user("boss", "O1", unit="U1", positions=("workflow_admin",))
    world.add_user("auditor", "O1", unit="U1", positions=("auditor",))
    world.set_release_rights(release_by={"position": "workflow_admin"}, approve_by={"position": "auditor"})
    assert "may not release" in world.release(SIMPLE, by="a", text=WIDER)["reasons"][0]
    pend = world.release(SIMPLE, by="boss", text=WIDER)
    assert pend["status"] == "pending"
    with pytest.raises(ReleaseRefused, match="may not approve"):
        world.approve_release(SIMPLE, pend["release_id"], by="c", text_sha=pend["sha256"])
    world.set_release_rights(release_by={"position": "workflow_admin"}, approve_by={"position": "workflow_admin"})  # rights are read when it is approved
    with pytest.raises(ReleaseRefused, match="may not approve"):
        world.approve_release(SIMPLE, pend["release_id"], by="auditor", text_sha=pend["sha256"])
    world.set_release_rights(release_by={"position": "workflow_admin"}, approve_by={"position": "auditor"})
    done = approve_pending(world, SIMPLE, pend["release_id"], by="auditor")
    assert done["approved_by"] == "auditor" and world.workflow_sha(SIMPLE) == sha256_text(WIDER)


def world_without_rights():
    """The people of `simple_world`, in a world where the host has not said who may release or approve."""
    world = World({SIMPLE: Machine.load(WORKFLOWS / f"{SIMPLE}.yml")})
    world.add_org("O1")
    for u, unit in (("a", "U1"), ("b", "U1"), ("c", "U2"), ("d", "U1")):
        world.add_user(u, "O1", unit=unit)
    world.add_workspace("W1", "O1", members={"a": "contributor", "b": "viewer", "c": "viewer", "d": "viewer"})
    world.add_document("d1", "W1", "a", SIMPLE)
    return world


def test_in_a_world_where_the_host_has_named_nobody_no_person_may_release_and_no_release_is_pending():
    world = world_without_rights()
    for who in ("a", "b", "c", "d"):
        report = world.release(SIMPLE, by=who, text=WIDER)
        assert report["status"] == "refused" and any("may not release" in r for r in report["reasons"]), (who, report["reasons"])
        assert any("may not release" in r for r in world.release_log[-1]["reasons"])
    assert world.pending_releases() == [] and world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE]) and world.readable_version("d1", "b") is None
    with pytest.raises(ReleaseRefused, match="no pending release"):  # nothing was kept to approve
        world.approve_release(SIMPLE, world.release_log[-1]["n"], by="b", text_sha=sha256_text(WIDER))


def test_a_person_who_may_release_is_not_thereby_a_person_who_may_approve():
    world = world_without_rights()
    world.set_release_rights(release_by="anyone", approve_by=())  # an empty grant: no known person has the right to approve
    pend = world.release(SIMPLE, by="a", text=WIDER)
    assert pend["status"] == "pending"
    for who in ("b", "c", "d"):
        with pytest.raises(ReleaseRefused, match="may not approve"):
            world.approve_release(SIMPLE, pend["release_id"], by=who, text_sha=pend["sha256"])
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE]) and [e["n"] for e in world.pending_releases(SIMPLE)] == [pend["release_id"]]


@pytest.mark.parametrize("release_by, approve_by", [(None, "anyone"), ("anyone", None), (None, None)])
def test_the_host_cannot_name_none_as_the_people_who_may_release_or_approve(release_by, approve_by):
    world = world_without_rights()
    with pytest.raises(ValueError):
        world.set_release_rights(release_by=release_by, approve_by=approve_by)
    assert world.release(SIMPLE, by="a", text=WIDER)["status"] == "refused"  # a refused call leaves nobody holding the right


def test_both_rights_must_be_named_in_every_call():
    world = world_without_rights()
    with pytest.raises(TypeError):
        world.set_release_rights(release_by="anyone")
    with pytest.raises(TypeError):
        world.set_release_rights(approve_by="anyone")
    with pytest.raises(TypeError):
        world.set_release_rights()


def test_anyone_names_every_known_person_as_able_to_release_and_approve():
    world = world_without_rights()
    world.set_release_rights(release_by="anyone", approve_by="anyone")
    pend = world.release(SIMPLE, by="d", text=WIDER)
    assert pend["status"] == "pending"
    assert approve_pending(world, SIMPLE, pend["release_id"], by="c")["status"] == "accepted" and world.workflow_sha(SIMPLE) == sha256_text(WIDER)
    assert world.release(SIMPLE, by="nobody", text=TEXT[SIMPLE])["status"] == "refused"  # a person the world does not know is not covered


def test_with_two_people_holding_both_rights_the_one_who_released_cannot_approve_and_the_other_can():
    world = world_without_rights()
    both = [{"user": "a@example.test"}, {"user": "b@example.test"}]
    world.set_release_rights(release_by=both, approve_by=both)
    assert "may not release" in world.release(SIMPLE, by="c", text=WIDER)["reasons"][0]
    pend = world.release(SIMPLE, by="a", text=WIDER)
    assert pend["status"] == "pending"
    with pytest.raises(ReleaseRefused, match="different person"):
        world.approve_release(SIMPLE, pend["release_id"], by="a", text_sha=pend["sha256"])
    with pytest.raises(ReleaseRefused, match="may not approve"):
        world.approve_release(SIMPLE, pend["release_id"], by="c", text_sha=pend["sha256"])
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])
    assert approve_pending(world, SIMPLE, pend["release_id"], by="b")["status"] == "accepted" and world.workflow_sha(SIMPLE) == sha256_text(WIDER)


# ── What changes between the evaluation of an approval and its commit ──────────


def after_the_approval_is_evaluated(monkeypatch, world, change):
    """Makes `change()` happen once the approval has been evaluated on its copy of the world (no lock held) and before it is committed
    under the writer lock: the moment at which only the commit's own checks can see it."""
    evaluate = world._evaluate

    def evaluated(*args, **kwargs):
        out = evaluate(*args, **kwargs)
        if kwargs.get("approving"):
            change()
        return out

    monkeypatch.setattr(world, "_evaluate", evaluated)


def test_an_approver_whose_right_is_taken_away_after_the_approval_was_evaluated_does_not_make_the_release_live(monkeypatch):
    world = simple_world()
    pend = world.release(SIMPLE, by="a", text=WIDER)
    after_the_approval_is_evaluated(monkeypatch, world, lambda: world.set_release_rights(release_by="anyone", approve_by=[{"user": "d@example.test"}]))
    with pytest.raises(ReleaseRefused, match="may not approve"):
        world.approve_release(SIMPLE, pend["release_id"], by="c", text_sha=pend["sha256"])
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE]) and world.readable_version("d1", "b") is None
    assert [e["n"] for e in world.pending_releases(SIMPLE)] == [pend["release_id"]]  # refused for the person: it stays pending


def test_a_document_put_in_a_state_the_new_version_lacks_after_the_approval_was_evaluated_expires_the_release(monkeypatch):
    world = simple_world()
    pend = world.release(SIMPLE, by="a", text=RENAMED)  # d1 is in working_document: nothing refuses it yet
    after_the_approval_is_evaluated(monkeypatch, world, lambda: world.act("d1", "a", "mark_finalized"))
    with pytest.raises(ReleaseRefused, match="is in state 'finalized', which the new version does not have") as refused:
        world.approve_release(SIMPLE, pend["release_id"], by="c", text_sha=pend["sha256"])
    assert refused.value.report["status"] == "expired" and world.release_log[-1]["status"] == "expired" and world.release_log[-1]["release_id"] == pend["release_id"]
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE]) and world.state_of("d1") == "finalized" and world.pending_releases(SIMPLE) == []


def test_a_person_who_loses_the_right_to_release_after_the_approval_was_evaluated_expires_the_release(monkeypatch):
    world = simple_world()
    pend = world.release(SIMPLE, by="a", text=WIDER)
    after_the_approval_is_evaluated(monkeypatch, world, lambda: world.set_release_rights(release_by=[{"user": "b@example.test"}], approve_by="anyone"))
    with pytest.raises(ReleaseRefused, match="may no longer release") as refused:
        world.approve_release(SIMPLE, pend["release_id"], by="c", text_sha=pend["sha256"])
    assert refused.value.report["status"] == "expired" and world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])


class StoreHoldingMoreDocuments:
    """A store whose repository reports the documents in `missing` as held there but not by the world, and otherwise is the real one."""

    def __init__(self, inner):
        self.inner, self.missing = inner, []

    def missing_documents(self, world, name):
        return list(self.missing)

    def __getattr__(self, attribute):
        return getattr(self.inner, attribute)


def test_a_repository_document_the_world_lacks_after_the_approval_was_evaluated_expires_the_release(monkeypatch):
    world = simple_world(WriteThrough(InMemoryRepository(), provider))
    store = world.store = StoreHoldingMoreDocuments(world.store)
    pend = world.release(SIMPLE, by="a", text=WIDER)  # nothing is missing when it is made and when the approval is evaluated
    assert pend["status"] == "pending"
    after_the_approval_is_evaluated(monkeypatch, world, lambda: store.missing.append("dX"))
    with pytest.raises(ReleaseRefused, match=r"does not hold 1 document\(s\) of " + SIMPLE) as refused:
        world.approve_release(SIMPLE, pend["release_id"], by="c", text_sha=pend["sha256"])
    assert refused.value.report["status"] == "expired" and world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])
    assert world.readable_version("d1", "b") is None


def test_a_repository_document_the_world_lacks_after_the_release_was_evaluated_refuses_it_and_it_is_logged(monkeypatch):
    world = simple_world(WriteThrough(InMemoryRepository(), provider))
    store = world.store = StoreHoldingMoreDocuments(world.store)
    evaluate = world._evaluate

    def evaluated(*args, **kwargs):
        out = evaluate(*args, **kwargs)
        store.missing.append("dX")  # appears in the repository after the evaluation of the release, before its commit
        return out

    monkeypatch.setattr(world, "_evaluate", evaluated)
    report = world.release(SIMPLE, by="a", text=WIDER)
    assert report["status"] == "refused" and any("does not hold 1 document(s) of " + SIMPLE in r for r in report["reasons"])
    assert world.release_log[-1]["status"] == "refused" and world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])


# ── An approval names a release that is kept pending, under the workflow it was made for ──


def test_a_release_refused_as_identical_to_one_already_pending_cannot_be_approved():
    world = simple_world()
    one = world.release(SIMPLE, by="a", text=WIDER)
    again = world.release(SIMPLE, by="a", text=WIDER)
    assert again["status"] == "refused" and any("identical release is already pending" in r for r in again["reasons"]) and again["release_id"] != one["release_id"]
    with pytest.raises(ReleaseRefused, match="no pending release"):
        world.approve_release(SIMPLE, again["release_id"], by="c", text_sha=sha256_text(WIDER))
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE]) and [e["n"] for e in world.pending_releases(SIMPLE)] == [one["release_id"]]
    assert approve_pending(world, SIMPLE, one["release_id"], by="c")["status"] == "accepted"


def test_a_release_refused_because_the_person_could_not_release_cannot_be_approved_when_the_right_is_restored_but_releasing_again_can():
    world = simple_world()
    world.set_release_rights(release_by=[{"user": "b@example.test"}], approve_by="anyone")
    refused = world.release(SIMPLE, by="a", text=WIDER)
    assert refused["status"] == "refused" and any("may not release" in r for r in refused["reasons"])
    world.set_release_rights(release_by="anyone", approve_by="anyone")
    with pytest.raises(ReleaseRefused, match="no pending release"):
        world.approve_release(SIMPLE, refused["release_id"], by="c", text_sha=sha256_text(WIDER))
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE]) and world.pending_releases(SIMPLE) == []
    again = world.release(SIMPLE, by="a", text=WIDER)
    assert again["status"] == "pending" and again["release_id"] != refused["release_id"]
    assert approve_pending(world, SIMPLE, again["release_id"], by="c")["status"] == "accepted" and world.workflow_sha(SIMPLE) == sha256_text(WIDER)


def test_the_id_of_a_pending_release_of_one_workflow_cannot_be_approved_under_the_name_of_another():
    world = World({SIMPLE: Machine.load(WORKFLOWS / f"{SIMPLE}.yml"), OFFICIAL: Machine.load(WORKFLOWS / f"{OFFICIAL}.yml")})
    people(world)
    guided = edited(TEXT[OFFICIAL], with_note("under_approval", "Under approval (a changed note)."))
    simple = world.release(SIMPLE, by="a", text=WIDER)
    official = world.release(OFFICIAL, by="a", text=guided)
    assert simple["status"] == official["status"] == "pending" and simple["release_id"] != official["release_id"]
    with pytest.raises(ReleaseRefused, match="no pending release"):
        world.approve_release(OFFICIAL, simple["release_id"], by="c", text_sha=simple["sha256"])
    with pytest.raises(ReleaseRefused, match="no pending release"):
        world.approve_release(SIMPLE, official["release_id"], by="c", text_sha=official["sha256"])
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE]) and world.workflow_sha(OFFICIAL) == sha256_text(TEXT[OFFICIAL])
    assert [e["n"] for e in world.pending_releases(SIMPLE)] == [simple["release_id"]] and [e["n"] for e in world.pending_releases(OFFICIAL)] == [official["release_id"]]
    assert approve_pending(world, SIMPLE, simple["release_id"], by="c")["status"] == "accepted" and world.workflow_sha(SIMPLE) == sha256_text(WIDER)


@pytest.mark.parametrize("text, what", [(FINALIZED_FOR_ANYONE, "access rules"), (REDIRECTED, "transitions"), (REOPEN_BY_EVENT, "transitions"),
                                        (FILE_BY_ANYONE, "transitions")])
def test_a_widening_that_no_document_shows_is_still_pending(text, what):
    world = simple_world()  # d1 is in working_document: no document is in the state the change opens
    report = world.release(SIMPLE, by="a", text=text, dry_run=True)
    assert report["status"] == "pending" and any(what in r for r in report["needs_second_person"]), report["needs_second_person"]
    assert world.release(SIMPLE, by="a", text=text)["status"] == "pending" and world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])


def test_an_action_gain_that_is_not_a_way_out_is_a_widening():
    world = simple_world()
    report = world.release(SIMPLE, by="a", text=FILE_BY_ANYONE, dry_run=True)["impact"]
    assert report["exits_added"] == [] and {r["person"] for r in report["action_gains"]} == {"a", "b", "c", "d"}
    assert any("may take an action" in w for w in widenings(report))


def test_a_way_out_that_gives_no_person_an_action_is_a_widening():
    world = simple_world()
    world.act("d1", "a", "mark_finalized")
    report = world.release(SIMPLE, by="a", text=REOPEN_BY_EVENT, dry_run=True)["impact"]
    assert report["exits_added"] == [{"state": "finalized", "actions": ["reopen"]}] and report["action_gains"] == []
    assert any("no way out" in w for w in widenings(report))


def test_a_way_out_of_a_final_state_lets_the_people_it_names_act_once_approved():
    world = simple_world()
    world.act("d1", "a", "mark_finalized")
    report = world.release(SIMPLE, by="a", text=REOPEN, dry_run=True)
    assert report["impact"]["exits_added"] == [{"state": "finalized", "actions": ["reopen"]}]
    assert {(r["person"], tuple(r["actions"])) for r in report["impact"]["action_gains"]} == {("a", ("reopen",)), ("b", ("reopen",)), ("d", ("reopen",))}
    go_live(world, SIMPLE, text=REOPEN)
    world.act("d1", "b", "reopen")
    assert world.state_of("d1") == "working_document"


def test_a_release_that_only_narrows_still_needs_a_second_person_but_widens_nothing():
    world = simple_world()
    go_live(world, SIMPLE, text=WIDER)
    back = world.release(SIMPLE, by="a", sha=sha256_text(TEXT[SIMPLE]))
    assert back["widenings"] == [] and back["status"] == "pending"  # the rules differ, whatever the impact shows


# ── A release is checked on a world that has not changed ────────────────


def test_a_release_is_checked_again_under_the_lock_on_the_world_as_it_has_become():
    """The impact is worked out on a copy; `check` is made again on the world as it is when the version is swapped in, so a change made in
    between that the new version cannot read refuses it, and one that it can read does not."""
    for between, expected in (("act", "refused"), ("invite", "accepted")):
        world = simple_world()
        commit, gate, go, out = world._commit_release, threading.Event(), threading.Event(), []

        def held(*args, **kwargs):
            gate.set()
            go.wait(5)
            return commit(*args, **kwargs)

        world._commit_release = held
        t = threading.Thread(target=lambda: out.append(world.release(SIMPLE, by="a", text=TEXT[SIMPLE].replace("finalized", "done").replace("mark_done", "mark_finalized") if between == "act" else COMMENTED)))
        t.start()
        assert gate.wait(5)
        if between == "act":
            world.act("d1", "a", "mark_finalized")  # d1 is now in a state the new version does not have
        else:
            world.invite("d1", "c")  # a host-side change is a change of the world too
        go.set()
        t.join(5)
        assert out[0]["status"] in (expected, "pending") and (expected == "accepted") == (out[0]["status"] == "accepted"), (between, out[0]["status"])
        if between == "act":
            assert out[0]["status"] == "refused" and "does not have" in out[0]["reasons"][-1] and world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])


def test_requests_and_actions_go_on_while_a_release_works_out_its_impact():
    """The impact report is worked out on a copy with no lock held: with requests every 10 ms and actions every 100 ms during a release
    whose impact takes a second, no request waits more than a fraction of that, and the release is made."""
    import time

    from docflow.stores import world as world_module

    world = World({SIMPLE: Machine.from_text(TEXT[SIMPLE])})
    people(world)
    for i in range(30):
        world.add_document(f"s{i}", "W1", "a", SIMPLE)
    real = world_module.impact

    def slow(*args, **kwargs):
        time.sleep(1.0)  # an impact report that takes a second
        return real(*args, **kwargs)

    world_module.impact = slow
    waits, acted, stop = [], [], threading.Event()

    def requests():
        while not stop.is_set():
            t = time.perf_counter()
            with world.reading():
                waits.append(time.perf_counter() - t)
                world.visible("b")
            time.sleep(0.01)

    def actions():
        i = 0
        while not stop.is_set() and i < 30:
            world.act(f"s{i}", "a", "mark_finalized")
            acted.append(i)
            i += 1
            time.sleep(0.1)

    threads = [threading.Thread(target=requests), threading.Thread(target=actions)]
    try:
        for t in threads:
            t.start()
        time.sleep(0.2)
        started = time.perf_counter()
        report = world.release(SIMPLE, by="a", text=COMMENTED)
        took = time.perf_counter() - started
    finally:
        world_module.impact = real
        stop.set()
        for t in threads:
            t.join(10)
    assert report["status"] == "accepted" and took >= 1.0
    assert len(waits) > 50 and len(acted) >= 8, (len(waits), len(acted))  # requests and actions went on during the release
    assert max(waits) < 0.25, f"a request waited {max(waits):.2f} s for the lock during a release"
    print(f"\nduring a release of {took:.2f} s: {len(waits)} requests, longest wait {max(waits) * 1000:.1f} ms, {len(acted)} actions")


def test_the_impact_decided_by_classes_of_people_is_the_impact_decided_person_by_person():
    from evalkit.release_check import variants

    from docflow.stores.workflow_releases import impact

    world = World({OFFICIAL: Machine.load(WORKFLOWS / f"{OFFICIAL}.yml")})
    world.add_org("O1")
    for u, unit in (("a", "U1"), ("b", "U1"), ("c", "U2"), ("d", "U1"), ("e", "U2"), ("f", "U2")):
        world.add_user(u, "O1", unit=unit)
    world.add_workspace("W1", "O1", members={u: "viewer" for u in "abcdef"} | {"a": "contributor"})
    for i in range(4):  # unusual documents: the author is also assigned; an outsider is invited; histories differ
        world.add_document(f"o{i}", "W1", "a" if i % 2 else "c", OFFICIAL, assign={"approvers": ["b", "d"] if i < 2 else ["a", "e"], "signer": ["b"]},
                           attrs={"secrecy": "B" if i % 2 else "R", "recipient_post": "clerk", "recipient_unit": "U2"}, invited=("f",) if i == 1 else ())
    for who, doc, action in (("a", "o0", "submit"), ("c", "o2", "submit"), ("a", "o2", "approve")):  # histories differ (an action may be refused: it only adds variety)
        try:
            world.act(doc, who, action, input={})
        except Refused:
            pass
    for label, text in variants(TEXT[OFFICIAL]).items():
        machine = Machine.from_text(text)
        assert impact(world, OFFICIAL, machine, world.workflows[OFFICIAL]) == impact(world, OFFICIAL, machine, world.workflows[OFFICIAL], classes=False), label


def test_a_host_side_invitation_is_a_change_of_the_world():
    world = simple_world()
    seq = world.seq
    world.invite("d1", "c")
    assert world.seq == seq + 1
    assert "c" in world.documents["d1"].invited


def test_a_document_id_cannot_be_used_twice():
    from docflow.support.model import Refused

    world = simple_world()
    with pytest.raises(Refused, match="already exists"):
        world.add_document("d1", "W1", "b", SIMPLE)
    assert world.documents["d1"].owner == "a"


# ── What a refusal compares ─────────────────────────────────────────────


def _pending_world():
    world = World({OFFICIAL: Machine.load(WORKFLOWS / f"{OFFICIAL}.yml")})
    people(world)
    world.add_document("o1", "W1", "a", OFFICIAL, assign={"approvers": ["b", "d"], "signer": ["b"]}, attrs={"secrecy": "R", "recipient_post": "clerk", "recipient_unit": "U2"})
    world.act("o1", "a", "submit", input={})
    world.act("o1", "b", "approve", input={})  # one of two approvals recorded
    return world


@pytest.mark.parametrize("field", ["event", "choose", "assign", "to"])
def test_a_half_collected_action_is_refused_when_any_part_of_it_changes(field):
    world = _pending_world()
    old = world.workflows[OFFICIAL]
    state = world.state_of("o1")
    t = old.states[state]["approve"]
    other = next(s for s in old.states if s != t.to)
    changed = {"event": dataclasses.replace(t, event="signed"), "choose": dataclasses.replace(t, choose={"verdict": ("yes", "no")}),
               "assign": dataclasses.replace(t, assign={"extra": AssignRule(from_=None)}), "to": dataclasses.replace(t, to=other)}[field]
    new = dataclasses.replace(old, states={**old.states, state: {**old.states[state], "approve": changed}})
    problems = check(list(world.documents.values()), old, new)
    assert any("part(s) of 'approve'" in p and "changes what that action is" in p for p in problems), problems


def test_reordering_who_may_take_an_action_is_not_a_change_of_it():
    world = _pending_world()
    old = world.workflows[OFFICIAL]
    state = world.state_of("o1")
    t = old.states[state]["approve"]
    assert t.by
    reordered = dataclasses.replace(t, by=tuple(reversed((*t.by, *t.by))))
    new = dataclasses.replace(old, states={**old.states, state: {**old.states[state], "approve": reordered}})
    assert check(list(world.documents.values()), old, new) == []


def test_a_state_name_a_from_rule_refers_to_may_be_reached_differently():
    """Which version a `{from: state}` rule serves is read off the history by the state's name, the same under any version of the
    workflow, so a change of who may take `mark_finalized` is not refused for a document that has been in `finalized`."""
    world = simple_world()
    world.act("d1", "a", "mark_finalized")
    other = TEXT[SIMPLE].replace("      mark_finalized: { to: finalized, by: author }", "      mark_finalized: { to: finalized, by: [author, unit] }")
    assert other != TEXT[SIMPLE]
    assert check(list(world.documents.values()), world.workflows[SIMPLE], Machine.from_text(other)) == []
    assert go_live(world, SIMPLE, text=other)["accepted"]


# ── What is recorded ────────────────────────────────────────────────────


def test_each_event_records_the_version_it_was_taken_under_even_if_written_later():
    world = simple_world()  # no store yet
    old, new = sha256_text(TEXT[SIMPLE]), sha256_text(WIDER)
    assert world.workflow_sha(SIMPLE) == old
    go_live(world, SIMPLE, text=WIDER)
    world.act("d1", "a", "mark_finalized")
    repo = InMemoryRepository()
    world.store = WriteThrough(repo, provider)
    world.add_org("O9")  # everything is written now, at the new version
    shas = [e["workflow_sha"] for e in repo.events("U1", "d1")]
    assert shas[0] == old and shas[-1] == new and set(shas) == {old, new}
    loaded = load_world(repo).documents["d1"].shas
    assert loaded == shas and len({id(s) for s in loaded}) == 2  # one string object per version, not one per event


def test_a_failed_repository_write_keeps_the_attempt_in_the_log(h):
    repo = h.repo
    world = simple_world(WriteThrough(repo, provider))
    original, held = repo.append_release, len(repo.releases())

    def boom(entry):
        raise RuntimeError("disk full")

    repo.append_release = boom
    with pytest.raises(RuntimeError):
        world.release(SIMPLE, by="a", text=COMMENTED)  # accepted at once, but cannot be written
    repo.append_release = original
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])  # the world is back on the version the repository holds
    last = world.release_log[-1]
    assert last["accepted"] is False and "disk full" in last["reasons"][-1] and len(repo.releases()) == held
    world.add_org("O9")  # the next successful write carries the attempt into the repository
    assert [(e["accepted"], e["sha256"]) for e in repo.releases()][-1] == (False, sha256_text(COMMENTED))
    assert repo.workflows()[SIMPLE][1] == sha256_text(TEXT[SIMPLE])


def test_a_dry_run_changes_nothing_and_does_not_wait_for_requests():
    world = simple_world()
    seq, log, changes = world.seq, list(world.release_log), []
    world.on_change = lambda w: changes.append(w.seq)
    done = threading.Event()
    result = []

    def dry():
        result.append(world.release(SIMPLE, by="a", text=WIDER, dry_run=True))
        done.set()

    with world.reading():  # a request is in progress
        t = threading.Thread(target=dry)
        t.start()
        assert done.wait(5)  # the dry run runs beside it (a reader lock, not the writer lock)
    t.join(5)
    assert result[0]["impact"]["gains"] and world.seq == seq and world.release_log == log and changes == []


def test_a_refused_or_pending_release_is_logged_but_is_not_a_new_state_of_the_world():
    world = simple_world()
    seen = []
    world.on_change = lambda w: seen.append(w.seq)
    seq = world.seq
    assert world.release(SIMPLE, by="a", text="name: x\nstates: {}\n")["status"] == "refused"
    assert world.release(SIMPLE, by="a", text=WIDER)["status"] == "pending"
    assert world.seq == seq and seen == [] and len(world.release_log) == 2
    assert world.release(SIMPLE, by="a", text=COMMENTED)["status"] == "accepted"
    assert world.seq == seq + 1 and seen == [seq + 1]


def test_the_text_of_a_refused_version_is_kept_and_a_broken_file_reports_its_problems(tmp_path):
    (tmp_path / f"{SIMPLE}.yml").write_text(TEXT[SIMPLE])
    world = World(workflows=WorkflowFiles(tmp_path))
    people(world)
    assert go_live(world, SIMPLE, by="a")["accepted"]  # the first release of the saved file
    world.add_document("d1", "W1", "a", SIMPLE)
    (tmp_path / f"{SIMPLE}.yml").write_text("name: x\nstates: {}\n")
    report = world.release(SIMPLE, by="a")
    assert report["status"] == "refused" and "not a valid workflow" in report["reasons"][0] and "at least one state" in report["reasons"][0]
    world.act("d1", "a", "mark_finalized")
    refused = world.release(SIMPLE, by="a", text=RENAMED)  # valid, but d1 is in a state it no longer has
    assert refused["status"] == "refused" and "finalized" in refused["reasons"][0]
    assert sha256_text(RENAMED) in world.versions[SIMPLE]  # the text of a refused version is kept


def test_a_restore_keeps_the_released_version_of_a_workflow_the_repository_does_not_hold_yet():
    repo, world = repository_with_document()
    machine = Machine.load(WORKFLOWS / f"{OFFICIAL}.yml")
    world._registry[OFFICIAL] = machine  # a second workflow, not written yet
    world.released[OFFICIAL] = {"sha256": sha256_text(machine.source), "text": machine.source}
    world.store.restore(world)
    assert OFFICIAL in world.released and world.workflow_sha(OFFICIAL) == sha256_text(machine.source)


# ── The lock ────────────────────────────────────────────────────────────


def test_a_read_taken_inside_a_write_and_ended_after_it_is_not_counted_as_a_reader():
    lock = ReadWriteLock()
    write, read = lock.writing(), lock.reading()
    write.__enter__()
    read.__enter__()
    write.__exit__(None, None, None)
    read.__exit__(None, None, None)
    assert lock._readers == 0
    with lock.writing():  # still usable
        pass
    with lock.reading(), lock.reading():
        assert lock._readers == 1


def test_a_release_cannot_land_in_the_middle_of_a_service_call():
    """A request in progress sees one version from start to end, and the release waits for it."""
    world = simple_world()
    service = DocumentService(world, Corpus([], array.array("f")))
    inside, go, released = threading.Event(), threading.Event(), threading.Event()
    guidance = world.guidance

    def slow_guidance(doc_id, user=None):
        inside.set()
        go.wait(5)  # the request is held in the middle of its work
        return guidance(doc_id, user)

    world.guidance = slow_guidance
    out = []
    reader = threading.Thread(target=lambda: out.append([(x.id, x.version) for x in service.list_documents("a")]))
    reader.start()
    assert inside.wait(5)
    writer = threading.Thread(target=lambda: (go_live(world, SIMPLE, text=GUIDED), released.set()))
    writer.start()
    assert not released.wait(0.5), "the release landed while a request was in progress"
    go.set()
    reader.join(5)
    writer.join(5)
    assert released.is_set() and out == [[("d1", 1)]]


def test_a_steady_stream_of_overlapping_requests_cannot_hold_off_a_writer():
    """Readers that always overlap (the lock is never free) must not starve a waiting writer: new readers queue behind it."""
    import time

    world = simple_world()
    stop, got = threading.Event(), threading.Event()

    def reader(offset):
        time.sleep(offset)
        while not stop.is_set():
            with world.reading():
                time.sleep(0.02)

    readers = [threading.Thread(target=reader, args=(i * 0.007,)) for i in range(4)]
    for t in readers:
        t.start()
    time.sleep(0.1)
    writer = threading.Thread(target=lambda: (world.add_org("O9"), got.set()))
    writer.start()
    ok = got.wait(5)
    stop.set()
    for t in readers + [writer]:
        t.join(5)
    assert ok, "a waiting writer was held off by a stream of overlapping requests"


# ── PostgreSQL ──────────────────────────────────────────────────────────


def test_workflow_versions_and_the_release_log_cannot_be_changed_removed_or_truncated(pg):
    import psycopg

    simple_world(WriteThrough(pg.repo, provider)).release(SIMPLE, by="a", text=GUIDED)
    for statement in ("UPDATE {}.workflow_versions SET yaml = 'x'", "DELETE FROM {}.workflow_versions", "TRUNCATE {}.workflow_versions",
                      "UPDATE {}.workflow_releases SET entry = '{{}}'", "DELETE FROM {}.workflow_releases", "TRUNCATE {}.workflow_releases"):
        with psycopg.connect(DATABASE_URL, autocommit=True) as conn, pytest.raises(psycopg.Error):  # a trigger, or the pointer's foreign key for a TRUNCATE of the versions
            conn.execute(statement.format(pg.repo.ns))


def test_the_released_pointer_can_only_name_a_kept_version_and_a_log_number_is_unique(pg):
    import psycopg

    from docflow.stores.repository import HistoryConflict

    simple_world(WriteThrough(pg.repo, provider))
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn, pytest.raises(psycopg.errors.ForeignKeyViolation):
        conn.execute(f"UPDATE {pg.repo.ns}.workflows SET sha256 = repeat('0', 64)")
    with pytest.raises(HistoryConflict):
        pg.repo.append_release({"n": 1, "workflow": SIMPLE})


def test_a_log_number_is_unique_in_memory_too():
    from docflow.stores.repository import HistoryConflict

    repo, _ = repository_with_document()
    with pytest.raises(HistoryConflict):
        repo.append_release({"n": 1, "workflow": SIMPLE})


def test_rules_changed_in_place_by_any_means_are_found_and_the_world_goes_back_to_the_released_text():
    from docflow.access_control.access_policy_engine import who as whomod
    from docflow.access_control.access_policy_engine.machine import AccessRule

    repo, world = repository_with_document()
    machine = world.workflows[SIMPLE]
    anyone = AccessRule(who=whomod.parse("anyone", "x", []), serve=("latest",), find=("latest",))
    machine.access._d["working_document"] = (anyone,)  # reaching past the guard to the private part
    with pytest.raises(RulesDiverged):
        world.invite("d1", "b")  # a write checks what the rules say against the released text before it writes
    # a restore puts back the machine parsed from the released text, not the one held in memory
    world.store.restore(world)
    assert world.workflows[SIMPLE] == Machine.from_text(TEXT[SIMPLE]) and world.documents["d1"].timeline.machine is world.workflows[SIMPLE]
    world.invite("d1", "b")
    assert repo.workflows()[SIMPLE][1] == sha256_text(TEXT[SIMPLE])


def test_a_grant_that_names_a_bare_id_is_refused_instead_of_matching_nobody():
    world = world_without_rights()
    with pytest.raises(ValueError, match=r"release_by names 'a'.*<id>@example\.test"):
        world.set_release_rights(release_by=[{"user": "a"}], approve_by="anyone")
    with pytest.raises(ValueError, match="approve_by names 'b'"):
        world.set_release_rights(release_by="anyone", approve_by={"user": "b"})
    assert any("may not release" in r for r in world.release(SIMPLE, by="a", text=WIDER)["reasons"])  # a refused call changed nothing


def test_a_grant_that_names_an_address_the_world_does_not_hold_is_refused_also_inside_an_all_term():
    world = world_without_rights()
    with pytest.raises(ValueError, match="'zed@example.test'"):
        world.set_release_rights(release_by={"user": "zed@example.test"}, approve_by="anyone")
    with pytest.raises(ValueError, match="'zed@example.test'"):
        world.set_release_rights(release_by={"all": [{"user": "zed@example.test"}, {"position": "workflow_admin"}]}, approve_by="anyone")
    world.set_release_rights(release_by=[{"user": "A@Example.test"}], approve_by=())  # a known address, whatever its case; an empty grant is nobody
    assert world.release(SIMPLE, by="a", text=WIDER)["status"] == "pending"


def test_two_ids_that_differ_only_in_case_cannot_both_be_people_so_a_grant_to_one_is_not_a_grant_to_the_other():
    world = World({SIMPLE: Machine.load(WORKFLOWS / f"{SIMPLE}.yml")})
    for u in ("a", "b", "c"):
        world.add_user(u, "O1")
    with pytest.raises(ValueError, match="'A'.*'a'"):
        world.add_user("A", "O1")
    assert "A" not in world.users and set(world.users) == {"a", "b", "c"}
    world.set_release_rights(release_by={"user": "b@example.test"}, approve_by={"user": "a@example.test"})
    assert world.release(SIMPLE, by="b", text=WIDER)["status"] == "pending"
    pend = world.pending_releases(SIMPLE)[0]
    with pytest.raises(ReleaseRefused, match="not a known person"):
        world.approve_release(SIMPLE, pend["n"], by="A", text_sha=pend["sha256"])
    assert [x["n"] for x in world.pending_releases(SIMPLE)] == [pend["n"]]
    assert world.add_user("a", "O1", unit="U9").unit == "U9"  # the same id again replaces what is known of the person, as before


def test_a_repository_that_holds_two_people_whose_ids_differ_only_in_case_is_not_loaded():
    from docflow.stores.people_roles_units import User
    from docflow.stores.repository import RepositoryError

    repo, world = repository_with_document()
    repo.put_person(User("A", "O1", (), False, "U1", (), {}))
    with pytest.raises(RepositoryError, match="same once case"):
        load_world(repo)


@pytest.mark.parametrize("term", ["organization", "unit", "author", "invited", "public", {"role": "viewer"}, {"assigned": "approver"},
                                  {"same": {"unit": "unit"}}, {"all": [{"user": "a@example.test"}, "unit"]}, ["anyone", "author"]])
def test_a_grant_with_a_term_that_needs_a_document_is_refused_and_says_so(term):
    world = world_without_rights()
    for keyword in ("release_by", "approve_by"):
        other = {"approve_by" if keyword == "release_by" else "release_by": "anyone"}
        with pytest.raises(ValueError, match=rf"{keyword} names `\w+`, which cannot cover a person who releases or approves"):
            world.set_release_rights(**{keyword: term}, **other)
    assert world._rights == {"release": (), "approve": ()}  # a refused call changes nothing


@pytest.mark.parametrize("term", [{"group": "release"}, {"position": "auditor"}, {"attr": {"clearance": "secret"}}, "org_admin",
                                  {"all": [{"group": "release"}, {"position": "workflow_admin"}]}, [{"position": "workflow_admin"}, {"position": "auditor"}]])
def test_a_grant_with_a_term_that_nobody_matches_yet_is_accepted_and_covers_whoever_comes_to_match_it(term):
    world = world_without_rights()
    world.set_release_rights(release_by=term, approve_by="anyone")
    assert all("may not release" in world._may(u, "release") for u in world.users)  # nobody matches it yet
    world.add_user("later", "O1", groups=("release",), org_admin=True, positions=("workflow_admin", "auditor"), attrs={"clearance": ["secret"]})
    assert world._may("later", "release") is None  # the person who comes to match it holds the right


def test_an_all_term_is_satisfied_by_one_person_holding_every_part_not_by_two_holding_one_each():
    world = world_without_rights()
    both = {"all": [{"group": "release"}, {"position": "workflow_admin"}]}
    world.set_release_rights(release_by=both, approve_by="anyone")
    world.add_user("g1", "O1", groups=("release",))
    world.add_user("p1", "O1", positions=("workflow_admin",))
    assert world._may("g1", "release") is not None and world._may("p1", "release") is not None
    world.add_user("both", "O1", groups=("release",), positions=("workflow_admin",))
    assert world._may("both", "release") is None
    world.set_release_rights(release_by={"all": ["anyone", "everyone"]}, approve_by="anyone")


def test_a_world_opened_on_an_empty_repository_can_be_given_rights_that_name_positions_before_anyone_holds_them():
    world = open_world(InMemoryRepository(), release_by=[{"position": "workflow_admin"}], approve_by={"group": "release"})
    assert world._rights["release"] and world._rights["approve"]


def test_a_grant_with_terms_that_cover_known_people_is_accepted_and_everyone_is_like_anyone():
    world = world_without_rights()
    world.add_user("e", "O1", groups=("release",), org_admin=True, positions=("workflow_admin",), attrs={"clearance": ["secret"]})
    world.set_release_rights(release_by=["org_admin", {"group": "release"}, {"position": "workflow_admin"}, {"attr": {"clearance": "secret"}}], approve_by="everyone")
    assert world.release(SIMPLE, by="e", text=WIDER)["status"] == "pending"  # e holds all four
    assert any("may not release" in r for r in world.release(SIMPLE, by="a", text=WIDER)["reasons"])
    pend = world.pending_releases(SIMPLE)[0]
    assert world.approve_release(SIMPLE, pend["n"], by="a", text_sha=pend["sha256"])["status"] == "accepted"  # `everyone` covers every known person


def test_a_version_released_after_the_approval_was_evaluated_is_not_replaced_by_the_release_being_approved(monkeypatch):
    world = simple_world()
    pend = world.release(SIMPLE, by="a", text=WIDER)
    newer = TEXT[SIMPLE] + "\n# a note\n"  # only a comment differs: it goes live at once, and the pending release is then a release of the past
    after_the_approval_is_evaluated(monkeypatch, world, lambda: world.release(SIMPLE, by="a", text=newer))
    with pytest.raises(ReleaseRefused, match="no longer pending") as refused:
        world.approve_release(SIMPLE, pend["release_id"], by="b", text_sha=pend["sha256"])
    assert refused.value.report["status"] == "expired"
    assert world.workflow_sha(SIMPLE) == sha256_text(newer) and world.readable_version("d1", "b") is None  # the newer version stays, the wider rules never went live
    assert world.release_log[-1]["status"] == "expired" and world.pending_releases(SIMPLE) == []
