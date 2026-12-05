"""What a release or an approval cannot be made to do: a released version that no approval made, a half-made swap, rights changed while an approval is committed."""

import array
import threading

import pytest

from docflow.stores import world as world_module
from docflow.stores.search_index import Corpus
from docflow.stores.workflow_releases import sha256_text
from docflow.stores.world import World
from docflow.stores.world_store import LogDiverged, WriteThrough, load_world, open_world, save_world
from test_repository import DATABASE_URL, h, pg, vec  # noqa: F401  (the repository fixture, on both implementations)
from test_workflow_release import SIMPLE, TEXT, WIDER, answers, go_live, provider, simple_world


# ── the released version of a repository is the one the release log says went live last ──


def test_a_repository_whose_released_version_was_moved_to_a_release_nobody_approved_is_not_loaded(h):
    world = simple_world(WriteThrough(h.repo, provider))
    pending = world.release(SIMPLE, by="a", text=WIDER)
    assert pending["status"] == "pending"
    assert load_world(h.repo).workflow_sha(SIMPLE) != pending["sha256"]  # as it stands, the released version is the first one
    h.repo.release_workflow(SIMPLE, pending["sha256"])  # the pointer moved by something other than an approval
    with pytest.raises(LogDiverged, match="never be approved|no approval|went live last"):
        load_world(h.repo)
    with pytest.raises(LogDiverged):
        open_world(h.repo)


def test_a_repository_whose_released_version_is_the_one_the_log_says_went_live_last_is_loaded(h):
    world = simple_world(WriteThrough(h.repo, provider))
    done = go_live(world, SIMPLE, by="a", text=WIDER)
    back = go_live(world, SIMPLE, by="a", sha=sha256_text(TEXT[SIMPLE]))
    assert back["accepted"] and done["accepted"]
    assert load_world(h.repo).workflow_sha(SIMPLE) == back["sha256"]  # after a rollback too


# ── a failure in the middle of a swap leaves the world as it was ──


def world_with_documents(h):
    world = simple_world(WriteThrough(h.repo, provider))
    for i in range(3):
        world.add_document(f"x{i}", "W1", "a", SIMPLE)
    return world


def test_a_failure_while_the_new_timelines_are_made_leaves_every_document_on_the_released_rules(h, monkeypatch):
    world = world_with_documents(h)
    live = answers(world)
    sha = world.workflow_sha(SIMPLE)
    pending = world.release(SIMPLE, by="a", text=WIDER)
    assert pending["status"] == "pending"
    made = []
    real = world_module.Timeline

    def failing(*args, **kwargs):
        made.append(1)
        if len(made) == 2:
            raise RuntimeError("planted failure in the middle of the swap")
        return real(*args, **kwargs)

    monkeypatch.setattr(world_module, "Timeline", failing)
    with pytest.raises(RuntimeError, match="planted"):
        world.approve_release(SIMPLE, pending["release_id"], by="b", text_sha=pending["sha256"])
    monkeypatch.setattr(world_module, "Timeline", real)
    assert world.workflow_sha(SIMPLE) == sha and answers(world) == live
    world.verify_rules()  # every document still runs the released machine
    world.add_document("after", "W1", "a", SIMPLE)  # and the next write works
    assert [x["n"] for x in world.pending_releases(SIMPLE)] == [pending["release_id"]]
    assert world.approve_release(SIMPLE, pending["release_id"], by="b", text_sha=pending["sha256"])["status"] == "accepted"


def test_a_world_found_half_swapped_after_a_failed_write_is_put_back_from_the_repository_not_hidden_behind_another_error(h, monkeypatch):
    world = world_with_documents(h)
    live = answers(world)
    pending = world.release(SIMPLE, by="a", text=WIDER)
    new_machine = world_module.machine_from_text(WIDER)

    def half_a_swap(self, name, machine, sha, text):
        self.documents["x0"].timeline = world_module.Timeline(new_machine, self.documents["x0"].timeline.entries)  # one document on other rules
        raise RuntimeError("planted failure after one document was changed")

    monkeypatch.setattr(World, "_swap", half_a_swap)
    with pytest.raises(RuntimeError, match="planted"):  # the cause, not a RulesDiverged raised by the recovery
        world.approve_release(SIMPLE, pending["release_id"], by="b", text_sha=pending["sha256"])
    monkeypatch.undo()
    world.verify_rules()
    assert answers(world) == live
    world.add_document("after", "W1", "a", SIMPLE)  # later writes are not all refused


# ── the rights cannot change under an approval that is being committed ──


def test_a_change_of_the_rights_waits_for_an_approval_that_is_being_committed(monkeypatch):
    world = simple_world()
    pending = world.release(SIMPLE, by="a", text=WIDER)
    inside, go = threading.Event(), threading.Event()
    calls = []
    real = world_module.check_release

    def pausing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:  # the first is the evaluation, outside the lock; the second is the commit, under the writer lock
            inside.set()
            assert go.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(world_module, "check_release", pausing)
    result = {}
    approver = threading.Thread(target=lambda: result.update(world.approve_release(SIMPLE, pending["release_id"], by="b", text_sha=pending["sha256"])))
    approver.start()
    assert inside.wait(10)
    revoker = threading.Thread(target=lambda: world.set_release_rights(release_by="anyone", approve_by=()))  # nobody may approve from now on
    revoker.start()
    revoker.join(0.5)
    assert revoker.is_alive(), "the change of the rights did not wait for the approval that was being committed"
    go.set()
    approver.join(10)
    revoker.join(10)
    assert result["status"] == "accepted"  # decided under the rights as they were when it was committed
    assert world._rights["approve"] == ()  # and the new rights are in force after it


# ── a release is judged against the rules that are those of the released text ──


def test_a_release_is_refused_when_the_rules_in_force_were_changed_in_place_so_it_is_never_judged_against_them():
    from docflow.access_control.access_policy_engine import who as whomod
    from docflow.access_control.access_policy_engine.machine import AccessRule
    from docflow.stores.workflow_releases import RulesDiverged

    world = simple_world()
    machine = world.workflows[SIMPLE]
    machine.access._d["working_document"] = (AccessRule(who=whomod.parse(["author", "unit"], "x", []), serve=("latest",), find=("latest",)),)  # past the guard
    with pytest.raises(RulesDiverged):
        world.release(SIMPLE, by="a", text=WIDER)
    with pytest.raises(RulesDiverged):
        world.release(SIMPLE, by="a", text=WIDER, dry_run=True)
    assert world.release_log == []  # nothing was judged, so nothing was logged


# ── the first release that goes live in a repository-backed world has an approval entry ──


def test_a_log_whose_first_release_went_live_with_no_approval_entry_is_not_written(h):
    world = simple_world(WriteThrough(h.repo, provider))
    first = next(e for e in world.release_log if e["accepted"])
    world.release_log.append({**first, "workflow": "another_workflow", "approved_by": None, "previous_sha256": None, "n": len(world.release_log) + 1})
    with pytest.raises(LogDiverged, match="no approval entry"):
        world.store.writer.plan(world)


# ── a write that fails after an approval was accepted: the release stays pending, and the repository still opens ──


def test_an_approval_whose_repository_write_failed_can_be_tried_again_and_the_repository_still_opens(h):
    repo = h.repo
    world = simple_world(WriteThrough(repo, provider))
    pending = world.release(SIMPLE, by="a", text=WIDER)
    original = repo.append_release

    def boom(entry):
        raise RuntimeError("disk full")

    repo.append_release = boom
    with pytest.raises(RuntimeError, match="disk full"):
        world.approve_release(SIMPLE, pending["release_id"], by="b", text_sha=pending["sha256"])
    repo.append_release = original
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])  # the world is back on the version the repository holds
    assert [x["n"] for x in world.pending_releases(SIMPLE)] == [pending["release_id"]]  # the release is still pending: the entry that says it was not made does not settle it
    assert load_world(repo).workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])  # and a restart opens the repository on the version it holds
    world.add_org("O9")  # the next write carries the entry that says the approval was not made into the repository
    assert any(e["status"] == "accepted" and e["accepted"] is False for e in repo.releases())
    assert load_world(repo).workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])  # which does not make the repository unopenable
    assert world.approve_release(SIMPLE, pending["release_id"], by="b", text_sha=pending["sha256"])["status"] == "accepted"  # the retry
    assert load_world(repo).workflow_sha(SIMPLE) == sha256_text(WIDER)


# ── a document made after the snapshot of a release was taken is not a document the world lacks ──


def test_a_document_created_after_the_snapshot_of_a_release_or_an_approval_does_not_make_it_refuse_or_expire(h, monkeypatch):
    world = simple_world(WriteThrough(h.repo, provider))
    evaluate = world._evaluate
    made = []

    def evaluated(*args, **kwargs):
        name = f"late{len(made)}"
        made.append(name)
        world.add_document(name, "W1", "a", SIMPLE)  # created, and written to the repository, after the snapshot this evaluation judges
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(world, "_evaluate", evaluated)
    pending = world.release(SIMPLE, by="a", text=WIDER)
    assert pending["status"] == "pending", pending["reasons"]
    assert world.approve_release(SIMPLE, pending["release_id"], by="b", text_sha=pending["sha256"])["status"] == "accepted"
    assert world.workflow_sha(SIMPLE) == sha256_text(WIDER) and len(made) == 2


# ── a world with no repository is as safe mid-swap as one with ──


def test_a_failure_while_the_new_timelines_are_made_in_a_world_with_no_repository_leaves_every_document_on_the_released_rules(monkeypatch):
    world = simple_world()
    for i in range(3):
        world.add_document(f"x{i}", "W1", "a", SIMPLE)
    live = answers(world)
    pending = world.release(SIMPLE, by="a", text=WIDER)
    made, real = [], world_module.Timeline

    def failing(*args, **kwargs):
        made.append(1)
        if len(made) == 2:
            raise RuntimeError("planted failure in the middle of the swap")
        return real(*args, **kwargs)

    monkeypatch.setattr(world_module, "Timeline", failing)
    with pytest.raises(RuntimeError, match="planted"):
        world.approve_release(SIMPLE, pending["release_id"], by="b", text_sha=pending["sha256"])
    monkeypatch.setattr(world_module, "Timeline", real)
    world.verify_rules()  # no document runs rules other than the released ones
    assert answers(world) == live and world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])
    assert [x["n"] for x in world.pending_releases(SIMPLE)] == [pending["release_id"]]


# ── what is written to a repository was made live by an approval ──


def test_a_world_with_no_repository_whose_first_release_was_made_live_by_one_person_is_not_written(h):
    world = simple_world()
    assert world.release(SIMPLE, by="a", text=TEXT[SIMPLE] + "\n# a note\n")["status"] == "accepted"  # accepted at once, no second person
    with pytest.raises(LogDiverged, match="no approval entry"):
        save_world(world, h.repo, Corpus([], array.array("f")), released_by="a", approved_by="b")


def test_a_world_with_no_repository_is_written_with_a_first_release_that_a_second_person_approved(h):
    world = simple_world()
    corpus = Corpus([], array.array("f"))
    corpus.add("d1", 1, ["a passage of the document"], [list(vec(0.1))])
    save_world(world, h.repo, corpus, released_by="a", approved_by="b")
    entries = [(e["status"], e["released_by"], e["approved_by"]) for e in h.repo.releases()]
    assert entries == [("pending", "a", None), ("accepted", "a", "b")]
