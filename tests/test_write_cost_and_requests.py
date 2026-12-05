"""What an action costs the repository does not grow with the number of documents; a request makes no list of the people of a workspace;
the world's lock is public and can be timed."""

import array
import threading

import pytest

from docflow.document_service.service import DocumentService
from docflow.stores.repository import InMemoryRepository
from docflow.stores.search_index import Corpus
from docflow.stores.workflow_releases import LockUpgrade
from docflow.stores.world_store import WriteThrough
from docflow.support.model import Refused
from test_release_rules import SIMPLE, provider, simple_world
from test_workflow_release import WIDER, answers


class Counting:
    """A repository that counts every call made to it."""

    def __init__(self, repo):
        object.__setattr__(self, "_repo", repo)
        object.__setattr__(self, "calls", [])

    def __getattr__(self, name):
        attr = getattr(self._repo, name)
        if not callable(attr):
            return attr

        def counted(*args, **kwargs):
            self.calls.append(name)
            return attr(*args, **kwargs)

        return counted


def calls_of_one_action(n):
    repo = Counting(InMemoryRepository())
    world = simple_world(WriteThrough(repo, provider))
    for i in range(n):
        world.add_document(f"x{i}", "W1", "a", SIMPLE)
    world.act("x0", "a", "mark_finalized")  # warm: everything seen so far is written and remembered
    del repo.calls[:]
    world.act("x1", "a", "mark_finalized")
    return len(repo.calls), world


def test_an_action_costs_the_repository_the_same_calls_with_ten_documents_and_with_a_thousand():
    few, _ = calls_of_one_action(10)
    many, world = calls_of_one_action(1000)
    assert few == many and few < 20, (few, many)
    assert world.store.in_sync(world)  # and everything is written


def test_a_refused_action_costs_the_repository_nothing():
    repo = Counting(InMemoryRepository())
    world = simple_world(WriteThrough(repo, provider))
    del repo.calls[:]
    with pytest.raises(Exception):
        world.act("d1", "b", "mark_finalized")  # b may not
    assert repo.calls == []


def test_a_listing_makes_no_list_of_the_people_of_a_workspace():
    world = simple_world()
    for i in range(40):
        world.add_document(f"y{i}", "W1", "a", SIMPLE)
        world.act(f"y{i}", "a", "mark_finalized")
    made = []
    real = world.members
    world.members = lambda ws: (made.append(ws), real(ws))[1]
    service = DocumentService(world, Corpus([], array.array("f")))
    listed = service.list_documents("b")
    assert len(listed) == 40  # b reads the 40 finalized ones
    assert made == [], made
    expected = {d: (world.readable_version(d, "b"), world.guidance(d, "b")) for d in world.documents if world.readable_version(d, "b") is not None}
    assert {x.id: (x.version, x.guidance) for x in listed} == expected


def test_the_lock_is_public_reports_its_holds_and_writing_keeps_requests_out():
    world = simple_world()
    seen = []
    world.lock.on_wait = lambda kind, waited, held: seen.append((kind, waited >= 0 and held >= 0))
    with world.reading():
        pass
    with world.writing():
        pass
    assert seen == [("read", True), ("write", True)]
    world.lock.on_wait = None
    inside, done = threading.Event(), threading.Event()

    def request():
        with world.reading():
            inside.set()
        done.set()

    with world.writing():
        t = threading.Thread(target=request)
        t.start()
        assert not inside.wait(0.3)  # a request waits while the host's own change is made
    assert done.wait(5)
    with world.reading(), pytest.raises(LockUpgrade):
        with world.writing():
            pass


def test_an_action_plans_only_the_document_it_touched(monkeypatch):
    """The work of writing is for what the action touched, not for every document: the histories read to plan one action are those of the
    document acted on, whatever the number of documents."""
    from docflow.stores import world_store

    looked = []
    real = world_store.versions_of
    monkeypatch.setattr(world_store, "versions_of", lambda doc: (looked.append(doc.id), real(doc))[1])
    counts = []
    for n in (10, 300):
        repo = InMemoryRepository()
        world = simple_world(WriteThrough(repo, provider))
        for i in range(n):
            world.add_document(f"x{i}", "W1", "a", SIMPLE)
        world.act("x0", "a", "mark_finalized")
        del looked[:]
        world.act("x1", "a", "mark_finalized")
        counts.append(list(looked))
    assert counts[0] == counts[1] == ["x1"], counts


def test_a_store_write_lies_inside_the_hold_of_the_writer_lock():
    """An accepted change writes to the repository while the world holds its writer lock: every flush of the store starts and ends inside a
    write hold that the lock reports (`lock.on_wait(kind, waited, held)` at the end of each hold). The changes are a creation, an upload, a
    step forward, a release and its approval."""
    import time

    world = simple_world(WriteThrough(InMemoryRepository(), provider))
    holds, flushes = [], []

    def on_wait(kind, waited, held):
        now = time.perf_counter()
        holds.append((kind, now - held, now))

    real = world.store.flush

    def flush(w):
        t0 = time.perf_counter()
        real(w)
        flushes.append((t0, time.perf_counter()))

    world.lock.on_wait, world.store.flush = on_wait, flush
    world.add_document("x0", "W1", "a", SIMPLE)
    world.act("x0", "a", "upload")
    world.act("x0", "a", "mark_finalized")
    pend = world.release(SIMPLE, by="a", text=WIDER)
    world.approve_release(SIMPLE, pend["release_id"], by="c", text_sha=pend["sha256"])
    world.lock.on_wait = None
    writes = [(a, b) for kind, a, b in holds if kind == "write"]
    assert len(flushes) >= 5 and writes, (flushes, holds)
    assert all(any(a <= f0 and f1 <= b for a, b in writes) for f0, f1 in flushes), (flushes, writes)


def test_a_refused_action_or_release_is_not_a_new_state_of_the_world():
    """A refused change leaves the world as it was: an action by a person the rule does not name (an upload, a step forward) and a release by a
    person without the right to release are refused, the state number `seq` stays, `on_change` is not called, and every answer is the same."""
    world = simple_world()
    world.set_release_rights(release_by={"user": "a@example.test"}, approve_by="anyone")
    seq, state, before, calls = world.seq, world.state_of("d1"), answers(world), []
    world.on_change = lambda w: calls.append(w.seq)
    for action in ("upload", "mark_finalized"):
        with pytest.raises(Refused):
            world.act("d1", "b", action)  # b is not the author
    report = world.release(SIMPLE, by="c", text=WIDER)
    assert report["status"] == "refused" and any("may not release" in r for r in report["reasons"]), report
    assert world.seq == seq and calls == [] and world.state_of("d1") == state and answers(world) == before


def test_a_direct_visible_call_takes_no_lock():
    world = simple_world()
    seen = []
    world.lock.on_wait = lambda kind, waited, held: seen.append(kind)
    world.visible("b")
    world.visible("b", for_search=False)
    assert seen == []
