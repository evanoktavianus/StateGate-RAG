"""Reading must not change the world: no read path writes the release log or takes the writer lock, and an index fills all or nothing.

A request holds the reader lock. Anything it did that needs the writer lock (writing the world to a repository, noting a release) would stop with an error
or wait for itself; any partial change a read leaves would be seen by the next request.
"""

import array
import os
import threading
from pathlib import Path

import pytest

from docflow import Machine
from docflow.access_control.enforcement import NotFound
from docflow.agent_harness import tool_controller
from docflow.document_service.service import DocumentService
from docflow.stores.repository import DIMS, InMemoryRepository, PassageIn
from docflow.stores.search_index import Corpus
from docflow.stores.world import World
from docflow.stores.world_store import WriteThrough, approve_pending

WORKFLOWS = Path(__file__).resolve().parent.parent / "workflows"
S = "card1_policy_analysis_simple"
TEXT = (WORKFLOWS / f"{S}.yml").read_text()
COMMENT = TEXT + "\n# a note\n"
VEC = [1.0] + [0.0] * (DIMS - 1)
content = lambda doc, version: [PassageIn(0, (0, 0), "", f"text of {doc} v{version}", tuple(VEC))]


def corpus_for(world):
    c = Corpus([], array.array("f"))
    for d in world.documents:
        c.add(d, 1, [f"text of {d} v1"], [VEC])
    return c


def world_with_a_release(store):
    w = World({S: Machine.from_text(TEXT)}, WriteThrough(InMemoryRepository(), content) if store else None)
    w.set_release_rights(release_by="anyone", approve_by="anyone")
    w.add_org("O1")
    for u in ("a", "b"):
        w.add_user(u, "O1", unit="U1")
    w.add_workspace("W1", "O1", members={"a": "contributor", "b": "viewer"})
    if store:
        p = w.release(S, by="a", text=TEXT)
        approve_pending(w, S, p["release_id"], by="b")
    w.add_document("d0", "W1", "a", S)
    assert w.release(S, by="a", text=COMMENT)["status"] == "accepted"  # the log holds an entry
    return w


def every_read(gw, user):
    gw.list_documents(user)
    for version in (None, 1):
        try:
            gw.get_document(user, "d0", version)
        except NotFound:  # a person who may not open the document is refused
            pass
    gw.search(user, "text", 5)
    gw.similar(user, VEC, 5)
    gw.hybrid(user, "text", VEC, 5)
    tools = tool_controller.tools(gw, user)
    tools["list_documents"]()
    tools["get_document"]("d0")
    tools["search"]("text", 5, "keyword")


@pytest.mark.parametrize("store", [False, True])
def test_no_read_changes_the_release_log_or_the_state_number(store):
    w = world_with_a_release(store)
    gw = DocumentService(w, corpus_for(w))
    log, seq = [dict(e) for e in w.release_log], w.seq
    held = w.store.repo.releases() if store else None
    for _ in range(3):
        every_read(gw, "a")
        every_read(gw, "b")
    assert [dict(e) for e in w.release_log] == log
    assert w.seq == seq
    if store:
        assert w.store.repo.releases() == held


def test_a_read_does_not_wait_for_the_writer_lock_while_another_request_is_being_answered():
    w = world_with_a_release(False)
    gw = DocumentService(w, corpus_for(w))
    done = threading.Event()

    def read():
        every_read(gw, "a")
        done.set()

    with w.reading():  # a request in progress
        t = threading.Thread(target=read)
        t.start()
        assert done.wait(10), "a second request waited for the first"
    t.join()


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="needs PostgreSQL (DATABASE_URL)")
def test_the_first_request_that_loads_the_index_from_postgresql_neither_fails_nor_writes_the_release_log():
    from evalkit import pgstore

    os.environ.setdefault("DOCFLOW_STORE", "postgres")
    w = World({S: Machine.from_text(TEXT)})
    w.set_release_rights(release_by="anyone", approve_by="anyone")  # the host names the rights: building the index makes the first release with them
    w.add_org("O1")
    for u in ("a", "b"):
        w.add_user(u, "O1", unit="U1")
    w.add_workspace("W1", "O1", members={"a": "contributor", "b": "viewer"})
    w.add_document("d0", "W1", "a", S)
    w.store = WriteThrough(InMemoryRepository(), content)  # a repository, with no release of the workflow on record yet
    index = pgstore.wrap(w, corpus_for(w), "read-path-test")
    try:
        gw = DocumentService(w, index)
        log, seq = [dict(e) for e in w.release_log], w.seq
        assert gw.get_document("a", "d0")["version"] == 1  # loading the index happens inside this request
        assert gw.search("a", "text", 5)
        assert [dict(e) for e in w.release_log] == log and w.seq == seq
    finally:
        if hasattr(index, "drop"):
            index.drop()  # only this index's own namespace: other tests may be using the same database at the same time


def test_an_index_that_cannot_take_all_of_a_versions_passages_takes_none_of_them():
    c = Corpus([], array.array("f"))
    c.add("d1", 1, ["alpha"], [VEC])
    items = [(0, (0, 0), "", "beta"), (1, (0, 0), "", "gamma")]
    with pytest.raises(Exception):
        c.add_passages("d2", 1, items, [VEC])  # two passages, one vector
    assert len(c.passages) == 1 and c.passages_of("d2", 1) == []
    c.add("d3", 1, ["delta"], [[0.0, 1.0] + [0.0] * (DIMS - 2)])  # the index still lines up passages and vectors
    hits = c.similar([0.0, 1.0] + [0.0] * (DIMS - 2), {"d1": 1, "d2": 1, "d3": 1}, limit=3)
    assert [h[1].doc for h in hits][0] == "d3" and all(h[1].doc != "d2" for h in hits)
