"""`World.visible` answers as `readable_version` on every document does.

Each test changes something a decision depends on (the history, the people, a workspace, who a document was opened to, the
documents themselves) and checks `visible` against `readable_version` on every document, for every person, in both modes.
"""

from dataclasses import replace

import pytest

from docflow import Machine
from docflow.stores import world as world_module
from docflow.stores.world import World
from conftest import FIXTURES

PEOPLE = ("ann", "bea", "cy", "gil", "hal", "ext", "qa1")


@pytest.fixture
def world():
    w = World({n: Machine.load(FIXTURES / f"{n}.yml") for n in ("policy_analysis", "report")})
    for org in ("acme", "globex"):
        w.add_org(org)
    for u, org in (("ann", "acme"), ("bea", "acme"), ("cy", "acme"), ("gil", "globex"), ("hal", "globex"), ("ext", None)):
        w.add_user(u, org)
    w.add_user("qa1", "acme", groups=("QA team",))
    w.add_workspace("acme-ws", "acme", {"ann": "contributor", "bea": "viewer", "cy": "editor"}, {"QA team": "editor"})
    w.add_workspace("globex-ws", "globex", {"gil": "contributor", "hal": "viewer"})
    return w


def decided_one_by_one(w, user, for_search):
    out = {}
    for doc_id in w.documents:
        v = w.readable_version(doc_id, user, for_search=for_search)
        if v is not None:
            out[doc_id] = v
    return out


def same_as_deciding_again(w):
    for user in w.users:
        for for_search in (True, False):
            assert w.visible(user, for_search=for_search) == decided_one_by_one(w, user, for_search), (user, for_search)


def test_every_step_of_a_walk(world):
    world.add_document("d", "acme-ws", "ann", "policy_analysis", invited=["bea"])
    world.add_document("e", "acme-ws", "ann", "policy_analysis")
    world.add_document("r", "acme-ws", "ann", "report")
    same_as_deciding_again(world)
    for doc, actor, action, kw in (
        ("d", "ann", "submit", {"input": {"reviewer": ["qa1"]}}),
        ("d", "qa1", "publish", {"input": {"audience": "organization"}}),
        ("e", "ann", "submit", {"input": {"reviewer": ["qa1"]}}),
        ("e", "qa1", "publish", {"input": {"audience": "public"}}),
        ("r", "ann", "submit", {"input": {"reviewers": ["cy"]}}),
        ("r", "cy", "approve", {}),
    ):
        world.act(doc, actor, action, **kw)
        same_as_deciding_again(world)


def test_a_role_changed_in_place(world):
    world.add_document("r", "acme-ws", "ann", "report")  # anyone with a role reads the latest
    same_as_deciding_again(world)
    assert "r" in world.visible("bea", for_search=False)
    del world.workspaces["acme-ws"].members["bea"]  # the dict is changed in place, not replaced
    world.workspaces["acme-ws"].members["gil"] = "viewer"
    same_as_deciding_again(world)
    assert "r" not in world.visible("bea", for_search=False) and "r" in world.visible("gil", for_search=False)


def test_a_person_moved_to_another_organization(world):
    world.add_user("zed", "acme")
    world.add_document("d", "acme-ws", "ann", "policy_analysis")
    world.act("d", "ann", "submit", input={"reviewer": ["qa1"]})
    world.act("d", "qa1", "publish", input={"audience": "organization"})
    assert world.visible("zed") == {"d": 1}
    world.users["zed"] = replace(world.users["zed"], org="globex")
    same_as_deciding_again(world)
    assert world.visible("zed") == {}


def test_a_group_given_to_a_person(world):
    world.add_document("r", "acme-ws", "ann", "report")
    world.add_user("zed", "acme")
    assert world.visible("zed", for_search=False) == {}
    world.users["zed"] = replace(world.users["zed"], groups=world.users["qa1"].groups)  # qa1's group has a role in the workspace
    same_as_deciding_again(world)
    assert world.visible("zed", for_search=False) == {"r": 1}


def test_who_a_document_was_opened_to_changed_in_place(world):
    world.add_document("d", "acme-ws", "ann", "policy_analysis", invited=["bea"])
    assert world.visible("bea", for_search=False) == {"d": 1}
    world.documents["d"].invited.discard("bea")
    world.documents["d"].invited.add("cy")
    same_as_deciding_again(world)
    assert world.visible("bea", for_search=False) == {}


def test_a_document_removed_or_put_back_at_an_earlier_history(world):
    world.add_document("d", "acme-ws", "ann", "policy_analysis")
    world.add_document("r", "acme-ws", "ann", "report")
    draft = world.documents["d"].timeline
    world.act("d", "ann", "submit", input={"reviewer": ["qa1"]})
    world.act("d", "qa1", "publish", input={"audience": "public"})
    assert "d" in world.visible("gil")
    world.documents["d"].timeline = draft  # as a reload from an older store would
    same_as_deciding_again(world)
    assert "d" not in world.visible("gil")
    del world.documents["r"]
    same_as_deciding_again(world)


def test_every_call_decides_every_document(world, monkeypatch):
    for i in range(5):
        world.add_document(f"d{i}", "acme-ws", "ann", "policy_analysis")
    calls = []
    real = world_module.accessmod.readable_version_planned
    monkeypatch.setattr(world_module.accessmod, "readable_version_planned", lambda *a, **k: calls.append(1) or real(*a, **k))
    first = world.visible("ann", for_search=False)
    assert len(calls) == 5
    assert world.visible("ann", for_search=False) == first
    assert len(calls) == 10


def test_a_replaced_readable_version_is_used_by_search_too(world):
    """The harness's no-access-control baseline replaces `readable_version` on the world; `visible` must follow it."""
    world.add_document("d", "acme-ws", "ann", "policy_analysis")
    assert world.visible("gil") == {}
    world.readable_version = lambda doc_id, user, *, for_search=False: world.documents[doc_id].timeline.version
    assert world.visible("gil") == {"d": 1}
    del world.readable_version
    assert world.visible("gil") == {}


def test_read_decisions_make_no_list_of_the_people_of_a_workspace(world, monkeypatch):
    world.add_document("d", "acme-ws", "ann", "policy_analysis", invited=["bea"])
    world.add_document("r", "acme-ws", "ann", "report")
    before = {(u, s): world.visible(u, for_search=s) for u in PEOPLE for s in (True, False)}
    made = []
    real = World.members
    monkeypatch.setattr(World, "members", lambda self, ws: (made.append(ws), real(self, ws))[1])
    for user in PEOPLE:
        for for_search in (True, False):
            assert world.visible(user, for_search=for_search) == before[(user, for_search)]
            for doc_id in world.documents:
                world.readable_version(doc_id, user, for_search=for_search)
                world.guidance(doc_id, user)
    assert made == []
    world.act("d", "ann", "submit", input={"reviewer": ["qa1"]})  # an action chooses a reviewer from the people of the workspace
    assert made == ["acme-ws"]
