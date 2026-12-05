"""`World.visible`, the listing and the guidance give, for every person, what deciding each document on its own gives, after every kind of
change; and nothing a call works out is reachable once it has returned.

The decision on its own is `access.readable_version` with the person as the document's workspace sees them and the document's read
context; the guidance on its own is the covering rule's text, else the state's.
"""

from __future__ import annotations

import gc
import weakref
from dataclasses import replace

import pytest

from docflow import Machine
from docflow.access_control.access_policy_engine import access as accessmod
from docflow.access_control.access_policy_engine.access import readable_version, resolve
from docflow.access_control.enforcement import Enforcement
from docflow.stores import world as world_module
from docflow.stores.world import World
from conftest import FIXTURES


@pytest.fixture
def world():
    w = World({n: Machine.load(FIXTURES / f"{n}.yml") for n in ("policy_analysis", "report")})
    for org in ("acme", "globex"):
        w.add_org(org)
    for u, org, unit in (("ann", "acme", "U1"), ("bea", "acme", "U1"), ("cy", "acme", "U2"), ("gil", "globex", "U3"), ("hal", "globex", None), ("ext", None, None)):
        w.add_user(u, org, unit=unit)
    w.add_user("qa1", "acme", groups=("QA team",), unit="U2", positions=("Head",))
    w.add_workspace("acme-ws", "acme", {"ann": "contributor", "bea": "viewer", "cy": "editor"}, {"QA team": "editor"})
    w.add_workspace("globex-ws", "globex", {"gil": "contributor", "hal": "viewer"})
    w.set_release_rights(release_by="anyone", approve_by="anyone")
    return w


def decided_alone(w, user, for_search):
    out = {}
    for doc_id, doc in w.documents.items():
        v = readable_version(doc.timeline, w.person(user, doc.workspace), w.read_context(doc), for_search=for_search)
        if v is not None:
            out[doc_id] = v
    return out


def guidance_alone(w, doc_id, user):
    doc = w.documents[doc_id]
    tl = doc.timeline
    rule = resolve(tl, w.person(user, doc.workspace), w.read_context(doc))
    return tl.machine.guidance_for(tl.state, tl.choices(), rule.guidance if rule else None)


def listed_alone(w, user, workspace=None):
    return [(d, v, w.documents[d].timeline.state, w.documents[d].workflow, guidance_alone(w, d, user))
            for d, v in decided_alone(w, user, False).items() if workspace is None or w.documents[d].workspace == workspace]


def same_everywhere(w):
    e = Enforcement(w)
    for user in w.users:
        for for_search in (True, False):
            assert w.visible(user, for_search=for_search) == decided_alone(w, user, for_search), (user, for_search)
        for ws in (None, *w.workspaces):
            assert e.list_visible(user, ws) == listed_alone(w, user, ws), (user, ws)
        for doc_id in w.documents:
            assert w.guidance(doc_id, user) == guidance_alone(w, doc_id, user), (doc_id, user)
            assert w.readable_version(doc_id, user) == decided_alone(w, user, False).get(doc_id)


def documents(w):
    w.add_document("d", "acme-ws", "ann", "policy_analysis", invited=["bea"])
    w.add_document("e", "acme-ws", "cy", "policy_analysis")
    w.add_document("g", "globex-ws", "gil", "policy_analysis", invited=["ext"])
    w.add_document("r", "acme-ws", "ann", "report")
    w.add_document("s", "globex-ws", "gil", "report")


def test_after_every_step_of_walks(world):
    documents(world)
    same_everywhere(world)
    for doc, actor, action, kw in (
        ("d", "ann", "submit", {"input": {"reviewer": ["qa1"]}}),
        ("d", "ann", "upload", {}),
        ("d", "qa1", "publish", {"input": {"audience": "organization"}}),
        ("e", "cy", "submit", {"input": {"reviewer": ["qa1"]}}),
        ("e", "qa1", "publish", {"input": {"audience": "unit"}}),
        ("d", "ann", "start_update", {}),
        ("d", "ann", "upload", {}),
        ("r", "ann", "submit", {"input": {"reviewers": ["cy"]}}),
        ("r", "cy", "approve", {}),
    ):
        world.act(doc, actor, action, **kw)
        same_everywhere(world)


def test_after_changes_to_who_a_document_was_opened_to_its_owner_and_workspace(world):
    documents(world)
    world.act("d", "ann", "submit", input={"reviewer": ["qa1"]})
    world.invite("e", "gil")
    same_everywhere(world)
    world.documents["d"].invited.discard("bea")
    world.documents["g"].invited.add("hal")
    same_everywhere(world)
    world.documents["e"].owner = "bea"
    same_everywhere(world)
    world.documents["r"].workspace = "globex-ws"
    world.documents["d"].unit = "U3"
    same_everywhere(world)


def test_after_changes_to_a_person(world):
    documents(world)
    world.act("e", "cy", "submit", input={"reviewer": ["qa1"]})
    world.act("e", "qa1", "publish", input={"audience": "public"})
    world.workspaces["acme-ws"].members["bea"] = "editor"
    del world.workspaces["acme-ws"].members["cy"]
    same_everywhere(world)
    world.users["hal"] = replace(world.users["hal"], unit="U1", org="acme")
    world.users["ext"] = replace(world.users["ext"], groups=("qa team",))
    world.users["gil"] = replace(world.users["gil"], positions=("head",), org_admin=True, attrs={"clearance": "high"})
    same_everywhere(world)
    world.add_user("zed", "acme", unit="U2")
    world.workspaces["globex-ws"].group_roles["qa team"] = "viewer"
    same_everywhere(world)


def test_after_a_released_edit_of_a_workflow(world):
    documents(world)
    world.act("d", "ann", "submit", input={"reviewer": ["qa1"]})
    world.act("d", "qa1", "publish", input={"audience": "unit"})
    same_everywhere(world)
    text = world.released["policy_analysis"]["text"]
    edited = text.replace("      - when: { audience: unit }\n        who: public\n        role: none\n        serve: nothing\n",
                          "      - when: { audience: unit }\n        who: public\n        role: viewer\n        serve: latest\n")
    assert edited != text
    report = world.release("policy_analysis", by="ann", text=edited)
    assert report["status"] == "pending"
    world.approve_release("policy_analysis", report["release_id"], by="bea", text_sha=report["sha256"])
    assert world.workflows["policy_analysis"].source == edited
    same_everywhere(world)


def test_after_documents_are_removed_added_or_put_back(world):
    documents(world)
    draft = world.documents["d"].timeline
    world.act("d", "ann", "submit", input={"reviewer": ["qa1"]})
    world.act("d", "qa1", "publish", input={"audience": "public"})
    same_everywhere(world)
    world.documents["d"].timeline = draft
    del world.documents["s"]
    same_everywhere(world)
    world.add_document("n", "globex-ws", "hal", "report", invited=["ann"])
    same_everywhere(world)


def test_a_replaced_guidance_is_asked_by_the_listing(world):
    documents(world)
    world.guidance = lambda doc_id, user=None: f"note for {doc_id}"
    assert all(row[4] == f"note for {row[0]}" for row in Enforcement(world).list_visible("ann"))
    del world.guidance
    assert Enforcement(world).list_visible("ann") == listed_alone(world, "ann")


class _Plan(list):
    """A plan that can be watched for being freed."""


def test_nothing_a_call_works_out_survives_it(world, monkeypatch):
    documents(world)
    world.act("d", "ann", "submit", input={"reviewer": ["qa1"]})
    e = Enforcement(world)
    plans, persons = [], []
    real_plan, real_person = accessmod.plan_for, World.person

    def watched_plan(rules, person):
        made = _Plan(real_plan(rules, person))
        plans.append(weakref.ref(made))
        return made

    def watched_person(self, user, ws):
        made = real_person(self, user, ws)
        persons.append(weakref.ref(made))
        return made

    monkeypatch.setattr(accessmod, "plan_for", watched_plan)
    monkeypatch.setattr(World, "person", watched_person)
    world_attrs, enforcement_attrs = dict(vars(world)), {k: v for k, v in vars(e).items() if k != "log"}
    module_attrs = {m.__name__: dict(vars(m)) for m in (accessmod, world_module)}
    first = {u: (world.visible(u), world.visible(u, for_search=False), e.list_visible(u)) for u in world.users}
    gc.collect()
    assert plans and persons
    assert [r for r in plans if r() is not None] == []
    assert [r for r in persons if r() is not None] == []
    assert vars(world) == world_attrs and {k: v for k, v in vars(e).items() if k != "log"} == enforcement_attrs
    assert {m.__name__: dict(vars(m)) for m in (accessmod, world_module)} == module_attrs
    made_before = len(plans)
    second = {u: (world.visible(u), world.visible(u, for_search=False), e.list_visible(u)) for u in world.users}
    assert second == first and len(plans) == 2 * made_before  # every call makes its plans again
