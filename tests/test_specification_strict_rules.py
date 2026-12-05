"""Rules of the specification the engine enforces strictly, on the in-memory repository and on PostgreSQL (one
connection, and a pool for reads), with the separately written oracle where it decides the same thing:

- an access rule says which version it serves: a workflow text with a rule without `serve` is not a valid workflow (refused when loaded, and a
  release of it is refused);
- an action takes only the slots its `assign` and the options its `choose` declare (and, for a signature step, the signature): another input key is
  refused as `assignment_invalid`, as at creation, and nothing is recorded;
- a release or a rollback of the version in force is refused: nothing is swapped and no accepted entry is logged;
- a release-rights grant refuses the terms that cover people only through a document, and accepts `anyone`, `everyone` and `org_admin`.
"""

import pytest
import yaml

from docflow import InvalidWorkflow, Machine, Refused
from docflow.stores.workflow_releases import sha256_text
from docflow.stores.world import World
from docflow.stores.world_store import WriteThrough, load_world
from evalkit.oracle.doc import Cast, Doc
from evalkit.oracle.policy import InvalidPolicy, Loader, from_dict
from conftest import WORKFLOWS
from test_repository import h  # noqa: F401  (the repository fixture, on both implementations)
from test_workflow_release import SIMPLE, TEXT, WIDER, go_live, people, provider, simple_world

NO_SERVE = TEXT[SIMPLE].replace("      - { who: author, serve: latest, find: latest }", "      - { who: author, find: latest }")
assert NO_SERVE != TEXT[SIMPLE]


# ── `serve` is required ──

def test_a_rule_without_serve_is_not_a_valid_workflow_for_the_engine_or_the_oracle():
    with pytest.raises(InvalidWorkflow, match="serve"):
        Machine.from_text(NO_SERVE)
    with pytest.raises(InvalidPolicy, match="serve"):
        from_dict(yaml.load(NO_SERVE, Loader=Loader))
    Machine.from_text(TEXT[SIMPLE])  # the file as released has `serve` on every rule


def test_every_workflow_file_of_the_paper_gives_serve_on_every_rule():
    for path in sorted(WORKFLOWS.glob("*.yml")):
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=Loader)
        for state, spec in raw["states"].items():
            assert all("serve" in rule for rule in (spec or {}).get("access") or []), (path.name, state)


def test_a_release_of_a_text_with_a_rule_without_serve_is_refused(h):  # noqa: F811
    world = simple_world(WriteThrough(h.repo, provider))
    before = world.workflow_sha(SIMPLE)
    report = world.release(SIMPLE, by="a", text=NO_SERVE)
    assert report["status"] == "refused" and any("serve" in r for r in report["reasons"])
    assert world.workflow_sha(SIMPLE) == before == load_world(h.repo).workflow_sha(SIMPLE)


# ── an action takes only the input it declares ──

def test_an_undeclared_input_key_is_refused_and_nothing_is_recorded(h):  # noqa: F811
    world = simple_world(WriteThrough(h.repo, provider))
    before = world.documents["d1"].timeline.entries
    with pytest.raises(Refused) as r:
        world.act("d1", "a", "mark_finalized", input={"reviewer": ["b"]})  # mark_finalized assigns nobody and chooses nothing
    assert r.value.reason == "assignment_invalid" and r.value.detail["name"] == "reviewer"
    assert world.documents["d1"].timeline.entries == before == load_world(h.repo).documents["d1"].timeline.entries
    world.act("d1", "a", "mark_finalized", input={})
    assert world.state_of("d1") == "finalized" == load_world(h.repo).state_of("d1")


KA = (WORKFLOWS / "knowledge_asset.yml").read_text(encoding="utf-8")
KA_PEOPLE = {"ann": {"org": "O", "unit": "U1"}, "km": {"org": "O", "unit": "U1", "groups": ["knowledge management"]},
             **{f"c{i}": {"org": "O", "unit": "U1", "groups": ["committee"]} for i in range(1, 4)}}


def test_a_declared_slot_and_choice_pass_and_an_extra_key_beside_them_is_refused_by_engine_and_oracle():
    """set_level assigns `readers` and chooses `level`: those two pass; a third key beside them is refused, in the engine and in the oracle alike."""
    w = World({"ka": Machine.from_text(KA)})
    w.add_org("O")
    for pid, p in KA_PEOPLE.items():
        w.add_user(pid, org=p["org"], groups=p.get("groups", ()), unit=p["unit"])
    w.add_workspace("W", "O")
    w.add_document("d", "W", "ann", "ka")
    od = Doc.create(from_dict(yaml.load(KA, Loader=Loader)), Cast.from_people(KA_PEOPLE), {"org": "O", "members": {}, "group_roles": {}}, "O", "d", "ann", "ann")
    for who, action, inp in (("ann", "submit", {}), ("km", "form_committee", {"committee": ["c1", "c2", "c3"]})):
        w.act("d", who, action, input=inp)
        assert od.apply(who, action, inp).allowed
    extra = {"level": "unit", "readers": [], "audience": "public"}
    with pytest.raises(Refused) as r:
        w.act("d", "c1", "set_level", input=dict(extra))
    assert r.value.reason == "assignment_invalid"  # the engine's reason; engine and oracle are compared by status only (both refuse)
    assert not od.decide("c1", "set_level", dict(extra)).allowed
    ok = {"level": "unit", "readers": []}
    w.act("d", "c1", "set_level", input=dict(ok))
    assert od.apply("c1", "set_level", dict(ok)).allowed and w.documents["d"].timeline.choices()["level"] == od.choices["level"] == "unit"


# ── a release or rollback of the version in force ──

def test_a_rollback_or_release_of_the_version_in_force_is_refused_with_no_swap_and_no_accepted_entry(h):  # noqa: F811
    world = simple_world(WriteThrough(h.repo, provider))
    old = world.workflow_sha(SIMPLE)
    assert go_live(world, SIMPLE, text=WIDER)["accepted"]
    current = sha256_text(WIDER)
    assert world.workflow_sha(SIMPLE) == current
    machine, log = world.workflows[SIMPLE], len(world.release_log)
    for kw in ({"sha": current}, {"text": WIDER}):
        report = world.release(SIMPLE, by="a", **kw)
        assert report["status"] == "refused" and any("in force" in r for r in report["reasons"]), kw
    assert world.workflows[SIMPLE] is machine and world.workflow_sha(SIMPLE) == current
    assert [(e["status"], e["accepted"]) for e in world.release_log[log:]] == [("refused", False), ("refused", False)]
    stored = load_world(h.repo)
    assert stored.workflow_sha(SIMPLE) == current and [e["accepted"] for e in stored.release_log[log:]] == [False, False]
    # a rollback to an earlier version still goes through
    assert go_live(world, SIMPLE, sha=old)["accepted"] and world.workflow_sha(SIMPLE) == old


# ── who may be granted the rights ──

BY_A_DOCUMENT = ["author", "invited", "organization", "unit", "public", {"role": "editor"}, {"assigned": "reviewer"}, {"same": {"unit": "unit"}}]


@pytest.mark.parametrize("term", BY_A_DOCUMENT, ids=lambda t: t if isinstance(t, str) else next(iter(t)))
def test_a_grant_with_a_term_that_needs_a_document_is_refused(term):
    w = World({SIMPLE: Machine.from_text(TEXT[SIMPLE])})
    people(w)
    for grant in ({"release_by": [term], "approve_by": "anyone"}, {"release_by": "anyone", "approve_by": [term]}):
        with pytest.raises(ValueError):
            w.set_release_rights(**grant)


@pytest.mark.parametrize("term", ["anyone", "everyone", "org_admin"])
def test_anyone_everyone_and_org_admin_are_accepted_in_a_grant(term):
    w = World({SIMPLE: Machine.from_text(TEXT[SIMPLE])})
    people(w)
    w.set_release_rights(release_by=term, approve_by=term)
