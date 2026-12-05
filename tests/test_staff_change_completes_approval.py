"""Approvals and a staff change in the middle of a round (workflows/language_reference.txt, rules `counted people`, `refusals`, `staff changes`).

A part given in a round stays valid after its giver moves: the votes are everyone who gave a part, and the people asked are everyone `by`
covers now together with everyone who has voted in the round. `all` and `majority` need at least one part. When a staff change leaves an
action of a waiting round met, the engine completes it with no person acting, in the same change, and records its own history entry
("completed", action, the voters, "staff_change"). Every step is taken by the world and by the separately written oracle
(eval/evalkit/oracle), and both must give the same answer and the same history. On the in-memory repository and on PostgreSQL (one
connection, and a pool for reads), and for the rules alone in a world with no repository.
"""

import pytest
import yaml

from docflow import Machine, Refused
from docflow.access_control.access_policy_engine import requirements
from docflow.stores.state_history import Timeline
from docflow.stores.world import World
from docflow.stores.world_store import WriteThrough, load_world, open_world, release_all_first_versions
from docflow.support.model import Context
from evalkit.oracle.doc import Cast, Doc
from evalkit.oracle.policy import Loader, from_dict
from conftest import WORKFLOWS
from test_repository import h  # noqa: F401  (the repository fixture, on both implementations)
from test_workflow_release import provider

RELEASERS = {"rel1": {"org": "O", "unit": "R"}, "rel2": {"org": "O", "unit": "R"}}  # who makes and approves the first release (not voters)

HEADS = """
name: The heads of the unit approve
initial: review
default_access: deny
states:
  review:
    access:
      - { who: unit, serve: latest, find: latest }
    on:
      approve: { to: done, by: { all: [{ position: head }, unit] }, requires: { type: approval, pass: all } }
  done:
    access:
      - { who: unit, serve: latest, find: latest }
    on: {}
"""

EDITORS = """
name: The editors of the workspace approve
initial: review
default_access: deny
states:
  review:
    access:
      - { who: everyone, serve: latest, find: latest }
    on:
      approve: { to: done, by: { role: editor }, requires: { type: approval, pass: all } }
  done:
    access:
      - { who: everyone, serve: latest, find: latest }
    on: {}
"""

CARD7 = (WORKFLOWS / "card7_official_document.yml").read_text(encoding="utf-8")
KA = (WORKFLOWS / "knowledge_asset.yml").read_text(encoding="utf-8")
# the same workflows with the approvers also held to a place a staff change can take them out of: the author's unit, the committee group
CARD7_UNIT = CARD7.replace("approve: { to: approved, by: { assigned: approvers },", "approve: { to: approved, by: { all: [{ assigned: approvers }, unit] },")
KA_GROUP = (KA.replace("      approve:\n        to: disseminated\n        by: { assigned: committee }", "      approve:\n        to: disseminated\n        by: { all: [{ assigned: committee }, { group: committee }] }")
            .replace("request_changes: { to: working, by: { assigned: committee },", "request_changes: { to: working, by: { all: [{ assigned: committee }, { group: committee }] },"))
assert CARD7_UNIT != CARD7 and KA_GROUP.count("{ assigned: committee }, { group: committee }] }") == KA.count("{ assigned: committee }, { group: committee }] }") + 2


def heads(n, need="all", extra=()):
    people = {"lead": {"org": "O", "unit": "U"}, **{f"h{i}": {"org": "O", "unit": "U", "positions": ["head"]} for i in range(1, n + 1)}}
    people.update({p: {"org": "O", "unit": "U", "positions": ["staff"]} for p in extra})
    return HEADS.replace("pass: all", f"pass: {need}"), people


class Pair:
    """One document in a world (with the repository `h`, or none) and in the oracle; every step is taken by both."""

    def __init__(self, text, people, *, h=None, owner="lead", members=None, assign=None, attrs=None):  # noqa: F811
        self.h, self.people = h, {**people, **RELEASERS}
        self.w = World({"w": Machine.from_text(text)}, WriteThrough(h.repo, provider) if h is not None else None)
        self.w.set_release_rights(release_by="anyone", approve_by="anyone")
        self.w.add_org("O")
        for pid, p in self.people.items():
            self.w.add_user(pid, org=p.get("org"), groups=p.get("groups", ()), unit=p.get("unit"), positions=p.get("positions", ()))
        self.w.add_workspace("W", "O", members=dict(members or {}))
        if h is not None:
            release_all_first_versions(self.w, by="rel1", approved_by="rel2")
        self.w.add_document("d", "W", owner, "w", assign=assign, attrs=attrs)
        self.od = Doc.create(from_dict(yaml.load(text, Loader=Loader)), Cast.from_people(self.people), {"org": "O", "members": dict(members or {}), "group_roles": {}},
                             "O", "d", owner, owner, assign, attrs)
        assert isinstance(self.od, Doc), self.od
        self.check()

    @property
    def timeline(self):
        return self.w.documents["d"].timeline

    @property
    def state(self):
        return self.timeline.state

    def check(self):
        engine = [e[:3] if e[0] == "evidence" else e for e in self.timeline.entries]
        assert engine == self.od.entries
        if self.h is not None:  # the repository holds exactly what the live world holds
            loaded = load_world(self.h.repo).documents["d"]
            assert loaded.timeline.entries == self.timeline.entries and loaded.actors == self.w.documents["d"].actors

    def act(self, pid, action, inp=None):
        """The reason of the refusal, or None when the step is taken."""
        want = self.od.apply(pid, action, dict(inp or {}))
        try:
            self.w.act("d", pid, action, input=dict(inp or {}))
            got = None
        except Refused as r:
            got = r.reason
        assert got == want.reason, (pid, action, got, want.reason)
        self.check()
        return got

    def move(self, pid, **changes):
        u = self.w.users[pid]
        self.w.add_user(pid, org=u.org, groups=changes.get("groups", u.groups), org_admin=u.org_admin, unit=changes.get("unit", u.unit),
                        positions=changes.get("positions", u.positions), attrs=u.attrs)
        self.od.move(pid, **changes)
        self.check()

    def join(self, pid, **p):
        self.w.add_user(pid, org="O", groups=p.get("groups", ()), unit=p.get("unit"), positions=p.get("positions", ()))
        self.od.cast.update(Cast.from_people({pid: {"org": "O", **p}}))
        self.check()

    def roles(self, members):
        self.w.add_workspace("W", "O", members=dict(members))
        self.od.set_workspace(members)
        self.check()

    def completed(self):
        return [e for e in self.timeline.entries if e[0] == "completed"]


@pytest.fixture(params=["none", "store"])
def where(request, h):  # noqa: F811
    """The repository to write through to: none (the rules alone), or the store `h` (memory, postgres, postgres_pool)."""
    return None if request.param == "none" else h


# ── which votes count ──

def test_the_floor_all_and_majority_need_at_least_one_part():
    approval = requirements.types()["approval"]
    for need in ("all", "majority"):
        assert approval.needed({"type": "approval", "pass": need}, Context(asked=0)) == 1
    assert approval.needed({"type": "approval", "pass": "all"}, Context(asked=3)) == 3
    assert approval.needed({"type": "approval", "pass": "majority"}, Context(asked=4)) == 3
    assert requirements.count_parts(["a", "b"], {"b", "c"}) == (["a", "b"], 3)  # the union of the two sets, not a sum
    assert requirements.count_parts(["a", "b"], set()) == ([], 0)  # `by` covers nobody now: no part counts
    assert requirements.count_parts(["a"], set(), people_known=False) == (["a"], 1)  # no known people at all: nothing to compare with


def test_a_director_who_voted_and_moved_still_counts_and_is_still_asked(where):
    """`pass: all`, D1, D2, D3: D1 approves and leaves the position; after D2 asked is 3 and given 2, not met; D3 meets it."""
    p = Pair(*heads(3), h=where)
    assert p.act("h1", "approve") is None
    p.move("h1", positions=["staff"])
    assert p.state == "review" and p.completed() == []
    assert p.act("h1", "approve") == "not_permitted"
    assert p.act("h2", "approve") is None and p.state == "review"
    assert p.act("h3", "approve") is None and p.state == "done"
    assert p.completed() == []


def test_majority_of_five_a_voter_leaves_the_vote_counts_and_five_are_asked(where):
    p = Pair(*heads(5, "majority"), h=where)
    assert [p.act("h1", "approve"), p.act("h2", "approve")] == [None, None]
    p.move("h1", unit="U2")
    assert p.state == "review" and p.completed() == []  # 2 of 5 asked, 3 needed
    assert p.act("h3", "approve") is None and p.state == "done"  # h1, h2, h3: 3 of 5


# ── a staff change that leaves the round met ──

@pytest.mark.parametrize("away", [{"unit": "U2"}, {"positions": ["staff"]}])
def test_a_non_voter_leaves_and_the_waiting_approval_is_completed_naming_the_voters(where, away):
    p = Pair(*heads(3), h=where)
    assert [p.act("h1", "approve"), p.act("h2", "approve")] == [None, None] and p.state == "review"
    p.move("h3", **away)
    assert p.state == "done"
    assert p.timeline.entries[-2:] == (("completed", "approve", ("h1", "h2"), "staff_change"), ("state", "done"))
    assert p.w.documents["d"].actors[-2:] == ["completed:staff_change"] * 2
    assert p.w.log[-1]["kind"] == "state_change" and p.w.log[-1]["trigger"] == "staff_change"
    assert p.act("h1", "approve") == "not_accepted"  # done takes no approval


def test_majority_a_non_voter_leaves_and_asked_drops(where):
    p = Pair(*heads(4, "majority"), h=where)  # 4 asked: 3 needed
    assert [p.act("h1", "approve"), p.act("h2", "approve")] == [None, None] and p.state == "review"
    p.move("h4", unit="U2")  # 3 asked: 2 needed
    assert p.state == "done" and p.completed() == [("completed", "approve", ("h1", "h2"), "staff_change")]


def test_everyone_asked_leaves_before_anyone_votes_and_nothing_completes(where):
    p = Pair(*heads(3), h=where)
    for head in ("h1", "h2", "h3"):
        p.move(head, unit="U2")
    assert p.state == "review" and p.completed() == []
    assert p.act("h1", "approve") == "not_permitted"


def test_a_workspace_role_change_is_a_staff_change(where):
    people = {"lead": {"org": "O", "unit": "U"}, **{e: {"org": "O", "unit": "U"} for e in ("e1", "e2", "e3")}}
    members = {"lead": "contributor", "e1": "editor", "e2": "editor", "e3": "editor"}
    p = Pair(EDITORS, people, h=where, members=members)
    assert [p.act("e1", "approve"), p.act("e2", "approve")] == [None, None] and p.state == "review"
    p.roles({**members, "e3": "viewer"})
    assert p.state == "done" and p.completed() == [("completed", "approve", ("e1", "e2"), "staff_change")]


@pytest.mark.parametrize("arrives", ["new", "promoted"])
def test_a_member_who_joins_mid_round_is_waited_for(where, arrives):
    p = Pair(*heads(2, extra=["s1"]), h=where)
    assert p.act("h1", "approve") is None
    if arrives == "new":
        p.join("h9", unit="U", positions=["head"])
        newcomer = "h9"
    else:
        p.move("s1", positions=["head"])
        newcomer = "s1"
    assert p.act("h2", "approve") is None and p.state == "review" and p.completed() == []
    assert p.act(newcomer, "approve") is None and p.state == "done"


# ── a repeated vote ──

def test_the_same_vote_again_is_already_given(where):
    p = Pair(*heads(3), h=where)
    assert p.act("h1", "approve") is None
    assert p.act("h1", "approve") == "already_given"


def test_a_met_round_that_is_left_for_a_person_still_refuses_a_repeated_vote(where):
    """The action makes a choice, which the parts given do not record: a staff change that leaves it met does not complete it (the world's log
    says why), and a voter's vote again, which would now meet it, is refused as `already_given`."""
    text, people = heads(3)
    text = text.replace("requires: { type: approval, pass: all } }", "requires: { type: approval, pass: all }, choose: { note: [ok] } }")
    p = Pair(text, people, h=where)
    assert [p.act("h1", "approve", {"note": "ok"}), p.act("h2", "approve", {"note": "ok"})] == [None, None]
    p.move("h3", unit="U2")
    assert p.state == "review" and p.completed() == []
    assert p.w.log[-1]["kind"] == "not_completed" and p.w.log[-1]["action"] == "approve" and p.od.not_completed[-1][0] == "approve"
    assert p.act("h1", "approve", {"note": "ok"}) == "already_given"
    assert p.act("h2", "approve", {"note": "ok"}) == "already_given"
    assert p.state == "review"


# ── the workflows of the paper ──

CARD7_PEOPLE = {"au": {"org": "O", "unit": "U1"}, "sg": {"org": "O", "unit": "U1"}, **{f"ap{i}": {"org": "O", "unit": "U1"} for i in (1, 2, 3)}}
CARD7_DOC = {"owner": "au", "assign": {"approvers": ["ap1", "ap2", "ap3"], "signer": ["sg"]},
             "attrs": {"secrecy": "B", "recipient_post": "head", "recipient_unit": "U2"}}


@pytest.mark.parametrize("text, completes", [(CARD7, False), (CARD7_UNIT, True)], ids=["card7", "card7_approvers_in_the_unit"])
def test_card7_approvers(where, text, completes):
    """The approvers of card 7 are named (`assigned: approvers`): a move to another unit keeps them asked, and nothing completes. With the
    approvers also held to the document's unit, the move takes the third out, and the approval of the two others is completed."""
    p = Pair(text, CARD7_PEOPLE, h=where, **CARD7_DOC)
    assert p.act("au", "submit") is None
    assert [p.act("ap1", "approve"), p.act("ap2", "approve")] == [None, None] and p.state == "under_approval"
    p.move("ap3", unit="U3")
    if completes:
        assert p.state == "approved" and p.completed() == [("completed", "approve", ("ap1", "ap2"), "staff_change")]
    else:
        assert p.state == "under_approval" and p.completed() == []
        assert p.act("ap3", "approve") is None and p.state == "approved"


KA_PEOPLE = {"ann": {"org": "O", "unit": "U1"}, "km": {"org": "O", "unit": "U1", "groups": ["knowledge management"]},
             **{f"c{i}": {"org": "O", "unit": "U1", "groups": ["committee"]} for i in range(1, 6)}}


@pytest.mark.parametrize("text, completes", [(KA, False), (KA_GROUP, True)], ids=["knowledge_asset", "knowledge_asset_committee_in_the_group"])
def test_knowledge_asset_committee(where, text, completes):
    """A committee of five votes by majority between approve and request_changes: two approve, one asks for changes, and two who have not
    voted leave the committee group. Under the paper's workflow they stay named, so still asked; with the committee also held to the group,
    three are asked, two are needed, and the approval is completed (the vote for the other side does not count towards it)."""
    p = Pair(text, KA_PEOPLE, h=where, owner="ann")
    assert p.act("ann", "submit") is None
    assert p.act("km", "form_committee", {"committee": ["c1", "c2", "c3", "c4", "c5"]}) is None
    assert p.act("c1", "set_level", {"level": "unit", "readers": []}) is None
    assert [p.act("c1", "approve"), p.act("c2", "approve"), p.act("c3", "request_changes")] == [None, None, None]
    p.move("c4", groups=[])
    assert p.state == "quality_assurance" and p.completed() == []  # 4 asked: 3 needed
    p.move("c5", groups=[])
    if completes:
        assert p.state == "disseminated" and p.completed() == [("completed", "approve", ("c1", "c2"), "staff_change")]
    else:
        assert p.state == "quality_assurance" and p.completed() == []
        assert p.act("c4", "approve") is None and p.state == "disseminated"


# ── kept, and made in one change with the staff change ──

def test_a_restart_after_the_completion_holds_it(h):  # noqa: F811
    p = Pair(*heads(3), h=h)
    assert [p.act("h1", "approve"), p.act("h2", "approve")] == [None, None]
    p.move("h3", unit="U2")
    assert p.state == "done"
    again = open_world(h.repo, content=provider, release_by="anyone", approve_by="anyone")
    doc = again.documents["d"]
    assert doc.timeline.entries == p.timeline.entries and doc.timeline.state == "done"
    assert doc.timeline.entries[-2] == ("completed", "approve", ("h1", "h2"), "staff_change")
    assert doc.actors[-2:] == ["completed:staff_change"] * 2 and again.users["h3"].unit == "U2"
    with pytest.raises(Refused) as r:
        again.act("d", "h1", "approve")
    assert r.value.reason == "not_accepted"
    again.add_user("h3", org="O", unit="U", positions=("head",))  # moved back: no round is waiting, nothing changes
    assert again.documents["d"].timeline.entries == p.timeline.entries


def test_a_completion_that_fails_leaves_the_staff_change_unmade(where, monkeypatch):
    p = Pair(*heads(3), h=where)
    assert [p.act("h1", "approve"), p.act("h2", "approve")] == [None, None]
    before = p.timeline.entries

    def broken(self, ctx):
        raise RuntimeError("the completion fails")

    monkeypatch.setattr(Timeline, "complete_after_staff_change", broken)
    with pytest.raises(RuntimeError):
        p.w.add_user("h3", org="O", unit="U2", positions=("head",))
    assert p.w.users["h3"].unit == "U" and p.timeline.entries == before
    if where is not None:
        loaded = load_world(where.repo)
        assert loaded.users["h3"].unit == "U" and loaded.documents["d"].timeline.entries == before


def test_a_write_that_fails_makes_neither_the_staff_change_nor_the_completion(h, monkeypatch):  # noqa: F811
    p = Pair(*heads(3), h=h)
    assert [p.act("h1", "approve"), p.act("h2", "approve")] == [None, None]
    before = p.timeline.entries

    def broken(*a, **k):
        raise OSError("the repository cannot be written")

    monkeypatch.setattr(h.repo, "append_event", broken)
    with pytest.raises(OSError):
        p.w.add_user("h3", org="O", unit="U2", positions=("head",))
    monkeypatch.undo()
    assert p.w.users["h3"].unit == "U" and p.timeline.entries == before and p.state == "review"
    loaded = load_world(h.repo)
    assert loaded.users["h3"].unit == "U" and loaded.documents["d"].timeline.entries == before


# ── `by` covering nobody now: never met ──

@pytest.mark.parametrize("need", ["all", "majority"])
def test_with_every_approver_gone_after_a_vote_nothing_is_met(where, need):
    p = Pair(*heads(3, need), h=where)
    assert p.act("h1", "approve") is None
    for head in ("h1", "h2", "h3"):  # the voter first, then the two who did not vote
        p.move(head, positions=["staff"])
        assert p.state == "review" and p.completed() == []
    assert [p.act(h, "approve") for h in ("h1", "h2", "h3")] == ["not_permitted"] * 3


@pytest.mark.parametrize("arrives", ["new", "promoted"])
def test_a_new_approver_arrives_and_votes_and_the_usual_count_meets_it(where, arrives):
    """`pass: all`: h1 votes, every head leaves; a head arrives. The people asked are the newcomer and h1, whose vote stays valid: the
    newcomer's vote makes two of two."""
    p = Pair(*heads(3, extra=["s1"]), h=where)
    assert p.act("h1", "approve") is None
    for head in ("h1", "h2", "h3"):
        p.move(head, unit="U2")
    if arrives == "new":
        p.join("h9", unit="U", positions=["head"])
        newcomer = "h9"
    else:
        p.move("s1", positions=["head"])
        newcomer = "s1"
    assert p.state == "review" and p.completed() == []  # one part of two
    assert p.act(newcomer, "approve") is None and p.state == "done"
    assert p.completed() == []  # met by a vote, not after a staff change


def test_voters_who_leave_their_position_during_a_round():
    """Voters who leave their position during a round, with what each step must give."""
    # 1. pass: all, three heads; h1 approves, then every head leaves the position: nothing completes
    p = Pair(*heads(3))
    assert p.act("h1", "approve") is None
    for head in ("h1", "h2", "h3"):
        p.move(head, positions=["staff"])
        assert p.state == "review" and p.completed() == []
    # 2. pass: majority, five heads; h1 and h2 approve; h1..h4 leave: with h5 still asked, 3 are asked and the 2 votes meet it
    p = Pair(*heads(5, "majority"))
    assert p.act("h1", "approve") is None and p.act("h2", "approve") is None
    for head in ("h1", "h2", "h3"):
        p.move(head, unit="U2")
        assert p.state == "review"
    p.move("h4", unit="U2")
    assert p.state == "done" and p.completed() == [("completed", "approve", ("h1", "h2"), "staff_change")]
    # 3. an action that makes a choice, met after a staff change: not completed, and nobody can complete it
    text, people = heads(3)
    text = text.replace("requires: { type: approval, pass: all } }", "requires: { type: approval, pass: all }, choose: { note: [ok] } }")
    p = Pair(text, people)
    assert p.act("h1", "approve", {"note": "ok"}) is None and p.act("h2", "approve", {"note": "ok"}) is None
    p.move("h3", unit="U2")
    assert p.state == "review" and p.completed() == []
    assert [p.act(x, "approve", {"note": "ok"}) for x in ("h1", "h2", "h3", "lead")] == ["already_given", "already_given", "not_permitted", "not_permitted"]
