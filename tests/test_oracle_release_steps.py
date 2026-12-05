"""The oracle's release steps (eval/evalkit/oracle/release_steps.py) on hand-written cases. Each case quotes the sentence of the
specification it rests on: the language reference, or the specification. Where the
specification is silent, the cases follow the readings stated in `release_steps.QUESTIONS` (RS1 to RS6); the reopened readings are tested with the flags."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

from evalkit.oracle.doc import Cast, Doc, Person
from evalkit.oracle.policy import Loader, from_dict
from evalkit.oracle.release_steps import (
    ACCEPTED, EXPIRED, PENDING, REFUSED, UNDETERMINED, Act, Diverged, Reload, ReleaseWorld, Rights, StepAssumptions, conforms, dry_run,
    either_order, serial_orders, Stored,
)
from evalkit.oracle.releases import Approve, Release, Rollback, digest

ROOT = Path(__file__).parent.parent
T0 = datetime(2026, 1, 5, 9, 0)
W = "memo"

BASE = """\
name: memo
initial: draft
attributes:
  level: { values: [A, B] }
create:
  by: { role: editor }
  set: [level]
states:
  draft:
    guidance: "Draft."
    access:
      - { who: author, serve: latest }
    on:
      upload: { to: draft, by: author }
      submit: { to: review, by: author }
  review:
    guidance: "Under review."
    access:
      - { who: author, serve: latest }
      - { who: { role: editor }, serve: latest }
    on:
      upload: { to: review, by: author }
      approve: { to: done, by: { role: editor }, requires: { type: approval, pass: all } }
      return: { to: draft, by: { role: editor } }
  done:
    access:
      - { who: everyone, serve: latest }
    on:
      publish: { to: published, event: promulgated }
  published:
    access:
      - { who: everyone, serve: latest }
    on:
      archive: { to: archived, by: { role: editor } }
  archived:
    access:
      - { who: everyone, serve: latest }
    on: {}
"""


def edit(old: str, new: str, text: str = BASE) -> str:
    assert old in text, old
    return text.replace(old, new)


GUIDANCE = edit('"Draft."', '"Draft, not for use."')
THIRD = edit('"Under review."', '"Under review by the editors."')
NO_REVIEW = BASE.replace("review", "check")
APPROVE_ANY = edit("pass: all", "pass: any")
WIDER = edit("      - { who: author, serve: latest }\n    on:\n      upload: { to: draft",
             "      - { who: author, serve: latest }\n      - { who: { role: editor }, serve: latest }\n    on:\n      upload: { to: draft")
LAYOUT = edit("initial: draft\n", "initial: draft   # where a memo starts\n")

KNOWN = ("ben", "cy", "dee", "fay")  # the people who release and approve
CAST = {"ana": {"org": "O", "unit": "U"}, "e1": {"org": "O", "unit": "U"}, "e2": {"org": "O", "unit": "U"}}
WS = {"org": "O", "members": {"e1": "editor", "e2": "editor"}}
DIRECTORY = {"fay": Person("fay", "O", "U", (), ("director",))}  # Dir: fay holds the position director


def at(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def world(release=KNOWN, approve=KNOWN, text=BASE, docs=("d1",), **step_assume) -> ReleaseWorld:
    """A world with `text` in force (released by ben, approved by cy) and documents in draft, authored by ana."""
    w = ReleaseWorld(known=KNOWN + tuple(CAST), release_rights=("ben",), approve_rights=("cy",), step_assume=StepAssumptions(**step_assume),
                     directory=dict(DIRECTORY))
    v = w.step(Release("ben", W, text, at(0), id="first"))
    assert v.status == PENDING, v
    assert w.step(Approve("cy", W, "first", digest(text), at(0.1))).status == ACCEPTED
    assert w.step(Rights(release=tuple(release), approve=tuple(approve))).status == ACCEPTED  # the specification, Grant rights
    cast = Cast.from_people(CAST)
    for i in docs:
        d = Doc.create(from_dict(yaml.load(text, Loader=Loader)), cast, WS, "O", i, "ana", "e1", None, {"level": "A"})
        assert isinstance(d, Doc)
        w.add(W, d)
    return w


def to_review(w: ReleaseWorld, doc="d1", parts=()) -> None:
    assert w.step(Act("ana", doc, "submit")).status == ACCEPTED
    for p in parts:
        assert w.step(Act(p, doc, "approve")).status == ACCEPTED
    assert w.docs[doc].state == "review"


def by_order(outcomes):
    return {o.order: o for o in outcomes}


# ── 1. rules read again from storage between a release's check and its commit ──


def test_reloading_the_rules_in_force_changes_nothing():
    # the specification: "A saved workflow file is only staged until it is released; a restart loads the released version, and the rules in force are checked against the released text before every write."
    w = world()
    p = w.step(Release("dee", W, GUIDANCE, at(1)))
    assert p.status == PENDING
    outs = by_order(either_order(w, Approve("fay", W, p.verdict.release, digest(GUIDANCE), at(2)), Reload(W)))
    for o in outs.values():
        assert [a.status for a in o.answers if a.reasons != ("same_rules",)] == [ACCEPTED]
        assert o.state["in_force"] == {W: digest(GUIDANCE)} and o.state["diverged"] == {}
    assert outs["between_first"].state == outs["step_first"].state


def test_reloading_other_rules_is_a_store_that_diverged():
    # the specification: "A saved workflow file is only staged until it is released": rules read from storage that no release put in force;
    # the specification, closing lines: "every step that writes to the repository (Create, Move, Pending, Upload, Event, Person change, Invite,
    # Release, Approve and Rollback) is refused (σ′ = σ)". Of these steps, this case takes a person's action.
    w = world()
    r = w.step(Reload(W, digest(NO_REVIEW)))
    assert r.status == ACCEPTED and w.snapshot()["diverged"] == {W: "rules"}
    before = w.snapshot()
    a = w.step(Act("ana", "d1", "submit"))
    assert a.status == REFUSED and a.reasons == (f"store_diverged:{W}:rules",) and w.snapshot() == before
    reopened = world(diverged=None)
    reopened.step(Reload(W, digest(NO_REVIEW)))
    a = reopened.step(Act("ana", "d1", "submit"))
    assert a.status == UNDETERMINED and set(a.possible) == {REFUSED, ACCEPTED} and "RS5" in a.questions
    assert reopened.docs["d1"].state == "draft"  # σ is not advanced while the answer is open


def test_another_release_approved_between_check_and_commit():
    # the specification, Approve: "W′ expires unless ... no other version of w was released since (a newer pending release does not count)";
    # last line: "Each step is applied as a whole while no read request is being answered" (RS1: either serial order)
    w = world()
    p1 = w.step(Release("dee", W, GUIDANCE, at(1))).verdict.release
    p2 = w.step(Release("dee", W, THIRD, at(1.5))).verdict.release
    step, between = Approve("fay", W, p1, digest(GUIDANCE), at(2)), Approve("cy", W, p2, digest(THIRD), at(2))
    outs = by_order(either_order(w, step, between))
    b = outs["between_first"]
    assert [a.status for a in b.answers] == [ACCEPTED, EXPIRED] and b.answers[1].reasons == ("another_version_released",)
    assert b.state["in_force"] == {W: digest(THIRD)}
    s = outs["step_first"]
    assert [a.status for a in s.answers] == [ACCEPTED, EXPIRED] and s.state["in_force"] == {W: digest(GUIDANCE)}
    # a check made before the other approval and a commit after it: both accepted; neither order gives that
    mixed = dict(s.state, releases={**s.state["releases"], p2: ACCEPTED})
    assert not conforms(w, step, between, mixed)
    # the specification: "An overlapping Release or Approve is decided in the state in which it takes effect": only the other step first
    assert conforms(w, step, between, b.state) and not conforms(w, step, between, s.state)


# ── 2. a person loses a right between the check and the commit ──


def test_releaser_loses_the_right_between_the_release_check_and_its_commit():
    # the specification, Release: "The release is refused if ... r is not covered by Rt_rel"
    w = world()
    outs = by_order(either_order(w, Release("dee", W, GUIDANCE, at(1), id="g"), Rights(release=("ben", "fay"), approve=KNOWN)))
    b, s = outs["between_first"], outs["step_first"]
    assert b.answers[1].status == REFUSED and b.answers[1].reasons == ("no_right_to_release",)
    assert b.state["in_force"] == {W: digest(BASE)} and b.state["releases"]["g"] == REFUSED
    assert s.answers[0].status == PENDING and s.state["releases"]["g"] == PENDING
    # the specification: "An overlapping Release or Approve is decided in the state in which it takes effect: if the person taking the step has
    # lost the right to take it before then, the step is refused"
    assert not conforms(w, Release("dee", W, GUIDANCE, at(1), id="g"), Rights(release=("ben", "fay"), approve=KNOWN), s.state)
    # in the order where it was made, the release expires at its approval: Approve: "W′ expires unless r still holds the right to release"
    w2 = world()
    w2.step(Release("dee", W, GUIDANCE, at(1), id="g"))
    w2.step(Rights(release=("ben", "fay"), approve=KNOWN))
    a = w2.step(Approve("fay", W, "g", digest(GUIDANCE), at(2)))
    assert a.status == EXPIRED and a.reasons == ("check:releaser_without_right",) and w2.snapshot()["in_force"] == {W: digest(BASE)}


def test_approver_loses_the_right_between_the_approval_check_and_its_commit():
    # the specification, Approve: "A second person r′ ≠ r, covered by Rt_app ... If r′, the right to approve or H fails, the approval
    # is refused and W′ stays pending"
    w = world()
    w.step(Release("dee", W, GUIDANCE, at(1), id="g"))
    outs = by_order(either_order(w, Approve("fay", W, "g", digest(GUIDANCE), at(2)), Rights(release=KNOWN, approve=("cy",))))
    b, s = outs["between_first"], outs["step_first"]
    assert b.answers[1].status == REFUSED and b.answers[1].reasons == ("no_right_to_approve",)
    assert b.state["releases"]["g"] == PENDING and b.state["in_force"] == {W: digest(BASE)}
    assert s.answers[0].status == ACCEPTED and s.state["in_force"] == {W: digest(GUIDANCE)}
    mixed = dict(b.state, in_force={W: digest(GUIDANCE)})  # checked with the right, committed after it was taken: not an order
    assert not conforms(w, Approve("fay", W, "g", digest(GUIDANCE), at(2)), Rights(release=KNOWN, approve=("cy",)), mixed)
    # the specification: "An overlapping Release or Approve is decided in the state in which it takes effect: if the person taking the step has
    # lost the right to take it before then, the step is refused"
    assert not conforms(w, Approve("fay", W, "g", digest(GUIDANCE), at(2)), Rights(release=KNOWN, approve=("cy",)), s.state)


def test_releaser_loses_the_right_between_the_approval_check_and_its_commit():
    # the specification, Approve: "W′ expires unless r is still covered by Rt_rel"
    # the specification, closing lines: "if, for an approval, the releaser has lost the right to release, the release expires, as the Approve row
    # states"
    w = world()
    w.step(Release("dee", W, GUIDANCE, at(1), id="g"))
    outs = by_order(either_order(w, Approve("fay", W, "g", digest(GUIDANCE), at(2)), Rights(release=("ben",), approve=KNOWN)))
    assert outs["between_first"].answers[1].status == EXPIRED and outs["between_first"].state["releases"]["g"] == EXPIRED
    assert outs["step_first"].answers[0].status == ACCEPTED and outs["step_first"].state["in_force"] == {W: digest(GUIDANCE)}


def test_a_right_given_applies_from_the_next_step():
    # the specification reads the right at each step (Release: "if r is not covered by Rt_rel"; Grant rights: "its terms are read at each later step"); RS2: the host's list, read at each step
    w = world(release=("ben",))
    assert w.step(Release("dee", W, GUIDANCE, at(1))).status == REFUSED
    g = w.step(Rights(release=("ben", "dee"), approve=KNOWN))
    assert g.status == ACCEPTED and g.questions == ()
    assert w.step(Release("dee", W, GUIDANCE, at(2))).status == PENDING


# ── 3. a document moves between the evaluation of a release and its commit ──


def test_document_moves_between_the_release_check_and_its_commit():
    # the specification, Release: refused if "some document d under w has state(h(d)) outside the states of W′"; a rule change is "kept as pending
    # and σ′ = σ", so the move after it is still decided under Rel(w)
    w = world()
    outs = by_order(either_order(w, Release("dee", W, NO_REVIEW, at(1), id="n"), Act("ana", "d1", "submit")))
    b, s = outs["between_first"], outs["step_first"]
    assert b.answers[1].status == REFUSED and b.answers[1].reasons == ("state_missing:d1:review",)
    assert s.answers[0].status == PENDING and s.answers[1].status == ACCEPTED
    for o in (b, s):
        assert o.state["docs"]["d1"][-1] == ("state", "review") and o.state["in_force"] == {W: digest(BASE)}


def test_document_moves_between_the_approval_check_and_its_commit():
    # the specification, Approve: "W′ expires unless ... the premises of Release hold again in the current σ"; "Rel′(w) = W′, in one step for every
    # document under w ... state(h(d)), open and find are read under W′ from the next request"
    w = world()
    w.step(Release("dee", W, NO_REVIEW, at(1), id="n"))
    step, between = Approve("fay", W, "n", digest(NO_REVIEW), at(2)), Act("ana", "d1", "submit")
    outs = by_order(either_order(w, step, between))
    b, s = outs["between_first"], outs["step_first"]
    assert b.answers[1].status == EXPIRED and b.answers[1].reasons == ("check:state_missing:d1:review",)
    assert b.state["in_force"] == {W: digest(BASE)} and b.state["docs"]["d1"][-1] == ("state", "review")
    assert s.answers[0].status == ACCEPTED and s.state["in_force"] == {W: digest(NO_REVIEW)}
    assert s.state["docs"]["d1"][-1] == ("state", "check")  # the move is decided under W′
    # checked before the move, committed after it: W′ in force with d1 in a state W′ lacks; neither order gives that
    mixed = dict(s.state, docs={**s.state["docs"], "d1": b.state["docs"]["d1"]})
    assert not conforms(w, step, between, mixed)


def test_parts_given_between_the_approval_check_and_its_commit():
    # the specification, Release: refused if "pend(h(d), a) not empty for an action a that W′ removes or defines differently in that state"
    w = world()
    to_review(w)
    w.step(Release("dee", W, APPROVE_ANY, at(1), id="any"))
    outs = by_order(either_order(w, Approve("fay", W, "any", digest(APPROVE_ANY), at(2)), Act("e1", "d1", "approve")))
    b, s = outs["between_first"], outs["step_first"]
    assert b.answers[1].status == EXPIRED and b.answers[1].reasons == ("check:parts_pending_changed_action:d1:approve",)
    assert b.state["docs"]["d1"][-1] == ("given", "approve", "e1")
    # approved first, the part is given under W′ (pass: any) and completes the action
    assert s.answers[0].status == ACCEPTED and s.state["docs"]["d1"][-1] == ("state", "done")


def test_a_new_version_between_the_approval_check_and_its_commit_matters_through_pend():
    # the specification, Upload: "h′ = h · version(latest(h) + 1) ... The state stays, and pend(h′, a) is empty for every a"; the version number is in
    # none of the premises of Release
    w = world()
    to_review(w)
    assert w.step(Release("dee", W, APPROVE_ANY, at(1), id="any")).status == PENDING
    assert w.step(Act("e1", "d1", "approve")).status == ACCEPTED  # a part given after the release was made
    outs = by_order(either_order(w, Approve("fay", W, "any", digest(APPROVE_ANY), at(2)), Act("ana", "d1", "upload")))
    b, s = outs["between_first"], outs["step_first"]
    assert b.answers[0].status == ACCEPTED and b.answers[1].status == ACCEPTED and b.state["in_force"] == {W: digest(APPROVE_ANY)}
    assert s.answers[0].status == EXPIRED and s.answers[0].reasons == ("check:parts_pending_changed_action:d1:approve",)
    assert s.state["in_force"] == {W: digest(BASE)}
    # with no parts given, an upload changes nothing the approval reads
    w2 = world()
    to_review(w2)
    w2.step(Release("dee", W, APPROVE_ANY, at(1), id="any"))
    for o in serial_orders(w2, Approve("fay", W, "any", digest(APPROVE_ANY), at(2)), Act("ana", "d1", "upload")):
        assert [a.status for a in o.answers] == [ACCEPTED, ACCEPTED] and o.state["in_force"] == {W: digest(APPROVE_ANY)}


def test_a_layout_only_release_cannot_be_broken_by_a_move():
    # the specification, Release: "W′ has the same rules as Rel(w), differing only in comments, white space outside values, or a layout read as the
    # identical rules ...: Rel′(w) = W′": the same rules, so the same states, values and actions
    w = world()
    outs = serial_orders(w, Release("dee", W, LAYOUT, at(1)), Act("ana", "d1", "submit"))
    for o in outs:
        assert {a.status for a in o.answers} == {ACCEPTED} and o.state["in_force"] == {W: digest(LAYOUT)}
        assert o.state["docs"]["d1"][-1] == ("state", "review")


# ── 4. dry run ──


def test_dry_run_of_a_release_changes_nothing_and_reports():
    # the specification, Dry run: "σ′ = σ. The report gives the status and reasons that the step itself would receive, and its impact as in the
    # impact report ...: for each document and person, who gains or loses opening and finding, whose version or guidance changes, who
    # gains or loses an action, and which states get a way out." Of this impact, the oracle's report gives who gains or loses opening,
    # finding or an action; this case reads the status, the reasons and the gains of opening and finding.
    w = world()
    before = w.snapshot()
    d = dry_run(w, Release("dee", W, WIDER, at(1), id="wide"), people=("ana", "e1", "e2"))
    assert d.answer.status == PENDING and d.answer.reasons == ("rules_change",)
    assert "gain_open:d1:e1" in d.impact and "gain_find:d1:e2" in d.impact
    assert w.snapshot() == before and "wide" not in w.releases.releases


def test_dry_run_of_an_approval_changes_nothing_and_the_approval_stays_possible():
    # the specification, Approve: "an approval of a release already approved or expired is refused": a dry run does not use the one approval
    w = world()
    w.step(Release("dee", W, NO_REVIEW, at(1), id="n"))
    before = w.snapshot()
    d = dry_run(w, Approve("fay", W, "n", digest(NO_REVIEW), at(2)), people=("ana", "e1"))
    assert d.answer.status == ACCEPTED and w.snapshot() == before
    assert w.step(Approve("fay", W, "n", digest(NO_REVIEW), at(3))).status == ACCEPTED


@pytest.mark.parametrize("step,status", [
    (Approve("dee", W, "n", digest(NO_REVIEW), at(2)), REFUSED),  # the same person
    (Approve("fay", W, "n", digest(BASE), at(2)), REFUSED),  # another digest
    (Approve("fay", W, "n", digest(NO_REVIEW), at(26)), EXPIRED),  # the specification: "the release was made no more than 24 hours ago"
])
def test_dry_run_reports_a_refusal_or_an_expiry_and_changes_nothing(step, status):
    w = world()
    w.step(Release("dee", W, NO_REVIEW, at(1), id="n"))
    before = w.snapshot()
    d = dry_run(w, step)
    assert d.answer.status == status and d.impact == () and w.snapshot() == before
    assert w.snapshot()["releases"]["n"] == PENDING


def test_dry_run_of_a_rollback_changes_nothing():
    # the specification, Rollback: "Release of any earlier version of w that the system holds ... As Release and Approve."
    w = world()
    w.step(Release("dee", W, GUIDANCE, at(1), id="g"))
    w.step(Approve("fay", W, "g", digest(GUIDANCE), at(2)))
    before = w.snapshot()
    d = dry_run(w, Rollback("dee", W, digest(BASE), at(3)))
    assert d.answer.status == PENDING and w.snapshot() == before


def test_dry_run_reports_losses():
    # the specification, Dry run: "who gains or loses opening and finding" (the losses of opening and finding are what this case reads): rolling back from WIDER to BASE takes opening and finding of
    # the draft from the editors
    w = world()
    w.step(Release("dee", W, WIDER, at(1), id="wide"))
    w.step(Approve("fay", W, "wide", digest(WIDER), at(2)))
    d = dry_run(w, Rollback("dee", W, digest(BASE), at(3)), people=("ana", "e1", "e2"))
    assert d.answer.status == PENDING
    assert {"lose_open:d1:e1", "lose_find:d1:e1", "lose_open:d1:e2", "lose_find:d1:e2"} <= set(d.impact)
    assert not [x for x in d.impact if x.startswith(("gain_", "new_action")) or x.endswith(":ana")]


def test_twenty_four_hours_exactly_is_in_time():
    # the specification, Approve: "the release was made no more than 24 hours ago"
    w = world()
    w.step(Release("dee", W, GUIDANCE, at(1), id="g"))
    assert w.step(Approve("fay", W, "g", digest(GUIDANCE), at(25))).status == ACCEPTED


# ── 5. an outside event ──


def _done(w: ReleaseWorld) -> None:
    to_review(w, parts=("e1",))
    assert w.step(Act("e2", "d1", "approve")).status == ACCEPTED and w.docs["d1"].state == "done"


def test_the_declared_event_moves_the_document():
    # language reference, `event`: "fired only by this outside event, never by a person"; the specification, Event: "As Move or Refuse, with the
    # author as requester and the check of who may act (by) replaced by: a is declared for e"
    w = world()
    _done(w)
    assert w.step(Act(None, "d1", "publish", event="promulgated")).status == ACCEPTED and w.docs["d1"].state == "published"


@pytest.mark.parametrize("state,action,event", [
    ("published", "archive", "promulgated"),  # an action that declares no event
    ("review", "approve", "promulgated"),  # an approval, no event declared
    ("done", "publish", "revoked"),  # another event than the one declared
    ("done", "archive", "promulgated"),  # an action the state does not list
])
def test_an_event_for_an_action_not_declared_for_it_is_refused_and_the_history_stays(state, action, event):
    # the specification, Event: "a is declared for e" replaces `by`; Refuse: "σ′ = σ"; "A refused event is logged by the host, not in h."
    # RS6: the status is compared, not the reason
    w = world()
    if state == "review":
        to_review(w)
    else:
        _done(w)
        if state == "published":
            w.step(Act(None, "d1", "publish", event="promulgated"))
    assert w.docs["d1"].state == state
    before = w.snapshot()
    a = w.step(Act(None, "d1", action, event=event))
    assert a.status == REFUSED and w.snapshot() == before


def test_a_person_cannot_take_an_action_an_event_fires():
    # language reference, `event`: "fired only by this outside event, never by a person"
    w = world()
    _done(w)
    before = w.snapshot()
    for p in ("ana", "e1"):
        assert w.step(Act(p, "d1", "publish")).status == REFUSED
    assert w.snapshot() == before


# ── 6. the grant of rights ──


@pytest.mark.parametrize("grant, reason", [
    (("author",), "covers_through_a_document:author"),
    (({"invited": None},), "covers_through_a_document:invited"),
    (("unit",), "covers_through_a_document:unit"),
    (("zed@nowhere.example",), "unknown_address:zed@nowhere.example"),
    (({"user": ["dee", "zed@nowhere.example"]},), "unknown_address:zed@nowhere.example"),
])
def test_a_bad_grant_is_refused_and_the_rights_stay(grant, reason):
    # the specification, Grant rights: "The grant is refused ... if a term covers people only through a document (author, invited, unit, assigned,
    # same, public, role or organization), or if a user term names the address of no known person" "Refused: σ′ = σ." Of the eight terms,
    # the cases here take author, invited and unit.
    w = world()
    before = w.snapshot()
    for g in (Rights(release=grant, approve=KNOWN), Rights(release=KNOWN, approve=grant)):
        a = w.step(g)
        assert a.status == REFUSED and a.reasons == (reason,) and w.snapshot() == before
    assert w.step(Release("dee", W, GUIDANCE, at(1))).status == PENDING  # dee still holds the right


@pytest.mark.parametrize("grant", [Rights(), Rights(release=KNOWN), Rights(approve=KNOWN)])
def test_a_missing_grant_is_refused(grant):
    # the specification, Grant rights: "The grant is refused if either list is missing" (RS8: a list left out counts as missing)
    w = world()
    before = w.snapshot()
    a = w.step(grant)
    assert a.status == REFUSED and a.reasons == ("grant_missing",) and w.snapshot() == before


def test_an_empty_grant_leaves_nobody_holding_the_right():
    # the specification, Grant rights: "Otherwise Rt′ is the new grant; its terms are read at each later step, so a person who comes to match a term
    # holds the right, and an empty grant leaves nobody holding the right." This case takes the empty grant.
    w = world()
    w.step(Release("dee", W, GUIDANCE, at(1), id="g"))
    a = w.step(Rights(release=(), approve=()))
    assert a.status == ACCEPTED and w.snapshot()["rights"] == ((), ())
    assert w.step(Release("dee", W, THIRD, at(2))).reasons == ("no_right_to_release",)
    a = w.step(Approve("fay", W, "g", digest(GUIDANCE), at(2)))  # refused (approver) and late (releaser): the specification, "the approval is refused"
    assert a.status == REFUSED and a.reasons == ("no_right_to_approve",) and w.snapshot()["releases"]["g"] == PENDING


def test_a_grant_by_position_is_read_at_each_step():
    # the specification, Rt: "The host's lists, as who-terms, of who may release and who may approve a workflow version ... Read at each step."
    w = world()
    w.step(Release("dee", W, GUIDANCE, at(1), id="g"))
    assert w.step(Rights(release=KNOWN, approve=({"position": "director"},))).status == ACCEPTED
    assert w.snapshot()["rights"][1] == ("fay",)
    assert w.step(Approve("cy", W, "g", digest(GUIDANCE), at(2))).reasons == ("no_right_to_approve",)
    w.directory["fay"] = Person("fay", "O", "U", (), ("staff",))  # Person change: fay no longer holds the position
    assert w.step(Approve("fay", W, "g", digest(GUIDANCE), at(2))).reasons == ("no_right_to_approve",)
    w.directory["cy"] = Person("cy", "O", "U", (), ("director",))
    assert w.step(Approve("cy", W, "g", digest(GUIDANCE), at(3))).status == ACCEPTED


@pytest.mark.parametrize("grant", [("author",), ("zed@nowhere.example",)])
def test_a_bad_grant_reopened(grant):
    # the question reopened (bad_grant=None): both readings, undetermined where they differ
    w = world(bad_grant=None)
    before = w.snapshot()
    g = w.step(Rights(release=grant, approve=KNOWN))
    assert g.status == UNDETERMINED and w.snapshot()["rights"] == before["rights"]
    r = w.step(Release("dee", W, GUIDANCE, at(1)))  # dee holds the right under one reading only
    assert r.status == UNDETERMINED and set(r.possible) == {PENDING, REFUSED}
    assert w.step(Release("eve", W, GUIDANCE, at(1))).status == REFUSED  # under neither


# ── 7. a store whose rules or release log differ from those released ──


WRITES = lambda: (Approve("fay", W, "g", digest(GUIDANCE), at(2)), Release("dee", W, THIRD, at(2)), Rollback("dee", W, digest(GUIDANCE), at(2)),
                  Act("ana", "d1", "submit"), Act(None, "d1", "publish", event="promulgated"))


@pytest.mark.parametrize("kind", ["log", "rules"])
@pytest.mark.parametrize("where", [W, "other"])
def test_a_diverged_store_refuses_every_write_of_the_whole_store(kind, where):
    # the specification, closing lines: "While the rules or the release log stored in the repository differ from those released, every step that
    # writes to the repository (Create, Move, Pending, Upload, Event, Person change, Invite, Release, Approve and Rollback) is refused
    # (σ′ = σ)". Of these steps, this case takes an approval, a release, a rollback, a person's action and an event; RS5: the whole store,
    # whichever workflow diverged
    w = world()
    w.step(Release("dee", W, GUIDANCE, at(1), id="g"))
    assert w.step(Diverged(where, kind)).status == ACCEPTED
    before = w.snapshot()
    for step in WRITES():
        a = w.step(step)
        assert a.status == REFUSED and a.reasons == (f"store_diverged:{where}:{kind}",), (step, a)
    assert w.snapshot() == before
    assert w.open("ana", "d1") == 1  # reads are not writes: still served under Rel(w)
    assert dry_run(w, Release("dee", W, THIRD, at(2))).answer.status == REFUSED  # the status the step itself would receive


def test_rules_read_from_storage_that_differ_start_a_divergence_and_matching_rules_end_it():
    # the specification: "A saved workflow file is only staged until it is released"; RS10: matching rules end a divergence of the rules
    w = world()
    assert w.step(Reload(W, digest(NO_REVIEW))).reasons == ("store_diverged:rules",)
    before = w.snapshot()
    assert w.step(Act("ana", "d1", "submit")).status == REFUSED and w.snapshot() == before
    assert w.step(Reload(W, digest(BASE))).reasons == ("store_matches_again",)
    assert w.step(Act("ana", "d1", "submit")).status == ACCEPTED and w.docs["d1"].state == "review"


def test_a_grant_of_rights_is_not_a_write_to_the_repository():
    # RS9: a grant of rights is the host's, not a write to the repository
    w = world()
    w.step(Diverged(W, "log"))
    assert w.step(Rights(release=("ben",), approve=KNOWN)).status == ACCEPTED


@pytest.mark.parametrize("kind", ["log", "rules"])
def test_a_diverged_store_reopened_leaves_every_write_open_but_never_under_other_rules(kind):
    # the question reopened (diverged=None): refused, or the answer under Rel(w); never one under the diverged rules
    w = world(diverged=None)
    w.step(Release("dee", W, GUIDANCE, at(1), id="g"))
    w.step(Diverged(W, kind))
    before = w.snapshot()
    for step, normal in zip(WRITES(), (ACCEPTED, PENDING, REFUSED, ACCEPTED, REFUSED)):
        a = w.step(step)
        assert a.status == UNDETERMINED and "RS5" in a.questions and set(a.possible) == {REFUSED, normal}, (step, a)
    assert w.snapshot() == before
    released = world(diverged="as_released")
    released.step(Reload(W, digest(NO_REVIEW)))  # storage holds rules no release put in force
    assert released.step(Act("ana", "d1", "submit")).status == ACCEPTED
    assert released.docs["d1"].state == "review"  # decided under Rel(w), not under the rules storage holds ("check")


# ── a start from the repository ──


def test_a_start_from_a_consistent_repository_serves():
    # the specification, closing lines: "the system does not start from a repository whose released version is
    # not the last one its release log records as released."
    w = world()
    w.step(Release("dee", W, GUIDANCE, at(1), id="g"))
    w.step(Approve("fay", W, "g", digest(GUIDANCE), at(2)))
    assert w.stored() == {W: Stored(digest(GUIDANCE), (digest(BASE), digest(GUIDANCE)))}
    assert w.start().status == ACCEPTED and w.open("ana", "d1") == 1
    assert w.start({W: Stored(None, ()), "other": Stored(None, ())}).status == ACCEPTED  # nothing released, nothing recorded


@pytest.mark.parametrize("stored", [
    {W: Stored(digest("name: x\n"), ("a", "b"))},  # a released version the log does not record last
    {W: Stored(digest(BASE), (digest(BASE), digest(GUIDANCE)))},  # an older version released than the log's last
    {W: Stored(digest(BASE), ())},  # a released version, an empty log
    {W: Stored(None, (digest(BASE),))},  # no released version, a log that records one
])
def test_a_start_from_a_repository_whose_released_version_is_not_the_logs_last_is_refused_and_nothing_is_served(stored):
    w = world()
    to_review(w)
    before = w.snapshot()
    a = w.start(stored)
    assert a.status == REFUSED and a.reasons == (f"released_not_last_in_log:{W}",)
    assert w.open("ana", "d1") is None and w.open("ana", "d1", find=True) is None and w.open("e1", "d1") is None
    for step in (Act("e1", "d1", "approve"), Release("dee", W, GUIDANCE, at(1)), Rights(release=KNOWN, approve=KNOWN)):
        assert w.step(step).reasons == ("not_started",)
    assert w.snapshot() == before


# ── independence ──

SCRIPT = r'''
import sys
sys.path[:0] = [sys.argv[1]]
import evalkit.oracle.release_steps
print(sorted(m for m in sys.modules if m == "docflow" or m.startswith("docflow.")))
'''


def test_the_release_steps_import_nothing_from_docflow():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    out = subprocess.run([sys.executable, "-I", "-c", SCRIPT, str(ROOT / "eval")], capture_output=True, text=True, env=env, cwd=ROOT / "eval")
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]", out.stdout
    src = (ROOT / "eval" / "evalkit" / "oracle" / "release_steps.py").read_text(encoding="utf-8")
    assert "docflow" not in src.replace("from `docflow`", "")
