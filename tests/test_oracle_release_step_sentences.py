"""The oracle against five sentences of the specification: the grant of rights (anyone, everyone and org_admin in a
grant), the release of the text in force, a person change while the stored rules or release log differ from those released, an approval
of a release already approved or expired, and an overlapping Release or Approve. Each case quotes the sentence it rests on, and each has
a case that must be accepted and a case that must be refused."""

from __future__ import annotations

import copy
from datetime import datetime, timedelta

import pytest
import yaml

from evalkit.oracle.doc import Cast, Doc, Person
from evalkit.oracle.policy import Loader, from_dict
from evalkit.oracle.release_steps import (
    ACCEPTED, EXPIRED, PENDING, REFUSED, THROUGH_A_DOCUMENT, Act, Create, Diverged, Invite, PersonChange, Reload, ReleaseWorld, Rights, conforms,
    covered, dry_run, either_order, grant_problems, serial_orders,
)
from evalkit.oracle.releases import Approve, Assumptions, Release, ReleaseOracle, Rollback, digest

T0 = datetime(2026, 1, 5, 9, 0)
W = "memo"

BASE = """\
name: memo
initial: draft
states:
  draft:
    guidance: "Draft."
    access:
      - { who: author, serve: latest }
    on:
      upload: { to: draft, by: author }
      submit: { to: review, by: author }
  review:
    access:
      - { who: author, serve: latest }
      - { who: { role: editor }, serve: latest }
    on:
      approve: { to: done, by: { role: editor }, requires: { type: approval, pass: all } }
  done:
    access:
      - { who: everyone, serve: latest }
    on:
      publish: { to: published, event: promulgated }
  published:
    access:
      - { who: everyone, serve: latest }
    on: {}
"""


def edit(old: str, new: str, text: str = BASE) -> str:
    assert old in text, old
    return text.replace(old, new)


GUIDE = edit('"Draft."', '"Draft, not for use."')
THIRD = edit("  published:\n", "  published:\n    guidance: \"Published.\"\n", GUIDE)
FOURTH = edit("  done:\n", "  done:\n    guidance: \"Done.\"\n", GUIDE)
LAYOUT = edit("initial: draft\n", "initial: draft   # where a memo starts\n", GUIDE)  # the rules of GUIDE, another text

CAST = {"ana": {"org": "O", "unit": "U"}, "e1": {"org": "O", "unit": "U"}, "e2": {"org": "O", "unit": "U"}}
WS = {"org": "O", "members": {"e1": "editor", "e2": "editor"}}
DIRECTORY = {"adm": Person("adm", "O", "U", org_admin=True), "far": Person("far", "P", "U", org_admin=True),
             "fay": Person("fay", "O", "U", (), ("director",))}
KNOWN = ("ben", "cy", "dee", "z", "adm", "far", "fay") + tuple(CAST)


def at(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def world(docs=("d1",)) -> ReleaseWorld:
    """GUIDE in force (BASE released first), released by ben and approved by cy; documents in draft, authored by ana, in workspace WS of
    organization O."""
    w = ReleaseWorld(known=KNOWN, release_rights=("ben",), approve_rights=("cy",), directory=dict(DIRECTORY))
    assert w.step(Release("ben", W, BASE, at(0), id="first")).status == PENDING
    assert w.step(Approve("cy", W, "first", digest(BASE), at(0.1))).status == ACCEPTED
    cast = Cast.from_people(CAST)
    for i in docs:
        d = Doc.create(from_dict(yaml.load(BASE, Loader=Loader)), cast, WS, "O", i, "ana", "ana")
        assert isinstance(d, Doc), d
        w.add(W, d)
    assert w.step(Release("ben", W, GUIDE, at(0.2), id="guide")).status == PENDING
    assert w.step(Approve("cy", W, "guide", digest(GUIDE), at(0.3))).status == ACCEPTED
    return w


# ── 1. Grant rights ──



def test_the_terms_through_a_document_are_exactly_the_eight_named():
    assert THROUGH_A_DOCUMENT == {"author", "invited", "unit", "assigned", "same", "public", "role", "organization"}


@pytest.mark.parametrize("term, reason", [
    ("author", "covers_through_a_document:author"), ("invited", "covers_through_a_document:invited"),
    ("unit", "covers_through_a_document:unit"), ({"assigned": "team"}, "covers_through_a_document:assigned"),
    ({"same": {"unit": "unit"}}, "covers_through_a_document:same"), ("public", "covers_through_a_document:public"),
    ({"role": "editor"}, "covers_through_a_document:role"), ("organization", "covers_through_a_document:organization"),
])
def test_a_grant_with_a_term_through_a_document_is_refused(term, reason):
    """Refused case. The specification, Grant rights: "The grant is refused if either list is missing, if a term covers people only through a document (author,
    invited, unit, assigned, same, public, role or organization), or if a user term names the address of no known person; in a grant,
    anyone and everyone cover every known person, and org_admin the organization's administrators."
    """
    w = world()
    before = w.snapshot()
    for g in (Rights(release=(term,), approve=("cy",)), Rights(release=("ben",), approve=(term,))):
        a = w.step(g)
        assert a.status == REFUSED and a.reasons == (reason,) and w.snapshot() == before


def test_a_grant_to_everyone_and_to_org_admin_is_taken():
    """Accepted case. The specification, Grant rights: "The grant is refused if either list is missing, if a term covers people only through a document (author,
    invited, unit, assigned, same, public, role or organization), or if a user term names the address of no known person; in a grant,
    anyone and everyone cover every known person, and org_admin the organization's administrators."
    """
    assert grant_problems(["anyone", "everyone", "org_admin"], KNOWN) == []
    w = world()
    a = w.step(Rights(release=("everyone",), approve=("org_admin",)))
    assert a.status == ACCEPTED and a.reasons == ("rights_changed",)
    release, approve = w.snapshot()["rights"]
    assert release == tuple(sorted(KNOWN))  # every known person, with a role in a workspace or not, with a record or not
    assert approve == ("adm",)  # the administrator of the organization O; far administers organization P
    assert w.step(Release("z", W, THIRD, at(1), id="t")).status == PENDING  # z has no record and no role, and holds the right
    assert w.step(Approve("far", W, "t", digest(THIRD), at(1.1))).reasons == ("no_right_to_approve",)
    assert w.step(Approve("cy", W, "t", digest(THIRD), at(1.2))).reasons == ("no_right_to_approve",)
    assert w.step(Approve("adm", W, "t", digest(THIRD), at(1.3))).status == ACCEPTED
    assert w.snapshot()["in_force"] == {W: digest(THIRD)}


def test_org_admin_in_a_grant_is_read_from_the_record_at_each_step():
    """Accepted and refused, as the record changes. The specification, Grant rights: "The grant is refused if either list is missing, if a term covers people only through a document (author,
    invited, unit, assigned, same, public, role or organization), or if a user term names the address of no known person; in a grant,
    anyone and everyone cover every known person, and org_admin the organization's administrators." The specification, Rt: "Read at each step."
    """
    w = world()
    assert w.step(Rights(release=("ben",), approve=("org_admin",))).status == ACCEPTED
    w.step(Release("ben", W, THIRD, at(1), id="t"))
    assert w.step(PersonChange("adm", {"org_admin": False})).status == ACCEPTED
    assert w.step(Approve("adm", W, "t", digest(THIRD), at(1.1))).reasons == ("no_right_to_approve",)
    assert w.step(PersonChange("fay", {"org_admin": True})).status == ACCEPTED
    assert w.step(Approve("fay", W, "t", digest(THIRD), at(1.2))).status == ACCEPTED


def test_covered_reads_everyone_and_org_admin_without_a_document():
    """The specification, Grant rights: "The grant is refused if either list is missing, if a term covers people only through a document (author,
    invited, unit, assigned, same, public, role or organization), or if a user term names the address of no known person; in a grant,
    anyone and everyone cover every known person, and org_admin the organization's administrators."
    """
    nobody = Person("z")
    assert covered(["everyone"], nobody) and covered(["anyone"], nobody)
    admin = Person("a", "O", org_admin=True)
    assert covered(["org_admin"], admin, "O") and covered(["org_admin"], admin)
    assert not covered(["org_admin"], admin, "P")  # an administrator of another organization
    assert not covered(["org_admin"], Person("b", "O"), "O")  # not an administrator
    assert not covered(["org_admin"], Person("c", None, org_admin=True))  # of no organization
    for term in ("author", "invited", "unit", "public", "organization"):
        assert not covered([term], admin, "O")


# ── 2. Release of the text in force ──



def test_a_release_of_the_text_in_force_is_refused():
    """Refused case. The specification, Release: "The release is refused ... or if W′ is the text of the version in force (a release or rollback of the version in
    force is refused; an approval of a pending release is not affected)." And: "Not refused, and W′ has the same rules as Rel(w), differing
    only in comments, white space outside values, or a layout read as the identical rules ...: Rel′(w) = W′."
    """
    w = world()
    before = w.snapshot()
    a = w.step(Release("ben", W, GUIDE, at(1), id="again"))
    assert a.status == REFUSED and a.reasons == ("text_in_force",)
    after = w.snapshot()
    assert after["in_force"] == before["in_force"] and after["docs"] == before["docs"] and after["releases"]["again"] == REFUSED
    assert w.releases.workflows[W].released == [digest(BASE), digest(GUIDE)]  # nothing released again
    o = ReleaseOracle(known=("ana", "ben"), release_rights=("ana", "ben"), approve_rights=("ana", "ben"))
    o.step(Release("ana", W, BASE, at(0), id="first"))
    o.step(Approve("ben", W, "first", digest(BASE), at(0.1)))
    v = o.step(Release("ana", W, BASE, at(1)))
    assert v.status == REFUSED and v.reasons == ("text_in_force",) and v.in_force == {W: digest(BASE)}


def test_a_layout_only_text_is_still_in_force_at_once():
    """Accepted case. The specification, Release: "The release is refused ... or if W′ is the text of the version in force (a release or rollback of the version in
    force is refused; an approval of a pending release is not affected)." And: "Not refused, and W′ has the same rules as Rel(w), differing
    only in comments, white space outside values, or a layout read as the identical rules ...: Rel′(w) = W′."
    """
    w = world()
    a = w.step(Release("ben", W, LAYOUT, at(1)))
    assert a.status == ACCEPTED and a.reasons == ("comments_or_white_space_only",) and w.snapshot()["in_force"] == {W: digest(LAYOUT)}
    b = w.step(Release("ben", W, LAYOUT, at(2)))  # and now LAYOUT is the text in force
    assert b.status == REFUSED and b.reasons == ("text_in_force",)
    assert w.step(Release("ben", W, GUIDE, at(3))).status == ACCEPTED  # GUIDE is no longer the text in force; the same rules


def test_a_dry_run_of_the_text_in_force_is_refused_and_changes_nothing():
    """Refused and accepted previews. The specification, Release: "The release is refused ... or if W′ is the text of the version in force (a release or rollback of the version in
    force is refused; an approval of a pending release is not affected)." And: "Not refused, and W′ has the same rules as Rel(w), differing
    only in comments, white space outside values, or a layout read as the identical rules ...: Rel′(w) = W′." The specification, Dry run: "σ′ = σ. The report gives the status and reasons that the step itself
    would receive"."""
    w = world()
    before = w.snapshot()
    d = dry_run(w, Release("ben", W, GUIDE, at(1)), people=tuple(CAST))
    assert d.answer.status == REFUSED and d.answer.reasons == ("text_in_force",) and d.impact == ()
    assert w.snapshot() == before
    ok = dry_run(w, Release("ben", W, LAYOUT, at(1)), people=tuple(CAST))
    assert ok.answer.status == ACCEPTED and w.snapshot() == before


def test_a_rollback_to_the_text_in_force_is_refused_and_an_approval_of_a_pending_release_is_not_affected():
    """Refused and accepted cases. The specification, Release: "The release is refused ... or if W′ is the text of the version in force (a release or rollback of the version in
    force is refused; an approval of a pending release is not affected)." And: "Not refused, and W′ has the same rules as Rel(w), differing
    only in comments, white space outside values, or a layout read as the identical rules ...: Rel′(w) = W′."
    """
    w = world()
    assert w.step(Rollback("ben", W, digest(GUIDE), at(1))).reasons == ("rollback_to_version_in_force",)
    assert w.step(Release("ben", W, THIRD, at(1), id="t")).status == PENDING
    assert w.step(Approve("cy", W, "t", digest(THIRD), at(1.1))).status == ACCEPTED  # the approval is not checked against the text in force
    # the reopened reading of Q11 (rollback_current="accepted") still takes the text in force again
    o = ReleaseOracle(known=("ana", "ben"), release_rights=("ana", "ben"), approve_rights=("ana", "ben"),
                      assume=Assumptions(rollback_current="accepted"))
    o.step(Release("ana", W, BASE, at(0), id="first"))
    o.step(Approve("ben", W, "first", digest(BASE), at(0.1)))
    assert o.step(Rollback("ana", W, digest(BASE), at(1))).status == ACCEPTED


# ── 3. Person change while the store differs ──



def busy_world() -> ReleaseWorld:
    """d1 in draft, d2 in review with no part given, d3 in done; THIRD pending as release t."""
    w = world(docs=("d1", "d2", "d3"))
    for d in ("d2", "d3"):
        assert w.step(Act("ana", d, "submit")).status == ACCEPTED
    assert w.step(Act("e1", "d3", "approve")).status == ACCEPTED and w.step(Act("e2", "d3", "approve")).status == ACCEPTED
    assert w.step(Release("ben", W, THIRD, at(1), id="t")).status == PENDING
    assert (w.docs["d1"].state, w.docs["d2"].state, w.docs["d3"].state) == ("draft", "review", "done")
    return w


STEPS = {  # each step the sentence names, and its answer when the store matches
    "Create": (Create(W, "d4", "ana"), ACCEPTED),
    "Move": (Act("ana", "d1", "submit"), ACCEPTED),
    "Pending": (Act("e1", "d2", "approve"), ACCEPTED),  # one part of two: the state stays
    "Upload": (Act("ana", "d1", "upload"), ACCEPTED),
    "Event": (Act(None, "d3", "publish", event="promulgated"), ACCEPTED),
    "Person change": (PersonChange("ana", {"unit": "V"}), ACCEPTED),
    "Invite": (Invite("d1", "z"), ACCEPTED),
    "Release": (Release("ben", W, FOURTH, at(2)), PENDING),
    "Approve": (Approve("cy", W, "t", digest(THIRD), at(2)), ACCEPTED),
    "Rollback": (Rollback("ben", W, digest(BASE), at(2)), PENDING),
}


@pytest.mark.parametrize("name", list(STEPS))
def test_every_named_step_is_taken_while_the_store_matches(name):
    """Accepted case. The specification, closing lines: "While the rules or the release log stored in the repository differ from those released, every step that
    writes to the repository (Create, Move, Pending, Upload, Event, Person change, Invite, Release, Approve and Rollback) is refused
    (σ′ = σ) until the stored rules and log again equal those released"."""
    w = busy_world()
    step, normal = STEPS[name]
    a = w.step(step)
    assert a.status == normal, a
    if name == "Pending":
        assert w.docs["d2"].state == "review" and w.docs["d2"].given("approve") == ["e1"]


@pytest.mark.parametrize("kind", ["rules", "log"])
@pytest.mark.parametrize("name", list(STEPS))
def test_every_named_step_is_refused_while_the_store_differs(name, kind):
    """Refused case. The specification, closing lines: "While the rules or the release log stored in the repository differ from those released, every step that
    writes to the repository (Create, Move, Pending, Upload, Event, Person change, Invite, Release, Approve and Rollback) is refused
    (σ′ = σ) until the stored rules and log again equal those released"."""
    w = busy_world()
    assert w.step(Diverged(W, kind)).status == ACCEPTED
    before, records = w.snapshot(), {p: w.person(p) for p in KNOWN}
    a = w.step(STEPS[name][0])
    assert a.status == REFUSED and a.reasons == (f"store_diverged:{W}:{kind}",), a
    assert w.snapshot() == before and {p: w.person(p) for p in KNOWN} == records and "d4" not in w.docs


def test_a_person_change_is_refused_on_divergence_and_taken_once_the_store_matches_again():
    """Refused, then accepted. The specification, closing lines: "While the rules or the release log stored in the repository differ from those released, every step that
    writes to the repository (Create, Move, Pending, Upload, Event, Person change, Invite, Release, Approve and Rollback) is refused
    (σ′ = σ) until the stored rules and log again equal those released"."""
    w = world()
    assert w.step(Rights(release=("ben",), approve=({"position": "director"},))).status == ACCEPTED
    assert w.step(Reload(W, digest(BASE))).reasons == ("store_diverged:rules",)  # the stored rules are not those released
    a = w.step(PersonChange("cy", {"positions": ("director",)}))
    assert a.status == REFUSED and a.reasons == (f"store_diverged:{W}:rules",)
    assert w.snapshot()["rights"][1] == ("fay",) and w.person("cy").positions == ()  # Dir and the rights it gives are unchanged
    assert w.step(Reload(W, digest(GUIDE), log=(digest(BASE), digest(GUIDE)))).reasons == ("store_matches_again",)
    assert w.step(PersonChange("cy", {"positions": ("director",)})).status == ACCEPTED
    assert w.snapshot()["rights"][1] == ("cy", "fay")


# ── 4. Approve: a release already approved or expired ──


def approvals() -> ReleaseOracle:
    o = ReleaseOracle(known=("ana", "ben", "cy"), release_rights=("ana", "ben", "cy"), approve_rights=("ana", "ben", "cy"))
    o.step(Release("ana", W, BASE, at(0), id="first"))
    assert o.step(Approve("ben", W, "first", digest(BASE), at(0.1))).status == ACCEPTED
    return o


def test_an_approval_of_a_pending_release_in_time_is_accepted():
    """Accepted case. The specification, Approve: "an approval of a release already approved or expired is refused. Otherwise W′ expires unless r is
    still covered by Rt_rel, no other version of w was released since (a newer pending release does not count), the release was made no
    more than 24 hours ago, and the premises of Release hold again in the current σ."
    """
    o = approvals()
    o.step(Release("ana", W, GUIDE, at(1), id="g"))
    assert o.step(Approve("ben", W, "g", digest(GUIDE), at(25))).status == ACCEPTED  # exactly 24 hours: "no more than 24 hours ago"
    assert o.in_force() == {W: digest(GUIDE)}


@pytest.mark.parametrize("how", ["late", "another_version_released"])
def test_an_approval_of_a_release_already_expired_is_refused(how):
    """Refused case. The specification, Approve: "an approval of a release already approved or expired is refused"."""
    o = approvals()
    o.step(Release("ana", W, GUIDE, at(1), id="g"))
    if how == "late":
        first = o.step(Approve("ben", W, "g", digest(GUIDE), at(26)))  # more than 24 hours: the release expires
    else:
        o.step(Release("ana", W, THIRD, at(2), id="t"))
        assert o.step(Approve("ben", W, "t", digest(THIRD), at(3))).status == ACCEPTED
        first = o.step(Approve("cy", W, "g", digest(GUIDE), at(4)))  # another version was released since
    assert first.status == EXPIRED and o.releases["g"].status == EXPIRED
    in_force = o.in_force()
    again = o.step(Approve("cy", W, "g", digest(GUIDE), at(5)))
    assert again.status == REFUSED and again.reasons == ("release_expired",)
    assert o.in_force() == in_force and o.releases["g"].status == EXPIRED


def test_an_approval_of_a_release_already_approved_is_refused():
    """Refused case. The specification, Approve: "an approval of a release already approved or expired is refused"."""
    o = approvals()
    o.step(Release("ana", W, GUIDE, at(1), id="g"))
    assert o.step(Approve("ben", W, "g", digest(GUIDE), at(2))).status == ACCEPTED
    again = o.step(Approve("cy", W, "g", digest(GUIDE), at(3)))
    assert again.status == REFUSED and again.reasons == ("release_accepted",) and o.in_force() == {W: digest(GUIDE)}


# ── 5. an overlapping Release or Approve ──


def test_a_right_lost_between_an_approval_s_check_and_its_commit_makes_it_refused():
    """Refused case. The specification, closing lines: "when two steps overlap, the result is that of one of their two serial orders. An overlapping
    Release or Approve is decided in the state in which it takes effect: if the person taking the step has lost the right to take it
    before then, the step is refused; if, for an approval, the releaser has lost the right to release, the release expires, as the Approve
    row states."
    """
    w = world()
    assert w.step(Release("ben", W, THIRD, at(1), id="t")).status == PENDING
    step, between = Approve("cy", W, "t", digest(THIRD), at(2)), Rights(release=("ben",), approve=("dee",))  # cy loses the right
    outs = serial_orders(w, step, between)
    assert [o.order for o in outs] == ["between_first"]
    answer = outs[0].answers[1]
    assert answer.status == REFUSED and answer.reasons == ("no_right_to_approve",)
    assert outs[0].state["releases"]["t"] == PENDING and outs[0].state["in_force"] == {W: digest(GUIDE)}
    taken = {o.order: o for o in either_order(w, step, between)}["step_first"]  # approved before the right was lost
    assert taken.answers[0].status == ACCEPTED and not conforms(w, step, between, taken.state)


def test_a_right_lost_between_a_release_s_check_and_its_commit_makes_it_refused():
    """Refused case. The specification, closing lines: "An overlapping Release or Approve is decided in the state in which it takes effect: if the
    person taking the step has lost the right to take it before then, the step is refused". The specification, Rollback: "As Release and Approve."
    """
    w = world()
    lose = Rights(release=("dee",), approve=("cy",))  # ben loses the right to release
    for step in (Release("ben", W, THIRD, at(1), id="t"), Rollback("ben", W, digest(BASE), at(1))):
        outs = serial_orders(w, step, lose)
        assert [o.order for o in outs] == ["between_first"]
        assert outs[0].answers[1].status == REFUSED and outs[0].answers[1].reasons == ("no_right_to_release",), step


def test_an_overlapping_approval_with_no_right_lost_is_accepted_in_the_state_where_it_takes_effect():
    """Accepted case. The specification, closing lines: "An overlapping Release or Approve is decided in the state in which it takes effect"."""
    w = world()
    w.step(Release("ben", W, THIRD, at(1), id="t"))
    step, between = Approve("cy", W, "t", digest(THIRD), at(2)), Rights(release=("ben",), approve=("cy", "dee"))
    outs = serial_orders(w, step, between)
    assert [o.order for o in outs] == ["between_first"] and outs[0].answers[1].status == ACCEPTED
    assert conforms(w, step, between, outs[0].state) and outs[0].state["in_force"] == {W: digest(THIRD)}


def test_every_other_overlap_keeps_either_serial_order():
    """Accepted case. The specification, closing lines: "when two steps overlap, the result is that of one of their two serial orders"; the
    sentence on an overlapping Release or Approve names no other step."""
    w = world(docs=("d1",))
    step, between = Act("ana", "d1", "submit"), Invite("d1", "z")
    outs = serial_orders(w, step, between)
    assert [o.order for o in outs] == ["between_first", "step_first"]
    assert all(conforms(w, step, between, o.state) for o in outs)
