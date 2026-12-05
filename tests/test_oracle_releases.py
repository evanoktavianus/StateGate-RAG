"""The release oracle (eval/evalkit/oracle/releases.py) on hand-written cases. Each case quotes the sentence of the specification it
comes from: the specification. Q1, Q2, Q9 and Q10 follow the specification. Cases on points
it leaves open name the open question instead."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

from evalkit.oracle.doc import Cast, Doc
from evalkit.oracle.policy import Loader, from_dict
from evalkit.oracle.releases import (
    ACCEPTED, EXPIRED, PENDING, REFUSED, UNDETERMINED, Approve, Assumptions, DocView, Release, ReleaseOracle, Rollback, digest,
    layout_only, widening,
)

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
      approve: { to: done, by: [ { role: editor }, { role: admin } ], requires: { type: approval, pass: all } }
      return: { to: draft, by: { role: editor } }
  done:
    access:
      - { who: everyone, serve: latest }
    on: {}
"""

# the same rules, with a comment and another layout
BASE_LAYOUT = BASE.replace("initial: draft\n", "initial: draft   # where a memo starts\n\n").replace(
    "      return: { to: draft, by: { role: editor } }", "      return:   {to: draft,   by: {role: editor}}")


def edit(old: str, new: str, text: str = BASE) -> str:
    assert old in text, old
    return text.replace(old, new)


GUIDANCE = edit('"Under review."', '"Under review by the editors."')
WIDER = edit("      - { who: author, serve: latest }\n    on:\n      upload", "      - { who: author, serve: latest }\n      - { who: { role: editor }, serve: latest }\n    on:\n      upload")
NO_REVIEW = BASE.replace("review", "check")
ONLY_A = edit("values: [A, B]", "values: [A]")
APPROVE_ANY = edit("pass: all", "pass: any")
APPROVE_WHEN = edit("requires: { type: approval, pass: all } }", "requires: { type: approval, pass: all }, when: { level: [A, B] } }")
APPROVE_BY_ORDER = edit("by: [ { role: editor }, { role: admin } ]", "by: [ { role: admin }, { role: editor } ]")
VALUE_SPACE = edit('"Under review."', '"Under  review."')
THIRD = edit('"Draft."', '"Draft, not for use."')

PEOPLE = ("ana", "ben", "cy", "dee")


def oracle(release=PEOPLE, approve=PEOPLE, **assume) -> ReleaseOracle:
    return ReleaseOracle(known=PEOPLE, release_rights=release, approve_rights=approve, assume=Assumptions(**assume))


def at(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def live(o: ReleaseOracle, text: str = BASE, docs=(), when: float = 0.0, who=("ana", "ben")) -> None:
    """Puts `text` in force: its release by the first person, approved by the second."""
    v = o.step(Release(who[0], W, text, at(when), docs=tuple(docs), id=f"live{when}"))
    assert v.status in (PENDING, ACCEPTED), v
    if v.status == PENDING:
        assert o.step(Approve(who[1], W, v.release, digest(text), at(when + 0.1))).status == ACCEPTED
    assert o.in_force()[W] == digest(text)


def in_review(doc_id="d1", level="A", parts=()) -> DocView:
    return DocView(doc_id, "review", {"level": level}, {"approve": list(parts)} if parts else {})


# ── first release; second person; digest; rights ──


def test_first_release_is_pending_until_a_second_person_approves_it():
    # the specification, Release: "Not refused otherwise (any rule differs, or w has no release yet): W′ is kept as pending and σ′ = σ."
    # the specification, Create: "The first release of w is approved"
    o = oracle()
    v = o.step(Release("ana", W, BASE, at(0)))
    assert v.status == PENDING and v.in_force == {W: None} and "first_release" in v.reasons
    assert not o.can_create(W)
    # the specification, Approve: "A second person r′ ≠ r, covered by Rt_app, gives the digest H (SHA-256 of the exact text submitted)
    # of the pending text W′." -> "Rel′(w) = W′"
    a = o.step(Approve("ben", W, v.release, digest(BASE), at(1)))
    assert a.status == ACCEPTED and a.in_force == {W: digest(BASE)} and o.can_create(W)


def test_self_approval_is_refused_and_the_release_stays_pending():
    # the specification, Approve: "A second person r′ ≠ r ... If r′, the right to approve or H fails, the approval is refused and W′ stays pending"
    o = oracle()
    v = o.step(Release("ana", W, BASE, at(0)))
    r = o.step(Approve("ana", W, v.release, digest(BASE), at(1)))
    assert r.status == REFUSED and "same_person" in r.reasons and r.in_force == {W: None}
    assert o.step(Approve("ben", W, v.release, digest(BASE), at(2))).status == ACCEPTED


@pytest.mark.parametrize("given", [None, "", "0" * 64, "digest-of-another-text"])
def test_approval_must_name_the_digest_of_the_released_text(given):
    # the specification, Approve: "gives the digest H (SHA-256 of the exact text submitted) of the pending text W′ ... If r′, the right to approve or
    # H fails, the approval is refused"; the specification: "approves its exact text"
    o = oracle()
    v = o.step(Release("ana", W, BASE, at(0)))
    if given == "digest-of-another-text":
        given = digest(GUIDANCE)
    r = o.step(Approve("ben", W, v.release, given, at(1)))
    assert r.status == REFUSED and {"digest_missing", "digest_other"} & set(r.reasons) and r.in_force == {W: None}


def test_digest_is_sha256_of_the_text():
    # the specification, Approve: "the digest H (SHA-256 of the exact text submitted)"
    import hashlib

    assert digest(BASE) == hashlib.sha256(BASE.encode("utf-8")).hexdigest()


def test_rights_to_release_and_to_approve():
    # the specification, Release: "if r is not covered by Rt_rel"; Approve: "A second person r′ ≠ r, covered by Rt_app";
    # the specification: "a second, known person"; rights are the host's list, read at each step (RS2), and a grant to no known person
    # is refused (RS3), so an unknown person holds no right
    nobody = ReleaseOracle(known=PEOPLE)
    assert nobody.step(Release("ana", W, BASE, at(0))).reasons == ("no_right_to_release",)
    o = oracle(release=("ana", "zed"), approve=("ben", "zed"))
    assert o.step(Release("ben", W, BASE, at(0))).status == REFUSED  # not on the list of release
    assert o.step(Release("zed", W, BASE, at(0))).status == REFUSED  # on the list, not a known person
    v = o.step(Release("ana", W, BASE, at(0)))
    assert o.step(Approve("cy", W, v.release, digest(BASE), at(1))).reasons == ("no_right_to_approve",)  # not on the list of approval
    assert o.step(Approve("zed", W, v.release, digest(BASE), at(1))).status == REFUSED  # not known
    assert o.step(Approve("ben", W, v.release, digest(BASE), at(1))).status == ACCEPTED


def test_unknown_workflow_and_missing_release_are_refused():
    # the specification, Approve: the approver "gives the digest H ... of the pending text W′": with no pending text there is nothing to approve
    o = oracle()
    assert o.step(Approve("ben", "nothing", "r1", digest(BASE), at(0))).status == REFUSED
    o.step(Release("ana", W, BASE, at(0), id="mine"))
    assert o.step(Approve("ben", W, "not-a-release", digest(BASE), at(1))).status == REFUSED
    assert o.step(Approve("ben", "other", "mine", digest(BASE), at(1))).status == REFUSED  # a release of another workflow


# ── what stays pending ──


def test_change_only_in_comments_or_white_space_is_in_force_at_once():
    # the specification, Release: "Not refused, and W′ has the same rules as Rel(w), differing only in comments, white space outside values, or a
    # layout read as the identical rules, such as another key order or quoting: Rel′(w) = W′."
    o = oracle()
    live(o)
    v = o.step(Release("cy", W, BASE_LAYOUT, at(5)))
    assert v.status == ACCEPTED and v.in_force == {W: digest(BASE_LAYOUT)}
    assert layout_only(BASE, BASE_LAYOUT) is True
    # the specification, Release: refused "if W′ is the text of the version in force"
    again = o.step(Release("cy", W, BASE_LAYOUT, at(6)))
    assert again.status == REFUSED and again.reasons == ("text_in_force",) and again.in_force == {W: digest(BASE_LAYOUT)}


def test_indentation_that_changes_the_structure_is_a_rule_change():
    # the specification, Release: a layout is "read as the identical rules"; white space that moves a key changes the rules
    moved = BASE.replace("    guidance: \"Draft.\"", "  guidance: \"Draft.\"")  # white space that moves the guidance out of the state
    assert layout_only(BASE, moved) is False


def test_guidance_change_is_a_rule_change_and_stays_pending():
    # the specification: "one that changes the rules (any change to a guidance text as read, white space included, is a rule change), widens access (a gain, a newer version, a new action, or a way out of a final state) or is a workflow’s first waits until a second, known person approves its exact text"; the specification, Release: "any rule differs"
    o = oracle()
    live(o)
    v = o.step(Release("cy", W, GUIDANCE, at(5)))
    assert v.status == PENDING and v.in_force == {W: digest(BASE)} and v.reasons == ("rules_change",)
    assert o.step(Approve("dee", W, v.release, digest(GUIDANCE), at(6))).in_force == {W: digest(GUIDANCE)}


def test_white_space_inside_a_value_is_a_rule_change():
    # the specification, Release: "white space outside values"; the specification: "any change to a guidance text as read, white space included, is a rule
    # change" (Q12)
    o = oracle()
    live(o)
    v = o.step(Release("cy", W, VALUE_SPACE, at(5)))
    assert v.status == PENDING and v.reasons == ("rules_change",) and "Q12" not in v.questions
    assert layout_only(BASE, VALUE_SPACE) is None  # white space inside a value only
    o2 = oracle(value_whitespace_is_layout=None)  # the question reopened
    live(o2)
    v2 = o2.step(Release("cy", W, VALUE_SPACE, at(5)))
    assert v2.status == UNDETERMINED and "Q12" in v2.questions and set(v2.possible) == {ACCEPTED, PENDING}


def test_widening_stays_pending_and_is_reported():
    # the specification: "one that changes the rules (any change to a guidance text as read, white space included, is a rule change), widens access (a gain, a newer version, a new action, or a way out of a final state) or is a workflow’s first waits until a second, known person approves its exact text"
    o = oracle()
    live(o)
    v = o.step(Release("cy", W, WIDER, at(5)))
    assert v.status == PENDING and v.in_force == {W: digest(BASE)}
    cast = Cast.from_people({"ana": {"org": "O", "unit": "U"}, "ed": {"org": "O", "unit": "U"}})
    ws = {"org": "O", "members": {"ed": "editor"}}
    d = Doc.create(from_dict(yaml.load(BASE, Loader=Loader)), cast, ws, "O", "d1", "ana", "ed", None, {"level": "A"})
    assert isinstance(d, Doc) and d.state == "draft"
    got = widening(BASE, WIDER, [d], ["ana", "ed"])
    assert "gain_open:d1:ed" in got and "gain_find:d1:ed" in got and not [g for g in got if ":ana" in g]
    assert widening(BASE, GUIDANCE, [d], ["ana", "ed"]) == []  # a rule change that widens nothing is still pending (above)
    assert widening(BASE, edit("    on: {}\n", "    on:\n      reopen: { to: draft, by: { role: editor } }\n"), [], []) == ["way_out:done"]


# ── the release check ──


def test_release_refused_when_a_document_is_in_a_state_the_new_version_lacks():
    # the specification, Release: "The release is refused if ... some document d under w has state(h(d)) outside the states of W′"
    o = oracle()
    live(o, docs=[in_review()])
    v = o.step(Release("cy", W, NO_REVIEW, at(5)))
    assert v.status == REFUSED and v.reasons == ("state_missing:d1:review",) and v.in_force == {W: digest(BASE)}
    ok = o.step(Release("cy", W, NO_REVIEW, at(6), docs=(DocView("d1", "done", {"level": "A"}),)))  # no document in review any more
    assert ok.status == PENDING
    # the same text again, against the same version in force, while that one is pending: the specification, Release (Q2)
    assert o.step(Release("cy", W, NO_REVIEW, at(7))).reasons == ("identical_pending",)


def test_release_refused_when_a_document_holds_a_value_the_new_version_does_not_allow():
    # the specification, Release: "a value in cho(h(d)) that W′ does not declare (in attributes or as an option of choose) or allow". This case takes
    # an attribute value the new version does not allow.
    o = oracle()
    live(o, docs=[in_review(level="B")])
    v = o.step(Release("cy", W, ONLY_A, at(5)))
    assert v.status == REFUSED and v.reasons == ("value_not_allowed:d1:level=B",)
    o2 = oracle()
    live(o2, docs=[in_review(level="A")])
    assert o2.step(Release("cy", W, ONLY_A, at(5))).status == PENDING


def test_release_refused_when_parts_of_a_changed_action_are_half_collected():
    # the specification, Release: "pend(h(d), a) not empty for an action a that W′ removes or defines differently in that state"
    o = oracle()
    live(o, docs=[in_review(parts=["ed1"])])
    v = o.step(Release("cy", W, APPROVE_ANY, at(5)))
    assert v.status == REFUSED and v.reasons == ("parts_pending_changed_action:d1:approve",)
    assert o.step(Release("cy", W, GUIDANCE, at(6))).status == PENDING  # the action is unchanged: parts may be pending
    o2 = oracle()
    live(o2, docs=[in_review()])  # no parts pending
    assert o2.step(Release("cy", W, APPROVE_ANY, at(5))).status == PENDING


def test_removed_action_with_parts_pending_is_refused():
    # the specification, Release: "an action a that W′ removes"
    o = oracle()
    live(o, docs=[in_review(parts=["ed1"])])
    no_approve = edit("      approve: { to: done, by: [ { role: editor }, { role: admin } ], requires: { type: approval, pass: all } }\n", "")
    assert o.step(Release("cy", W, no_approve, at(5))).reasons == ("parts_pending_changed_action:d1:approve",)


def test_a_changed_when_is_defined_differently_and_another_order_of_by_is_not():
    # the specification, Release: "(in its target, who may take it, compared as the set of terms named, requirement, slots, options, event, when or unless)" (Q6, Q7)
    o = oracle()
    live(o, docs=[in_review(parts=["ed1"])])
    v = o.step(Release("cy", W, APPROVE_WHEN, at(5)))
    assert v.status == REFUSED and v.reasons == ("parts_pending_changed_action:d1:approve",) and "Q6" not in v.questions
    o3 = oracle()
    live(o3, docs=[in_review(parts=["ed1"])])
    b = o3.step(Release("cy", W, APPROVE_BY_ORDER, at(5)))
    assert b.status == PENDING and b.questions == ()  # the same set of terms; still a new text with another rule order, so pending


def test_parts_pending_read_from_an_oracle_document():
    # the specification, pend(h, a): "People with a part(a, ·) entry in the run of part and evidence entries at the end of h."
    cast = Cast.from_people({"ana": {"org": "O", "unit": "U"}, "e1": {"org": "O", "unit": "U"}, "e2": {"org": "O", "unit": "U"}})
    ws = {"org": "O", "members": {"e1": "editor", "e2": "editor"}}
    d = Doc.create(from_dict(yaml.load(BASE, Loader=Loader)), cast, ws, "O", "d1", "ana", "e1", None, {"level": "B"})
    assert d.apply("ana", "submit").allowed and d.apply("e1", "approve").allowed and d.state == "review"
    view = DocView.from_oracle(d)
    assert (view.state, view.values, view.pending) == ("review", {"level": "B"}, {"approve": ["e1"]})


def test_release_check_is_made_again_at_approval_and_a_failure_expires_the_release():
    # the specification, Approve: "W′ expires unless ... the premises of Release hold again in the current σ"
    o = oracle()
    live(o, docs=[DocView("d1", "draft", {"level": "A"})])
    v = o.step(Release("cy", W, NO_REVIEW, at(5)))
    assert v.status == PENDING
    a = o.step(Approve("dee", W, v.release, digest(NO_REVIEW), at(6), docs=(in_review(),)))  # d1 has moved to review meanwhile
    assert a.status == EXPIRED and a.reasons == ("check:state_missing:d1:review",) and a.in_force == {W: digest(BASE)}
    # the specification, Approve: "an approval of a release already approved or expired is refused", even when the check would now hold
    again = o.step(Approve("dee", W, v.release, digest(NO_REVIEW), at(7), docs=(DocView("d1", "draft", {"level": "A"}),)))
    assert again.status == REFUSED and again.reasons == ("release_expired",) and again.in_force == {W: digest(BASE)}


# ── expiry ──


def test_release_expires_when_another_version_was_released_meanwhile():
    # the specification, Approve: "W′ expires unless ... no other version of w was released since (a newer pending release does not count)"
    o = oracle()
    live(o)
    p1 = o.step(Release("cy", W, GUIDANCE, at(5)))
    p2 = o.step(Release("cy", W, WIDER, at(6)))
    assert o.step(Approve("dee", W, p2.release, digest(WIDER), at(7))).status == ACCEPTED
    a = o.step(Approve("dee", W, p1.release, digest(GUIDANCE), at(8)))
    assert a.status == EXPIRED and a.reasons == ("another_version_released",) and a.in_force == {W: digest(WIDER)}


def test_a_comment_release_meanwhile_also_expires_a_pending_release():
    # the specification: a layout-only text is released at once, so "no other version of w was released since" fails (Q15 names the consequence)
    o = oracle()
    live(o)
    p = o.step(Release("cy", W, GUIDANCE, at(5)))
    c = o.step(Release("cy", W, BASE_LAYOUT, at(6)))
    assert c.status == ACCEPTED and "Q15" in c.questions
    assert o.step(Approve("dee", W, p.release, digest(GUIDANCE), at(7))).status == EXPIRED


def test_an_approval_of_a_release_already_expired_is_refused():
    # the specification, Approve: "an approval of a release already approved or expired is refused"
    o = oracle()
    live(o, docs=[DocView("d1", "draft", {"level": "A"})])
    v = o.step(Release("cy", W, NO_REVIEW, at(5)))
    o.step(Approve("dee", W, v.release, digest(NO_REVIEW), at(6), docs=(in_review(),)))
    again = o.step(Approve("ana", W, v.release, digest(NO_REVIEW), at(7)))
    assert again.status == REFUSED and again.reasons == ("release_expired",) and o.releases[v.release].status == EXPIRED
    both = o.step(Approve("cy", W, v.release, digest(NO_REVIEW), at(8)))  # the same person, on an expired release
    assert both.status == REFUSED and both.reasons == ("same_person", "release_expired") and "Q4" not in both.questions
    assert oracle_after_expiry(refusal_before_expiry=None) == UNDETERMINED  # the question reopened
    assert oracle_after_expiry(refusal_before_expiry=True) == REFUSED
    assert oracle_after_expiry(refusal_before_expiry=False) == EXPIRED


def oracle_after_expiry(**assume) -> str:
    """Q4: an approval by the releaser (refused: same person) of a release still pending but made more than 24 hours ago (it would expire)."""
    o = oracle(**assume)
    live(o)
    v = o.step(Release("cy", W, GUIDANCE, at(5)))
    return o.step(Approve("cy", W, v.release, digest(GUIDANCE), at(30))).status


def test_each_pending_release_can_be_approved_once():
    # the specification, Approve: "an approval of a release already approved or expired is refused"; approving an approved release is refused
    o = oracle()
    live(o)
    v = o.step(Release("cy", W, GUIDANCE, at(5)))
    assert o.step(Approve("dee", W, v.release, digest(GUIDANCE), at(6))).status == ACCEPTED
    again = o.step(Approve("ana", W, v.release, digest(GUIDANCE), at(7)))
    assert again.status == REFUSED and again.reasons == ("release_accepted",) and again.in_force == {W: digest(GUIDANCE)}
    o2 = oracle(approve_not_pending=None)  # the question reopened
    live(o2)
    v2 = o2.step(Release("cy", W, GUIDANCE, at(5)))
    o2.step(Approve("dee", W, v2.release, digest(GUIDANCE), at(6)))
    assert o2.step(Approve("ana", W, v2.release, digest(GUIDANCE), at(7))).status == UNDETERMINED


def test_a_refused_release_changes_nothing():
    # the specification, Release: "Refused: σ′ = σ."
    o = oracle()
    live(o, docs=[in_review()])
    v = o.step(Release("cy", W, NO_REVIEW, at(5)))
    assert v.status == REFUSED and v.in_force == {W: digest(BASE)}
    a = o.step(Approve("dee", W, v.release, digest(NO_REVIEW), at(6)))
    assert a.status != ACCEPTED and a.in_force == {W: digest(BASE)}


def test_a_pending_release_expires_after_24_hours():
    # the specification, Approve: "W′ expires unless ... the release was made no more than 24 hours ago" (Q1)
    for hours, want in ((23, ACCEPTED), (24, ACCEPTED), (25, EXPIRED), (72, EXPIRED)):
        o = oracle()
        live(o)
        v = o.step(Release("cy", W, GUIDANCE, at(5)))
        got = o.step(Approve("dee", W, v.release, digest(GUIDANCE), at(5 + hours)))
        assert got.status == want and "Q1" not in got.questions, (hours, got)
        if want == EXPIRED:
            assert got.reasons == ("time_limit",) and got.in_force == {W: digest(BASE)}
    # the question left open (no limit set): no expiry, Q1 named
    o = oracle(pending_lifetime=None)
    live(o)
    v = o.step(Release("cy", W, GUIDANCE, at(5)))
    a = o.step(Approve("dee", W, v.release, digest(GUIDANCE), at(5 + 72)))
    assert a.status == ACCEPTED and "Q1" in a.questions
    o3 = oracle(at_limit_expired=None)
    live(o3)
    v3 = o3.step(Release("cy", W, GUIDANCE, at(5)))
    assert o3.step(Approve("dee", W, v3.release, digest(GUIDANCE), at(29))).status == UNDETERMINED


# ── replaced and identical pending releases ──


def test_a_second_pending_release_leaves_the_first_pending_by_the_written_rules():
    # the specification: "W′ is kept as pending"; Approve: "(a newer pending release does not count)"; nothing ends an older pending release (Q3)
    o = oracle()
    live(o)
    p1 = o.step(Release("cy", W, GUIDANCE, at(5)))
    p2 = o.step(Release("cy", W, WIDER, at(6)))
    assert p2.status == PENDING and "Q3" in p2.questions
    assert o.step(Approve("dee", W, p1.release, digest(GUIDANCE), at(7))).status == ACCEPTED
    o2 = oracle(new_pending_ends_older=True)
    live(o2)
    q1 = o2.step(Release("cy", W, GUIDANCE, at(5)))
    o2.step(Release("cy", W, WIDER, at(6)))  # under this reading the older release expires here
    # the specification, Approve: "an approval of a release already approved or expired is refused"
    late = o2.step(Approve("dee", W, q1.release, digest(GUIDANCE), at(7)))
    assert late.status == REFUSED and late.reasons == ("release_expired",) and o2.releases[q1.release].status == EXPIRED


def test_the_same_text_pending_against_the_same_version_is_refused():
    # the specification, Release: "The release is refused ... if a release of the same text, made against the same current version of w, is still
    # pending." (Q2)
    o = oracle()
    live(o)
    p1 = o.step(Release("cy", W, GUIDANCE, at(5)))
    p2 = o.step(Release("dee", W, GUIDANCE, at(6)))
    assert p2.status == REFUSED and p2.reasons == ("identical_pending",) and "Q2" not in p2.questions
    assert o.step(Approve("dee", W, p1.release, digest(GUIDANCE), at(7))).status == ACCEPTED  # the first stays pending


def test_the_same_text_pending_against_an_earlier_version_is_no_reason():
    # the specification, Release: "made against the same current version of w": a twin made before another version was released does not count
    o = oracle()
    live(o)
    p1 = o.step(Release("cy", W, GUIDANCE, at(5)))
    p2 = o.step(Release("cy", W, THIRD, at(5.5)))
    assert o.step(Approve("dee", W, p2.release, digest(THIRD), at(6))).status == ACCEPTED
    p3 = o.step(Release("dee", W, GUIDANCE, at(7)))
    assert p3.status == PENDING and p3.release != p1.release
    assert o.step(Approve("dee", W, p1.release, digest(GUIDANCE), at(8))).status == EXPIRED  # another version was released since
    assert o.step(Approve("ana", W, p3.release, digest(GUIDANCE), at(8))).status == ACCEPTED


@pytest.mark.parametrize("mode, want, same_id", [(None, PENDING, False), ("new", PENDING, False), ("same", PENDING, True), ("refused", REFUSED, False)])
def test_identical_pending_release_under_each_reading(mode, want, same_id):
    # the readings of Q2 kept for testing; None reopens the question
    o = oracle(identical_pending=mode)
    live(o)
    p1 = o.step(Release("cy", W, GUIDANCE, at(5)))
    p2 = o.step(Release("dee", W, GUIDANCE, at(6)))
    assert p2.status == want and ("Q2" in p2.questions) == (mode is None) and (p2.release == p1.release) == same_id


# ── rollback ──


def test_rollback_by_digest_goes_through_release_and_approval():
    # the specification, Rollback: "Release of any earlier version of w that the system holds (every version submitted is kept, released or not),
    # named by its digest." "As Release and Approve."
    o = oracle()
    live(o)
    v = o.step(Release("cy", W, GUIDANCE, at(5)))
    o.step(Approve("dee", W, v.release, digest(GUIDANCE), at(6)))
    r = o.step(Rollback("cy", W, digest(BASE), at(7)))
    assert r.status == PENDING and r.in_force == {W: digest(GUIDANCE)}
    assert o.step(Approve("cy", W, r.release, digest(BASE), at(8))).status == REFUSED  # the same person
    assert o.step(Approve("dee", W, r.release, digest(BASE), at(8))).in_force == {W: digest(BASE)}


def test_rollback_is_checked_as_a_release():
    # the specification, Rollback: "As Release and Approve." -> the release check and the rights apply
    o = oracle(release=("ana", "cy"), approve=("ben", "dee"))
    live(o, docs=[DocView("d1", "draft", {"level": "A"})])
    v = o.step(Release("cy", W, NO_REVIEW, at(5)))
    o.step(Approve("dee", W, v.release, digest(NO_REVIEW), at(6)))
    assert o.step(Rollback("dee", W, digest(BASE), at(7))).reasons == ("no_right_to_release",)
    blocked = o.step(Rollback("cy", W, digest(BASE), at(8), docs=(DocView("d1", "check", {"level": "A"}),)))
    assert blocked.status == REFUSED and blocked.reasons == ("state_missing:d1:check",)


def test_rollback_to_an_unknown_digest_is_refused():
    # the specification, Rollback: "any earlier version of w that the system holds ..., named by its digest"
    o = oracle()
    live(o)
    assert o.step(Rollback("cy", W, digest("not a version"), at(5))).reasons == ("no_such_version",)


def test_rollback_to_any_earlier_version_released_or_not():
    # the specification, Rollback: "Release of any earlier version of w that the system holds (every version submitted is kept, released or not),
    # named by its digest." (Q10); the version in force is not "earlier", refused (Q11)
    o = oracle()
    live(o)
    for i, text in enumerate((GUIDANCE, THIRD)):
        v = o.step(Release("cy", W, text, at(5 + i)))
        o.step(Approve("dee", W, v.release, digest(text), at(5.5 + i)))
    for target in (GUIDANCE, BASE):  # the previous version, and one before it
        r = o.step(Rollback("cy", W, digest(target), at(9)))
        assert r.status == PENDING and "Q10" not in r.questions
    cur = o.step(Rollback("cy", W, digest(THIRD), at(9)))
    assert cur.status == REFUSED and cur.reasons == ("rollback_to_version_in_force",)
    o3 = oracle()
    live(o3)
    o3.step(Release("cy", W, WIDER, at(5)))  # submitted, never released
    r = o3.step(Rollback("cy", W, digest(WIDER), at(6)))
    assert r.status == REFUSED and r.reasons == ("identical_pending",)  # as Release: the same text is still pending against this version
    t = o3.step(Release("cy", W, THIRD, at(6.5)))
    o3.step(Approve("dee", W, t.release, digest(THIRD), at(7)))
    assert o3.step(Rollback("cy", W, digest(WIDER), at(8))).status == PENDING  # released or not; the twin was made against another version
    # the questions reopened
    o4 = oracle(rollback_any_earlier=None, rollback_unreleased=None)
    live(o4)
    for i, text in enumerate((GUIDANCE, THIRD)):
        v = o4.step(Release("cy", W, text, at(5 + i)))
        o4.step(Approve("dee", W, v.release, digest(text), at(5.5 + i)))
    beyond = o4.step(Rollback("cy", W, digest(BASE), at(9)))
    assert beyond.status == UNDETERMINED and "Q10" in beyond.questions


# ── the missing-document rule; validity ──


def test_release_refused_when_the_world_lacks_documents_the_repository_holds():
    # the specification, Release: refused "if the system does not hold every document of w that the repository holds"
    o = oracle()
    live(o, docs=[in_review()])
    v = o.step(Release("cy", W, GUIDANCE, at(5), repository=frozenset({"d1", "d2"})))
    assert v.status == REFUSED and v.reasons == ("world_lacks:d2",)


def test_the_missing_document_rule_has_one_direction_at_release_and_at_approval():
    # the specification, Release: refused "if the system does not hold every document of w that the repository holds"; Approve: "the premises of
    # Release hold again in the current σ" (Q9). A live document the repository lacks is no reason.
    o = oracle()
    live(o, docs=[in_review("d1"), in_review("d2")])
    v = o.step(Release("cy", W, GUIDANCE, at(5)))
    a = o.step(Approve("dee", W, v.release, digest(GUIDANCE), at(6), docs=(in_review("d1"),), repository=frozenset({"d1", "d2"})))
    assert a.status == EXPIRED and a.reasons == ("check:world_lacks:d2",)
    o2 = oracle()
    live(o2, docs=[in_review("d1"), in_review("d2")])
    r = o2.step(Release("cy", W, GUIDANCE, at(5), repository=frozenset({"d1"})))
    assert r.status == PENDING and "Q9" not in r.questions
    assert o2.step(Approve("dee", W, r.release, digest(GUIDANCE), at(6), repository=frozenset({"d1"}))).status == ACCEPTED
    o3 = oracle(world_not_in_repo_at_release=None)  # the question reopened
    live(o3, docs=[in_review("d1"), in_review("d2")])
    at_release = o3.step(Release("cy", W, GUIDANCE, at(5), repository=frozenset({"d1"})))
    assert at_release.status == UNDETERMINED and "Q9" in at_release.questions


def test_invalid_file_is_refused_and_the_rules_stay():
    # the specification, Release: "The release is refused if W′ is not a valid workflow file"; "Refused: σ′ = σ"; the specification: "A saved workflow
    # file is only staged until it is released"
    o = oracle()
    live(o)
    for bad in ("states: [", "name: x\ninitial: nowhere\nstates: { a: {} }\n", edit("values: [A, B]", "values: [1, 2]")):
        v = o.step(Release("cy", W, bad, at(5)))
        assert v.status == REFUSED and "invalid_file" in v.reasons and v.in_force == {W: digest(BASE)}
    assert o.step(Release("cy", W, GUIDANCE, at(6), valid=False)).reasons == ("invalid_file",)


def test_workflows_are_released_separately():
    # the specification: "Rel(w): The released version of the workflow named w."; the specification, Approve: "Rel′(w) = W′, in one step for every document under w"
    o = oracle()
    live(o)
    v = o.step(Release("cy", "other", BASE, at(5)))
    assert v.status == PENDING and v.in_force == {W: digest(BASE), "other": None}
    assert o.step(Approve("dee", "other", v.release, digest(BASE), at(6))).in_force == {W: digest(BASE), "other": digest(BASE)}


# ── independence ──

SCRIPT = r'''
import sys
sys.path[:0] = [sys.argv[1]]
from datetime import datetime
from evalkit.oracle.releases import ReleaseOracle, Release, Approve, digest
o = ReleaseOracle(known={"a", "b"}, release_rights={"a"}, approve_rights={"b"})
text = "name: w\ninitial: s\nstates:\n  s:\n    on: {}\n"
v = o.step(Release("a", "w", text, datetime(2026, 1, 1)))
assert o.step(Approve("b", "w", v.release, digest(text), datetime(2026, 1, 1))).status == "accepted"
print(sorted(m for m in sys.modules if m == "docflow" or m.startswith("docflow.")))
'''


def test_the_release_oracle_imports_nothing_from_docflow():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    out = subprocess.run([sys.executable, "-I", "-c", SCRIPT, str(ROOT / "eval")], capture_output=True, text=True, env=env, cwd=ROOT / "eval")
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]", out.stdout
    assert "docflow" not in (ROOT / "eval" / "evalkit" / "oracle" / "releases.py").read_text(encoding="utf-8").replace("from `docflow`", "")
