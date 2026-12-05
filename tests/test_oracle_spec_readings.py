"""The oracle against the specification, on hand-written cases: choices an approval requires, staff changes, the person-change and invite
steps of the release world, releases that differ only in layout, access rules without `who`, and the points on which the specification is
silent. Each case quotes the sentence it rests on: the language reference, the specification; a case on a silent point states the reading the oracle takes."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

from evalkit.oracle import who as Wh
from evalkit.oracle.doc import Cast, Doc, Person, version_sha
from evalkit.oracle.policy import InvalidPolicy, Loader, from_dict, load_policy
from evalkit.oracle.release_steps import (
    ACCEPTED, PENDING, REFUSED, Act, Create, Diverged, Invite, PersonChange, Reload, ReleaseWorld, Rights, either_order, grant_problems, serial_orders,
)
from evalkit.oracle.releases import Approve, Assumptions, DocView, Release, ReleaseOracle, Rollback, digest, layout_only, release_check

ROOT = Path(__file__).parent.parent
T0 = datetime(2026, 1, 5, 9, 0)


def at(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def policy(text: str):
    return from_dict(yaml.load(text, Loader=Loader))


def doc(text_or_policy, cast, doc_id="d1", owner="o", ws=None, **kw):
    p = policy(text_or_policy) if isinstance(text_or_policy, str) else text_or_policy
    ws = ws if ws is not None else {"org": "O", "members": {}}
    d = Doc.create(p, cast, ws, "O", doc_id, owner, kw.pop("creator", None), kw.pop("assign", None), kw.pop("attrs", None), kw.pop("invited", ()))
    assert isinstance(d, Doc), d
    return d


# ── the knowledge asset: choices, slots and options ──

KA = load_policy(ROOT / "workflows" / "knowledge_asset.yml")
KA_CAST = {"au": {"org": "O", "unit": "U"}, "km": {"org": "O", "unit": "U", "groups": ["knowledge management"]},
           "c1": {"org": "O", "unit": "U", "groups": ["committee"]}, "c2": {"org": "O", "unit": "U", "groups": ["committee"]},
           "c3": {"org": "O", "unit": "U", "groups": ["committee"]}, "r1": {"org": "O", "unit": "V"}}


def asset_in_quality_assurance():
    d = doc(KA, Cast.from_people(KA_CAST), owner="au")
    assert d.apply("au", "submit").allowed
    assert d.apply("km", "form_committee", {"committee": ["c1", "c2", "c3"]}).allowed
    assert d.state == "quality_assurance"
    return d


def test_a_level_typed_into_the_approval_does_not_meet_requires_choices():
    # the specification: "an approval may require that a choice, such as a level, has already been made (requires: choices)"
    d = asset_in_quality_assurance()
    before = list(d.entries)
    for inp in ({"level": "public"}, {}):
        assert d.decide("c1", "approve", inp).reason == "choice_needed"
    assert d.entries == before
    # once the level is set, the committee approves; the guidance names it
    assert d.apply("c1", "set_level", {"level": "public", "readers": []}).allowed
    assert d.apply("c1", "approve").allowed and d.apply("c2", "approve").allowed and d.state == "disseminated"
    assert d.guidance("r1") == "Approved asset; mention its level (public)."


CHOOSES_AND_REQUIRES = """\
name: x
initial: s
states:
  s:
    access: [ { who: anyone, serve: latest } ]
    on:
      approve: { to: t, by: anyone, choose: { level: [a, b] }, requires: { type: approval, pass: any, choices: [level] } }
  t:
    access: [ { who: anyone, serve: latest } ]
    on: {}
"""


def test_a_choice_the_same_action_makes_has_not_already_been_made():
    # the specification: "has already been made": a value chosen by the approving action itself is not yet a choice in h
    d = doc(CHOOSES_AND_REQUIRES, Cast.from_people({"o": {"org": "O"}}))
    assert d.decide("o", "approve", {"level": "a"}).reason == "choice_needed"


# ── a staff change recounts every document ──

BOARD = """\
name: board
initial: s
states:
  s:
    access: [ { who: anyone, serve: latest } ]
    on:
      ok: { to: t, by: { position: board }, requires: { type: approval, pass: all } }
      ok_role: { to: t, by: { role: editor }, requires: { type: approval, pass: all } }
  t:
    access: [ { who: anyone, serve: latest } ]
    on: {}
"""


def test_a_move_recounts_every_document_with_a_round_in_progress():
    # language reference, staff changes: "every document whose people's parts of an action are being collected in the round is counted again"
    cast = Cast.from_people({"o": {"org": "O"}, "a": {"org": "O", "positions": ["board"]}, "b": {"org": "O", "positions": ["board"]}})
    A, B = doc(BOARD, cast, "A"), doc(BOARD, cast, "B")
    for d in (A, B):
        assert d.apply("a", "ok").allowed and d.state == "s"
    A.move("b", positions=())
    assert A.state == "t" and B.state == "t"
    assert B.entries[-2:] == [("completed", "ok", ("a",), "staff_change"), ("state", "t")]


def test_a_workspace_role_change_reaches_every_document_of_the_workspace():
    cast = Cast.from_people({"o": {"org": "O"}, "a": {"org": "O"}, "b": {"org": "O"}})
    ws = {"org": "O", "members": {"a": "editor", "b": "editor"}}
    A, B = doc(BOARD, cast, "A", ws=ws), doc(BOARD, cast, "B", ws=ws)
    for d in (A, B):
        assert d.apply("a", "ok_role").allowed
    A.set_workspace({"a": "editor"})
    assert A.state == "t" and B.state == "t" and B.workspace["members"] == {"a": "editor"}


# ── person change and invite steps of the release world ──

BASE = """\
name: memo
initial: draft
states:
  draft:
    access:
      - { who: [author, invited], serve: latest }
    on:
      submit: { to: review, by: author }
      comment: { to: draft, by: invited }
  review:
    access:
      - { who: author, serve: latest }
    on:
      back: { to: draft, by: author }
"""
GUIDE = BASE.replace("  draft:\n", "  draft:\n    guidance: \"Draft.\"\n", 1)
W = "memo"
KNOWN = ("ben", "cy", "dee", "fay", "o", "x")


def world(**kw) -> ReleaseWorld:
    w = ReleaseWorld(known=KNOWN, release_rights=("ben",), approve_rights=("cy",), directory={"fay": Person("fay", "O", "U", (), ("director",))},
                     **kw)
    v = w.step(Release("ben", W, BASE, at(0), id="first"))
    assert w.step(Approve("cy", W, "first", digest(BASE), at(0.1))).status == ACCEPTED, v
    cast = Cast.from_people({p: {"org": "O", "unit": "U"} for p in KNOWN})
    w.add(W, doc(BASE, cast))
    assert w.step(Rights(release=("dee",), approve=({"position": "director"},))).status == ACCEPTED
    return w


def by_order(outs):
    return {o.order: o for o in outs}


def test_a_person_change_moves_a_right_held_through_a_position():
    # the specification, Person change: "Dir′ is Dir with the new record for p ... Later requests read Dir′"; the specification, Rt: "Read at each step"
    w = world()
    w.step(Release("dee", W, GUIDE, at(1), id="g"))
    outs = by_order(either_order(w, Approve("fay", W, "g", digest(GUIDE), at(2)), PersonChange("fay", {"positions": ("staff",)})))
    assert outs["between_first"].answers[1].reasons == ("no_right_to_approve",)
    assert outs["between_first"].state["releases"]["g"] == PENDING
    assert outs["step_first"].answers[0].status == ACCEPTED
    # gained through a move
    w2 = world()
    w2.step(Release("dee", W, GUIDE, at(1), id="g"))
    assert w2.step(Approve("cy", W, "g", digest(GUIDE), at(2))).reasons == ("no_right_to_approve",)
    assert w2.step(PersonChange("cy", {"positions": ("director",)})).status == ACCEPTED
    assert w2.step(Approve("cy", W, "g", digest(GUIDE), at(3))).status == ACCEPTED


def test_an_invitation_and_an_action_overlap():
    # the specification, Invite: "inv′(d) = inv(d) ∪ {p}"; closing lines: "the result is that of one of their two serial orders"
    w = world()
    assert w.open("x", "d1") is None
    outs = by_order(serial_orders(w, Act("x", "d1", "comment"), Invite("d1", "x")))
    assert [a.status for a in outs["between_first"].answers] == [ACCEPTED, ACCEPTED]
    assert [a.status for a in outs["step_first"].answers] == [REFUSED, ACCEPTED]
    assert w.step(Invite("d1", "x")).status == ACCEPTED and w.open("x", "d1") == 1


def test_a_person_change_recounts_the_world_s_documents():
    w = ReleaseWorld(known=("ben", "cy", "o", "a", "b"), release_rights=("ben",), approve_rights=("cy",))
    w.step(Release("ben", "board", BOARD, at(0), id="f"))
    w.step(Approve("cy", "board", "f", digest(BOARD), at(0.1)))
    cast = Cast.from_people({"o": {"org": "O"}, "a": {"org": "O", "positions": ["board"]}, "b": {"org": "O", "positions": ["board"]}})
    for i in ("A", "B"):
        w.add("board", doc(BOARD, cast, i))
        assert w.step(Act("a", i, "ok")).status == ACCEPTED
    assert w.step(PersonChange("b", {"positions": ()})).status == ACCEPTED
    assert w.docs["A"].state == "t" and w.docs["B"].state == "t"


# ── another key order or quoting is the same rules ──


def test_another_key_order_or_quoting_is_in_force_at_once():
    # the specification, Release: "a layout read as the identical rules, such as another key order or quoting: Rel′(w) = W′"
    reordered = BASE.replace("{ who: [author, invited], serve: latest }", "{ serve: latest, who: [author, invited] }")
    quoted = BASE.replace("by: author }", "by: \"author\" }")
    for text in (reordered, quoted):
        assert layout_only(BASE, text) is True
        w = world()
        a = w.step(Release("dee", W, text, at(1)))
        assert a.status == ACCEPTED and w.snapshot()["in_force"] == {W: digest(text)}
    assert layout_only(BASE, BASE.replace("submit: { to: review", "submit: { to: draft")) is False


# ── three questions the specification settles ──


def test_white_space_in_guidance_refused_and_late_and_when_unless():
    # the specification: "any change to a guidance text as read, white space included, is a rule change"
    w = world()
    w.step(Release("dee", W, GUIDE, at(1), id="g"))
    w.step(Approve("fay", W, "g", digest(GUIDE), at(2)))
    assert w.step(Release("dee", W, GUIDE.replace('"Draft."', '"Draft. "'), at(3))).status == PENDING
    # the specification, Approve: "If r′, the right to approve or H fails, the approval is refused and W′ stays pending"
    w.step(Release("dee", W, BASE, at(4), id="late"))
    a = w.step(Approve("fay", W, "late", digest(GUIDE), at(40)))  # another digest, 36 h later
    assert a.status == REFUSED and w.snapshot()["releases"]["late"] == PENDING
    # the specification, Release: "(in its target, who may take it, compared as the set of terms named, requirement, slots, options, event, when or unless)"
    o = ReleaseOracle(known=("a", "b"), release_rights=("a",), approve_rights=("b",))
    old, new = policy(BOARD), policy(BOARD.replace("pass: all } }\n      ok_role", "pass: all }, unless: { x: y } }\n      ok_role", 1))
    reasons, qs = release_check(old, new, [DocView("A", "s", {}, {"ok": ["a"]})], Assumptions())
    assert reasons == ["parts_pending_changed_action:A:ok"] and qs == ()


# ── an access rule without `who` ──


def test_an_access_rule_without_who_is_refused_at_load():
    # an access rule without `who` is refused at load (fail closed), as one without `serve`; it is never read as covering
    # everyone, which would widen access
    for rule in ("- { serve: latest }", "- { who: , serve: latest }"):
        with pytest.raises(InvalidPolicy):
            policy(BASE.replace("- { who: [author, invited], serve: latest }", rule))
    # a release of such a text is refused as not a valid workflow file, and the rules in force stay
    w = world()
    a = w.step(Release("dee", W, BASE.replace("- { who: [author, invited], serve: latest }", "- { serve: latest }"), at(1)))
    assert a.status == REFUSED and "invalid_file" in a.reasons and w.snapshot()["in_force"] == {W: digest(BASE)}


# ── points on which the specification is silent: the reading the oracle takes ──


def test_role_is_the_strongest_role_only():
    cast = Cast.from_people({"o": {"org": "O"}, "p": {"org": "O", "groups": ["eds"]}})
    d = doc(BASE, cast, ws={"org": "O", "members": {"p": "viewer"}, "group_roles": {"eds": "editor"}})
    assert Wh.covers({"role": "editor"}, cast["p"], d, "act") and not Wh.covers({"role": "viewer"}, cast["p"], d, "act")


def test_from_and_except_read_terms_as_by_does():
    text = """\
name: x
initial: s
states:
  s:
    access: [ { who: anyone, serve: latest } ]
    on:
      name_org: { to: s, by: anyone, assign: { team: { from: organization } } }
      name_public: { to: s, by: anyone, assign: { team: { from: public } } }
"""
    cast = Cast.from_people({"o": {"org": "O"}, "m": {"org": "O"}})
    d = doc(text, cast, ws={"org": "O", "members": {"m": "editor"}})
    assert d.decide("o", "name_org", {"team": ["m"]}).allowed  # acting: organization includes role holders
    assert d.decide("o", "name_public", {"team": ["m"]}).reason == "assignment_invalid"  # public acts nobody


def test_an_access_rule_without_serve_is_refused_at_load():
    with pytest.raises(InvalidPolicy):
        policy(BASE.replace("{ who: author, serve: latest }", "{ who: author }"))
    for f in sorted((ROOT / "workflows").glob("*.yml")):
        load_policy(f)  # every workflow file has `serve` on every rule


def test_a_placeholder_is_filled_from_the_choice():
    d = asset_in_quality_assurance()
    d.apply("c1", "set_level", {"level": "unit", "readers": []})
    d.apply("c1", "approve"), d.apply("c2", "approve")
    # "{name}" is filled from the choice
    assert d.guidance() == "Approved asset; mention its level (unit)."


def test_the_digest_joins_passages_with_a_blank_line():
    assert version_sha(["one", "two"]) == hashlib.sha256(b"one\n\ntwo").hexdigest()


def test_a_min_0_slot_left_out_is_named_empty():
    d = asset_in_quality_assurance()
    d.apply("c1", "set_level", {"level": "named", "readers": ["r1"]})
    d.apply("c1", "approve"), d.apply("c2", "approve")
    assert d.state == "disseminated" and d.access("r1") is not None
    assert d.apply("c1", "set_level", {"level": "named"}).allowed
    assert d.assigned["readers"] == () and d.access("r1") is None


def test_an_undeclared_slot_or_option_is_refused():
    d = asset_in_quality_assurance()
    before = list(d.entries)
    assert d.decide("c1", "set_level", {"level": "unit", "readers": [], "extra": ["r1"]}).reason == "assignment_invalid"
    assert d.decide("c1", "set_level", {"level": "unit", "readers": [], "tone": "x"}).reason == "choice_needed"
    assert d.decide("c1", "approve", {"level": "unit"}).reason == "choice_needed"
    assert d.entries == before


def test_a_min_0_slot_may_be_left_out_at_creation():
    text = BASE.replace("initial: draft\n", "initial: draft\ncreate:\n  by: anyone\n  assign:\n    team: { from: anyone, min: 0 }\n")
    d = doc(text, Cast.from_people({"o": {"org": "O"}}))
    assert d.assigned == {} and d.state == "draft"


def test_approving_an_approved_release_is_refused():
    w = world()
    w.step(Release("dee", W, GUIDE, at(1), id="g"))
    assert w.step(Approve("fay", W, "g", digest(GUIDE), at(2))).status == ACCEPTED
    assert w.step(Approve("fay", W, "g", digest(GUIDE), at(3))).status == REFUSED


def test_a_choose_option_declares_a_value():
    # the knowledge asset has no `attributes`; a level set by `set_level` is declared by its options
    new = KA
    reasons, qs = release_check(KA, new, [DocView("d1", "disseminated", {"level": "public"})], Assumptions())
    assert reasons == [] and qs == ()


def test_a_rollback_to_the_version_in_force_is_refused():
    w = world()
    assert w.step(Rollback("dee", W, digest(BASE), at(1))).reasons == ("rollback_to_version_in_force",)


@pytest.mark.parametrize("term", ["author", "invited", "unit", "public", "organization", {"role": "editor"},
                                  {"assigned": "team"}, {"same": {"unit": "unit"}}, {"all": [{"group": "g"}, "unit"]}])
def test_terms_through_a_document_are_refused_in_a_grant(term):
    # the specification, Grant rights: "if a term covers people only through a document (author, invited, unit, assigned, same, public, role or
    # organization)"; "in a grant, anyone and everyone cover every known person, and org_admin the organization's administrators"
    assert grant_problems([term], ("a",))
    assert grant_problems([{"group": "g"}, {"position": "p"}, {"attr": {"k": "v"}}, "anyone", "everyone", "org_admin", "a"], ("a",)) == []


def test_a_grant_with_either_list_missing_is_refused():
    w = world()
    for g in (Rights(release=("dee",)), Rights(approve=("cy",)), Rights()):
        assert w.step(g).reasons == ("grant_missing",)


def test_a_grant_whose_term_covers_nobody_now_is_taken_and_read_at_each_step():
    w = world()
    w.step(Release("dee", W, GUIDE, at(1), id="g"))
    assert w.step(Rights(release=("dee",), approve=({"group": "auditors"},))).status == ACCEPTED
    assert w.step(Approve("cy", W, "g", digest(GUIDE), at(2))).reasons == ("no_right_to_approve",)
    w.step(PersonChange("cy", {"groups": ("auditors",)}))
    assert w.step(Approve("cy", W, "g", digest(GUIDE), at(3))).status == ACCEPTED


def test_every_writing_step_creation_included_is_refused_on_divergence():
    w = world()
    w.step(Diverged(W, "log"))
    before = w.snapshot()
    for s in (Create(W, "d2", "o"), Invite("d1", "x"), Act("o", "d1", "submit"), Release("dee", W, GUIDE, at(1)), PersonChange("o", {"unit": "V"})):
        assert w.step(s).status == REFUSED, s
    assert w.snapshot() == before and "d2" not in w.docs
    assert w.step(Rights(release=("dee",), approve=("cy",))).status == ACCEPTED  # the host's Rt
    # the specification, closing lines: "(Create, Move, Pending, Upload, Event, Person change, Invite, Release, Approve and Rollback)"
    assert w.step(PersonChange("x", {"unit": "V"})).status == REFUSED and w.person("x").unit == "U" and w.person("o").unit == "U"
    ok = world()
    assert ok.step(Create(W, "d2", "o")).status == ACCEPTED and ok.docs["d2"].state == "draft"


def test_a_divergence_ends_only_when_rules_and_log_equal_those_released():
    w = world()
    w.step(Reload(W, digest(GUIDE)))  # the stored rules differ
    assert w.step(Reload(W, digest(BASE), log=("other",))).reasons == ("store_diverged:log",)  # rules again, the log not
    assert w.step(Act("o", "d1", "submit")).status == REFUSED
    assert w.step(Reload(W, digest(BASE), log=(digest(BASE),))).reasons == ("store_matches_again",)
    assert w.step(Act("o", "d1", "submit")).status == ACCEPTED
