"""An action's `when` and `unless` (the attributes of the document it applies to) and `pass: majority`, on small workflows."""

import pytest
import yaml

from docflow import InvalidWorkflow, Machine, Refused
from docflow.support.model import Person
from docflow.stores.workflow_releases import _same_action
from docflow.stores.world import World
from evalkit.oracle.doc import Cast, Doc
from evalkit.oracle.policy import from_dict

GROUPED = """
name: Review with or without a group
initial: draft
default_access: deny
attributes:
  group: {}
create:
  by: { position: lead }
  assign:
    analyst: { from: unit, min: 1, max: 1 }
  set: [group]
states:
  draft:
    access:
      - { who: { assigned: analyst }, serve: latest, find: latest }
    on:
      submit_for_review: { to: review, by: { assigned: analyst }, unless: { group: none } }
      submit_without_group: { to: done, by: { assigned: analyst }, when: { group: none } }
  review:
    access:
      - { who: { assigned: analyst }, serve: latest, find: latest }
      - { who: { all: [{ position: head }, { same: { group: group } }] }, serve: latest, find: latest }
    on:
      pass: { to: done, by: { all: [{ position: head }, { same: { group: group } }] } }
  done:
    access:
      - { who: { assigned: analyst }, serve: latest, find: latest }
    on: {}
"""

COMMITTEE = """
name: A committee decides
initial: draft
default_access: deny
create:
  by: { position: lead }
  assign:
    committee: { from: unit, min: 3, max: 5, odd: true }
states:
  draft:
    access:
      - { who: { assigned: committee }, serve: latest, find: latest }
    on:
      approve: { to: approved, by: { assigned: committee }, requires: { type: approval, pass: majority } }
  approved:
    access:
      - { who: { assigned: committee }, serve: latest, find: latest }
    on: {}
"""


def world(text, nusers=6):
    w = World({"w": Machine.from_text(text)})
    w.add_org("O")
    w.add_user("lead", org="O", unit="U", positions=["lead"])
    w.add_user("head", org="O", unit="U", groups=["g1"], positions=["head"])
    w.add_user("other_head", org="O", unit="U", groups=["g2"], positions=["head"])
    for i in range(nusers):
        w.add_user(f"m{i}", org="O", unit="U")
    w.add_workspace("W", org="O", members={u: "contributor" for u in w.users})
    return w


def reason(call):
    with pytest.raises(Refused) as e:
        call()
    return e.value.reason


def test_an_action_that_does_not_apply_is_refused_and_the_other_one_is_taken_when_the_document_has_a_group():
    w = world(GROUPED)
    w.add_document("d", "W", "lead", "w", assign={"analyst": ["m0"]}, attrs={"group": "g1"})
    assert reason(lambda: w.act("d", "m0", "submit_without_group")) == "not_applicable"
    w.act("d", "m0", "submit_for_review")
    assert w.documents["d"].timeline.state == "review"
    assert reason(lambda: w.act("d", "other_head", "pass")) == "not_permitted"
    w.act("d", "head", "pass")
    assert w.documents["d"].timeline.state == "done"


def test_the_review_is_skipped_only_for_a_document_without_a_group():
    w = world(GROUPED)
    w.add_document("n", "W", "lead", "w", assign={"analyst": ["m0"]}, attrs={"group": "none"})
    assert reason(lambda: w.act("n", "m0", "submit_for_review")) == "not_applicable"
    w.act("n", "m0", "submit_without_group")
    assert w.documents["n"].timeline.state == "done"


def test_a_person_who_may_not_take_the_action_is_refused_as_not_permitted_whatever_the_document_holds():
    w = world(GROUPED)
    w.add_document("d", "W", "lead", "w", assign={"analyst": ["m0"]}, attrs={"group": "g1"})
    assert reason(lambda: w.act("d", "m1", "submit_without_group")) == "not_permitted"


def test_the_actions_a_person_may_take_leave_out_those_that_do_not_apply():
    m = Machine.from_text(GROUPED)
    with_group, without = {"group": "g1"}, {"group": "none"}
    t = m.states["draft"]
    assert [a for a, x in sorted(t.items()) if x.applies(with_group)] == ["submit_for_review"]
    assert [a for a, x in sorted(t.items()) if x.applies(without)] == ["submit_without_group"]
    assert [a for a, x in sorted(t.items()) if x.applies({})] == ["submit_for_review"]  # an attribute the document does not hold meets no `when` and no `unless`


def test_a_release_that_changes_a_guard_changes_the_action():
    a = Machine.from_text(GROUPED).states["draft"]["submit_without_group"]
    b = Machine.from_text(GROUPED.replace("when: { group: none }", "when: { group: [none, g9] }")).states["draft"]["submit_without_group"]
    assert not _same_action(a, b) and _same_action(a, a)


def problems_of(text):
    with pytest.raises(InvalidWorkflow) as e:
        Machine.from_text(text)
    return str(e.value)


def test_a_guard_must_name_an_attribute_the_workflow_declares():
    assert "`when` names 'nothing', which is not a declared attribute or choice" in problems_of(GROUPED.replace("when: { group: none }", "when: { nothing: none }"))
    assert "`unless` names 'nothing', which is not a declared attribute or choice" in problems_of(GROUPED.replace("unless: { group: none }", "unless: { nothing: none }"))


def test_a_guard_must_say_something():
    assert "`when` is an attribute of the document and its value" in problems_of(GROUPED.replace("when: { group: none }", "when: {}"))


def test_a_guard_value_that_the_attribute_does_not_allow_is_a_problem():
    text = GROUPED.replace("  group: {}", "  group: { values: [g1, g2] }")
    with pytest.raises(InvalidWorkflow) as e:
        Machine.from_text(text)
    assert "`when` gives group the value 'none'" in str(e.value) and "`unless` gives group the value 'none'" in str(e.value)


def test_majority_is_more_than_half_of_the_committee():
    for size, needed in ((3, 2), (5, 3)):
        w = world(COMMITTEE)
        members = [f"m{i}" for i in range(size)]
        w.add_document("d", "W", "lead", "w", assign={"committee": members})
        for person in members[: needed - 1]:
            w.act("d", person, "approve")
            assert w.documents["d"].timeline.state == "draft", (size, person)
        w.act("d", members[needed - 1], "approve")
        assert w.documents["d"].timeline.state == "approved", size


def test_a_bad_pass_names_majority_among_the_words_it_takes():
    with pytest.raises(InvalidWorkflow) as e:
        Machine.from_text(COMMITTEE.replace("pass: majority", "pass: most"))
    assert "`pass` must be `any`, `all`, `majority` or a whole number" in str(e.value)


VOTING = """
name: A committee votes both ways
initial: draft
default_access: deny
create:
  by: { position: lead }
  assign:
    committee: { from: unit, min: 3, max: 5, odd: true }
states:
  draft:
    access:
      - { who: { assigned: committee }, serve: latest, find: latest }
    on:
      approve: { to: approved, by: { assigned: committee }, requires: { type: approval, pass: majority } }
      request_changes: { to: returned, by: { assigned: committee }, requires: { type: approval, pass: majority } }
  approved:
    access:
      - { who: { assigned: committee }, serve: latest, find: latest }
    on: {}
  returned:
    access:
      - { who: { assigned: committee }, serve: latest, find: latest }
    on:
      resubmit: { to: draft, by: { position: lead } }
"""


def test_a_member_has_one_vote_in_a_round_and_cannot_vote_the_other_way():
    w = world(VOTING)
    w.add_document("d", "W", "lead", "w", assign={"committee": ["m0", "m1", "m2"]})
    w.act("d", "m0", "approve")
    assert reason(lambda: w.act("d", "m0", "request_changes")) == "not_applicable"
    w.act("d", "m1", "request_changes")
    assert w.documents["d"].timeline.state == "draft"  # one vote each way: neither has a majority, and m0's second vote did not count
    w.act("d", "m2", "approve")
    assert w.documents["d"].timeline.state == "approved"


def test_a_new_round_gives_every_member_a_vote_again():
    w = world(VOTING)
    w.add_document("d", "W", "lead", "w", assign={"committee": ["m0", "m1", "m2"]})
    w.act("d", "m0", "request_changes")
    w.act("d", "m1", "request_changes")
    assert w.documents["d"].timeline.state == "returned"
    w.act("d", "lead", "resubmit")
    w.act("d", "m0", "approve")  # m0 voted the other way in the earlier round
    w.act("d", "m1", "approve")
    assert w.documents["d"].timeline.state == "approved"


def test_no_group_is_spelled_none_and_no_person_is_in_a_group_of_that_name():
    w = world(GROUPED)
    for spelled in ("None", "NONE", " none"):
        with pytest.raises(Refused) as e:
            w.add_document("x", "W", "lead", "w", assign={"analyst": ["m0"]}, attrs={"group": spelled})
        assert e.value.reason == "attribute_needed", spelled
    for groups in (["none"], ["None"], ["g1", "NONE"]):
        with pytest.raises(ValueError):
            w.add_user("p", org="O", unit="U", groups=groups, positions=["head"])
    with pytest.raises(ValueError):
        Person(id="p", groups=("none",))


def two_decisions(first, second):
    return VOTING.replace("approve: { to: approved, by: { assigned: committee }, requires: { type: approval, pass: majority } }",
                          f"approve: {{ to: approved, by: {{ assigned: committee }}, requires: {{ type: approval, pass: {first} }} }}").replace(
        "request_changes: { to: returned, by: { assigned: committee }, requires: { type: approval, pass: majority } }",
        f"request_changes: {{ to: returned, by: {{ assigned: committee }}, requires: {{ type: approval, pass: {second} }} }}")


@pytest.mark.parametrize("first, second", [("all", "all"), (2, 2), ("all", 2), (2, "majority")])
def test_one_vote_holds_wherever_a_state_has_two_actions_that_need_approvals(first, second):
    w = world(two_decisions(first, second))
    w.add_document("d", "W", "lead", "w", assign={"committee": ["m0", "m1", "m2"]})
    w.act("d", "m0", "approve")
    assert w.documents["d"].timeline.state == "draft"
    assert reason(lambda: w.act("d", "m0", "request_changes")) == "not_applicable"
    assert reason(lambda: w.act("d", "m0", "approve")) == "already_given"


def test_a_guard_value_must_be_text():
    for bad in ("{ group: [1, 2] }", "{ group: 1 }", "{ group: [none, 3] }", "{ group: [] }", "{ group: 1.5 }"):
        for key in ("unless", "when"):
            text = GROUPED.replace("unless: { group: none }", f"unless: {bad}") if key == "unless" else GROUPED.replace("when: { group: none }", f"when: {bad}")
            assert "every value must be text" in problems_of(text), (key, bad)


POSTED = """
name: A recipient post
initial: draft
default_access: deny
attributes:
  recipient_post: {}
create:
  by: { position: lead }
  assign:
    analyst: { from: unit, min: 1, max: 1 }
  set: [recipient_post]
states:
  draft:
    access:
      - { who: { assigned: analyst }, serve: latest, find: latest }
      - { who: { same: { position: recipient_post } }, serve: latest, find: latest }
    on: {}
"""


def test_a_post_is_written_as_a_person_has_it_in_lower_case_without_spaces():
    w = world(POSTED)
    for spelled in ("Kepala Bagian", "kepala bagian", "KEPALA", " kepala", "kepala bagian"):
        with pytest.raises(Refused) as e:
            w.add_document("x", "W", "lead", "w", assign={"analyst": ["m0"]}, attrs={"recipient_post": spelled})
        assert e.value.reason == "attribute_needed", spelled
    w.add_document("ok", "W", "lead", "w", assign={"analyst": ["m0"]}, attrs={"recipient_post": "kepala_bagian"})


def test_a_group_named_none_is_refused_with_spaces_around_it_too():
    w = world(GROUPED)
    for groups in ([" none"], ["none "], [" None "]):
        with pytest.raises(ValueError):
            w.add_user("p", org="O", unit="U", groups=groups)
        with pytest.raises(ValueError):
            Person(id="p", groups=tuple(groups))


def test_a_committee_of_four_needs_three():
    """More than half of four is three (floor(4/2) + 1): two approvals leave the document where it is."""
    w = world(COMMITTEE.replace("max: 5, odd: true", "max: 5"))
    members = [f"m{i}" for i in range(4)]
    w.add_document("d", "W", "lead", "w", assign={"committee": members})
    for person in members[:2]:
        w.act("d", person, "approve")
        assert w.documents["d"].timeline.state == "draft", person
    w.act("d", members[2], "approve")
    assert w.documents["d"].timeline.state == "approved"


KIND = """
name: Kind
initial: draft
default_access: deny
attributes:
  kind: {}
create:
  by: { position: lead }
  set: [kind]
states:
  draft:
    access:
      - { who: { position: lead }, serve: latest, find: latest }
    on: {}
"""


def test_none_is_spelled_one_way_on_an_attribute_no_same_reads():
    """`kind` is read by no `same`: its value keeps any case, but a value that is `none` in another spelling is still refused."""
    w = world(KIND)
    for spelled in ("None", " none", "NONE"):
        with pytest.raises(Refused) as e:
            w.add_document(f"x{spelled.strip()}", "W", "lead", "w", attrs={"kind": spelled})
        assert e.value.reason == "attribute_needed", spelled
    w.add_document("a", "W", "lead", "w", attrs={"kind": "none"})
    w.add_document("b", "W", "lead", "w", attrs={"kind": "Memo"})


HEADS = """
name: The heads of the unit approve
initial: review
default_access: deny
create:
  by: { position: lead }
states:
  review:
    access:
      - { who: unit, serve: latest, find: latest }
    on:
      approve: { to: done, by: { all: [{ position: group_head }, unit] }, requires: { type: approval, pass: all } }
  done:
    access:
      - { who: unit, serve: latest, find: latest }
    on: {}
"""


class Both:
    """The same document in a world and in the separately written oracle: every step is taken by both, and both must refuse or accept it, with
    the same reason, and leave the document in the same state with the same approvals recorded."""

    def __init__(self, heads, need="all"):
        text = HEADS.replace("pass: all", f"pass: {need}")
        people = {"lead": {"org": "O", "unit": "U", "positions": ["lead"]}, **{h: {"org": "O", "unit": "U", "positions": ["group_head"]} for h in heads}}
        self.w = World({"w": Machine.from_text(text)})
        self.w.add_org("O")
        for pid, p in people.items():
            self.w.add_user(pid, **p)
        self.w.add_workspace("W", org="O", members={})
        self.w.add_document("d", "W", "lead", "w")
        self.od = Doc.create(from_dict(yaml.safe_load(text)), Cast.from_people(people), {"org": "O", "members": {}}, "O", "d", "lead", "lead")
        assert isinstance(self.od, Doc), self.od

    def know(self, pid, unit="U", positions=("group_head",)):
        """The host tells what is known of a person, new or moved: their unit and positions from now on (`World.add_user`)."""
        self.w.add_user(pid, org="O", unit=unit, positions=positions)
        if pid in self.od.cast:
            self.od.move(pid, unit=unit, positions=positions)
        else:
            self.od.cast.update(Cast.from_people({pid: {"org": "O", "unit": unit, "positions": positions}}))

    def approve(self, pid):
        """The reason of the refusal, or None when the approval is taken."""
        expected = self.od.apply(pid, "approve")
        try:
            self.w.act("d", pid, "approve")
            got = None
        except Refused as r:
            got = r.reason
        t = self.w.documents["d"].timeline
        assert (got, t.state, t.given("approve")) == (expected.reason, self.od.state, self.od.given("approve")), pid
        return got

    @property
    def state(self):
        return self.w.documents["d"].timeline.state

    @property
    def approvals(self):
        """Everyone whose approval is recorded while the document waits for more people, in order."""
        return [e[2] for e in self.w.documents["d"].timeline.entries if e[0] == "given"]


AWAY = [{"unit": "U2"}, {"positions": ("staff",)}]  # moved to another unit; moved to another position in the same unit
ARRIVES = [None, {"unit": "U2"}, {"positions": ("staff",)}]  # what is known of the person before they become a head of the unit: nobody; a head elsewhere; staff here


def test_with_nobody_moved_every_head_is_needed():
    b = Both(["h1", "h2", "h3"])
    assert [b.approve("h1"), b.approve("h2")] == [None, None] and b.state == "review"
    assert b.approve("h3") is None and b.state == "done"


@pytest.mark.parametrize("away", AWAY)
def test_a_head_who_leaves_partway_through_is_not_waited_for_and_the_approval_already_given_counts(away):
    b = Both(["h1", "h2", "h3"])
    assert b.approve("h1") is None and b.state == "review" and b.approvals == ["h1"]
    b.know("h3", **away)
    assert b.state == "review" and b.approvals == ["h1"]  # a move of a person is not a step of the document: it starts no new round
    assert b.approve("h3") == "not_permitted"
    assert b.approve("h2") is None and b.state == "done"  # two heads are left and both have approved


@pytest.mark.parametrize("before", ARRIVES)
def test_a_head_who_joins_partway_through_is_waited_for(before):
    b = Both(["h1", "h2"])
    if before is not None:
        b.know("h4", **before)
    assert b.approve("h1") is None and b.state == "review"
    b.know("h4")
    assert b.approve("h2") is None and b.state == "review" and b.approvals == ["h1", "h2"]
    assert b.approve("h4") is None and b.state == "done"


@pytest.mark.parametrize("away", AWAY)
def test_a_majority_is_of_the_heads_there_are_when_the_last_one_approves_fewer(away):
    """Four heads need three; with three left two are enough."""
    unmoved = Both(["h1", "h2", "h3", "h4"], "majority")
    assert [unmoved.approve("h1"), unmoved.approve("h2")] == [None, None] and unmoved.state == "review"
    b = Both(["h1", "h2", "h3", "h4"], "majority")
    assert b.approve("h1") is None and b.state == "review"
    b.know("h4", **away)
    assert b.approve("h2") is None and b.state == "done"


@pytest.mark.parametrize("before", ARRIVES)
def test_a_majority_is_of_the_heads_there_are_when_the_last_one_approves_more(before):
    """Three heads need two; with four there three are needed."""
    unmoved = Both(["h1", "h2", "h3"], "majority")
    assert [unmoved.approve("h1"), unmoved.approve("h2")] == [None, None] and unmoved.state == "done"
    b = Both(["h1", "h2", "h3"], "majority")
    if before is not None:
        b.know("h4", **before)
    assert b.approve("h1") is None and b.state == "review"
    b.know("h4")
    assert b.approve("h2") is None and b.state == "review"
    assert b.approve("h4") is None and b.state == "done"


@pytest.mark.parametrize("need", ["all", "majority"])
@pytest.mark.parametrize("away", AWAY)
def test_a_head_who_approved_and_then_lost_the_post_cannot_act_again(away, need):
    """`by` no longer covers the person: not_permitted. The language reference does not say whether the approval given before still counts; the
    world and the oracle must treat it alike at every later step (`Both.approve`)."""
    b = Both(["h1", "h2", "h3", "h4"], need)
    assert b.approve("h1") is None and b.state == "review"
    b.know("h1", **away)
    assert b.approve("h1") == "not_permitted" and b.state == "review"
    for head in ("h2", "h3", "h4"):
        b.approve(head)
