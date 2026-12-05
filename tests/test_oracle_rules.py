"""The oracle's reading of an action's `when`/`unless`, of a committee's votes, of `same` over a position, and of a release that changes a
guard."""

import pytest

from docflow import Machine, Refused
from docflow.stores.world import World
from evalkit.oracle.doc import Cast, Doc
from evalkit.oracle.policy import from_dict
from evalkit.run import Run

import yaml


@pytest.fixture(scope="module")
def card2_records():
    return Run("card2_policy_analysis_individual", http=False).run().records


def test_the_grid_asks_the_actions_a_document_s_guard_rules_out_and_both_refuse_them_as_not_applicable(card2_records):
    """A document with a group is asked submit_without_group, one without a group is asked submit_for_review: each is refused
    as not_applicable by the oracle and by the system."""
    asked = [r for r in card2_records if r["channel"] == "action" and r["reason_oracle"] == "not_applicable"]
    assert {r["target"] for r in asked} == {"submit_without_group", "submit_for_review"}
    assert all(r["agree"] and r["reason_system"] == "not_applicable" for r in asked)


VOTES = """
name: votes
initial: review
default_access: deny
create:
  by: { position: lead }
  assign:
    committee: { from: unit, min: 3, max: 5, odd: true }
states:
  review:
    access:
      - { who: { assigned: committee }, serve: latest, find: latest }
    on:
      set_level: { to: review, by: { assigned: committee }, choose: { level: [unit, public] } }
      approve: { to: done, by: { assigned: committee }, requires: { type: approval, pass: majority } }
      request_changes: { to: back, by: { assigned: committee }, requires: { type: approval, pass: majority } }
  back:
    access:
      - { who: { assigned: committee }, serve: latest, find: latest }
    on:
      resubmit: { to: review, by: { position: lead } }
  done:
    access:
      - { who: { assigned: committee }, serve: latest, find: latest }
    on: {}
"""


def _doc(text, people, attrs=None, committee=("c1", "c2", "c3")):
    policy = from_dict(yaml.safe_load(text))
    cast = Cast.from_people(people)
    d = Doc.create(policy, cast, {"org": "O", "members": {}}, "O", "d", "lead", "lead", {"committee": list(committee)} if committee else None, attrs)
    assert isinstance(d, Doc), d
    return d


PEOPLE = {"lead": {"org": "O", "unit": "U", "positions": ["lead"]}, **{f"c{i}": {"org": "O", "unit": "U"} for i in range(1, 6)}}


def test_a_member_votes_once_in_a_round():
    """c1 approves; c1 may then not request changes (not_applicable) nor approve again (already_given); c2 and c3 send the document
    back, so c1's approval was never counted for the changes."""
    d = _doc(VOTES, PEOPLE)
    assert d.apply("c1", "approve").allowed
    assert d.decide("c1", "request_changes").reason == "not_applicable"
    assert d.decide("c1", "approve").reason == "already_given"
    assert d.apply("c2", "request_changes").allowed and d.state == "review"
    assert d.apply("c3", "request_changes").allowed and d.state == "back"


def test_setting_the_level_starts_a_new_round():
    """c1 approves, the level is set: every member may vote again, c1 on the other side as well; the earlier approval no longer counts."""
    d = _doc(VOTES, PEOPLE)
    assert d.apply("c1", "approve").allowed
    assert d.apply("c2", "set_level", {"level": "unit"}).allowed
    assert d.decide("c1", "approve").allowed
    assert d.apply("c1", "request_changes").allowed and d.state == "review"
    assert d.apply("c2", "approve").allowed and d.state == "review"  # one approval in this round: c1's of the earlier round is gone
    assert d.apply("c3", "request_changes").allowed and d.state == "back"


def test_a_new_round_starts_with_no_votes():
    d = _doc(VOTES, PEOPLE)
    for p, a in (("c1", "approve"), ("c2", "request_changes"), ("c3", "request_changes")):
        assert d.apply(p, a).allowed
    assert d.apply("lead", "resubmit").allowed and d.state == "review"
    assert d.decide("c1", "request_changes").allowed  # c1's approval belonged to the round that ended


def test_a_repeated_approval_where_nobody_votes_between_actions_stays_already_given():
    """Where a state has one action that collects people's parts (all must approve), a second part is already given, not a vote."""
    one = VOTES.replace("      request_changes: { to: back, by: { assigned: committee }, requires: { type: approval, pass: majority } }\n", "")
    d = _doc(one, PEOPLE)
    assert d.apply("c1", "approve").allowed and d.decide("c1", "approve").reason == "already_given"


def test_five_members_need_three_and_a_split_waits_for_the_fifth():
    d = _doc(VOTES, PEOPLE, committee=("c1", "c2", "c3", "c4", "c5"))
    for p, a in (("c1", "approve"), ("c2", "approve"), ("c3", "request_changes"), ("c4", "request_changes")):
        assert d.apply(p, a).allowed and d.state == "review", (p, a)
    assert d.apply("c5", "approve").allowed and d.state == "done"


POST = """
name: post
initial: open
default_access: deny
attributes:
  recipient_post: {}
create:
  by: { position: lead }
  set: [recipient_post]
states:
  open:
    access:
      - { who: { all: [{ position: lead }] }, serve: latest, find: latest }
      - { who: { same: { position: recipient_post } }, serve: latest, find: latest }
    on: {}
"""


def test_same_over_a_position_compares_the_document_s_value_as_it_is_held():
    """Positions are held in lower case; the document's value is compared as it is, by the oracle and by the system alike; a post value in
    another spelling is refused when the document is created, by both."""
    from types import SimpleNamespace

    from evalkit.oracle import who as Wo

    kb = SimpleNamespace(unit="U", groups=(), positions=("kepala_bagian",), attrs={})
    assert Wo._same(kb, "position", "kepala_bagian") and not Wo._same(kb, "position", "Kepala_Bagian")
    people = {"lead": {"org": "O", "unit": "U", "positions": ["lead"]}, "kb": {"org": "O", "unit": "U", "positions": ["Kepala_Bagian"]}}
    d = _doc(POST, people, {"recipient_post": "kepala_bagian"}, committee=None)
    assert d.access("kb") is not None
    w = World({"p": Machine.from_text(POST)})
    w.add_org("O")
    for pid, p in people.items():
        w.add_user(pid, org="O", unit="U", positions=p["positions"])
    w.add_workspace("w", org="O", members={})
    w.add_document("d", "w", "lead", "p", attrs={"recipient_post": "kepala_bagian"})
    assert w.readable_version("d", "kb") is not None
    assert _doc_refused(POST, people, {"recipient_post": "Kepala_Bagian"}) == "attribute_needed"
    with pytest.raises(Refused) as e:
        w.add_document("d2", "w", "lead", "p", attrs={"recipient_post": "Kepala_Bagian"})
    assert e.value.reason == "attribute_needed"


def _doc_refused(text, people, attrs):
    d = Doc.create(from_dict(yaml.safe_load(text)), Cast.from_people(people), {"org": "O", "members": {}}, "O", "d", "lead", "lead", None, attrs)
    return None if isinstance(d, Doc) else d.reason


def test_split_votes_of_five_members_are_walked_and_agreed():
    """The splits set of the knowledge asset: with five members, two vote each way and the fifth decides, once for each side; the grid
    over those walks has no disagreement, and the walks end where the deciding vote sends the document."""
    from evalkit.coverage.suite import build_sets, make_run

    sets = {s.label: s for s in build_sets("knowledge_asset", {"splits"})}
    five = sets["splits:committee_of_five"]
    assert len(five.walks) == 2 and all("5 members split 2 to 2" in w.why for w in five.walks)
    assert [w.steps[-1].action for w in five.walks] == ["approve", "request_changes"]
    assert "splits" in sets and all("3 members split 1 to 1" in w.why for w in sets["splits"].walks)
    for s in sets.values():
        run = make_run("knowledge_asset", s).run()
        assert run.disagreements() == [], s.label
        assert any(r["channel"] == "action" and r["reason_oracle"] == "not_applicable" and r["target"] in ("approve", "request_changes") for r in run.records)


def test_the_oracle_and_the_system_give_the_same_reason_for_every_refusal_of_the_knowledge_asset_grid():
    rows = [r for r in Run("knowledge_asset", http=False).run().records if r["channel"] == "action" and not r["want"] and not r["got"]]
    assert rows and [r for r in rows if r["reason_oracle"] != r["reason_system"]] == []


def test_an_even_committee_needs_more_than_half():
    """Four members: a majority is three (floor(4/2) + 1), not two; two approvals and a request for changes leave the vote open."""
    d = _doc(VOTES.replace("max: 5, odd: true", "max: 5"), PEOPLE, committee=("c1", "c2", "c3", "c4"))
    for p, a in (("c1", "approve"), ("c2", "approve"), ("c3", "request_changes")):
        assert d.apply(p, a).allowed and d.state == "review", (p, a)
    assert d.apply("c4", "approve").allowed and d.state == "done"


@pytest.mark.parametrize("value", ["None", " none", "NONE", "none "])
def test_a_variant_spelling_of_none_is_refused_at_creation(value):
    text = POST.replace("  recipient_post: {}\n", "  recipient_post: {}\n  group: {}\n").replace("  set: [recipient_post]", "  set: [recipient_post, group]")
    people = {"lead": {"org": "O", "unit": "U", "positions": ["lead"]}}
    policy = from_dict(yaml.safe_load(text))
    make = lambda g: Doc.create(policy, Cast.from_people(people), {"org": "O", "members": {}}, "O", "d", "lead", "lead", None, {"recipient_post": "kepala_bagian", "group": g})
    assert make(value).reason == "attribute_needed" and isinstance(make("none"), Doc)


@pytest.mark.parametrize("value", ["Kepala_Bagian", "kepala bagian", " kepala_bagian"])
def test_a_post_value_is_written_as_positions_are_held(value):
    """An attribute compared with a person's position is lower case without spaces, or the document is refused (attribute_needed), by the
    oracle and by the system."""
    policy = from_dict(yaml.safe_load(POST))
    assert policy.named_places() == ({"recipient_post"}, set())
    people = {"lead": {"org": "O", "unit": "U", "positions": ["lead"]}}
    d = Doc.create(policy, Cast.from_people(people), {"org": "O", "members": {}}, "O", "d", "lead", "lead", None, {"recipient_post": value})
    assert not isinstance(d, Doc) and d.reason == "attribute_needed"
    assert _system_refuses(POST, {"recipient_post": value}) == "attribute_needed"


def _system_refuses(text, attrs, people=None):
    """The system's reason for refusing to create the document, or None when it creates it."""
    w = World({"p": Machine.from_text(text)})
    w.add_org("O")
    for pid, p in (people or {"lead": {"positions": ["lead"]}}).items():
        w.add_user(pid, org="O", unit="U", positions=p.get("positions", ()), groups=p.get("groups", ()))
    w.add_workspace("w", org="O", members={})
    try:
        w.add_document("d", "w", "lead", "p", attrs=attrs)
    except Refused as r:
        return r.reason
    return None


GROUPS = """
name: groups
initial: open
default_access: deny
attributes:
  group: {}
  num: {}
create:
  by: { position: lead }
  set: [group, num]
states:
  open:
    access:
      - { who: { position: lead }, serve: latest, find: latest }
    on:
      ask: { to: open, by: { position: lead }, assign: { helper: { from: { same: { group: group } } } } }
      count: { to: open, by: { position: lead }, unless: { num: ["1", "2"] } }
"""


def _both(text, attrs, people=None):
    people = people or {"lead": {"positions": ["lead"]}}
    full = {k: {"org": "O", "unit": "U", **v} for k, v in people.items()}
    d = Doc.create(from_dict(yaml.safe_load(text)), Cast.from_people(full), {"org": "O", "members": {}}, "O", "d", "lead", "lead", None, attrs)
    return (None if isinstance(d, Doc) else d.reason), _system_refuses(text, attrs, people)


@pytest.mark.parametrize("value", [1, 2, True, 1.5])
def test_an_attribute_value_that_is_not_a_word_is_refused_by_both(value):
    """A number stored as an attribute would be compared with the words of a guard (`unless: {num: ["1", "2"]}`): refused at creation."""
    assert _both(GROUPS, {"group": "g1", "num": value}) == ("attribute_needed", "attribute_needed")
    assert _both(GROUPS, {"group": "g1", "num": "1"}) == (None, None)


def test_a_same_inside_an_assign_makes_a_group_attribute_by_both():
    """`same: {group: group}` in an assign's `from` is read as well: the document's group "G1" is refused, "g1" is accepted, by both."""
    assert from_dict(yaml.safe_load(GROUPS)).named_places() == (set(), {"group"})
    assert _both(GROUPS, {"group": "G1", "num": "3"}) == ("attribute_needed", "attribute_needed")
    assert _both(GROUPS, {"group": "g1", "num": "3"}) == (None, None)


@pytest.mark.parametrize("value, refused", [("knowledge management", False), ("tax policy", False), ("Knowledge management", True),
                                            (" knowledge management", True), ("knowledge management ", True)])
def test_a_group_value_keeps_its_spaces_as_a_person_s_groups_do(value, refused):
    """A person in group "Knowledge management" is held as "knowledge management"; a document of that group is written so, spaces kept."""
    want = "attribute_needed" if refused else None
    assert _both(GROUPS, {"group": value, "num": "3"}) == (want, want)


@pytest.mark.parametrize("value", ["1", "true", "~", "[none, 2]"])
def test_a_guard_value_that_is_not_a_word_is_refused(value):
    from evalkit.oracle.policy import InvalidPolicy

    with pytest.raises(InvalidPolicy):
        from_dict(yaml.load(VOTES.replace("resubmit: { to: review, by: { position: lead } }", f"resubmit: {{ to: review, by: {{ position: lead }}, when: {{ level: {value} }} }}"),
                            Loader=__import__("evalkit.oracle.policy", fromlist=["Loader"]).Loader))


def test_a_refusal_of_another_reason_class_is_a_disagreement(monkeypatch):
    """The grid compares the class of a refusal both sides make: where the oracle gives another reason than not_applicable for an action
    the document's guard rules out (and the system says not_applicable), the request is a disagreement, though both refuse."""
    from evalkit.oracle import doc as D

    real = D.Doc.decide

    def other_reason(self, person_id, action, inp=None, event=None):
        d = real(self, person_id, action, inp, event)
        return D.no("not_permitted") if d.reason == "not_applicable" and action == "submit_without_group" else d

    monkeypatch.setattr(D.Doc, "decide", other_reason)
    run = Run("card2_policy_analysis_individual", http=False).run()
    bad = [r for r in run.disagreements() if r["channel"] == "action"]
    assert bad and all(r["target"] == "submit_without_group" and not r["reason_class_agree"] and not r["got"] and not r["want"] for r in bad)


UNIT_VOTES = VOTES.replace("approve: { to: done, by: { assigned: committee },", "approve: { to: done, by: { all: [{ assigned: committee }, unit] },").replace(
    "request_changes: { to: back, by: { assigned: committee },", "request_changes: { to: back, by: { all: [{ assigned: committee }, unit] },")


def test_a_member_who_voted_and_then_lost_their_permission_is_refused_as_not_permitted_by_both():
    """The permission is asked before the one-vote rule: c1 approves, moves out of the unit, and asks to request changes: not_permitted
    (not not_applicable), by the oracle and by the system."""
    d = _doc(UNIT_VOTES, PEOPLE)
    assert d.apply("c1", "approve").allowed
    d.move("c1", unit="V")
    assert d.decide("c1", "request_changes").reason == "not_permitted"
    w = World({"v": Machine.from_text(UNIT_VOTES)})
    w.add_org("O")
    for pid, p in PEOPLE.items():
        w.add_user(pid, org="O", unit=p["unit"], positions=p.get("positions", ()))
    w.add_workspace("w", org="O", members={})
    w.add_document("d", "w", "lead", "v", assign={"committee": ["c1", "c2", "c3"]})
    w.act("d", "c1", "approve")
    w.add_user("c1", org="O", unit="V")
    with pytest.raises(Refused) as e:
        w.act("d", "c1", "request_changes")
    assert e.value.reason == "not_permitted"


WORDS = """
name: words
initial: open
default_access: deny
attributes:
  num: {}
  word: {}
create:
  by: { position: lead }
  set: [num]
states:
  open:
    access:
      - { who: { position: lead }, serve: latest, find: latest }
    on:
      count: { to: open, by: { position: lead }, unless: { word: "1" } }
"""


@pytest.mark.parametrize("extra", [1, "1", "anything"])
def test_an_attribute_the_creation_does_not_set_is_refused_by_both(extra):
    """`word` is declared but `set` names only `num`: a value given for it would be recorded unchecked and read by the guard; refused."""
    assert _both(WORDS, {"num": "2", "word": extra}) == ("attribute_needed", "attribute_needed")
    assert _both(WORDS, {"num": "2"}) == (None, None)


def test_an_allowed_value_of_an_attribute_must_be_a_word_on_both_sides():
    """`values: [1, 2]`: the system reads the file only with words as allowed values, and so does the oracle."""
    from docflow import InvalidWorkflow
    from evalkit.oracle.policy import InvalidPolicy

    text = WORDS.replace("  num: {}\n", "  num: { values: [1, 2] }\n")
    with pytest.raises(InvalidWorkflow) as e:
        Machine.from_text(text)
    assert "the allowed values are words" in str(e.value)
    with pytest.raises(InvalidPolicy):
        from_dict(yaml.safe_load(text))
    assert Machine.from_text(WORDS.replace("  num: {}\n", '  num: { values: ["1", "2"] }\n'))


CREATE_SAME = """
name: create same
initial: open
default_access: deny
attributes:
  group: {}
create:
  by: { position: lead }
  set: [group]
  assign:
    helper: { from: { same: { group: group } }, min: 0 }
states:
  open:
    access:
      - { who: { position: lead }, serve: latest, find: latest }
    on: {}
"""


def test_a_same_inside_the_creation_s_assign_makes_a_group_attribute_by_both():
    assert from_dict(yaml.safe_load(CREATE_SAME)).named_places() == (set(), {"group"})
    assert _both(CREATE_SAME, {"group": "G1"}) == ("attribute_needed", "attribute_needed")
    assert _both(CREATE_SAME, {"group": "g1"}) == (None, None)


NO_DEFAULT = """
name: no default
initial: open
create:
  by: { position: lead }
states:
  open:
    access:
      - { who: { position: lead }, serve: latest, find: latest }
    on:
      close: { to: done }
  done:
    access:
      - { who: { position: lead }, serve: latest, find: latest }
    on: {}
"""


def test_a_file_without_default_access_denies_a_person_no_rule_covers():
    """The language's default is deny: a workspace member no rule covers opens and finds nothing, and an action without `by` is refused,
    by the oracle and by the system; with `default_access: own` written, the member reads the latest version."""
    people = {"lead": {"org": "O", "unit": "U", "positions": ["lead"]}, "m": {"org": "O", "unit": "U"}}
    policy = from_dict(yaml.safe_load(NO_DEFAULT))
    assert policy.default_access == "deny" and Machine.from_text(NO_DEFAULT).default_access == "deny"
    d = Doc.create(policy, Cast.from_people(people), {"org": "O", "members": {"m": "editor", "lead": "editor"}}, "O", "d", "lead", "lead", None, None)
    assert d.access("m") is None and d.access("m", find=True) is None and d.decide("lead", "close").reason == "not_permitted"
    w = World({"p": Machine.from_text(NO_DEFAULT)})
    w.add_org("O")
    for pid, p in people.items():
        w.add_user(pid, org="O", unit="U", positions=p.get("positions", ()))
    w.add_workspace("w", org="O", members={"m": "editor", "lead": "editor"})
    w.add_document("d", "w", "lead", "p")
    assert w.readable_version("d", "m") is None
    with pytest.raises(Refused) as e:
        w.act("d", "lead", "close")
    assert e.value.reason == "not_permitted"
    own = NO_DEFAULT.replace("initial: open\n", "initial: open\ndefault_access: own\n")
    d2 = Doc.create(from_dict(yaml.safe_load(own)), Cast.from_people(people), {"org": "O", "members": {"m": "editor", "lead": "editor"}}, "O", "d", "lead", "lead", None, None)
    assert d2.access("m") == 1


REASSIGN = """
name: reassign
initial: open
default_access: own
create:
  by: { position: lead }
  assign:
    reviewer: { from: unit, min: 1, max: 1 }
states:
  open:
    access:
      - { who: { position: lead }, serve: latest, find: latest }
    on:
      reassign: { to: open, by: { position: lead }, assign: { reviewer: { from: unit, min: 1, max: 1 } } }
      note: { to: open }
"""


def test_a_reviewer_replaced_in_the_slot_loses_the_standing_the_slot_gave_by_both():
    """Under own, being named in a slot gives standing to act (an action without `by`): the current holders only. r1 is replaced by r2;
    r1, with no role, invitation or authorship, is then refused (not_permitted) by the oracle and by the system; r2 may act. Being named also gives standing
    to read (open and find, the latest version): r1 reads before the change and nothing after it, r2 reads after it, by both."""
    people = {"lead": {"org": "O", "unit": "U", "positions": ["lead"]}, "r1": {"org": "O", "unit": "U"}, "r2": {"org": "O", "unit": "U"}}
    d = Doc.create(from_dict(yaml.safe_load(REASSIGN)), Cast.from_people(people), {"org": "O", "members": {}}, "O", "d", "lead", "lead", {"reviewer": ["r1"]}, None)
    assert d.decide("r1", "note").allowed
    assert d.access("r1") == 1 and d.access("r1", find=True) == 1
    assert d.apply("lead", "reassign", {"reviewer": ["r2"]}).allowed
    assert d.decide("r1", "note").reason == "not_permitted" and d.decide("r2", "note").allowed
    assert d.access("r1") is None and d.access("r1", find=True) is None
    assert d.access("r2") == 1 and d.access("r2", find=True) == 1
    w = World({"p": Machine.from_text(REASSIGN)})
    w.add_org("O")
    for pid, p in people.items():
        w.add_user(pid, org="O", unit="U", positions=p.get("positions", ()))
    w.add_workspace("w", org="O", members={})
    w.add_document("d", "w", "lead", "p", assign={"reviewer": ["r1"]})
    assert w.readable_version("d", "r1") == 1 and w.readable_version("d", "r1", for_search=True) == 1
    w.act("d", "lead", "reassign", input={"reviewer": ["r2"]})
    assert w.readable_version("d", "r1") is None and w.readable_version("d", "r1", for_search=True) is None
    assert w.readable_version("d", "r2") == 1 and w.readable_version("d", "r2", for_search=True) == 1
    with pytest.raises(Refused) as e:
        w.act("d", "r1", "note")
    assert e.value.reason == "not_permitted"
    w.act("d", "r2", "note")


SLOTS = """
name: slots
initial: open
default_access: deny
attributes:
  num: {}
create:
  by: { position: lead }
  set: [num]
  assign:
    reviewer: { from: unit, min: 1, max: 1 }
states:
  open:
    access:
      - { who: { position: lead }, serve: latest, find: latest }
      - { who: { assigned: helper }, serve: latest, find: latest }
    on:
      name_helper: { to: open, by: { position: lead }, assign: { helper: { from: unit, min: 1, max: 1 } } }
"""


def _both_assign(text, attrs, assign):
    """The oracle's and the system's reasons for refusing to create the document with these people named, or None for each that creates it."""
    people = {"lead": {"org": "O", "unit": "U", "positions": ["lead"]}, "r": {"org": "O", "unit": "U"}, "h": {"org": "O", "unit": "U"}}
    d = Doc.create(from_dict(yaml.safe_load(text)), Cast.from_people(people), {"org": "O", "members": {}}, "O", "d", "lead", "lead", assign, attrs)
    w = World({"p": Machine.from_text(text)})
    w.add_org("O")
    for pid, p in people.items():
        w.add_user(pid, org="O", unit="U", positions=p.get("positions", ()))
    w.add_workspace("w", org="O", members={})
    try:
        w.add_document("d", "w", "lead", "p", assign=assign, attrs=attrs)
        system = None
    except Refused as r:
        system = r.reason
    return (None if isinstance(d, Doc) else d.reason), system


def test_a_slot_the_creation_does_not_declare_is_refused_by_both():
    """`helper` is filled by an action (`name_helper`), not at creation: naming someone for it at creation would give them the document
    without that action; refused (assignment_invalid) by the oracle and by the system. The declared slot alone is accepted."""
    assert _both_assign(SLOTS, {"num": "1"}, {"reviewer": ["r"], "helper": ["h"]}) == ("assignment_invalid", "assignment_invalid")
    assert _both_assign(SLOTS, {"num": "1"}, {"reviewer": ["r"]}) == (None, None)


def test_an_undeclared_attribute_is_named_before_an_undeclared_slot_by_both():
    """Both given at once: the attribute comes first (attribute_needed), on both sides."""
    assert _both_assign(SLOTS, {"num": "1", "word": "x"}, {"reviewer": ["r"], "helper": ["h"]}) == ("attribute_needed", "attribute_needed")


ANYONE = """
name: anyone acts
initial: open
default_access: own
create:
  by: { position: lead }
states:
  open:
    access:
      - { who: { position: lead }, serve: latest, find: latest }
    on:
      comment: { to: open, by: anyone }
"""


def test_anyone_with_standing_may_act_under_own_and_anyone_without_it_may_not_by_both():
    """`anyone` covers everyone; under own a person acts only with standing (a role, invited, the author or a slot holder). An invited person
    with no role takes the action; a person with no role and no standing is refused (not_permitted), by the oracle and by the system."""
    people = {"lead": {"org": "O", "unit": "U", "positions": ["lead"]}, "inv": {"org": "O", "unit": "V"}, "out": {"org": "O", "unit": "V"}}
    policy = from_dict(yaml.safe_load(ANYONE))
    d = Doc.create(policy, Cast.from_people(people), {"org": "O", "members": {}}, "O", "d", "lead", "lead", None, None, invited=("inv",))
    assert d.decide("inv", "comment").allowed and d.decide("out", "comment").reason == "not_permitted"
    w = World({"p": Machine.from_text(ANYONE)})
    w.add_org("O")
    for pid, p in people.items():
        w.add_user(pid, org="O", unit=p["unit"], positions=p.get("positions", ()))
    w.add_workspace("w", org="O", members={})
    w.add_document("d", "w", "lead", "p", invited=["inv"])
    w.act("d", "inv", "comment")
    with pytest.raises(Refused) as e:
        w.act("d", "out", "comment")
    assert e.value.reason == "not_permitted"


STANDING = """
name: standing reads
initial: open
default_access: own
create:
  by: { position: lead }
  assign:
    reviewer: { from: unit, min: 1, max: 1 }
states:
  open:
    access:
      - { who: { position: lead }, serve: latest, find: latest }
    on:
      upload: { to: open, by: { position: lead } }
"""


@pytest.mark.parametrize("default, read", [("own", True), ("deny", False)])
def test_under_own_standing_without_a_role_reads_the_latest_version_by_both(default, read):
    """No rule covers the author (au), the invited person (inv) or the reviewer (rv), none of whom has a role: under own each reads the
    latest version, opened and found; a person with neither a role nor standing (out) gets nothing; under deny nobody of them reads."""
    text = STANDING.replace("default_access: own", f"default_access: {default}")
    people = {"lead": {"org": "O", "unit": "U", "positions": ["lead"]}, **{p: {"org": "O", "unit": "U"} for p in ("au", "inv", "rv", "out")}}
    d = Doc.create(from_dict(yaml.safe_load(text)), Cast.from_people(people), {"org": "O", "members": {"lead": "editor"}}, "O", "d", "au", "lead",
                   {"reviewer": ["rv"]}, None, invited=("inv",))
    assert d.apply("lead", "upload").allowed and d.version == 2
    w = World({"p": Machine.from_text(text)})
    w.add_org("O")
    for pid, p in people.items():
        w.add_user(pid, org="O", unit="U", positions=p.get("positions", ()))
    w.add_workspace("w", org="O", members={"lead": "editor"})  # the lead uploads: a role gives standing; the others have none
    w.add_document("d", "w", "au", "p", creator="lead", assign={"reviewer": ["rv"]}, invited=["inv"])
    w.act("d", "lead", "upload")
    for who in ("au", "inv", "rv"):
        want = 2 if read else None
        assert d.access(who) == want and d.access(who, find=True) == want, who
        assert w.readable_version("d", who) == want and w.readable_version("d", who, for_search=True) == want, who
    assert d.access("out") is None and w.readable_version("d", "out") is None


DROP_V1 = """
name: p
initial: open
default_access: own
create:
  by: { position: lead }
  assign:
    reviewer: { from: unit, min: 1, max: 1 }
states:
  open:
    access:
      - { who: { position: lead }, serve: latest, find: latest }
    on:
      note: { to: open }
"""
DROP_V2 = DROP_V1.replace("  assign:\n    reviewer: { from: unit, min: 1, max: 1 }\n", "")
DROP_V3 = DROP_V2.replace("      note: { to: open }\n", "      note: { to: open }\n      remark: { to: open, by: { position: lead } }\n")


def test_a_release_that_drops_a_held_slot_is_accepted_and_the_holder_is_read_as_before_by_both():
    """A new version need not declare a slot a live document holds: the people named under it are read as before (the release check
    reads the attributes and the choices a document holds, not the names). Under own, r1, named in the dropped slot, keeps the standing
    the name gave: r1 acts and reads the latest version, opened and found, under the new version as under the old, by both. So the
    release's impact report names r1 in no row (r1 gains and loses nothing; r1 is among the people it counts). A later release with a
    harmless change (an action for lead) is accepted too: the dropped slot the histories still hold is no undeclared name to it."""
    assert DROP_V1 != DROP_V2 != DROP_V3
    people = {"lead": {"org": "O", "unit": "U", "positions": ["lead"]}, "r1": {"org": "O", "unit": "U"}}
    d = Doc.create(from_dict(yaml.safe_load(DROP_V1)), Cast.from_people(people), {"org": "O", "members": {}}, "O", "d", "lead", "lead", {"reviewer": ["r1"]}, None)
    for text in (DROP_V2, DROP_V3):
        d.policy = from_dict(yaml.safe_load(text))  # the oracle reads the same history under the released version
        assert d.decide("r1", "note").allowed and d.access("r1") == 1 and d.access("r1", find=True) == 1
    w = World({"p": Machine.from_text(DROP_V1)})
    w.add_org("O")
    for pid in ("lead", "r1", "a", "b"):
        w.add_user(pid, org="O", unit="U", positions=people.get(pid, {}).get("positions", ()))
    w.add_workspace("w", org="O", members={})
    w.set_release_rights(release_by=[{"user": "a@example.test"}], approve_by=[{"user": "b@example.test"}])
    w.add_document("d", "w", "lead", "p", assign={"reviewer": ["r1"]})
    rep = w.release("p", by="a", text=DROP_V2)
    assert rep["status"] == "pending", rep
    assert rep["impact"]["people"] == 4 and not [row for k, rows in rep["impact"].items() if isinstance(rows, list) for row in rows if row.get("person") == "r1"]
    assert w.approve_release("p", rep["release_id"], by="b", text_sha=rep["sha256"])["status"] == "accepted"
    assert w.documents["d"].timeline.machine.create == Machine.from_text(DROP_V2).create
    w.act("d", "r1", "note")
    assert w.readable_version("d", "r1") == 1 and w.readable_version("d", "r1", for_search=True) == 1
    rep = w.release("p", by="a", text=DROP_V3)
    assert rep["status"] == "pending", rep
    assert w.approve_release("p", rep["release_id"], by="b", text_sha=rep["sha256"])["status"] == "accepted"
    w.act("d", "r1", "note")
    assert w.readable_version("d", "r1") == 1 and w.readable_version("d", "r1", for_search=True) == 1


EVERYONE = """
name: everyone acts
initial: open
default_access: deny
create:
  by: everyone
  assign:
    helper: { from: everyone, min: 1, max: 1 }
states:
  open:
    access:
      - { who: author, serve: latest, find: latest }
    on:
      note: { to: open, by: everyone }
"""


def _everyone_world(members):
    people = {"m": {"org": "O", "unit": "U"}, "x": {"org": "O", "unit": "U"}, "inv": {"org": "O", "unit": "U"}, "lead": {"org": "O", "unit": "U", "positions": ["lead"]}}
    w = World({"p": Machine.from_text(EVERYONE)})
    w.add_org("O")
    for pid, p in people.items():
        w.add_user(pid, org="O", unit="U", positions=p.get("positions", ()))
    w.add_workspace("w", org="O", members=members)
    return people, w


def test_everyone_in_by_from_and_the_creation_s_by_is_anyone_with_a_role_in_the_workspace_by_both():
    """`everyone` is anyone with a role on the document, in an action's `by`, an `assign`'s `from` and the creation's `by` as in access:
    m holds a role in the workspace; x, the invited inv and lead (a position, no role) do not. By the oracle and by the system."""
    people, w = _everyone_world({"m": "editor"})
    ws = {"org": "O", "members": {"m": "editor"}}
    pol = from_dict(yaml.safe_load(EVERYONE))
    for who in ("x", "inv", "lead"):  # the creation's `by`
        assert Doc.create(pol, Cast.from_people(people), ws, "O", "d", who, who, {"helper": ["m"]}, None).reason == "not_permitted", who
        with pytest.raises(Refused) as e:
            w.add_document(f"d_{who}", "w", who, "p", assign={"helper": ["m"]})
        assert e.value.reason == "not_permitted", who
    assert Doc.create(pol, Cast.from_people(people), ws, "O", "d", "m", "m", {"helper": ["x"]}, None).reason == "assignment_invalid"  # `from`
    with pytest.raises(Refused) as e:
        w.add_document("d_x", "w", "m", "p", assign={"helper": ["x"]})
    assert e.value.reason == "assignment_invalid"
    d = Doc.create(pol, Cast.from_people(people), ws, "O", "d", "m", "m", {"helper": ["m"]}, None, invited=("inv",))
    w.add_document("d", "w", "m", "p", assign={"helper": ["m"]}, invited=("inv",))
    for who in ("x", "inv", "lead"):  # an action's `by`
        assert d.decide(who, "note").reason == "not_permitted", who
        with pytest.raises(Refused) as e:
            w.act("d", who, "note")
        assert e.value.reason == "not_permitted", who
    assert d.decide("m", "note").allowed
    w.act("d", "m", "note")


def test_release_rights_named_everyone_still_cover_every_known_person():
    """The host's rights to release and approve keep their meaning: `everyone` there is every known person, a role or none."""
    _, w = _everyone_world({})
    w.set_release_rights(release_by="everyone", approve_by="everyone")
    rep = w.release("p", by="x", text=EVERYONE.replace("note: { to: open, by: everyone }", "note: { to: open, by: author }"))
    assert rep["status"] == "pending", rep
    assert w.approve_release("p", rep["release_id"], by="lead", text_sha=rep["sha256"])["status"] == "accepted"


SAME_NAME = """
name: same name
initial: open
default_access: deny
attributes:
  num: {}
  reviewer: {}
create:
  by: { position: lead }
  set: [num]
  assign:
    reviewer: { from: unit, min: 1, max: 1 }
states:
  open:
    access:
      - { who: { position: lead }, serve: latest, find: latest }
    on: {}
"""


def test_a_name_given_as_a_slot_and_as_an_attribute_is_checked_once_as_each_by_both():
    """The people named and the attributes given at creation are kept apart: `reviewer` given also as an attribute that `set` does not name
    is refused as an attribute (attribute_needed), and `num` given also as a slot the creation does not declare is refused as a slot
    (assignment_invalid), by the oracle and by the system."""
    for assign, attrs, want in (({"reviewer": ["r"]}, {"num": "1", "reviewer": "r"}, "attribute_needed"),
                                ({"reviewer": ["r"], "num": ["r"]}, {"num": "1"}, "assignment_invalid")):
        assert _both_assign(SAME_NAME, attrs, assign) == (want, want), (assign, attrs)


@pytest.mark.parametrize("values", [[], "ab"])
def test_allowed_values_that_are_not_a_list_of_words_are_refused_by_both_loaders(values):
    from docflow import InvalidWorkflow
    from evalkit.oracle.policy import InvalidPolicy

    raw = yaml.safe_load(SAME_NAME)
    raw["attributes"]["num"] = {"values": values}
    text = yaml.safe_dump(raw)
    with pytest.raises(InvalidWorkflow):
        Machine.from_text(text)
    with pytest.raises(InvalidPolicy):
        from_dict(yaml.safe_load(text))


EVENT_OWN = """
name: event own
initial: open
default_access: own
states:
  open:
    access:
      - { who: author, serve: latest, find: latest }
    on:
      publish: { to: done, event: published }
  done:
    access:
      - { who: author, serve: latest, find: latest }
    on: {}
"""


def test_under_own_a_person_without_standing_is_refused_an_event_action_too_by_both():
    """Under own the standing check comes first, with or without an event: x, with no role, invitation, authorship or slot, is refused
    (not_permitted) when the event is passed in as x; the host fires it as the author, who stands."""
    people = {"lead": {"org": "O", "unit": "U"}, "x": {"org": "O", "unit": "U"}}
    d = Doc.create(from_dict(yaml.safe_load(EVENT_OWN)), Cast.from_people(people), {"org": "O", "members": {}}, "O", "d", "lead", "lead", None, None)
    w = World({"p": Machine.from_text(EVENT_OWN)})
    w.add_org("O")
    for pid in people:
        w.add_user(pid, org="O", unit="U")
    w.add_workspace("w", org="O", members={})
    w.add_document("d", "w", "lead", "p")
    assert d.decide("x", "publish", event="published").reason == "not_permitted"
    with pytest.raises(Refused) as e:
        w.act("d", "x", "publish", event="published")
    assert e.value.reason == "not_permitted"
    assert d.decide(None, "publish", event="published").allowed and d.decide("lead", "publish", event="published").allowed
    assert w.fire_event("d", "publish", "published") is not None and w.state_of("d") == "done"


@pytest.mark.parametrize("action, event", [("mark_finalized", "finalized"), ("upload", "uploaded"), ("mark_finalized", "promulgated")])
def test_an_outside_event_cannot_take_an_action_that_is_not_declared_for_it_by_both(action, event):
    """`event` (the language reference): the action is fired only by this outside event, never by a person. The analysis's actions are the
    author's and name no event: fired as an event they are refused (event_only) by the oracle, and the world rejects them and changes nothing."""
    from conftest import WORKFLOWS

    text = (WORKFLOWS / "card1_policy_analysis_simple.yml").read_text(encoding="utf-8")
    people = {"an": {"org": "O", "unit": "U"}}
    d = Doc.create(from_dict(yaml.safe_load(text)), Cast.from_people(people), {"org": "O", "members": {"an": "contributor"}}, "O", "d", "an")
    assert d.decide(None, action, event=event).reason == "event_only" and d.decide("an", action, event=event).reason == "event_only"
    w = World({"p": Machine.from_text(text)})
    w.add_org("O")
    w.add_user("an", org="O", unit="U")
    w.add_workspace("w", org="O", members={"an": "contributor"})
    w.add_document("d", "w", "an", "p")
    doc = w.documents["d"]
    before = (doc.timeline.entries, list(doc.shas), list(doc.actors), len(w.log))
    assert w.fire_event("d", action, event) is None
    assert (doc.timeline.entries, list(doc.shas), list(doc.actors)) == before[:3]
    assert [(e["kind"], e["reason"]) for e in w.log[before[3]:]] == [("rejected", "event_only")]
    w.act("d", "an", action)  # the person takes it
