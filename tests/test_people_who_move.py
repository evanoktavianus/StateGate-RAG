"""People who move or change, against the `who` table and the rules of workflows/language_reference.txt:

  `user: <email>`   that person;                       `unit`  people of the document's unit;
  `attr: { <name>: <value> }`  people whose attribute has that value;
  a document's unit is the one it was created in (`World.add_document`: "fixed from here on");
  what is known of a person is replaced by `World.add_user` with the same id (the host's call that moves people).

Who a person is is read at each request: after a move, the answers to opening, finding and acting follow the new facts at once."""

import pytest

from docflow import Machine
from docflow.stores.world import World
from docflow.support.model import Refused

NAMED = """name: Named and unit rules
initial: draft
default_access: deny
states:
  draft:
    access:
      - { who: author, serve: latest, find: latest }
      - { who: { user: nia@example.test }, serve: latest, find: latest }
      - { who: unit, serve: latest, find: nothing }
    on:
      note: { to: draft, by: { user: nia@example.test } }
      check: { to: draft, by: unit }
"""

ATTRIBUTE = """name: Attribute rules
initial: draft
default_access: deny
states:
  draft:
    access:
      - { who: author, serve: latest, find: latest }
      - { who: { attr: { clearance: high } }, serve: latest, find: latest }
    on:
      stamp: { to: draft, by: { attr: { clearance: high } } }
"""


def world_of(text, extra=(), members=None):
    name = Machine.from_text(text)
    world = World({"w": name})
    world.add_org("O1"), world.add_org("O2")
    world.add_user("ann", "O1", unit="U1")
    for args in extra:
        world.add_user(*args[:2], **args[2])
    world.add_workspace("W1", "O1", members={"ann": "contributor", **(members or {})})
    world.add_document("d1", "W1", "ann", "w")
    return world


def may(world, who, action) -> bool:
    try:
        world.act("d1", who, action)
    except Refused:
        return False
    return True


def answers(world, who, action):
    return (world.readable_version("d1", who, for_search=False), world.readable_version("d1", who, for_search=True), may(world, who, action))


def test_a_person_named_by_user_who_moves_keeps_what_the_name_gives_and_the_unit_rights_follow_the_move():
    """nia is named by `user:` and is in the document's unit; ola is in another unit. nia moves out of the unit, ola into it."""
    world = world_of(NAMED, [("nia", "O1", {"unit": "U1"}), ("ola", "O1", {"unit": "U2"})])
    assert answers(world, "nia", "note") == (1, 1, True)  # by name
    assert may(world, "nia", "check")  # by unit
    assert answers(world, "ola", "check") == (None, None, False)
    world.add_user("nia", "O1", unit="U2")
    world.add_user("ola", "O1", unit="U1")
    assert world.documents["d1"].unit == "U1"  # the document stays in its unit
    assert answers(world, "nia", "note") == (1, 1, True)  # the name keeps opening, finding and `note`
    assert not may(world, "nia", "check")  # the unit right is gone
    assert answers(world, "ola", "check") == (1, None, True)  # the unit rule: opens, finds nothing, may check
    assert not may(world, "ola", "note")
    world.add_user("nia", "O2", unit=None)  # out of the organization altogether: the name still covers her
    assert answers(world, "nia", "note") == (1, 1, True)


def test_a_person_whose_attribute_changes_gains_and_loses_with_it():
    """pat's clearance goes from high to low and back; a person who never had it never gains."""
    world = world_of(ATTRIBUTE, [("pat", "O1", {"unit": "U1", "attrs": {"clearance": "high"}}), ("quin", "O1", {"unit": "U1", "attrs": {"clearance": "low"}})])
    assert answers(world, "pat", "stamp") == (1, 1, True)
    assert answers(world, "quin", "stamp") == (None, None, False)
    world.add_user("pat", "O1", unit="U1", attrs={"clearance": "low"})
    assert answers(world, "pat", "stamp") == (None, None, False)
    world.add_user("quin", "O1", unit="U1", attrs={"clearance": "high"})
    assert answers(world, "quin", "stamp") == (1, 1, True)
    world.add_user("pat", "O1", unit="U1", attrs={"clearance": "high", "region": "east"})  # back, with another attribute beside it
    assert answers(world, "pat", "stamp") == (1, 1, True)
    world.add_user("pat", "O1", unit="U1")  # no attributes: never a `when` value
    assert answers(world, "pat", "stamp") == (None, None, False)


# ── counted people ───────────────────────────────────────────────────────

ALL_OF_ANYONE = """name: Everyone approves
initial: draft
default_access: {access}
states:
  draft:
    access:
      - {{ who: author, serve: latest, find: latest }}
      - {{ who: everyone, serve: latest, find: latest }}
    on:
      approve: {{ to: done, by: anyone, requires: {{ type: approval, pass: all }} }}
  done:
    access:
      - {{ who: author, serve: latest, find: latest }}
    on: {{}}
"""


def test_pass_all_by_anyone_under_deny_is_met_only_when_every_known_person_has_approved():
    """"`pass: all` ... count[s] the people `by` covers among every known person; with `by: anyone` ... that is every known
    person, with standing on the document or not"; under `default_access: deny` acting needs no standing."""
    world = world_of(ALL_OF_ANYONE.format(access="deny"), [("bo", "O1", {"unit": "U1"}), ("cy", "O2", {})])  # cy: another organization, no role
    for who in ("ann", "bo"):
        world.act("d1", who, "approve")
        assert world.state_of("d1") == "draft", who
    world.act("d1", "cy", "approve")
    assert world.state_of("d1") == "done"


def test_pass_all_by_anyone_with_a_person_who_has_no_standing_is_never_met():
    """"a person without standing cannot act, so there `pass: all` is met only when every known person has standing and has
    given their part"."""
    world = world_of(ALL_OF_ANYONE.format(access="own"), [("bo", "O1", {"unit": "U1"}), ("cy", "O2", {})], members={"bo": "viewer"})  # bo has standing, cy none
    for who in ("ann", "bo"):
        world.act("d1", who, "approve")
    assert world.state_of("d1") == "draft"
    with pytest.raises(Refused):
        world.act("d1", "cy", "approve")  # no standing
    assert world.state_of("d1") == "draft"
