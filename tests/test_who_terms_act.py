"""Who-terms read when a person acts and when a slot is chosen again (workflows/language_reference.txt, `who`): `public` is "anyone signed in
with no role (access rules)", so an action whose `by` names only `public` lets nobody act; `assigned: <name>` is "the people chosen under that
name", so a person no longer chosen under it is not covered."""

import pytest

from docflow import Machine, Refused
from docflow.stores.world import World

PUBLIC_ACTS = """
name: Public in by
initial: open
default_access: deny
states:
  open:
    access:
      - { who: [author, public], serve: latest }
    on:
      close: { to: closed, by: public }
  closed:
    access:
      - { who: author, serve: latest }
    on: {}
"""

SLOT = """
name: A slot chosen again
initial: review
default_access: deny
create:
  by: anyone
  assign:
    reviewer: { from: anyone, min: 1, max: 1 }
states:
  review:
    access:
      - { who: [author, { assigned: reviewer }], serve: latest }
    on:
      reassign: { to: review, by: author, assign: { reviewer: { from: anyone, min: 1, max: 1 } } }
"""


def world(text):
    m = Machine.from_text(text)
    w = World({m.name: m})
    w.add_org("O")
    for p in ("a", "b", "c", "x"):
        w.add_user(p, "O", unit="U")
    w.add_workspace("W", "O", members={"a": "contributor"})
    return w, m.name


def test_an_action_whose_by_names_only_public_lets_nobody_act():
    w, name = world(PUBLIC_ACTS)
    w.add_document("d", "W", "a", name)
    for who in ("x", "a"):  # x: signed in, no role in the workspace; a: the author, with a role
        with pytest.raises(Refused):
            w.act("d", who, "close")
    assert w.state_of("d") == "open" and w.readable_version("d", "x") == 1  # `public` still covers x in an access rule


def test_a_person_no_longer_chosen_under_a_slot_is_not_covered_by_it():
    w, name = world(SLOT)
    w.add_document("d", "W", "a", name, assign={"reviewer": ["b"]})
    assert w.readable_version("d", "b") == 1 and w.readable_version("d", "c") is None
    w.act("d", "a", "reassign", input={"reviewer": ["c"]})
    assert w.readable_version("d", "c") == 1
    assert w.readable_version("d", "b") is None  # the former reviewer
