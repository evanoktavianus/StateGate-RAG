"""`resolve` and `readable_version` read the first rule of the state that applies and covers the person, with the timeline's
assignments and choices in the context (never the caller's); `with_history` is the context `dataclasses.replace` gives."""

from __future__ import annotations

import dataclasses
import random

import pytest

from docflow.access_control.access_policy_engine import access, who as whomod
from docflow.access_control.access_policy_engine.access import resolve, with_history
from docflow.support.model import Context, Person
from access_terms import DOCUMENTS, histories, machine, people


def test_with_history_is_the_replaced_context():
    tl = histories(machine("own"))[40]
    ctx = Context(actor=Person("a"), author_id="u1", input={"x": 1}, members=(Person("b"),), invited=frozenset({"u2"}), given=2, asked=3,
                  version=4, unit="U1", digest="d", event="e", voted=frozenset({"u3"}), assigned={"caller": ("z",)}, choices={"caller": "z"})
    made = with_history(ctx, tl, tl.choices())
    assert made == dataclasses.replace(ctx, assigned=tl.assigned(), choices=tl.choices())
    assert made.digest_of is ctx.digest_of and ctx.assigned == {"caller": ("z",)}  # the given context is not changed
    assert with_history(None, tl, tl.choices()) == dataclasses.replace(Context(), assigned=tl.assigned(), choices=tl.choices())


def _resolve_by_replace(timeline, person, ctx=None):
    """`resolve` as the language defines it: the timeline's assignments and choices in the context, the first rule that applies and covers."""
    ctx = dataclasses.replace(ctx or Context(), assigned=timeline.assigned(), choices=timeline.choices())
    choices = timeline.choices()
    for rule in timeline.machine.access_rules(timeline.state):
        if any(choices.get(name) not in values for name, values in rule.when.items()):
            continue
        if whomod.covers(rule.who, person, ctx, "access"):
            return access.Access(rule.role, access._version(rule.serve, timeline), access._version(rule.find, timeline), rule.guidance)
    return None


@pytest.mark.parametrize("default", ["own", "deny"])
def test_resolve_is_the_first_rule_that_applies_and_covers(default):
    m = machine(default)
    rng = random.Random(7)
    timelines, persons = histories(m), people()
    for person in rng.sample(persons, 150):
        for tl in rng.sample(timelines, 40):
            for author, invited, unit in DOCUMENTS[::2]:
                ctx = Context(author_id=author, invited=frozenset(invited), unit=unit, assigned={"reviewer": ("u0",)})  # the caller's assignment is not read
                assert resolve(tl, person, ctx) == _resolve_by_replace(tl, person, ctx)
