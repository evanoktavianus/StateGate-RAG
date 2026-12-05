"""The read decision made with a state's rules reduced for one person (`plan_for`, `readable_version_planned`) is the decision
`readable_version` makes, for every kind of rule term (`access_terms.RULES`), under both default accesses, in both modes."""

from __future__ import annotations

import random

import pytest

from docflow.access_control.access_policy_engine import who as whomod
from docflow.access_control.access_policy_engine.access import PERSON_ONLY, plan_for, readable_version, readable_version_planned
from docflow.support.model import Context
from access_terms import DOCUMENTS, histories, machine, people


@pytest.mark.parametrize("default", ["own", "deny"])
def test_the_planned_decision_is_the_decision(default):
    m = machine(default)
    rng = random.Random(20261128)
    timelines, persons = histories(m), people()
    checked = 0
    for person in rng.sample(persons, 400):
        plans = {state: plan_for(m.access_rules(state), person) for state in m.states}
        for tl in rng.sample(timelines, 60):
            for author, invited, unit in DOCUMENTS:
                ctx = Context(author_id=author, invited=frozenset(invited), unit=unit)
                for for_search in (True, False):
                    want = readable_version(tl, person, ctx, for_search=for_search)
                    got = readable_version_planned(tl, plans[tl.state], person, author, invited, unit, for_search)
                    assert got == want, (person, tl.entries, author, invited, unit, for_search)
                    checked += 1
    assert checked == 400 * 60 * len(DOCUMENTS) * 2


def test_every_term_kind_goes_through_both_parts_of_the_plan():
    """Each kind of term is met by `plan_for`; the person-only kinds are answered there, the others are left to each document."""
    m = machine("own")
    kinds = set()

    def walk(term):
        kinds.add(term.kind)
        for part in term.parts:
            walk(part)

    for state in m.states:
        for rule in m.access_rules(state):
            for term in rule.who or ():
                walk(term)
    assert PERSON_ONLY <= kinds
    assert {"author", "invited", "unit", "assigned", "same", "all", "attr", "role", "user", "group", "position", "org_admin", "everyone",
            "organization", "public", "anyone"} <= kinds
    left = set()
    for person in people()[::37]:
        for state in m.states:
            for _, cover, _ in plan_for(m.access_rules(state), person):
                if cover is not True:
                    for term in cover:
                        walk_left = [term]
                        while walk_left:
                            t = walk_left.pop()
                            left.add(t.kind)
                            walk_left.extend(t.parts)
    assert {"author", "invited", "unit", "assigned", "same", "all"} <= left
    assert not (left & PERSON_ONLY)  # a term that reads only the person is never left to the documents


@pytest.mark.parametrize("kind", sorted(PERSON_ONLY))
def test_a_person_only_term_reads_nothing_of_the_context(kind):
    """`plan_for` answers these kinds with an empty context: `who._matches` must give the same answer whatever the context holds."""
    term = {"attr": whomod.Term("attr", pairs=(("clearance", ("high",)),)), "position": whomod.Term("position", ("head",)),
            "role": whomod.Term("role", ("editor",)), "user": whomod.Term("user", ("u1@example.test",)),
            "group": whomod.Term("group", ("qa",))}.get(kind, whomod.Term(kind))
    full = Context(author_id="u1", invited=frozenset({"u1"}), unit="U1", assigned={"reviewer": ("u1",)}, choices={"level": "org", "group": "qa"})
    for person in people()[::11]:
        assert whomod._matches(term, person, Context(), "access") == whomod._matches(term, person, full, "access")
