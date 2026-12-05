"""A workflow whose access rules use every kind of rule term, with histories, people and documents to decide on (for the read-decision tests).

Every term kind is met in the rules: the terms that read only the person and those that read the document (author, invited, unit,
assigned, same, and `all` of both kinds), with `when` conditions on attributes and choices, rules with no `who`, a state with no rules
and rules that give nothing.
"""

from __future__ import annotations

import itertools

from docflow import Machine
from docflow.stores.state_history import Timeline
from docflow.support.model import Person

RULES = """
name: Terms
initial: draft
default_access: {default}
attributes:
  level: {{ values: [unit, org, public] }}
  group: {{}}
states:
  draft:
    guidance: "Draft of {{group}}."
    access:
      - who: author
        serve: latest
        find: {{ from: final }}
      - who: [invited, {{ assigned: reviewer }}]
        role: viewer
        serve: latest
        guidance: "Reviewing for {{group}}."
      - when: {{ level: unit }}
        who: unit
        role: viewer
        serve: {{ from: final }}
      - who: {{ all: [{{ position: head }}, {{ same: {{ group: group }} }}] }}
        role: editor
        serve: latest
      - who: {{ all: [{{ group: qa }}, unit] }}
        serve: latest
        find: latest
      - who: {{ all: [{{ group: qa }}, {{ position: head }}] }}
        role: viewer
        serve: latest
      - who: {{ attr: {{ clearance: high }} }}
        role: viewer
        serve: latest
        guidance: "Cleared reader."
      - who: {{ role: editor }}
        role: editor
        serve: latest
      - when: {{ level: org }}
        who: [everyone, organization]
        role: viewer
        serve: {{ from: final }}
      - who: {{ user: u3@example.test }}
        role: viewer
        serve: latest
      - who: org_admin
        role: viewer
        serve: {{ from: draft }}
      - when: {{ level: public }}
        who: public
        role: viewer
        serve: {{ from: final }}
      - who: public
        role: none
        serve: nothing
    on:
      upload: {{ to: draft }}
      review: {{ to: draft, assign: {{ reviewer: {{ from: anyone }} }} }}
      finish: {{ to: final, choose: {{ level: [unit, org, public] }} }}
  final:
    access:
      - when: {{ level: [unit, org] }}
        who: everyone
        serve: {{ from: final }}
      - who: anyone
        role: viewer
        serve: {{ from: final }}
        find: {{ from: draft }}
    on:
      reopen: {{ to: draft }}
      archive: {{ to: archived }}
  archived:
    on:
      reopen: {{ to: draft }}
"""


def machine(default: str) -> Machine:
    return Machine.from_text(RULES.format(default=default))


def histories(m: Machine) -> list[Timeline]:
    """Histories in every state, with and without assignments and choices, several versions, and versions that reached `final` earlier."""
    out = []
    for group, level, reviewer, versions, states in itertools.product(
            (None, "tax"), (None, "unit", "org", "public"), (None, ("u1",), ("u2", "u4")), ((1,), (1, 2), (1, 3, 2)),
            (("draft",), ("draft", "final"), ("draft", "final", "draft"), ("draft", "final", "archived"), ("draft", "archived", "draft"))):
        entries = [("version", versions[0])]
        if reviewer:
            entries.append(("assigned", "reviewer", reviewer))
        if group:
            entries.append(("chose", "group", group))
        for i, state in enumerate(states):
            if i < len(versions) - 1:
                entries.append(("version", versions[i + 1]))
            if level and state == "final":
                entries.append(("chose", "level", level))
            entries.append(("state", state))
        out.append(Timeline(m, tuple(entries)))
    return out


def people() -> list[Person]:
    out = []
    for pid, role, groups, admin, in_org, unit, positions, attrs in itertools.product(
            ("u0", "u1", "u2", "u3", "u4"), (None, "viewer", "editor"), ((), ("qa",), ("tax",), ("qa", "tax")), (False, True), (False, True),
            (None, "U1", "U2"), ((), ("head",)), ({}, {"clearance": "high"}, {"clearance": "low"})):
        out.append(Person(id=pid, email=f"{pid}@example.test", role=role, groups=groups, org_admin=admin, in_org=in_org, unit=unit,
                          positions=positions, attrs=attrs))
    return out


DOCUMENTS = [(author, invited, unit) for author in ("u0", "u1", None) for invited in (set(), {"u2"}, {"u1", "u3"}) for unit in ("U1", "U2", None)]
