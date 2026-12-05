"""The `coverage:` section of a world file: extra people, document variants, person moves.

    coverage:
      people:    {au: {org: O1, unit: U1}}                 # added to the cast of the variants only; the base cast is the one the grid uses
      variants:  {author_apart: {owner: au, assign: {analyst: [an]}},
                  rotated:      {first: [c2, c3, c1]},                       # these people come first in the cast, in this order: they are tried first as actors
                  invited_one:  {invited: [c4], checks: [{action: form_committee, by: km, state: awaiting_committee, input: {committee: [c1, c2, c4]}}]}}
      moves:                                               # each: the person, what changes, and the variant it is made in (default: the base document)
        - {name: analyst_leaves, person: an, variant: author_apart, unit: ZU}

A variant may change `owner`, `creator`, `invited`, `assign` (merged over the base's), add `people`, and put people `first` in the cast. The order of the cast
decides who gives the first part of an action that needs several people, and which people an action that asks the actor to name people (`assign`) gets.
`checks` are requests a variant adds to every situation whose state matches: the action, the person, and the input; the oracle says whether each is accepted.
A check with `create` (its name) instead of `action` is a creation request, asked where each walk creates the document: `by` creates it naming `assign`
(merged over the variant's), e.g. `{create: two_analysts, by: lead, assign: {analyst: [an, au]}}`; the oracle says whether the creation is accepted.
`in_blind_sample: false` marks a variant whose walks are kept out of a sample of situations drawn for a reader; the walks, the grid and the oracle do not read it.
A move changes the fields it names (`unit`, `org`, `groups`, `positions`) and nothing else; its reverse puts them back to the fixture's values.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import yaml

from docflow.stores.workflow_definitions import _Loader

from ..worlds import WORLDS, Spec, load_spec

FIELDS = ("unit", "org", "groups", "positions")


@dataclass(frozen=True)
class Move:
    name: str
    person: str
    changes: dict
    variant: str | None = None  # None: the base document

    def reverse(self, spec: Spec) -> dict:
        p = spec.people[self.person]
        return {k: (list(p.get(k) or []) if k in ("groups", "positions") else p.get(k)) for k in self.changes}


@dataclass
class Coverage:
    workflow: str
    base: Spec
    variants: dict[str, Spec] = field(default_factory=dict)
    moves: list[Move] = field(default_factory=list)
    checks: dict[str, list[dict]] = field(default_factory=dict)  # variant -> extra action requests
    not_in_blind_sample: set = field(default_factory=set)  # variants marked `in_blind_sample: false` in the world file

    def spec_of(self, variant: str | None) -> Spec:
        return self.base if variant is None else self.variants[variant]


def load(workflow: str) -> Coverage:
    base = load_spec(workflow)
    raw = yaml.load((WORLDS / f"{workflow}.yml").read_text(encoding="utf-8"), Loader=_Loader).get("coverage") or {}
    extra = raw.get("people") or {}
    people = {**base.people, **{k: v for k, v in extra.items() if k not in base.people}}  # only the variants have the extra people; the base cast is the published one
    cov = Coverage(workflow, base)
    for name, v in (raw.get("variants") or {}).items():
        v = dict(v)
        cast = {**people, **(v.pop("people", None) or {})}
        first = list(v.pop("first", None) or [])
        if v.pop("in_blind_sample", True) is False:
            cov.not_in_blind_sample.add(name)
        assert all(p in cast for p in first), f"{workflow}: variant {name}: `first` names someone not in the cast"
        cast = {**{p: cast[p] for p in first}, **{k: x for k, x in cast.items() if k not in first}}
        if "checks" in v:
            cov.checks[name] = [dict(c) for c in v.pop("checks")]
            for c in cov.checks[name]:
                assert ("action" in c) != ("create" in c), f"{workflow}: variant {name}: a check names an `action` or a `create`, not both or neither: {c}"
                assert c.get("by") in cast, f"{workflow}: variant {name}: a check names someone not in the cast: {c}"
                assert "create" not in c or set(c) <= {"create", "by", "assign", "owner"}, f"{workflow}: variant {name}: a creation check has `create`, `by`, `assign` and `owner` only: {c}"
        cov.variants[name] = replace(
            base, people=cast, owner=v.pop("owner", base.owner), creator=v.pop("creator", base.creator),
            invited=list(v.pop("invited", base.invited)), assign={**base.assign, **{k: list(x) for k, x in (v.pop("assign", None) or {}).items()}},
        )
        assert not v, f"{workflow}: variant {name} has keys this reader does not know: {sorted(v)}"
    for m in raw.get("moves") or []:
        m = dict(m)
        name, person, variant = m.pop("name"), m.pop("person"), m.pop("variant", None)
        assert set(m) <= set(FIELDS), f"{workflow}: move {name} changes {sorted(set(m) - set(FIELDS))}"
        spec = cov.spec_of(variant)
        assert person in spec.people, f"{workflow}: move {name}: no person {person}"
        cov.moves.append(Move(name, person, {k: (list(v) if k in ("groups", "positions") else v) for k, v in m.items()}, variant))
    return cov
