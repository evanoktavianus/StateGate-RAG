"""`public` and `organization` on actions, against the written rule: workflows/language_reference.txt, "who" table,

  `public`        anyone signed in with no role (access rules);
  `organization`  anyone of the organization (acting); those with no role here (access rules);

where `public` is defined for access rules only. So on an action's `by`, on an assignment's `from` and on the creation's `by`, `public` covers
nobody, and `organization` covers every person of the workspace's organization; under `default_access: own` a person also needs standing on
the document to act. Each answer of the engine is compared with the oracle's, and both with the rule."""

import pytest

from docflow import Machine
from docflow.stores.world import World
from docflow.support.model import Refused
from evalkit.oracle import Cast, Doc
from evalkit.oracle.policy import load_policy

TEXT = """name: Terms on actions
initial: draft
default_access: {mode}
create:
  by: {creator}
  assign:
    helper: {{ from: anyone, min: 0 }}
states:
  draft:
    access:
      - {{ who: author, serve: latest, find: latest }}
    on:
      poke: {{ to: draft, by: {term} }}
      pick: {{ to: draft, by: author, assign: {{ helper: {{ from: {term}, min: 1, max: 1 }} }} }}
"""

PEOPLE = {
    "ann": {"org": "O1", "unit": "U1"},  # the author, a contributor
    "mem": {"org": "O1", "unit": "U1"},  # a viewer of the workspace
    "org1": {"org": "O1", "unit": "U2"},  # of the organization, no role
    "ext": {"org": "O2", "unit": "X1"},  # another organization, no role
    "solo": {},  # signed in, no organization
}
WORKSPACE = {"org": "O1", "members": {"ann": "contributor", "mem": "viewer"}}


def worlds(tmp_path, mode, term):
    """Two workflows: `made` (the term on the creation) and `terms` (anyone creates; the term on `poke` and on `pick`'s `from`)."""
    paths = {}
    for name, creator in (("made", term), ("terms", "anyone")):
        paths[name] = tmp_path / f"{name}.yml"
        paths[name].write_text(TEXT.format(mode=mode, term=term, creator=creator), encoding="utf-8")
    world = World({name: Machine.load(path) for name, path in paths.items()})
    world.set_release_rights(release_by="anyone", approve_by="anyone")
    world.add_org("O1"), world.add_org("O2")
    for pid, p in PEOPLE.items():
        world.add_user(pid, p.get("org"), unit=p.get("unit"))
    world.add_workspace("W1", "O1", WORKSPACE["members"])
    return world, {name: load_policy(path) for name, path in paths.items()}, Cast.from_people(PEOPLE)


def engine_creates(world, creator) -> bool:
    try:
        world.add_document(f"c-{creator}", "W1", creator, "made", creator=creator)
    except Refused:
        return False
    return True


def engine_acts(world, doc, who, action, inp=None) -> bool:
    try:
        world.act(doc, who, action, input=inp or {})
    except Refused:
        return False
    return True


def expected(term, mode, person, standing) -> bool:
    """The written rule."""
    if term == "public":
        return False
    of_org = PEOPLE[person].get("org") == "O1"
    return of_org and (mode == "deny" or standing)


@pytest.mark.parametrize("mode", ["deny", "own"])
@pytest.mark.parametrize("term", ["public", "organization"])
def test_public_covers_nobody_on_actions_and_organization_covers_its_people_on_engine_and_oracle(tmp_path, mode, term):
    world, policy, cast = worlds(tmp_path, mode, term)
    rows = []
    # the creation's `by` (standing is not asked at a creation: the creator is its author)
    for p in PEOPLE:
        od = Doc.create(policy["made"], cast, WORKSPACE, "O1", f"c-{p}", p, p)
        rows.append(("create", p, engine_creates(world, p), isinstance(od, Doc), term != "public" and PEOPLE[p].get("org") == "O1"))
    # an action's `by`, on a document of ann's under the other workflow
    world.add_document("d1", "W1", "ann", "terms", creator="ann")
    od = Doc.create(policy["terms"], cast, WORKSPACE, "O1", "d1", "ann", "ann")
    assert isinstance(od, Doc)
    for p in PEOPLE:
        rows.append(("by", p, engine_acts(world, "d1", p, "poke"), od.apply(p, "poke").allowed, expected(term, mode, p, p in WORKSPACE["members"])))
    # an assignment's `from`: ann chooses each person in turn
    for p in PEOPLE:
        inp = {"helper": [p]}
        rows.append(("from", p, engine_acts(world, "d1", "ann", "pick", inp), od.apply("ann", "pick", inp).allowed,
                     term != "public" and PEOPLE[p].get("org") == "O1"))
    differ = [r for r in rows if not (r[2] == r[3] == r[4])]
    assert differ == [], f"(where, person, engine, oracle, written rule): {differ}"
