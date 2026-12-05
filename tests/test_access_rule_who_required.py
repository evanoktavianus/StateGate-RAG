"""An access rule names whom it covers (workflows/language_reference.txt, access: `who` is required; a rule whose `who` is left out, null or an
empty list is a problem of the file). Such a rule never loads, so it can neither cover everyone (null was read as unrestricted) nor nobody.

`by` keeps its own rule (language reference, transition): left out, or null, it is the action with no `by`: under `deny`, the default, nobody
may take it; under `own`, anyone with standing on the document. An empty list names nobody, so nobody may take the action.
"""

import pytest
import yaml

from docflow import InvalidWorkflow, Machine, Refused
from docflow.stores.world import World
from conftest import WORKFLOWS

CARD1 = (WORKFLOWS / "card1_policy_analysis_simple.yml").read_text(encoding="utf-8")
RULE = "      - { who: author, serve: latest, find: latest }"
assert RULE in CARD1


@pytest.mark.parametrize("who", ["null", "", "[]", "[{ nothing: here }]"], ids=["null", "empty_value", "empty_list", "no_readable_term"])
def test_an_access_rule_whose_who_names_nobody_is_refused_at_load(who):
    text = CARD1.replace(RULE, f"      - {{ who: {who}, serve: latest, find: latest }}")
    assert text != CARD1
    with pytest.raises(InvalidWorkflow, match="who"):
        Machine.from_text(text)


def test_an_access_rule_without_who_is_refused_and_one_with_who_loads():
    with pytest.raises(InvalidWorkflow, match="who"):
        Machine.from_text(CARD1.replace(RULE, "      - { serve: latest, find: latest }"))
    m = Machine.from_text(CARD1)
    assert all(rule.who for state in m.states for rule in m.access_rules(state))


def test_every_workflow_file_of_the_paper_names_a_who_on_every_rule():
    for path in sorted(WORKFLOWS.glob("*.yml")):
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.SafeLoader)
        for state, spec in raw["states"].items():
            for rule in (spec or {}).get("access") or []:
                assert rule.get("who") not in (None, [], ""), (path.name, state, rule)
        Machine.load(path)


ACTION = """
name: By
initial: a
default_access: {default}
states:
  a:
    access:
      - {{ who: author, serve: latest, find: latest }}
    on:
      go: {{ to: b{by} }}
  b:
    access:
      - {{ who: author, serve: latest, find: latest }}
    on: {{}}
"""


def world(default, by):
    w = World({"w": Machine.from_text(ACTION.format(default=default, by=by))})
    w.add_org("O")
    w.add_user("ann", "O", unit="U")
    w.add_workspace("W", "O", {"ann": "contributor"})
    w.add_document("d", "W", "ann", "w")
    return w


@pytest.mark.parametrize("default", ["deny", "own"])
@pytest.mark.parametrize("by", ["", ", by: null", ", by: []"], ids=["left_out", "null", "empty_list"])
def test_by_left_out_null_or_empty_follows_its_own_rule(default, by):
    """Left out or null: under deny nobody may act, under own the author (who has standing) may; an empty list: nobody, under either."""
    w = world(default, by)
    allowed = default == "own" and by != ", by: []"
    if allowed:
        w.act("d", "ann", "go")
        assert w.state_of("d") == "b"
    else:
        with pytest.raises(Refused) as r:
            w.act("d", "ann", "go")
        assert r.value.reason == "not_permitted" and w.state_of("d") == "a"
