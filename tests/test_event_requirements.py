"""An action an outside event fires counts no people: a workflow file with `event` and a `requires` of type approval or signature is refused,
by the system's loader and by the oracle's."""

import pytest
import yaml

from docflow import InvalidWorkflow, Machine
from evalkit.oracle.policy import InvalidPolicy, from_dict

BASE = """
name: events
initial: draft
default_access: deny
states:
  draft:
    access:
      - { who: author, serve: latest, find: latest }
    on:
      publish: { to: done, event: published }
  done:
    access:
      - { who: author, serve: latest, find: latest }
    on: {}
"""


@pytest.mark.parametrize("kind", ["approval", "signature"])
def test_an_event_action_that_counts_people_is_refused_by_both_loaders(kind):
    text = BASE.replace("publish: { to: done, event: published }", f"publish: {{ to: done, event: published, requires: {{ type: {kind} }} }}")
    with pytest.raises(InvalidWorkflow) as e:
        Machine.from_text(text)
    assert "an action an outside event fires counts no people" in str(e.value)
    with pytest.raises(InvalidPolicy) as e2:
        from_dict(yaml.safe_load(text))
    assert "counts no people" in str(e2.value)


def test_an_event_action_without_a_requirement_and_a_person_s_approval_are_read():
    assert Machine.from_text(BASE).states["draft"]["publish"].event == "published"
    from_dict(yaml.safe_load(BASE))
    person = BASE.replace("publish: { to: done, event: published }", "publish: { to: done, by: author, requires: { type: approval } }")
    assert Machine.from_text(person).states["draft"]["publish"].requires["type"] == "approval"
    from_dict(yaml.safe_load(person))


def test_no_shipped_workflow_has_an_event_action_that_counts_people():
    from pathlib import Path

    for f in sorted((Path(__file__).parent.parent / "workflows").glob("*.yml")):
        m = Machine.load(f)
        assert not [(s, a) for s, acts in m.states.items() for a, t in acts.items() if t.event and t.requires], f.name


def test_the_oracle_counts_people_for_exactly_the_requirement_types_the_engine_counts():
    """Each loader refuses an event action that counts people, and the one-vote rule reads the same types: the oracle keeps its own
    list, which must name every type the engine counts and no other."""
    from docflow.access_control.access_policy_engine import requirements
    from evalkit.oracle.policy import COUNTS_PEOPLE

    engine = {name for name in requirements.types() if requirements.counts_people({"type": name})}
    assert engine == set(COUNTS_PEOPLE)
