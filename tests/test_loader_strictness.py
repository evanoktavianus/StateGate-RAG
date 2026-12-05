"""A workflow file is refused, with the problem named, when it says something the language does not mean: a key written twice, a word
in `serve` or `find` the language does not have, `odd` that is not true or false, a named choice that no action chooses, an `event` that is
not text."""

import pytest

from docflow import Machine
from docflow.support.model import InvalidWorkflow

BASE = """name: t
initial: a
create:
  by: anyone
  assign:
    reviewers: { from: anyone, min: 1 }
states:
  a:
    access:
      - { who: anyone, serve: latest, find: latest }
    on:
      go: { to: b, by: anyone }
  b:
    on: {}
"""


def problems(text: str) -> str:
    with pytest.raises(InvalidWorkflow) as refused:
        Machine.from_text(text)
    return "; ".join(refused.value.problems)


def test_the_base_workflow_is_valid():
    assert Machine.from_text(BASE).initial == "a"


def test_a_key_written_twice_is_refused_and_named():
    twice = BASE.replace("      go: { to: b, by: anyone }\n", "      go: { to: b, by: anyone }\n      go: { to: a, by: anyone }\n")
    assert "written twice" in problems(twice) and "'go'" in problems(twice)


def test_a_word_the_language_does_not_have_in_serve_or_find_is_refused():
    assert "no 'extra'" in problems(BASE.replace("serve: latest,", "serve: { from: b, extra: x },"))
    assert "no 'extra'" in problems(BASE.replace("find: latest }", "find: { from: b, extra: x } }"))


def test_odd_must_be_true_or_false():
    assert "`odd` is true or false" in problems(BASE.replace("min: 1 }", 'min: 1, odd: "yes" }'))
    assert Machine.from_text(BASE.replace("min: 1 }", "min: 1, odd: true }")).create.assign["reviewers"].odd is True


def test_a_choice_a_requirement_names_must_be_chosen_by_some_action():
    needs = BASE.replace("go: { to: b, by: anyone }", "go: { to: b, by: anyone, requires: { type: approval, choices: [verdict] } }")
    assert "names 'verdict'" in problems(needs)
    chosen = needs.replace("by: anyone, requires", "by: anyone, choose: { verdict: [yes, no] }, requires")
    assert Machine.from_text(chosen).states["a"]["go"].requires["choices"] == ("verdict",)


def test_an_event_that_is_not_text_is_refused():
    assert "`event` is the name of an outside event" in problems(BASE.replace("go: { to: b, by: anyone }", "go: { to: b, event: 5 }"))
    assert Machine.from_text(BASE.replace("go: { to: b, by: anyone }", "go: { to: b, event: promulgated }")).states["a"]["go"].event == "promulgated"
