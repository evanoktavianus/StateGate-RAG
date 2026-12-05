"""The shipped world builders give nobody the right to release or approve unless the caller names who, and apply exactly what is named."""

import inspect

import pytest

from docflow import Machine
from docflow.support import regulations, synthetic
from conftest import FIXTURES, WORKFLOWS

IDENTITY = {"orgs": [{"id": "O1", "units": [{"id": "U1", "workspace": "W-U1"}]}],
            "users": [{"id": "ann", "unit": "U1", "roles": ["analyst"]}, {"id": "bob", "unit": "U1", "roles": ["qa_member"]}], "personal_workspaces": []}


def synthetic_world(**rights):
    return synthetic.build_world({"policy_analysis": Machine.load(FIXTURES / "policy_analysis.yml")}, [], IDENTITY, **rights)


def regulation_world(**rights):
    return regulations.build_world({"regulation_single": Machine.load(WORKFLOWS / "regulation_single.yml")}, {"regulations": []}, [], **rights)


@pytest.mark.parametrize("make", [synthetic_world, regulation_world])
def test_a_builder_called_without_the_rights_is_a_type_error_not_a_world_where_anyone_may_release(make):
    with pytest.raises(TypeError, match="release_by|approve_by"):
        make()


@pytest.mark.parametrize("builder", [synthetic.build_world, regulations.build_world])
def test_the_rights_are_required_keywords_without_a_default(builder):
    parameters = inspect.signature(builder).parameters
    for name in ("release_by", "approve_by"):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY and parameters[name].default is inspect.Parameter.empty


@pytest.mark.parametrize("make, person", [(synthetic_world, "ann"), (regulation_world, "inv")])
def test_a_builder_applies_the_rights_it_is_given_and_nothing_more(make, person):
    nobody = make(release_by=(), approve_by=())
    assert "may not release" in nobody._may(person, "release") and "may not approve" in nobody._may(person, "approve")
    only_release = make(release_by="anyone", approve_by=())
    assert only_release._may(person, "release") is None and "may not approve" in only_release._may(person, "approve")
    named = make(release_by=[{"user": f"{person}@example.test"}], approve_by="anyone")  # a `user` term names a person the builder has already made
    assert named._may(person, "release") is None
    assert all("may not release" in named._may(u, "release") for u in named.users if u != person)
