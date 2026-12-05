"""What must not be able to change the rules in force.

A workflow version goes live only through a release that has been approved. These tests try the other ways: the mapping a world keeps its workflows in, the
repository put back after a failed write, the rules objects themselves, and rules changed in place behind the world's back.
"""

import shutil
from pathlib import Path

import pytest

from docflow import Machine
from docflow.access_control.access_policy_engine import who as whomod
from docflow.access_control.access_policy_engine.machine import AccessRule
from docflow.stores.repository import DIMS, InMemoryRepository, PassageIn
from docflow.stores.state_history import Timeline
from docflow.stores.workflow_releases import RulesDiverged, ReleaseRefused
from docflow.stores.world import World
from docflow.stores.world_store import WriteThrough, approve_pending, open_world

WORKFLOWS = Path(__file__).resolve().parent.parent / "workflows"
S = "card1_policy_analysis_simple"
TEXT = (WORKFLOWS / f"{S}.yml").read_text()
WIDER = TEXT.replace("      - { who: author, serve: latest, find: latest }", "      - { who: [author, unit], serve: latest, find: latest }")
assert WIDER != TEXT
content = lambda doc, version: [PassageIn(0, (0, 0), "", f"{doc} v{version}", tuple([0.1] * DIMS))]


def released_world(directory):
    """A world opened on a repository and a directory of workflow files, its first release approved, one document `d0` of person `a`; `c` is of a's unit, with no role."""
    shutil.copy(WORKFLOWS / f"{S}.yml", Path(directory) / f"{S}.yml")
    w = open_world(InMemoryRepository(), directory, content=content)
    w.set_release_rights(release_by="anyone", approve_by="anyone")
    w.add_org("O1")
    for u in ("a", "b", "c"):
        w.add_user(u, "O1", unit="U1")
    w.add_workspace("W1", "O1", members={"a": "contributor", "b": "viewer"})
    p = w.release(S, by="a")
    approve_pending(w, S, p["release_id"], by="b")
    w.add_document("d0", "W1", "a", S)
    assert w.readable_version("d0", "c") is None  # the rules in force give the document to its author only
    return w


def stored_world():
    w = World({S: Machine.from_text(TEXT)}, WriteThrough(InMemoryRepository(), content))
    w.set_release_rights(release_by="anyone", approve_by="anyone")
    w.add_org("O1")
    for u in ("a", "b", "c"):
        w.add_user(u, "O1", unit="U1")
    w.add_workspace("W1", "O1", members={"a": "contributor", "b": "viewer"})
    p = w.release(S, by="a", text=TEXT)
    approve_pending(w, S, p["release_id"], by="b")
    w.add_document("d0", "W1", "a", S)
    return w


def attempt(fn):
    try:
        fn()
    except Exception:
        pass


def test_the_mapping_of_workflows_cannot_be_used_to_put_a_version_in_force(tmp_path):
    w = released_world(tmp_path)
    wider = Machine.from_text(WIDER)
    attempt(lambda: w.workflows.mark_released(S, wider, w.workflow_sha(S), TEXT))
    attempt(lambda: w.workflows.register("extra", wider))
    attempt(lambda: w.invite("d0", "b"))  # an ordinary write after the attempts
    assert w.workflows[S] is not wider
    assert w.readable_version("d0", "c") is None
    with pytest.raises(Exception):
        w.add_document("d1", "W1", "a", "extra")  # nothing released under that name


def test_a_world_put_back_from_its_repository_runs_the_released_rules(tmp_path):
    w = released_world(tmp_path)
    wider = Machine.from_text(WIDER)
    attempt(lambda: w.workflows.mark_released(S, wider, w.workflow_sha(S), TEXT))
    w.store.restore(w)
    assert w.workflows[S] is not wider
    assert w.readable_version("d0", "c") is None


def test_a_document_whose_rules_were_swapped_does_not_keep_them_through_the_next_write():
    w = stored_world()
    w.documents["d0"].timeline = Timeline(Machine.from_text(WIDER), w.documents["d0"].timeline.entries)
    attempt(lambda: w.invite("d0", "b"))
    assert w.readable_version("d0", "c") is None


@pytest.mark.parametrize("name", ["states_item", "states_merge", "states_update", "access_item", "access_list", "guidance_update", "attribute"])
def test_the_rules_of_a_loaded_workflow_cannot_be_changed(name):
    m = Machine.from_text(TEXT)
    state = next(iter(m.states))
    attacks = {
        "states_item": lambda: m.states.__setitem__("x", {}),
        "states_merge": lambda: m.states.__ior__({"x": {}}),
        "states_update": lambda: m.states.update({"x": {}}),
        "access_item": lambda: m.access.__setitem__(state, ()),
        "access_list": lambda: list(m.access.values())[0].append(1),
        "guidance_update": lambda: m.guidance.update({state: "other"}),
        "attribute": lambda: setattr(m, "default_access", "own"),
    }
    with pytest.raises((TypeError, AttributeError)):
        attacks[name]()


def test_rules_changed_in_place_are_found_before_the_next_write():
    w = stored_world()
    w.invite("d0", "b")  # a write: the rules in force have been checked
    m = w.workflows[S]
    assert w.readable_version("d0", "c") is None
    changed = (AccessRule(who=whomod.parse(["author", "unit"], "x", []), serve=("latest",), find=("latest",)),)
    with pytest.raises(TypeError):
        dict.__setitem__(m.access, "working_document", changed)  # the mapping is not a dict: no dict method can write to it
    m.access._d["working_document"] = changed  # reaching past the guard to its private part
    with pytest.raises(RulesDiverged):
        w.verify_rules()
    with pytest.raises(Exception):
        w.invite("d0", "c")
    assert "c" not in w.documents["d0"].invited
