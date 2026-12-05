"""What a refused request leaves behind and what it costs: the history of the document it names, the index, the work done for an identifier that is not a document, and the time, at the values the host has by default."""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import pytest

from api_kit import Stack
from docflow import Refused
from docflow.stores.world import World
from docflow import interface_host
from docflow.interface_host import Host, NotFoundHere, Refusal
from evalkit.paths import WORKFLOWS

MISSING = "no-such-document"
YML = Path(__file__).resolve().parent.parent / "workflows"


def actions_of(workflow: str) -> list[str]:
    return sorted(set(re.findall(r"^\s+(\w+): \{[^}]*\bto:", (YML / f"{workflow}.yml").read_text(encoding="utf-8"), re.M)) | {"upload"})


def histories(s: Stack) -> dict:
    return {d: (list(doc.shas), list(doc.actors), len(doc.timeline.entries)) for d, doc in s.world.documents.items()}


def asking(host: Host, who: str, doc: str, action: str) -> None:
    for call in (lambda: host.act(who, doc, action, None), lambda: host.open(who, doc)):
        try:
            call()
        except Refusal:
            pass


# ── a refused request writes nothing into a history ────────────────────

@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_a_refused_request_for_a_missing_or_a_hidden_document_leaves_every_history_as_it_was(workflow):
    s = Stack(workflow)
    doc = s.create()
    before, seq = histories(s), s.world.seq
    passed = 0
    for who in s.spec.people:
        for action in actions_of(workflow):
            passed += s.host._allows(who, doc, action)  # the trial the host makes
            asking(s.host, who, MISSING, action)  # the same work done on another document
    assert histories(s) == before and s.world.seq == seq
    assert passed >= 1  # at least one trial was one the engine accepts: the case that used to be written into the history


@pytest.mark.parametrize("workflow", ["card1_policy_analysis_simple", "knowledge_asset", "policy_analysis_team_single", "regulation_single"])
def test_the_next_real_action_after_refusals_is_recorded_as_its_actor(workflow):
    s = Stack(workflow)
    doc = s.create()
    for who in s.spec.people:
        for action in actions_of(workflow):
            asking(s.host, who, MISSING, action)
            s.host._allows(who, doc, action)
    entries = len(s.world.documents[doc].timeline.entries)
    s.host.upload(s.spec.owner, doc, "evalkit text of a new version")
    d = s.world.documents[doc]
    assert len(d.actors) == len(d.timeline.entries) == entries + 1 and d.actors[-1] == s.spec.owner


def test_an_action_refused_after_the_trial_passed_is_not_recorded_for_the_person_it_was_refused_to(monkeypatch):
    s = Stack("regulation_single")
    doc = s.create()
    act, real = World.act, []

    def another_acts_before_the_real_action(world, *args, **kwargs):
        if world is s.world and not real:  # the trial is made on a copy; this is the action itself
            real.append(1)
            act(world, doc, "t2", "submit_for_review")  # the state moves between the trial and the action
        return act(world, *args, **kwargs)

    monkeypatch.setattr(World, "act", another_acts_before_the_real_action)
    before = list(s.world.documents[doc].actors)
    with pytest.raises(Refusal):
        s.host.act("t1", doc, "submit_for_review", None)
    assert real and s.world.documents[doc].actors == before + ["t2"]


# ── the index ──────────────────────────────────────────────────────────

def test_an_upload_stages_beside_passages_already_at_the_key_and_keeps_only_its_own_once_the_version_exists():
    s = Stack("regulation_single")
    doc = s.create()
    version = s.world.documents[doc].timeline.version
    s.corpus.add(doc, version + 1, ["stale passage"], [[1.0] + [0.0] * 1535])
    kept = [p.content for p in s.corpus.passages_of(doc, version)]
    assert s.host.upload(s.spec.owner, doc, "evalkit text of the new version") == {"version": version + 1}
    assert [p.content for p in s.corpus.passages_of(doc, version + 1)] == ["evalkit text of the new version"]
    assert [p.content for p in s.corpus.passages_of(doc, version)] == kept


def test_an_upload_the_engine_refuses_after_the_check_leaves_the_passages_that_were_at_the_key_as_they_were(monkeypatch):
    s = Stack("regulation_single")
    doc = s.create()
    version = s.world.documents[doc].timeline.version
    s.corpus.add(doc, version + 1, ["preloaded passage"], [[1.0] + [0.0] * 1535])
    before = [(p.content, p.row) for p in s.corpus.passages_of(doc, version + 1)]
    monkeypatch.setattr(s.host, "_allows", lambda *a, **k: True)  # the check says yes; the engine, deciding again, says no
    with pytest.raises(Refusal):
        s.host.upload("emp", doc, "evalkit text of the new version")
    assert [(p.content, p.row) for p in s.corpus.passages_of(doc, version + 1)] == before


def test_a_creation_with_a_taken_identifier_is_refused_and_touches_nothing_of_the_document_that_has_it():
    s = Stack("regulation_single")
    doc = s.create()
    kept = [p.content for p in s.corpus.passages_of(doc, 1)]
    s.host.new_id = lambda: doc
    with pytest.raises(Refusal):
        s.host.create(s.spec.creator, s.spec.workspace, s.spec.workflow, None, [], {"drafting_team": ["t1"]}, None, "evalkit text of another document")
    assert [p.content for p in s.corpus.passages_of(doc, 1)] == kept


def test_a_creation_the_engine_refuses_leaves_no_staged_passages(monkeypatch):
    s = Stack("regulation_single")
    s.host.new_id = lambda: "dzz"
    spec, reached = s.spec, []
    machine = s.world.workflows[spec.workflow]
    creator = spec.creator or spec.owner
    assign = {k: v for k, v in spec.assign.items() if machine.create and k in machine.create.assign} or None
    attrs = {k: v[0] for k, v in spec.attrs.items()} or None

    add_document = World.add_document

    def refuses(world, *args, **kwargs):
        if world is not s.world:  # the host's trial of the creation is made on a copy
            return add_document(world, *args, **kwargs)
        reached.append(1)  # the host's own checks have passed: the passages are staged by now
        assert s.corpus.by_version.get(("dzz", 1))
        raise Refused("not_accepted")

    monkeypatch.setattr(World, "add_document", refuses)
    with pytest.raises(Refusal):
        s.host.create(creator, spec.workspace, spec.workflow, None if spec.owner == creator else spec.owner, list(spec.invited), assign, attrs, "evalkit text of a document")
    assert reached and not s.corpus.by_version.get(("dzz", 1)) and "dzz" not in s.world.documents


def counted(call) -> dict:
    """How many times the engine's decision and its lookup of a workspace's people ran during `call` (watched from outside: nothing is replaced)."""
    counts = {"readable_version": 0, "members": 0}

    def watch(frame, event, arg):
        if event == "call" and frame.f_code.co_name in counts and frame.f_code.co_filename.endswith("world.py"):
            counts[frame.f_code.co_name] += 1

    sys.setprofile(watch)
    try:
        call()
    except Refusal:
        pass
    finally:
        sys.setprofile(None)
    return counts


@pytest.mark.parametrize("call", [
    lambda h, d: h.open("emp", d), lambda h, d: h.open("emp", d, "1"), lambda h, d: h.upload("emp", d, "x"),
    lambda h, d: h.act("emp", d, "submit_for_review", None)], ids=["open", "open_version", "upload", "act"])
def test_an_identifier_that_is_not_a_document_costs_as_many_decisions_and_workspace_lookups_as_a_hidden_document(call):
    s = Stack("regulation_single")
    doc = s.create()
    hidden, missing = (counted(lambda t=target: call(s.host, t)) for target in (doc, MISSING))
    assert hidden["readable_version"] >= 1 and hidden == missing, (hidden, missing)


# ── a creation is checked again once nothing can change ────────────────

def test_a_creator_who_leaves_the_organization_between_the_checks_and_the_creation_is_refused():
    s = Stack("card1_policy_analysis_simple")

    def leaves_then_id():
        s.world.add_user("analyst", None, unit="U1")  # the host removes the analyst from the organization: a change that takes the writer lock itself
        return "dchanged"

    s.host.new_id = leaves_then_id
    r = s.post("analyst", "/documents", {"workspace": "w", "workflow": "card1_policy_analysis_simple", "text": "evalkit text"})
    assert (r.status_code, r.content) == (403, b'{"error":"forbidden"}') and "dchanged" not in s.world.documents


def test_an_invited_person_who_moves_to_another_organization_between_the_checks_and_the_creation_is_refused():
    s = Stack("regulation_single")
    s.world.add_org("OZ")

    def moves_then_id():
        s.world.add_user("t1", "OZ", unit="ZO")
        return "dchanged"

    s.host.new_id = moves_then_id
    body = {"workspace": s.spec.workspace, "workflow": "regulation_single", "assign": {"drafting_team": ["t2"], "invited": ["t1"]}, "text": "evalkit text"}
    r = s.post("lead", "/documents", body)
    assert (r.status_code, r.content) == (403, b'{"error":"forbidden"}') and "dchanged" not in s.world.documents


# ── a failure is not a refusal, the race path answers as a missing document ──

def test_a_creation_that_fails_inside_the_engine_leaves_no_staged_passages(monkeypatch):
    s = Stack("regulation_single")
    s.host.new_id = lambda: "dzz"
    spec, reached = s.spec, []
    machine = s.world.workflows[spec.workflow]
    creator = spec.creator or spec.owner
    assign = {k: v for k, v in spec.assign.items() if machine.create and k in machine.create.assign} or None
    attrs = {k: v[0] for k, v in spec.attrs.items()} or None
    add_document = World.add_document

    def fails(world, *args, **kwargs):
        if world is not s.world:
            return add_document(world, *args, **kwargs)
        reached.append(1)
        raise RuntimeError("the store is down")

    monkeypatch.setattr(World, "add_document", fails)
    with pytest.raises(RuntimeError):
        s.host.create(creator, spec.workspace, spec.workflow, None if spec.owner == creator else spec.owner, list(spec.invited), assign, attrs, "evalkit text of a document")
    assert reached and not s.corpus.by_version.get(("dzz", 1))


@pytest.mark.parametrize("route", ["act", "upload"])
def test_a_refusal_by_the_engine_after_the_check_answers_as_a_missing_document_to_a_person_who_may_not_open_it(monkeypatch, route):
    s = Stack("regulation_single")
    doc = s.create()
    monkeypatch.setattr(s.host, "_allows", lambda *a, **k: True)  # the trial passed; the engine, deciding again, refuses
    call = (lambda: s.host.act("emp", doc, "submit_for_review", None)) if route == "act" else (lambda: s.host.upload("emp", doc, "evalkit text"))
    with pytest.raises(NotFoundHere):
        call()


# ── the decision log ───────────────────────────────────────────────────

LOG_ENTRIES_PER_REFUSAL = 1  # every refused request that names a document is logged once, by the one decision `enforcement.open` makes for it


@pytest.mark.parametrize("call", [
    lambda h, d: h.open("emp", d), lambda h, d: h.open("emp", d, "1"), lambda h, d: h.upload("emp", d, "x"),
    lambda h, d: h.act("emp", d, "submit_for_review", None)], ids=["open", "open_version", "upload", "act"])
def test_a_refused_request_adds_one_entry_to_the_decision_log_and_nothing_caps_the_log(call):
    s = Stack("regulation_single")
    doc = s.create()
    log = s.service.enforcement.log
    for target in (doc, MISSING):  # a hidden document and one that does not exist
        before = len(log)
        with pytest.raises(Refusal):
            call(s.host, target)
        assert len(log) - before == LOG_ENTRIES_PER_REFUSAL, target
    before = len(log)
    for _ in range(2000):
        with pytest.raises(Refusal):
            call(s.host, MISSING)
    assert len(log) - before == 2000 * LOG_ENTRIES_PER_REFUSAL  # no cap
