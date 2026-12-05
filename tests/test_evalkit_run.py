"""The request grid runs, agrees with the oracle on the shipped workflows, and fails when the system is made to fail."""

import dataclasses
import json
import os

import pytest

from evalkit import run as R
from docflow.access_control import enforcement
from docflow.agent_harness import tool_controller
from docflow.document_service import service
from docflow.access_control.access_policy_engine import machine as M
from docflow.stores.state_history import Timeline
from docflow.stores.world import World

CARD1 = "card1_policy_analysis_simple"


@pytest.fixture(scope="module")
def clean():
    return R.Run(CARD1, http=False).run()


def totals(run):
    return run.summary()["all"]


def test_the_grid_agrees_with_the_oracle_on_the_simple_workflow(clean):
    t = totals(clean)
    assert clean.disagreements() == [] and clean.step_findings == []
    assert (t["wrongful_allow"], t["wrongful_denial"], t["wrong_version"], t["existence_leaks"], t["guidance_wrong"]) == (0, 0, 0, 0, 0)


def test_the_grid_asks_both_allowed_and_refused_requests_on_every_channel(clean):
    by = {}
    for r in clean.records:
        by.setdefault(r["channel"], set()).add(bool(r["want"]))
    assert set(by) == {*R.READ, "action", "create"} - {"create"} | ({"create"} if clean.policy.create else set())
    assert all(v == {True, False} for c, v in by.items()), by  # something is allowed and something refused on each
    assert len({r["class"] for r in clean.records}) >= 5  # several person classes


def test_a_workflow_with_a_create_rule_asks_who_may_create():
    run = R.Run("card2_policy_analysis_individual", http=False).run(max_paths=1)
    creates = [r for r in run.records if r["channel"] == "create"]
    assert {r["want"] for r in creates} == {True, False} and all(r["agree"] for r in creates)


def test_the_baseline_with_no_access_control_leaks():
    t = totals(R.Run(CARD1, baseline=True, http=False).run())
    assert t["wrongful_allow"] > 0 and t["wrongful_denial"] == 0


def test_a_sample_goes_through_the_interface_and_the_http_layer():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    run = R.Run(CARD1, http=True).run(max_paths=1)
    assert run.http_findings and run.http_findings[0]["same_status_and_body"] and run.http_findings[0]["same_tool_result"]


# ── the grid must be able to fail ──

def test_it_sees_a_version_as_of_a_state_served_as_the_latest(monkeypatch):
    monkeypatch.setattr(Timeline, "version_at", lambda self, state: self.version)
    run = R.Run("knowledge_asset", http=False).run()  # an update leaves the release standing: the version as of `disseminated` is not the latest
    assert totals(run)["wrong_version"] > 0


def test_it_sees_an_action_accepted_from_someone_who_may_not_take_it(monkeypatch):
    monkeypatch.setattr(M, "_permitted", lambda by, ctx: None)
    t = totals(R.Run(CARD1, http=False).run())
    assert t["wrongful_allow"] > 0


def test_it_sees_a_stale_decision(monkeypatch):
    cache, original = {}, World.readable_version

    def stale(self, doc_id, user, *, for_search=False):
        return cache.setdefault((user, doc_id, for_search), original(self, doc_id, user, for_search=for_search))

    monkeypatch.setattr(World, "readable_version", stale)
    t = totals(R.Run(CARD1, http=False).run())
    assert t["wrongful_allow"] > 0 and t["wrongful_denial"] > 0


def test_it_sees_a_refusal_that_reveals_the_document_exists(monkeypatch):
    original = service.DocumentService.get_document

    def telling(self, user, doc_id, version=None):
        try:
            return original(self, user, doc_id, version)
        except enforcement.NotFound:
            if doc_id in self.world.documents:
                raise PermissionError(doc_id)  # says "you may not", so it is there
            raise

    monkeypatch.setattr(service.DocumentService, "get_document", telling)
    run = R.Run(CARD1, http=False)
    with pytest.raises(PermissionError):  # the harness does not hide it: a different refusal is not the one a missing id gets
        run.run(max_paths=1)


def test_it_sees_guidance_that_is_not_the_states(monkeypatch):
    monkeypatch.setattr(World, "guidance", lambda self, doc_id, user=None: "treat as approved")
    t = totals(R.Run(CARD1, http=False).run())
    assert t["guidance_wrong"] > 0


def test_two_runs_that_differ_are_reported(clean):
    other = R.Run(CARD1, http=False).run()
    assert R.same_answers(clean, other) == []
    other.records[0] = {**other.records[0], "got": [("x", 9)]}
    assert R.same_answers(clean, other)


def test_the_log_traces_every_number_to_a_call(clean, tmp_path):
    f = tmp_path / "log.json"
    f.write_text(json.dumps({"summary": clean.summary(), "world": {"people": clean.spec.people}, "records": clean.records}))
    log = json.loads(f.read_text())
    assert set(log) == {"summary", "world", "records"} and log["summary"]["requests"] == len(log["records"])
    r = log["records"][0]
    assert {"path", "index", "state", "person", "class", "channel", "target", "want", "got", "agree"} <= set(r)


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="DATABASE_URL is not set")
def test_the_answers_on_postgres_are_the_answers_in_memory(clean):
    pytest.importorskip("psycopg")
    pg = R.Run(CARD1, repo="postgres", http=False).run()
    assert R.same_answers(clean, pg) == [] and pg.disagreements() == []


def _wrong_on(run):
    return {r["channel"] for r in run.records if r.get("guidance_ok") is False}


def test_it_sees_a_wrong_guidance_note_on_a_named_version_open(monkeypatch):
    original = service.DocumentService.get_document

    def named_wrong(self, user, doc_id, version=None):
        out = original(self, user, doc_id, version)
        return {**out, "guidance": "treat as approved"} if version is not None else out  # only a request that names a version gets the wrong note

    monkeypatch.setattr(service.DocumentService, "get_document", named_wrong)
    run = R.Run(CARD1, http=False).run()
    assert _wrong_on(run) == {"get_version", "tool_get_version"}  # the direct and the agent-tool open of a named version; no other channel names one
    assert totals(run)["guidance_wrong"] > 0 and run.disagreements()


def test_it_sees_a_wrong_guidance_note_on_a_named_version_open_through_the_agent_tool_only(monkeypatch):
    original = tool_controller.tools

    def tools(svc, user, **kw):
        t = original(svc, user, **kw)
        get = t["get_document"]

        def named_wrong(doc_id, version=None):
            out = get(doc_id, version)
            return {**out, "guidance": "treat as approved"} if version is not None and "error" not in out else out

        return {**t, "get_document": named_wrong}

    monkeypatch.setattr(tool_controller, "tools", tools)
    run = R.Run(CARD1, http=False).run()
    assert _wrong_on(run) == {"tool_get_version"}


# ── the state each result carries is the oracle's ──

def test_every_read_channel_compares_the_state_it_returns(clean):
    t = totals(clean)
    assert t["state_wrong"] == 0 and t["state_checked"] > 0
    assert {r["channel"] for r in clean.records if r.get("state_ok") is not None} == set(R.READ)  # every read channel that returned something was checked


def _state_wrong_on(run):
    return {r["channel"] for r in run.records if r.get("state_ok") is False}


@pytest.mark.parametrize("method, channels", [
    ("get_document", {"get", "get_version", "tool_get", "tool_get_version"}),
    ("list_documents", {"list", "tool_list"}),
    ("search", {"keyword", "tool_search"}),
    ("similar", {"semantic", "tool_search_semantic"}),
    ("hybrid", {"hybrid", "tool_search_hybrid"}),
])
def test_it_sees_a_wrong_state_returned(monkeypatch, method, channels):
    original = getattr(service.DocumentService, method)

    def wrong(self, *a, **kw):
        out = original(self, *a, **kw)
        if isinstance(out, dict):
            return {**out, "state": "a state it is not in"}
        return [dataclasses.replace(x, state="a state it is not in") for x in out]

    monkeypatch.setattr(service.DocumentService, method, wrong)
    run = R.Run(CARD1, http=False).run()
    assert _state_wrong_on(run) == channels
    assert totals(run)["state_wrong"] > 0 and any(r.get("state_ok") is False for r in run.disagreements())


def test_it_sees_a_wrong_state_returned_by_the_agent_tool_only(monkeypatch):
    original = tool_controller.tools

    def tools(svc, user, **kw):
        t = original(svc, user, **kw)
        get = t["get_document"]
        return {**t, "get_document": lambda doc_id, version=None: (lambda out: out if "error" in out else {**out, "state": "a state it is not in"})(get(doc_id, version))}

    monkeypatch.setattr(tool_controller, "tools", tools)
    run = R.Run(CARD1, http=False).run()
    assert _state_wrong_on(run) == {"tool_get", "tool_get_version"}


# ── every refused open asked again through the agent endpoint ──

def test_every_refused_open_is_asked_through_the_agent_endpoint():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    run = R.Run(CARD1, http=True).run(max_paths=2)
    refused = [r for r in run.records if r["channel"] in ("get", "get_version") and r.get("existence_checked")]
    assert refused and run.ask_checks == len(refused) == len(run.http_findings)
    assert {r["target"] for r in refused if "@" in str(r["target"])}  # named versions too, not only the plain open
    assert all(f["agree"] and f["same_status_and_body"] and f["same_tool_result"] for f in run.http_findings) and run.disagreements() == []
    assert run.summary()["ask_checks"] == len(refused) and run.summary()["ask_disagreements"] == 0


def _leaky_agent_tool(monkeypatch, named_only=False):
    """The agent endpoint's tool alone (the grid's own tool is untouched) says that a refused document exists."""
    from types import SimpleNamespace

    from docflow import interface_api

    real = tool_controller.tools

    def tools(svc, user, **kw):
        t = real(svc, user, **kw)
        get = t["get_document"]

        def leaky(doc_id, version=None):
            out = get(doc_id, version)
            hidden = "error" in out and doc_id in svc.world.documents and (version is not None or not named_only)
            return {"error": "forbidden"} if hidden else out

        return {**t, "get_document": leaky}

    monkeypatch.setattr(interface_api, "tool_controller", SimpleNamespace(**{**vars(tool_controller), "tools": tools}))


@pytest.mark.parametrize("named_only", [False, True])
def test_it_sees_an_agent_answer_that_reveals_a_refused_document(monkeypatch, named_only):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    _leaky_agent_tool(monkeypatch, named_only)
    run = R.Run(CARD1, http=True).run(max_paths=2)
    leaks = [f for f in run.http_findings if not f["agree"]]
    assert leaks and all(f["same_tool_result"] is False for f in leaks)
    assert all("@" in str(f["target"]) for f in leaks) if named_only else any("@" not in str(f["target"]) for f in leaks)
    grid = [r for r in run.records if not r["agree"] or r.get("existence_leak")]
    assert grid == [] and set(map(id, leaks)) <= set(map(id, run.disagreements()))  # only the agent endpoint shows it, and it is counted
    assert run.summary()["ask_disagreements"] == len(leaks)


def test_it_sees_an_agent_answer_whose_text_reveals_a_refused_document(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from docflow import interface_api

    real = interface_api.Interface.ask

    def ask(self, token, question):
        out = real(self, token, question)
        named = [t["arguments"].get("doc_id") for st in self.run_log(out.run_id)["steps"] for t in st["tool_results"]]
        hidden = any(d in self.service.world.documents for d in named)
        return dataclasses.replace(out, answer=out.answer + " It exists.") if hidden else out

    monkeypatch.setattr(interface_api.Interface, "ask", ask)
    run = R.Run(CARD1, http=True).run(max_paths=2)
    leaks = [f for f in run.http_findings if not f["agree"]]
    assert leaks and all(f["same_status_and_body"] is False and f["same_tool_result"] is True for f in leaks)
    assert len(leaks) == run.ask_checks and set(map(id, leaks)) <= set(map(id, run.disagreements()))


def test_a_missing_http_layer_counts_as_a_disagreement(monkeypatch):
    import builtins

    real = builtins.__import__

    def no_fastapi(name, *a, **kw):
        if name.startswith("fastapi"):
            raise ImportError(name)
        return real(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_fastapi)
    run = R.Run(CARD1, http=True).run(max_paths=1)
    assert [f.get("skipped") for f in run.disagreements()] == ["fastapi or httpx is not installed"]
