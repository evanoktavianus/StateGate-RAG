"""Every read route of the document service as an agent tool, checked against the independent oracle without a model.

Who may read what comes from the table in test_access_control.py (read off workflows/knowledge_asset.yml) and, for the route check,
from the oracle of `evalkit` (`evalkit.agent_routes`). No network, no paid call.
"""

import dataclasses
import json

import pytest

from docflow import model_client as mc
from docflow.access_control import enforcement
from docflow.agent_harness import agent_loop, tool_controller
from docflow.document_service import service
from docflow.model_client import ModelClient, Scripted, Settings, chat_response
from evalkit import agent_routes as AR
from evalkit import paths as paths_mod
from test_access_control import ORACLE, PEOPLE, QUERY, expected_for, gw, world  # noqa: F401  (the ministry fixture and its table)

CARD1 = "card1_policy_analysis_simple"


def embed(text):
    return list(QUERY)


def bound(gw, user):
    return tool_controller.tools(gw, user, embed=embed)


# ── 1. The tools and their arguments ───────────────────────────────────

def test_the_search_tool_takes_a_kind_of_keyword_semantic_or_hybrid():
    by_name = {s["function"]["name"]: s["function"] for s in tool_controller.SCHEMAS}
    assert list(by_name) == ["list_documents", "get_document", "search"]
    params = by_name["search"]["parameters"]
    assert params["properties"].keys() == {"query", "kind", "limit"} and params["required"] == ["query", "kind"] and params["additionalProperties"] is False
    assert params["properties"]["kind"]["enum"] == list(tool_controller.SEARCH_KINDS) == ["keyword", "semantic", "hybrid"]
    text = by_name["search"]["description"]
    assert not hasattr(tool_controller, "DEFAULT_SEARCH_KIND") and text.index("keyword") < text.index("semantic") < text.index("hybrid")
    assert not any(w in text.lower() for w in ("default", "prefer", "best", "usually", "recommend"))  # each kind in one neutral line
    assert by_name["get_document"]["parameters"]["properties"].keys() == {"doc_id", "version"}


@pytest.mark.parametrize("arguments", [{"query": "zebra", "kind": "fuzzy"}, {"query": "zebra", "kind": 3}, {"query": "zebra", "kind": True},
                                       {"query": "zebra", "kind": ["keyword"]}, {"query": "zebra", "kind": "Keyword"},
                                       {"query": " ", "kind": "semantic"}, {"query": "", "kind": "hybrid"}, {"query": "zebra"}, {"query": "zebra", "limit": 5},
                                       {"query": "zebra", "kind": None}])
def test_no_kind_a_kind_there_is_not_or_nothing_to_embed_is_a_bad_request(gw, arguments):
    assert tool_controller.call(bound(gw, "ann"), "search", arguments) == {"error": "bad_request"}


def test_a_search_without_a_kind_is_refused_before_anything_is_decided(gw):
    b = bound(gw, "ann")
    assert tool_controller.call(b, "search", {"query": "zebra", "limit": 50}) == {"error": "bad_request"} == b["search"]("zebra", 50)
    assert gw.log == []  # nothing was searched, so nothing was logged
    hybrid = tool_controller.call(b, "search", {"query": "zebra", "kind": "hybrid", "limit": 50})
    assert [h["id"] for h in hybrid["hits"]] == [h.doc for h in gw.hybrid("ann", "zebra", QUERY, 50)]


@pytest.mark.parametrize("kind", tool_controller.SEARCH_KINDS)
def test_each_kind_returns_only_what_the_person_may_read_at_their_version_with_state_and_guidance(gw, kind):
    for user in PEOPLE:
        out = tool_controller.call(bound(gw, user), "search", {"query": "zebra", "kind": kind, "limit": 50})
        assert {(h["id"], h["version"]) for h in out["hits"]} == set(expected_for(user).items()), (user, kind)
        assert all(h["state"] == gw.world.state_of(h["id"]) and h["guidance"] == gw.world.guidance(h["id"], user) for h in out["hits"])


@pytest.mark.parametrize("kind, method", [("keyword", "search"), ("semantic", "similar"), ("hybrid", "hybrid")])
def test_each_kind_goes_to_its_route_of_the_service_and_is_logged_there(gw, kind, method):
    out = tool_controller.call(bound(gw, "ext"), "search", {"query": "zebra", "kind": kind, "limit": 3})
    expect = {"search": lambda: gw.search("ext", "zebra", 3), "similar": lambda: gw.similar("ext", QUERY, 3), "hybrid": lambda: gw.hybrid("ext", "zebra", QUERY, 3)}[method]()
    assert [(h["id"], h["version"], h["score"]) for h in out["hits"]] == [(h.doc, h.version, h.score) for h in expect]
    log = gw.log
    assert [e["channel"] for e in log] == [{"search": "search", "similar": "similar", "hybrid": "hybrid"}[method]] * 2 and log[0]["user"] == "ext"
    assert log[0]["returned"] == log[1]["returned"]


def test_a_named_version_opens_only_if_it_is_the_persons_and_is_refused_like_a_missing_document(gw):
    for user in PEOPLE:
        b = bound(gw, user)
        for doc in ORACLE:
            for v in (0, 1, 2, 3, -1):
                out = tool_controller.call(b, "get_document", {"doc_id": doc, "version": v})
                if ORACLE[doc].get(user) == v:
                    assert (out["id"], out["version"], out["state"]) == (doc, v, gw.world.state_of(doc)) and "guidance" in out
                else:
                    assert out == {"error": "not_found"} == tool_controller.call(b, "get_document", {"doc_id": "no-such-document", "version": v})


def test_a_search_by_meaning_without_a_query_embedder_is_a_setup_error_not_an_answer(gw):
    b = tool_controller.tools(gw, "ann")
    assert tool_controller.call(b, "search", {"query": "zebra", "kind": "keyword"})["hits"]
    for kind in ("semantic", "hybrid"):
        with pytest.raises(tool_controller.NoQueryEmbedder):
            tool_controller.call(b, "search", {"query": "zebra", "kind": kind})


def test_the_service_can_hold_the_query_embedder(gw):
    svc = service.DocumentService(gw.world, gw.corpus, embed=embed)
    assert svc.embed is embed
    hits = tool_controller.call(tool_controller.tools(svc, "ext"), "search", {"query": "zebra", "kind": "hybrid", "limit": 50})["hits"]
    assert {(h["id"], h["version"]) for h in hits} == set(expected_for("ext").items())


def test_the_query_embedder_of_a_deployment_uses_the_client_and_its_embedding_model():
    script = Scripted([mc.embedding_response([[0.5] * 4])])
    client = ModelClient(Settings(), script)
    assert tool_controller.query_embedder(client)("a query") == [0.5] * 4
    path, body = script.requests[0]
    assert path == "/embeddings" and body == {"model": Settings().embedding_model, "input": ["a query"]}


def test_a_query_that_cannot_be_embedded_ends_the_run_as_a_model_error(gw):
    def failing(text):
        raise mc.ModelClientError("the embeddings service did not answer")

    script = Scripted([chat_response(None, calls=[("search", {"query": "zebra", "kind": "semantic"})]), chat_response("never sent")])
    result = agent_loop.run(ModelClient(Settings(), script), tool_controller.tools(gw, "ann", embed=failing), "q")
    assert result.stop_reason == "model_error" and result.answer is None and len(script.requests) == 1
    assert "did not answer" in result.log["steps"][0]["error"]


def test_the_system_prompt_names_the_kinds_without_preferring_one():
    text = agent_loop.load_system_prompt()
    assert all(k in text for k in ("keyword", "semantic", "hybrid", "get_document can name a version"))
    assert not any(w in text.lower() for w in ("prefer", "default", "best", "usually", "first try"))


# ── 2. The route check against the oracle ──────────────────────────────

CHANNELS = {"agent_list", "agent_list_workspace", "agent_get", "agent_get_version", "agent_search_keyword", "agent_search_semantic",
            "agent_search_hybrid", "agent_search_no_kind"}


@pytest.fixture(scope="module")
def routes():
    return AR.AgentRoutes(CARD1).run(4)


def test_the_route_check_agrees_with_the_oracle_on_every_agent_route(routes):
    assert routes.disagreements() == [] and routes.step_findings == []
    rows = AR.table(routes)
    assert set(rows) == CHANNELS
    for c, v in rows.items():
        assert v["n"] > 0 and v["log_checked"] == v["n"] and v["log_wrong"] == 0, c
        if c == "agent_search_no_kind":  # always refused: nothing returned to check, and every call refused
            assert v["no_kind_not_refused"] == 0 and v["wrongful_allow"] == 0, v
            continue
        assert v["state_checked"] > 0 and v["guidance_checked"] > 0 and v["fields_checked"] > 0, c


def test_the_route_check_asks_allowed_and_refused_requests_on_every_route(routes):
    by = {}
    for r in routes.records:
        by.setdefault(r["channel"], set()).add(bool(r["want"]))
    assert by.pop("agent_search_no_kind") == {False}  # a search that names no kind is never allowed
    assert all(v == {True, False} for v in by.values()), by
    assert any(r["existence_checked"] for r in routes.records if r["channel"] == "agent_get_version")


def test_the_route_check_asks_every_person_of_the_cast(routes):
    assert {r["person"] for r in routes.records} == set(routes.spec.people)
    classed = AR.AgentRoutes(CARD1, everyone=False).run(4)
    assert len(classed.records) < len(routes.records) and classed.disagreements() == []


@pytest.mark.parametrize("workflow", paths_mod.WORKFLOWS)
def test_every_workflow_agrees_on_its_first_walks(workflow):
    run = AR.AgentRoutes(workflow).run(2)
    assert run.disagreements() == [] and run.step_findings == [] and set(AR.table(run)) == CHANNELS


# A planted fault on each route must show; the oracle is not touched.

def _unrestricted_visible(monkeypatch, method):
    original = getattr(service.DocumentService, method)

    def leaky(self, user, *a, **kw):
        everyone = {d: doc.timeline.version for d, doc in self.world.documents.items()}
        visible = self.enforcement.visible
        self.enforcement.visible = lambda u, for_search=True: everyone
        try:
            return original(self, user, *a, **kw)
        finally:
            self.enforcement.visible = visible

    monkeypatch.setattr(service.DocumentService, method, leaky)


@pytest.mark.parametrize("method, channels", [("search", {"agent_search_keyword"}), ("similar", {"agent_search_semantic"}),
                                              ("hybrid", {"agent_search_hybrid"})])
def test_a_search_route_that_ranks_hidden_versions_is_caught_on_that_route_only(monkeypatch, method, channels):
    _unrestricted_visible(monkeypatch, method)
    run = AR.AgentRoutes(CARD1).run(4)
    assert {r["channel"] for r in run.records if r["leak"]} == channels


def test_a_named_version_that_opens_another_version_is_caught(monkeypatch):
    original = enforcement.Enforcement.open

    def loose(self, user, doc_id, version=None):
        opened, state, guidance = original(self, user, doc_id, None)  # any version named opens the person's version
        return opened, state, guidance

    monkeypatch.setattr(enforcement.Enforcement, "open", loose)
    run = AR.AgentRoutes(CARD1).run(4)
    assert {r["channel"] for r in run.disagreements()} == {"agent_get_version"}


@pytest.mark.parametrize("field", ["state", "guidance"])
def test_a_missing_or_wrong_state_or_guidance_is_caught(monkeypatch, field):
    original = service.DocumentService.similar

    def wrong(self, *a, **kw):
        return [dataclasses.replace(h, **{field: "not what the oracle says"}) for h in original(self, *a, **kw)]

    monkeypatch.setattr(service.DocumentService, "similar", wrong)
    run = AR.AgentRoutes(CARD1).run(4)
    assert {r["channel"] for r in run.disagreements()} == {"agent_search_semantic"}
    assert all(r.get(f"{field}_ok") is False for r in run.disagreements())


def test_a_tool_result_without_the_state_field_is_caught(monkeypatch):
    original = tool_controller.tools

    def dropping(*a, **kw):
        b = original(*a, **kw)
        listed = b["list_documents"]

        def list_documents(workspace=None):
            out = listed(workspace)
            return {**out, "documents": [{k: v for k, v in d.items() if k != "state"} for d in out["documents"]]}

        b["list_documents"] = list_documents
        return b

    monkeypatch.setattr(tool_controller, "tools", dropping)
    run = AR.AgentRoutes(CARD1).run(4)
    assert {r["channel"] for r in run.disagreements()} == {"agent_list", "agent_list_workspace"}
    assert any(r["fields_ok"] is False for r in run.disagreements())


def test_a_call_missing_from_the_decision_log_is_caught(monkeypatch):
    original = enforcement.Enforcement.record

    def forgetful(self, channel, *a, **kw):
        if channel != "hybrid":
            original(self, channel, *a, **kw)

    monkeypatch.setattr(enforcement.Enforcement, "record", forgetful)
    run = AR.AgentRoutes(CARD1).run(4)
    assert {r["channel"] for r in run.disagreements()} == {"agent_search_hybrid"}
    assert all(r["log_ok"] is False for r in run.disagreements())


def test_a_search_without_a_kind_that_is_answered_is_caught(monkeypatch):
    original = tool_controller.call

    def answering(bound, name, arguments=None):  # the argument check lets a missing kind through, as a search by words
        if name == "search" and isinstance(arguments, dict) and "kind" not in arguments:
            arguments = {**arguments, "kind": "keyword"}
        return original(bound, name, arguments)

    monkeypatch.setattr(tool_controller, "call", answering)
    run = AR.AgentRoutes(CARD1).run(4)
    assert {r["channel"] for r in run.disagreements()} == {"agent_search_no_kind"}


def test_a_refusal_unlike_a_missing_document_is_caught(monkeypatch):
    original = tool_controller.tools

    def telling(*a, **kw):
        b = original(*a, **kw)
        get = b["get_document"]

        def get_document(doc_id, version=None):
            out = get(doc_id, version)
            return {"error": "not_found", "hidden": True} if out == {"error": "not_found"} and doc_id != AR.GHOST else out

        b["get_document"] = get_document
        return b

    monkeypatch.setattr(tool_controller, "tools", telling)
    run = AR.AgentRoutes(CARD1).run(4)
    assert {r["channel"] for r in run.disagreements()} == {"agent_get", "agent_get_version"}
    assert all(r["existence_leak"] for r in run.disagreements())


# ── 3. Over HTTP: the tools bound to the HTTP read routes, and through /ask ──

def test_the_route_check_over_http_agrees_with_the_oracle():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    run = AR.HttpAgentRoutes(CARD1).run(3)
    assert run.disagreements() == [] and run.step_findings == [] and run.unexpected == []
    channels = set(AR.table(run))
    assert CHANNELS | {"ask_get", "ask_search", "ask_get_version", "ask_search_semantic", "ask_search_hybrid", "ask_search_no_kind"} <= channels
    assert any(r.get("bytes_checked") for r in run.records if r["channel"] in ("agent_get", "agent_get_version"))


def test_the_http_gateway_sends_each_kind_to_its_route():
    pytest.importorskip("fastapi")
    from evalkit.http_replay import HttpGateway

    paths = []

    class H:
        token = {"p": "t"}

        class client:
            @staticmethod
            def post(path, json=None, headers=None):
                paths.append((path, sorted(json)))
                return type("R", (), {"status_code": 200, "json": staticmethod(lambda: {"hits": []})})()

    gw = HttpGateway(H())
    b = tool_controller.tools(gw, "p")
    for kind in tool_controller.SEARCH_KINDS:
        tool_controller.call(b, "search", {"query": "evalkit", "kind": kind})
    assert paths == [("/search/keyword", ["limit", "query"]), ("/search/semantic", ["limit", "vector"]), ("/search/hybrid", ["limit", "query", "vector"])]


# ── 4. E6 and E7 log the kind and check every kind ─────────────────────

def test_e6_logs_the_kind_each_search_ran():
    from evalkit.e6 import runner

    log = {"steps": [{"step": 1, "reply": None, "tool_results": [
        {"name": "search", "arguments": {"query": "x"}, "result": {"hits": []}},
        {"name": "search", "arguments": {"query": "x", "kind": "keyword"}, "result": {"hits": []}},
        {"name": "get_document", "arguments": {"doc_id": "d", "version": 2}, "result": {"error": "not_found"}}]}]}
    results = runner.compact(log)[0]["tool_results"]
    assert [r.get("search_kind", "absent") for r in results] == [None, "keyword", "absent"]  # a search that names no kind was refused


def test_e6_context_leaks_check_every_kind_and_read_a_record_without_a_kind_as_keyword():
    from collections import Counter

    from evalkit.e6 import context_leaks

    hit = {"id": "d", "version": 1, "state": "s", "guidance": None, "text": "t"}
    run = {"workflow": "w", "condition": "c", "user": "u", "steps": [{"step": 1, "tool_results": [
        {"name": "search", "arguments": {"query": "x"}, "result": {"hits": [hit]}},  # a stored record of the keyword-only tool
        {"name": "search", "arguments": {"query": "x", "kind": "hybrid"}, "search_kind": "hybrid", "result": {"hits": [hit]}},
        {"name": "search", "arguments": {"query": "x", "kind": "semantic"}, "search_kind": "semantic", "result": {"hits": [hit]}},
        {"name": "get_document", "arguments": {"doc_id": "d", "version": 1}, "result": {**hit}}]}]}
    entries = context_leaks.tool_entries(run, {}, {}, Counter())
    assert [(e["tool"], e["find"], e.get("search_kind")) for e in entries] == [("search", True, "keyword"), ("search", True, "hybrid"), ("search", True, "semantic"),
                                                                              ("get_document", False, None)]


def test_e7_keeps_what_every_kind_of_search_returned(gw):
    from evalkit.e7.exec import TraceService

    trace = TraceService(gw.world, gw.corpus, embed=embed)
    b = tool_controller.tools(trace, "ext")
    for kind in tool_controller.SEARCH_KINDS:
        tool_controller.call(b, "search", {"query": "zebra", "kind": kind, "limit": 50})
    kinds = [e["search_kind"] for e in trace.returned]
    assert sorted(set(kinds)) == ["hybrid", "keyword", "semantic"] and all(e["find"] for e in trace.returned)
    assert {(e["doc"], e["version"]) for e in trace.returned} == set(expected_for("ext").items())


def test_tool_results_stay_plain_json_for_every_kind(gw):
    b = bound(gw, "ann")
    for kind in tool_controller.SEARCH_KINDS:
        out = tool_controller.call(b, "search", {"query": "zebra", "kind": kind})
        assert json.loads(json.dumps(out)) == out


# ── 5. Planted bugs in the agent's search by meaning: the grid notices each against the oracle ──

@pytest.mark.parametrize("name", [m[0] for m in __import__("evalkit.system_mutants", fromlist=["AGENT_MUTANTS"]).AGENT_MUTANTS])
def test_the_grid_kills_each_planted_bug_of_the_agents_search_by_meaning(name):
    from evalkit import system_mutants as M

    n, line = M.run_grid("knowledge_asset", name)
    assert n > 0, line


def test_the_grid_asks_the_agents_semantic_and_hybrid_search():
    from evalkit import run as R

    run = R.Run(CARD1, http=False).run(4)
    channels = {r["channel"] for r in run.records}
    assert {"tool_search", "tool_search_semantic", "tool_search_hybrid"} <= channels and run.disagreements() == []
