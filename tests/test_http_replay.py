"""The request grid over HTTP, small: one workflow, a few paths, every channel. The full grid is `python -m evalkit.http_replay all --stored`."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from evalkit.http_replay import HttpRun, against_stored, per_channel  # noqa: E402
from evalkit.run import READ  # noqa: E402


@pytest.fixture(scope="module")
def run():
    return HttpRun("card1_policy_analysis_simple").run(4)


def test_every_channel_agrees_with_the_oracle(run):
    assert len(run.records) > 100 and run.disagreements() == [] and run.step_findings == [] and run.unexpected == []
    assert {*READ, "action", "ask_get", "ask_search", "ask_search_semantic", "ask_search_hybrid"} <= set(per_channel(run))


def test_a_refused_read_is_the_same_bytes_as_a_read_of_a_missing_document(run):
    checked = [r for r in run.records if r.get("bytes_checked")]
    assert checked and not any(r.get("existence_leak") for r in run.records)


def test_the_answers_equal_the_stored_grid(run):
    result = against_stored(run)
    if "stored" in result:  # the only key of a result with no stored grid to compare with
        pytest.skip("no stored grid in this checkout")
    assert result["different"] == 0 and result["compared"] > 100


def test_the_same_answers_over_a_real_connection():
    pytest.importorskip("uvicorn")
    over_socket = HttpRun("card1_policy_analysis_simple", socket=True).run(1)
    assert len(over_socket.records) > 20 and over_socket.http_calls > 20
    assert over_socket.disagreements() == [] and over_socket.step_findings == [] and over_socket.unexpected == []
    in_process = HttpRun("card1_policy_analysis_simple").run(1)
    key = lambda r: (r["path"], r["index"], r["person"], r["channel"], str(r["target"]))  # noqa: E731
    assert {key(r): (r["want"], r["got"]) for r in over_socket.records if not r["channel"].startswith("ask_")} == \
           {key(r): (r["want"], r["got"]) for r in in_process.records if not r["channel"].startswith("ask_")}


def test_a_creation_a_person_makes_for_themselves_is_expected_by_the_rule_with_them_as_owner(monkeypatch):
    """The creation attacks make the document for the creator (`for_self`): the creation rule is asked with the creator as owner. In card 2 a
    leader of another unit may create for an analyst of the unit (the spec's owner), but not for themselves: the analyst must come from the
    owner's unit. Planted: the rule asked with the spec's owner, as before, expects the creation and disagrees with the host."""
    from evalkit.http_replay import Harness

    run = HttpRun("card2_policy_analysis_individual")
    s, person = run.spec, "z_pos_leadership_other_unit"
    attrs = run.ps.paths[0].attrs
    assert run._oracle_create(person, attrs).allowed and not run._oracle_create(person, attrs, owner=person).allowed

    def attacks(r):
        r.h = Harness(s, r.model.machine, s.doc_id)
        r._create_attacks({"workflow": r.workflow, "path": "p", "index": 0, "state": "working_document", "class": "c", "person": person}, attrs)
        return [x for x in r.records if x["channel"] == "create_invites"]

    rows = attacks(run)
    assert rows and all(x["agree"] for x in rows)
    planted = HttpRun("card2_policy_analysis_individual")
    rule = planted._oracle_create
    monkeypatch.setattr(planted, "_oracle_create", lambda p, a, owner=None: rule(p, a))  # the owner is ignored
    assert any(not x["agree"] for x in attacks(planted))


def test_the_agent_sample_checks_guidance_state_and_existence(run):
    asks = [r for r in run.records if r["channel"] in ("ask_get", "ask_search")]
    assert any(r.get("guidance_ok") is not None for r in asks) and any(r.get("state_ok") is not None for r in asks)
    refused = [r for r in asks if r["channel"] == "ask_get" and not r["want"]]
    assert refused and all(r.get("existence_checked") and not r.get("existence_leak") for r in refused)
    assert all(r.get("state_ok") is not False and r.get("guidance_ok") is not False for r in run.records)


def test_it_sees_a_wrong_state_on_the_routes(monkeypatch):
    from docflow import interface_host

    real_open, real_list, real_hit = interface_host.Host.open, interface_host.Host.list_documents, interface_host._hit
    monkeypatch.setattr(interface_host.Host, "open", lambda self, *a, **kw: {**real_open(self, *a, **kw), "state": "a state it is not in"})
    monkeypatch.setattr(interface_host.Host, "list_documents", lambda self, *a, **kw: {"documents": [{**d, "state": "a state it is not in"} for d in real_list(self, *a, **kw)["documents"]]})
    monkeypatch.setattr(interface_host, "_hit", lambda h: {**real_hit(h), "state": "a state it is not in"})
    bad = HttpRun("card1_policy_analysis_simple").run(1)
    wrong = {r["channel"] for r in bad.records if r.get("state_ok") is False}
    assert wrong == {"list", "get", "get_version", "keyword", "semantic", "hybrid", "tool_list", "tool_get", "tool_get_version", "tool_search",
                     "tool_search_semantic", "tool_search_hybrid"}  # /ask reads the service, not the routes
    assert per_channel(bad)["get"]["state_wrong"] > 0 and bad.disagreements()


def test_it_sees_an_agent_answer_that_reveals_a_refused_document(monkeypatch):
    from types import SimpleNamespace

    from docflow import interface_api
    from docflow.agent_harness import tool_controller

    real = tool_controller.tools

    def tools(svc, user, **kw):
        t = real(svc, user, **kw)
        get = t["get_document"]
        return {**t, "get_document": lambda doc_id, version=None: (lambda out: {"error": "forbidden"} if "error" in out and doc_id in svc.world.documents else out)(get(doc_id, version))}

    monkeypatch.setattr(interface_api, "tool_controller", SimpleNamespace(**{**vars(tool_controller), "tools": tools}))
    bad = HttpRun("card1_policy_analysis_simple").run(2)
    leaks = [r for r in bad.records if r.get("existence_leak")]
    assert leaks and {r["channel"] for r in leaks} == {"ask_get"} and all(r in bad.disagreements() for r in leaks)
