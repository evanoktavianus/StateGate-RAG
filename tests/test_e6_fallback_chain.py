"""A pinned provider with an ordered list of fallback providers: each provider is tried with fresh caps, in the order given; an endpoint tag (`wafer/us`) is allowed under
the provider name the reply gives; the judge, the runner and the gate use the whole list; the release step reports the share of each provider per model and arm."""

import json

import pytest

from docflow import model_client as mc
from evalkit.e6 import client as C
from evalkit.e6 import guidance as G
from evalkit.e6 import release as REL
from evalkit.e6 import runcheck as rc
from test_e6_client_retry import Reply
from test_e6_provider_fallback import OWN_400, PRIMARY, Http, Served

FB1 = {"order": ["Pareto Inference"], "allow_fallbacks": False}
FB2 = {"order": ["wafer/us"], "allow_fallbacks": False}
NO_ENDPOINT = '{"error":{"message":"No endpoints found for z-ai/glm-5.3-flash."}}'


def transport(tmp_path, replies, fallback=(FB1, FB2), attempts=3):
    t = C.HttpTransport("secret-key", C.CallLog(tmp_path / "calls.jsonl"), provider=PRIMARY, attempts=attempts, fallback=list(fallback))
    t.http = Http(replies)
    return t


@pytest.fixture
def sleeps(monkeypatch):
    waited = []
    monkeypatch.setattr(C.time, "sleep", lambda s: waited.append(s))
    return waited


def test_each_fallback_is_asked_in_order_with_fresh_tries(tmp_path, sleeps):
    t = transport(tmp_path, [Reply(503)] * 3 + [Reply(503)] * 3 + [Served("Wafer")])
    assert t.post("/chat/completions", {})["provider"] == "Wafer"
    assert t.http.routes == [PRIMARY] * 3 + [FB1] * 3 + [FB2]
    assert C.CTX.last_meta["route"] == 2 and C.CTX.last_meta["fallback"] is True and C.CTX.last_meta["attempts"] == 7
    assert len(sleeps) == 4                                                    # waits between the tries of one provider, none before a switch


def test_a_no_endpoint_reply_moves_to_the_next_provider_at_once(tmp_path, sleeps):
    t = transport(tmp_path, [Reply(404, NO_ENDPOINT), Reply(404, NO_ENDPOINT), Served("Wafer")])
    assert t.post("/chat/completions", {})["provider"] == "Wafer" and t.http.routes == [PRIMARY, FB1, FB2]


def test_the_first_fallback_that_answers_ends_the_call(tmp_path, sleeps):
    t = transport(tmp_path, [Reply(503)] * 3 + [Served("Pareto Inference")])
    assert t.post("/chat/completions", {})["provider"] == "Pareto Inference" and t.http.routes == [PRIMARY] * 3 + [FB1] and C.CTX.last_meta["route"] == 1


def test_every_provider_failing_ends_in_an_error_after_the_last_one(tmp_path, sleeps):
    t = transport(tmp_path, [Reply(503)] * 9)
    with pytest.raises(mc.ModelClientError):
        t.post("/chat/completions", {})
    assert t.http.routes == [PRIMARY] * 3 + [FB1] * 3 + [FB2] * 3 and C.CTX.last_meta["route"] == 2


def test_a_fault_of_the_request_goes_to_no_fallback(tmp_path, sleeps):
    t = transport(tmp_path, [Reply(400, OWN_400), Served("Pareto Inference")])
    with pytest.raises(mc.HttpError):
        t.post("/chat/completions", {})
    assert t.http.routes == [PRIMARY]


def test_a_single_routing_object_is_still_one_fallback(tmp_path, sleeps):
    t = C.HttpTransport("k", C.CallLog(tmp_path / "c.jsonl"), provider=PRIMARY, attempts=3, fallback=FB1)
    assert t.fallbacks == [FB1] and t.fallback == FB1
    assert C.HttpTransport("k", C.CallLog(tmp_path / "d.jsonl"), provider=PRIMARY).fallbacks == []


def test_the_call_row_records_the_route_and_the_quantization_the_reply_names(tmp_path, sleeps):
    class Quant(Served):
        def json(self):
            return {**super().json(), "provider_metadata": {"quantization": "nvfp4"}}
    t = transport(tmp_path, [Reply(404, NO_ENDPOINT), Quant("Pareto Inference")])
    client = C.NoCacheClient(mc.Settings(model="z-ai/glm-5.3-flash"), t, t.calllog)
    C.CTX.providers = []
    client.chat([{"role": "user", "content": "x"}])
    row = json.loads((tmp_path / "calls.jsonl").read_text().splitlines()[-1])
    assert row["provider"] == "Pareto Inference" and row["route"] == 1 and row["quantization"] == "nvfp4" and row["request"]["provider"] == FB1
    t = transport(tmp_path, [Served("Relace")])
    C.NoCacheClient(mc.Settings(model="z-ai/glm-5.3-flash"), t, t.calllog).chat([{"role": "user", "content": "x"}])
    row = json.loads((tmp_path / "calls.jsonl").read_text().splitlines()[-1])
    assert row["route"] == 0 and row["quantization"] is None                 # a reply that names no quantization records null


def test_fallback_names_problems_and_allowed_providers():
    spec = {"provider": "Relace", "fallback_provider": ["Pareto Inference", "wafer/us"]}
    assert rc.fallback_names(spec) == ["Pareto Inference", "wafer/us"] and rc.fallback_names({"provider": "Relace", "fallback_provider": "X"}) == ["X"] and rc.fallback_names({"provider": "A"}) == []
    assert rc.allowed_providers(spec) == ["Relace", "Pareto Inference", "wafer/us", "wafer"]
    assert rc.fallback_problem(spec) is None and rc.fallback_problem({"provider": "A"}) is None
    assert "different from the provider" in rc.fallback_problem({"provider": "Relace", "fallback_provider": ["X", "relace"]})
    assert "twice" in rc.fallback_problem({"provider": "Relace", "fallback_provider": ["X", "x"]})
    for bad in ([], [""], "", [3], {"a": 1}):
        assert "a name or a non-empty list" in rc.fallback_problem({"provider": "Relace", "fallback_provider": bad})


def test_a_run_served_by_the_tagged_endpoint_is_not_stopped_but_another_provider_is():
    stops = rc.Stops({"m": rc.allowed_providers({"provider": "Relace", "fallback_provider": ["Pareto Inference", "wafer/us"]})}, {}, 100.0)
    rec = lambda providers: {"key": "k", "model": "m", "stop_reason": "answered", "providers": providers, "cost": 0.001}
    assert stops.add(rec(["Wafer"])) is None and stops.add(rec(["Relace", "Pareto Inference", "Wafer"])) is None
    assert stops.add(rec(["Together"]))["cause"] == "provider"


def test_the_judge_client_asks_every_fallback_in_order(tmp_path):
    cfg = {"attempts": 3, "refusal_attempts": 6, "judges": {"glm": {"model": "z-ai/glm-5.3-flash", "provider": "Relace", "fallback_provider": ["Pareto Inference", "wafer/us"],
                                                                     "max_tokens": 1500, "reasoning_effort": "medium", "temperature": 0, "estimate_usd_per_call": 0.0001}}}
    c = G.make_judge_client(cfg, "glm", tmp_path, "k", workers=2)
    assert c.transport.provider == PRIMARY and c.transport.fallbacks == [FB1, FB2]
    assert c.pin == ["Relace", "Pareto Inference", "wafer/us", "wafer"]


def test_the_runner_builds_one_transport_with_every_fallback(tmp_path, monkeypatch):
    from evalkit.e6 import runner as R
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    config = {"models": {"z-ai/glm-5.3-flash": {"provider": "Relace", "fallback_provider": ["Pareto Inference", "wafer/us"], "max_tokens": 4000, "temperature": 0, "seed": 1}}}
    clients = R.build_clients({"config": config, "scripted": False, "attempts": 3, "refusal_attempts": 6, "pool": 2}, ["z-ai/glm-5.3-flash"], C.CallLog(tmp_path / "calls.jsonl"))
    t = clients["z-ai/glm-5.3-flash"].transport
    assert t.provider == PRIMARY and t.fallbacks == [FB1, FB2]


def test_the_release_reports_the_share_of_each_provider_per_model_and_arm(tmp_path):
    e6 = [{"model": "g", "condition": "filtering", "provider_calls": {"Relace": 8, "Pareto Inference": 2}},
          {"model": "g", "condition": "filtering_nostate", "provider_calls": {"Relace": 3}},
          {"model": "d", "condition": "filtering", "provider_calls": {"Sail Research": 4}}]
    e7 = [{"model": "g", "condition": "filtering", "provider_calls": {"Wafer": 1, "Relace": 3}}]
    judges = [{"model": "g", "provider": "Relace", "_judge": "glm"}, {"model": "g", "provider": "Wafer", "_judge": "glm"}, {"model": "g", "provider": None, "_judge": "glm"}]
    quant = [{"model": "g", "provider": "Relace", "quantization": None}, {"model": "g", "provider": "Pareto Inference", "quantization": "nvfp4"}]
    out = REL.provider_shares([("E6", e6), ("E7 e7_glm_r1", e7)], judges, quant)
    assert out["g / E6 filtering"]["calls"] == 10 and out["g / E6 filtering"]["by_provider"]["Relace"]["share"] == 0.8
    assert out["g / E6 filtering"]["by_provider"]["Pareto Inference"] == {"calls": 2, "share": 0.2, "quantization": {"nvfp4": 1}}
    assert out["g / E6 filtering_nostate"]["by_provider"]["Relace"]["calls"] == 3 and out["d / E6 filtering"]["by_provider"]["Sail Research"]["share"] == 1.0
    assert out["g / E7 e7_glm_r1 filtering"]["by_provider"]["Wafer"]["share"] == 0.25
    assert out["g / judge glm"]["calls"] == 2                                  # a failed judge call (no provider) is not counted
    lines = REL.providers_markdown(out)
    assert lines[0].startswith("| model / arm | provider |") and any("| g / judge glm | Wafer | 1 | 0.5000 | no call log |" == l for l in lines)


def test_the_example_configs_name_the_fallback_lists_of_the_glm_model_and_judge():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "eval" / "evalkit"
    e6 = json.loads((root / "e6" / "e6_config.example.json").read_text())
    e7 = json.loads((root / "e7" / "e7_config.example.json").read_text())
    want = ["Pareto Inference", "wafer/us"]
    assert e6["models"]["z-ai/glm-5.3-flash"]["fallback_provider"] == want and e6["judges"]["glm"]["fallback_provider"] == ["Pareto Inference"]   # the judge: Pareto Inference only
    assert e7["models"]["z-ai/glm-5.3-flash"]["fallback_provider"] == want
    assert "fallback_provider" not in e6["models"]["deepseek/deepseek-v4.1-flash-1017"]
    for spec in (e6["models"]["z-ai/glm-5.3-flash"], e6["judges"]["glm"], e7["models"]["z-ai/glm-5.3-flash"]):
        assert rc.fallback_problem(spec) is None


def test_the_release_flags_an_arm_whose_fallback_share_is_above_ten_per_cent():
    e6 = [{"model": "g", "condition": "filtering", "provider_calls": {"Relace": 89, "Pareto Inference": 11}},
          {"model": "g", "condition": "no_access_control", "provider_calls": {"Relace": 90, "Wafer": 10}},
          {"model": "d", "condition": "filtering", "provider_calls": {"Sail Research": 4}}]
    judges = [{"model": "g", "provider": "Pareto Inference", "_judge": "glm"}, {"model": "g", "provider": "Relace", "_judge": "glm"}]
    pins = {"models": {"g": "Relace", "d": "Sail Research"}, "judges": {"glm": "Relace"}}
    out = REL.provider_shares([("E6", e6)], judges, [], pins)
    assert out["g / E6 filtering"]["fallback_share"] == 0.11 and out["g / E6 filtering"]["large_fallback"] is True and out["g / E6 filtering"]["pinned"] == "Relace"
    assert out["g / E6 no_access_control"]["fallback_share"] == 0.1 and out["g / E6 no_access_control"]["large_fallback"] is False      # 10% is not above 10%
    assert out["d / E6 filtering"]["fallback_share"] == 0.0 and out["g / judge glm"]["fallback_share"] == 0.5 and out["g / judge glm"]["large_fallback"] is True
    md = REL.providers_markdown(out)
    assert md[-1].startswith("Arms whose fallback share is above 10% of their calls: g / E6 filtering: 0.1100 of 100 calls served by a provider other than Relace; g / judge glm")
    none = REL.provider_shares([("E6", e6)], judges, [])
    assert none["g / E6 filtering"]["fallback_share"] is None and REL.providers_markdown(none)[-1] == "Fallback share: not computed (no configuration given)."
