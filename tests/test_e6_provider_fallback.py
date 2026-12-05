"""A pinned provider with one fallback provider: Relace is tried again in place before the fallback is asked; the analysis reports (and does not refuse) a condition served by two providers, and lists the pairs whose members came
from different providers; a fallback share above 5% of a model's condition stops the run at the stage gate."""

import json

import pytest

from docflow import model_client as mc
from evalkit.e6 import client as C
from evalkit.e6 import guidance_analysis as A
from evalkit.e6 import runcheck as rc
from test_e6_client_retry import Reply

PRIMARY = {"order": ["Relace"], "allow_fallbacks": False}
FALLBACK = {"order": ["OpenInference"], "allow_fallbacks": False}
OWN_400 = '{"error":{"message":"Invalid parameter: max_tokens","code":400}}'


class Http:
    """Answers each call with the next reply of the script and keeps the routing object of every request."""

    def __init__(self, replies):
        self.replies, self.routes = list(replies), []

    def post(self, url, json=None, headers=None):
        self.routes.append(json.get("provider"))
        return self.replies.pop(0)


class Served(Reply):
    def __init__(self, provider):
        super().__init__(200)
        self.provider = provider

    def json(self):
        return {**super().json(), "provider": self.provider}


def transport(tmp_path, replies, fallback=FALLBACK, attempts=3):
    t = C.HttpTransport("secret-key", C.CallLog(tmp_path / "calls.jsonl"), provider=PRIMARY, attempts=attempts, fallback=fallback)
    t.http = Http(replies)
    return t


@pytest.fixture
def sleeps(monkeypatch):
    waited = []
    monkeypatch.setattr(C.time, "sleep", lambda s: waited.append(s))
    return waited


# (a) retry the primary in place, then the fallback

def test_the_primary_is_tried_three_times_with_a_wait_before_the_fallback_is_asked(tmp_path, sleeps):
    t = transport(tmp_path, [Reply(503)] * 3 + [Served("OpenInference")])
    out = t.post("/chat/completions", {})
    assert out["provider"] == "OpenInference"
    assert t.http.routes == [PRIMARY] * 3 + [FALLBACK] and C.CTX.last_meta["fallback"] is True and C.CTX.last_meta["attempts"] == 4
    assert len(sleeps) == 2                                                    # a wait between the primary's tries, none before the switch


def test_a_primary_that_answers_on_its_second_try_never_reaches_the_fallback(tmp_path, sleeps):
    t = transport(tmp_path, [Reply(503), Served("Relace")])
    assert t.post("/chat/completions", {})["provider"] == "Relace"
    assert t.http.routes == [PRIMARY, PRIMARY] and C.CTX.last_meta["fallback"] is False


def test_both_providers_failing_ends_in_an_error_after_three_tries_each(tmp_path, sleeps):
    t = transport(tmp_path, [Reply(503)] * 6)
    with pytest.raises(mc.ModelClientError):
        t.post("/chat/completions", {})
    assert t.http.routes == [PRIMARY] * 3 + [FALLBACK] * 3 and C.CTX.last_meta["fallback"] is True


def test_a_no_endpoint_failure_of_the_primary_goes_to_the_fallback_but_a_fault_of_the_request_does_not(tmp_path, sleeps):
    t = transport(tmp_path, [Reply(404, '{"error":{"message":"No endpoints found"}}'), Served("OpenInference")])
    assert t.post("/chat/completions", {})["provider"] == "OpenInference" and t.http.routes == [PRIMARY, FALLBACK]
    t = transport(tmp_path, [Reply(400, OWN_400), Served("OpenInference")])
    with pytest.raises(mc.HttpError):
        t.post("/chat/completions", {})
    assert t.http.routes == [PRIMARY]


def test_without_a_fallback_the_transport_behaves_as_before_and_names_no_other_provider(tmp_path, sleeps):
    t = transport(tmp_path, [Reply(503)] * 3, fallback=None)
    with pytest.raises(mc.ModelClientError):
        t.post("/chat/completions", {})
    assert t.http.routes == [PRIMARY] * 3


def test_the_provider_that_served_a_call_is_recorded_in_its_call_row_and_the_run(tmp_path, sleeps):
    import threading
    from evalkit.e6 import runner as R
    assert R.pinned("OpenInference") == FALLBACK                               # the fallback is as closed as the primary: one named provider, no other
    t = transport(tmp_path, [Reply(503)] * 3 + [Served("OpenInference")])
    client = C.NoCacheClient(mc.Settings(model="z-ai/glm-5.3-flash"), t, t.calllog)
    C.CTX.providers = []
    client.chat([{"role": "user", "content": "x"}])
    row = json.loads((tmp_path / "calls.jsonl").read_text().splitlines()[-1])
    assert row["provider"] == "OpenInference" and row["fallback"] is True and row["request"]["provider"] == FALLBACK and C.CTX.providers == ["OpenInference"]


def test_the_allowed_providers_of_a_model_are_its_pin_then_its_fallback_and_a_run_by_either_is_not_stopped():
    assert rc.allowed_providers({"provider": "Relace", "fallback_provider": "OpenInference"}) == ["Relace", "OpenInference"] and rc.allowed_providers({"provider": "Alibaba"}) == ["Alibaba"]
    stops = rc.Stops({"m": ["Relace", "OpenInference"]}, {}, 100.0)
    rec = lambda providers: {"key": "k", "model": "m", "stop_reason": "answered", "providers": providers, "cost": 0.001}
    assert stops.add(rec(["OpenInference"])) is None and stops.add(rec(["Relace", "OpenInference"])) is None
    stop = stops.add(rec(["Together"]))
    assert stop["cause"] == "provider" and "Relace or OpenInference" in stop["detail"]


# (b) the analysis reports a mixed condition and lists the pairs

def run(i, condition, providers, role="reader"):
    return {"key": f"q{i}|{condition}|{role}|m|0", "qid": f"q{i}", "role": role, "model": "m", "repeat": 0, "condition": condition, "providers": providers, "stop_reason": "answered"}


def calls_of(records):
    return [{"key": r["key"], "model": "m", "provider": p, "outcome": "ok"} for r in records for p in r["providers"]]


def sample():
    runs = [run(i, c, ["Relace"]) for i in range(4) for c in ("filtering", "filtering_guidance")]
    nostate = [run(i, "filtering_nostate", ["Relace"]) for i in range(4)]
    runs[0] = run(0, "filtering", ["OpenInference"])                            # pair q0: the guided run's control came from the fallback
    nostate[2] = run(2, "filtering_nostate", ["Relace", "OpenInference"])      # pair q2: one run was served by both
    return runs, nostate


def test_a_condition_served_by_two_providers_is_reported_with_shares_and_the_mixed_pairs_and_does_not_fail():
    runs, nostate = sample()
    out = A.check_providers(runs, nostate, calls_of([*runs, *nostate]))
    assert out["filtering / m"] == {"OpenInference": 1, "Relace": 3} and out["shares"]["filtering / m"] == {"OpenInference": 0.25, "Relace": 0.75}
    assert [m["pair"] for m in out["mixed_pairs"]] == ["q0|reader|m|0", "q2|reader|m|0"]
    assert out["mixed_pairs"][0]["providers"] == {"filtering": ["OpenInference"], "filtering_guidance": ["Relace"], "filtering_nostate": ["Relace"]}


def test_a_provider_outside_the_configured_two_still_fails_and_so_does_a_call_without_a_provider():
    runs, nostate = sample()
    allowed = {"m": ["Relace", "OpenInference"]}
    assert A.check_providers(runs, nostate, calls_of([*runs, *nostate]), allowed)["failed_calls"] == 0
    runs[1] = run(1, "filtering_guidance", ["Together"])
    with pytest.raises(ValueError, match=r"filtering_guidance / m: served by \['Together'\], outside"):
        A.check_providers(runs, nostate, calls_of([*runs, *nostate]), allowed)
    runs, nostate = sample()
    with pytest.raises(ValueError, match="name no provider"):
        A.check_providers(runs, nostate, calls_of([*runs, *nostate]) + [{"key": runs[2]["key"], "model": "m", "provider": None, "outcome": "ok"}], allowed)




# (d) the stage gate stops on a fallback share above 5%


