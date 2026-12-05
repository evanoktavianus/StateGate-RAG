"""The HTTP transport tries a provider's transient 400 again, within its attempt cap, and gives up on a 400 that is the request's own fault."""

import pytest

from docflow import model_client as mc
from evalkit.e6 import client as C

PROVIDER_400 = '{"error":{"message":"Provider returned error","code":400,"metadata":{"raw":"Duplicate request ID detected"}}}'
OWN_400 = '{"error":{"message":"Invalid parameter: max_tokens","code":400}}'


class Reply:
    def __init__(self, status, text="{}"):
        self.status_code, self.text = status, text

    def json(self):
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}}], "provider": "Relace", "usage": {}}


class Http:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def post(self, *a, **k):
        self.calls += 1
        return self.replies.pop(0)


def transport(tmp_path, replies, attempts=3):
    t = C.HttpTransport("secret-key", C.CallLog(tmp_path / "calls.jsonl"), attempts=attempts)
    t.http = Http(replies)
    return t


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(C.time, "sleep", lambda s: None)


def test_a_transient_provider_400_is_tried_again_and_the_answer_names_its_provider(tmp_path):
    t = transport(tmp_path, [Reply(400, PROVIDER_400), Reply(400, PROVIDER_400), Reply(200)])
    assert t.post("/chat/completions", {})["provider"] == "Relace" and t.http.calls == 3 and C.CTX.last_meta["attempts"] == 3


def test_the_attempt_cap_ends_in_an_error_and_a_400_of_the_request_is_not_repeated(tmp_path):
    t = transport(tmp_path, [Reply(400, PROVIDER_400)] * 3)
    with pytest.raises(mc.ModelClientError):
        t.post("/chat/completions", {})
    assert t.http.calls == 3
    t = transport(tmp_path, [Reply(400, OWN_400), Reply(200)])
    with pytest.raises(mc.HttpError):
        t.post("/chat/completions", {})
    assert t.http.calls == 1


CONTEXT_400 = '{"error":{"message":"Provider returned error","code":400,"metadata":{"raw":"This model\'s maximum context length is 32768 tokens, however you requested 40000"}}}'
MAX_TOKENS_400 = '{"error":{"message":"Provider returned error","metadata":{"raw":"max_tokens must be at most 8192"}}}'
INVALID_400 = '{"error":{"message":"Provider returned error","metadata":{"raw":"Invalid request: messages must not be empty"}}}'


@pytest.mark.parametrize("body", [CONTEXT_400, MAX_TOKENS_400, INVALID_400, CONTEXT_400.replace("Provider returned error", "Provider returned error").replace("maximum context length", "context_length_exceeded")])
def test_a_provider_400_that_names_our_own_fault_is_not_repeated(tmp_path, body):
    assert not C.retriable(400, body)
    t = transport(tmp_path, [Reply(400, body), Reply(200)])
    with pytest.raises(mc.HttpError):
        t.post("/chat/completions", {})
    assert t.http.calls == 1


def test_the_transient_duplicate_400_is_still_tried_again():
    assert C.retriable(400, PROVIDER_400)


def test_which_statuses_are_tried_again():
    assert C.retriable(503, "") and C.retriable(429, "") and C.retriable(400, PROVIDER_400)
    assert not C.retriable(400, OWN_400) and not C.retriable(401, "") and not C.retriable(404, "")


def refusal_transport(tmp_path, replies):
    t = C.HttpTransport("secret-key", C.CallLog(tmp_path / "calls.jsonl"), attempts=3, refusal_attempts=6)
    t.http = Http(replies)
    return t


def test_a_refusal_is_tried_up_to_six_times_and_any_other_failure_up_to_three(tmp_path):
    t = refusal_transport(tmp_path, [Reply(429)] * 5 + [Reply(200)])
    assert t.post("/chat/completions", {})["provider"] == "Relace" and t.http.calls == 6 and C.CTX.last_meta["refused_attempts"] == 5
    t = refusal_transport(tmp_path, [Reply(429)] * 6)
    with pytest.raises(mc.ModelClientError):
        t.post("/chat/completions", {})
    assert t.http.calls == 6
    t = refusal_transport(tmp_path, [Reply(503)] * 3 + [Reply(200)])
    with pytest.raises(mc.ModelClientError):
        t.post("/chat/completions", {})
    assert t.http.calls == 3
    t = refusal_transport(tmp_path, [Reply(429), Reply(402), Reply(503), Reply(429), Reply(503), Reply(200)])      # a mix: two other failures and three refusals are within both caps
    assert t.post("/chat/completions", {})["provider"] == "Relace" and t.http.calls == 6
