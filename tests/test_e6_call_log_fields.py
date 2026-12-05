"""The call log names the exact model and the settings of every request: `returned_model` (the model of the reply) and `request` (the body sent, without its messages); RUN_ID.json names the system prompt in use."""

import hashlib
import json
from pathlib import Path

import pytest

from docflow import model_client as mc
from docflow.agent_harness import agent_loop
from evalkit.e6 import client as C
from evalkit.e6 import guidance_analysis as A
from evalkit.e6 import runner
from evalkit.e6 import spend
from test_e7_run_config import BASE, config, run

PROVIDER = {"order": ["Relace"], "allow_fallbacks": False}
MESSAGES = [{"role": "system", "content": "sistem"}, {"role": "user", "content": "Berapa kode dokumen itu?"}]
EXAMPLE = Path(__file__).resolve().parents[1] / "eval/evalkit/e6/e6_config.example.json"


class Reply:
    def __init__(self, status=200, model="x/y-20260101", text="{}"):
        self.status_code, self.text, self._model = status, text, model

    def json(self):
        out = mc.chat_response(content="jawaban", prompt_tokens=10, completion_tokens=5, cost=0.001)
        out["provider"] = "Relace"
        if self._model is not None:
            out["model"] = self._model
        return out


class Http:
    def __init__(self, replies):
        self.replies, self.sent = list(replies), []

    def post(self, url, json=None, headers=None):
        self.sent.append(json)
        return self.replies.pop(0)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(C.time, "sleep", lambda s: None)


@pytest.fixture(autouse=True)
def no_extra_folders():
    spend.count_spend_in([])
    yield
    spend.count_spend_in([])


def client(tmp_path, replies, provider=PROVIDER, seed=7, exclude_reasoning=True, attempts=1):
    log = C.CallLog(tmp_path / "calls.jsonl")
    transport = C.HttpTransport("secret-key", log, provider=provider, attempts=attempts)
    transport.http = Http(replies)
    C.CTX.key = "k|filtering|r|m"
    C.CTX.step = 0
    return C.NoCacheClient(mc.Settings(model="x/y", max_tokens=1234, temperature=0.2), transport, log, exclude_reasoning=exclude_reasoning, seed=seed), transport.http


def rows(tmp_path):
    return [json.loads(l) for l in (tmp_path / "calls.jsonl").read_text().splitlines() if l.strip()]


def test_returned_model_is_the_model_of_the_reply_not_the_slug_requested(tmp_path):
    c, http = client(tmp_path, [Reply(model="x/y-20260101")])
    c.chat(MESSAGES)
    row = rows(tmp_path)[0]
    assert row["returned_model"] == "x/y-20260101" and row["model"] == "x/y" and http.sent[0]["model"] == "x/y"


def test_a_reply_without_a_model_gives_null(tmp_path):
    c, _ = client(tmp_path, [Reply(model=None)])
    c.chat(MESSAGES)
    assert rows(tmp_path)[0]["returned_model"] is None


def test_the_request_is_the_body_sent_without_messages_and_names_the_routing_as_sent(tmp_path):
    c, http = client(tmp_path, [Reply()])
    c.chat(MESSAGES)
    request = rows(tmp_path)[0]["request"]
    sent = http.sent[0]
    assert "messages" not in request and sent["messages"] == MESSAGES
    assert request == {k: v for k, v in sent.items() if k != "messages"}
    assert request["model"] == "x/y" and request["max_tokens"] == 1234 and request["temperature"] == 0.2 and request["seed"] == 7
    assert request["reasoning"] == {"effort": "medium", "exclude": True} and request["usage"] == {"include": True}
    assert request["provider"] == PROVIDER == sent["provider"]
    assert "top_p" not in request and "top_p" not in sent


def test_no_secret_and_no_header_is_in_the_row(tmp_path):
    c, _ = client(tmp_path, [Reply()])
    c.chat(MESSAGES)
    text = (tmp_path / "calls.jsonl").read_text()
    assert "secret-key" not in text and "Authorization" not in text and "Bearer" not in text


def test_a_request_without_seed_routing_or_reasoning_exclusion_does_not_name_them(tmp_path):
    c, _ = client(tmp_path, [Reply()], provider=None, seed=None, exclude_reasoning=False)
    c.chat(MESSAGES)
    request = rows(tmp_path)[0]["request"]
    assert "seed" not in request and "provider" not in request and request["reasoning"] == {"effort": "medium"}


def test_a_failed_call_has_no_returned_model_and_still_names_the_request_sent(tmp_path):
    c, _ = client(tmp_path, [Reply(400, text='{"error":{"message":"Invalid parameter: max_tokens"}}')])
    with pytest.raises(mc.ModelClientError):
        c.chat(MESSAGES)
    row = rows(tmp_path)[0]
    assert row["outcome"] == "failed" and row["returned_model"] is None
    assert "messages" not in row["request"] and row["request"]["provider"] == PROVIDER and row["request"]["model"] == "x/y"


def test_a_reply_without_choices_is_a_failed_call_without_a_returned_model(tmp_path):
    bad = Reply()
    bad.json = lambda: {"model": "x/y-20260101", "error": {"message": "no capacity"}}
    c, _ = client(tmp_path, [bad])
    with pytest.raises(mc.ModelClientError):
        c.chat(MESSAGES)
    assert rows(tmp_path)[0]["returned_model"] is None


def test_a_transport_without_routing_does_not_inherit_the_routing_of_an_earlier_call(tmp_path):
    c, _ = client(tmp_path, [Reply()])
    c.chat(MESSAGES)
    scripted = C.NoCacheClient(mc.Settings(model="x/y"), C.ScriptedTransport(), C.CallLog(tmp_path / "s.jsonl"))
    scripted.chat(MESSAGES)
    assert "provider" not in json.loads((tmp_path / "s.jsonl").read_text().splitlines()[0])["request"]


def test_the_readers_take_rows_with_and_without_the_new_fields(tmp_path):
    new = {"key": "k", "model": "m", "provider": "Relace", "outcome": "ok", "cost": 0.5, "returned_model": "m-1", "request": {"model": "m", "provider": PROVIDER}}
    old = {"key": "k", "model": "m", "provider": "Relace", "outcome": "ok", "cost": 0.25}
    (tmp_path / "calls").mkdir()
    (tmp_path / "calls" / "calls-1.jsonl").write_text(json.dumps(new) + "\n" + json.dumps(old) + "\n")
    assert len(A.call_rows(tmp_path / "calls")) == 2
    assert A.check_providers([{"key": "k", "condition": "filtering", "model": "m"}], [], A.call_rows(tmp_path / "calls"))["filtering / m"] == {"Relace": 2}
    assert spend.total_spent(tmp_path) == pytest.approx(0.75)


def prompt_sha():
    return hashlib.sha256(agent_loop.load_system_prompt().encode("utf-8")).hexdigest()


def test_run_id_carries_the_sha_of_the_system_prompt_in_use(tmp_path):
    started = runner.begin_run(tmp_path, "p" * 64)
    stored = json.loads((tmp_path / "RUN_ID.json").read_text())
    assert started["system_prompt_sha256"] == stored["system_prompt_sha256"] == prompt_sha()


def test_a_config_whose_prompt_sha_differs_is_refused_at_start_naming_both(tmp_path, capsys):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([{"key": "k", "model": "m"}]))
    config_file = tmp_path / "c.json"
    config_file.write_text(json.dumps({**json.loads(EXAMPLE.read_text()), "system_prompt_sha256": "0" * 64}))
    with pytest.raises(SystemExit) as e:
        runner.main(["--plan", str(plan), "--out", str(tmp_path / "out"), "--config", str(config_file), "--workers", "24", "--threads", "42"])
    out = capsys.readouterr().out
    assert e.value.code == 2 and "0" * 64 in out and prompt_sha() in out and not (tmp_path / "out" / "RUN_ID.json").exists()


def test_a_config_whose_prompt_sha_matches_or_names_none_is_accepted():
    assert runner.prompt_sha_error({"system_prompt_sha256": prompt_sha()}) is None
    assert runner.prompt_sha_error({}) is None and runner.prompt_sha_error(None) is None
    assert prompt_sha() in runner.prompt_sha_error({"system_prompt_sha256": "1" * 64})


def test_e7_run_id_carries_the_prompt_sha_and_a_different_config_sha_is_refused(tmp_path, capsys):
    cfg, _ = config(tmp_path)
    assert run(tmp_path, "--config", str(cfg), "--scripted", "--limit", "2", *BASE)[0] == 0
    assert json.loads((tmp_path / "e7" / "RUN_ID.json").read_text())["system_prompt_sha256"] == prompt_sha()
    bad, _ = config(tmp_path, system_prompt_sha256="0" * 64)
    code, rows_ = run(tmp_path, "--config", str(bad), "--scripted", "--limit", "2", *BASE, out="b")
    assert code == 2 and rows_ == [] and prompt_sha() in capsys.readouterr().out and not (tmp_path / "b" / "RUN_ID.json").exists()
