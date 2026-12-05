"""The resumable judging (`guidance.judge_resumable`). Scripted model client only: no model call, no network."""

import json

import pytest

from docflow import model_client as mc
from evalkit.e6 import guidance as G


# judging

REPEALED = "This regulation has been repealed. Do not present as current."


def rows(n=5, answer="Menurut reg-1 berlaku"):
    """Answer rows as `guidance_inputs build` writes them: one document with guidance, its passage, the question."""
    held = {"qid": "q1", "key": "k|filtering_guidance", "question": {"doc": "reg-1", "kind": "content", "answer": "a", "evidence_passage": None, "by_version": None},
            "items": [{"doc": "reg-1", "version": 1, "state": "repealed", "guidance": REPEALED, "kind": "repealed", "passages": [], "question_doc": True}]}
    return [{**held, "pair": f"p{i}", "condition": "filtering_guidance", "answer": f"{answer} {i}"} for i in range(n)]


OK = json.dumps({"items": [{"doc": "reg-1", "used": "by_name", "kept": True, "reason": "ok"}]})


def client(*replies):
    return mc.ModelClient(mc.Settings(model="test"), transport=mc.Scripted([mc.chat_response(r) for r in replies]))


def lines(path):
    return [json.loads(x) for x in path.read_text().split("\n") if x]


def test_only_complete_rows_are_judged_and_skipped_rows_are_listed(tmp_path):
    rs = rows(3)
    rs[1] = {**rs[1], "answer": ""}
    rep = G.judge_resumable(rs, client(OK, OK), {"q1": "pertanyaan"}, tmp_path / "v.jsonl")
    assert rep["judged"] == 2 and rep["skipped_incomplete"] == [{"pair": "p1", "condition": "filtering_guidance", "reason": "no answer"}]
    assert sorted(v["pair"] for v in lines(tmp_path / "v.jsonl")) == ["p0", "p2"]


def test_resume_after_a_crash_judges_only_the_rows_without_a_verdict(tmp_path):
    rs, out = rows(5), tmp_path / "v.jsonl"
    first = G.judge_resumable(rs[:2], client(OK, OK), {"q1": "pertanyaan"}, out)
    assert first["judged"] == 2
    with open(out, "a") as f:
        f.write('{"pair": "p2", "condit')                                      # the crash left a line unfinished
    c = client(OK, OK, OK)
    rep = G.judge_resumable(rs, c, {"q1": "pertanyaan"}, out)
    assert rep["judged"] == 3 and rep["already_done"] == 2 and len(c.transport.requests) == 3
    assert sorted(G.load_verdicts(out)) == [(f"p{i}", "filtering_guidance") for i in range(5)]
    assert len(lines(out)) == 5


def test_an_unreadable_reply_is_asked_once_more_in_the_same_pass(tmp_path):
    rs, out = rows(1), tmp_path / "v.jsonl"
    from evalkit.e6 import client as C
    c = C.NoCacheClient(mc.Settings(model="test"), mc.Scripted([mc.chat_response("not json"), mc.chat_response(OK)]), C.CallLog(tmp_path / "calls.jsonl"))   # the judges' client has no chat cache
    rep = G.judge_resumable(rs, c, {"q1": "q"}, out)
    assert rep["judged"] == 1 and rep["unreadable"] == 0 and len(c.transport.requests) == 2
    assert len(lines(out)) == 1 and G.load_verdicts(out)[("p0", "filtering_guidance")]["error"] is None
    again = G.judge_resumable(rs, client(), {"q1": "q"}, out)
    assert again["judged"] == 0 and again["already_done"] == 1


def test_a_spend_that_cannot_be_counted_stops_further_judging(tmp_path):
    c = client(OK, OK, OK)
    asked = []
    hit = {"cause": "cost_missing", "detail": "the spend cannot be counted: a record has no cost"}
    c.estimate_usd_per_call = 0.25
    with pytest.raises(G.JudgeStop, match="cannot be counted"):
        G.judge_resumable(rows(3), c, {"q1": "q"}, tmp_path / "v.jsonl", lambda extra: asked.append(extra) or hit)
    assert not (tmp_path / "v.jsonl").read_text() and not c.transport.requests and asked == [0.25]           # no call; the judge stops at the first row


def test_workers_write_one_complete_line_per_key(tmp_path):
    out = tmp_path / "v.jsonl"
    rep = G.judge_resumable(rows(5), client(*[OK] * 5), {"q1": "q"}, out, workers=3)
    assert rep["judged"] == 5 and len(lines(out)) == 5 and len(G.load_verdicts(out)) == 5


class Raising:
    def __init__(self):
        self.calls = 0

    def post(self, path, body):
        self.calls += 1
        raise OSError("503 from the service")


def test_a_call_that_raises_gives_an_error_verdict_with_the_text_and_is_retried_at_every_pass_without_limit(tmp_path):
    rs, out = rows(2), tmp_path / "v.jsonl"
    r = Raising()
    c = mc.ModelClient(mc.Settings(model="test"), transport=r)
    for n in range(1, 6):                                                       # an outage of five passes: more than MAX_ATTEMPTS
        rep = G.judge_resumable(rs, c, {"q1": "q"}, out)
        assert rep["judged"] == 2 and rep["call_failed"] == 2 and rep["unreadable"] == 2 and rep["retryable"] == 2 and r.calls == 2 * n
    assert all("OSError: 503 from the service" in v["error"] and v["attempts"] == 0 for v in G.load_verdicts(out).values())
    up = client(OK, OK)                                                         # the service is back, also in a new process
    rep = G.judge_resumable(rs, up, {"q1": "q"}, out)
    assert rep["judged"] == 2 and rep["unreadable"] == 0 and rep["retryable"] == 0
    assert all(not v["error"] and v["attempts"] == 1 for v in G.load_verdicts(out).values())


def test_an_unreadable_reply_counts_toward_the_attempts_stays_unreadable_and_retry_errors_judges_it_once_more(tmp_path):
    rs, out = rows(1), tmp_path / "v.jsonl"
    rep = G.judge_resumable(rs, client("not json", "not json"), {"q1": "q"}, out)          # asked twice in the pass, both replies unreadable
    assert rep["judged"] == 1 and rep["unreadable"] == 1 and rep["call_failed"] == 0 and rep["retryable"] == 0
    assert G.load_verdicts(out)[("p0", "filtering_guidance")]["attempts"] == G.MAX_ATTEMPTS == 2
    c = client(OK)
    stays = G.judge_resumable(rs, c, {"q1": "q"}, out)
    assert stays["judged"] == 0 and stays["unreadable"] == 1 and not c.transport.requests
    once_more = G.judge_resumable(rs, c, {"q1": "q"}, out, reset_attempts=True)          # --retry-errors: judged once more
    assert once_more["judged"] == 1 and once_more["unreadable"] == 0 and len(c.transport.requests) == 1
    assert G.load_verdicts(out)[("p0", "filtering_guidance")]["attempts"] == 1


def test_a_row_whose_question_is_unknown_does_not_stop_the_others(tmp_path):
    rs = rows(2)
    rs[0] = {**rs[0], "qid": "missing"}
    rep = G.judge_resumable(rs, client(OK), {"q1": "q"}, tmp_path / "v.jsonl")
    v = G.load_verdicts(tmp_path / "v.jsonl")
    assert rep["judged"] == 2 and rep["unreadable"] == 1 and "no question text for missing" in v[("p0", "filtering_guidance")]["error"] and v[("p1", "filtering_guidance")]["error"] is None


def test_a_verdict_made_for_another_answer_is_judged_again_and_one_for_the_same_answer_is_not(tmp_path):
    rs, out = rows(2), tmp_path / "v.jsonl"
    G.judge_resumable(rs, client(OK, OK), {"q1": "q"}, out)
    same = G.judge_resumable(rs, client(), {"q1": "q"}, out)
    assert same["judged"] == 0 and same["already_done"] == 2 and same["judged_again_changed"] == 0
    rs[1] = {**rs[1], "answer": "Menurut reg-1 sudah lain"}
    rep = G.judge_resumable(rs, client(OK), {"q1": "q"}, out)
    assert rep["judged"] == 1 and rep["judged_again_changed"] == 1 and rep["already_done"] == 1
    assert G.load_verdicts(out)[("p1", "filtering_guidance")]["answer_sha256"] == G.answer_sha(rs[1])
    old = [json.loads(x) for x in out.read_text().splitlines()]
    (out).write_text("\n".join(json.dumps({k: v for k, v in x.items() if k not in ("answer_sha256", "items_sha256")}) for x in old) + "\n")   # verdicts that carry no sha
    assert G.judge_resumable(rs, client(OK, OK), {"q1": "q"}, out)["judged_again_changed"] == 2
