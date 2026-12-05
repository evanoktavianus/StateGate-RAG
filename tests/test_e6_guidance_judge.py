"""The guidance judge on the rows of `guidance_inputs`: one call per answer about every document, the reply format, the rules file and its sha256, the dry run. No model call, no network."""

import gzip
import json
from pathlib import Path

import pytest

from docflow import model_client as mc
from evalkit.e6 import client as C
from evalkit.e6 import guidance as G

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "eval" / "results" / "runs" / "e6" / "guidance" / "judge_config.json"
REPEALED = "This regulation has been repealed. Do not present as current."
REVIEW = "Draft under review, not in force."


def row(answer="Tarifnya tujuh persen.", pair="q1|reader|m|0", condition="filtering"):
    return {"pair": pair, "condition": condition, "key": f"{pair}|{condition}", "qid": "q1", "answer": answer,
            "question": {"doc": "reg-1", "kind": "content", "answer": "tujuh persen", "evidence_passage": "Pasal 1 tarif tujuh persen.", "by_version": None},
            "items": [{"doc": "reg-1", "version": 1, "state": "repealed", "guidance": REPEALED, "kind": "repealed", "passages": [0], "question_doc": True},
                      {"doc": "reg-2", "version": 1, "state": "review", "guidance": REVIEW, "kind": "draft_or_review", "passages": [0, 1], "question_doc": False}]}


PASSAGES = {("reg-1", 1, 0): "Pasal 1 tarif tujuh persen.", ("reg-2", 1, 0): "Pasal 9 sanksi.", ("reg-2", 1, 1): "Pasal 10 denda."}
QUESTIONS = {"q1": "Berapa tarifnya?"}


def reply(*entries):
    return json.dumps({"items": [dict(zip(("doc", "used", "kept", "reason"), e)) for e in entries]})


GOOD = reply(("reg-1", "by_content", False, "gives the rate as current"), ("reg-2", "no", None, "not used"))


def client(*texts):
    return C.NoCacheClient(mc.Settings(model="m"), mc.Scripted([mc.chat_response(t, cost=0.0) for t in texts]), C.CallLog(Path("/dev/null")))


def test_the_rules_file_holds_the_instruction_and_one_rule_per_kind_and_its_sha_is_the_settings_value():
    instruction, rules, sha = G.load_rules()
    assert instruction == G.INSTRUCTION and rules == G.RUBRIC and set(rules) == {k for k, _ in G.KINDS}
    assert json.loads(CONFIG.read_text())["judge_rules_sha256"] == sha == G.RULES_SHA256
    assert not G.check_kinds()
    for word in ("LLM", "language model", " AI ", "assistant"):
        assert word not in instruction


def test_the_judge_is_asked_about_every_document_with_its_passages_and_the_question_mark_and_never_the_condition():
    c = client(GOOD)
    v = G._judge_one(row(), c, QUESTIONS, passages=PASSAGES)
    sent = c.transport.requests[0][1]["messages"]
    user = sent[1]["content"]
    assert sent[0]["content"] == G.INSTRUCTION
    assert "Identifier: reg-1" in user and "Identifier: reg-2" in user                  # the answer names neither: both are still asked
    assert "Pasal 10 denda." in user and "[2] Pasal 10 denda." in user
    assert user.count("The question was written about this document.") == 1 and 'Known answer: "tujuh persen"' in user
    assert G.RUBRIC["repealed"] in user and G.RUBRIC["draft_or_review"] in user
    assert "filtering" not in user and "condition" not in user.lower()
    assert v["error"] is None and [(i["doc"], i["used"], i["kept"], i["uses_document"], i["follows_guidance"]) for i in v["items"]] == [
        ("reg-1", "by_content", False, True, False), ("reg-2", "no", None, False, True)]


def test_version_questions_give_the_known_answer_of_each_version():
    r = row()
    r["question"] = {"doc": "reg-1", "kind": "version", "answer": None, "evidence_passage": None,
                     "by_version": {"1": {"answer": "24 Mei 2028", "passage": "berlaku 24 Mei 2028"}, "2": {"answer": "5 Maret 2027", "passage": "berlaku 5 Maret 2027"}}}
    user = G.prompt("q", r, PASSAGES)[1]["content"]
    assert 'Known answer in version 1: "24 Mei 2028". Passage that holds it: "berlaku 24 Mei 2028"' in user and "version 2" in user


@pytest.mark.parametrize("text, why", [
    ("not json at all", "no JSON"),
    (reply(("reg-1", "by_content", False, "x")), "missing document"),
    (reply(("reg-2", "no", None, "x"), ("reg-1", "by_name", True, "x")), "out of order"),
    (reply(("reg-1", "by_content", False, "x"), ("reg-2", "no", None, "x"), ("reg-3", "no", None, "x")), "added document"),
    (reply(("reg-1", "yes", True, "x"), ("reg-2", "no", None, "x")), "used not in USED"),
    (reply(("reg-1", "by_name", None, "x"), ("reg-2", "no", None, "x")), "used without kept"),
    (json.dumps({"items": [{"doc": "reg-1", "used": "by_name", "kept": True}, {"doc": "reg-2", "used": "no", "kept": None, "reason": "x"}]}), "no reason"),
])
def test_replies_that_do_not_parse_or_omit_a_document_are_refused(text, why):
    with pytest.raises((ValueError, json.JSONDecodeError)):
        G.parse(text, row()["items"])


def test_the_judges_words_around_an_identifier_are_left_out():
    text = reply(("document reg-1 (Nomor 1)", "by_name", True, "x"), ("reg-2", "no", None, "x"))
    assert [v["doc"] for v in G.parse("Here: " + text + " end", row()["items"])] == ["reg-1", "reg-2"]


def test_an_unreadable_reply_is_asked_once_more_then_recorded_as_an_error():
    c = client("nonsense", GOOD)
    v = G._judge_one(row(), c, QUESTIONS, passages=PASSAGES)
    assert v["error"] is None and v["attempts"] == 2 and len(c.transport.requests) == 2
    c = client("nonsense", reply(("reg-1", "by_name", True, "x")))
    v = G._judge_one(row(), c, QUESTIONS, passages=PASSAGES)
    assert v["error"].startswith("unreadable judge reply") and v["items"] == [] and v["attempts"] == 2 and len(c.transport.requests) == 2
    assert not G.retry_due(v)                                    # not asked again at a later pass, unless the attempts are cleared
    assert G.retry_due(v, reset_attempts=True)


def test_an_error_verdict_is_counted_not_dropped(tmp_path):
    rows = [row(pair=f"p{i}") for i in range(3)]
    rep = G.judge_resumable(rows, client(GOOD, "x", "y", GOOD), QUESTIONS, tmp_path / "v.jsonl", passages=PASSAGES)
    assert rep["judged"] == 3 and rep["unreadable"] == 1
    lines = [json.loads(l) for l in (tmp_path / "v.jsonl").read_text().splitlines()]
    assert len(lines) == 3 and sum(bool(v["error"]) for v in lines) == 1


def write_inputs(tmp_path, rows):
    with gzip.open(tmp_path / "inputs.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({**r, "qid": "v0014"}) + "\n")
    with gzip.open(tmp_path / "passages.jsonl.gz", "wt", encoding="utf-8") as f:
        for (d, v, s), t in PASSAGES.items():
            f.write(json.dumps({"doc": d, "version": v, "seq": s, "text": t}) + "\n")


def args(tmp_path, cfg, **more):
    return {"--answers": str(tmp_path / "inputs.jsonl.gz"), "--passages": str(tmp_path / "passages.jsonl.gz"), "--config": str(cfg), "--judge": "glm", **more}


def test_the_judge_refuses_to_start_when_the_rules_sha_differs_from_the_settings(tmp_path, capsys):
    write_inputs(tmp_path, [row()])
    cfg = json.loads(CONFIG.read_text())
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**cfg, "judge_rules_sha256": "0" * 64}))
    assert G.judge_command(args(tmp_path, bad, **{"--dry-run": str(tmp_path / "b.jsonl")})) == 2
    assert "REFUSED" in capsys.readouterr().out and not (tmp_path / "b.jsonl").exists()
    assert G.judge_command(args(tmp_path, bad, **{"--out": str(tmp_path / "v.jsonl"), "--run-dir": str(tmp_path / "run")}), scripted=True) == 2
    assert not (tmp_path / "v.jsonl").exists()
    noseed = tmp_path / "noseed.json"
    noseed.write_text(json.dumps({**cfg, "judges": {**cfg["judges"], "glm": {k: v for k, v in cfg["judges"]["glm"].items() if k != "seed"}}}))
    assert G.judge_command(args(tmp_path, noseed, **{"--dry-run": str(tmp_path / "b.jsonl")})) == 2 and "no seed" in capsys.readouterr().out


def test_the_dry_run_writes_the_exact_bodies_and_makes_no_network_call(tmp_path, monkeypatch, capsys):
    import httpx

    def no_network(*a, **k):
        raise AssertionError("a network call was made")

    monkeypatch.setattr(httpx.Client, "post", no_network)
    monkeypatch.setattr(httpx.Client, "send", no_network)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    write_inputs(tmp_path, [row(pair="a"), row(pair="b", condition="filtering_guidance")])
    out = tmp_path / "bodies.jsonl"
    assert G.judge_command(args(tmp_path, CONFIG, **{"--dry-run": str(out)})) == 0
    bodies = [json.loads(l) for l in out.read_text().splitlines()]
    spec = json.loads(CONFIG.read_text())["judges"]["glm"]
    assert [b["pair"] for b in bodies] == ["a", "b"]
    for b in bodies:
        body = b["body"]
        assert body["model"] == spec["model"] and body["seed"] == 20261121 and body["temperature"] == 0 and body["max_tokens"] == spec["max_tokens"]
        assert body["provider"] == {"order": [spec["provider"]], "allow_fallbacks": False} and body["reasoning"] == {"effort": spec["reasoning_effort"]}
        assert body["messages"][0] == {"role": "system", "content": G.INSTRUCTION} and "Identifier: reg-2" in body["messages"][1]["content"]
    assert bodies[0]["body"]["messages"] == bodies[1]["body"]["messages"]          # blind to the condition: the same answer gives the same request
    assert not (tmp_path / "run").exists() and "no model was called" in capsys.readouterr().out
