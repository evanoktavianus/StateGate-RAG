"""E6 tools that read judge verdicts and results files: cut lines, shuffled and repeated verdict lines, partial verdict files, repeated run records, flushed log lines. No model call, no network."""

import gzip
import json
import random
from pathlib import Path

import pytest

from evalkit.e6 import guidance as G
from evalkit.e6 import guidance_human as H

C = G.CONDITIONS
REP = "This regulation has been repealed. Do not present as current."
SHA = "d" * 64
QID = json.loads(G.QUESTIONS.read_text(encoding="utf-8"))[0]["id"]


def run(q, cond, repeat=0, stop="answered", sha=SHA, key=None):
    guided = cond == "filtering_guidance"
    hit = {"id": "reg-1", "version": 1, "state": "repealed", "guidance": REP if guided else None, "text": "t"}
    return {"key": key or f"{q}|{cond}|reader|m|{repeat}", "workflow": "regulation_single", "regulation": True, "qid": q, "role": "reader", "model": "m", "repeat": repeat, "user": "u",
            "condition": cond, "stop_reason": stop, "answer": f"Menurut reg-1 berlaku {q} {cond}" if stop == "answered" else "", "answer_now": False, "calls": 1, "cost": 0.001,
            "prompt_tokens": 1, "completion_tokens": 1, "seconds": 1.0, "config_sha": sha, "providers": ["Relace"],
            "steps": [{"usage": {"prompt_tokens": 1}, "tool_results": [{"name": "search", "arguments": {}, "result": {"hits": [hit]}}]}]}


def write(path, lines, tail=""):
    Path(path).write_text("".join(l if isinstance(l, str) else json.dumps(l) + "\n" for l in lines) + tail, encoding="utf-8")


def triple(n):
    return [run(f"q{i}", c) for i in range(n) for c in ("filtering", "filtering_guidance", "filtering_nostate")]


# ── a cut line in a results file ──

def test_a_cut_line_in_the_middle_and_a_cut_last_line_are_skipped_and_counted(tmp_path, capsys):
    recs = triple(7)
    path = tmp_path / "results.jsonl"
    write(path, recs[:5] + ['{"key": "q9|filtering|reader|m|0", "cond\n'] + recs[5:], tail='{"key": "q8|fil')
    rows, skipped = G.load_counted(path)
    assert (len(rows), skipped) == (len(recs), 2)
    assert len(G.load(path)) == len(recs)
    assert "2 line(s) that are not JSON were skipped" in capsys.readouterr().out


def test_a_gz_file_is_read_strictly(tmp_path):
    path = tmp_path / "answers.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write('{"a": 1}\n{"a": \n')
    with pytest.raises(json.JSONDecodeError):
        G.load(path)


# ── guidance_human.build by (pair, condition) ──


# ── flushed log lines ──
