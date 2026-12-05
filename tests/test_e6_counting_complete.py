"""E6 counts only a complete run, as E7's scoring does: the release step, the context-leak count and the answer time stop when a kept record ended without an answer
(`runcheck.RUN_AGAIN`), and the release step also when a planned key has no record or a record's key is not planned. An earlier try without an answer, replaced by a
later record with one, is counted as the later record."""

import gzip
import json
from pathlib import Path

import pytest

from evalkit import answer_time as A
from evalkit.e6 import context_leaks as CL
from evalkit.e6 import release as REL
from evalkit.e6 import select as S


def rec(key, stop="answered", qid="v1", condition="filtering"):
    return {"key": key, "qid": qid, "user": "u", "model": "m", "condition": condition, "seconds": 1.0, "stop_reason": stop, "steps": []}


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


@pytest.mark.parametrize("stop", ["model_error", "empty_reply", "step_limit_then_empty"])
def test_a_kept_record_without_an_answer_is_refused(stop):
    with pytest.raises(S.Incomplete, match="1 run key\\(s\\) whose last record ended without an answer"):
        S.require_complete([rec("a"), rec("b", stop)])


def test_an_answer_at_the_step_limit_and_a_step_limit_stop_are_counted():
    S.require_complete([rec("a", "step_limit_then_answered"), rec("b", "step_limit"), rec("c")], {"a", "b", "c"})


def test_a_missing_planned_key_and_a_key_outside_the_plan_are_refused():
    with pytest.raises(S.Incomplete, match="1 planned key\\(s\\) with no record"):
        S.require_complete([rec("a")], {"a", "b"})
    with pytest.raises(S.Incomplete, match="1 record key\\(s\\) not in the plan"):
        S.require_complete([rec("a"), rec("z")], {"a"})
    assert S.incomplete([rec("a")], {"a", "b"}) == {"no_answer": [], "missing": ["b"], "not_planned": []}


def fake_leaks(argv):
    kv = dict(zip(argv[::2], argv[1::2]))
    out = Path(kv["--out"])
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "context_leaks.json.gz", "wt") as f:
        json.dump({"runs": [{"key": r["key"], "model": r["model"], "condition": r["condition"], "context_leaks": []} for r in S.read(kv["--results"])]}, f)


def run_release(tmp_path, monkeypatch, records, plan_keys):
    monkeypatch.setattr(CL, "main", fake_leaks)
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    write(run / "results.jsonl", records)
    write(tmp_path / "plan.json", []).write_text(json.dumps([{"key": k} for k in plan_keys]))
    return REL.main(["--run", str(run), "--plan", str(tmp_path / "plan.json"), "--per-key", "last", "--drop-questions", "none", "--out", str(tmp_path / "rel")])


def test_the_release_refuses_an_unfinished_run_and_writes_nothing_of_it(tmp_path, monkeypatch, capsys):
    assert run_release(tmp_path, monkeypatch, [rec("a"), rec("b", "empty_reply")], ["a", "b"]) == 1
    assert "whose last record ended without an answer" in capsys.readouterr().out and not (tmp_path / "rel" / "results.jsonl.gz").exists()


def test_the_release_refuses_a_planned_key_without_a_record(tmp_path, monkeypatch, capsys):
    assert run_release(tmp_path, monkeypatch, [rec("a")], ["a", "b"]) == 1
    assert "1 planned key(s) with no record" in capsys.readouterr().out


def test_the_release_needs_the_plan(tmp_path, capsys):
    assert REL.main(["--run", str(tmp_path), "--per-key", "last", "--drop-questions", "none", "--out", str(tmp_path / "rel")]) == 2


def test_an_earlier_try_without_an_answer_replaced_by_an_answered_record_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(REL, "scan_earlier_tries", lambda earlier, run: None)
    monkeypatch.setattr(REL.QV, "pack", lambda runs, out: {"counts": {}})
    assert run_release(tmp_path, monkeypatch, [rec("a", "empty_reply"), rec("a"), rec("b")], ["a", "b"]) == 0


def test_the_context_leak_count_stops_on_a_kept_record_without_an_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(CL.U, "setup", lambda: pytest.fail("no replay may start"))
    f = write(tmp_path / "results.jsonl", [rec("a"), rec("b", "model_error")])
    with pytest.raises(S.Incomplete):
        CL.main(["--results", str(f), "--drop-questions", "none", "--per-key", "last", "--out", str(tmp_path / "out")])


def test_the_answer_time_stops_on_a_kept_record_without_an_answer(tmp_path):
    f = write(tmp_path / "results.jsonl", [rec("a"), rec("b", "step_limit_then_empty")])
    with pytest.raises(S.Incomplete):
        A.summarise({"e6": f}, "last", [])
    good = write(tmp_path / "ok.jsonl", [rec("a", "empty_reply"), rec("a"), rec("b")])
    assert A.summarise({"e6": good}, "last", [])["experiments"]["e6"]["models"]["m"]["conditions"]["filtering"]["n"] == 2


def test_the_scan_of_the_earlier_tries_counts_them_whatever_their_stop(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(CL.U, "setup", lambda: seen.append("setup") or (_ for _ in ()).throw(RuntimeError("stop after the check")))
    f = write(tmp_path / "earlier.jsonl", [rec("a#try0", "empty_reply"), rec("b#try1", "model_error")])
    with pytest.raises(RuntimeError, match="stop after the check"):
        CL.main(["--results", str(f), "--drop-questions", "none", "--per-key", "last", "--out", str(tmp_path / "out"), "--earlier-tries", "1"])
    assert seen == ["setup"]                                   # the replay starts: no refusal for the tries a key does not keep
