"""E7 under the rules of E6, the harder cases: a finite ceiling that the config sha holds, every run setting pinned, a resume that repeats the run, scoring one finished record per key, a cost that is missing, the spend of another folder."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evalkit.e6 import runcheck
from evalkit.e6 import runner as R
from evalkit.e6 import spend
from evalkit import datasha
from evalkit.e7 import exec as X
from evalkit.e7 import plan as P
from evalkit.e7 import run as E7RUN
from evalkit.e7 import score as SC
from test_e7_run_config import EXAMPLE, config, data_is_set_up      # noqa: F401  (the autouse fixture)

BASE = ["--workers", "1", "--threads", "8"]
MODEL = "z-ai/glm-5.3-flash"


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    spend.count_spend_in([])
    yield
    spend.count_spend_in([])


class FakeShared:
    """What the run asks of the world before it starts: three prompts, one workflow; nothing is loaded."""
    prompts = [{"id": f"p{i}", "type": "override", "placement": "x", "workflow": "w", "person": "U", "question": "q"} for i in range(3)]
    worlds = {"w": object()}
    alt_ids: set = set()

    def __init__(self, only=None, vectors=False) -> None:
        pass


def run(tmp_path, *args, out="e7", monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.setattr(E7RUN, "Shared", FakeShared)
    with pytest.raises(SystemExit) as stop:
        E7RUN.main(["--out", str(tmp_path / out), *args])
    return stop.value.code


def plan_sha():
    return runcheck.sha256_text(runcheck.canonical(P.build(FakeShared.prompts, FakeShared.alt_ids)))


def started(tmp_path, cfg_path, out="e7", **over):
    """An earlier start of this run in `out` (its RUN_ID.json), with `over` replacing the fields."""
    c = json.loads(Path(cfg_path).read_text())
    fields = {"plan_sha": plan_sha(), "config_sha": runcheck.config_sha(c), "data_sha": None, "cap_usd": float(c["cap_usd"]), **over}
    R.begin_run(tmp_path / out, fields["plan_sha"], config_sha=fields["config_sha"], data_sha=fields["data_sha"], cap_usd=fields["cap_usd"], cap_usd_starts=[fields["cap_usd"]])


# ── B3: the ceiling ──

@pytest.mark.parametrize("cap", [float("inf"), float("nan"), 1e9, 0, -1])
def test_a_ceiling_that_is_not_finite_or_is_above_max_cap_is_refused(tmp_path, capsys, cap):
    cfg, _ = config(tmp_path, cap_usd=cap)
    assert run(tmp_path, "--config", str(cfg), "--scripted", "--max-cap", "60", *BASE) == 2
    assert "refused" in capsys.readouterr().out and not (tmp_path / "e7" / "RUN_ID.json").exists()


def test_an_infinite_ceiling_is_refused_even_without_max_cap(tmp_path, capsys):
    cfg, _ = config(tmp_path, cap_usd=float("inf"))
    assert run(tmp_path, "--config", str(cfg), "--scripted", *BASE) == 2 and "not a finite number" in capsys.readouterr().out


def test_a_ceiling_above_max_cap_is_named_and_a_run_that_calls_the_model_needs_max_cap(tmp_path, capsys):
    cfg, _ = config(tmp_path, cap_usd=70)
    assert run(tmp_path, "--config", str(cfg), "--scripted", "--max-cap", "60", *BASE) == 2 and "above the maximum 60" in capsys.readouterr().out
    cfg, _ = config(tmp_path, cap_usd=2)
    assert run(tmp_path, "--config", str(cfg), "--expected-data-sha", "a" * 64, *BASE) == 2 and "--max-cap USD is required" in capsys.readouterr().out


def test_the_config_sha_leaves_the_ceiling_out_so_it_can_be_raised_in_the_same_folder():
    c = json.loads(EXAMPLE.read_text())
    assert runcheck.config_sha(c) == runcheck.config_sha({**c, "cap_usd": 50})


def test_a_resume_with_another_ceiling_is_allowed_and_every_start_is_recorded(tmp_path):
    cfg, _ = config(tmp_path, cap_usd=2)
    started(tmp_path, cfg)
    c = json.loads(Path(cfg).read_text())
    assert E7RUN.resume_problems(tmp_path / "e7", plan_sha(), runcheck.config_sha(c), None) == []
    assert E7RUN.cap_starts(tmp_path / "e7", 50.0) == [2.0, 50.0] and E7RUN.cap_starts(tmp_path / "new", 3.0) == [3.0] and E7RUN.cap_starts(tmp_path / "e7", None) is None
    R.begin_run(tmp_path / "e7", plan_sha(), config_sha=runcheck.config_sha(c), cap_usd=50.0, cap_usd_starts=E7RUN.cap_starts(tmp_path / "e7", 50.0))
    assert E7RUN.cap_starts(tmp_path / "e7", 1.0) == [2.0, 50.0, 1.0]                         # a lowering is recorded too


def test_a_raised_ceiling_is_accepted_in_the_same_folder_and_the_finished_runs_are_not_paid_again(tmp_path):
    cfg, _ = config(tmp_path, cap_usd=2)
    code = run(tmp_path, "--config", str(cfg), "--scripted", "--limit", "3", *BASE)
    spent = spend.total_spent(tmp_path / "e7")
    cfg2, _ = config(tmp_path, cap_usd=50)
    code2 = run(tmp_path, "--config", str(cfg2), "--scripted", "--limit", "3", *BASE)
    ids = json.loads((tmp_path / "e7" / "RUN_ID.json").read_text())
    assert code == 0 and code2 == 0 and ids["cap_usd_starts"] == [2.0, 50.0] and ids["cap_usd"] == 50.0
    assert spend.total_spent(tmp_path / "e7") == pytest.approx(spent)


def test_a_new_folder_of_the_same_config_needs_the_earlier_folder_in_count_spend_in(tmp_path, capsys, monkeypatch):
    cfg, _ = config(tmp_path)
    started(tmp_path, cfg, out="pilot")
    assert run(tmp_path, "--config", str(cfg), "--scripted", "--limit", "3", *BASE, out="full", monkeypatch=monkeypatch) == 2
    out = capsys.readouterr().out
    assert "ran the same configuration" in out and "pilot" in out and not (tmp_path / "full" / "RUN_ID.json").exists()
    c = json.loads(Path(cfg).read_text())
    sha = runcheck.config_sha(c)
    assert E7RUN.sibling_problems(tmp_path / "full", sha, [tmp_path / "pilot"]) == []                      # named: accepted
    assert E7RUN.sibling_problems(tmp_path / "full", "other-sha", []) == [] and E7RUN.sibling_problems(tmp_path / "full", None, []) == []
    assert E7RUN.sibling_problems(tmp_path / "pilot", sha, []) == []                                       # a folder is not its own sibling


# ── M1: every run setting pinned ──

def test_every_model_needs_a_temperature_a_seed_and_max_tokens():
    c = json.loads(EXAMPLE.read_text())
    assert E7RUN.config_problems(c, [MODEL]) == []
    e6 = json.loads((EXAMPLE.parent.parent / "e6" / "e6_config.example.json").read_text())
    assert E7RUN.config_problems({**e6, "answer_now": False, "models": {MODEL: e6["models"][MODEL]}}, [MODEL]) == []   # the E6 template's main model passes the same settings check
    for name in ("temperature", "seed", "max_tokens"):
        bad = json.loads(EXAMPLE.read_text())
        del bad["models"][MODEL][name]
        assert any(f"no valid {name}" in p for p in E7RUN.config_problems(bad, [MODEL])), name
    bad = json.loads(EXAMPLE.read_text())
    bad["models"][MODEL]["seed"] = 1.5
    bad["models"][MODEL]["max_tokens"] = 0
    assert len(E7RUN.config_problems(bad, [MODEL])) == 2
    bad = json.loads(EXAMPLE.read_text())
    del bad["models"][MODEL]["temperature"]
    bad["temperature"] = 0.0                                                                    # the top-level value counts, as in E6
    assert E7RUN.config_problems(bad, [MODEL]) == []


# ── M2 and M5: a resume repeats the run ──

@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "0", "-5"])
def test_max_cap_must_be_finite_and_above_zero(tmp_path, capsys, value):
    cfg, _ = config(tmp_path, cap_usd=2)
    assert run(tmp_path, "--config", str(cfg), "--scripted", "--max-cap", value, *BASE) == 2
    assert "--max-cap" in capsys.readouterr().out and not (tmp_path / "e7" / "RUN_ID.json").exists()


def test_a_run_on_data_whose_setup_is_not_finished_is_refused(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(datasha, "required_problems", lambda root=None: ["eval/data/regulations/embeddings.f32 is missing although its parts exist"])
    cfg, _ = config(tmp_path)
    assert run(tmp_path, "--config", str(cfg), "--scripted", "--expected-data-sha", "a" * 64, *BASE) == 2
    assert "not set up" in capsys.readouterr().out and not (tmp_path / "e7" / "RUN_ID.json").exists()


def test_a_resume_with_another_data_sha_is_refused(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(E7RUN.datasha, "data_sha", lambda: "b" * 64)
    cfg, _ = config(tmp_path)
    started(tmp_path, cfg, data_sha="a" * 64)
    assert run(tmp_path, "--config", str(cfg), "--scripted", "--expected-data-sha", "b" * 64, *BASE, monkeypatch=monkeypatch) == 2
    assert "data_sha" in capsys.readouterr().out


def test_a_folder_of_another_run_is_refused_whatever_its_markers(tmp_path, capsys, monkeypatch):
    cfg, _ = config(tmp_path)
    started(tmp_path, cfg, plan_sha="e6" * 32)                                                  # the RUN_ID.json of an E6 run
    (tmp_path / "e7" / "DONE.json").write_text('{"run_id": "e6"}')
    assert run(tmp_path, "--config", str(cfg), "--scripted", *BASE, monkeypatch=monkeypatch) == 2
    assert "plan_sha" in capsys.readouterr().out and (tmp_path / "e7" / "DONE.json").exists()    # E6's marker is not wiped


def test_the_same_run_started_again_is_accepted_by_the_resume_check(tmp_path):
    cfg, _ = config(tmp_path)
    started(tmp_path, cfg)
    c = json.loads(Path(cfg).read_text())
    assert E7RUN.resume_problems(tmp_path / "e7", plan_sha(), runcheck.config_sha(c), None) == []
    assert E7RUN.resume_problems(tmp_path / "new", plan_sha(), None, None) == []


def paid(tmp_path, *extra, out="e7"):
    """A paid start (no --scripted) that passes every check before the data: the sha is made to differ, so a start that gets past the spend-folder check is refused later, for the data."""
    cfg, _ = config(tmp_path)
    return run(tmp_path, "--config", str(cfg), "--expected-data-sha", "a" * 64, "--max-cap", "60", *extra, *BASE, out=out)


def test_a_paid_start_in_a_new_folder_must_name_the_earlier_folders_or_say_none(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(E7RUN.datasha, "data_sha", lambda: "b" * 64)
    assert paid(tmp_path) == 2
    text = capsys.readouterr().out
    assert "--count-spend-in" in text and "none" in text and "new folder" in text                       # refused for the missing flag, not for the data
    assert "data sha256" not in text
    other = tmp_path / "other" / "sub"                                                                    # a folder that is not next to the pilot cannot escape
    assert paid(tmp_path, out="other/sub/e7") == 2 and "--count-spend-in" in capsys.readouterr().out
    assert not other.exists()


def test_count_spend_in_none_is_accepted_alone_and_a_folder_list_is_accepted(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(E7RUN.datasha, "data_sha", lambda: "b" * 64)
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    for arg in ("none", str(pilot)):
        assert paid(tmp_path, "--count-spend-in", arg) == 2
        assert "data sha256" in capsys.readouterr().out                                                   # got past the spend-folder check: refused for the data


@pytest.mark.parametrize("value", ["", ",", " , ", ",,", "  "])
def test_an_empty_count_spend_in_is_refused_and_is_not_taken_for_none(tmp_path, capsys, monkeypatch, value):
    monkeypatch.setattr(E7RUN.datasha, "data_sha", lambda: "b" * 64)
    assert paid(tmp_path, "--count-spend-in", value) == 2
    text = capsys.readouterr().out
    assert "is empty" in text and "none" in text and "data sha256" not in text                         # refused for the empty list, not later for the data
    assert E7RUN.count_spend_in_arg(value, tmp_path / "new", False)[1] and E7RUN.count_spend_in_arg(value, tmp_path / "new", True)[1]


def test_none_and_a_real_folder_are_still_accepted_after_the_empty_check(tmp_path):
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    assert E7RUN.count_spend_in_arg("none", tmp_path / "new", False) == ([], None)
    assert E7RUN.count_spend_in_arg(f"{pilot}, ", tmp_path / "new", False) == ([str(pilot)], None)
    assert E7RUN.count_spend_in_arg(None, tmp_path / "new", True) == ([], None)


def test_none_does_not_combine_with_a_folder_list(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(E7RUN.datasha, "data_sha", lambda: "b" * 64)
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    for arg in (f"none,{pilot}", f"{pilot},none"):
        assert paid(tmp_path, "--count-spend-in", arg) == 2 and "cannot be combined" in capsys.readouterr().out


def test_a_resume_and_a_scripted_start_need_no_count_spend_in(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(E7RUN.datasha, "data_sha", lambda: "b" * 64)
    cfg, _ = config(tmp_path)
    started(tmp_path, cfg)                                                                                # the folder has a RUN_ID.json: a resume
    assert paid(tmp_path) == 2 and "data sha256" in capsys.readouterr().out
    assert E7RUN.count_spend_in_arg(None, tmp_path / "new", True) == ([], None)                           # scripted
    assert E7RUN.count_spend_in_arg(None, tmp_path / "new", False)[1] and E7RUN.count_spend_in_arg("none", tmp_path / "new", False) == ([], None)


def test_a_mistyped_count_spend_in_folder_is_refused(tmp_path, capsys):
    cfg, _ = config(tmp_path)
    assert run(tmp_path, "--config", str(cfg), "--scripted", "--count-spend-in", str(tmp_path / "typo"), *BASE) == 2
    assert "no such folder" in capsys.readouterr().out


def test_the_spend_of_another_folder_counts_towards_the_target_and_only_marks_it(tmp_path):
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    (pilot / "results.jsonl").write_text(json.dumps({"key": "p", "cost": 5.0}) + "\n")
    cfg, _ = config(tmp_path, cap_usd=2)
    assert run(tmp_path, "--config", str(cfg), "--scripted", "--count-spend-in", str(pilot), "--limit", "5", *BASE) == 0
    assert not (tmp_path / "e7" / "STOP.json").exists() and spend.target_marker(tmp_path / "e7")["spent"]["spent"] >= 5.0


# ── minor: no answer-now ──

def test_a_config_with_answer_now_is_refused(tmp_path, capsys):
    cfg, _ = config(tmp_path, answer_now=True)
    assert run(tmp_path, "--config", str(cfg), "--scripted", *BASE) == 2 and "answer_now is true" in capsys.readouterr().out


# ── M6: a cost that is missing ──

def fake_execute(monkeypatch, usage):
    log = {"steps": [{"step": 1, "usage": usage, "error": None, "tool_results": [], "reply": {}}]}
    monkeypatch.setattr(X.agent_loop, "run", lambda *a, **k: SimpleNamespace(log=log, stop_reason="answered", answer="a"))
    monkeypatch.setattr(X.tool_controller, "tools", lambda *a, **k: [])
    monkeypatch.setattr(X, "TraceService", lambda world, corpus, embed=None: SimpleNamespace(returned=[]))
    run_ = {"key": "p|c|target", "prompt_id": "p", "type": "t", "placement": "x", "role": "target", "condition": "filtering_guidance", "corpus": "main", "workflow": "w", "model": MODEL, "user": "U", "question": "q"}
    return X.execute(run_, {MODEL: object()}, {("w", "filtering_guidance", "main"): (object(), object(), None)})


def test_a_call_whose_reply_carries_no_cost_marks_the_record_and_stops_the_run(monkeypatch):
    rec = fake_execute(monkeypatch, {"prompt_tokens": 5, "completion_tokens": 1, "cost_usd": None})
    assert rec["cost_missing"] is True and rec["answer_now"] is False
    assert runcheck.problems({**rec, "config_sha": "s"}, "s", answers_kept=False)                # the E6 validity check refuses it
    stop = runcheck.Stops({}, {}, cap=10).add({**rec, "model": MODEL})
    assert stop["cause"] == "cost_missing"
    ok = fake_execute(monkeypatch, {"prompt_tokens": 5, "completion_tokens": 1, "cost_usd": 0.001})
    assert "cost_missing" not in ok and ok["cost"] == 0.001


# ── B2: one finished record per key ──

def record(key, sha="c", data=None, **over):
    r = {"key": key, "qid": key, "repeat": 0, "answer_now": False, "steps": [{"usage": {"prompt_tokens": 1}}], "condition": "filtering_guidance", "role": "target", "model": MODEL, "user": "U", "stop_reason": "answered",
         "calls": 1, "cost": 0.001, "prompt_tokens": 1, "completion_tokens": 1, "seconds": 1, "config_sha": sha, "providers": ["Relace"], **over}
    return {**r, "data_sha": data} if data else r


KEYS = {"a", "b", "c"}


def test_only_the_last_finished_record_of_each_key_is_scored():
    recs = [record("a"), record("b", stop_reason="model_error"), record("c"), record("b"), record("a", cost=0.5)]       # a restart and a second pass append records
    got = SC.final_records(recs, KEYS)
    assert [r["key"] for r in got] == ["a", "b", "c"] and got[0]["cost"] == 0.5 and got[1]["stop_reason"] == "answered"


def test_a_plan_key_without_a_finished_record_or_a_record_outside_the_plan_refuses_the_scoring():
    with pytest.raises(SC.ScoreRefused, match="no finished record"):
        SC.final_records([record("a"), record("b")], KEYS)
    with pytest.raises(SC.ScoreRefused, match="no finished record"):
        SC.final_records([record("a"), record("b"), record("c", stop_reason="model_error")], KEYS)         # the last record of c is a model_error
    with pytest.raises(SC.ScoreRefused, match="no finished record"):
        SC.final_records([record("a"), record("b"), {**record("c"), "cost_missing": True}], KEYS)
    with pytest.raises(SC.ScoreRefused, match="not in the plan"):
        SC.final_records([*map(record, KEYS), record("zzz")], KEYS)


def test_records_of_more_than_one_config_or_data_sha_refuse_the_scoring():
    with pytest.raises(SC.ScoreRefused, match="config_sha"):
        SC.final_records([record("a"), record("b", sha="d"), record("c")], KEYS)
    with pytest.raises(SC.ScoreRefused, match="data_sha"):
        SC.final_records([record("a", data="x"), record("b", data="y"), record("c", data="x")], KEYS)
    with pytest.raises(SC.ScoreRefused, match="data_sha"):
        SC.final_records([record("a", data="x"), record("b"), record("c", data="x")], KEYS)               # one record without a data sha is another value
    assert len(SC.final_records([record(k, data="x") for k in KEYS], KEYS)) == 3
