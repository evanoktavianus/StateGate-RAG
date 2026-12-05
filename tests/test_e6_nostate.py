"""The no-state arm reads the plan it is given, refuses to run with no run or fewer runs than the pairs asked for, and writes its own marker and its calls where the runner's are."""

import gzip
import json

import pytest

from evalkit import retrieval_utility as U
from evalkit.e6 import client as C
from evalkit.e6 import guidance as G
from evalkit.e6 import nostate as N
from evalkit.e6 import runner as R

@pytest.fixture(autouse=True)
def no_real_start(monkeypatch):
    def boom():
        raise AssertionError("the arm started its real setup")
    monkeypatch.setattr(U, "setup", boom)


CFG = {"cap_usd": 5, "cap_slices": {"runner": 1, "nostate": 4, "judges": {}}, "keep_answers": True, "answer_now": False, "step_limit": 8, "models": {"m": {"provider": "Relace"}}}


def plan_entry(qid, repeat=0, cond="filtering", with_repeat=True):
    e = {"key": f"{qid}|{cond}|reader|m|{repeat}", "qid": qid, "condition": cond, "role": "reader", "model": "m", "user": "u", "workflow": "w", "regulation": False, "question": "q?"}
    return {**e, "repeat": repeat} if with_repeat else {k: v for k, v in e.items()}


def write_inputs(tmp_path, pairs, plan):
    answers = tmp_path / "answers.jsonl.gz"
    with gzip.open(answers, "wt", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps({"pair": p, "condition": "filtering"}) + "\n")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(CFG))
    out = tmp_path / "run" / "nostate_results.jsonl"
    out.parent.mkdir()
    R.begin_run(out.parent, "p" * 64)
    return ["--plan", str(plan_path), "--answers", str(answers), "--out", str(out), "--config", str(cfg), "--workers", "2"], out


def test_a_plan_without_the_repeat_field_matches_no_pair_and_the_tool_refuses(tmp_path, capsys):
    argv, out = write_inputs(tmp_path, ["q1|reader|m|0", "q2|reader|m|0"], [plan_entry("q1", with_repeat=False), plan_entry("q2", with_repeat=False)])
    assert N.main(argv) == 2
    assert "refused" in capsys.readouterr().out and not out.exists() and not (out.parent / N.MARKER).exists()


def test_a_plan_that_covers_fewer_pairs_than_asked_is_refused_and_names_the_missing_pair(tmp_path, capsys):
    argv, out = write_inputs(tmp_path, ["q1|reader|m|0", "q2|reader|m|0"], [plan_entry("q1")])
    assert N.main(argv) == 2
    text = capsys.readouterr().out
    assert "1 of the 2 pair" in text and "q2|reader|m|0" in text


def test_the_plan_option_is_required(tmp_path, capsys):
    argv, _ = write_inputs(tmp_path, ["q1|reader|m|0"], [plan_entry("q1")])
    i = argv.index("--plan")
    assert N.main(argv[:i] + argv[i + 2:]) == 2 and "--plan" in capsys.readouterr().out


def test_the_runs_of_a_pair_are_matched_with_the_repeat(tmp_path):
    plan = [plan_entry("q1", 0), plan_entry("q1", 1), plan_entry("q1", 0, "filtering_guidance")]
    runs = N.runs_of([{"pair": "q1|reader|m|1"}], plan)
    assert [r["key"] for r in runs] == ["q1|filtering_nostate|reader|m|1"] and N.refusal(runs, [{"pair": "q1|reader|m|1"}]) is None


def fake_world(monkeypatch, tmp_path, cost=0.001):
    """Everything outside the arm's own logic is replaced: no corpus, no model."""
    monkeypatch.setattr(U, "setup", lambda: None)
    monkeypatch.setattr(U, "G", {"syn": ({"w": object()}, "corpus"), "reg": (object(), "corpus")})
    monkeypatch.setattr(N, "DocumentService", lambda *a, **k: object())
    monkeypatch.setattr(N.pgstore, "wrap", lambda *a, **k: None)
    monkeypatch.setattr(R, "CondWorld", lambda world, cond: None)
    monkeypatch.setattr(R, "build_clients", lambda cfg, models, calllog, pool=80: {m: object() for m in models})

    def execute(run, clients, services):
        return {"key": run["key"], "qid": run["qid"], "condition": run["condition"], "role": run["role"], "model": run["model"], "user": run["user"], "repeat": run["repeat"],
                "stop_reason": "answered", "answer_now": False, "steps": [{"step": 1, "usage": {"prompt_tokens": 1}, "error": None}], "calls": 1, "cost": cost, "prompt_tokens": 1,
                "completion_tokens": 1, "seconds": 0.1, "config_sha": R.CONFIG_SHA, "providers": ["Relace"], "answer": "jawaban", "events": [], "finished": True}
    monkeypatch.setattr(R, "execute", execute)


def test_a_finished_arm_writes_its_marker_with_the_runs_planned_and_finished_and_deletes_an_old_one(tmp_path, monkeypatch):
    argv, out = write_inputs(tmp_path, ["q1|reader|m|0", "q2|reader|m|0"], [plan_entry("q1"), plan_entry("q2")])
    fake_world(monkeypatch, tmp_path)
    marker = out.parent / N.MARKER
    marker.write_text(json.dumps({"planned": 99, "finished": 99}))
    assert N.main(argv) == 0
    m = json.loads(marker.read_text())
    assert (m["planned"], m["finished"], m["stopped"], m["unfinished"], m["unfinished_pairs"]) == (2, 2, False, 0, [])
    assert len(out.read_text().splitlines()) == 2
    assert N.main(argv) == 0                                                               # a restart skips the finished runs and still reports all of them
    m = json.loads(marker.read_text())
    assert (m["planned"], m["finished"], m["stopped"], m["unfinished"]) == (2, 2, False, 0)


def test_the_marker_is_deleted_at_the_start_and_not_left_when_the_tool_refuses(tmp_path, monkeypatch):
    argv, out = write_inputs(tmp_path, ["q1|reader|m|0", "q2|reader|m|0"], [plan_entry("q1")])
    (out.parent / N.MARKER).write_text("{}")
    assert N.main(argv) == 2 and not (out.parent / N.MARKER).exists()


@pytest.mark.parametrize("bad", [None, float("nan"), -1.0, "0.1"])
def test_a_run_without_a_usable_cost_stops_the_arm_and_the_marker_says_so(tmp_path, monkeypatch, capsys, bad):
    argv, out = write_inputs(tmp_path, ["q1|reader|m|0"], [plan_entry("q1")])
    fake_world(monkeypatch, tmp_path, cost=bad)
    assert N.main(argv) == 1 and "STOP cost_missing" in capsys.readouterr().out
    assert json.loads((out.parent / N.MARKER).read_text())["stopped"] is True


def test_the_calls_go_to_the_calls_folder_of_the_run(tmp_path, monkeypatch):
    argv, out = write_inputs(tmp_path, ["q1|reader|m|0"], [plan_entry("q1")])
    fake_world(monkeypatch, tmp_path)
    made = []
    real = C.CallLog
    monkeypatch.setattr(C, "CallLog", lambda path: made.append(path) or real(path))
    assert N.main(argv) == 0
    assert len(made) == 1 and made[0].parent == out.parent / "calls" and made[0].name.startswith("nostate-")


def test_one_calls_folder_covers_the_runner_and_the_nostate_calls(tmp_path):
    """The layout of a run folder: results.jsonl, nostate_results.jsonl, calls/calls-<pid>.jsonl (runner), calls/nostate-<pid>.jsonl (no-state arm); the analysis reads `--calls <folder>/calls`."""
    from evalkit.e6 import guidance_analysis as A
    folder = tmp_path / "e6"
    (folder / "calls").mkdir(parents=True)
    run = lambda key, cond: {"key": key, "condition": cond, "model": "m"}
    row = lambda key: {"t": 1.0, "key": key, "step": 1, "model": "m", "provider": "Relace", "outcome": "ok", "cost": 0.001}
    (folder / "calls" / "calls-11.jsonl").write_text(json.dumps(row("k1")) + "\n" + json.dumps(row("k2")) + "\n")
    (folder / "calls" / "nostate-12.jsonl").write_text(json.dumps(row("k3")) + "\n")
    (folder / "results.jsonl").write_text(json.dumps({"key": "k1", "providers": ["Relace"]}) + "\n")          # a results file beside the calls is not read
    runs, nostate = [run("k1", "filtering"), run("k2", "filtering_guidance")], [run("k3", "filtering_nostate")]
    out = A.check_providers(runs, nostate, A.call_rows(folder / "calls"))
    assert out["filtering_nostate / m"] == {"Relace": 1}
    with pytest.raises(ValueError, match="no call"):
        A.check_providers(runs, nostate, A.call_rows(folder / "calls" / "calls-11.jsonl"))                   # the no-state calls are in the other file of the folder


def scripted_failures(monkeypatch, fails):
    """`fails` maps a qid to the number of attempts that end in model_error before the run answers."""
    real, tries = R.execute, {}

    def execute(run, clients, services):
        rec = real(run, clients, services)
        tries[run["key"]] = tries.get(run["key"], 0) + 1
        if tries[run["key"]] <= fails.get(run["qid"], 0):
            rec.update(stop_reason="model_error", providers=[], answer=None, steps=[{"step": 1, "error": "HTTP 503"}])
        return rec
    monkeypatch.setattr(R, "execute", execute)
    return tries


def test_a_pair_that_ended_in_model_error_is_run_again_and_one_that_fails_twice_ends_the_tool_with_status_1(tmp_path, monkeypatch, capsys):
    argv, out = write_inputs(tmp_path, ["q1|reader|m|0", "q2|reader|m|0", "q3|reader|m|0"], [plan_entry("q1"), plan_entry("q2"), plan_entry("q3")])
    fake_world(monkeypatch, tmp_path)
    tries = scripted_failures(monkeypatch, {"q1": 1, "q2": 2})                           # q1 fails once, q2 fails both attempts, q3 never
    assert N.main(argv) == 1
    assert tries == {"q1|filtering_nostate|reader|m|0": 2, "q2|filtering_nostate|reader|m|0": 2, "q3|filtering_nostate|reader|m|0": 1}
    m = json.loads((out.parent / N.MARKER).read_text())
    assert (m["planned"], m["finished"], m["stopped"], m["unfinished"], m["unfinished_pairs"]) == (3, 2, False, 1, ["q2|reader|m|0"])   # model_error records are not finished
    assert "unfinished" in capsys.readouterr().out
    scripted_failures(monkeypatch, {})                                                    # a restart runs only the pair without a finished record
    assert N.main(argv) == 0
    m = json.loads((out.parent / N.MARKER).read_text())
    assert (m["finished"], m["unfinished"], m["unfinished_pairs"]) == (3, 0, [])


def test_nostate_records_and_marker_carry_the_cap_and_concurrency_and_a_restart_with_a_raised_cap_shows_both(tmp_path, monkeypatch):
    argv, out = write_inputs(tmp_path, ["q1|reader|m|0", "q2|reader|m|0"], [plan_entry("q1"), plan_entry("q2")])
    fake_world(monkeypatch, tmp_path)
    assert N.main(argv) == 0
    recs = [json.loads(l) for l in out.read_text().splitlines()]
    assert all(r["cap_usd"] == 5 and r["concurrency"] == {"workers": 2} for r in recs)
    m = json.loads((out.parent / N.MARKER).read_text())
    assert m["cap_usd"] == 5 and m["concurrency"] == {"workers": 2} and m["cap_usd_seen"] == [5]
    cfgp = tmp_path / "cfg.json"
    cfgp.write_text(json.dumps({**CFG, "cap_usd": 9}))
    argv2 = [*argv[:argv.index("--workers") + 1], "3"]
    argv3 = argv2 + ["--only-keys", str(tmp_path / "k.json")]
    (tmp_path / "k.json").write_text(json.dumps(["q2|filtering_nostate|reader|m|0", "q3|filtering_nostate|reader|m|0"]))
    out.write_text(out.read_text().splitlines()[0] + "\n")                               # q2 has to be run again, under the raised cap and another worker count
    assert N.main(argv2) == 0
    m = json.loads((out.parent / N.MARKER).read_text())
    assert m["cap_usd_seen"] == [5, 9] and m["concurrency_seen"] == [{"workers": 2}, {"workers": 3}] and m["finished"] == 2
