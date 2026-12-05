"""The second agent model runs under all three conditions and is run 3 times (repeat 0, r1, r2): the plan builder, the gate (conditions of every model, repeats per model from the config), and the no-state arm for a pair of the second model."""

import json

import pytest

from evalkit import retrieval_utility as U
from evalkit.e6 import nostate as N
from evalkit.e6 import plan as P

STRAT = json.loads((P.ROOT / "eval/data/questions/stratified200.json").read_text())[:4]


# ── the plan builder ──

def fake_world(monkeypatch, n=7):
    questions = [{"id": q, "kind": "content", "workflow": "wf", "text": f"text {q}"} for q in [*STRAT, *(f"other{i}" for i in range(n - len(STRAT)))]]
    monkeypatch.setattr(U, "G", {"questions": questions})
    monkeypatch.setattr(P, "askers_for", lambda q: {"state": "s", "reader": {"user": "r", "category": "c"}, "non_reader": {"user": "n", "category": "c"}})
    return questions


def test_the_second_model_runs_all_three_conditions_on_the_stratified_questions(monkeypatch):
    fake_world(monkeypatch)
    runs = P.build("qwen/x")
    second = [r for r in runs if r["model"] == "qwen/x"]
    assert {r["qid"] for r in second} == set(STRAT) and {r["condition"] for r in second} == set(P.CONDITIONS)
    assert len(second) == len(STRAT) * 3 * 2                                              # every question, three conditions, a reader and a non-reader
    assert not hasattr(P, "SECOND_CONDITIONS") and not hasattr(P, "SECOND_REPEATS")


def test_with_all_repeats_gives_each_model_its_own_number_of_repeats():
    base = [{"key": f"{q}|c|reader|{m}", "qid": q, "model": m, "condition": "c", "role": "reader"} for q in ("a", "b") for m in ("main", "second")]
    out = P.with_all_repeats(base, {"main": 5, "second": 2}, {"a"})
    per = {(r["model"], r["repeat"]) for r in out}
    assert {k for k in per if k[0] == "main"} == {("main", i) for i in range(6)} and {k for k in per if k[0] == "second"} == {("second", i) for i in range(3)}
    assert len([r for r in out if r["qid"] == "b" and r["repeat"] > 0]) == 0                  # only the stratified question is repeated
    assert "a|c|reader|second|r2" in {r["key"] for r in out} and "a|c|reader|second|r3" not in {r["key"] for r in out}
    assert P.with_repeats(base, 2, {"a"}, model="main") == P.with_all_repeats(base, {"main": 2}, {"a"})


def write_config(tmp_path, glm=5, qwen=2, **extra):
    models = {P.MAIN_MODEL: {"provider": "P", **({} if glm is None else {"repeats": glm})}, "qwen/x": {"provider": "Q", **({} if qwen is None else {"repeats": qwen})}}
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"models": models, **extra}))
    return path


def test_the_command_reads_the_models_and_their_repeats_only_from_the_config(monkeypatch, tmp_path):
    fake_world(monkeypatch)
    monkeypatch.setattr(U, "setup", lambda: None)
    out = tmp_path / "plan.json"
    P.main(["--config", str(write_config(tmp_path)), "--out", str(out)])
    plan = json.loads(out.read_text())
    per_cond = len(STRAT) * 2                                                                 # the second model's runs of one condition, repeat 0
    assert sum(r["model"] == "qwen/x" for r in plan) == per_cond * 3 * 3                      # three conditions, three runs
    assert {r["repeat"] for r in plan if r["model"] == "qwen/x"} == {0, 1, 2} and {r["repeat"] for r in plan if r["model"] == P.MAIN_MODEL} == set(range(6))
    assert len([r for r in plan if r["model"] == P.MAIN_MODEL]) == 7 * 3 * 2 + len(STRAT) * 3 * 2 * 5
    P.main(["--config", str(write_config(tmp_path, glm=0, qwen=0)), "--out", str(out)])
    assert {r["repeat"] for r in json.loads(out.read_text())} == {0}
    only = tmp_path / "only.json"
    only.write_text(json.dumps({"models": {P.MAIN_MODEL: {"provider": "P", "repeats": 1}}}))
    P.main(["--config", str(only), "--out", str(out)])
    assert {r["model"] for r in json.loads(out.read_text())} == {P.MAIN_MODEL}


def test_the_command_refuses_a_missing_or_bad_repeats_entry_flags_other_than_out_and_config_and_a_missing_config(monkeypatch, tmp_path, capsys):
    fake_world(monkeypatch)
    monkeypatch.setattr(U, "setup", lambda: None)
    out = tmp_path / "plan.json"
    for glm, qwen, who in ((None, 2, P.MAIN_MODEL), (5, None, "qwen/x"), (5, "2", "qwen/x"), (5, -1, "qwen/x"), (True, 2, P.MAIN_MODEL), (5.0, 2, P.MAIN_MODEL)):
        with pytest.raises(SystemExit) as e:
            P.main(["--config", str(write_config(tmp_path, glm=glm, qwen=qwen)), "--out", str(out)])
        text = capsys.readouterr().out
        assert e.value.code == 2 and who in text and "cfg.json" in text and "repeats" in text and not out.exists()
    for argv in (["--config", str(write_config(tmp_path)), "--repeats", "5"], ["--second", "qwen/x", "--out", str(out)], ["--out", str(out)]):
        with pytest.raises(SystemExit) as e:
            P.main(argv)
        assert e.value.code == 2 and not out.exists()
    for text in ('{"models": [1, 2]}', '[1]', '{"models": {"a/x": 5}}', '{"models": {"%s": {"repeats": 1}, "q/y": null}}' % P.MAIN_MODEL, "not json"):      # a config of the wrong shape or an unreadable file: a refusal, not a traceback
        bad = tmp_path / "bad.json"
        bad.write_text(text)
        with pytest.raises(SystemExit) as e:
            P.main(["--config", str(bad), "--out", str(out)])
        assert e.value.code == 2 and capsys.readouterr().out.startswith("refused: ") and not out.exists(), text
    three = tmp_path / "three.json"
    three.write_text(json.dumps({"models": {P.MAIN_MODEL: {"repeats": 0}, "a/x": {"repeats": 0}, "b/y": {"repeats": 0}}}))
    with pytest.raises(SystemExit):
        P.main(["--config", str(three), "--out", str(out)])
    assert "more than one model" in capsys.readouterr().out


def test_two_models_with_the_same_label_are_refused_by_the_builder_and_the_command(monkeypatch, tmp_path, capsys):
    fake_world(monkeypatch)
    monkeypatch.setattr(U, "setup", lambda: None)
    assert P.label_collisions(["x/flash", "y/flash", "z/other"]) == ["x/flash and y/flash share the label 'flash'"] and P.label_collisions(["a/b", "a/c"]) == []
    assert P.label_collisions(["a/qwen3.7-flash", "b/qwen3_7_flash"]) == ["a/qwen3.7-flash and b/qwen3_7_flash share the label 'qwen3_7_flash'"]      # names that differ, one cleaned label
    assert P.label_collisions(["a/Qwen3.7-flash", "b/qwen3_7_flash"]) and P.label_collisions(["a/x", "a/x"]) == []
    monkeypatch.setattr(P, "MAIN_MODEL", "x/flash")
    with pytest.raises(ValueError, match="share the label"):
        P.build("y/flash")
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"models": {"x/flash": {"repeats": 0}, "y/flash": {"repeats": 0}}}))
    with pytest.raises(SystemExit):
        P.main(["--config", str(path), "--out", str(tmp_path / "p.json")])
    assert "share the label" in capsys.readouterr().out


# ── the gate ──


def expected_plan(cfg, strat):
    """The plan `evalkit.e6.plan` builds for the configuration file `cfg`, with the repeats of each model on the stratified questions of `strat`."""
    second, repeats = P.models_of(json.loads(cfg.read_text()), cfg)
    U.setup()
    return P.with_all_repeats(P.build(second), repeats, set(json.loads(strat.read_text())))


def test_the_plan_is_built_with_the_repeats_of_the_config(tmp_path, monkeypatch):
    fake_world(monkeypatch)
    monkeypatch.setattr(U, "setup", lambda: None)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"models": {P.MAIN_MODEL: {"provider": "P", "repeats": 5}, "qwen/x": {"provider": "Q", "repeats": 2}}}))
    strat = tmp_path / "strat.json"
    strat.write_text(json.dumps(STRAT))
    plan = expected_plan(cfg, strat)
    assert {r["repeat"] for r in plan if r["model"] == "qwen/x"} == {0, 1, 2} and {r["repeat"] for r in plan if r["model"] == P.MAIN_MODEL} == set(range(6))
    cfg.write_text(json.dumps({"models": {P.MAIN_MODEL: {"provider": "P", "repeats": 5}, "qwen/x": {"provider": "Q"}}}))          # a model without repeats: no plan is built
    with pytest.raises(ValueError, match="qwen/x.*repeats|repeats.*qwen/x"):
        expected_plan(cfg, strat)


# ── the no-state arm of the second model ──

def test_the_no_state_arm_refuses_a_pair_of_the_second_model_whose_control_is_not_in_the_plan():
    plan = [{"key": f"q0|filtering|reader|m|0", "qid": "q0", "condition": "filtering", "role": "reader", "model": "m", "repeat": 0}]
    asked = [{"pair": "q0|reader|m|0"}, {"pair": "q0|reader|q|0"}]                           # the no-state arm is asked for the second model's pair, whose control is not in the plan
    refused = N.refusal(N.runs_of(asked, plan), asked)
    assert refused and "q0|reader|q|0" in refused
