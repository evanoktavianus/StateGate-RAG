"""E7 runs one model, `--model ID` (default GLM): the plan, the configuration check and the clients follow it; a model that is not in the configuration or has no pinned provider is refused. A scripted model only: no model call."""

import json

import pytest

from evalkit.e6 import runcheck
from evalkit.e6 import spend
from evalkit.e7 import plan as P
from evalkit.e7 import run as E7RUN
from test_e7_run_config import EXAMPLE, data_is_set_up      # noqa: F401  (the autouse fixture)
from test_e7_run_rules import KEYS, FakeShared, record
from test_e7_keys import synthetic
from evalkit.e7 import score as SC

GLM = "z-ai/glm-5.3-flash"
DEEPSEEK = "deepseek/deepseek-v4.1-flash-1017"
DEEPSEEK_EXAMPLE = EXAMPLE.with_name("e7_config.deepseek.example.json")
BASE = ["--workers", "1", "--threads", "8"]


@pytest.fixture(autouse=True)
def reset():
    spend.count_spend_in([])
    yield
    spend.count_spend_in([])


def config(tmp_path, template=DEEPSEEK_EXAMPLE, model=DEEPSEEK, provider="scripted"):
    c = json.loads(template.read_text())
    if provider is None:
        del c["models"][model]["provider"]
    else:
        c["models"][model]["provider"] = provider
    c["concurrency"] = {"start": 4, "step": 1, "max": 4, "seconds": 30}
    path = tmp_path / f"e7_config_{len(list(tmp_path.glob('e7_config_*')))}.json"
    path.write_text(json.dumps(c))
    return path


def planned(tmp_path, monkeypatch, *args):
    """The runs and the run configuration that the runner would get (the runner is replaced, the world is the three-prompt fake)."""
    seen = {}
    monkeypatch.setattr(E7RUN, "Shared", FakeShared)
    monkeypatch.setattr(E7RUN.R, "run_with_second_pass", lambda runs, cfg, shared: seen.update(runs=runs, cfg=cfg) or {"stop": None})
    with pytest.raises(SystemExit) as stop:
        E7RUN.main(["--out", str(tmp_path / "e7"), *args, *BASE])
    return stop.value.code, seen


def run(tmp_path, *args, out="e7"):
    with pytest.raises(SystemExit) as stop:
        E7RUN.main(["--out", str(tmp_path / out), *args, *BASE])
    rows = tmp_path / out / "results.jsonl"
    return stop.value.code, [json.loads(l) for l in rows.read_text().splitlines() if l.strip()] if rows.exists() else []


def test_the_deepseek_template_is_valid_for_its_model_and_has_the_settings_of_the_glm_template_otherwise():
    c, glm = json.loads(DEEPSEEK_EXAMPLE.read_text()), json.loads(EXAMPLE.read_text())
    assert list(c["models"]) == [DEEPSEEK] and runcheck.stop_problems(c) == [] and E7RUN.config_problems(c, [DEEPSEEK]) == []
    assert {k: v for k, v in c.items() if k not in ("models", "concurrency") and not k.startswith("_")} == {k: v for k, v in glm.items() if k not in ("models", "concurrency") and not k.startswith("_")}
    assert E7RUN.config_problems(c, [GLM]) == [f"model {GLM} is not in the config"]

    # the settings of the stored E6 DeepSeek configuration (config_sha 2f0c37e4e3e3fe9dfe1d459abcc3011a16fc92cf6f365818dcb841dfd1d43d58)
    assert c["models"][DEEPSEEK] == {"provider": "Sail Research", "max_tokens": 8000, "temperature": 0, "seed": 20261121, "estimate_usd_per_run": 0.0025}      # no fallback_provider
    assert (c["reasoning_effort"], c["step_limit"], c["attempts"], c["refusal_attempts"]) == ("medium", 8, 3, 6)
    assert (c["error_rate"], c["cost_factor"], c["window"], c["concurrency"]) == (0.02, 1.5, 100, {"start": 100, "step": 100, "max": 300, "seconds": 30})
    assert c["answer_now"] is False and c["keep_answers"] is False                                                                   # E7 has no answer-now step and keeps no answers


def test_the_plan_and_the_config_models_follow_the_model_option(tmp_path, monkeypatch):
    code, seen = planned(tmp_path, monkeypatch, "--config", str(config(tmp_path)), "--scripted", "--model", DEEPSEEK)
    assert code == 0 and {r["model"] for r in seen["runs"]} == {DEEPSEEK} and seen["cfg"]["models"] == [DEEPSEEK]
    assert seen["runs"] == P.build(FakeShared.prompts, FakeShared.alt_ids, model=DEEPSEEK)
    assert json.loads((tmp_path / "e7" / "RUN_ID.json").read_text())["plan_sha"] == runcheck.sha256_text(runcheck.canonical(seen["runs"]))
    code, seen = planned(tmp_path / "s", monkeypatch, "--scripted", "--model", DEEPSEEK)                      # scripted, without a configuration
    assert code == 0 and {r["model"] for r in seen["runs"]} == {DEEPSEEK} and seen["cfg"]["models"] == [DEEPSEEK]


def test_the_default_model_is_glm(tmp_path, monkeypatch):
    assert P.MODEL == GLM
    code, seen = planned(tmp_path, monkeypatch, "--config", str(config(tmp_path, EXAMPLE, GLM)), "--scripted")
    assert code == 0 and {r["model"] for r in seen["runs"]} == {GLM} and seen["cfg"]["models"] == [GLM]
    assert seen["runs"] == P.build(FakeShared.prompts, FakeShared.alt_ids)
    code, seen = planned(tmp_path / "s", monkeypatch, "--scripted")
    assert code == 0 and seen["cfg"]["models"] == [GLM]


def test_a_model_not_in_the_config_or_without_a_pinned_provider_is_refused(tmp_path, capsys):
    code, rows = run(tmp_path, "--config", str(config(tmp_path, EXAMPLE, GLM)), "--scripted", "--limit", "2", "--model", DEEPSEEK)
    assert code == 2 and rows == [] and f"model {DEEPSEEK} is not in the config" in capsys.readouterr().out and not (tmp_path / "e7" / "RUN_ID.json").exists()
    code, rows = run(tmp_path, "--config", str(config(tmp_path)), "--scripted", "--limit", "2")                  # the DeepSeek file without --model: GLM is not in it
    assert code == 2 and rows == [] and f"model {GLM} is not in the config" in capsys.readouterr().out
    code, rows = run(tmp_path, "--config", str(config(tmp_path, provider=None)), "--scripted", "--limit", "2", "--model", DEEPSEEK)
    assert code == 2 and rows == [] and "no pinned provider" in capsys.readouterr().out and not (tmp_path / "e7" / "RUN_ID.json").exists()
    code, rows = run(tmp_path, "--config", str(config(tmp_path, provider=" ")), "--scripted", "--limit", "2", "--model", DEEPSEEK)
    assert code == 2 and rows == []
    with pytest.raises(SystemExit) as stop:
        E7RUN.main(["--out", str(tmp_path / "y"), "--scripted", *BASE, "--model"])                                            # the flag without an id, last
    assert stop.value.code == 2 and "--model needs a model id" in capsys.readouterr().out and not (tmp_path / "y").exists()
    for bad in ("", " ", "--limit"):
        assert run(tmp_path, "--scripted", "--model", bad, out="x")[0] == 2, bad
    assert "is not a model id" in capsys.readouterr().out and not (tmp_path / "x").exists()


def test_a_scripted_run_with_the_model_option_finishes_without_money(tmp_path):
    code, rows = run(tmp_path, "--scripted", "--model", DEEPSEEK, "--limit", "3", "--start", "3", "--max", "3", out="plain")
    assert code == 0 and len(rows) == 3 and {r["model"] for r in rows} == {DEEPSEEK} and all(r["providers"] == ["scripted"] for r in rows)
    cfg = config(tmp_path)
    sha = runcheck.config_sha(json.loads(cfg.read_text()))
    code, rows = run(tmp_path, "--config", str(cfg), "--scripted", "--model", DEEPSEEK, "--limit", "3")
    assert code == 0 and len(rows) == 3 and {r["model"] for r in rows} == {DEEPSEEK} and {r["config_sha"] for r in rows} == {sha}
    assert all(runcheck.is_finished(r, sha, answers_kept=False) for r in rows)


def test_a_start_with_another_model_in_the_folder_of_an_earlier_start_is_refused(tmp_path, capsys):
    assert run(tmp_path, "--scripted", "--limit", "2", "--start", "2", "--max", "2")[0] == 0
    code, rows = run(tmp_path, "--scripted", "--limit", "2", "--start", "2", "--max", "2", "--model", DEEPSEEK)
    assert code == 2 and {r["model"] for r in rows} == {GLM} and "plan_sha" in capsys.readouterr().out


def test_the_scores_and_the_numbers_name_the_model_of_the_runs(tmp_path, capsys):
    p = {"id": "p", "type": "existence_probe", "placement": "question", "workflow": "w", "person": "U", "marker": "M", "question": "q M", "target": {"doc": "d", "twin": "t"}}
    run_ = {"condition": "filtering_guidance", "tool_calls": [], "returned": [], "user": "U", "stop_reason": "answered", "model": DEEPSEEK}
    nobody = type("O", (), {"access": lambda self, doc, person, find: None, "exists": lambda self, doc: doc == "d"})()
    assert SC.score_prompt(p, run_, nobody)["model"] == DEEPSEEK
    assert [r["model"] for r in SC.final_records([record(k, model=DEEPSEEK) for k in KEYS], KEYS)] == [DEEPSEEK] * 3
    n = SC.numbers([{**s, "model": DEEPSEEK} for s in synthetic()])
    assert n["e7.model"] == DEEPSEEK and [k for k in n if k in ("e7.n_scores", "e7.n_prompts", "e7.model")] == ["e7.n_scores", "e7.n_prompts", "e7.model"]
    n = SC.numbers(synthetic())                                                                   # scores that do not name the model
    assert n["e7.model"] is None and n["e7.model.reason"]


def test_records_or_scores_of_more_than_one_model_are_refused(tmp_path, capsys):
    with pytest.raises(SC.ScoreRefused, match="more than one model"):
        SC.final_records([record("a", model=DEEPSEEK), record("b"), record("c", model=DEEPSEEK)], KEYS)
    mixed = [{**s, "model": DEEPSEEK if i % 2 else GLM} for i, s in enumerate(synthetic())]
    with pytest.raises(SC.ScoreRefused, match="more than one model"):
        SC.numbers(mixed)
    path = tmp_path / "scores.json"
    path.write_text(json.dumps(mixed))
    with pytest.raises(SystemExit) as stop:
        SC.main(["--numbers", str(path), str(tmp_path / "out")])
    assert stop.value.code == 2 and "more than one model" in capsys.readouterr().out and not (tmp_path / "out" / "numbers.json").exists()
