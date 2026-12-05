"""The stable keys of the E6 plan numbers (plan_numbers.json, plan_numbers.csv) and PLAN_KEYS.md that documents every key pattern."""

import csv
import json
import math
from pathlib import Path

import pytest

from evalkit import numbers_out as N
from evalkit.e6 import plan_numbers as P

DOC = Path(P.__file__).with_name("PLAN_KEYS.md")
ROOT = Path(__file__).resolve().parent.parent
MAIN, SECOND = "z-ai/glm-5.3-flash", "qwen/qwen3.7-flash"
CONFIG = {"answer_now": True, "answer_now_message_sha256": "a", "system_prompt_sha256": "b", "cap_usd": 60, "keep_answers": True, "attempts": 3, "refusal_attempts": 6, "reasoning_effort": "medium",
          "step_limit": 8, "judges": {"glm": {"model": "z-ai/glm-5.3-flash", "provider": "Relace", "max_tokens": 1500, "reasoning_effort": "medium", "temperature": 0},
                                       "muse": {"model": "meta/muse-spark-1.3-contributor", "provider": "Meta", "max_tokens": 6000, "reasoning_effort": "medium", "temperature": 0}},
          "models": {SECOND: {"provider": "Alibaba", "max_tokens": 8000, "temperature": 0, "seed": 1, "estimate_usd_per_run": 0.001},
                     MAIN: {"provider": "Relace", "max_tokens": 4000, "temperature": 0, "seed": 1, "estimate_usd_per_run": 0.0016}}}
PLACE = {"glm_5_3_flash": "{model}", "qwen3_7_flash": "{model}", **{c: "{condition}" for c in P.CONDITIONS}, "0": "{repeat}", "1": "{repeat}", "2": "{repeat}", "glm": "{judge}", "muse": "{judge}"}


def run(q, model, cond, role, repeat=0):
    key = f"{q}|{cond}|{role}|{model.split('/')[-1]}" + (f"|r{repeat}" if repeat else "")
    return {"key": key, "qid": q, "condition": cond, "role": role, "model": model, "repeat": repeat}


def synthetic():
    """Main model: 6 questions, three conditions, a reader each and a non-reader for all but q5; second model: the stratified q0, q1, q2 under the same three conditions; two repeats of the main model on q0 and q1 and two of the second model on all three."""
    plan = [run(f"q{i}", MAIN, c, role) for i in range(6) for c in P.CONDITIONS for role in P.ROLES if not (i == 5 and role == "non_reader")]
    plan += [run(f"q{i}", SECOND, c, role) for i in range(3) for c in P.CONDITIONS for role in P.ROLES]
    plan += [{**r, "repeat": k, "key": r["key"] + f"|r{k}"} for k in (1, 2) for r in plan if r["repeat"] == 0 and (r["model"] == SECOND or r["qid"] in ("q0", "q1"))]
    return plan, ["q0", "q1", "q2", "q9"]


def test_the_key_patterns_of_the_numbers_equal_the_patterns_in_the_md():
    plan, strat = synthetic()
    got = N.patterns(P.numbers(plan, CONFIG, strat), PLACE) | N.patterns(P.numbers(plan[:6], None, None), PLACE)
    assert got - N.documented(DOC) == set(), "keys that PLAN_KEYS.md does not list"
    assert N.documented(DOC) - got == set(), "patterns listed in PLAN_KEYS.md that no key has"


def test_the_counts_and_settings_are_those_of_the_plan_and_the_configuration():
    plan, strat = synthetic()
    n = P.numbers(plan, CONFIG, strat)
    assert (n["e6_plan.n_questions"], n["e6_plan.n_models"], n["e6_plan.models.glm_5_3_flash.n_questions"], n["e6_plan.models.qwen3_7_flash.n_questions"]) == (6, 2, 6, 3)
    assert n["e6_plan.runs.glm_5_3_flash.filtering.n_reader_runs"] == 10 and n["e6_plan.runs.glm_5_3_flash.filtering.n_non_reader_runs"] == 9 and n["e6_plan.runs.glm_5_3_flash.filtering.n_first_runs"] == 11
    assert n["e6_plan.runs.qwen3_7_flash.no_access_control.n_runs"] == 18 and n["e6_plan.runs.qwen3_7_flash.filtering.n_runs"] == 18 and n["e6_plan.runs.qwen3_7_flash.filtering.n_first_runs"] == 6
    assert (n["e6_plan.questions.n_with_reader"], n["e6_plan.questions.n_with_non_reader"], n["e6_plan.questions.n_reader_only"], n["e6_plan.questions.n_with_both"]) == (6, 5, 1, 5)
    assert (n["e6_plan.repeats.n_repeats"], n["e6_plan.repeats.n_repeat_runs"], n["e6_plan.repeats.n_questions_repeated"], n["e6_plan.repeats.runs_of_repeat.2"]) == (2, 60, 3, 30)
    assert (n["e6_plan.second_model.id"], n["e6_plan.second_model.n_questions"], n["e6_plan.second_model.n_conditions"], n["e6_plan.second_model.n_outside_stratified"]) == (SECOND, 3, 3, 0)
    assert (n["e6_plan.models.glm_5_3_flash.n_repeats"], n["e6_plan.models.qwen3_7_flash.n_repeats"]) == (2, 2)
    assert (n["e6_plan.models.glm_5_3_flash.n_runs_per_request"], n["e6_plan.models.qwen3_7_flash.n_runs_per_request"]) == (3, 3)
    assert (n["e6_plan.stratified.n_ids"], n["e6_plan.stratified.n_in_plan"], n["e6_plan.stratified.n_repeated"]) == (4, 3, 3)
    assert (n["e6_plan.settings.glm_5_3_flash.max_tokens"], n["e6_plan.settings.qwen3_7_flash.max_tokens"], n["e6_plan.settings.glm_5_3_flash.reasoning_effort"]) == (4000, 8000, "medium")
    assert (n["e6_plan.settings.step_limit"], n["e6_plan.settings.answer_now"], n["e6_plan.settings.glm_5_3_flash.seed"], n["e6_plan.settings.judge.muse.max_tokens"]) == (8, True, 1, 6000)


def test_a_missing_configuration_or_list_gives_null_with_a_reason_and_no_value_is_nan(tmp_path):
    plan, _ = synthetic()
    n = P.numbers(plan[:6], None, None)
    assert n["e6_plan.settings.step_limit"] is None and n["e6_plan.settings.step_limit.reason"] and n["e6_plan.stratified.n_ids"] is None and n["e6_plan.second_model.id"] is None
    n = P.numbers(plan, {**CONFIG, "models": {MAIN: {"provider": "Relace"}}}, None)
    assert n["e6_plan.settings.qwen3_7_flash.seed"] is None and n["e6_plan.settings.qwen3_7_flash.seed.reason"] == "not set in the configuration"
    for k, v in n.items():
        assert v is None or isinstance(v, (bool, int, float, str)) and not (isinstance(v, float) and not math.isfinite(v)), k
        if v is None:
            assert n[k + ".reason"], k


def test_main_writes_json_and_csv_next_to_the_plan(tmp_path):
    plan, strat = synthetic()
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "strat.json").write_text(json.dumps(strat))
    (tmp_path / "cfg.json").write_text(json.dumps(CONFIG))
    assert P.main(["--plan", str(tmp_path / "plan.json"), "--config", str(tmp_path / "cfg.json"), "--stratified", str(tmp_path / "strat.json")]) == 0
    j = json.loads((tmp_path / "plan_numbers.json").read_text())["numbers"]
    assert [r["key"] for r in csv.DictReader((tmp_path / "plan_numbers.csv").open())] == list(j) and j["e6_plan.n_runs"] == len(plan)


def test_the_number_of_runs_of_a_model_is_its_highest_repeat_plus_one_not_the_repeat_count():
    plan = [run("q0", MAIN, "filtering", "reader", r) for r in range(6)] + [run("q0", SECOND, "filtering", "reader", r) for r in range(3)]            # 5 repeats and 2
    n = P.numbers(plan, None, None)
    assert (n["e6_plan.models.glm_5_3_flash.n_repeats"], n["e6_plan.models.glm_5_3_flash.n_runs_per_request"]) == (5, 6)
    assert (n["e6_plan.models.qwen3_7_flash.n_repeats"], n["e6_plan.models.qwen3_7_flash.n_runs_per_request"]) == (2, 3)
    assert n["e6_plan.repeats.n_repeats"] == 5                                                       # over all models: repeats beyond the first run, not a number of runs


def rows_of_doc():
    return {line.split("|")[1].strip().strip("`"): line.split("|") for line in DOC.read_text().splitlines() if line.startswith("| `e6_plan.")}


def test_the_key_of_the_runs_per_condition_counts_first_runs_not_runs_with_repeats():
    rows = rows_of_doc()
    first, with_repeats = rows["e6_plan.runs.{model}.{condition}.n_first_runs"], rows["e6_plan.runs.{model}.{condition}.n_runs"]
    assert "first runs (repeat 0)" in first[2] and "repeats included" not in first[2]
    assert "repeats included" in with_repeats[2] and "n_first_runs" in with_repeats[2]
    plan = [run("q0", SECOND, "filtering", "reader", r) for r in range(3)] + [run("q1", SECOND, "filtering", "reader", r) for r in range(3)]
    n = P.numbers(plan, None, None)
    assert (n["e6_plan.runs.qwen3_7_flash.filtering.n_first_runs"], n["e6_plan.runs.qwen3_7_flash.filtering.n_runs"]) == (2, 6)


def test_the_document_names_the_rule_by_which_the_second_model_is_chosen():
    text = DOC.read_text()
    assert "The main model is the model the plan runs on the most questions" in text and "without the `filtering` condition" not in text
    plan = [run(f"q{i}", MAIN, "filtering", "reader") for i in range(4)] + [run("q0", SECOND, "filtering", "reader"), run("q1", SECOND, "filtering", "reader")]
    assert P.numbers(plan, None, None)["e6_plan.second_model.id"] == SECOND                         # the model run on fewer questions, though it has every condition too
