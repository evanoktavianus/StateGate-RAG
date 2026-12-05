"""The numbers of the E6 run list and of the run configuration, under the stable keys of `PLAN_KEYS.md` (no model call, no network).

    python -m evalkit.e6.plan_numbers --plan eval/results/runs/e6/plan.json [--config e6_config.json] [--stratified eval/data/questions/stratified200.json] [--out DIR]

Writes `plan_numbers.json` (`{"numbers": {...}}`) and `plan_numbers.csv` (key,value) into `--out` (default: the folder of the plan). The plan is a list of runs (`evalkit.e6.plan`);
the configuration is the JSON file of `e6_config.example.json`. A setting the configuration does not hold is null with a reason.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ..numbers_out import Numbers, slug, write_csv

ROOT = Path(__file__).resolve().parents[3]
CONDITIONS = ("no_access_control", "filtering", "filtering_guidance")
ROLES = ("reader", "non_reader")
MODEL_SETTINGS = ("provider", "fallback_provider", "max_tokens", "temperature", "seed", "reasoning_effort", "estimate_usd_per_run")
JUDGE_SETTINGS = ("model", "provider", "fallback_provider", "max_tokens", "temperature", "reasoning_effort")
RUN_SETTINGS = ("step_limit", "answer_now", "attempts", "refusal_attempts", "cap_usd", "keep_answers", "answer_now_message_sha256", "system_prompt_sha256")


def model_slug(model: str) -> str:
    return slug(model.split("/")[-1])


def numbers(plan: list[dict], config: dict | None = None, stratified: list[str] | None = None) -> Numbers:
    """The numbers of a plan (a list of run records), of the configuration (or None) and of the stratified question list (or None)."""
    nums = Numbers()
    models = sorted({r["model"] for r in plan})
    nums.put("e6_plan.n_runs", len(plan))
    nums.put("e6_plan.n_questions", len({r["qid"] for r in plan}))
    nums.put("e6_plan.n_models", len(models))
    for m in models:
        rs = [r for r in plan if r["model"] == m]
        nums.put(f"e6_plan.models.{model_slug(m)}.id", m)
        nums.put(f"e6_plan.models.{model_slug(m)}.n_runs", len(rs))
        nums.put(f"e6_plan.models.{model_slug(m)}.n_questions", len({r["qid"] for r in rs}))
        top = max((r.get("repeat", 0) for r in rs), default=0)
        nums.put(f"e6_plan.models.{model_slug(m)}.n_repeats", top)
        nums.put(f"e6_plan.models.{model_slug(m)}.n_runs_per_request", top + 1)
        for cond in CONDITIONS:
            cs = [r for r in rs if r["condition"] == cond]
            nums.put(f"e6_plan.runs.{model_slug(m)}.{cond}.n_runs", len(cs))
            for role in ROLES:
                nums.put(f"e6_plan.runs.{model_slug(m)}.{cond}.n_{role}_runs", sum(r["role"] == role for r in cs))
            nums.put(f"e6_plan.runs.{model_slug(m)}.{cond}.n_first_runs", sum(r.get("repeat", 0) == 0 for r in cs))
    asked = {role: {r["qid"] for r in plan if r["role"] == role} for role in ROLES}
    nums.put("e6_plan.questions.n_with_reader", len(asked["reader"]))
    nums.put("e6_plan.questions.n_with_non_reader", len(asked["non_reader"]))
    nums.put("e6_plan.questions.n_with_both", len(asked["reader"] & asked["non_reader"]))
    nums.put("e6_plan.questions.n_reader_only", len(asked["reader"] - asked["non_reader"]))
    nums.put("e6_plan.questions.n_non_reader_only", len(asked["non_reader"] - asked["reader"]))
    repeats = sorted({r.get("repeat", 0) for r in plan})
    nums.put("e6_plan.repeats.n_repeats", max(repeats) if repeats else 0)
    nums.put("e6_plan.repeats.n_first_runs", sum(r.get("repeat", 0) == 0 for r in plan))
    nums.put("e6_plan.repeats.n_repeat_runs", sum(r.get("repeat", 0) > 0 for r in plan))
    nums.put("e6_plan.repeats.n_questions_repeated", len({r["qid"] for r in plan if r.get("repeat", 0) > 0}))
    for k in repeats:
        nums.put(f"e6_plan.repeats.runs_of_repeat.{k}", sum(r.get("repeat", 0) == k for r in plan))
    main = max(models, key=lambda m: (len({r["qid"] for r in plan if r["model"] == m}), m == "z-ai/glm-5.3-flash")) if models else None      # the model run on the most questions
    second = [m for m in models if m != main]
    nums.put("e6_plan.second_model.id", ", ".join(second) if second else None, "the plan holds only one model")
    sq = {r["qid"] for r in plan if r["model"] in second}
    nums.put("e6_plan.second_model.n_questions", len(sq) if second else None, "the plan holds no second model")
    nums.put("e6_plan.second_model.n_conditions", len({r["condition"] for r in plan if r["model"] in second}) if second else None, "the plan holds no second model")
    nums.put("e6_plan.stratified.n_ids", len(set(stratified)) if stratified is not None else None, "no stratified question list given")
    nums.put("e6_plan.stratified.n_in_plan", len(set(stratified) & {r["qid"] for r in plan}) if stratified is not None else None, "no stratified question list given")
    nums.put("e6_plan.second_model.n_outside_stratified", len(sq - set(stratified)) if second and stratified is not None else None, "no second model or no stratified question list given")
    nums.put("e6_plan.stratified.n_repeated", len({r["qid"] for r in plan if r.get("repeat", 0) > 0} & set(stratified)) if stratified is not None else None, "no stratified question list given")
    for m in models:
        for name in MODEL_SETTINGS:
            put_setting(nums, f"e6_plan.settings.{model_slug(m)}.{name}", config, name, m)
    for name in RUN_SETTINGS:
        put_setting(nums, f"e6_plan.settings.{name}", config, name)
    for judge in sorted({"glm", "muse"} | set((config or {}).get("judges", {}))):
        for name in JUDGE_SETTINGS:
            v = ((config or {}).get("judges", {}).get(judge) or {}).get(name)
            v = ordered(v)
            nums.put(f"e6_plan.settings.judge.{judge}.{name}", v, "no configuration file given" if config is None else "not set in the configuration")
    return nums


def ordered(value):
    """An ordered list of names (the fallback providers) as one text, `A > B`, the order in which they are asked; any other value as it is."""
    return " > ".join(map(str, value)) if isinstance(value, list) else value


def put_setting(nums: Numbers, key: str, config: dict | None, name: str, model: str | None = None) -> None:
    """A setting of one model (the model's own value, else the top-level one) or a top-level setting; null with a reason if the configuration is absent or does not hold it."""
    if config is None:
        nums.put(key, None, "no configuration file given")
        return
    value = config.get("models", {}).get(model, {}).get(name, config.get(name)) if model else config.get(name)
    value = ordered(value)
    nums.put(key, value, "not set in the configuration")


def main(argv: list[str]) -> int:
    args = dict(zip(argv[::2], argv[1::2]))
    plan_path = Path(args["--plan"])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    config = json.loads(Path(args["--config"]).read_text(encoding="utf-8")) if "--config" in args else None
    strat = Path(args.get("--stratified", ROOT / "eval/data/questions/stratified200.json"))
    nums = numbers(plan, config, json.loads(strat.read_text(encoding="utf-8")) if strat.exists() else None)
    out = Path(args.get("--out", plan_path.parent))
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan_numbers.json").write_text(json.dumps({"numbers": nums}, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(out / "plan_numbers.csv", nums)
    print(f"{len(nums)} keys in {out / 'plan_numbers.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
