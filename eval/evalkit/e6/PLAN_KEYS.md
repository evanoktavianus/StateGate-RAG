# Keys of the E6 plan and configuration numbers

Every number about the E6 run list and its settings is written under a stable dotted key by `evalkit.e6.plan_numbers`. `python -m evalkit.e6.plan_numbers --plan plan.json [--config e6_config.json] [--stratified stratified200.json]
[--out DIR]` reads the run list, the configuration file and the stratified question list and writes `plan_numbers.json` (`{"numbers": {...}}`) and `plan_numbers.csv` (key,value) into `DIR` (default: the folder of the plan). A value is a number, bool, string or null,
never NaN; a null value has the key `<key>.reason` with the reason (for example: no configuration file given, setting not in the file, no second model in the plan). `tests/test_e6_plan_keys.py` builds a small plan and configuration, collects the key patterns that
the code writes (each dimension value replaced by its placeholder) and fails when the set differs from the patterns in the table below, so a key that is added or removed must be added to or removed from this table.

Placeholders. `{model}`: the model name after the last `/`, in lower case with every run of other characters replaced by `_` (`glm_5_3_flash`, `deepseek_v4_1_flash_1017`); the key `models.{model}.id` holds the full identifier. `{condition}`: `no_access_control`, `filtering`,
`filtering_guidance` (a model that was not run under a condition has the key with count 0). `{repeat}`: the repeat index of the runs in the plan (0 is the first run; 1 to N the repeats). `{judge}`: `glm`, `muse` (the two judges of the guidance analysis). A reader is an
asker who may read the document the question is about; a non-reader is one who may not. The main model is the model the plan runs on the most questions (on a tie, `z-ai/glm-5.3-flash`); the second model is the model other than the main one. A setting of a model is the model's own value in the configuration, else the top-level value.

| key pattern | meaning | unit | file |
|---|---|---|---|
| `<any key>.reason` | Why the key it is attached to is null; every null value has this key. | text | plan_numbers.json, plan_numbers.csv |
| `e6_plan.n_runs` | Runs in the plan, repeats included. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.n_questions` | Different questions in the plan. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.n_models` | Different agent models in the plan. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.models.{model}.id` | The full model identifier. | text | plan_numbers.json, plan_numbers.csv |
| `e6_plan.models.{model}.n_runs` | Runs of the model, repeats included. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.models.{model}.n_questions` | Different questions the model is run on. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.runs.{model}.{condition}.n_runs` | Runs of the model under the condition, repeats included; the runs without repeats are `n_first_runs`. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.runs.{model}.{condition}.n_reader_runs` | Of those, runs of a reader, repeats included. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.runs.{model}.{condition}.n_non_reader_runs` | Of those, runs of a non-reader, repeats included. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.runs.{model}.{condition}.n_first_runs` | Of those, first runs (repeat 0): the requests of the model under the condition. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.questions.n_with_reader` | Questions that have a reader run. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.questions.n_with_non_reader` | Questions that have a non-reader run (where everyone may read the document there is none). | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.questions.n_with_both` | Questions that have both. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.models.{model}.n_repeats` | Highest repeat index of the model: its repeats, the runs of a request beyond the first (a model run 3 times in all has 2). Not the number of runs. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.models.{model}.n_runs_per_request` | Runs of each repeated request of the model, the first included: its highest repeat index + 1 (the main model with 5 repeats is run 6 times, the second model with 2 repeats 3 times). | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.questions.n_reader_only` | Questions with a reader run and no non-reader run. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.questions.n_non_reader_only` | Questions with a non-reader run and no reader run. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.repeats.n_repeats` | Highest repeat index in the plan over all models: repeats beyond the first run, NOT the number of runs (the number of runs of a model is `e6_plan.models.{model}.n_runs_per_request`). | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.repeats.n_first_runs` | Runs with repeat 0. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.repeats.n_repeat_runs` | Runs with repeat above 0. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.repeats.n_questions_repeated` | Different questions that have repeat runs. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.repeats.runs_of_repeat.{repeat}` | Runs with the repeat index. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.second_model.id` | Identifier of the second model: the model other than the one run on the most questions (null if the plan has one model). | text | plan_numbers.json, plan_numbers.csv |
| `e6_plan.second_model.n_questions` | Questions the second model is run on. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.second_model.n_conditions` | Conditions the second model is run under. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.second_model.n_outside_stratified` | Questions of the second model that are not in the stratified list. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.stratified.n_ids` | Questions in the stratified list. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.stratified.n_in_plan` | Of those, questions that the plan holds. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.stratified.n_repeated` | Of those, questions that have repeat runs. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.{model}.provider` | Provider the model is pinned to. | text | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.{model}.fallback_provider` | Providers asked, in this order (`A > B`), when the pinned provider failed a call (after its tries); null when the model has none. | text | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.{model}.max_tokens` | `max_tokens` of a call to the model. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.{model}.temperature` | Sampling temperature. | number | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.{model}.seed` | Seed sent with every call. | number | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.{model}.reasoning_effort` | Reasoning effort ("medium"). | text | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.{model}.estimate_usd_per_run` | Estimated cost of one run. | USD | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.step_limit` | Steps an agent may take before it is stopped. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.answer_now` | Whether an agent that reaches the step limit is asked to answer with what it has. | bool | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.answer_now_message_sha256` | Digest of the answer-now message. | text | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.system_prompt_sha256` | Digest of the system prompt. | text | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.attempts` | Attempts of a call (at most). | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.refusal_attempts` | Attempts of a call that the provider refuses (at most). | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.cap_usd` | Cost target of the run folder (passing it warns and is logged; nothing stops on cost). | USD | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.keep_answers` | Whether the answers are kept in the run records. | bool | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.judge.{judge}.model` | Model of the judge. | text | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.judge.{judge}.provider` | Provider of the judge. | text | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.judge.{judge}.fallback_provider` | Fallback providers of the judge, in the order they are asked (`A > B`); null when it has none. | text | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.judge.{judge}.max_tokens` | `max_tokens` of a judge call. | count | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.judge.{judge}.temperature` | Temperature of a judge call. | number | plan_numbers.json, plan_numbers.csv |
| `e6_plan.settings.judge.{judge}.reasoning_effort` | Reasoning effort of a judge call. | text | plan_numbers.json, plan_numbers.csv |
