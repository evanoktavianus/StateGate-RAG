"""The repeat option of the E6 plan: more runs of the same requests, with their own keys."""

from evalkit.e6 import plan

BASE = [{"key": f"{q}|{c}|reader|{m}", "qid": q, "condition": c, "role": "reader", "model": f"x/{m}"} for q in ("q1", "q2", "q3") for c in ("filtering", "filtering_guidance") for m in ("main", "second")]


def test_repeats_add_runs_of_the_main_model_for_the_chosen_questions_only():
    out = plan.with_repeats(BASE, 3, {"q1", "q2"}, model="x/main")
    assert len(out) == len(BASE) + 3 * (2 * 2)                                           # 2 questions x 2 conditions of the main model, 3 repeats
    assert len({r["key"] for r in out}) == len(out)                                      # every key is new
    assert all(r["repeat"] == 0 for r in out[: len(BASE)]) and sorted({r["repeat"] for r in out}) == [0, 1, 2, 3]
    extra = out[len(BASE):]
    assert all(r["model"] == "x/main" and r["qid"] in {"q1", "q2"} and r["key"].endswith(f"|r{r['repeat']}") for r in extra)
    assert {(r["qid"], r["condition"], r["role"], r["model"]) for r in extra} == {(r["qid"], r["condition"], r["role"], r["model"]) for r in BASE if r["model"] == "x/main" and r["qid"] in {"q1", "q2"}}


def test_no_repeats_leaves_the_plan_as_it_is_apart_from_the_repeat_field():
    out = plan.with_repeats(BASE, 0, {"q1"}, model="x/main")
    assert [{k: v for k, v in r.items() if k != "repeat"} for r in out] == BASE and all(r["repeat"] == 0 for r in out)
