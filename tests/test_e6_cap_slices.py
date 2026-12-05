"""The cap of an E6 run: `cap_usd` is the cost target: when the total spend reaches it every source warns, writes TARGET_PASSED.json and goes on; `cap_slices` are estimates that are reported (a warning) and never stop a source.
Scripted transports and a fake agent only: no model call, no network."""

import gzip
import json
import math
import time
from pathlib import Path

import pytest

from evalkit.e6 import guidance as G
from evalkit.e6 import nostate as N
from evalkit.e6 import runner as R
from evalkit.e6 import spend
from test_e6_judge_spend import Stub, judge_client, rows
from test_e6_reservation import fake_runner
from test_e6_spend import fake_world, nostate_inputs

JUDGES = {n: {"model": "m", "provider": "P", "max_tokens": 1, "reasoning_effort": "low", "temperature": 0, "estimate_usd_per_call": 0.1} for n in ("muse", "glm")}
SLICES = {"runner": 0.35, "nostate": 0.1, "judges": {"muse": 0.325, "glm": 0.225}}       # the sum is 1.0


def config(**over):
    return {"cap_usd": 1.0, "cap_slices": SLICES, "judges": JUDGES, **over}


class Delayed(Stub):
    """A judge service whose calls overlap: every call takes a moment and bills `cost`."""

    def post(self, path, body):
        time.sleep(0.05)
        return super().post(path, body)


# ── the numbers of a configuration ──

def test_the_estimates_of_a_configuration_are_checked_one_by_one_and_their_sum_is_not_limited():
    assert spend.slice_problems(config()) == []
    assert spend.slices_of(config()) == {"runner": 0.35, "nostate": 0.1, "judges": {"muse": 0.325, "glm": 0.225}}
    for slices, text in (({**SLICES, "runner": 0}, "cap_slices.runner"), ({**SLICES, "nostate": True}, "cap_slices.nostate"), ({**SLICES, "judges": {"muse": 0.325}}, "cap_slices.judges.glm"),
                         ({**SLICES, "judges": {**SLICES["judges"], "other": 0.1}}, "cap_slices.judges.other"), ({**SLICES, "runner": float("nan")}, "cap_slices.runner")):
        assert any(text in p for p in spend.slice_problems(config(cap_slices=slices))), (slices, text)
    assert spend.slice_problems({"cap_usd": 1.0, "judges": JUDGES}) == ["cap_slices is missing or not an object"]
    assert spend.slice_problems(config(cap_usd=None)) == ["cap_usd is missing or not a number above 0"]
    big = config(cap_slices={**SLICES, "runner": 9.0})                                        # far above cap_usd: allowed, but warned about
    assert spend.slice_problems(big) == [] and spend.slices_of(big)["runner"] == 9.0
    assert spend.slice_warnings(big) == ["little headroom: the estimates add up to 9.65 USD of a target of 1"]
    assert spend.slice_warnings(config(cap_usd=10.0)) == [] and spend.slice_warnings(config(cap_usd=1.0 / 0.9 - 1e-6)) != [] and spend.slice_warnings(config(cap_usd=1.0 / 0.9 + 0.01)) == []   # the line is 90% of the target


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "eval/evalkit/e6/e6_config.example.json"
SHIPPED = ROOT / "eval/results/runs/e6/guidance"


def shipped_pairs(only_final_questions: bool = True) -> tuple[int, int, int]:
    """(guided pairs, of them in the stratified 200, no-state runs) counted from the shipped answers and no-state runs of the guidance judging, limited to the questions of the final set (`questions.json`, 1,066 questions): a pair is a
    `filtering_guidance` answer (a guided run that holds a guidance item and has a control); the no-state arm runs one run per pair."""
    final = {q["id"] for q in json.loads((ROOT / "eval/data/questions/questions.json").read_text(encoding="utf-8"))}
    strat = set(json.loads((ROOT / "eval/data/questions/stratified200.json").read_text(encoding="utf-8")))
    keep = (lambda qid: qid in final) if only_final_questions else (lambda qid: True)
    with gzip.open(SHIPPED / "answers.jsonl.gz", "rt", encoding="utf-8") as f:
        guided = [json.loads(l) for l in f if '"filtering_guidance"' in l]
    with gzip.open(SHIPPED / "nostate_runs.jsonl.gz", "rt", encoding="utf-8") as f:
        nostate = [json.loads(l) for l in f]
    pairs = {a["pair"]: a["qid"] for a in guided if a["condition"] == "filtering_guidance" and keep(a["qid"])}
    return len(pairs), sum(q in strat for q in pairs.values()), sum(keep(r["qid"]) for r in nostate)


def test_the_template_pins_the_target_the_estimates_and_the_judge_estimates():
    template = json.loads(TEMPLATE.read_text())
    assert template["cap_usd"] == 28 and "TARGET" in template["_cap_usd"] and "twice" not in template["_cap_usd"] and "emergency" not in template["_cap_usd"]
    assert template["judges"]["glm"]["estimate_usd_per_call"] == 0.0001 and template["judges"]["muse"]["estimate_usd_per_call"] == 0.0004
    assert spend.slice_problems(template) == [] and spend.slice_warnings(template) == []
    s = template["cap_slices"]
    assert s == {"runner": 10.9, "nostate": 1.3, "judges": {"muse": 3.0, "glm": 0.9}}
    assert abs(sum([s["runner"], s["nostate"], *s["judges"].values()]) - 16.1) < 1e-9 < template["cap_usd"]


def test_the_pair_counts_come_from_the_shipped_files_and_the_final_questions_only():
    pairs0, pairs_strat, nostate_runs = shipped_pairs()
    assert (pairs0, pairs_strat, nostate_runs) == (3321, 2252, 3321)
    assert shipped_pairs(only_final_questions=False)[0] == pairs0                              # the shipped answers hold questions of the final set only


MAIN, SECOND = "glm_5_3_flash", "deepseek_v4_1_flash_1017"
NOTE_PAIRS0, NOTE_PAIRS_STRAT = 677, 131      # the guided pairs at repeat 0 and those of the stratified questions, as the note of the configuration states them


def up(x: float) -> float:
    """An estimate rounded up to one decimal."""
    return math.ceil(round(x * 10, 9)) / 10


@pytest.fixture(scope="module")
def real_plan_numbers():
    """The numbers of the plan the template configures, as `evalkit.e6.plan` builds it (the real worlds and questions; the repeats on the stratified questions)."""
    from evalkit import retrieval_utility as U
    from evalkit.e6 import plan as P, plan_numbers
    config = json.loads(TEMPLATE.read_text())
    second, repeats = P.models_of(config, TEMPLATE)
    from evalkit import datasha
    if missing := datasha.required_problems():   # the real worlds read the joined vectors
        pytest.skip("the data is not set up: " + "; ".join(missing))
    U.setup()
    plan = P.with_all_repeats(P.build(second), repeats, set(json.loads((ROOT / "eval/data/questions/stratified200.json").read_text())))
    return plan_numbers.numbers(plan, config)


def derived(n: dict, template: dict) -> dict:
    """Every number behind the estimates: the run counts of the plan, the pair counts the note states, and the per-run and per-call costs."""
    pairs0, pairs_strat = NOTE_PAIRS0, NOTE_PAIRS_STRAT
    per_run = {m: spec["estimate_usd_per_run"] for m, spec in template["models"].items()}
    runs_main, runs_second = n[f"e6_plan.models.{MAIN}.n_runs"], n[f"e6_plan.models.{SECOND}.n_runs"]
    guided = n[f"e6_plan.runs.{SECOND}.filtering_guidance.n_first_runs"]                       # the stratified guided runs: the requests that are repeated
    reps_main, runs_per_request = n[f"e6_plan.models.{MAIN}.n_repeats"], n[f"e6_plan.models.{SECOND}.n_runs_per_request"]
    rows_first = pairs0 * 3                                                                    # guided, control, no-state
    calls = rows_first + reps_main * guided * 3 + runs_per_request * guided * 3
    nostate = pairs0 + reps_main * pairs_strat
    runner_usd = runs_main * per_run["z-ai/glm-5.3-flash"] + runs_second * per_run["deepseek/deepseek-v4.1-flash-1017"]
    nostate_usd = (nostate + runs_per_request * pairs_strat) * per_run["z-ai/glm-5.3-flash"]
    return {"pairs0": pairs0, "pairs_strat": pairs_strat, "runs_main": runs_main, "runs_second": runs_second, "guided": guided, "rows_first": rows_first, "calls": calls,
            "nostate": nostate, "runner": runner_usd, "nostate_usd": nostate_usd, "muse": calls * 0.00028, "glm": calls * 0.00008}


def test_the_estimates_follow_from_the_plan(real_plan_numbers):
    """The run counts behind the estimates are the plan's, and each estimate is its sum rounded up."""
    n, template = real_plan_numbers, json.loads(TEMPLATE.read_text())
    d, s = derived(n, template), template["cap_slices"]
    assert (d["runs_main"], d["runs_second"], d["guided"]) == (11007, 3195, 355)
    assert all(n[f"e6_plan.runs.{SECOND}.{c}.n_first_runs"] == 355 for c in ("no_access_control", "filtering", "filtering_guidance"))
    assert n[f"e6_plan.runs.{SECOND}.filtering_guidance.n_runs"] == 355 * n[f"e6_plan.models.{SECOND}.n_runs_per_request"] == 1065
    assert (up(d["runner"]), up(d["nostate_usd"]), up(d["muse"]), up(d["glm"])) == (s["runner"], s["nostate"], s["judges"]["muse"], s["judges"]["glm"])


def test_the_note_states_its_own_arithmetic(real_plan_numbers):
    """The note of the configuration shows every count and sum behind the estimates, from the pair counts it states."""
    n, template = real_plan_numbers, json.loads(TEMPLATE.read_text())
    d, note = derived(n, template), template["_cap_slices"]
    total = sum(up(d[k]) for k in ("runner", "nostate_usd", "muse", "glm"))
    for text in (f"{d['runs_main']:,} runs", f"{d['nostate']:,} no-state runs", f"{d['calls']:,}", f"{d['rows_first']:,}", f"{d['pairs0']} guided pairs",
                 f"{d['pairs_strat']} pairs", "re-judged replies add calls", f"{total:.1f}", f"{d['nostate']:,} x 0.0007", f"{d['calls']:,} x 0.00028",
                 f"{d['calls']:,} x 0.00008"):
        assert text in note, text
    assert "at most" not in note


def test_the_config_sha_leaves_out_the_estimates_and_the_target():
    from evalkit.e6 import runcheck
    base = config()
    assert runcheck.config_sha({**base, "cap_slices": {**SLICES, "runner": 9}, "cap_usd": 60}) == runcheck.config_sha(base) == runcheck.config_sha({k: v for k, v in base.items() if k != "cap_slices"})
    assert runcheck.config_sha({**base, "judges": {}}) != runcheck.config_sha(base)


def test_a_configuration_without_usable_estimates_is_refused_by_the_runner_and_by_the_no_state_arm(tmp_path, capsys):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"cap_usd": 1.0, "keep_answers": True, "judges": JUDGES}))
    with pytest.raises(ValueError, match="cap_slices"):
        R.apply_config({"scripted": False}, cfg)
    argv, folder = nostate_inputs(tmp_path, 2, cap=1.0)
    (tmp_path / "cfg.json").write_text(json.dumps({"cap_usd": 1.0, "keep_answers": True, "models": {"m": {"provider": "Relace"}}, "cap_slices": {"runner": 0.5, "nostate": 0, "judges": {}}}))
    capsys.readouterr()
    assert N.main(argv) == 2 and "cap_slices.nostate" in capsys.readouterr().out and not (folder / "nostate_results.jsonl").exists() and not (folder / N.MARKER).exists()


# ── the spend of each source ──

def test_spent_by_reads_each_source_and_the_target_only_warns(tmp_path, capsys):
    (tmp_path / "results.jsonl").write_text(json.dumps({"key": "k", "cost": 0.2}) + "\n")
    (tmp_path / "nostate_results.jsonl").write_text(json.dumps({"key": "n", "cost": 0.05}) + "\n")
    spend.record_judge_call(tmp_path, "muse", 0.3, "a")
    spend.record_judge_call(tmp_path, "glm", 0.1, "b")
    assert spend.spent_by(tmp_path) == {"runner": 0.2, "nostate": 0.05, "judge:muse": 0.3, "judge:glm": 0.1}
    assert spend.check_slice(tmp_path, "runner", 0.1, 5.0) is None and spend.check_slice(tmp_path, "judge:muse", 0.3, 5.0) is None   # over the estimate (and with calls in flight): no stop without a ceiling
    assert spend.check_slice(tmp_path, "runner", 0.1, 5.0, cap=0.7) is None                                                             # 0.65 spent, the ceiling 0.7
    assert spend.target_marker(tmp_path) == {"projected": spend.target_marker(tmp_path)["projected"]}                                    # 0.65 + 5.0 in flight passes 0.7: projected only
    assert spend.check_slice(tmp_path, "runner", 9.0, 0.0, cap=0.65) is None and spend.check_cap(tmp_path, 0.65) is None             # the total reached it: a warning and the marker, no stop
    m = spend.target_marker(tmp_path)
    assert set(m) == {"projected", "spent"} and m["spent"]["spent"] == 0.65 and m["spent"]["target"] == 0.65 and m["spent"]["source"] == "runner" and "time" in m["spent"]
    assert capsys.readouterr().out.count("WARNING: the spend, 0.6500 USD, has passed the cost target of 0.65 USD") == 1
    assert "above its estimate of 0.1 USD" in spend.estimate_warning(tmp_path, "runner", 0.1) and spend.estimate_warning(tmp_path, "runner", 0.2) is None
    cfg = config(cap_slices={"runner": 0.1, "nostate": 1.0, "judges": {"muse": 1.0, "glm": 0.05}})
    assert [w.split()[1] for w in spend.estimate_warnings(tmp_path, cfg)] == ["runner", "judge:glm"]


def test_a_spend_that_cannot_be_counted_stops_the_source(tmp_path):
    (tmp_path / "results.jsonl").write_text(json.dumps({"key": "k"}) + "\n")
    assert "cannot be counted" in spend.check_slice(tmp_path, "runner", 1.0, 0.0)["detail"]


# ── a source over its estimate goes on and warns; the target only warns ──

def test_a_runner_over_its_estimate_keeps_running_and_warns_once(tmp_path, monkeypatch, capsys):
    slices = {"runner": 0.1, "nostate": 0.1, "judges": {"muse": 0.1, "glm": 0.1}}
    summary, recs = fake_runner(tmp_path, monkeypatch, "fake_slices_a", cost=0.05, n=30, cap=100.0, cap_slices=slices, hold=True)    # 30 x 0.05 = 1.5 against an estimate of 0.1
    text = capsys.readouterr().out
    assert len(recs) == 30 and summary["stop"] is None
    assert text.count("WARNING: the runner has spent more than its estimate of 0.1 USD") == 1


def test_a_no_state_arm_over_its_estimate_keeps_running_and_warns_once(tmp_path, monkeypatch, capsys):
    argv, folder = nostate_inputs(tmp_path, 6, cap=100.0)
    cfg = json.loads((tmp_path / "cfg.json").read_text())
    cfg["cap_slices"] = {"runner": 0.1, "nostate": 0.1, "judges": {}}                           # an estimate of 0.1 against 6 x 0.05
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    fake_world(monkeypatch, 0.05)
    assert N.main(argv) == 0
    recs = [json.loads(l) for l in (folder / "nostate_results.jsonl").read_text().splitlines()]
    assert len(recs) == 6 and capsys.readouterr().out.count("WARNING: the no-state arm has spent more than its estimate of 0.1 USD") == 1


def test_the_target_does_not_stop_the_runner_or_the_judges(tmp_path, monkeypatch, capsys):
    slices = {"runner": 50.0, "nostate": 50.0, "judges": {"muse": 50.0, "glm": 50.0}}
    folder = tmp_path / "out"
    spend.record_judge_call(folder, "muse", 0.15, "a")
    (folder / "nostate_results.jsonl").write_text(json.dumps({"key": "n", "cost": 0.1}) + "\n")
    summary, recs = fake_runner(tmp_path, monkeypatch, "fake_slices_c", cost=0.05, n=20, cap=0.3, cap_slices=slices, hold=True, start=1, max=1)
    assert summary["stop"] is None and len(recs) == 20 and spend.total_spent(folder) >= 0.3         # the total passed the target of 0.3 and the runner went on
    m = spend.target_marker(folder)
    assert m["spent"]["target"] == 0.3 and m["spent"]["spent"] >= 0.3 and m["spent"]["source"] == "runner" and "WARNING: the spend" in capsys.readouterr().out
    other = judge_client(folder, Delayed(cost=0.1), pin=None, name="glm", estimate=0.1)
    rep = G.judge_resumable(rows(3), other, {"q1": "q"}, tmp_path / "v_glm.jsonl", G.cap_check_for(folder, 0.3, "glm", 50.0), workers=1)
    assert rep["judged"] == 3                                                                      # the judge goes on past the target too


