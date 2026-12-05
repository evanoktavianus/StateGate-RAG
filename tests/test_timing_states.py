"""The refusal timing of every state of every workflow (refusal_timing.run_states, merge_timing): where the documents are placed, which requests each state is
timed on, what the study counts, and the family-wise rule (Holm over the t-test and TOST p-values, with a calibration check on the controls)."""
import json

import pytest

from evalkit import merge_timing as mt
from evalkit import refusal_timing as rt


def test_the_two_modules_name_the_same_workflows():
    assert rt.STATE_WORKFLOWS == mt.STATE_WORKFLOWS and set(rt.STATE_WORKFLOWS) == set(__import__("evalkit.paths", fromlist=["WORKFLOWS"]).WORKFLOWS)


@pytest.mark.parametrize("workflow", mt.STATE_WORKFLOWS)
def test_every_state_that_hides_something_gets_a_document_in_that_state_and_the_states_that_hide_nothing_are_the_merges(workflow):
    first, plan, public = rt.state_plan(workflow)
    assert tuple(public) == mt.NOTHING_HIDDEN.get(workflow, ())
    spec, h, labels = rt.state_world(workflow, plan=(first, plan, public))
    machine = spec.machine()
    assert set(plan) | set(public) | {first} == set(machine.states)  # every state is placed or hides nothing
    for label, (doc, state) in labels.items():
        assert h.world.state_of(doc) == state
    assert set(labels) == set(mt.state_labels(f"states:{workflow}"))
    assert rt.timed_person(h, list(h.world.documents)) == "z_other_org"
    assert all(h.world.readable_version(d, "z_other_org", for_search=True) is None for d in h.world.documents)


def test_the_study_has_the_counts_of_the_amendment():
    study, controls = mt.load_study(), mt.load_controls()
    gap = sum(len(mt.expected_for(w, [e for e in study if (e["world"], e["people_arg"]) == (w, p)])) for w, p in {(e["world"], e["people_arg"]) for e in study})
    ctl = sum(len(mt.expected_for(e["world"], [e])) for e in controls)
    assert gap == 1038 + 12 and ctl == 352 + 24
    per_level = {w: len(mt.expected_for(w, [{"level": "host"}])) for w in (f"states:{x}" for x in mt.STATE_WORKFLOWS)}
    assert sum(per_level.values()) == 519 and per_level["states:card7_official_document"] == 73 and per_level["states:regulation_single"] == 46


def test_a_run_of_the_world_of_every_state_times_exactly_the_cases_the_merge_expects():
    world = "states:card1_policy_analysis_simple"
    got = rt.run(("host",), 2, 1, world=world)
    cases = {k for k, v in got.items() if isinstance(v, dict) and "gap_ms" in v}
    assert cases == mt.expected_for(world, [{"level": "host"}])
    assert all(got[k]["reply"] == (mt.EMPTY if k.split("/")[0] in mt.ANSWERED else mt.NOT_FOUND) for k in cases)
    for control in ("same", "ghost2", "twin"):
        ctl = rt.run(("host", "http"), 2, 1, world=world, control=control)
        assert {k for k, v in ctl.items() if isinstance(v, dict) and "gap_ms" in v} == mt.expected_for(world, [{"control": control}])


def test_a_list_or_search_answered_with_anything_is_not_timed():
    with pytest.raises(RuntimeError, match="not answered with nothing"):
        rt.check_empty(lambda t: {"hits": [{"id": "x"}]} if t == "a" else {"hits": []}, "a", "host", "b")
    assert rt.check_empty(lambda t: {"documents": []}, "a", "host", "b") == mt.EMPTY


def test_the_student_t_tail_holm_and_the_binomial_limit():
    assert 2 * mt.t_upper(2.446912, 6) == pytest.approx(0.05, abs=1e-5)  # the two-sided 5 % point of t with 6 degrees of freedom
    assert mt.t_upper(0.0, 6) == pytest.approx(0.5) and mt.t_upper(-2.446912, 6) == pytest.approx(0.975, abs=1e-5)
    assert mt.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a"}  # 0.01 <= 0.05/3; then 0.03 > 0.05/2 stops
    assert mt.holm({"a": 0.001, "b": 0.02, "c": 0.04}) == {"a", "b", "c"}
    assert mt.binomial_upper_limit(20) == 4  # P(X > 4) = 0.0026 <= 0.01 < P(X > 3) = 0.016 for Binomial(20, 0.05)


def test_the_tost_calls_equal_only_a_tight_gap_inside_the_margin():
    assert mt.p_equivalence([0.01, -0.01, 0.02, 0.0, -0.02, 0.01, 0.0]) < 1e-4
    assert mt.p_equivalence([0.3, 0.31, 0.29, 0.3, 0.32, 0.28, 0.3]) > 0.99
    assert mt.p_equivalence([0.0, 0.4, -0.4, 0.3, -0.3, 0.2, -0.2]) > 0.05  # centred on 0 but too spread to show it
    assert mt.p_difference([2.7, 2.6, 2.8, 2.7, 2.75, 2.65, 2.7]) < 1e-8 and mt.p_difference([0.1, -0.1, 0.2, -0.2, 0.0, 0.1, -0.1]) > 0.5


def _case(gaps):
    gaps = list(gaps)
    return {"gaps_ms": gaps, "gap_ms": sorted(gaps)[len(gaps) // 2], "gap_ci95_ms": [min(gaps), max(gaps)]}


def _merged(cases, control_gaps):
    group = {"rule": {k: mt.reading(v, 0.05, 0.05) for k, v in cases.items()}, **cases}
    controls = {f"open/host/ctl_{i}": _case(g) for i, g in enumerate(control_gaps)}
    return {("w", 3016): group, ("w", 3016, "same"): {"control": "same", **controls}}


QUIET = [[0.01, -0.01, 0.02, 0.0, -0.02, 0.01, -0.005]] * 4 + [[0.02, -0.02, 0.01, -0.01, 0.0, 0.015, -0.01]] * 16


def test_the_family_calls_a_strong_gap_a_difference_a_tight_null_equivalent_and_a_noisy_case_undecided():
    merged = _merged({"act/host/a": _case([2.7, 2.6, 2.8, 2.7, 2.75, 2.65, 2.7]), "open/host/a": _case([0.01, -0.01, 0.02, 0.0, -0.02, 0.01, 0.0]),
                      "upload/host/a": _case([0.0, 0.4, -0.4, 0.3, -0.3, 0.2, -0.2])}, QUIET)
    family = mt.family_rule(merged)
    rule = merged[("w", 3016)]["rule"]
    assert rule["act/host/a"]["verdict"] == mt.VERDICT_YES and rule["open/host/a"]["verdict"] == mt.VERDICT_EQ and rule["upload/host/a"]["verdict"] == mt.VERDICT_NO
    assert family["family_cases"] == 3 and family["calibration"]["calibrated"] and family["holm_differences"] == 1
    text = json.dumps(list(merged.values()))
    assert "no significant" not in text and "no gap detected" not in text


def test_a_case_that_meets_holm_but_not_the_worlds_bar_is_not_a_difference():
    merged = _merged({"act/host/a": _case([0.03, 0.031, 0.029, 0.03, 0.032, 0.028, 0.03])}, QUIET)  # p tiny, but every process gap is below the bar of 0.05 ms
    mt.family_rule(merged)
    rd = merged[("w", 3016)]["rule"]["act/host/a"]
    assert rd["holm_difference"] and not rd["conditions_met"] and rd["verdict"] != mt.VERDICT_YES


def test_holm_counts_the_whole_family_so_a_gap_that_passes_alone_may_not_pass_among_many():
    weak = [0.2, 0.35, 0.1, 0.3, 0.25, 0.4, 0.15]  # p about 1e-3
    alone = _merged({"act/host/a": _case(weak)}, QUIET)
    mt.family_rule(alone)
    many = _merged({"act/host/a": _case(weak), **{f"open/host/n{i}": _case([0.0, 0.4, -0.4, 0.3, -0.3, 0.2, -0.2]) for i in range(2000)}}, QUIET)
    mt.family_rule(many)
    assert alone[("w", 3016)]["rule"]["act/host/a"]["verdict"] == mt.VERDICT_YES and many[("w", 3016)]["rule"]["act/host/a"]["verdict"] == mt.VERDICT_NO


def test_controls_that_are_significant_too_often_stop_every_call():
    loud = [[0.3, 0.31, 0.29, 0.3, 0.32, 0.28, 0.3]] * 10 + QUIET[:10]  # 10 of 20 controls with p < 0.05: above the 99 % limit of 4
    merged = _merged({"act/host/a": _case([2.7, 2.6, 2.8, 2.7, 2.75, 2.65, 2.7]), "open/host/a": _case([0.01, -0.01, 0.02, 0.0, -0.02, 0.01, 0.0])}, loud)
    family = mt.family_rule(merged)
    assert not family["calibration"]["calibrated"] and family["calibration"]["control_p_below_0_05"] == 10
    assert {rd["verdict"] for rd in merged[("w", 3016)]["rule"].values()} == {mt.VERDICT_NO}


@pytest.mark.parametrize("workflow", mt.STATE_WORKFLOWS)
def test_the_histories_are_those_asked_for_and_every_identifier_route_refuses_the_hidden_and_the_missing_document_alike(workflow):
    from docflow.interface_host import NotFoundHere
    from evalkit.run import GHOST

    spec, h, labels = rt.state_world(workflow, 30)
    n = {d: len(h.world.documents[d].timeline.entries) for d in h.world.documents}
    # a document is made with the entries its creation gives (the decoy's count), and the owner then adds versions up to the target
    assert n["h4"] == max(4, n[rt.DECOY]) and n["h50"] == 50 and n["h500"] == 500 and n["h2000"] == 2000
    assert next(iter(h.world.documents)) == rt.DECOY and len(h.world.users) >= 30
    who = rt.timed_person(h, list(h.world.documents))
    machine = spec.machine()
    for label, (doc, state) in labels.items():
        actions, nope = rt.state_routes(machine, state)
        assert nope not in machine.states[state] and (nope in {a for st in machine.states.values() for a in st} or nope == rt.NOT_AN_ACTION)
        for route, (host, http) in rt.identifier_routes(h, who, actions, nope).items():
            assert isinstance(host(doc), NotFoundHere) and isinstance(host(GHOST), NotFoundHere), (workflow, label, route)
            ra, rb = http(doc), http(GHOST)
            assert (ra.status_code, ra.content, sorted(ra.headers.items())) == (rb.status_code, rb.content, sorted(rb.headers.items())) and ra.status_code == 404, (workflow, label, route)


def test_only_card1s_first_state_offers_every_action_and_its_unoffered_request_uses_a_name_no_workflow_has():
    for name in mt.STATE_WORKFLOWS:
        machine = rt.load_spec(name).machine()
        left = {a for st in machine.states.values() for a in st} - set(machine.states[machine.initial])
        assert (not left) == (name == "card1_policy_analysis_simple"), name
    machine = rt.load_spec("card1_policy_analysis_simple").machine()
    assert rt.state_routes(machine, machine.initial)[1] == rt.NOT_AN_ACTION


def test_each_control_of_the_world_of_every_state_compares_what_it_says(monkeypatch):
    seen = []
    real = rt.measure
    monkeypatch.setattr(rt, "measure", lambda call, doc, n, warm=50, other=rt.GHOST, **order: seen.append((doc, other)) or real(call, doc, 1, warm=1, other=other, **order))
    world = "states:card1_policy_analysis_simple"
    for control, want in (("same", {(rt.GHOST, rt.GHOST), (rt.NO_MATCH, rt.NO_MATCH), ("A", "B")}), ("ghost2", {(rt.GHOST2, rt.GHOST), (rt.NO_MATCH2, rt.NO_MATCH)}),
                          ("twin", {("h4", rt.DECOY)})):
        seen.clear()
        rt.run(("host",), 2, 1, world=world, control=control)
        assert set(seen) == want, control
    with pytest.raises(SystemExit):
        rt.run(("host",), 2, 1, world="multistate", control="twin")
