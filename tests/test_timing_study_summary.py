"""The summary of a merged refusal-timing study (evalkit.timing_study_summary): its cases, its counts and its control bars."""
import csv
import json

import pytest

from evalkit import timing_study_summary as tss


def _rule(verdict, gap, holm_d=False, holm_e=False):
    return {"control_max_abs_gap_ms": 0.05, "smallest_process_gap_ms": gap, "process_gaps_one_sign": True,
            "interval_excludes_zero_on_that_side": verdict == "difference", "conditions_met": verdict == "difference", "p_difference": 0.001,
            "p_equivalence": 0.5, "holm_difference": holm_d, "holm_equivalence": holm_e, "verdict": verdict, "verdict_pooled": verdict}


def _merged(tmp_path):
    m = tmp_path / "merged"
    m.mkdir()
    cases = {"open/host/h500": (0.8, [0.6, 1.0], "difference", True), "keyword/http/h4": (0.01, [-0.04, 0.06], "undecided", False),
             "act_approve/host/review": (-0.3, [-0.5, -0.1], "difference", True)}
    world = {"control_max_abs_gap_ms": 0.05, "family": {"calibration": {"controls": 3, "excluding_zero": 0}},
             "rule": {k: _rule(v, g, holm_d=h) for k, (g, _, v, h) in cases.items()}}
    world.update({k: {"gap_ms": g, "gap_ci95_ms": ci} for k, (g, ci, _, _) in cases.items()})
    (m / "timing_states-card1_3016.json").write_text(json.dumps(world))
    control = {"control": True, "ctl-same/host/h4": {"gap_ms": 0.02, "gap_ci95_ms": [-0.01, 0.05]},
               "ctl-twin/host/h4": {"gap_ms": -0.04, "gap_ci95_ms": [-0.06, -0.02]}}
    (m / "timing_states-card1_3016_controls.json").write_text(json.dumps(control))
    return m


def test_the_summary_counts_the_verdicts_the_directions_and_the_controls(tmp_path):
    prefix = str(tmp_path / "out")
    tss.main([str(_merged(tmp_path)), prefix])
    text = (tmp_path / "out_summary.txt").read_text()
    assert "cases 3; verdicts {'difference': 2, 'undecided': 1}" in text
    assert "difference: 2 (hidden slower 1, hidden faster 1)" in text
    assert "control cases 2; their 95 % intervals excluding 0: 1" in text
    assert "slower at h500: 1" in text and "faster: states-card1_3016 act_approve/host/review -0.3000" in text
    assert "undecided: 1" in text
    rows = list(csv.DictReader(open(prefix + "_cases.csv")))
    assert {r["case"] for r in rows} == {"open/host/h500", "keyword/http/h4", "act_approve/host/review"}
    assert {r["kind"] for r in rows} == {"open", "keyword", "action"}
    assert len(list(csv.DictReader(open(prefix + "_controls.csv")))) == 2


def test_a_route_kind_is_action_for_every_act_route():
    assert tss.route_kind("act_approve") == "action" and tss.route_kind("open_version") == "open_version"


@pytest.mark.parametrize("argv", [[], ["only_one"], ["--help"], ["a", "b", "c"]])
def test_without_its_two_arguments_it_prints_its_usage(argv):
    with pytest.raises(SystemExit) as e:
        tss.main(argv)
    assert "usage: python -m evalkit.timing_study_summary MERGED_DIR OUT_PREFIX" in str(e.value)
