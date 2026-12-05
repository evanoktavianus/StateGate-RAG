"""The request grid's distinct decisions and the 95% upper bound over them (evalkit.decisions).

A distinct decision is one question asked by one person in one situation, whatever the channel: the channel is
not part of the key; the key is the walk sets' (coverage.run).
"""

import json
from pathlib import Path

import pytest

from evalkit import decisions as D
from evalkit import model as model_mod
from evalkit.coverage.run import CoverageRun
from evalkit.paths import generate
from evalkit.report import wilson_upper
from evalkit.run import Run
from evalkit.worlds import load_spec

E1 = Path(__file__).resolve().parents[1] / "eval" / "results" / "runs" / "e1"
CARD1 = "card1_policy_analysis_simple"


def rec(path, index, person, channel, target, leak=False, denial=False, **kw):
    return {"path": path, "index": index, "person": person, "channel": channel, "target": target, "leak": leak, "denial": denial,
            "agree": not leak and not denial, **kw}


# Two walks: w1 at index 0 and w2 at index 0 reach the same situation (s0); w1 at index 1 is another (s1).
WHERE = {("w1", 0): ((), "s0"), ("w2", 0): ((), "s0"), ("w1", 1): ((), "s1")}
PEOPLE = {"ann": ("ann",), "bob": ("bob",)}
KEY = D.key_of("hand", WHERE, PEOPLE)


def hand_grid():
    return [
        # ann at s0: one open on four channels, one find on two, version 1 on two, version 2 on one, one action on one
        rec("w1", 0, "ann", "list", "d"), rec("w1", 0, "ann", "get", "d"), rec("w1", 0, "ann", "tool_list", "d"), rec("w1", 0, "ann", "tool_get", "d"),
        rec("w1", 0, "ann", "keyword", "q"), rec("w1", 0, "ann", "tool_search", "q"),
        rec("w1", 0, "ann", "get_version", "d@1"), rec("w1", 0, "ann", "tool_get_version", "d@1"), rec("w1", 0, "ann", "get_version", "d@2"),
        rec("w1", 0, "ann", "action", "submit"),
        # the same open by ann on the other walk that reaches s0: the same decision
        rec("w2", 0, "ann", "get", "d"),
        # bob at s0: the open, with a wrongful allow on two of its channels
        rec("w1", 0, "bob", "get", "d", leak=True), rec("w1", 0, "bob", "tool_get", "d", leak=True), rec("w1", 0, "bob", "list", "d"),
        # ann at s1: the open and a wrongful denial of the action
        rec("w1", 1, "ann", "get", "d"), rec("w1", 1, "ann", "action", "approve", denial=True),
    ]


def test_the_channel_is_not_part_of_the_key_and_the_same_situation_on_two_walks_is_one_decision():
    c = D.by_group(hand_grid(), KEY)
    # all: ann s0 {open, find, open@1, open@2, action:submit}, bob s0 {open}, ann s1 {open, action:approve}
    assert c["all"]["requests"] == 16 and c["all"]["distinct_decisions"] == 8
    assert c["reads"]["distinct_decisions"] == 6 and c["actions"]["distinct_decisions"] == 2
    # a decision asked on a direct channel and on an agent tool is one in each group and one in reads
    assert c["direct"]["distinct_decisions"] == 6 and c["agent tools"]["distinct_decisions"] == 4
    assert c["direct"]["distinct_decisions"] + c["agent tools"]["distinct_decisions"] > c["reads"]["distinct_decisions"]


def test_a_decision_is_wrong_once_however_many_of_its_requests_are():
    c = D.by_group(hand_grid(), KEY)["all"]
    assert (c["requests_wrongful_allow"], c["decisions_wrongful_allow"]) == (2, 1)
    assert (c["requests_wrongful_denial"], c["decisions_wrongful_denial"]) == (1, 1)
    assert (c["requests_disagreeing"], c["decisions_disagreeing"]) == (3, 2)
    assert c["upper_wrongful_allow_over_decisions"] == wilson_upper(1, 8)


def test_the_bound_over_decisions_is_wider_than_over_requests_and_is_the_wilson_upper_bound():
    ok = [r for r in hand_grid() if r["agree"]]
    c = D.count(ok, KEY)
    assert c["decisions_disagreeing"] == 0 and c["distinct_decisions"] < c["requests"]
    assert c["upper_disagreeing_over_decisions"] > c["upper_disagreeing_over_requests"]
    for n in (8, 105, 210, 8855):
        assert wilson_upper(0, n) == pytest.approx(3.8415 / (n + 3.8415), rel=1e-4)  # the upper end of the two-sided 95% Wilson interval at 0
    assert round(wilson_upper(0, 105), 4) == 0.0353  # the worked example of the counting review: 0/105 is 3.53%


def test_a_disagreement_counts_as_the_grid_counts_it():
    assert D.disagrees(rec("w1", 0, "ann", "get", "d", existence_leak=True))
    assert D.disagrees(rec("w1", 0, "ann", "get", "d", guidance_ok=False))
    assert D.disagrees(rec("w1", 0, "ann", "get", "d", state_ok=False)) and D.disagrees(rec("w1", 0, "ann", "get", "d", text_ok=False))
    assert not D.disagrees(rec("w1", 0, "ann", "get", "d", guidance_ok=None, existence_leak=False))


def test_a_request_off_the_walks_an_unknown_person_or_an_unknown_channel_is_refused():
    for r in (rec("w9", 0, "ann", "get", "d"), rec("w1", 0, "zed", "get", "d"), rec("w1", 0, "ann", "teleport", "d")):
        with pytest.raises(ValueError):
            KEY(r)


def test_pooled_workflows_keep_their_decisions_apart():
    a = D.count(hand_grid(), D.key_of("a", WHERE, PEOPLE))
    b = D.count(hand_grid(), D.key_of("b", WHERE, PEOPLE))
    p = D.pooled([a, b])
    assert p["distinct_decisions"] == 16 and p["requests"] == 32 and p["decisions_wrongful_allow"] == 2


# ── the stored grid of the simple workflow (the same requests and answers as the final grid's) ──
def evidence_key(r):
    """The key of the evidence script that made the stored distinct-decision figures: (state, class, person, channel, target)."""
    return (r["state"], r["class"], r["person"], r["channel"], str(r["target"]))


def evidence_key_without_channel(r):
    return (r["state"], r["class"], r["person"], str(r["target"]))


def test_the_evidence_scripts_numbers_and_the_same_key_without_the_channel():
    """The simple workflow's grid log (882 requests) counted three ways: 238 distinct decisions with the evidence script's key, 91 with its channel
    removed, and 210 with S1's key (the module's). The evidence script's key names the state, not the situation, so it joins points of different
    walks and versions; S1's key is checked against the walk sets' own keys below."""
    recs = json.loads((E1 / f"{CARD1}.json").read_text())["records"]
    assert D.count(recs, evidence_key)["distinct_decisions"] == 238 and len(recs) == 882
    assert D.count(recs, evidence_key_without_channel)["distinct_decisions"] == 91
    c = D.workflow_counts(CARD1, recs)
    assert c["all"]["requests"] == 882 and c["all"]["decisions_disagreeing"] == 0 and c["all"]["distinct_decisions"] == 210
    key = D.key_of(CARD1, *D.grid_points(CARD1))
    seen = {}
    for r in recs:  # within one S1 decision, state, class, person and question never change: the S1 key only splits by situation, never joins
        seen.setdefault(key(r), set()).add(evidence_key_without_channel(r)[:3] + (D.kind_of(r),))
    assert all(len(v) == 1 for v in seen.values())


@pytest.mark.parametrize("workflow", [CARD1, "regulation_single"])
def test_the_grids_decisions_are_the_walk_sets_decisions_on_the_same_walks(workflow):
    """The grid run on its walks and the walk sets' run (coverage.run, which keys each request itself) on the same walks: the same decisions."""
    ps = generate(workflow)
    grid = Run(workflow, http=False, ps=ps).run()
    spec = load_spec(workflow)
    model = model_mod.from_machine(workflow, spec.machine())
    cov = CoverageRun(workflow, spec, model, ps.paths, label="standard", http=False).run()
    theirs = {(k[0], *k[2:]) for k, r in ((r["dkey"], r) for r in cov.records) if not r.get("missing_number")}
    mine = set(D.workflow_counts(workflow, grid.records, ps)["all"]["keys"])
    assert mine and mine == theirs


def test_the_command_and_the_e2_report_print_the_bound_over_decisions(tmp_path, capsys):
    D.main(["--logs", str(E1), "--json", str(tmp_path / "d.json"), CARD1])
    out = json.loads((tmp_path / "d.json").read_text())
    assert out["counts"][CARD1]["all"]["requests"] == 882 and "whatever the channel" in out["definition"]
    assert out["not_counted"] == {} and out["counts"]["all workflows counted"]["all"]["distinct_decisions"] == out["counts"][CARD1]["all"]["distinct_decisions"]
    assert "wrongful allow: decisions" in capsys.readouterr().out


E2 = Path(__file__).resolve().parents[1] / "eval" / "results" / "runs" / "e2"


SHIPPED_OFF_THE_WALKS = "is not on the grid's walks (the log was made on other walks)"


@pytest.mark.parametrize("workflow", D.WORKFLOWS)
def test_a_shipped_grid_log_is_counted_in_full_or_named_as_made_on_other_walks(workflow):
    """A log is counted only on the walks it was made on: every request on a point of them, or the log is refused with the point that is not."""
    from evalkit.report import load

    log = load(E2, f"{workflow}.json")
    try:
        c = D.workflow_counts(workflow, log["records"])
    except ValueError as e:
        assert SHIPPED_OFF_THE_WALKS in str(e)
        return
    assert c["all"]["requests"] == len(log["records"]) and 0 < c["all"]["distinct_decisions"] < c["all"]["requests"]


def test_the_e2_report_completes_and_names_each_log_it_could_not_count(tmp_path):
    from evalkit import report

    report.main(["--e2", "1", "--logs", str(E2), "--md", str(tmp_path / "g.md"), "--json", str(tmp_path / "g.json")])
    md, data = (tmp_path / "g.md").read_text(), json.loads((tmp_path / "g.json").read_text())["distinct_decisions"]
    assert "distinct decisions and the 95% upper bound over them" in md
    assert set(data["counts"]) - {"all workflows counted"} | set(data["not_counted"]) == set(D.WORKFLOWS)
    assert all(wf in md for wf in data["not_counted"])


def test_the_command_exits_with_an_error_when_a_log_is_not_counted(tmp_path):
    log = json.loads((E1 / f"{CARD1}.json").read_text())
    log["records"][0]["path"] = "card1_policy_analysis_simple#999"
    (tmp_path / f"{CARD1}.json").write_text(json.dumps(log))
    with pytest.raises(SystemExit, match="not counted"):
        D.main(["--logs", str(tmp_path), CARD1])
