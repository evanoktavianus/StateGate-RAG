"""`evalkit.system_mutants_added`: the added planted faults put into a copy, their verdicts beside the release attempts, and the walk sets on them."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from evalkit import system_mutants as base
from evalkit import system_mutants_added as sma

ROOT = Path(__file__).resolve().parents[1]
NINE = ["stale_decision_cache", "release_leaves_existing_documents_on_old_version", "skip_who_and_requirement_check", "accept_action_from_any_state",
        "serve_latest_not_version_as_of_state", "action_guard_ignored", "majority_met_by_one_approval", "guidance_kept_with_the_decision", "pooled_keyword_statistics"]


def test_the_nine_reported_faults_are_left_as_they_are_and_the_added_ones_are_apart():
    assert [m[0] for m in base.MUTANTS] == NINE
    names = sma.fault_names()
    assert len(names) == len(set(names)) == 34 and not set(names) & set(NINE)
    assert set(sma.KILL_KINDS) <= set(names) and all(set(k) <= set(__import__("evalkit.release_attempts").release_attempts.KINDS) for k in sma.KILL_KINDS.values())
    assert {n for n, (killers, _) in sma.EXPECTED.items() if "release_attempts" in killers} == set(sma.KILL_KINDS)
    assert set(sma.EXPECTED) == set(names) and set(sma.NEEDS) <= set(names)
    for name, (killers, why) in sma.EXPECTED.items():
        assert set(killers) <= {"grid", "release_check", "release_attempts", "units_asked", "visible_oracle", "round_moves", "walks", "P7", "P7b"} and why, name
        assert killers, name  # every added fault has a check that reaches it
    several = {n: sma.patches(n) for n in names if sma.patches(n) > 1}
    assert several == {"missing_documents_skipped_at_release": 2, "missing_documents_skipped_at_approval": 2,
                       "releaser_right_to_release_not_rechecked": 2}
    for n in several:
        assert "patches" in sma.EXPECTED[n][1].lower(), n  # why it needs more than one is written


@pytest.mark.parametrize("name", sma.fault_names())
def test_every_added_fault_matches_once_at_this_tree_changes_its_file_and_still_compiles(name, tmp_path):
    shutil.copytree(ROOT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    rel = next(m[1] for m in sma.ADDED_MUTANTS if m[0] == name)
    before = (tmp_path / rel).read_text(encoding="utf-8")
    sma.apply(name, tmp_path)
    after = (tmp_path / rel).read_text(encoding="utf-8")
    assert after != before and (ROOT / rel).read_text(encoding="utf-8") == before  # the repository is left alone
    compile(after, rel, "exec")


def test_a_fault_of_several_patches_is_refused_when_one_of_them_does_not_match_once(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\ny = 2\ny = 2\n")
    monkeypatch.setattr(sma, "ADDED_MUTANTS", [("two", "src/a.py", ("x = 1\n", "y = 2\n"), ("x = 3\n", "y = 4\n")),
                                               ("one", "src/a.py", ("x = 1\n",), ("x = 5\n",))])
    with pytest.raises(SystemExit, match="matches 2 times"):
        sma.apply("two", tmp_path)
    sma.apply("one", tmp_path)
    assert (tmp_path / "src" / "a.py").read_text() == "x = 5\ny = 2\ny = 2\n"
    with pytest.raises(KeyError):
        sma.apply("absent", tmp_path)


@pytest.mark.parametrize("a, verdict, by, run", [(3, "killed", ["release_attempts"], "run"), (0, "survived", [], "run"), (-2, "not_run", [], "not_run"),
                                                  (-1, "crashed", [], "crashed")])
def test_the_release_attempts_kill_beside_the_grid_and_a_failed_or_missing_run_is_never_a_kill(a, verdict, by, run):
    row = sma.classify(0, 0, 0, 0, a)
    assert row["verdict"] == verdict and row["killed_by"] == by and row["release_attempts_run"] == run and row["release_attempts_disagreements"] == a


def test_a_grid_kill_and_an_attempts_kill_are_both_named_and_a_failed_attempts_run_makes_a_kill_with_a_crash():
    assert sma.classify(4, 0, 0, 0, 2)["killed_by"] == ["grid", "release_attempts"]
    assert sma.classify(4, 0, 0, 0, -1)["verdict"] == "killed_with_crash"
    gate = base.probe_gate({"P7": "pass", "P7b": "pass"})
    row = sma.classify(0, 0, 0, 0, 1, {"P7": "pass", "P7b": "fail"}, gate)
    assert row["killed_by"] == ["release_attempts", "P7b"] and row["verdict"] == "killed"


def test_a_clean_copy_whose_attempts_disagree_or_crash_is_unreliable_and_one_without_expected_answers_is_not():
    clean = {"grid_disagreements": 0, "release_check_differing_answers": 0, "release_check_differing_situations": 0, "rules_diverged": 0}
    assert sma.clean_is_reliable({**clean, "release_attempts_disagreements": 0})
    assert sma.clean_is_reliable({**clean, "release_attempts_disagreements": -2})
    assert not sma.clean_is_reliable({**clean, "release_attempts_disagreements": 1})
    assert not sma.clean_is_reliable({**clean, "release_attempts_disagreements": -1})


def test_the_summary_counts_the_faults_not_run_apart_and_the_kills_of_the_attempts():
    rows = [{"workflow": "w", "fault": "f1", **sma.classify(0, 0, 0, 0, 2), "unreliable": False},
            {"workflow": "w", "fault": "f2", **sma.classify(3, 0, 0, 0, 1), "unreliable": False},
            {"workflow": "w", "fault": "f3", **sma.classify(0, 0, 0, 0, 0), "unreliable": False},
            {"workflow": "w", "fault": "f4", "verdict": "not_run", "killed_by": [], "unreliable": False}]
    s = sma.tally(rows)
    assert (s["rows"], s["killed"], s["survived"], s["not_run"]) == (4, 2, 1, 1)
    assert s["release_attempts_kills"] == {"only": 1, "also": 1, "faults": ["f1", "f2"]}


def test_the_units_asked_check_kills_beside_the_others_and_its_failed_run_is_a_crash():
    row = sma.classify(0, 0, 0, 0, 0, u=3)
    assert row["killed_by"] == ["units_asked"] and row["verdict"] == "killed" and row["units_asked_disagreements"] == 3
    assert sma.classify(0, 0, 0, 0, 0, u=-1)["verdict"] == "crashed"
    assert sma.classify(2, 0, 0, 0, 1, u=1)["killed_by"] == ["grid", "release_attempts", "units_asked"]
    clean = {"grid_disagreements": 0, "release_check_differing_answers": 0, "release_check_differing_situations": 0, "rules_diverged": 0}
    assert not sma.clean_is_reliable({**clean, "release_attempts_disagreements": 0, "units_asked_disagreements": 1})
    rows = [{"workflow": "w", "fault": "f", **sma.classify(0, 0, 0, 0, 0, u=1), "unreliable": False}]
    assert sma.tally(rows)["units_asked_kills"] == {"only": 1, "also": 0, "faults": ["f"]}


def test_the_attempts_run_without_expected_answers_is_not_run_and_a_failed_one_is_a_failed_run(monkeypatch):
    monkeypatch.setattr(base, "_run", lambda cmd, env, timeout: subprocess.CompletedProcess(cmd, 2, "", ""))
    assert sma.run_attempts("card1_policy_analysis_simple", None)[0] == -2
    monkeypatch.setattr(base, "_run", lambda cmd, env, timeout: subprocess.CompletedProcess(cmd, 1, "", "the reason\n"))
    assert sma.run_attempts("card1_policy_analysis_simple", None)[:2] == (-1, "the reason")


def test_the_file_names_every_fault_with_its_expected_killers(tmp_path):
    record = {"commit": "c" * 40, "source": "test", "dirty": False}
    rows = [{"workflow": "w", "fault": f, **sma.classify(0, 0, 0, 0, 1), "unreliable": False} for f in sma.fault_names()[:2]]
    path = tmp_path / "a.json"
    sma.write_json(str(path), ["w"], sma.fault_names()[:2], rows, {}, record)
    body = json.loads(path.read_text())
    assert body["tool"] == "evalkit.system_mutants_added" and body["faults"] == sma.fault_names()[:2]
    assert body["expected"][body["faults"][0]]["killers"] == sma.EXPECTED[body["faults"][0]][0] and body["summary"]["killed"] == 2


def test_the_walk_sets_run_on_the_added_faults_and_the_nine_are_put_back_afterwards():
    from evalkit.coverage import system_fault

    with sma._added_in_system_fault() as sf:
        assert sf.fault_names() == sma.fault_names()
        assert sf.system_mutants.apply is sma.apply
    assert system_fault.system_mutants is base and system_fault.fault_names() == NINE


def test_the_attempt_kinds_that_killed_a_fault_are_kept_with_the_intended_ones_and_others_are_explained_or_flagged():
    attempts = {"by_kind": {"reload": {"disagreements": 8}, "missing_at_approval": {"disagreements": 8}, "rollback": {"disagreements": 0}},
                "first": [{"kind": "reload", "what": "x"}]}
    k = sma.kill_kinds("reload_runs_last_kept_version", attempts)
    assert k["differing_kinds"] == {"reload": 8, "missing_at_approval": 8} and k["intended_kinds"] == ["reload"]
    assert "restore" in k["other_kinds"]["missing_at_approval"] and k["clean_kill"] and k["release_attempts_first"] == attempts["first"]
    k = sma.kill_kinds("approval_by_the_releaser_accepted", {"by_kind": {"self_approval": {"disagreements": 1}, "dry_run": {"disagreements": 2}}})
    assert k["other_kinds"] == {"dry_run": "not explained"} and not k["clean_kill"]
    assert sma.kill_kinds("approval_by_the_releaser_accepted", None)["differing_kinds"] == {}


def test_the_guidance_fault_differing_in_every_kind_that_releases_v_is_explained():
    by_kind = {k: {"disagreements": 2} for k in (*sma.V_KINDS, "only_guidance")}
    k = sma.kill_kinds("rules_changed_ignores_guidance", {"by_kind": by_kind})
    assert k["clean_kill"] and set(k["other_kinds"]) == set(sma.V_KINDS) and all("guidance alone" in w for w in k["other_kinds"].values())


def test_the_visible_check_kills_beside_the_others_and_its_failed_run_is_a_crash():
    row = sma.classify(0, 0, 0, 0, 0, vis=4)
    assert row["killed_by"] == ["visible_oracle"] and row["verdict"] == "killed" and row["visible_oracle_disagreements"] == 4
    assert sma.classify(0, 0, 0, 0, 0, vis=-1)["verdict"] == "crashed"
    clean = {"grid_disagreements": 0, "release_check_differing_answers": 0, "release_check_differing_situations": 0, "rules_diverged": 0}
    assert not sma.clean_is_reliable({**clean, "visible_oracle_disagreements": 2})


def test_the_round_moves_check_kills_beside_the_others():
    row = sma.classify(0, 0, 0, 0, 0, rm=3)
    assert row["killed_by"] == ["round_moves"] and row["verdict"] == "killed" and sma.classify(0, 0, 0, 0, 0, rm=-1)["verdict"] == "crashed"


def test_the_differences_found_in_other_kinds_on_card7_and_knowledge_asset_are_explained():
    k = sma.kill_kinds("release_compatibility_check_skipped", {"by_kind": {"incompatible": {"disagreements": 1}, "only_transitions": {"disagreements": 1}}})
    assert k["clean_kill"] and "release check" in k["other_kinds"]["only_transitions"]
    by_kind = {x: {"disagreements": 1} for x in ("only_transitions", "blocking_state", "blocking_before_approval_commit")}
    k = sma.kill_kinds("rules_changed_ignores_transitions", {"by_kind": by_kind})
    assert k["clean_kill"] and set(k["other_kinds"]) == {"blocking_state", "blocking_before_approval_commit"}


def test_the_release_attempts_run_on_the_store_asked_for(monkeypatch):
    seen = []

    def run(cmd, env, timeout):
        seen.append(cmd)
        return sma.base.subprocess.CompletedProcess(cmd, 1, "", "stopped for the test")

    monkeypatch.setattr(sma.base, "_run", run)
    sma.run_attempts("card1_policy_analysis_simple", None, "postgres", 4)
    sma.run_attempts("card1_policy_analysis_simple", None)
    assert seen[0][-4:] == ["--repo", "postgres", "--pool", "4"] and seen[1][-2:] == ["--repo", "memory"]
