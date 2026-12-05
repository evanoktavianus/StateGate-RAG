"""The system-mutant harness reads each run's counts from the file the run writes (evalkit.run --counts, evalkit.release_check --json), not
from its printed lines: card 7's grid prints a count of the signatures over the version before the newest before its final count, and the
harness must take the final one."""

from evalkit import system_mutants as M


def test_the_grid_count_of_a_mutant_on_the_workflow_that_signs_is_the_final_one():
    clean, _ = M.run_grid("card7_official_document", None)
    killed, line = M.run_grid("card7_official_document", "stale_decision_cache")
    assert clean == 0 and killed > 0, (clean, killed, line)
    assert line.startswith(f"{killed} disagreements"), line  # the run's own final line says the same count


def test_the_release_check_counts_of_a_mutant_are_read_from_its_results():
    clean = M.run_release("card1_policy_analysis_simple", None)
    found, line, situations, diverged, _ = M.run_release("card1_policy_analysis_simple", "stale_decision_cache")
    assert clean[4]["workflow"] == "card1_policy_analysis_simple" and clean[4]["cases"] > 0 and clean[4]["disagreements"] == 0
    assert clean[0] == 0 and found > 0 and situations > 0 and diverged == 0, (clean, found, line, situations, diverged)
    assert f"{found} disagreements, {situations} situations with a difference" in line, line
