"""The tables of the workflow-file mutants (evalkit.mutation_tables): one row per mutant with each equivalence claim and its reason, and the scores; from a
results file and the shipped claims."""

import copy
import csv
import io
import json
from pathlib import Path

import pytest

from evalkit import mutation_tables as T

FIX = Path(__file__).parent / "fixtures" / "mutation_tables"
FILES = ("mutants.csv", "mutation_scores.csv")


@pytest.fixture(scope="module")
def results():
    return T.read_csv(FIX / "results.csv")


@pytest.fixture(scope="module")
def claims():
    return T.read_csv(T.FOLDER / "equivalence.csv")


@pytest.fixture(scope="module")
def made(results):
    """The generators' mutants of every workflow of the results, made once for the module."""
    return {wf: T.generated(wf, T.WORKFLOWS_DIR) for wf in sorted({r["workflow"] for r in results})}


def gens(made):
    return lambda wf, d: made[wf]


def test_the_results_and_the_claims_give_the_two_tables_byte_for_byte(results, claims, made):
    t = T.tables(results, claims, generators=gens(made))
    for name in FILES:
        assert t[name] == (FIX / name).read_text(encoding="utf-8"), name
    assert len(t["mutants.csv"].splitlines()) == 1035 and len(t["mutants.csv"].splitlines()[0].split(",")) == 12
    assert t["mutation_scores.csv"].splitlines()[-1].startswith("all,all,1034,817,33,20,870,164,")
    claimed = [r["claimed_equivalent"] for r in csv.DictReader(io.StringIO(t["mutants.csv"]))]
    assert claimed.count("yes") == 164 and claimed.count("no") == 870 and set(t) == {"mutants.csv", "mutation_scores.csv"}


def test_the_shipped_tables_are_those_the_command_writes_from_the_shipped_results(claims):
    t = T.tables(T.read_csv(T.FOLDER / "results.csv"), claims)
    assert t["mutants.csv"] == (T.FOLDER / "mutants.csv").read_text(encoding="utf-8")


def test_the_reported_counts_are_those_of_the_score_table(claims):
    """eval/results/mutation.json holds, per set and workflow, the counts of the score table the command makes from the shipped results."""
    t = T.tables(T.read_csv(T.FOLDER / "results.csv"), claims)
    reported = json.loads((T.ROOT / "eval" / "results" / "mutation.json").read_text(encoding="utf-8"))["results"]
    rows = list(csv.DictReader(io.StringIO(t["mutation_scores.csv"])))
    assert len(rows) == 42
    for r in rows:
        g = reported["all sets" if r["set"] == "all" else r["set"]]["all workflows" if r["workflow"] == "all" else r["workflow"]]   # the totals are named as in the other studies
        got = {k: g[k]["value"] if k in g else 0 for k in ("mutants", "killed_by_request_grid", "killed_by_walk_sets", "killed_by_added_checks", "killed",
                                                          "claimed_equivalent")}
        want = {"mutants": r["mutants"], "killed_by_request_grid": r["killed_by_request_grid"], "killed_by_walk_sets": r["killed_by_walk_sets"],
                "killed_by_added_checks": r["killed_by_added_checks"], "killed": r["killed_all"], "claimed_equivalent": r["claimed_equivalent"]}
        assert got == {k: int(v) for k, v in want.items()}, (r["set"], r["workflow"])


def test_a_claim_is_not_applied_to_a_killed_mutant_and_a_survivor_needs_a_claim(results, claims, made):
    c = claims[0]
    rs = copy.deepcopy(results)
    next(r for r in rs if (r["workflow"], r["id"]) == (c["workflow"], c["id"])).update(result="killed", killed_by="request grid")
    with pytest.raises(T.TableError, match="claimed equivalent but killed"):
        T.tables(rs, claims, generators=gens(made))
    rs = copy.deepcopy(results)
    claimed = {(c["workflow"], c["id"]) for c in claims}
    next(r for r in rs if r["result"] == "killed" and (r["workflow"], r["id"]) not in claimed).update(result="survived", killed_by="")
    with pytest.raises(T.TableError, match="survived and is not claimed"):
        T.tables(rs, claims, generators=gens(made))


def test_a_score_row_whose_killed_and_claimed_do_not_add_up_to_its_mutants_stops_the_tables():
    row = lambda result, stage, claimed: {"result": result, "_stage": stage, "claimed_equivalent": claimed}
    assert T.score_row("S1", "w", [row("killed", "grid", "no"), row("survived", "none", "yes")])[2:8] == [2, 1, 0, 0, 1, 1]
    for rows in ([row("killed", "grid", "no"), row("survived", "none", "no")],      # a survivor not claimed
                 [row("killed", "grid", "yes")],                                   # killed and claimed
                 [row("killed", "none", "no")]):                                   # killed by nothing known
        with pytest.raises(T.TableError, match="do not add up"):
            T.score_row("S1", "w", rows)


def test_a_hash_the_generators_do_not_make_or_an_unknown_killer_stops_the_tables(results, claims, made):
    for change, why in (({"id": "0000000000000000"}, "make no mutant"), ({"killed_by": "a planted fault"}, "not one of the known kinds"),
                        ({"set": "S9"}, "set 'S9'")):
        rs = copy.deepcopy(results)
        next(r for r in rs if r["result"] == "killed" and r["set"] == "sample").update(change)
        with pytest.raises(T.TableError, match=why):
            T.tables(rs, claims, generators=gens(made))


def test_the_command_writes_the_tables(tmp_path, monkeypatch, made):
    monkeypatch.setattr(T, "generated", lambda wf, d: made[wf])
    T.main(["--out", str(tmp_path / "m")])  # the shipped results and claims
    assert (tmp_path / "m" / "mutants.csv").read_bytes() == (T.FOLDER / "mutants.csv").read_bytes()
    assert (tmp_path / "m" / "mutation_scores.csv").read_text(encoding="utf-8") == T.tables(T.read_csv(T.FOLDER / "results.csv"),
                                                                                         T.read_csv(T.FOLDER / "equivalence.csv"))["mutation_scores.csv"]
