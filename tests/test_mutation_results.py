"""One result per workflow-file mutant (evalkit.mutation_results), from the run files of stage 1 and the stage-2 merges."""

import json
import tarfile
from pathlib import Path

import pytest

from evalkit import mutation_results as R
from evalkit import mutation_tables as T

FIX = Path(__file__).parent / "fixtures"
MERGES = ("merged.json",)


@pytest.fixture(scope="module")
def archived(tmp_path_factory):
    """The inputs of the mutation run of the shipped results: the stage-1 run files of the sample, S1, S2 and S2E on every workflow (`runs/`), the
    stage-2 merge of every survivor on every walk set (`merged.json`), the manifest of the stored walk sets and that of the sets made for the added
    checks."""
    d = tmp_path_factory.mktemp("archived")
    with tarfile.open(FIX / "mutation_results" / "archived.tgz") as t:
        t.extractall(d, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    return d / "archived"


def run(a, merges=MERGES, added="added_checks_manifest.json"):
    return R.results(a / "runs", R.merged_of([a / m for m in merges]), R.sets_of(a / "stored_manifest.json"), R.sets_of(a / added))


def test_the_archived_runs_give_the_shipped_results_byte_for_byte(archived):
    assert R.to_csv(run(archived)) == (T.FOLDER / "results.csv").read_text(encoding="utf-8")


def test_every_mutant_has_the_result_and_the_kind_of_kill_of_the_tables_draft(archived):
    """Against the results the tables were first written from (fixtures/mutation_tables/results.csv, made with walk sets without the added variants): the same mutants, sets and results; the same kind of kill on every row but 20 killed there by an added check, of which 19 a walk set
    now kills and one (card7 cda97fd456eca627) the request grid; the wording of a kill differs on 31 rows."""
    mine = {(r[2], r[0]): r for r in run(archived)}
    theirs = {(r["workflow"], r["id"]): r for r in T.read_csv(FIX / "mutation_tables" / "results.csv")}
    assert set(mine) == set(theirs) and len(mine) == 1034
    moved = {}
    for k, r in mine.items():
        t = theirs[k]
        assert (r[1], r[3]) == (t["set"], t["result"]), k
        if T.stage(r[4]) != T.stage(t["killed_by"]):
            moved[k] = (T.stage(t["killed_by"]), T.stage(r[4]))
    assert sorted(moved.values()).count(("check", "walk")) == 19 and list(moved.values()).count(("check", "grid")) == 1 and len(moved) == 20
    assert moved[("card7_official_document", "cda97fd456eca627")] == ("check", "grid")
    assert sum(r[4] != theirs[k]["killed_by"] for k, r in mine.items()) == 31
    counts = {s: sum(r[3] == "killed" for r in mine.values() if T.stage(r[4]) == s) for s in ("grid", "walk", "check")}
    assert counts == {"grid": 818, "walk": 52, "check": 0} and sum(r[3] == "survived" for r in mine.values()) == 164


def test_a_later_merge_decides_only_what_the_earlier_ones_did_not_kill(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"mutants": {"w:1": {"killed": True, "killed_by": ["moves:x 0/1"]}, "w:2": {"killed": False, "killed_by": []}}}))
    b.write_text(json.dumps({"mutants": {"w:1": {"killed": False, "killed_by": []}, "w:2": {"killed": True, "killed_by": ["variant:y 0/1"]}}}))
    m = R.merged_of([a, b])
    assert m["w:1"]["killed_by"] == ["moves:x 0/1"] and m["w:2"]["killed_by"] == ["variant:y 0/1"]


def test_a_kill_is_named_by_its_kind(archived):
    stored, added = {("w", "moves:a"), ("w", "returns")}, {("w", "variant:new")}
    m = {"w:1": {"killed": True, "killed_by": ["moves:a 0/2", "returns 1/1"]}, "w:2": {"killed": True, "killed_by": ["returns 0/1"]},
         "w:3": {"killed": True, "killed_by": ["variant:new 0/1"], "crash": "x"}, "w:4": {"killed": False, "killed_by": []}}
    assert R.stage2(m, stored, added, "w", "1") == ("killed", "person-move walk set moves:a (slices moves:a 0/2, returns 1/1)")
    assert R.stage2(m, stored, added, "w", "2") == ("killed", "further walk set returns (slices returns 0/1)")
    assert R.stage2(m, stored, added, "w", "3") == ("killed", "added check, walk set variant:new (slices variant:new 0/1): crash on the mutant only")
    assert R.stage2(m, stored, added, "w", "4") == ("survived", "")
    rows = run(archived)
    for s in ("grid", "walk"):
        assert any(T.stage(r[4]) == s for r in rows)
    assert not any(T.stage(r[4]) == "check" for r in rows)


def test_missing_stage_2_results_or_a_kill_by_an_unknown_set_stop_the_results(archived, tmp_path):
    with pytest.raises(R.ResultError, match="no stage-2 result"):
        run(archived, merges=MERGES[1:])
    (tmp_path / "none.json").write_text("[]")
    with pytest.raises(R.ResultError, match="neither manifest"):
        R.results(archived / "runs", R.merged_of([archived / m for m in MERGES]), R.sets_of(tmp_path / "none.json"), R.sets_of(tmp_path / "none.json"))
    runs = tmp_path / "runs"
    runs.mkdir()
    for f in (archived / "runs").glob("S1-card7*.json"):
        j = json.loads(f.read_text())
        j["added_mutants"][0] = dict(j["added_mutants"][0], outcome="killed", check="a planted fault")
        (runs / f.name).write_text(json.dumps(j))
    with pytest.raises(R.ResultError, match="unknown kind of kill"):
        R.results(runs, {}, set(), set())


def test_the_command_writes_the_results(archived, tmp_path):
    out = tmp_path / "results.csv"
    R.main(["--runs", str(archived / "runs"), *sum((["--merged", str(archived / m)] for m in MERGES), []), "--stored-manifest", str(archived / "stored_manifest.json"),
            "--added-manifest", str(archived / "added_checks_manifest.json"), "--out", str(out)])
    assert out.read_text(encoding="utf-8") == (T.FOLDER / "results.csv").read_text(encoding="utf-8")
