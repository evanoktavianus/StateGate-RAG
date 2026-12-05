"""evalkit.equiv_search on the simple workflow: a change the authors claim equivalent gives no difference within the bound, a change the request
grid kills gives one, and the mutants are made by every set of the mutation run."""
import json
import os

from evalkit import equiv_search as ES
from evalkit import mutation_tables

CLAIMED = "d09a38765d5cc677"   # finalized.access[0]: serve {"from": "finalized"} -> "latest" (claimed equivalent in eval/results/survivor_verdicts.json)
KILLED = "a7cf34ba790adc1d"    # working_document.access[0]: add public (killed by the request grid)


def test_a_claimed_change_gives_no_difference_and_a_killed_one_gives_one(tmp_path, monkeypatch):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    monkeypatch.chdir(root)
    out = tmp_path / "card1.json"
    res = ES.run("card1_policy_analysis_simple", str(out), max_moves=1, cap=20000, only={CLAIMED, KILLED})
    by = {m["hash"]: m for m in res["mutants"]}
    assert by[CLAIMED]["found"] is None and by[CLAIMED]["set"] == "sample"
    assert by[KILLED]["found"] is not None
    assert res["stats"]["situations"] > 0 and json.loads(out.read_text())["workflow"] == "card1_policy_analysis_simple"


def test_the_mutants_come_from_every_set_of_the_mutation_run(monkeypatch):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    monkeypatch.chdir(root)
    sets = {m["set"] for m in ES.all_mutants(ES.Path("workflows/card2_policy_analysis_individual.yml")).values()}
    assert sets <= set(mutation_tables.SETS) and {"sample", "S2"} <= sets



def test_the_record_holds_every_claim_and_killed_mutant_and_refuses_what_it_cannot_place(tmp_path):
    bound = {"max_moves": 1, "cap_situations_per_creation": 20000, "wider": False, "slot_combos": 12}

    def out(name, b, muts):
        (tmp_path / name).write_text(json.dumps({"workflow": "w", "bound": b, "stats": {"situations": 7, "capped_creations": 0}, "mutants": muts}))
        return str(tmp_path / name)

    verdicts = tmp_path / "v.json"
    verdicts.write_text(json.dumps({"w": {"h1": {"verdict": "equivalent"}}}))
    results = tmp_path / "results.csv"
    results.write_text("id,set,workflow,result,killed_by\nh1,sample,w,survived,\nh2,S2,w,killed,request grid\nh4,S1,w,killed,request grid\nh5,S2,w,killed,further walk sets\n")
    claims = out("claims.json", bound, [{"hash": "h1", "set": "sample", "found": None}])
    controls = out("controls.json", bound, [{"hash": "h2", "set": "S2", "found": {"state": "s"}},
                                            {"hash": "h4", "set": "sample", "found": None, "found_reason_only": {"original": [False, "r1"], "mutant": [False, "r2"]}},
                                            {"hash": "h5", "set": "S2", "found": None}])
    rec = ES.summarize(str(tmp_path / "r.json"), [claims, controls], str(verdicts), str(results))
    assert rec["bound"]["queue_closes_after_situations_per_creation"] == 20000
    assert rec["counts"] == {"claim": {"mutants": 1, "difference": 0, "reason_only": 0}, "control": {"mutants": 3, "difference": 1, "reason_only": 1}}
    assert [(r["hash"], r["kind"], r["set"], r["result"], r["situations_of_run"]) for r in rec["rows"]] == [
        ("h1", "claim", "sample", "no difference", 7), ("h2", "control", "S2", "difference", 7),
        ("h4", "control", "S1", "difference in the reason of a refusal only", 7), ("h5", "control", "S2", "no difference", 7)]

    def refused(outs, why, res=results):
        try:
            ES.summarize(str(tmp_path / "x.json"), outs, str(verdicts), str(res))
        except SystemExit as e:
            assert why in str(e), str(e)
        else:
            raise AssertionError(f"accepted although {why}")

    refused([claims, controls], "is missing", tmp_path / "no_results.csv")
    refused([controls], "have no row")                                                     # a claim without a row
    refused([claims, out("short.json", bound, [{"hash": "h2", "set": "S2", "found": {"state": "s"}}])], "have no row")   # killed mutants without a row
    refused([claims, controls, out("stray.json", bound, [{"hash": "h9", "set": "S2", "found": None}])], "neither a claim")
    refused([claims, out("c2.json", {**bound, "cap_situations_per_creation": 4000}, [{"hash": h, "set": "S2", "found": None} for h in ("h2", "h4", "h5")])],
            "different bounds")
