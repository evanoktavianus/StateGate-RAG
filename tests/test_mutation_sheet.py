"""The two scores of the published mutation analysis, and the equivalence claims of the shipped verdicts checked against the workflow files."""

import csv
import json
from pathlib import Path

import pytest

from evalkit import mutate
from evalkit.coverage import scores as S, survivors

ROOT = Path(__file__).resolve().parents[1]


# ── the scores ──
CODE = "c0de" * 16
SHA = {"a": "a" * 64, "b": "b" * 64}
KILLED = {"a": ["k1", "k2", "k3", "k4", "k5", "k6", "k7"], "b": ["k8", "k9", "k10"]}


class _Now:
    """The workflow files and the mutants as the tree that runs has them."""

    def __init__(self, sha=None, extra=()):
        self.sha, self.extra = sha or SHA, set(extra)

    def workflows(self):
        return ["a", "b"]

    def workflow_sha256(self, wf):
        return self.sha[wf]

    def mutant_hashes(self, wf):
        return set(KILLED[wf]) | {"h1", "h2", "h3", "h4", "h5", "hX"} | self.extra


def _runs(tmp_path, alive=None, stamps=True, **over):
    """One analysis file per workflow: a has 10 judged (7 killed by the suite, 3 alive), b has 5 judged (3 killed, 2 alive)."""
    alive = alive or {"a": ["h1", "h2", "h3"], "b": ["h4", "h5"]}
    runs = tmp_path / "runs"
    runs.mkdir(exist_ok=True)
    for wf in ("a", "b"):
        records = [{"hash": h, "killed_by_suite": True} for h in KILLED[wf]] + [{"hash": h, "killed_by_suite": False} for h in alive[wf]]
        d = {"workflow": wf, "records": records, "total": {"judged": len(records), "killed_by_suite": len(KILLED[wf])}, "crashed": [],
             "sample_size": len(records), "population": len(records) + 4}
        if stamps:
            d |= {"workflow_sha256": SHA[wf], "code_sha256": CODE}
        d |= over.get(wf, {})
        (runs / f"mut-{wf}.json").write_text(json.dumps(d))
    return runs


def _verdicts(independent=None):
    v = {"a": {"h1": {"desc": "x", "verdict": "equivalent"}, "h2": {"desc": "x", "verdict": "equivalent"}, "h3": {"desc": "x", "verdict": "gap"}},
         "b": {"h4": {"desc": "x", "verdict": "equivalent"}, "h5": {"desc": "x", "verdict": "cast_limit"}}}
    for (wf, h), verdict in (independent or {}).items():
        v[wf][h]["independent"] = verdict if isinstance(verdict, dict) or verdict is None else {"verdict": verdict}
    return v


def _merged(verdicts, killed=("a:h2", "a:h3"), **over):
    mutants = {f"{wf}:{h}": {"workflow": wf, "hash": h, "killed": f"{wf}:{h}" in killed} for wf, d in verdicts.items() for h in d}
    return {"complete": True, "all": True, "verdicts_sha256": survivors.verdicts_hash(verdicts), "code_sha256": CODE, "mutants": mutants, **over}


def _score(v, tmp_path, merged=None, runs=None, now=None):
    return S.compute(merged or _merged(v), v, runs or _runs(tmp_path), now or _Now())


def test_both_scores_from_the_published_run_and_the_survivors_killed_on_the_full_sets(tmp_path):
    # 15 judged, 10 killed by the suite, 5 survivors; the full sets kill 2 of them (a:h2 and a:h3): 12 killed in all.
    # a:h1 and b:h4 are claimed equivalent and alive (left out); a:h2 is claimed equivalent but killed (kept).
    r = _score(_verdicts(), tmp_path)
    assert (r["killed_by_suite"], r["killed"], r["left_out"], r["left_out_by_claim"], r["killed_called_equivalent"]) == (10, 12, 2, 2, ["a:h2"])
    text = S.render(r)
    assert "Raw score: 12/15 = 0.8000 (a sample of 15 of the 23 mutants of the workflow files)." in text and "12/13 = 0.9231" in text and "using the author's claims for 2 mutants" in text and "a:h2" in text


def test_a_mutant_killed_by_the_new_walks_of_the_analysis_is_still_a_survivor_of_the_standard_suite(tmp_path):
    runs = _runs(tmp_path)
    d = json.loads((runs / "mut-a.json").read_text())
    for r in d["records"]:
        if r["hash"] == "h3":
            r["killed_by_suite"], r["killed_by_new_walks"] = True, True  # the analysis counts it killed on further walks
    (runs / "mut-a.json").write_text(json.dumps(d))
    assert _score(_verdicts(), tmp_path, runs=runs)["killed_by_suite"] == 10


def _defined(records, faults=0, sample=None):
    """The fields evalkit.mutate writes under its DEFINITION: the records are the denominator (judged and crash kills), harness faults apart."""
    return {"records": records, "total": {"judged": sum(1 for r in records if not r.get("killed_by_crash")), "denominator": len(records), "harness_faults": faults,
                                          "definition": "x"}, "sample_size": len(records) + faults if sample is None else sample}


def test_a_crash_kill_counts_as_killed_and_in_the_denominator_and_a_harness_fault_in_neither(tmp_path):
    b = [{"hash": h, "killed_by_suite": True, "killed": True} for h in KILLED["b"]] + [{"hash": h, "killed_by_suite": False, "killed": False} for h in ("h4", "h5")]
    b.append({"hash": "z", "killed_by_suite": False, "killed_by_crash": True, "killed": True})
    runs = _runs(tmp_path, b={**_defined(b, faults=1), "crashed": [{"hash": "z", "crash_class": "crash_kill"}, {"hash": "y", "crash_class": "harness_fault"}]})
    r = _score(_verdicts(), tmp_path, runs=runs)
    assert (r["judged"], r["harness_faults"], r["killed"]) == (16, 1, 13)
    assert "Raw score: 13/16 = 0.8125" in S.render(r) and "1 harness faults left out of the count" in S.render(r)


def test_an_older_file_with_unclassed_crashes_is_refused(tmp_path):
    runs = _runs(tmp_path, b={"crashed": [{"hash": "z", "crash": "boom"}], "sample_size": 6})
    with pytest.raises(S.ScoreError, match="not classed as crash kills or harness faults"):
        _score(_verdicts(), tmp_path, runs=runs)



def test_an_independent_judgment_replaces_the_claim_and_unsure_is_kept_and_disagreements_are_reported(tmp_path):
    # b:h4 equivalent by the independent judgment; a:h1 not equivalent although claimed; b:h5 unsure: only b:h4 is left out: 12/14.
    r = _score(_verdicts({("b", "h4"): "equivalent", ("a", "h1"): "not_equivalent", ("b", "h5"): "unsure"}), tmp_path)
    assert (r["left_out"], r["left_out_by_claim"], r["unsure"]) == (1, 0, 1)
    text = S.render(r)
    assert "12/14 = 0.8571" in text and "using the author's claims" not in text and "independent for 1 of the 1" in text and "1 mutants judged 'unsure' are kept" in text
    assert "Claimed equivalent, judged not equivalent independently (1): a:h1" in text and "Not claimed equivalent" not in text
    r = _score(_verdicts({("b", "h5"): "equivalent"}), tmp_path)  # claimed not equivalent (cast_limit), judged equivalent: left out and reported
    assert r["left_out"] == 3 and "Not claimed equivalent, judged equivalent independently (1): b:h5" in S.render(r)


def test_an_independent_judgment_does_not_change_which_list_a_run_was_made_for():
    plain, with_judgment = _verdicts(), _verdicts({("b", "h4"): "equivalent"})
    assert survivors.verdicts_hash(plain) == survivors.verdicts_hash(with_judgment)
    other = _verdicts()
    other["a"]["h1"]["desc"] = "y"
    assert survivors.verdicts_hash(plain) != survivors.verdicts_hash(other)


def test_no_score_for_a_merge_that_is_partial_made_for_another_list_or_not_the_published_survivors(tmp_path):
    v = _verdicts()
    with pytest.raises(S.ScoreError, match="not complete"):
        _score(v, tmp_path, merged=_merged(v, complete=False))
    with pytest.raises(S.ScoreError, match="not complete"):
        _score(v, tmp_path, merged=_merged(v, all=False))
    other = _verdicts()
    other["a"]["h3"]["desc"] = "changed"
    with pytest.raises(S.ScoreError, match="another list"):
        _score(other, tmp_path, merged=_merged(v))
    m = _merged(v)
    del m["mutants"]["b:h5"]
    with pytest.raises(S.ScoreError, match="same mutants"):
        _score(v, tmp_path, merged=m)
    with pytest.raises(S.ScoreError, match="survivors of the analysis of b are not the mutants of the list"):
        _score(v, tmp_path, runs=_runs(tmp_path, alive={"a": ["h1", "h2", "h3"], "b": ["h4"]}))


def test_the_survivors_are_compared_by_hash_so_a_killed_mutant_cannot_stand_in_for_a_survivor(tmp_path):
    # the analysis of a has three alive mutants, the list has three: but hX is alive where h3 is listed.
    with pytest.raises(S.ScoreError, match=r"alive but not listed: \[hX\]; listed but not alive: \[h3\]"):
        _score(_verdicts(), tmp_path, runs=_runs(tmp_path, alive={"a": ["h1", "h2", "hX"], "b": ["h4", "h5"]}))


def test_an_analysis_made_for_other_workflow_files_or_other_code_or_without_the_stamps_is_refused(tmp_path):
    v = _verdicts()
    with pytest.raises(S.ScoreError, match=r"mut-a\.json\) carries no workflow_sha256 and code_sha256.*make the analysis again"):
        _score(v, tmp_path, runs=_runs(tmp_path, stamps=False))
    changed = {"a": "d" * 64, "b": "b" * 64}
    with pytest.raises(S.ScoreError, match=f"analysis of a was made for the workflow file {'a' * 64}, the file now is {'d' * 64}"):
        _score(v, tmp_path, now=_Now(sha=changed))
    with pytest.raises(S.ScoreError, match=f"made by code {CODE}, the merge by code {'e' * 64}"):
        _score(v, tmp_path, merged=_merged(v, code_sha256="e" * 64))
    with pytest.raises(S.ScoreError, match=r"1 mutants of the list for a are not mutants of the workflow file as it is now \(h3\)"):
        class Gone(_Now):
            def mutant_hashes(self, wf):
                return super().mutant_hashes(wf) - ({"h3"} if wf == "a" else set())
        _score(v, tmp_path, now=Gone())


def test_a_mutant_that_needs_a_fresh_judgment_blocks_the_score_until_it_has_an_independent_one(tmp_path):
    v = _verdicts()
    v["a"]["h1"]["carried"] = S.FRESH
    v["b"]["h4"]["carried"] = S.FRESH
    v["b"]["h5"]["carried"] = "unchanged"
    with pytest.raises(S.ScoreError, match=r"2 mutants need a fresh judgment and have no independent judgment yet \(a:h1, b:h4\)"):
        _score(v, tmp_path)
    v["a"]["h1"]["independent"], v["b"]["h4"]["independent"] = {"verdict": "equivalent"}, {"verdict": "not_equivalent"}
    assert _score(v, tmp_path)["left_out"] == 1


def test_a_malformed_independent_judgment_is_refused(tmp_path):
    for bad in ({"verdict": "maybe"}, "equivalent", {"result": "equivalent"}, None):
        v = _verdicts()
        v["a"]["h1"]["independent"] = bad
        with pytest.raises(S.ScoreError, match=r"1 independent judgments are malformed.*a:h1"):
            _score(v, tmp_path)


def test_the_scores_command_prints_both_scores_and_refuses_with_a_message(tmp_path, capsys, monkeypatch):
    v, runs = _verdicts(), _runs(tmp_path)
    (tmp_path / "v.json").write_text(json.dumps(v))
    (tmp_path / "m.json").write_text(json.dumps(_merged(v)))
    monkeypatch.setattr(S, "Current", _Now)
    args = ["scores", "--merged", str(tmp_path / "m.json"), "--verdicts", str(tmp_path / "v.json"), "--runs", str(runs)]
    with pytest.raises(SystemExit) as e:
        survivors.main(args)
    assert e.value.code == 0 and "12/15" in capsys.readouterr().out
    (tmp_path / "m.json").write_text(json.dumps(_merged(v, complete=False)))
    with pytest.raises(SystemExit) as e:
        survivors.main(args)
    assert e.value.code == 1 and "no score: the merge is not complete" in capsys.readouterr().err


def test_the_analysis_records_the_workflow_file_and_the_code_it_was_made_for():
    import hashlib
    from evalkit.coverage import provenance

    wf = "card1_policy_analysis_simple"
    r = mutate.analyse(wf, seed=1, limit=3)
    assert r["workflow_sha256"] == hashlib.sha256((ROOT / "workflows" / f"{wf}.yml").read_bytes()).hexdigest() and r["code_sha256"] == provenance.code_hash()["sha256"]
    assert S.Current().workflow_sha256(wf) == r["workflow_sha256"]


# --- one analysis file per workflow ---
def test_a_copy_of_an_analysis_file_under_another_name_is_refused_and_a_correct_set_gives_its_totals(tmp_path):
    runs = _runs(tmp_path)
    ok = S.published(runs, _merged(_verdicts()), _Now())
    assert (ok["killed_by_suite"], ok["judged"]) == (10, 15) and ok["survivors"] == {"a": {"h1", "h2", "h3"}, "b": {"h4", "h5"}}
    (runs / "mut-a (copy).json").write_text((runs / "mut-a.json").read_text())
    with pytest.raises(S.ScoreError, match=r"the analysis of a is in two files, mut-a\.json and mut-a \(copy\)\.json|the analysis of a is in two files, mut-a \(copy\)\.json and mut-a\.json"):
        S.published(runs, _merged(_verdicts()), _Now())


def test_a_file_that_holds_the_analysis_of_another_workflow_than_its_name_says_is_refused(tmp_path):
    runs = _runs(tmp_path)
    (runs / "mut-b.json").rename(runs / "mut-zzz.json")
    with pytest.raises(S.ScoreError, match=r"the file mut-zzz\.json holds the analysis of b: a file is named mut-<workflow>\.json"):
        S.published(runs, _merged(_verdicts()), _Now())


def test_an_analysis_of_a_workflow_that_is_not_in_the_list_is_refused(tmp_path):
    runs = _runs(tmp_path)
    d = json.loads((runs / "mut-b.json").read_text())
    (runs / "mut-b.json").unlink()
    (runs / "mut-q.json").write_text(json.dumps({**d, "workflow": "q"}))
    with pytest.raises(S.ScoreError, match=r"the file mut-q\.json holds the analysis of q: .*one of the workflows"):
        S.published(runs, _merged(_verdicts()), _Now())


# --- every workflow has its analysis, also one without survivors ---
def _all_killed(runs, wf):
    """The analysis file of `wf` after the suite killed every mutant of it: five kills and no survivor."""
    d = json.loads((runs / f"mut-{wf}.json").read_text())
    d["records"] = [{"hash": f"z{i}", "killed_by_suite": True} for i in range(5)]
    d["total"] = {"judged": 5, "killed_by_suite": 5}
    d["sample_size"] = 5
    (runs / f"mut-{wf}.json").write_text(json.dumps(d))


def test_a_workflow_without_a_file_is_refused_and_a_workflow_without_survivors_is_scored(tmp_path):
    runs = _runs(tmp_path)
    (runs / "mut-b.json").unlink()
    with pytest.raises(S.ScoreError, match=r"there is no analysis file for b in .*one file mut-<workflow>\.json for every workflow"):
        S.published(runs, _merged(_verdicts()), _Now())
    runs = _runs(tmp_path)
    _all_killed(runs, "b")
    v = _verdicts()
    v["b"] = {}  # no survivor of b: the list has no mutant of b
    got = S.published(runs, _merged(v), _Now())
    assert (got["killed_by_suite"], got["judged"]) == (12, 15) and got["survivors"]["b"] == set()
    assert _score(v, tmp_path, runs=runs)["killed_by_suite"] == 12
    v.pop("b")  # the workflow may also be absent from the list
    assert _score(v, tmp_path, runs=runs)["judged"] == 15


def test_a_survivor_of_the_analysis_that_the_list_lacks_is_still_refused_for_a_workflow_without_a_list_entry(tmp_path):
    v = _verdicts()
    v["b"] = {}
    with pytest.raises(S.ScoreError, match=r"the survivors of the analysis of b are not the mutants of the list: alive but not listed: \[h4, h5\]"):
        _score(v, tmp_path)


def test_the_workflows_that_need_an_analysis_are_those_of_the_paths_module():
    from evalkit.paths import WORKFLOWS

    assert S.Current().workflows() == list(WORKFLOWS) and len(WORKFLOWS) == 8


# --- a carried value is one of the two ---
def test_a_carried_value_other_than_the_two_is_refused_by_the_score(tmp_path):
    for bad in ("Fresh judgment needed", "fresh judgment needed ", "stale", ""):
        v = _verdicts()
        v["a"]["h1"]["carried"] = bad
        with pytest.raises(S.ScoreError, match=r"1 entries carry a value other than 'unchanged' or 'fresh judgment needed': a:h1"):
            _score(v, tmp_path)
    v = _verdicts()
    v["a"]["h1"]["carried"] = "unchanged"
    assert _score(v, tmp_path)["judged"] == 15


# --- an analysis that is empty, unreadable or hollow is refused, naming the file ---
def test_an_analysis_file_that_is_empty_or_not_an_analysis_is_refused_naming_the_file(tmp_path):
    for text, why in (("", "cannot be read as JSON"), ("{not json", "cannot be read as JSON"), ("{}", "has no workflow"), ("[]", "holds a JSON list"), ("5", "holds a JSON int"),
                      ('{"workflow": "a"}', "has no records, total, sample_size, population")):
        runs = _runs(tmp_path)
        (runs / "mut-b.json").write_text(text)
        with pytest.raises(S.ScoreError, match=rf"^mut-b\.json: .*{why}"):
            _score(_verdicts(), tmp_path, runs=runs)


@pytest.mark.parametrize("field, value, why", [
    ("total", {}, "total is not an object with a whole number judged"), ("total", [], "total is not an object"), ("total", {"judged": "10"}, "total is not an object"),
    ("crashed", 3, "crashed is not a list"), ("crashed", "none", "crashed is not a list"), ("sample_size", "5", "sample_size is not a whole number"),
    ("sample_size", True, "sample_size is not a whole number"), ("population", None, "population is not a whole number"), ("population", 4.5, "population is not a whole number"),
    ("records", {}, "records is not a list"), ("records", [1], "record 0 has no hash"), ("records", [{"hash": "h1"}], "record 0 has no hash"),
    ("records", [{"hash": 5, "killed_by_suite": True}], "record 0 has no hash"), ("workflow", ["a"], "workflow is not a name"), ("code_sha256", 7, "code_sha256 is not text")])
def test_an_analysis_with_a_field_of_the_wrong_type_is_refused_naming_the_file(tmp_path, field, value, why):
    runs = _runs(tmp_path)
    d = json.loads((runs / "mut-b.json").read_text())
    d[field] = value
    (runs / "mut-b.json").write_text(json.dumps(d))
    with pytest.raises(S.ScoreError, match=rf"^mut-b\.json: .*{why}"):
        _score(_verdicts(), tmp_path, runs=runs)


def test_the_scores_command_refuses_an_empty_analysis_file_without_a_traceback(tmp_path, capsys, monkeypatch):
    v, runs = _verdicts(), _runs(tmp_path)
    (runs / "mut-a.json").write_bytes(b"")
    (tmp_path / "v.json").write_text(json.dumps(v))
    (tmp_path / "m.json").write_text(json.dumps(_merged(v)))
    monkeypatch.setattr(S, "Current", _Now)
    with pytest.raises(SystemExit) as e:
        survivors.main(["scores", "--merged", str(tmp_path / "m.json"), "--verdicts", str(tmp_path / "v.json"), "--runs", str(runs)])
    assert e.value.code == 1 and "no score: mut-a.json:" in capsys.readouterr().err


def test_an_analysis_with_fewer_records_than_its_sample_is_refused(tmp_path):
    runs = _runs(tmp_path)
    d = json.loads((runs / "mut-b.json").read_text())
    d["records"], d["total"] = [], {"judged": 0, "killed_by_suite": 0}  # the kills of b are gone and the score would still be computed
    (runs / "mut-b.json").write_text(json.dumps(d))
    with pytest.raises(S.ScoreError, match=r"the analysis of b \(mut-b\.json\) holds 0 records and 0 harness faults, and says it covers a sample of 5 mutants"):
        _score(_verdicts(), tmp_path, runs=runs)
    runs = _runs(tmp_path)
    d = json.loads((runs / "mut-b.json").read_text())
    d |= _defined([{**r, "killed": r["killed_by_suite"]} for r in d["records"]], faults=2, sample=5)  # records and harness faults together make the sample
    (runs / "mut-b.json").write_text(json.dumps(d))
    with pytest.raises(S.ScoreError, match=r"holds 5 records and 2 harness faults"):
        _score(_verdicts(), tmp_path, runs=runs)
    d["sample_size"] = 7
    (runs / "mut-b.json").write_text(json.dumps(d))
    assert _score(_verdicts(), tmp_path, runs=runs)["harness_faults"] == 2



def test_the_score_is_printed_with_the_sample_and_the_population():
    out = S.render({"judged": 15, "crashed": 0, "sampled": 15, "population": 23, "killed_by_suite": 10, "killed_more": 2, "killed": 12, "left_out": 3, "left_out_by_claim": 3,
                    "killed_called_equivalent": [], "unsure": 0, "claimed_equivalent_judged_not": [], "claimed_not_equivalent_judged_equivalent": []})
    assert "12/15 = 0.8000 (a sample of 15 of the 23 mutants of the workflow files)" in out


def test_a_claim_made_by_another_set_of_the_mutation_run_is_a_change_of_the_file():
    """The claims of the shipped verdicts are mutants of the current files under some set of the mutation run (`mutation_tables.SETS`): the sets of
    `evalkit.mutate_more` (S1, S2, S2E) as well as the operators of `evalkit.mutate`. None is stale, the S2E claims included."""
    from evalkit import mutate_more, mutation_tables

    verdicts = json.loads((ROOT / "eval/results/survivor_verdicts.json").read_text())
    claims = [(wf, h) for wf in sorted(verdicts) for h in sorted(verdicts[wf]) if verdicts[wf][h]["verdict"] == "equivalent"]
    sets = {r["id"]: r["set"] for r in csv.DictReader(open(ROOT / "eval/results/runs/mutation/equivalence.csv"))}
    assert {sets[h] for _, h in claims} <= set(mutation_tables.SETS) and sum(sets[h] == "S2E" for _, h in claims) == 17

    def made(path: Path) -> set[str]:
        out = set()
        for s in mutation_tables.SETS:
            mutants = mutate.generate_mutants(path) if s == "sample" else mutate_more.generate_set(s, path)
            out |= {m["hash"] for m in mutants if "hash" in m}
        return out

    have = {wf: made(ROOT / "workflows" / f"{wf}.yml") for wf in {wf for wf, _ in claims}}
    assert [f"{wf}:{h}" for wf, h in claims if h not in have[wf]] == []
