"""The published sample carried over to the current workflow file, and the check of the list of survivors against the analysis."""

import json

import pytest

from evalkit.w1 import mutate_published as mutate
from evalkit.coverage import scores as SC, verdicts as V

WF = "card1_policy_analysis_simple"


def _m(op, desc, h):
    return {"op": op, "desc": desc, "hash": h, "status": "pending"}


WORK = [_m("a", "x1", "h01"), _m("a", "x2", "h02"), _m("a", "x3", "h03"), _m("b", "y1", "h04"), _m("b", "y2", "h05")]


def test_every_published_mutant_that_still_applies_is_kept_under_its_new_hash():
    pub = [{"op": "a", "desc": "x1", "hash": "old1"}, {"op": "b", "desc": "y2", "hash": "old2"}]
    sample, rep = mutate.carry_over_published(WORK, pub, seed=1)
    assert [m["hash"] for m in sample] == ["h01", "h05"]
    assert rep["kept"] == 2 and rep["no_longer_applies"] == [] and rep["drawn"] == []


def test_a_mutant_that_no_longer_applies_is_replaced_by_one_of_the_same_operator():
    pub = [{"op": "a", "desc": "x1", "hash": "o"}, {"op": "a", "desc": "gone", "hash": "o2"}]
    sample, rep = mutate.carry_over_published(WORK, pub, seed=1)
    assert len(sample) == 2 and rep["kept"] == 1
    assert rep["no_longer_applies"] == [{"op": "a", "desc": "gone"}]
    d = rep["drawn"][0]
    assert d["op"] == "a" and d["same_operator"] and d["hash"] in {"h02", "h03"} and d["replaces"] == {"op": "a", "desc": "gone"}


def test_the_replacement_is_the_same_for_the_same_seed_and_does_not_repeat_a_kept_mutant():
    pub = [{"op": "a", "desc": "x2", "hash": "o"}, {"op": "a", "desc": "gone1", "hash": "o2"}, {"op": "a", "desc": "gone2", "hash": "o3"}]
    s1, r1 = mutate.carry_over_published(WORK, pub, seed=1)
    s2, r2 = mutate.carry_over_published(WORK, pub, seed=1)
    assert r1 == r2 and len({m["hash"] for m in s1}) == 3


def test_an_operator_with_no_mutant_left_is_replaced_from_another_operator_and_says_so():
    pub = [{"op": "b", "desc": "y1", "hash": "o"}, {"op": "b", "desc": "y2", "hash": "o2"}, {"op": "b", "desc": "gone", "hash": "o3"}]
    _, rep = mutate.carry_over_published(WORK, pub, seed=1)
    assert rep["drawn"][0]["op"] == "a" and rep["drawn"][0]["same_operator"] is False


def test_a_published_mutant_that_matches_two_current_mutants_stops_the_run():
    work = WORK + [_m("a", "x1", "h99")]
    with pytest.raises(mutate.PublishedMismatch):
        mutate.carry_over_published(work, [{"op": "a", "desc": "x1", "hash": "o"}], seed=1)


def test_two_published_mutants_may_not_match_the_same_current_mutant():
    with pytest.raises(mutate.PublishedMismatch):
        mutate.carry_over_published(WORK, [{"op": "a", "desc": "x1", "hash": "o"}, {"op": "a", "desc": "x1", "hash": "o2"}], seed=1)


def test_analyse_with_the_published_sample_of_the_current_file_keeps_all_of_it():
    pop = [m for m in mutate.generate_mutants(__import__("evalkit.worlds", fromlist=["x"]).load_spec(WF).workflow_path) if m["status"] == "pending"]
    published = [{"op": m["op"], "desc": m["desc"], "hash": "old"} for m in pop[:5]] + [{"op": "narrow_who", "desc": "no such rule", "hash": "old"}]
    res = mutate.analyse(WF, 1, limit=6, published=published)
    ps = res["published_sample"]
    assert ps["kept"] == 5 and len(ps["no_longer_applies"]) == 1 and len(ps["drawn"]) == 1
    assert res["sample_size"] == 6 and len(res["records"]) + len(res["harness_faults"]) == 6


def test_a_limit_that_is_not_the_size_of_the_published_sample_is_refused():
    with pytest.raises(mutate.PublishedMismatch):
        mutate.analyse(WF, 1, limit=3, published=[{"op": "a", "desc": "x", "hash": "o"}] * 5)


def _list(*hs):
    return {WF: {h: {"desc": f"d{h}", "verdict": "equivalent", "reason": "r"} for h in hs}}


def _patch(monkeypatch, alive, mutants):
    monkeypatch.setattr(SC, "published", lambda runs, merged, current, workflows=None: {"survivors": {WF: set(alive)}})
    monkeypatch.setattr(SC.Current, "mutant_hashes", lambda self, wf: set(mutants))
    monkeypatch.setattr(V.mutate, "generate_mutants", lambda path: [{"hash": h, "op": "o", "desc": f"d{h}", "status": "pending"} for h in mutants])
    monkeypatch.setattr(V, "load_spec", lambda wf: type("S", (), {"workflow_path": "x"})())
    monkeypatch.setattr("evalkit.coverage.provenance.code_hash", lambda: {"sha256": "c"})


def test_reconcile_finds_nothing_when_the_survivors_are_the_list(monkeypatch, tmp_path):
    _patch(monkeypatch, {"a", "b"}, {"a", "b", "c"})
    new, rep = V.reconcile(_list("a", "b"), tmp_path, [WF])
    assert rep["new_survivors"] == [] and rep["not_surviving"] == [] and set(new[WF]) == {"a", "b"}


def test_reconcile_names_a_new_survivor_and_a_listed_mutant_that_no_longer_survives(monkeypatch, tmp_path):
    _patch(monkeypatch, {"a", "c"}, {"a", "b", "c"})
    new, rep = V.reconcile(_list("a", "b"), tmp_path, [WF])
    assert [n["hash"] for n in rep["new_survivors"]] == ["c"] and [n["hash"] for n in rep["not_surviving"]] == ["b"]
    assert set(new[WF]) == {"a", "c"} and new[WF]["c"]["carried"] == "fresh judgment needed" and new[WF]["c"]["verdict"] == "pending"


def test_reconcile_stops_on_a_listed_hash_that_is_not_a_mutant_of_the_file(monkeypatch, tmp_path):
    _patch(monkeypatch, {"a"}, {"a"})
    with pytest.raises(V.BadList):
        V.reconcile(_list("a", "zz"), tmp_path, [WF])


def test_reconcile_exits_3_on_a_difference_and_0_on_none(monkeypatch, tmp_path, capsys):
    f = tmp_path / "l.json"
    f.write_text(json.dumps(_list("a", "b")))
    _patch(monkeypatch, {"a", "b"}, {"a", "b"})
    with pytest.raises(SystemExit) as e:
        V.main(["reconcile", "--verdicts", str(f), "--runs", str(tmp_path), "--workflows", WF])
    assert e.value.code == 0
    _patch(monkeypatch, {"a"}, {"a", "b"})
    with pytest.raises(SystemExit) as e:
        V.main(["reconcile", "--verdicts", str(f), "--runs", str(tmp_path), "--workflows", WF])
    assert e.value.code == 3


def test_a_judgment_goes_on_the_entry_in_the_scores_and_the_list_itself_is_not_changed():
    lst = _list("a", "b")
    before = json.dumps(lst, sort_keys=True)
    got = SC.with_judgments(lst, {WF: {"a": {"independent": {"verdict": "not_equivalent"}}}})
    assert got[WF]["a"]["independent"] == {"verdict": "not_equivalent"} and "independent" not in got[WF]["b"]
    assert json.dumps(lst, sort_keys=True) == before
    from evalkit.coverage.survivors import verdicts_hash

    assert verdicts_hash(got) == verdicts_hash(lst)  # the runs do not change with a judgment


def test_a_judgment_for_a_mutant_that_is_not_in_the_list_is_refused():
    with pytest.raises(SC.ScoreError):
        SC.with_judgments(_list("a"), {WF: {"zz": {"independent": {"verdict": "equivalent"}}}})
    with pytest.raises(SC.ScoreError):
        SC.with_judgments(_list("a"), {WF: {"a": {"verdict": "equivalent"}}})


def test_the_progress_line_of_a_survivors_shard_counts_the_jobs_of_the_shard():
    import time

    from evalkit.coverage import survivors as S

    line = S.progress_line(S._line(12, 345, {"id": "a:b", "bad": 0, "step_findings": 0, "seconds": 0.5}), 345, time.time() - 7)
    assert line == "PROGRESS 12/345 7"


def test_carry_over_alone_reports_the_published_sample_on_the_current_file_and_runs_nothing(capsys):
    from pathlib import Path

    root = Path(mutate.__file__).resolve().parents[3]
    mutate.main([WF, "--seed", "1", "--published", str(root / "eval" / "results" / "published_sample" / f"{WF}.json"), "--carry-over"])
    rep = json.loads(capsys.readouterr().out)
    assert rep["published"] == 31 and rep["kept"] + len(rep["no_longer_applies"]) == 31 and rep["population"] >= rep["kept"]


def test_the_survivors_run_on_several_processes_give_the_answers_of_one_process():
    from pathlib import Path

    from evalkit.coverage.mutation import extra_kill_for

    wf = "card2_policy_analysis_individual"
    root = Path(mutate.__file__).resolve().parents[3]
    pub = [r for r in json.loads((root / "eval" / "results" / "published_sample" / f"{wf}.json").read_text())["records"] if r["status"] == "survived"][:4]  # mutants the standard suite did not kill
    one = mutate.analyse(wf, 1, limit=4, published=pub, extra_kill=extra_kill_for(wf))
    two = mutate.analyse(wf, 1, limit=4, published=pub, extra_kill=mutate._in_workers(), kill_workers=2)
    strip = lambda r: [(x["hash"], x["status"], x["killed"], x["killed_by_new_walks"]) for x in r["records"]]  # noqa: E731
    assert strip(one) == strip(two) and one["killed_by_new_walks"] == two["killed_by_new_walks"] and one["new_walks_sets"] == two["new_walks_sets"]


def test_the_progress_lines_count_the_mutants_and_then_the_survivors_in_one_count(monkeypatch, capsys, tmp_path):
    """A job guard projects the whole time from `n` of `N`: the survivors that are run after the mutants are more units of the same count, not a count of their own."""
    def fake(workflow, seed, limit, cache, progress=None, extra_kill=None, published=None, kill_workers=1, progress_kill=None):
        for n in (1, 2):
            progress(n, 2, {"op": "o", "status": "killed"})
        for n in (1, 3):
            progress_kill(n, 3, {})
        return {"workflow": workflow, "total": {}, "survivors": [], "records": [], "by_operator": {}, "seconds": 0, "suite_requests": 0, "pool_requests": 0, "sample_size": 0,
                "total_mutants": 0, "seed": seed, "limit": limit, "sampled": False, "new_walks": True, "not_expressible": []}

    monkeypatch.setattr(mutate, "analyse", fake)
    monkeypatch.setattr(mutate, "to_markdown", lambda r: "md")
    mutate.main([WF, "--seed", "1", "--new-walks", "--workers", "2"])
    got = [l.rsplit(" ", 1)[0] for l in capsys.readouterr().out.splitlines() if l.startswith("PROGRESS")]
    assert got == ["PROGRESS 1/2", "PROGRESS 2/2", "PROGRESS 3/5", "PROGRESS 5/5"]
