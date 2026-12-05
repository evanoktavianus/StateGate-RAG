"""The coverage package: repeated and mixed returns, other casts, a missing version number, people who move, walk files, concurrent approvals.

Short checks only; the full runs are `python -m evalkit.coverage.final` and `python -m evalkit.coverage.survivors`."""

import json

import pytest

from evalkit import model as model_mod
from evalkit.coverage import concurrent, spec as cspec, suite, walks as W
from evalkit.coverage.run import CoverageRun
from evalkit.oracle import Cast, Doc
from evalkit.oracle.policy import load_policy
from evalkit.worlds import load_spec
from docflow.stores.world import World


def _run(workflow: str, label: str, spec, walks):
    model = model_mod.from_machine(workflow, spec.machine())
    return CoverageRun(workflow, spec, model, walks, label=label).run()


# ── the oracle learns a move on its own ──
def test_the_oracle_follows_a_person_who_moves():
    spec = load_spec("card1_policy_analysis_simple")
    pol, cast = load_policy(spec.workflow_path), Cast.from_people(spec.people)
    od = Doc.create(pol, cast, spec.workspaces["w"], "O1", "d", "analyst")
    assert od.apply("analyst", "mark_finalized").allowed
    assert od.access("staff") == 1 and od.access("other") is None
    od.move("staff", unit="U2")
    od.move("other", unit="U1")
    assert od.access("staff") is None and od.access("other") == 1  # old unit stops, new unit starts
    od.move("analyst", unit="U2")
    assert od.access("analyst") == 1  # named on the document: the name keeps the access
    assert od.unit == "U1"  # the document stays with the unit it was created in


# ── repeated returns ──
@pytest.mark.parametrize("workflow", ["knowledge_asset", "regulation_single"])
def test_return_walks_upload_and_return_at_least_twice(workflow):
    spec = load_spec(workflow)
    model = model_mod.from_machine(workflow, spec.machine())
    made, _ = W.return_walks(spec, model, "t")
    assert made
    for p in made:
        ups = [i for i, s in enumerate(p.steps) if s.action == "upload"]
        back = [f for f in p.firings if f.before != f.after and any(e.state == f.after and e.action == "upload" for e in model.edges)
                and (f.key[1] in ("request_changes", "request_revision", "start_update", "return"))]
        assert len(ups) >= 3 and len(back) >= 2, p.why


def test_return_walks_are_agreed_by_the_oracle():
    for wf in ("knowledge_asset", "regulation_single"):
        spec = load_spec(wf)
        model = model_mod.from_machine(wf, spec.machine())
        made, _ = W.return_walks(spec, model, "t")
        run = _run(wf, "returns", spec, made)
        assert run.step_findings == [] and run.disagreements() == []


# ── a wider cast ──
def test_an_assigned_person_who_is_not_the_author():
    cov = cspec.load("card2_policy_analysis_individual")
    v = cov.variants["author_apart"]
    assert v.owner == "au" and v.assign["analyst"] == ["an"] and "au" in v.people and "au" not in cov.base.people


# ── a version number that does not exist ──
def test_a_missing_version_number_is_refused_like_a_missing_document():
    spec = load_spec("card1_policy_analysis_simple")
    from evalkit.paths import generate

    ps = generate("card1_policy_analysis_simple")
    run = _run("card1_policy_analysis_simple", "standard", spec, ps.paths)
    missing = [r for r in run.records if r.get("missing_number")]
    assert missing and all(r["existence_checked"] and not r["existence_leak"] and r["got"] == [] for r in missing)


# ── people who move ──
@pytest.mark.parametrize("name", ["member_leaves", "outsider_arrives"])
def test_a_move_of_an_unnamed_person_agrees_with_the_oracle(name):
    wf = "card1_policy_analysis_simple"
    cov = cspec.load(wf)
    model = model_mod.from_machine(wf, cov.base.machine())
    from evalkit.paths import generate

    mv = [m for m in cov.moves if m.name == name]
    made = W.moved_walks(cov.base, model, generate(wf).paths, mv, "t")
    assert made
    run = _run(wf, "moves", cov.base, made)
    assert run.step_findings == [] and run.disagreements() == []


def _document_unit_is_fixed() -> bool:
    import dataclasses

    from docflow.stores.documents import Document

    return "unit" in {f.name for f in dataclasses.fields(Document)}


@pytest.mark.xfail(condition=not _document_unit_is_fixed(), strict=True, reason="this engine takes a document's unit from its author's current unit")
def test_a_move_of_the_author():
    wf = "card1_policy_analysis_simple"
    cov = cspec.load(wf)
    model = model_mod.from_machine(wf, cov.base.machine())
    from evalkit.paths import generate

    made = W.moved_walks(cov.base, model, generate(wf).paths, [m for m in cov.moves if m.name == "author_leaves"], "t")
    assert _run(wf, "moves", cov.base, made).disagreements() == []


# ── concurrent approvals (needs the world's writer lock) ──
@pytest.mark.skipif(not hasattr(World, "reading"), reason="this engine has no writer lock: concurrent actions race (the test finds it)")
@pytest.mark.parametrize("workflow", sorted(concurrent.TARGETS))
@pytest.mark.parametrize("mode", ["all_at_once", "duplicates"])
def test_concurrent_approvals(workflow, mode, tmp_path):
    import sys

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(10):
            r = concurrent.repetition(workflow, "memory", 3, mode, tmp_path)
            assert r["problems"] == []
    finally:
        sys.setswitchinterval(old)


# ── planted faults of the concurrent-approval check: it must find each, and a clean run must find none ──
@pytest.mark.skipif(not hasattr(World, "reading"), reason="this engine has no writer lock: concurrent actions race (the test finds it)")
@pytest.mark.parametrize("workflow", ["card7_official_document", "knowledge_asset"])
@pytest.mark.parametrize("mode", ["all_at_once", "duplicates"])
def test_a_lost_approval_is_found_and_a_clean_run_is_not(workflow, mode, tmp_path):
    import sys

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        clean = concurrent.repetition(workflow, "memory", 3, mode, tmp_path)
        assert clean["problems"] == []
        with concurrent.planted("lose_approval"):
            planted = concurrent.repetition(workflow, "memory", 3, mode, tmp_path)
        assert planted["problems"], "an approval accepted but not recorded was not found"
        assert concurrent.repetition(workflow, "memory", 3, mode, tmp_path)["problems"] == []  # the fault is removed again after the run
    finally:
        sys.setswitchinterval(old)


@pytest.mark.skipif(not hasattr(World, "reading"), reason="this engine has no writer lock: concurrent actions race (the test finds it)")
@pytest.mark.parametrize("plant", ["lose_approval", "majority_met_by_one_approval"])
def test_every_planted_fault_is_found_in_the_rows_it_applies_to_and_no_other_row_changes(plant, capfd):
    # exit 0 only if the fault is found in every row of its workflows and the other workflows' rows stay clean (a majority met by one approval changes the knowledge asset only)
    assert concurrent.main(["--plant", plant, "--reps", "2", "--store", "world"]) == 0
    out = capfd.readouterr().out
    assert f"PLANT {plant}: found in" in out


def test_an_unknown_plant_is_refused():
    with pytest.raises(SystemExit):
        concurrent.main(["--plant", "no_such_fault", "--reps", "1"])


# ── mixed returns: two different cycles one after the other ──
def test_mixed_return_walks_leave_two_different_older_versions():
    wf = "knowledge_asset"
    spec = load_spec(wf)
    model = model_mod.from_machine(wf, spec.machine())
    made, _ = W.return_walks(spec, model, "t", mixed=True)
    assert made
    keys = [k for p in made for k in W.keys_of(spec, model, p.attrs, p.steps)]  # every situation along every walk
    assert any(len({v for v in k[2] if v is not None and v < k[1]}) >= 2 for k in keys)  # two different versions older than the newest are each the version as of some state
    run = _run(wf, "returns:mixed", spec, made)
    assert run.step_findings == [] and run.disagreements() == []


# ── another order of approvers, an invited person ──
def test_another_first_approver_gives_other_pairs():
    wf = "knowledge_asset"
    cov = cspec.load(wf)
    firsts = []
    for name in ("first_c2", "first_c3"):
        spec = cov.variants[name]
        assert list(spec.people)[0] == {"first_c2": "c2", "first_c3": "c3"}[name]
        model = model_mod.from_machine(wf, spec.machine())
        from evalkit.paths import generate

        paths = generate(wf, spec=spec).paths
        approvals = [s.actor for p in paths for s in p.steps if s.action == "approve"]
        firsts.append(approvals[0])
    assert firsts[0] != firsts[1] and "c1" not in firsts


def test_naming_an_invited_person_to_the_committee_is_refused_by_both():
    wf = "knowledge_asset"
    cov = cspec.load(wf)
    spec = cov.variants["invited_member"]
    assert spec.invited == ["c4"] and cov.checks["invited_member"][0]["state"] == "awaiting_committee" and cov.checks["invited_member"][0]["action"] == "form_committee"  # the committee is named when it is formed
    from evalkit.coverage.suite import build_sets, make_run

    cs = next(s for s in build_sets(wf, {"variants"}) if s.label == "variant:invited_member")
    run = make_run(wf, cs, cs.walks[:2]).run()
    checks = [r for r in run.records if r["channel"] == "action_check"]
    assert checks and all(r["want"] is False and r["got"] is False and r["agree"] for r in checks)
    assert run.disagreements() == []


# ── a comparator must be installed, in every situation ──
def test_a_comparator_is_installed_in_every_situation_and_a_missing_install_fails():
    wf = "card1_policy_analysis_simple"
    spec = load_spec(wf)
    from evalkit.paths import generate

    walks = generate(wf).paths
    model = model_mod.from_machine(wf, spec.machine())
    calls = []
    run = CoverageRun(wf, spec, model, walks, label="x", install=lambda world: calls.append(1)).run()
    assert len(calls) == sum(len(p.steps) + 1 for p in walks) and run.installs == len(calls)

    run.installs -= 1  # one situation without the comparator
    with pytest.raises(RuntimeError, match="installed"):
        run.check_installed()


def test_the_install_follows_a_move():
    wf = "card1_policy_analysis_simple"
    cov = cspec.load(wf)
    model = model_mod.from_machine(wf, cov.base.machine())
    from evalkit.paths import generate

    made = W.moved_walks(cov.base, model, generate(wf).paths, [m for m in cov.moves if m.name == "member_leaves"], "t")
    seen = []
    CoverageRun(wf, cov.base, model, made[:1], label="m", install=lambda world: seen.append(world.users["staff"].unit)).run()
    assert "U1" in seen and "U2" in seen  # decided with the person before and after the move


# ── walk files ──
def test_walk_files_give_back_the_same_walks(tmp_path):
    from evalkit.coverage import suite, walkfile

    wf = "regulation_single"
    sets = suite.build_sets(wf, {"standard", "returns", "mixed"})
    rows = walkfile.write(tmp_path, wf, sets)
    assert {r["file"] for r in rows} == {walkfile.fname(wf, s.label) for s in sets}
    for s, r in zip(sets, rows):
        back = walkfile.read(tmp_path / r["file"])
        assert back.label == s.label and back.variant == s.variant
        assert [(w.id, w.attrs, [x.to_json() for x in w.steps]) for w in back.walks] == [(w.id, w.attrs, [x.to_json() for x in w.steps]) for w in s.walks]
    assert walkfile.set_hash(rows) == walkfile.set_hash(list(reversed(rows)))
    again = walkfile.write(tmp_path, wf, suite.build_sets(wf, {"standard", "returns", "mixed"}))
    assert [r["sha256"] for r in again] == [r["sha256"] for r in rows]  # made twice, the same bytes


# ── jobs, slices, shards and their merge ──
VERDICTS = {"regulation_single": {"h1": {"verdict": "gap", "desc": "d1"}, "h2": {"verdict": "equivalent", "desc": "d2"}, "h3": {"verdict": "cast_limit", "desc": "d3"}}}


@pytest.fixture
def walk_dir(tmp_path):
    from evalkit.coverage import suite, walkfile

    rows = walkfile.write(tmp_path, "regulation_single", suite.build_sets("regulation_single", {"standard", "returns", "mixed", "moves"}))
    (tmp_path / "manifest.json").write_text(json.dumps(rows))
    return tmp_path


def _clean(job, requests=10):
    return {"id": job["id"], "requests": requests, "bad": 0, "step_findings": 0, "first": [], "seconds": 0.1}


def _results(jobs, kill=lambda j: False, **change):
    out = []
    for j in jobs:
        r = _clean(j)
        if j["hash"] is not None and kill(j):
            r["bad"] = 1
        out.append({**r, **change.get(j["id"], {})})
    return out


def _shards(walk_dir, n, kill=lambda j: False, every=True, kinds=None, **change):
    from evalkit.coverage import survivors as S

    all_jobs = S.jobs(walk_dir, every, kinds, VERDICTS)
    by_id = {r["id"]: r for r in _results(all_jobs, kill, **change)}
    return all_jobs, [S.shard_file(S.walkfile.manifest_hash(walk_dir), i, n, [by_id[j["id"]] for j in S.shard_of(all_jobs, i, n)], every, kinds, S.verdicts_hash(VERDICTS), "code-1") for i in range(n)]


def test_every_job_is_in_exactly_one_shard_and_every_slice_is_a_job(walk_dir):
    from evalkit.coverage import survivors as S

    every = S.jobs(walk_dir, True, None, VERDICTS)
    rows = [r for r in S.manifest(walk_dir) if r["walks"] > 0]
    assert len({j["id"] for j in every}) == len(every)
    assert len(every) == 4 * sum(S.slices_of(r["walks"]) for r in rows)  # the original and three mutants, every slice of every set that has walks
    assert any(j["slice"][1] > 1 for j in every)  # a big set is cut
    assert all(j["slice"][0] < j["slice"][1] for j in every)
    for r in rows:  # the slices of a set hold every walk once
        n = S.slices_of(r["walks"])
        assert sorted(i for k in range(n) for i in range(r["walks"])[k::n]) == list(range(r["walks"]))
    assert {j["hash"] for j in S.jobs(walk_dir, False, None, VERDICTS)} == {None, "h1", "h3"}
    assert {j["set"] for j in S.jobs(walk_dir, True, {"standard"}, VERDICTS)} == {"standard"}
    assert all(r["walks"] > 0 for r in rows) and not any(j["set"] == "returns:mixed" for j in every)  # a set with no walk is not a job
    for n in (1, 2, 5, 8, len(every), len(every) + 3):
        ids = [j["id"] for i in range(n) for j in S.shard_of(every, i, n)]
        assert sorted(ids) == sorted(j["id"] for j in every) and len(ids) == len(set(ids))


def test_the_merge_combines_shards_and_a_killed_slice_kills_the_mutant(walk_dir):
    from evalkit.coverage import survivors as S

    target = lambda j: j["hash"] == "h1" and j["set"] == "standard" and j["slice"][0] == 0
    every, shards = _shards(walk_dir, 4, target)
    res = S.merge_shards(shards, every, S.walkfile.manifest_hash(walk_dir), VERDICTS, True, None, S.manifest(walk_dir))
    assert res["killed"] == 1 and res["mutants"]["regulation_single:h1"]["killed_by"] == ["standard 0/1"]
    assert not res["mutants"]["regulation_single:h2"]["killed"] and res["mutants"]["regulation_single:h2"]["jobs"] == res["mutants"]["regulation_single:h1"]["jobs"]


def test_the_merge_refuses_a_set_on_which_the_original_disagrees(walk_dir):
    from evalkit.coverage import survivors as S

    every = S.jobs(walk_dir, True, None, VERDICTS)
    bad_original = next(j for j in every if j["hash"] is None)
    every, shards = _shards(walk_dir, 3, lambda j: True, **{bad_original["id"]: {"bad": 5}})  # every mutant "kills" it, and so does the original
    with pytest.raises(S.MergeError, match="original workflow disagrees"):
        S.merge_shards(shards, every, S.walkfile.manifest_hash(walk_dir), VERDICTS, True, None, S.manifest(walk_dir))
    every, shards = _shards(walk_dir, 3, **{bad_original["id"]: {"step_findings": 1}})
    with pytest.raises(S.MergeError, match="original workflow disagrees"):
        S.merge_shards(shards, every, S.walkfile.manifest_hash(walk_dir), VERDICTS, True, None, S.manifest(walk_dir))


def test_the_merge_refuses_a_surviving_mutant_asked_another_number_of_requests(walk_dir):
    from evalkit.coverage import survivors as S

    every = S.jobs(walk_dir, True, None, VERDICTS)
    j = next(j for j in every if j["hash"] == "h2")
    every, shards = _shards(walk_dir, 3, **{j["id"]: {"requests": 9}})
    with pytest.raises(S.MergeError, match="asked 9 requests"):
        S.merge_shards(shards, every, S.walkfile.manifest_hash(walk_dir), VERDICTS, True, None, S.manifest(walk_dir))


@pytest.mark.parametrize("what", ["missing_shard", "repeated_shard", "other_shard_count", "other_walks", "missing_job", "missing_slice", "repeated_job", "unexpected_job", "job_error",
                                  "walks_changed", "other_all", "other_only"])
def test_the_merge_refuses(walk_dir, what):
    from evalkit.coverage import survivors as S

    every, shards = _shards(walk_dir, 4)
    h, flag, kinds = S.walkfile.manifest_hash(walk_dir), True, None
    if what == "missing_shard":
        shards = shards[:3]
    elif what == "repeated_shard":
        shards = shards + [shards[0]]
    elif what == "other_shard_count":
        shards[1] = {**shards[1], "of": 5}
    elif what == "other_walks":
        shards[2] = {**shards[2], "walk_set_sha256": "0" * 64}
    elif what == "missing_job":
        shards[0] = {**shards[0], "results": shards[0]["results"][1:]}
    elif what == "missing_slice":
        i = next(i for i, j in enumerate(every) if j["slice"][1] > 1 and j["hash"] == "h1")
        victim = every[i]["id"]
        shards = [{**s, "results": [r for r in s["results"] if r["id"] != victim]} for s in shards]
    elif what == "repeated_job":
        shards[1] = {**shards[1], "results": shards[1]["results"] + [shards[0]["results"][0]]}
    elif what == "unexpected_job":
        shards[3] = {**shards[3], "results": shards[3]["results"] + [{"id": "regulation_single:zz:none.json:0/1", "requests": 1, "bad": 0, "step_findings": 0, "first": []}]}
    elif what == "job_error":
        shards[0]["results"][0] = {"id": shards[0]["results"][0]["id"], "error": "boom"}
    elif what == "walks_changed":
        h = "f" * 64
    elif what == "other_all":
        flag = False
    elif what == "other_only":
        kinds = {"standard"}
    with pytest.raises(S.MergeError):
        S.merge_shards(shards, every, h, VERDICTS, flag, kinds, S.manifest(walk_dir))


def test_a_job_runs_on_a_mutant_and_the_original_and_a_changed_walk_file_is_an_error(walk_dir):
    from evalkit import mutate
    from evalkit.coverage import survivors as S

    h = next(m["hash"] for m in mutate.generate_mutants(load_spec("regulation_single").workflow_path) if m.get("status") == "pending")
    rows = {r["file"]: r for r in S.manifest(walk_dir)}
    f = next(f for f in rows if f.endswith("__standard.json"))
    base = S.run_job(walk_dir, rows, {"id": "o", "workflow": "regulation_single", "hash": None, "file": f, "set": "standard", "slice": [0, 1]})
    mut = S.run_job(walk_dir, rows, {"id": "m", "workflow": "regulation_single", "hash": h, "file": f, "set": "standard", "slice": [0, 1]})
    assert "error" not in base and base["bad"] == 0 and base["step_findings"] == 0 and base["requests"] > 0
    assert "error" not in mut and (mut["bad"] or mut["step_findings"] or mut["requests"] == base["requests"])
    (walk_dir / f).write_bytes((walk_dir / f).read_bytes() + b" ")
    assert "differs from the manifest" in S.run_job(walk_dir, rows, {"id": "m", "workflow": "regulation_single", "hash": h, "file": f, "set": "standard", "slice": [0, 1]})["error"]
    with pytest.raises(ValueError, match="differs from the manifest"):
        S.walkfile.manifest_hash(walk_dir)


# ── what makes a kill ──
def test_a_kill_needs_a_difference_and_a_clean_original():
    from evalkit.coverage.kill import OriginalDisagrees, RequestCountDiffers, verdict

    ok = {"requests": 10, "bad": 0, "step_findings": 0, "first": []}
    assert verdict(ok, ok) == "survives"
    assert verdict(ok, {**ok, "bad": 1}) == "killed" and verdict(ok, {**ok, "step_findings": 1, "requests": 3}) == "killed"
    with pytest.raises(OriginalDisagrees):
        verdict({**ok, "bad": 4}, {**ok, "bad": 4})  # the same difference in the original is no kill
    with pytest.raises(OriginalDisagrees):
        verdict({**ok, "step_findings": 1}, ok)
    with pytest.raises(RequestCountDiffers):
        verdict(ok, {**ok, "requests": 9})


def test_a_crash_on_a_mutant_that_the_unmutated_workflow_does_not_have_is_a_kill(monkeypatch):
    from pathlib import Path

    from evalkit import mutate

    from evalkit.worlds import load_spec

    real = mutate.Run
    original = {"text": Path(load_spec("regulation_single").workflow_path).read_text(encoding="utf-8")}

    class Marked(real):
        def __init__(self, *a, machine=None, **k):
            super().__init__(*a, machine=machine, **k)
            self._given = machine

        def run(self, *a, **k):
            if self._given is not None and self._given.source != original["text"]:
                raise RuntimeError("boom")
            return super().run(*a, **k)

    monkeypatch.setattr(mutate, "Run", Marked)
    res = mutate.analyse("regulation_single", seed=0, limit=3)
    t = res["total"]
    assert res["clean_run_crash"] is None and all(c["crash_class"] == "crash_kill" for c in res["crashed"])
    assert (t["crash_kills"], t["harness_faults"], t["judged"], t["killed"], t["denominator"], t["score"]) == (3, 0, 0, 3, 3, 1.0)
    assert t["definition"] == mutate.DEFINITION and mutate.score_of(res["records"], res["crashed"]) == {"killed": 3, "denominator": 3, "score": 1.0}
    assert all(r["killed_by_crash"] and r["killed"] for r in res["records"])
    assert "crash kills, in the score): 3" in mutate.to_markdown(res)


def test_a_crash_that_the_unmutated_workflow_has_too_is_a_harness_fault_left_out_and_counted(monkeypatch):
    from evalkit import mutate

    real = mutate.Run

    class Marked(real):
        def __init__(self, *a, machine=None, **k):
            super().__init__(*a, machine=machine, **k)
            self._given = machine

        def run(self, *a, **k):
            if self._given is not None:  # every machine passed in, the unmutated one too
                raise RuntimeError("boom")
            return super().run(*a, **k)

    monkeypatch.setattr(mutate, "Run", Marked)
    res = mutate.analyse("regulation_single", seed=0, limit=3)
    t = res["total"]
    assert "boom" in res["clean_run_crash"] and all(c["crash_class"] == "harness_fault" for c in res["crashed"])
    assert (t["crash_kills"], t["harness_faults"], t["denominator"], t["score"]) == (0, 3, 0, None) and res["records"] == []
    assert len(res["harness_faults"]) == 3
    assert "harness faults, left out of the score): 3" in mutate.to_markdown(res)


# ── a decision is keyed on the cast, not on the set of walks ──
def test_the_same_decision_in_two_sets_of_one_cast_is_one_decision():
    from evalkit.coverage import suite

    wf = "regulation_single"
    sets = {s.label: s for s in suite.build_sets(wf, {"standard", "returns"})}
    a, b = suite.make_run(wf, sets["standard"]).run(), suite.make_run(wf, sets["returns"]).run()
    assert a.decisions & b.decisions  # the creation situation and others are the same decision
    assert len(a.decisions | b.decisions) < len(a.decisions) + len(b.decisions)


def test_the_routes_the_returns_leave_out_are_counted():
    from evalkit import model as M
    from evalkit.coverage import walks as W

    for wf in ("card1_policy_analysis_simple", "regulation_single", "knowledge_asset"):
        m = M.from_machine(wf, load_spec(wf).machine())
        lim = W.route_limits(m)
        assert set(lim) == {"head_routes_not_used", "cycle_routes_not_used", "tail_routes_not_used"} and all(v >= 0 for v in lim.values())


# ── a limited merge is recorded and refused unless asked for ──
def test_a_merge_that_leaves_out_sets_is_refused_unless_partial_and_says_what_it_left_out(walk_dir):
    from evalkit.coverage import survivors as S

    kinds = {"standard", "returns"}
    every, shards = _shards(walk_dir, 3, kinds=kinds)
    rows, h = S.manifest(walk_dir), S.walkfile.manifest_hash(walk_dir)
    with pytest.raises(S.MergeError, match="not complete"):
        S.merge_shards(shards, every, h, VERDICTS, True, kinds, rows)
    res = S.merge_shards(shards, every, h, VERDICTS, True, kinds, rows, partial=True)
    assert res["complete"] is False and res["kinds"] == ["returns", "standard"] and res["all"] is True
    assert res["left_out_sets"] and all(x.startswith("regulation_single moves:") for x in res["left_out_sets"])
    with pytest.raises(S.MergeError, match="partial"):
        S.table(res)
    every, shards = _shards(walk_dir, 3, every=False)  # not run with --all
    with pytest.raises(S.MergeError, match="not complete"):
        S.merge_shards(shards, every, h, VERDICTS, False, None, rows)


def test_a_complete_merge_gives_a_table(walk_dir):
    from evalkit.coverage import survivors as S

    every, shards = _shards(walk_dir, 3, lambda j: j["hash"] == "h1" and j["set"] == "standard")
    res = S.merge_shards(shards, every, S.walkfile.manifest_hash(walk_dir), VERDICTS, True, None, S.manifest(walk_dir))
    assert res["complete"] is True and res["left_out_sets"] == []
    t = S.table(res)
    assert "| regulation_single | 3 | 1 |" in t and "equivalent" not in t and "Full sets" in t


def test_a_run_that_reaches_no_situation_fails_when_a_comparator_was_given():
    wf = "card1_policy_analysis_simple"
    spec = load_spec(wf)
    model = model_mod.from_machine(wf, spec.machine())
    with pytest.raises(RuntimeError, match="reach"):
        CoverageRun(wf, spec, model, [], label="x", install=lambda world: None).run()


def test_the_merge_needs_the_manifest_and_an_original_job_for_every_slice(walk_dir):
    from evalkit.coverage import survivors as S

    every, shards = _shards(walk_dir, 3, kinds={"standard"})
    h = S.walkfile.manifest_hash(walk_dir)
    with pytest.raises(TypeError):  # a limited merge cannot be made without saying what the manifest holds
        S.merge_shards(shards, every, h, VERDICTS, True, {"standard"})
    every, shards = _shards(walk_dir, 3)
    without_original = [j for j in every if not (j["hash"] is None and j["slice"][0] == 0 and j["set"] == "standard")]
    shards = [{**s, "results": [r for r in s["results"] if r["id"] in {j["id"] for j in without_original}]} for s in shards]
    with pytest.raises(S.MergeError, match="no job of the original workflow"):
        S.merge_shards(shards, without_original, h, VERDICTS, True, None, S.manifest(walk_dir))


def test_the_survivor_merge_refuses_shards_made_for_another_list_of_mutants(walk_dir):
    from evalkit.coverage import survivors as S

    every, shards = _shards(walk_dir, 2)
    shards[1] = {**shards[1], "verdicts_sha256": "x"}
    with pytest.raises(S.MergeError, match="list of mutants"):
        S.merge_shards(shards, every, S.walkfile.manifest_hash(walk_dir), VERDICTS, True, None, S.manifest(walk_dir))
    assert S.merge_shards(_shards(walk_dir, 2)[1], every, S.walkfile.manifest_hash(walk_dir), VERDICTS, True, None, S.manifest(walk_dir))["verdicts_sha256"] == S.verdicts_hash(VERDICTS)


def test_the_survivor_jobs_need_the_list_of_mutants_to_be_given(walk_dir):
    from evalkit.coverage import survivors as S

    with pytest.raises(ValueError, match="list of mutants"):
        S.jobs(walk_dir, True, None, None)


# ── a set result is used again only if it was made from the same walks and code ──
def test_a_set_result_made_from_other_walks_code_store_or_options_is_not_used_again(walk_dir, tmp_path):
    from evalkit.coverage import final

    file = json.loads((walk_dir / "manifest.json").read_text())[0]["file"]
    path = tmp_path / "r.json"
    good = {"repo": "memory", **final.made_from(walk_dir, file, "memory", 10, None)}
    path.write_text(json.dumps(good))
    assert final.result_is_current(path, walk_dir, file, "memory", 10, None)
    for change in ({"code_sha256": "x"}, {"walk_file_sha256": "x"}, {"repo": "postgres"}, {"agree_every": 1}, {"limit": 5}, {"error": "boom"}):
        path.write_text(json.dumps({**good, **change}))
        assert not final.result_is_current(path, walk_dir, file, "memory", 10, None), change
    assert not final.result_is_current(tmp_path / "missing.json", walk_dir, file, "memory", 10, None)


def _run_dir(walk_dir, tmp_path, hashes=None, **change_for):
    """A run directory with a (synthetic) result for every set with walks; `hashes[file]` are the decision hashes of that set; `change_for[file]` changes that result."""
    from evalkit.coverage import final, provenance

    rows = [r for r in json.loads((walk_dir / "manifest.json").read_text()) if r["walks"] > 0]
    prov = provenance.collect()
    prov["walks"] = {"directory": str(walk_dir), "filters": {"only": None, "workflows": ["regulation_single"]}, "sets": len(rows), "walks": 0, "sha256": "x"}
    out = tmp_path / "out"
    (out / "sets").mkdir(parents=True, exist_ok=True)

    def write(r, **change):
        hs = (hashes or {}).get(r["file"], ["h"])
        res = {"workflow": r["workflow"], "set": r["set"], "kind": final.kind_of(r["set"]), "repo": "memory", "walks": r["walks"], "situations": 1, "requests": 1, "channels": {},
               "decisions": len(hs), "probe_decisions": 0, "disagreements": 0, "step_findings": [], "first_disagreements": [], "decision_hashes": hs, "probe_decision_hashes": [], "seconds": 0,
               **final.made_from(walk_dir, r["file"], "memory", 0, None), **change}
        (out / "sets" / r["file"]).write_text(json.dumps(res))

    for r in rows:
        write(r, **change_for.get(r["file"], {}))
    return out, prov, rows, write


def test_a_merge_refuses_results_of_other_sets_missing_ones_and_ones_from_other_code_or_another_walk_file(walk_dir, tmp_path):
    from evalkit.coverage import final

    out, prov, rows, write = _run_dir(walk_dir, tmp_path)
    assert final.merge(out, prov)["totals"]["walks"] == sum(r["walks"] for r in rows)
    (out / "sets" / "regulation_single__other.json").write_text("{}")
    with pytest.raises(RuntimeError, match="not part of this run"):
        final.merge(out, prov)
    (out / "sets" / "regulation_single__other.json").unlink()
    (out / "sets" / rows[0]["file"]).unlink()
    with pytest.raises(RuntimeError, match="missing"):
        final.merge(out, prov)
    write(rows[0], code_sha256="x")
    with pytest.raises(RuntimeError, match="not made by this code"):
        final.merge(out, prov)
    write(rows[0], walk_file_sha256=rows[1]["sha256"])  # made from another set's walk file: each result is checked against ITS file's hash
    with pytest.raises(RuntimeError, match="not made by this code"):
        final.merge(out, prov)


def test_a_merge_needs_the_provenance_and_writes_no_result_for_sets_that_disagree_errored_or_differ_between_the_stores(walk_dir, tmp_path):
    from evalkit.coverage import final

    out, prov, rows, write = _run_dir(walk_dir, tmp_path)
    with pytest.raises(RuntimeError, match="provenance.json is missing"):
        final.merge(out)
    for change, why in (({"disagreements": 3}, "disagreeing requests"), ({"step_findings": [{"what": "x"}]}, "step findings"), ({"error": "boom"}, "error boom"),
                        ({"store_agreement": {"compared_with": "postgres", "walks": 1, "differences": 2, "requests": 5, "other_requests": 5, "first": []}}, "two stores differ"),
                        ({"store_agreement": {"compared_with": "postgres", "walks": 1, "differences": 0, "requests": 5, "other_requests": 4, "first": []}}, "two stores differ")):
        write(rows[0], **change)
        with pytest.raises(RuntimeError, match=why):
            final.merge(out, prov)
        s = final.merge(out, prov, diagnose=True)  # written, and marked
        assert s["result"] is False and s["problems"] and (out / "table.md").read_text().startswith("**NOT A RESULT")
    write(rows[0])
    s = final.merge(out, prov)
    assert s["result"] is True and not (out / "table.md").read_text().startswith("**NOT A RESULT")


def test_the_distinct_decisions_of_a_workflow_are_the_union_of_its_sets_and_a_kind_is_the_union_of_its_sets(walk_dir, tmp_path):
    from evalkit.coverage import final

    rows = [r for r in json.loads((walk_dir / "manifest.json").read_text()) if r["walks"] > 0]
    kinds = {}
    for r in rows:
        kinds.setdefault(final.kind_of(r["set"]), []).append(r)
    multi = next(k for k, rs in kinds.items() if len(rs) > 1)  # a kind with more than one set
    hashes = {r["file"]: [f"{r['file']}-own", "shared"] for r in rows}
    out, prov, _, _ = _run_dir(walk_dir, tmp_path, hashes=hashes)
    summary = final.merge(out, prov)
    wf_total = len({h for hs in hashes.values() for h in hs})
    assert summary["totals"]["distinct_decisions"] == wf_total < sum(len(hs) for hs in hashes.values())  # not the sum over sets
    table = (out / "table.md").read_text()
    n_multi = len({h for r in kinds[multi] for h in hashes[r["file"]]})
    assert f"| regulation_single | {multi} | {len(kinds[multi])} | {n_multi:,} |" in table and n_multi == len(kinds[multi]) + 1  # the union of the kind, not its largest set


def test_the_merge_gives_the_upper_bound_over_the_walk_sets_distinct_decisions_and_changes_no_count(walk_dir, tmp_path):
    """The 95% Wilson upper bound over the distinct decisions (each once within its workflow), at 0 disagreements 3.8415/(n + 3.8415),
    next to the bound over the requests; the definition is that of evalkit.decisions; the counts and the rows of the table are those without the bound."""
    from evalkit import decisions
    from evalkit.coverage import final
    from evalkit.report import wilson_upper

    rows = [r for r in json.loads((walk_dir / "manifest.json").read_text()) if r["walks"] > 0]
    hashes = {r["file"]: [f"{r['file']}-own", "shared"] for r in rows}
    out, prov, _, _ = _run_dir(walk_dir, tmp_path, hashes=hashes)
    s = final.merge(out, prov)
    n = len({h for hs in hashes.values() for h in hs})
    b = s["totals"]["upper_bounds"]
    assert b["definition"] == decisions.DEFINITION and "whatever the channel" in b["definition"]
    w = b["by_workflow"]["regulation_single"]
    assert (w["distinct_decisions"], w["requests"], w["disagreeing_requests"]) == (n, len(rows), 0) == (s["totals"]["distinct_decisions"], s["totals"]["requests"], 0)
    assert w["upper_over_decisions"] == wilson_upper(0, n) == pytest.approx(3.8415 / (n + 3.8415), rel=1e-4)
    assert w["upper_over_requests"] == wilson_upper(0, len(rows)) and b["all_workflows"] == w
    table = (out / "table.md").read_text()
    assert f"| regulation_single | {n:,} | {len(rows):,} | 0 | {wilson_upper(0, n):.4%} | {wilson_upper(0, len(rows)):.4%} |" in table
    kept = [line for line in table.splitlines() if line.startswith("| regulation_single | ") and line.count("|") == 10]  # the rows of the set table: 9 cells, as before
    assert kept and all("%" not in line for line in kept)
    assert f"\nTotal: {n:,} distinct decisions (each decision once within its workflow" in table  # the total line as before the bound


def test_with_disagreements_the_bound_over_decisions_is_not_given_but_over_requests_it_is(walk_dir, tmp_path):
    """The sets record disagreements per request, not per decision: the bound over decisions is not guessed."""
    from evalkit.coverage import final
    from evalkit.report import wilson_upper

    out, prov, rows, write = _run_dir(walk_dir, tmp_path)
    write(rows[0], disagreements=2)
    w = final.merge(out, prov, diagnose=True)["totals"]["upper_bounds"]["by_workflow"]["regulation_single"]
    assert w["upper_over_decisions"] is None and w["upper_over_requests"] == wilson_upper(2, len(rows)) and w["disagreeing_requests"] == 2
    assert "not given (disagreements are recorded per request)" in (out / "table.md").read_text()


def test_the_request_for_a_version_number_that_does_not_exist_is_a_decision_of_its_own():
    from evalkit.coverage import final
    from evalkit.coverage.run import kind_of

    assert kind_of({"channel": "get_version", "target": "d@3", "missing_number": True}) == "open@missing" == kind_of({"channel": "tool_get_version", "target": "d@4", "missing_number": True})
    assert kind_of({"channel": "get_version", "target": "d@3"}) == "open@3"
    assert final.is_probe(("w", "v", (), (), (), "open@missing")) and not final.is_probe(("w", "v", (), (), (), "open@3"))
    assert kind_of({"channel": "get", "target": "d"}) == kind_of({"channel": "tool_get", "target": "d"}) == "open"  # one decision however many channels ask it


def test_a_set_run_asks_every_walk_of_its_set_and_a_survivor_job_every_walk_of_its_slice(walk_dir, tmp_path):
    from evalkit.coverage import final, survivors as S
    from evalkit.coverage.suite import make_run
    from evalkit.coverage import walkfile

    rows = {r["file"]: r for r in S.manifest(walk_dir)}
    f = next(f for f in rows if f.endswith("__standard.json") and rows[f]["walks"] > 2)
    cs = walkfile.read_checked(walk_dir, f)
    whole = len(make_run("regulation_single", cs, everyone=True).run().records)
    res = final.job(("regulation_single", "standard", "memory", 0, None, str(walk_dir), str(tmp_path)))
    assert res["walks"] == len(cs.walks) and res["situations"] == sum(len(w.steps) + 1 for w in cs.walks)
    job = lambda k, m: S.run_job(walk_dir, rows, {"id": f"{k}/{m}", "workflow": "regulation_single", "hash": None, "file": f, "set": "standard", "slice": [k, m]})
    assert job(0, 1)["requests"] == whole  # a slice of the whole set asks everything
    assert job(0, 2)["requests"] + job(1, 2)["requests"] == whole  # two slices ask every walk between them


def test_a_set_run_reads_its_walk_file_only_if_it_is_the_one_the_manifest_names(walk_dir, tmp_path):
    from evalkit.coverage import final, walkfile

    row = next(r for r in json.loads((walk_dir / "manifest.json").read_text()) if r["walks"] > 0)
    (walk_dir / row["file"]).write_bytes((walk_dir / row["file"]).read_bytes() + b" ")
    with pytest.raises(ValueError, match="differs from the manifest"):
        walkfile.read_checked(walk_dir, row["file"])
    res = final.job((row["workflow"], row["set"], "memory", 0, None, str(walk_dir), str(tmp_path)))
    assert "differs from the manifest" in res["error"]


def _person_with_groups_and_positions():
    from evalkit.paths import WORKFLOWS

    for wf in WORKFLOWS:
        spec = load_spec(wf)
        for pid, p in spec.people.items():
            if p.get("groups") and p.get("positions"):
                return wf, pid
    raise AssertionError("no person with both groups and positions in any world")


@pytest.mark.parametrize("changes", [{"unit": "U9"}, {"org": "O9"}, {"groups": ["g9"]}, {"positions": ["p9"]}])
def test_a_move_changes_the_named_fields_and_leaves_the_others(changes):
    from evalkit.worlds import build_cast

    wf, person = _person_with_groups_and_positions()  # one who has groups and positions, so a fault that wipes either is seen
    spec = load_spec(wf)
    world = build_cast(spec, spec.machine())
    before = world.users[person]
    assert list(before.groups) and list(before.positions)
    W.apply_move(world, person, dict(changes))
    after = world.users[person]
    for field in ("unit", "org", "groups", "positions"):
        if field in changes:
            want = changes[field]
            assert (list(getattr(after, field)) == want) if isinstance(want, list) else (getattr(after, field) == want), field
        else:
            assert getattr(after, field) == getattr(before, field), field
    assert after.org_admin == before.org_admin and after.attrs == before.attrs


# ── what a result is pinned to: the engine, the oracle and the grid, the world files, and the cast a walk file was made for ──
def test_the_code_hash_covers_the_engine_the_workflow_files_the_oracle_the_grid_the_world_files_and_the_scenarios(tmp_path):
    from evalkit.coverage import provenance

    files = {"src/docflow/a.py": "1", "workflows/w.yml": "2", "eval/evalkit/oracle/o.py": "3", "eval/evalkit/coverage/run.py": "4", "eval/evalkit/worlds/w.yml": "5", "scenarios/s.yml": "6"}
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    base = provenance.code_hash(tmp_path)["sha256"]
    for name in files:
        (tmp_path / name).write_text(files[name] + "x")
        assert provenance.code_hash(tmp_path)["sha256"] != base, name
        (tmp_path / name).write_text(files[name])
    assert provenance.code_hash(tmp_path)["sha256"] == base


def test_a_walk_file_is_refused_when_the_cast_or_the_workflow_it_was_made_for_has_changed(walk_dir):
    import dataclasses

    from evalkit.coverage import walkfile

    spec = load_spec("regulation_single")
    assert walkfile.cast_sha256(spec) == walkfile.cast_sha256(load_spec("regulation_single"))
    person = next(iter(spec.people))
    moved = dataclasses.replace(spec, people={**spec.people, person: {**spec.people[person], "unit": "U-other"}})
    assert walkfile.cast_sha256(moved) != walkfile.cast_sha256(spec)
    row = next(r for r in json.loads((walk_dir / "manifest.json").read_text()) if r["walks"] > 0)
    d = json.loads((walk_dir / row["file"]).read_bytes())
    assert d["cast_sha256"] == walkfile.cast_sha256(spec)
    walkfile.from_json(d)
    with pytest.raises(ValueError, match="another cast"):
        walkfile.from_json({**d, "cast_sha256": "0" * 64})
    with pytest.raises(ValueError, match="another cast"):
        walkfile.from_json({k: v for k, v in d.items() if k != "cast_sha256"})


def test_the_survivor_command_line_does_not_fall_back_to_the_published_list_of_mutants(walk_dir):
    from evalkit.coverage import survivors as S

    with pytest.raises(SystemExit, match="--verdicts"):
        S.main(["list", "--walks", str(walk_dir), "--all"])


@pytest.mark.parametrize("which", ["suite", "pool"])
@pytest.mark.parametrize("fault", ["request", "step"])
def test_no_mutant_is_judged_when_the_original_workflow_disagrees_with_the_oracle(monkeypatch, which, fault):
    from evalkit import mutate

    real = mutate.Run

    class Disagreeing(real):
        def run(self, *a, **k):
            out = super().run(*a, **k)
            if (which == "pool") == bool(getattr(self, "everyone", False)):
                if fault == "request":
                    self.records[0]["agree"] = False
                else:
                    self.step_findings.append({"path": "p", "index": 0, "what": "planted"})
            return out

    monkeypatch.setattr(mutate, "Run", Disagreeing)
    with pytest.raises(mutate.OriginalDisagrees, match="disagrees with the oracle"):
        mutate.analyse("regulation_single", seed=0, limit=1)


def test_the_survivor_merge_refuses_shards_made_by_different_code(walk_dir):
    from evalkit.coverage import survivors as S

    every, shards = _shards(walk_dir, 2)
    other = [shards[0], {**shards[1], "code_sha256": "code-2"}]
    with pytest.raises(S.MergeError, match="same code"):
        S.merge_shards(other, every, S.walkfile.manifest_hash(walk_dir), VERDICTS, True, None, S.manifest(walk_dir))
    assert S.merge_shards(shards, every, S.walkfile.manifest_hash(walk_dir), VERDICTS, True, None, S.manifest(walk_dir))["code_sha256"] == "code-1"


# ── one document, two audiences, two versions ──
def _distinct_situations_by_set(workflow: str) -> dict[str, tuple[int, int]]:
    """For every set of the workflow (standard, variants, returns, mixed, moves, splits): the number of walks, and the number of distinct situations (`walks.situation_key`)
    along them in which one person is served the newest version and another person an older one. A situation reached by several walks, or twice in one walk, counts once."""
    out = {}
    for cs in suite.build_sets(workflow):
        pol, cast = load_policy(cs.spec.workflow_path), Cast.from_people(cs.spec.people)
        model = model_mod.from_machine(workflow, cs.spec.machine())
        found = set()
        for p in cs.walks:
            od = W.oracle_doc(cs.spec, pol, cast, p.attrs)
            for s in p.steps:
                if s.action == W.MOVE:
                    od.move(s.input["person"], **W.changes_of(s))
                elif not od.apply(s.actor, s.action, s.input, s.event).allowed:
                    break
                seen = {od.access(q) for q in cast} - {None}
                if od.version in seen and any(v < od.version for v in seen):
                    found.add(W.situation_key(od, model.states))
        out[cs.label] = (len(cs.walks), len(found))
    return out


def _versions_served_at_once(workflow: str) -> dict[str, int]:
    """For every set with walks: the number of steps after which two people are served different versions."""
    out = {}
    for cs in suite.build_sets(workflow):
        if not cs.walks:
            continue
        pol, cast = load_policy(cs.spec.workflow_path), Cast.from_people(cs.spec.people)
        n = 0
        for p in cs.walks:
            od = W.oracle_doc(cs.spec, pol, cast, p.attrs)
            for s in p.steps:
                if s.action == W.MOVE:
                    od.move(s.input["person"], **W.changes_of(s))
                elif not od.apply(s.actor, s.action, s.input, s.event).allowed:
                    break
                n += len({od.access(q) for q in cast} - {None}) > 1
        out[cs.label] = n
    return out


def test_knowledge_readers_keep_the_release_while_editors_get_the_newest_version():
    got = _distinct_situations_by_set("knowledge_asset")
    assert got["standard"] == (15, 4) and got["returns"] == (17, 32) and got["returns:mixed"] == (18, 52)  # (walks, distinct situations with two versions served; mixed: the committee formed anew after a return, deciding by majority)
    assert all(n > 0 for label, (walks, n) in got.items() if walks and not label.startswith(("moves", "splits")))  # a split vote decides on the first version: votes, not versions


OTHERS = ["card1_policy_analysis_simple", "card2_policy_analysis_individual", "policy_analysis_team_single", "policy_analysis_other_unit_single",
          "card5_policy_analysis_sensitive", "card7_official_document", "regulation_single"]


@pytest.mark.parametrize("workflow", OTHERS)
def test_in_the_other_workflows_everyone_with_access_is_served_the_same_version(workflow):
    served = _versions_served_at_once(workflow)
    assert "standard" in served and ("returns" in served) == (workflow != "card1_policy_analysis_simple")  # every set with walks was looked at; card 1 has no way back
    assert not any(served.values()), served  # no step of any walk, in any set, leaves two people with different versions


@pytest.mark.parametrize("workflow", OTHERS)
def test_in_the_other_workflows_a_state_serves_one_version_to_all_its_readers_and_an_upload_state_the_newest(workflow):
    import yaml
    from evalkit.worlds import load_spec as _load

    doc = yaml.safe_load(open(_load(workflow).workflow_path))
    assert doc.get("default_access") == "deny"  # a person no rule covers gets nothing
    for name, state in doc["states"].items():
        served = {json.dumps(r.get("serve", "latest")) for r in state.get("access", []) if r.get("role") != "none"}
        assert len(served) <= 1, (name, served)
        if "upload" in (state.get("on") or {}):
            assert served <= {json.dumps("latest")}, (name, served)


# ── the survivors command line: table reads the merged file only ──
def _merged_file(tmp_path, complete):
    import json

    res = {"complete": complete, "all": True, "kinds": None, "left_out_sets": [] if complete else ["w moves:x"], "jobs": 3, "walk_set_sha256": "a" * 64,
           "mutants": {"h1": {"workflow": "w", "killed": True}, "h2": {"workflow": "w", "killed": False}}}
    f = tmp_path / "merged.json"
    f.write_text(json.dumps(res))
    return f


def test_the_table_command_needs_the_merged_file_and_no_walk_files(tmp_path, capsys):
    from evalkit.coverage import survivors as S

    S.main(["table", str(_merged_file(tmp_path, True))])
    out = capsys.readouterr().out
    assert "| w | 2 | 1 |" in out and "| all | 2 | 1 |" in out


def test_the_table_command_refuses_a_partial_merge_with_its_message_and_no_traceback(tmp_path):
    from evalkit.coverage import survivors as S

    with pytest.raises(SystemExit, match="this merge is partial"):
        S.main(["table", str(_merged_file(tmp_path, False))])
    with pytest.raises(SystemExit, match="table needs one argument"):
        S.main(["table"])
    f = str(_merged_file(tmp_path, True))
    with pytest.raises(SystemExit, match="table needs one argument"):
        S.main(["table", f, f])


@pytest.mark.parametrize("cmd", ["list", "run", "merge"])
def test_the_commands_that_read_walks_say_so_when_walks_is_missing(cmd):
    from evalkit.coverage import survivors as S

    with pytest.raises(SystemExit, match=f"{cmd} needs --walks DIR"):
        S.main([cmd, "--verdicts", "v.json"])
    with pytest.raises(SystemExit, match="unknown command 'frob'"):
        S.main(["frob"])


# ── a document made without a group reaches its later states without ever entering the group head's review ──
NO_REVIEW = [
    ("policy_analysis_other_unit_single", "handed_over.access[2]: serve", "standard"),
    ("policy_analysis_other_unit_single", "handed_over.access[0]: find", "standard"),
    ("policy_analysis_other_unit_single", "shared_with_requesting_unit.access[4]: serve", "standard"),
    ("policy_analysis_team_single", "handed_over.access[2]: serve", "standard"),
    ("policy_analysis_team_single", "handed_over.access[0]: serve", "standard"),
]


@pytest.mark.parametrize("wf, change, label", NO_REVIEW)
def test_a_change_that_reads_the_review_version_of_a_document_made_without_a_group_is_killed_by_that_walk(wf, change, label):
    from evalkit import mutate
    from evalkit.coverage.kill import summarise, verdict

    cs = next(s for s in suite.build_sets(wf, {"standard", "variants"}) if s.label == label)
    walks = [w for w in cs.walks if w.attrs.get("group") == "none" and any(s.action == "submit_without_group" for s in w.steps)]
    assert walks, "the set has a walk that submits without a group"
    (m,) = [m for m in mutate.generate_mutants(load_spec(wf).workflow_path)
            if m.get("status") == "pending" and change in m["desc"] and m["desc"].endswith('-> {"from": "group_head_review"}')]
    original = summarise(suite.make_run(wf, cs, walks, everyone=True).run())
    mutant = summarise(suite.make_run(wf, cs, walks, everyone=True, fast=True, machine=mutate.load_mutant(m["text"])).run())
    assert verdict(original, mutant, label) == "killed"


@pytest.mark.parametrize("wf, change, label", NO_REVIEW)
def test_the_same_change_is_not_killed_without_the_walk_that_submits_without_a_group_or_when_the_machine_is_not_changed(wf, change, label):
    """Negative controls of the test above: the walk that submits without a group is what kills it, and an unchanged machine is never killed."""
    from evalkit import mutate
    from evalkit.coverage.kill import summarise, verdict

    cs = next(s for s in suite.build_sets(wf, {"standard", "variants"}) if s.label == label)
    skips = lambda w: any(s.action == "submit_without_group" for s in w.steps)
    (m,) = [m for m in mutate.generate_mutants(load_spec(wf).workflow_path)
            if m.get("status") == "pending" and change in m["desc"] and m["desc"].endswith('-> {"from": "group_head_review"}')]
    others = [w for w in cs.walks if not skips(w)][:3]
    assert others and not any(skips(w) for w in others)
    original = summarise(suite.make_run(wf, cs, others, everyone=True).run())
    mutant = summarise(suite.make_run(wf, cs, others, everyone=True, fast=True, machine=mutate.load_mutant(m["text"])).run())
    assert verdict(original, mutant, label) == "survives"  # without that walk the mutant is not told from the original
    walks = [w for w in cs.walks if skips(w)][:1]
    same = summarise(suite.make_run(wf, cs, walks, everyone=True, fast=True, machine=load_spec(wf).machine()).run())
    assert verdict(summarise(suite.make_run(wf, cs, walks, everyone=True).run()), same, label) == "survives"  # the unchanged machine as the mutant


def test_no_person_can_be_in_the_group_that_a_document_made_without_a_group_has():
    """Why the rule `position group_head, same group` of the state `submitted` covers nobody on a document made without a group (so changing its `find` to the review version changes no answer): no person is in the group `none`."""
    with pytest.raises(ValueError, match="not the name of a group a person can be in"):
        from evalkit.worlds import build_world

        spec = load_spec("policy_analysis_team_single")
        build_world(spec, {"group": "g1"}, model_mod.from_machine(spec.workflow, spec.machine()).machine).add_user("g_none", groups=["none"], positions=["group_head"])


# ── every refused open of the walk sets, asked again through the agent endpoint ──
def test_the_walk_sets_ask_every_refused_open_through_the_agent_endpoint():
    pytest.importorskip("fastapi")
    from evalkit.paths import generate

    spec = load_spec("card1_policy_analysis_simple")
    model = model_mod.from_machine("card1_policy_analysis_simple", spec.machine())
    run = CoverageRun("card1_policy_analysis_simple", spec, model, generate("card1_policy_analysis_simple").paths[:2], label="standard", http=True).run()
    refused = [r for r in run.records if r["channel"] in ("get", "get_version") and r.get("existence_checked")]
    assert any(r.get("missing_number") for r in refused)  # the number that does not exist is asked too
    assert run.ask_checks == len(refused) and all(f["agree"] for f in run.http_findings) and run.disagreements() == []


def _leaky_agent_tool(monkeypatch):
    from types import SimpleNamespace

    from docflow import interface_api
    from docflow.agent_harness import tool_controller

    real = tool_controller.tools

    def tools(svc, user, **kw):
        t = real(svc, user, **kw)
        get = t["get_document"]
        return {**t, "get_document": lambda doc_id, version=None: (lambda out: {"error": "forbidden"} if "error" in out and doc_id in svc.world.documents else out)(get(doc_id, version))}

    monkeypatch.setattr(interface_api, "tool_controller", SimpleNamespace(**{**vars(tool_controller), "tools": tools}))


def test_the_final_run_of_a_set_counts_an_agent_answer_that_reveals_a_refused_document(walk_dir, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from evalkit.coverage import final

    clean = final._job(("regulation_single", "standard", "memory", 0, 2, str(walk_dir), str(tmp_path / "a")))
    assert clean["ask_checks"] > 0 and clean["ask_disagreements"] == 0 and clean["disagreements"] == 0
    _leaky_agent_tool(monkeypatch)
    bad = final._job(("regulation_single", "standard", "memory", 0, 2, str(walk_dir), str(tmp_path / "b")))
    assert bad["ask_disagreements"] > 0 and bad["disagreements"] == bad["ask_disagreements"]  # the grid's own channels stay clean; the endpoint is counted
    assert {d["channel"] for d in bad["first_disagreements"]} == {"ask"}
