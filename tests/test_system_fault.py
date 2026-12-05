"""The planted engine faults on the person-move sets: the copy with the fault, the job, the verdicts and the merge."""

import hashlib
import json
import os
import subprocess

import pytest

from evalkit import system_mutants
from evalkit.coverage import system_fault as SF

FAKE = ("fake_fault", "src/a.py", "x = 1\n", "x = 2\n")


@pytest.fixture
def tree(tmp_path, monkeypatch):
    src = tmp_path / "repo" / "src"
    (src / "docflow").mkdir(parents=True)
    (src / "a.py").write_text("x = 1\ny = 5\n")
    (src / "docflow" / "__init__.py").write_text("")
    monkeypatch.setattr(system_mutants, "MUTANTS", [FAKE, ("twice", "src/b.py", "z\n", "w\n"), ("never", "src/a.py", "absent\n", "q\n")])
    (src / "b.py").write_text("z\nz\n")
    return src


def test_a_copy_holds_the_fault_and_leaves_the_repository_alone(tree, tmp_path):
    dest = tmp_path / "copy"
    dest.mkdir()
    SF.make_copy(dest, "fake_fault", tree)
    assert (dest / "src" / "a.py").read_text() == "x = 2\ny = 5\n" and (tree / "a.py").read_text() == "x = 1\ny = 5\n"
    clean = tmp_path / "clean"
    clean.mkdir()
    SF.make_copy(clean, SF.CLEAN, tree)
    assert SF.src_digest(clean / "src") == SF.src_digest(tree) != SF.src_digest(dest / "src")


def test_a_patch_that_matches_twice_or_not_at_all_is_refused(tree, tmp_path):
    for name in ("twice", "never"):
        dest = tmp_path / name
        dest.mkdir()
        with pytest.raises(SystemExit, match="not once"):
            SF.make_copy(dest, name, tree)


def _job(**kw):
    base = {"workflow": "w", "fault": "f", "expected_sets": 3, "sets": 3, "requests": 1000, "disagreements": 0, "step_findings": 0, "errors": [], "seconds": 1.0,
            "walks_sha256": "ab", "commit": "c1", "copy_sha256": "t", "engine_from": "/x", "code_sha256": "cc", "expect_src": None}
    return {**base, **kw}


@pytest.mark.parametrize("control, job, want", [
    ({}, {"disagreements": 7}, "killed"),
    ({}, {"step_findings": 2}, "killed"),  # a step the oracle accepts and the engine refuses
    ({}, {}, "survived"),
    ({}, {"disagreements": 7, "errors": ["a set: error"]}, "crashed"),  # a run that failed is never a kill
    ({}, {"disagreements": 7, "sets": 2}, "crashed"),
    ({}, {"requests": 999, "disagreements": 7}, "killed"),  # the walks stopped at the steps the fault changed: fewer requests, a finding, no error
    ({}, {"requests": 500, "step_findings": 3}, "killed"),
    ({}, {"requests": 999}, "crashed"),  # another number of requests than the control and nothing found: the run says nothing about the fault
    ({}, {"requests": 500, "disagreements": 7, "errors": ["a set: error"]}, "crashed"),  # a run that failed is never a kill, whatever it found
    ({}, {"requests": 500, "disagreements": 7, "sets": 2}, "crashed"),
    ({"disagreements": 1}, {"disagreements": 7}, "control disagrees"),
    ({"step_findings": 1}, {}, "control disagrees"),
    ({"errors": ["boom"]}, {"disagreements": 7}, "control crashed"),
    ({"sets": 1}, {}, "control crashed"),
])
def test_the_verdict_of_a_fault_follows_the_job_and_its_control(control, job, want):
    assert SF.verdict(_job(fault="clean", **control), _job(**job))["verdict"] == want


def test_a_shard_takes_every_nth_job_and_shards_together_make_all_jobs():
    jobs = SF.job_list(["a", "b"], ["f1", "f2"])
    assert jobs == [("a", "clean"), ("a", "f1"), ("a", "f2"), ("b", "clean"), ("b", "f1"), ("b", "f2")]
    parts = [SF.shard(jobs, i, 4) for i in range(4)]
    assert parts[0] == [jobs[0], jobs[4]] and sorted(j for p in parts for j in p) == jobs
    with pytest.raises(ValueError):
        SF.shard(jobs, 4, 4)


def _fake_walks(monkeypatch, sets=2):
    rows = [{"workflow": "w", "set": f"moves:m{i}", "walks": 5, "file": f"w__moves_m{i}.json"} for i in range(sets)] + [{"workflow": "w", "set": "standard", "walks": 5, "file": "w__standard.json"}]
    monkeypatch.setattr(SF.walkfile, "verify", lambda d: rows)
    monkeypatch.setattr(SF.walkfile, "manifest_hash", lambda d: "ab")
    return rows


def _runner(counts, engine_ok=True):
    """A command runner that answers the import check and writes a result for each set the way a run does."""
    def run(cmd, env, timeout):
        if "-c" in cmd:
            copy = env["PYTHONPATH"].split(":")[0]
            return 0, (copy + "/docflow/__init__.py") if engine_ok else "/elsewhere/docflow/__init__.py"
        out = cmd[cmd.index("--out") + 1]
        import pathlib
        sets = pathlib.Path(out, "sets")
        sets.mkdir(parents=True)
        for i, (req, dis, steps, err) in enumerate(counts):
            (sets / f"s{i}.json").write_text(json.dumps({"set": f"moves:m{i}", "requests": req, "disagreements": dis, "step_findings": ["x"] * steps, **({"error": err} if err else {})}))
        return 0, ""
    return run


def test_a_job_adds_up_its_sets_and_checks_that_the_engine_comes_from_the_copy(tree, tmp_path, monkeypatch):
    _fake_walks(monkeypatch)
    res = SF.run_job("w", "fake_fault", tmp_path / "walks", tmp_path / "out", runner=_runner([(100, 3, 1, None), (50, 4, 0, None)]), src=tree)
    assert (res["sets"], res["expected_sets"], res["requests"], res["disagreements"], res["step_findings"], res["errors"]) == (2, 2, 150, 7, 1, [])
    assert json.loads((tmp_path / "out" / "jobs" / "w__fake_fault.json").read_text())["disagreements"] == 7
    bad = SF.run_job("w", "fake_fault", tmp_path / "walks", tmp_path / "out2", runner=_runner([(1, 0, 0, None)] * 2, engine_ok=False), src=tree)
    assert "not imported from the copy" in bad["errors"][0] and bad["sets"] == 0


def test_a_set_that_failed_or_a_fault_that_cannot_be_put_in_is_an_error_of_the_job(tree, tmp_path, monkeypatch):
    _fake_walks(monkeypatch)
    res = SF.run_job("w", "fake_fault", tmp_path / "walks", tmp_path / "out", runner=_runner([(100, 3, 0, None), (0, 0, 0, "RuntimeError: x")]), src=tree)
    assert res["errors"] == ["moves:m1: RuntimeError: x"]
    res = SF.run_job("w", "never", tmp_path / "walks", tmp_path / "out3", runner=_runner([]), src=tree)
    assert "could not be put in" in res["errors"][0]


def _write_jobs(out, workflows, faults, change=None):
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    for w, f in SF.job_list(workflows, faults):
        j = _job(workflow=w, fault=f, copy_sha256="t" if f == SF.CLEAN else f"t-{f}")  # the control is the clean copy; each fault changes it
        if f == "f1" and w == "a":
            j["disagreements"] = 9
        j.update((change or {}).get((w, f), {}))
        (out / "jobs" / f"{w}__{f}.json").write_text(json.dumps(j))


def test_the_merge_gives_the_verdicts_the_table_and_the_counts(tmp_path):
    _write_jobs(tmp_path, ["a", "b"], ["f1", "f2"], {("b", "f2"): {"errors": ["x"]}})
    res = SF.merge(tmp_path, ["a", "b"], ["f1", "f2"])
    got = {(r["workflow"], r["fault"]): r["verdict"] for r in res["rows"]}
    assert got == {("a", "f1"): "killed", ("a", "f2"): "survived", ("b", "f1"): "survived", ("b", "f2"): "crashed"}
    assert res["summary"] == {"killed": 1, "survived": 2, "crashed": 1, "control_disagrees": 0, "control_crashed": 0}
    assert res["by_fault"]["f1"] == {"killed": 1, "survived": 1, "crashed": 0, "control disagrees": 0, "control crashed": 0}
    text = (tmp_path / "system_fault.md").read_text()
    assert "| f1 | killed (9 requests, 0 steps) | survived |" in text and "| f2 | survived | CRASHED |" in text
    assert json.loads((tmp_path / "system_fault.json").read_text())["summary"]["killed"] == 1


def test_a_control_that_disagrees_leaves_no_fault_of_its_workflow_counted(tmp_path):
    _write_jobs(tmp_path, ["a"], ["f1"], {("a", "clean"): {"disagreements": 2}})
    assert SF.merge(tmp_path, ["a"], ["f1"])["rows"][0]["verdict"] == "control disagrees"


def test_the_merge_refuses_a_missing_a_foreign_a_mislabelled_job_and_mixed_walk_files(tmp_path):
    _write_jobs(tmp_path, ["a"], ["f1", "f2"])
    (tmp_path / "jobs" / "a__f2.json").unlink()
    with pytest.raises(ValueError, match="1 jobs are missing, first a__f2.json"):
        SF.merge(tmp_path, ["a"], ["f1", "f2"])
    _write_jobs(tmp_path, ["a"], ["f1", "f2"])
    (tmp_path / "jobs" / "z__f1.json").write_text(json.dumps(_job(workflow="z", fault="f1")))
    with pytest.raises(ValueError, match="not part of this run"):
        SF.merge(tmp_path, ["a"], ["f1", "f2"])
    (tmp_path / "jobs" / "z__f1.json").unlink()
    (tmp_path / "jobs" / "a__f2.json").write_text(json.dumps(_job(workflow="a", fault="f1")))
    with pytest.raises(ValueError, match="holds another workflow or fault"):
        SF.merge(tmp_path, ["a"], ["f1", "f2"])
    _write_jobs(tmp_path, ["a"], ["f1", "f2"], {("a", "f2"): {"walks_sha256": "other"}})
    with pytest.raises(ValueError, match="different walk files"):
        SF.merge(tmp_path, ["a"], ["f1", "f2"])


def test_the_command_line_names_unknown_faults_and_needs_an_output_folder(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        SF.main([])
    with pytest.raises(SystemExit, match="not planted faults"):
        SF.main(["--out", str(tmp_path), "--faults", "nonsense"])


# ── the source digest ──
def _git_repo(tmp_path, files):
    repo = tmp_path / "gitrepo"
    for name, data in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_bytes(data)
    env = {**os.environ, "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@example.org",
           "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test@example.org"}
    run = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True, env=env).stdout.strip()
    run("init", "-q")
    run("config", "core.autocrlf", "false")
    run("add", "-A")
    run("commit", "-q", "-m", "files")
    return repo, run("rev-parse", "HEAD"), run


FILES = {"src/a.py": b"x = 1\r\ny = 2\n", "src/sub/b.py": b"\x00\x01 binary \xff", "src/sub/deep/c.txt": b"", "eval/other.py": b"not under src\n"}


def _expected(repo, run):
    """The digest worked out from `git hash-object` of each file under src, in path order."""
    pairs = sorted((n, run("hash-object", n)) for n in FILES if n.startswith("src/"))
    h = hashlib.sha256()
    for n, blob in pairs:
        h.update(n.encode() + b"\0" + blob.encode() + b"\n")
    return h.hexdigest()


def test_the_digest_of_a_commit_and_the_digest_of_the_files_on_disk_agree_with_one_worked_out_by_hand(tmp_path):
    repo, commit, run = _git_repo(tmp_path, FILES)
    want = _expected(repo, run)
    assert SF.src_digest_from_git(commit, repo) == want == SF.src_digest(repo / "src")
    (repo / "src" / "__pycache__").mkdir()
    (repo / "src" / "__pycache__" / "a.cpython-312.pyc").write_bytes(b"compiled")
    (repo / "src" / "sub" / "m.pyc").write_bytes(b"compiled")
    assert SF.src_digest(repo / "src") == want  # compiled files are not part of the source


def test_the_digest_changes_with_one_byte_one_added_file_one_missing_file_or_one_renamed_file(tmp_path):
    repo, commit, run = _git_repo(tmp_path, FILES)
    base = SF.src_digest_from_git(commit, repo)
    a = repo / "src" / "a.py"
    original = a.read_bytes()
    a.write_bytes(original[:-1] + b"\x01")
    assert SF.src_digest(repo / "src") != base
    a.write_bytes(original)
    assert SF.src_digest(repo / "src") == base
    (repo / "src" / "new.py").write_bytes(b"")
    assert SF.src_digest(repo / "src") != base
    (repo / "src" / "new.py").unlink()
    (repo / "src" / "sub" / "b.py").rename(repo / "src" / "sub" / "b2.py")
    assert SF.src_digest(repo / "src") != base
    (repo / "src" / "sub" / "b2.py").rename(repo / "src" / "sub" / "b.py")
    (repo / "src" / "sub" / "deep" / "c.txt").unlink()
    assert SF.src_digest(repo / "src") != base


def test_the_digest_of_a_commit_without_src_is_refused(tmp_path):
    repo, commit, run = _git_repo(tmp_path, {"other/x.py": b"1\n"})
    with pytest.raises(ValueError, match="no files under src"):
        SF.src_digest_from_git(commit, repo)


def test_the_digest_command_prints_the_digest_of_a_commit(tmp_path, capsys):
    repo, commit, run = _git_repo(tmp_path, FILES)
    SF.main(["digest", "--commit", commit, "--repo", str(repo)])
    assert capsys.readouterr().out.strip() == _expected(repo, run)
    with pytest.raises(SystemExit):
        SF.main(["digest"])


def test_a_job_records_the_digest_of_its_copy_and_stops_when_the_source_is_not_the_expected_one(tree, tmp_path, monkeypatch):
    _fake_walks(monkeypatch)
    good = SF.src_digest(tree)
    res = SF.run_job("w", SF.CLEAN, tmp_path / "walks", tmp_path / "out", runner=_runner([(10, 0, 0, None)] * 2), src=tree, expect_src=good)
    assert res["errors"] == [] and res["copy_sha256"] == good and res["expect_src"] == good and len(res["code_sha256"]) == 64
    fault = SF.run_job("w", "fake_fault", tmp_path / "walks", tmp_path / "out", runner=_runner([(10, 0, 0, None)] * 2), src=tree, expect_src=good)
    assert fault["copy_sha256"] != good and fault["errors"] == []  # the digest of the copy with the fault differs
    bad = SF.run_job("w", SF.CLEAN, tmp_path / "walks", tmp_path / "out2", runner=_runner([(10, 0, 0, None)] * 2), src=tree, expect_src="0" * 64)
    assert bad["errors"] == ["the source tree differs from the expected source digest"] and bad["sets"] == 0 and bad["copy_sha256"] is None


# ── what the merge requires of the jobs ──
def _refused(tmp_path, change, match, expect=None, workflows=("a", "b"), faults=("f1", "f2")):
    _write_jobs(tmp_path, list(workflows), list(faults), change)
    with pytest.raises(ValueError, match=match):
        SF.merge(tmp_path, list(workflows), list(faults), expect)


def test_the_merge_needs_one_source_digest_for_the_clean_copies_of_all_workflows(tmp_path):
    _refused(tmp_path, {("b", "clean"): {"copy_sha256": "other"}}, "do not all have one source digest")
    _refused(tmp_path, {("b", "clean"): {"copy_sha256": None}}, "do not all have one source digest")


def test_the_merge_refuses_a_fault_whose_copy_is_the_clean_copy(tmp_path):
    _refused(tmp_path, {("b", "f2"): {"copy_sha256": "t"}}, "1 fault copies are the clean copy.*first b f2")
    _write_jobs(tmp_path, ["a", "b"], ["f1", "f2"], {("a", "f1"): {"copy_sha256": None, "errors": ["the fault could not be put in: x"]}})
    rows = SF.merge(tmp_path, ["a", "b"], ["f1", "f2"])["rows"]  # a fault that could not be put in is a crashed run, not a refusal
    assert next(r for r in rows if (r["workflow"], r["fault"]) == ("a", "f1"))["verdict"] == "crashed"


def test_the_merge_needs_the_expected_source_digest_to_be_the_one_of_the_clean_copies(tmp_path):
    _refused(tmp_path, {}, "the clean copy is not the expected source", expect="zz")
    _write_jobs(tmp_path, ["a", "b"], ["f1", "f2"])
    assert SF.merge(tmp_path, ["a", "b"], ["f1", "f2"], "t")["src_sha256"] == "t"
    _refused(tmp_path, {("a", "f1"): {"expect_src": "q"}}, "not all run against the same expected source digest", expect="t")
    every = {(w, f): {"expect_src": "q"} for w, f in SF.job_list(["a", "b"], ["f1", "f2"])}
    _refused(tmp_path, every, "another expected source digest than the one given", expect="t")


def test_the_merge_needs_one_code_hash_and_one_commit_for_all_jobs(tmp_path):
    _refused(tmp_path, {("b", "f1"): {"code_sha256": "dd"}}, "different code")
    _refused(tmp_path, {("b", "f1"): {"code_sha256": None}}, "different code")
    _refused(tmp_path, {("b", "f1"): {"commit": "c2"}}, "different commits: \\['c1', 'c2'\\]")
    _refused(tmp_path, {("b", "f1"): {"commit": None}}, "different commits")
    every = {(w, f): {"commit": None} for w, f in SF.job_list(["a", "b"], ["f1", "f2"])}
    _write_jobs(tmp_path, ["a", "b"], ["f1", "f2"], every)
    res = SF.merge(tmp_path, ["a", "b"], ["f1", "f2"])  # an archive tree has no commit: the digests name the source
    assert res["commit"] == [""] and res["code_sha256"] == "cc" and res["src_sha256"] == "t"


def test_the_table_names_the_source_and_the_code(tmp_path):
    _write_jobs(tmp_path, ["a"], ["f1"])
    SF.merge(tmp_path, ["a"], ["f1"])
    assert "Commit c1; source t; code cc; walk files ab." in (tmp_path / "system_fault.md").read_text()


# ── the commit a job names: the tree's own, never the HEAD of a repository the tree sits in ──
def _archive_tree(root, commit, files):
    from evalkit import commit_record as CR

    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    (root / "COMMIT").write_text(commit + "\n" + "\n".join(CR.listing(root)) + "\n")


def test_an_archive_tree_names_the_commit_of_its_commit_file(tmp_path):
    tip = "9" * 40
    _archive_tree(tmp_path, tip, {"src/a.py": b"x = 1\n", "eval/b.py": b"y = 2\n"})
    assert SF.tree_commit(tmp_path) == tip


def test_an_archive_tree_inside_another_checkout_does_not_take_that_checkouts_head(tmp_path):
    repo, head, run = _git_repo(tmp_path, FILES)
    tip = "9" * 40
    _archive_tree(repo / "tree", tip, {"src/a.py": b"x = 1\n"})
    assert SF.tree_commit(repo / "tree") == tip != head


def test_a_tree_inside_another_checkout_without_a_commit_file_has_no_commit_not_the_checkouts_head(tmp_path):
    repo, head, run = _git_repo(tmp_path, FILES)
    (repo / "sub").mkdir()
    (repo / "sub" / "x.py").write_text("1\n")
    assert SF.tree_commit(repo / "sub") is None


def test_a_tarball_laid_over_a_clone_has_no_commit_not_the_clones_head(tmp_path):
    repo, head, run = _git_repo(tmp_path, FILES)
    assert SF.tree_commit(repo) == head  # the clone as it is
    (repo / "src" / "a.py").write_bytes(b"x = 99\r\n")  # the tarball's file laid over it
    (repo / "src" / "new.py").write_text("added\n")
    assert SF.tree_commit(repo) is None


def test_a_tree_that_is_not_a_checkout_and_has_no_commit_file_has_no_commit(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x\n")
    assert SF.tree_commit(tmp_path) is None


def test_an_archive_tree_with_an_edited_file_has_no_commit(tmp_path):
    _archive_tree(tmp_path, "9" * 40, {"src/a.py": b"x = 1\n"})
    (tmp_path / "src" / "a.py").write_bytes(b"x = 2\n")
    assert SF.tree_commit(tmp_path) is None


def test_the_report_says_unknown_when_the_jobs_have_no_commit(tmp_path):
    every = {(w, f): {"commit": None} for w, f in SF.job_list(["a"], ["f1"])}
    _write_jobs(tmp_path, ["a"], ["f1"], every)
    assert "Commit unknown (the tree is not known to be a commit)" in SF.table(SF.merge(tmp_path, ["a"], ["f1"]))


def test_every_job_of_a_run_prints_a_progress_line_for_the_job_guard(tmp_path, monkeypatch, capsys):
    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "manifest.json").write_text("[]")
    monkeypatch.setattr(SF, "run_job", lambda *a, **k: {"sets": 1, "expected_sets": 1, "requests": 5, "disagreements": 0, "step_findings": 0, "errors": [], "seconds": 0.1})
    monkeypatch.setattr(SF, "fault_names", lambda: ["a", "b", "c"])
    SF.main(["--out", str(tmp_path / "o"), "--walks", str(tmp_path / "w"), "--workflows", "card1_policy_analysis_simple", "--faults", "a,b", "--shard", "0/1"])
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("PROGRESS")]
    assert [l.rsplit(" ", 1)[0] for l in lines] == ["PROGRESS 1/3", "PROGRESS 2/3", "PROGRESS 3/3"]  # the two faults and the control


def test_a_planted_fault_that_stops_the_walks_early_is_killed_and_a_real_crash_is_still_crashed(tree, tmp_path, monkeypatch):
    """The fault makes the engine decide a step differently: the walk stops at the finding, so the run asks fewer requests than the control. That is a kill; a set that raised is a crash."""
    _fake_walks(monkeypatch)
    clean = SF.run_job("w", SF.CLEAN, tmp_path / "walks", tmp_path / "c", runner=_runner([(1000, 0, 0, None), (1000, 0, 0, None)]), src=tree)
    early = SF.run_job("w", "fake_fault", tmp_path / "walks", tmp_path / "e", runner=_runner([(400, 9, 5, None), (700, 0, 2, None)]), src=tree)
    crash = SF.run_job("w", "fake_fault", tmp_path / "walks", tmp_path / "x", runner=_runner([(400, 9, 5, None), (0, 0, 0, "RuntimeError: x")]), src=tree)
    quiet = SF.run_job("w", "fake_fault", tmp_path / "walks", tmp_path / "q", runner=_runner([(400, 0, 0, None), (700, 0, 0, None)]), src=tree)
    assert early["requests"] < clean["requests"]
    assert SF.verdict(clean, early)["verdict"] == "killed"
    assert SF.verdict(clean, crash)["verdict"] == "crashed"
    assert SF.verdict(clean, quiet)["verdict"] == "crashed"  # fewer requests and nothing found
    d = json.loads((tmp_path / "e" / "jobs" / "w__fake_fault.json").read_text())
    assert [x["step_findings"] for x in d["sets_detail"]] == [5, 2] and d["sets_detail"][0]["first_step_findings"] == ["x", "x", "x"] and not (tmp_path / "e" / "runs" / "w__fake_fault" / "sets").exists()


def test_a_job_that_ran_on_no_set_is_not_a_run_that_found_nothing():
    assert SF.verdict(_job(fault="clean", expected_sets=0, sets=0, requests=0), _job(expected_sets=0, sets=0, requests=0))["verdict"] == "control crashed"
    assert SF.verdict(_job(fault="clean"), _job(expected_sets=0, sets=0, requests=0))["verdict"] == "crashed"


def test_a_second_call_into_the_same_out_with_other_workflows_stops_and_the_same_call_may_be_repeated(tmp_path, monkeypatch):
    monkeypatch.setattr(SF, "build_sets", lambda w, kinds: [])
    monkeypatch.setattr(SF.walkfile, "write", lambda d, w, sets: [{"workflow": w, "set": "moves:x", "walks": 1, "file": f"{w}.json"}])
    SF.make_walks(tmp_path, ["regulation_single"])
    SF.make_walks(tmp_path, ["regulation_single"])  # the same call again (a rerun of its jobs)
    with pytest.raises(SystemExit, match="one --out for each call"):
        SF.make_walks(tmp_path, ["card1_policy_analysis_simple"])
    assert [r["workflow"] for r in json.loads((tmp_path / "manifest.json").read_text())] == ["regulation_single"]
