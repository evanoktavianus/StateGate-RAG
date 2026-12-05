"""A walk with a staff move, over HTTP: a person who moves is asked in every later situation and every answer equals the oracle's.

A move is not a route: the host's identity provider changes the person's record (`World.add_user` again) and the served world changes under the
same tokens. The full set is `python -m evalkit.http_replay <workflow|all> --coverage moves`.
"""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from evalkit import model as model_mod  # noqa: E402
from evalkit.coverage import suite  # noqa: E402  a missing coverage package fails here, loudly
from evalkit.coverage import walks as W  # noqa: E402
from evalkit.http_coverage import HttpCoverageRun  # noqa: E402

WORKFLOW = "card1_policy_analysis_simple"
SET, WALK = "moves:member_leaves", 1  # the document is finalized, then a member of the owning unit leaves the unit (and cannot open it), then comes back


@pytest.fixture(scope="module")
def walk_and_run():
    label, spec, walks = next(x for x in suite.sets_for(WORKFLOW, {"moves"}) if x[0] == SET)
    walk = walks[WALK]
    return walk, HttpCoverageRun(WORKFLOW, spec, model_mod.from_machine(WORKFLOW, spec.machine()), [walk], label=label).run()


def test_every_request_after_a_staff_move_equals_the_oracle(walk_and_run):
    walk, run = walk_and_run
    moves = [(i, s.input["person"]) for i, s in enumerate(walk.steps, 1) if s.action == W.MOVE]
    assert moves, "the walk holds a move"
    index, person = moves[0]
    opened = lambda at: {str(r["got"]) for r in run.records if r["person"] == person and r["index"] == at and r["channel"] == "get"}  # noqa: E731
    before = opened(index - 1)  # the moved person asked in the situation just before the move: the answers the host really gave
    assert before and before != opened(index), "the move changes what the host answers the person"
    after = [r for r in run.records if r["index"] >= index and r["person"] == person]
    assert len(run.records) > 50 and run.http_calls > 50 and len(after) > 5
    assert run.disagreements() == [] and run.step_findings == [] and run.unexpected == []


@pytest.mark.parametrize("argv", [["--paths", "1", "--shard", "0/2"], ["--shard", "2/2"], ["--shard", "-1/2"], ["--shard", "0/0"], ["--shard", "a/b"], ["--shard", "1"]])
def test_a_shard_that_is_not_a_valid_slice_is_refused_before_anything_runs(argv):
    from evalkit import http_replay

    with pytest.raises(SystemExit):
        http_replay.main([WORKFLOW, "--coverage", "moves", *argv])


def test_the_commit_and_the_state_of_the_tree_are_recorded_from_git_or_from_the_environment(monkeypatch):
    from evalkit.http_replay import tree_state

    commit, clean = tree_state()
    assert commit is None or len(commit) == 40
    monkeypatch.setattr("subprocess.run", lambda *a, **k: (_ for _ in ()).throw(OSError("no git")))
    monkeypatch.setenv("STATEGATE_COMMIT", "d3d5cc9")
    monkeypatch.setenv("STATEGATE_TREE_CLEAN", "1")
    assert tree_state() == (None, None)  # not the 40 characters of a commit id
    monkeypatch.setenv("STATEGATE_COMMIT", "d" * 40)
    assert tree_state() == ("d" * 40, True)
    monkeypatch.delenv("STATEGATE_TREE_CLEAN")  # an archive copy that does not say its tree is the commit's is not known to be clean
    assert tree_state() == ("d" * 40, False)
    monkeypatch.setenv("STATEGATE_TREE_CLEAN", "0")
    assert tree_state() == ("d" * 40, False)
    monkeypatch.delenv("STATEGATE_COMMIT")
    assert tree_state() == (None, None)


def test_an_untracked_file_in_the_code_makes_the_tree_not_clean(tmp_path):
    import subprocess

    from evalkit import http_replay

    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", *a], cwd=tmp_path, check=True, capture_output=True)

    (tmp_path / "eval" / "evalkit").mkdir(parents=True)
    (tmp_path / "eval" / "evalkit" / "a.py").write_text("x = 1\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    for d in ("scenarios", "workflows"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "k.yml").write_text("a: 1\n")
    (tmp_path / "src" / "b.py").write_text("y = 1\n")
    git("init", "-q")
    git("add", "-A")
    git("commit", "-qm", "c")
    http_replay.__file__ = str(tmp_path / "eval" / "evalkit" / "http_replay.py")
    try:
        commit, clean = http_replay.tree_state()
        assert len(commit) == 40 and clean is True
        (tmp_path / "src" / "new.py").write_text("z = 1\n")
        assert http_replay.tree_state()[1] is False
        (tmp_path / "src" / "new.py").unlink()
        assert http_replay.tree_state()[1] is True
        for d in ("scenarios", "workflows"):  # the casts and the workflows are part of what a number was made from
            (tmp_path / d / "k.yml").write_text("a: 2\n")
            assert http_replay.tree_state()[1] is False
            (tmp_path / d / "k.yml").write_text("a: 1\n")
            assert http_replay.tree_state()[1] is True
    finally:
        http_replay.__file__ = __import__("evalkit.http_replay", fromlist=["x"]).__spec__.origin
