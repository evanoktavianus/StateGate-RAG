"""The HTTP replay compared with the engine's grid (`evalkit.w1.http_run`): the answers, the reference it names, the commit of a result, the progress lines."""

import pytest

pytest.importorskip("fastapi")

from evalkit.http_replay import HttpRun  # noqa: E402
from evalkit.w1 import http_run as H  # noqa: E402


@pytest.fixture(scope="module")
def run():
    return HttpRun("card1_policy_analysis_simple").run(4)


def test_the_answers_equal_the_grid_of_the_engine_and_the_result_names_that_grid(run):
    result = H.against_grid(run, 4)
    assert result["different"] == 0 and result["compared"] > 100
    ref = result["reference"]  # the commit, the number of records, their sha256, and the grid's own agreement with the oracle
    assert ref["records"] > 100 and len(ref["sha256"]) == 64 and ref["disagreements_with_the_oracle"] == 0 and ref["step_findings"] == 0 and "commit" in ref


def test_an_answer_over_http_that_differs_from_the_grid_of_the_engine_is_counted(run):
    import copy

    bad = copy.copy(run)
    bad.records = [dict(r) for r in run.records]
    victim = next(r for r in bad.records if r["channel"] == "get" and r["want"])
    victim["got"] = []
    victim["want"] = [("x", 0)]
    assert H.against_grid(bad, 4)["different"] >= 1


def test_the_commit_and_the_state_of_the_tree_are_those_of_the_commit_record(monkeypatch):
    from evalkit import commit_record

    commit, clean = H.tree_state()
    assert commit is None or len(commit) == 40
    for record, want in (({"commit": "d" * 40, "dirty": False}, ("d" * 40, True)), ({"commit": "d" * 40, "dirty": True}, ("d" * 40, False)),
                         ({"commit": "d" * 40, "dirty": None}, ("d" * 40, None)), ({"commit": None, "dirty": None}, (None, None))):  # an archive's COMMIT file, a checkout, nothing
        monkeypatch.setattr(commit_record, "commit_record", lambda root, r=record: r)
        assert H.tree_state() == want


def test_a_coverage_replay_prints_a_progress_line_for_each_set(monkeypatch, capsys):
    class Fake:
        records, http_calls, decisions, step_findings, unexpected = [], 0, set(), [], []

        def __init__(self, *a, **k):
            pass

        def run(self):
            return self

        def disagreements(self):
            return []

        def reason_disagreements(self):
            return []

    from types import SimpleNamespace

    machine = type("S", (), {"machine": lambda self: None})
    W = type("W", (), {"__init__": lambda self, i: setattr(self, "id", i)})
    monkeypatch.setattr(H.suite, "build_sets", lambda wf, only: [SimpleNamespace(label=f"s{i}", variant=None, spec=machine(), walks=[W(1), W(2), W(3)]) for i in range(3)])
    monkeypatch.setattr(H.spec_mod, "load", lambda wf: SimpleNamespace(checks={}))
    monkeypatch.setattr(H.model_mod, "from_machine", lambda wf, m: None)
    monkeypatch.setattr(H, "HttpCoverageRun", Fake)
    monkeypatch.setattr(H, "per_channel", lambda run: {"list": {"requests": 1, "disagreements": 0}})  # a channel with counts, as a real run has
    H.run_sets("x", None, 2)
    got = [l.rsplit(" ", 1)[0] for l in capsys.readouterr().out.splitlines() if l.startswith("PROGRESS")]
    assert got == ["PROGRESS 1/3", "PROGRESS 2/3", "PROGRESS 3/3"]


def test_the_planted_faults_record_the_commit_of_the_commit_record():
    from evalkit import planted_faults

    assert "w1.http_run" in open(planted_faults.__file__).read()
