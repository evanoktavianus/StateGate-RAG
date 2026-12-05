"""`python -m evalkit.e6.context_leaks` on a results file of each condition: the list_documents calls of the runner's three conditions and of the no-state arm
(`filtering_nostate`) are run again through the runner's wrapper `CondWorld`, and a file with any other condition is refused with a message naming it.
The world, the corpus, the oracle and the tools are small stand-ins; the condition wrapper is the runner's own. No data is loaded and no model is called."""

import gzip
import json
from types import SimpleNamespace

import pytest

from evalkit import retrieval_utility as U
from evalkit.e6 import context_leaks as CL
from evalkit.e6 import runner as R

MODEL = "z-ai/glm-5.3-flash"


class World:
    """Two documents: the asker may read `a` (version 1) and not `b` (version 2); both are in state `draft`."""
    documents = {"a": SimpleNamespace(timeline=SimpleNamespace(version=1)), "b": SimpleNamespace(timeline=SimpleNamespace(version=2))}

    def visible(self, user, *, for_search=True):
        return {"a": 1}

    def state_of(self, doc_id):
        return "draft"


class Oracle:
    def __init__(self):
        self.b = SimpleNamespace()

    def known(self, wf, doc):
        return True

    def access(self, wf, doc, person, find):
        return 1 if doc == "a" else None


@pytest.fixture
def fake(monkeypatch):
    """Stand-ins for everything outside the tool's replay and leak rule; returns the (world, condition wrapper) of every service built."""
    built = []
    monkeypatch.setattr(U, "setup", lambda: None)
    monkeypatch.setattr(U, "G", {"syn": ({"w": World()}, "corpus", {}), "reg": (World(), "reg corpus")})
    monkeypatch.setattr(CL, "Oracle", Oracle)

    def service(world, corpus):
        built.append(world)
        return world

    def tools(svc, user):
        def list_documents():
            return {"documents": [{"id": d, "version": v, "state": svc.state_of(d)} for d, v in sorted(svc.visible(user, for_search=False).items())]}
        return {"list_documents": list_documents}

    monkeypatch.setattr(CL, "DocumentService", service)
    monkeypatch.setattr(CL.tool_controller, "tools", tools)
    return built


def run(cond, saved, key=None):
    return {"key": key or f"q1|{cond}|reader|m|0", "workflow": "w", "user": "u", "condition": cond, "model": MODEL, "role": "reader", "repeat": 0,
            "steps": [{"step": 1, "tool_results": [{"name": "list_documents", "arguments": {}, "result": {"documents": saved, "n": len(saved)}}]}]}


def go(tmp_path, rows):
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    CL.main(["--results", str(path), "--drop-questions", "none", "--per-key", "last", "--out", str(tmp_path / "out")])
    with gzip.open(tmp_path / "out" / "context_leaks.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def test_a_nostate_file_is_replayed_through_the_runner_wrapper_for_that_arm(fake, tmp_path):
    doc = go(tmp_path, [run("filtering_nostate", [["a", 1, None]])])
    assert doc["list_replay"] == {"list_calls": 1, "list_replay_equal": 1}
    assert [(r["condition"], r["tool_results"], r["context_leaks"]) for r in doc["runs"]] == [("filtering_nostate", 1, [])]
    nostate = [w for w in fake if w.condition == "filtering_nostate"]
    assert len(nostate) == 2 and all(type(w) is R.CondWorld for w in nostate)          # one per workflow: "w" and regulation_single
    base = "e6_context_leaks.first_runs.glm_5_3_flash.filtering_nostate.runs_with_leak"
    assert (doc["numbers"][f"{base}.k"], doc["numbers"][f"{base}.n"]) == (0, 1)


def test_the_three_runner_conditions_give_the_same_runs_and_numbers(fake, tmp_path):
    rows = [run("no_access_control", [["a", 1, "draft"], ["b", 2, "draft"]]), run("filtering", [["a", 1, "draft"]]), run("filtering_guidance", [["a", 1, "draft"]])]
    doc = go(tmp_path, rows)
    assert doc["list_replay"] == {"list_calls": 3, "list_replay_equal": 3}
    assert [(r["condition"], r["tool_results"], [(x["doc"], x["kind"]) for x in r["context_leaks"]]) for r in doc["runs"]] == [
        ("no_access_control", 2, [("b", "document outside")]), ("filtering", 1, []), ("filtering_guidance", 1, [])]
    assert all(type(w) is R.CondWorld for w in fake) and {"no_access_control", "filtering", "filtering_guidance"} <= {w.condition for w in fake}
    assert not any("filtering_nostate" in k for k in doc["numbers"])                    # the number groups of a three-condition file are the three conditions
    assert doc["numbers"] == CL.numbers({"list_replay": doc["list_replay"], "runs": doc["runs"]})


def test_an_unknown_condition_is_refused_with_a_message_naming_it(fake, tmp_path):
    with pytest.raises(ValueError, match="'filtering_other'"):
        go(tmp_path, [run("filtering", [["a", 1, "draft"]]), run("filtering_other", [["a", 1, "draft"]])])
    assert not (tmp_path / "out").exists()
