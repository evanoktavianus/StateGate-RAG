"""The refusal-timing study on many machines (evalkit.timing_jobs): one job per world, number of people and repeat; each repeat in a process of its own;
the parts of a slice or control joined in the order of the repeats, and what the merge reads at the end."""
import json

import pytest

from evalkit import merge_timing as mt
from evalkit import timing_jobs as tj


def test_the_plan_of_the_study_is_one_job_per_world_size_and_repeat_with_the_controls_beside_the_cases():
    jobs = tj.plan()
    assert len(jobs) == (8 + 1) * 7 and len({j["job"] for j in jobs}) == len(jobs)
    card7 = [j for j in jobs if j["world"] == "states:card7_official_document"]
    assert [j["repeat"] for j in card7] == list(range(7))
    assert sorted(c["part"] for c in card7[0]["commands"]) == sorted(f"states-card7_official_document_3016_{w}_r0.json" for w in ("host", "http", "ctl-same", "ctl-ghost2", "ctl-twin"))
    assert all("--repeats" not in c["args"] and "--keep" not in c["args"] for j in jobs for c in j["commands"])  # added by `run`, one repeat each


def _part(pid, gap_ns, **kw):
    case = {"n_pairs": 3, "repeats": 1, "hidden_ms": 0, "missing_ms": 0, "gap_ms": 0, "gaps_ms": [0], "gap_ci95_ms": [0, 0], "gap_spread_ms": 0, "text_reads": 0,
            "reply": {"hidden": "404 not_found", "missing": "404 not_found"}, "pids": [pid], "_runs": [{"hidden": [1_000_000 + gap_ns] * 3, "missing": [1_000_000] * 3}]}
    return {"world": "multistate", "people": 20, "people_arg": 0, "entries": {}, "commit": "c" * 40, "tree_clean": True, "open/host/under_approval": case, **kw}


def _study(tmp_path, repeats=2):
    path = tmp_path / "study.json"
    path.write_text(json.dumps({"slices": [{"world": "multistate", "people_arg": 0, "level": "host", "n_pairs": 3, "repeats": repeats, "separate_processes": True}], "controls": []}))
    return str(path)


def test_the_repeats_are_joined_in_order_and_a_missing_part_or_two_repeats_of_one_process_are_refused(tmp_path):
    study, parts, out = _study(tmp_path), tmp_path / "parts", tmp_path / "out"
    parts.mkdir()
    (parts / "multistate_0_host_r0.json").write_text(json.dumps(_part("m1:7", 100_000)))
    assert any("no part" in p for p in tj.join(str(parts), str(out), study))
    (parts / "multistate_0_host_r1.json").write_text(json.dumps(_part("m1:7", 300_000)))
    assert any("one process" in p for p in tj.join(str(parts), str(out), study))  # two machines may give the same pid; the host name tells them apart
    (parts / "multistate_0_host_r1.json").write_text(json.dumps(_part("m2:7", 300_000)))
    assert tj.join(str(parts), str(out), study) == []
    got = json.loads((out / "multistate_0_host.json").read_text())
    case = got["open/host/under_approval"]
    assert case["gaps_ms"] == pytest.approx([0.1, 0.3]) and case["pids"] == ["m1:7", "m2:7"] and case["repeats"] == 2 and "_runs" not in case
    assert got["commit"] == "c" * 40 and got["people_arg"] == 0 and got["tree_clean"] is True


def test_parts_of_two_commits_are_not_joined(tmp_path):
    study, parts = _study(tmp_path), tmp_path / "parts"
    parts.mkdir()
    (parts / "multistate_0_host_r0.json").write_text(json.dumps(_part("m1:7", 100_000)))
    (parts / "multistate_0_host_r1.json").write_text(json.dumps(_part("m2:7", 100_000, commit="d" * 40)))
    assert any("differ in `commit`" in p for p in tj.join(str(parts), str(tmp_path / "out"), study))


def test_two_jobs_of_a_tiny_study_run_join_and_merge_end_to_end(tmp_path):
    world = "states:card1_policy_analysis_simple"
    study = tmp_path / "study.json"
    base = {"n_pairs": 2, "repeats": 2, "separate_processes": True}
    study.write_text(json.dumps({"slices": [{"world": world, "people_arg": 0, "level": lv, **base} for lv in ("host", "http")],
                                 "controls": [{"world": world, "people_arg": 0, "control": c, **base} for c in ("same", "ghost2", "twin")]}))
    jobs = tj.plan(str(study))
    assert [j["job"] for j in jobs] == ["states-card1_policy_analysis_simple_0_r0", "states-card1_policy_analysis_simple_0_r1"]
    for j in jobs:
        assert tj.run_job(j["job"], str(tmp_path / "parts"), str(study)) == 0
    assert tj.join(str(tmp_path / "parts"), str(tmp_path / "joined"), str(study)) == []
    results = [json.loads(p.read_text()) for p in sorted((tmp_path / "joined").iterdir())]
    assert len({(r["commit"], r["tree_clean"]) for r in results}) == 1  # every part names the tree it was made by; a test's tree may be a working copy, so the merge is told it is clean
    for r in results:
        r["commit"], r["tree_clean"] = "e" * 40, True
    merged, problems = mt.merge(results, mt.load_study(study), controls=mt.load_controls(study))
    assert problems == [] and merged[(world, 0)]["family"]["family_cases"] == len(mt.expected_for(world, [{"level": "host"}, {"level": "http"}]))
    files = []
    for i, r in enumerate(results):
        (tmp_path / f"r{i}.json").write_text(json.dumps(r))
        files.append(str(tmp_path / f"r{i}.json"))
    assert mt.main(["--study", str(study), "--out", str(tmp_path / "merged"), *files]) == 0
    assert sorted(p.name for p in (tmp_path / "merged").iterdir()) == sorted(f"timing_states-card1_policy_analysis_simple_0{s}.json" for s in ("", "_ctl_same", "_ctl_ghost2", "_ctl_twin"))
