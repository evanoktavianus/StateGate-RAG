"""The merge of the slices of the main refusal-timing study: one result per world and size, complete against the study's list, from one commit."""

import copy
import json
import statistics

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from evalkit import merge_timing as mt  # noqa: E402
from evalkit import refusal_timing as rt  # noqa: E402


def nr(slices, study, allow_partial=False, controls=None):
    """A merge that checks without reading the gaps (no controls in these tests), or reads them when controls are given."""
    return mt.merge(slices, study, allow_partial, controls, rule=controls is not None)

COMMIT = "a" * 40
STUDY = [{"world": "multistate", "people_arg": 0, "level": lv, "n_pairs": 3, "repeats": 3} for lv in ("host", "http")]


@pytest.fixture(scope="module")
def slices():
    out = {}
    for level in ("host", "http"):
        r = rt.run((level,), 3, 3, 0, "multistate")
        r["commit"], r["tree_clean"], r["people_arg"] = COMMIT, True, 0
        out[level] = r
    return out


def test_the_slices_of_one_world_and_size_make_one_complete_result(slices):
    merged, problems = nr([slices["host"], slices["http"]], STUDY)
    assert problems == []
    (key, result), = merged.items()
    assert key == ("multistate", 0) and result["slices"] == 2 and result["commit"] == COMMIT and result["tree_clean"] is True and result["people_arg"] == 0
    assert set(mt.cases_of(result)) == mt.expected_cases("multistate") and len(mt.cases_of(result)) == 6 * 2
    assert result["entries"] == slices["host"]["entries"] and "floor_seconds" not in result and result["world"] == "multistate" and result["people"] == slices["host"]["people"]


def test_a_missing_slice_and_a_slice_made_twice_are_refused(slices):
    _, problems = nr([slices["host"]], STUDY)
    assert len(problems) == 1 and "6 of the study's 12 cases are missing" in problems[0]
    _, problems = nr([slices["host"], slices["http"], slices["host"]], STUDY)
    assert any("is in slice 0 and in slice 2" in p for p in problems)
    merged, problems = nr([slices["host"]], STUDY, allow_partial=True)  # a pilot: what is missing is not an error
    assert problems == [] and len(mt.cases_of(next(iter(merged.values())))) == 6


def test_the_study_is_the_list_nothing_else_decides_what_is_complete(slices):
    only_host = [STUDY[0]]  # the list is edited, the code is not: a slice dropped from it is no longer expected
    merged, problems = nr([slices["host"]], only_host)
    assert problems == [] and len(mt.cases_of(next(iter(merged.values())))) == 6
    assert any("cases at levels that the study does not list" in p for p in nr([slices["host"], slices["http"]], only_host)[1])
    assert any("does not list multistate with 0 people asked for" in p for p in nr([slices["host"]], [])[1])
    assert any("the study lists it and there is no result" in p for p in nr([], STUDY)[1])


def test_slices_from_two_commits_or_an_unclean_or_unknown_tree_are_refused(slices):
    other = copy.deepcopy(slices["http"])
    other["commit"] = "b" * 40
    assert any("not all from one known commit" in p for p in nr([slices["host"], other], STUDY)[1])
    dirty = copy.deepcopy(slices["http"])
    dirty["tree_clean"] = False
    assert any("not known to be clean" in p for p in nr([slices["host"], dirty], STUDY)[1])
    unknown = copy.deepcopy(slices["http"])
    unknown["commit"], unknown["tree_clean"] = None, None
    problems = nr([slices["host"], unknown], STUDY)[1]
    assert any("not all from one known commit" in p for p in problems) and any("not known to be clean" in p for p in problems)
    other_entries = copy.deepcopy(slices["http"])
    other_entries["entries"] = {"first-draft": 1, "under-approval": 2}
    assert any("differ in `entries`" in p for p in nr([slices["host"], other_entries], STUDY)[1])


def test_a_case_that_is_not_the_studys_or_is_not_what_a_case_is_is_refused(slices):
    odd = copy.deepcopy(slices["http"])
    odd["open/http/somewhere"] = copy.deepcopy(odd["open/http/under_approval"])
    assert any("cases that are not the study's" in p for p in nr([slices["host"], odd], STUDY)[1])
    fields = copy.deepcopy(slices["http"])
    del fields["open/http/under_approval"]["gaps_ms"]
    assert any("has the fields" in p for p in nr([slices["host"], fields], STUDY)[1])
    wrong = copy.deepcopy(slices["http"])
    wrong["open/http/under_approval"]["gap_ms"] += 1.0
    assert any("gap_ms is not the median of gaps_ms" in p for p in nr([slices["host"], wrong], STUDY)[1])


def test_the_command_reads_the_study_file_writes_one_file_per_world_and_size_and_stops_on_a_problem(slices, tmp_path):
    files = []
    for name, s in slices.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(s))
        files.append(str(tmp_path / f"{name}.json"))
    (tmp_path / "study.json").write_text(json.dumps({"slices": STUDY}))
    assert mt.main(["--no-rule", "--study", str(tmp_path / "study.json"), "--out", str(tmp_path / "out"), *files]) == 0
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["timing_multistate_0.json"]
    assert mt.main(["--no-rule", "--study", str(tmp_path / "study.json"), "--out", str(tmp_path / "bad"), files[0]]) == 1 and not (tmp_path / "bad").exists()  # nothing is written for an incomplete study


def test_the_study_file_of_the_repository_lists_the_slices_and_controls_of_the_design():
    study, controls = mt.load_study(), mt.load_controls()
    assert all(e["n_pairs"] == 300 and e["repeats"] == 7 and e["separate_processes"] for e in study + controls)  # the numbers the final run is made with
    states = [f"states:{w}" for w in mt.STATE_WORKFLOWS]
    assert {(e["world"], e["people_arg"], e["level"]) for e in study} == {("multistate", 0, lv) for lv in ("host", "http")} | {(w, 3016, lv) for w in states for lv in ("host", "http")}
    assert {(e["world"], e["people_arg"], e["control"]) for e in controls} == (
        {("multistate", 0, c) for c in ("same", "ghost2")} | {(w, 3016, c) for w in states for c in ("same", "ghost2", "twin")})
    assert all(mt.known_world(e["world"]) for e in study)
    assert len(mt.expected_cases("multistate")) == 6 * 2 and len(mt.expected_cases("multistate", ("host",))) == 6
    card7 = mt.expected_for("states:card7_official_document", [e for e in study if e["world"] == "states:card7_official_document"])
    assert {"act_sign/http/approved", "act_approve/host/under_approval", "list/http/h2000", "keyword/host/stored", "act_unoffered/http/stored"} <= card7
    assert not any("_cold" in k for k in card7)


def test_the_large_world_has_the_engine_alone_once_per_route():
    want = mt.expected_cases("large")
    assert {"open/engine/large", "act/engine/large"} <= want and len(want) == 2 * 2 + 2


def distinct(slices):
    """Host and HTTP slices whose every case holds different numbers, so that a merge that swaps, averages or replaces a field shows."""
    out = copy.deepcopy(slices)
    for n, level in enumerate(("host", "http")):
        for k, v in mt.cases_of(out[level]).items():
            v["gaps_ms"] = [0.1 + n, 0.1 + n, 0.9 + n]  # uneven: the median (0.1 + n) is not the mean
            v["gap_ms"] = statistics.median(v["gaps_ms"])
            v["hidden_ms"], v["missing_ms"] = 5.0 + n, 4.0 + n
            v["missing_runs_ms"] = [4.0 + n, 4.1 + n, 4.2 + n]
            v["hidden_runs_ms"] = [m + g for m, g in zip(v["missing_runs_ms"], v["gaps_ms"])]
            v["run_ci95_ms"] = [[g - 0.05, g + 0.05] for g in v["gaps_ms"]]
            v["gap_ci95_ms"] = [0.05 + n, 0.3 + n]
            v["gap_spread_ms"] = 0.02 + n
    return out


def test_every_merged_case_is_its_input_case_field_by_field(slices):
    d = distinct(slices)
    merged, problems = nr([d["host"], d["http"]], STUDY)
    assert problems == []
    out = next(iter(merged.values()))
    for level in ("host", "http"):
        for k, v in mt.cases_of(d[level]).items():
            assert out[k] == v
    assert out["open/host/under_approval"]["gap_ci95_ms"] != out["open/http/under_approval"]["gap_ci95_ms"]


def test_pairs_and_repeats_must_be_the_studys(slices):
    one = copy.deepcopy(slices["http"])
    one["open/http/under_approval"]["repeats"] = 1
    assert any("1 repeats" in p for p in nr([slices["host"], one], STUDY)[1])
    one = copy.deepcopy(slices["http"])  # consistent in itself (one gap for one repeat), still not the study's two repeats
    c = one["open/http/under_approval"]
    c["repeats"], c["gaps_ms"] = 1, c["gaps_ms"][:1]
    c["gap_ms"] = c["gaps_ms"][0]
    assert any("1 repeats" in p for p in nr([slices["host"], one], STUDY)[1])
    pairs = copy.deepcopy(slices["http"])
    pairs["open/http/under_approval"]["n_pairs"] = 7
    assert any("7 pairs" in p for p in nr([slices["host"], pairs], STUDY)[1])
    gaps = copy.deepcopy(slices["http"])
    gaps["open/http/under_approval"]["gaps_ms"] = gaps["open/http/under_approval"]["gaps_ms"] * 3
    assert any("gaps for 3 repeats" in p for p in nr([slices["host"], gaps], STUDY)[1])
    bare = [dict(e) for e in STUDY]
    del bare[0]["repeats"]
    assert any("one `n_pairs` and one `repeats`" in p for p in nr([slices["host"], slices["http"]], bare)[1])


def test_the_default_of_the_timing_command_is_the_studys():
    study = mt.load_study()
    src = open(rt.__file__).read()
    assert all(f'"--repeats": "{e["repeats"]}"' in src and f'"--n": "{e["n_pairs"]}"' in src for e in study)


def test_the_merged_commit_and_tree_are_known_only_when_all_slices_agree(slices):
    merged, _ = nr([slices["host"], slices["http"]], STUDY)
    assert next(iter(merged.values()))["commit"] == COMMIT and next(iter(merged.values()))["tree_clean"] is True
    other = copy.deepcopy(slices["http"])
    other["commit"] = "b" * 40
    merged, problems = nr([slices["host"], other], STUDY)
    assert problems and merged == {}  # a result with a problem is not handed on
    dirty = copy.deepcopy(slices["http"])
    dirty["tree_clean"] = False
    merged, problems = nr([slices["host"], dirty], STUDY)
    assert problems and merged == {}


def test_slices_that_hold_different_numbers_of_people_or_fewer_than_asked_for_are_refused(slices):
    other = copy.deepcopy(slices["http"])
    other["people"] += 1
    assert any("differ in the number of people" in p for p in nr([slices["host"], other], STUDY)[1])
    study = [dict(e, people_arg=5000) for e in STUDY]
    asked = [dict(s, people_arg=5000) for s in slices.values()]
    assert any("5000 people were asked for" in p for p in nr(asked, study)[1])


def test_the_states_the_interval_and_the_text_reads_are_checked(slices):
    states = copy.deepcopy(slices["http"])
    states["states"] = {"x": 1}
    other = copy.deepcopy(slices["host"])
    other["states"] = {"x": 2}
    assert any("differ in `states`" in p for p in nr([other, states], STUDY)[1])
    ci = copy.deepcopy(slices["http"])
    ci["open/http/under_approval"]["gap_ci95_ms"] = [0.0]
    assert any("not two numbers" in p for p in nr([slices["host"], ci], STUDY)[1])
    reads = copy.deepcopy(slices["http"])
    reads["open/http/under_approval"]["text_reads"] = 2
    assert any("read the text index 2 times" in p for p in nr([slices["host"], reads], STUDY)[1])


def test_a_world_that_is_not_known_or_a_result_without_the_size_names_the_cause(slices):
    odd = dict(slices["http"], world="elsewhere")
    assert any("'elsewhere' is not one of" in p for p in nr([odd], STUDY)[1])
    bare = {k: v for k, v in slices["http"].items() if k != "people_arg"}
    assert any("does not say how many people were asked for" in p for p in nr([bare], STUDY)[1])


def test_allow_partial_relaxes_only_what_is_missing_and_marks_the_result(slices, tmp_path):
    merged, problems = nr([slices["host"]], STUDY, allow_partial=True)
    out = next(iter(merged.values()))
    assert problems == [] and out["partial"] is True and len(out["missing"]) == 6
    other = copy.deepcopy(slices["http"])
    other["commit"], other["tree_clean"] = "b" * 40, False
    problems = nr([slices["host"], other], STUDY, allow_partial=True)[1]
    assert any("not all from one known commit" in p for p in problems) and any("not known to be clean" in p for p in problems)
    short = copy.deepcopy(slices["http"])
    short["open/http/under_approval"]["repeats"] = 1
    assert nr([slices["host"], short], STUDY, allow_partial=True)[1]
    (tmp_path / "study.json").write_text(json.dumps({"slices": STUDY}))
    (tmp_path / "host.json").write_text(json.dumps(slices["host"]))
    assert mt.main(["--allow-partial", "--no-rule", "--study", str(tmp_path / "study.json"), "--out", str(tmp_path / "o"), str(tmp_path / "host.json")]) == 0
    assert [p.name for p in (tmp_path / "o").iterdir()] == ["timing_multistate_0_partial.json"]
    assert json.loads((tmp_path / "o" / "timing_multistate_0_partial.json").read_text())["partial"] is True
    (tmp_path / "other.json").write_text(json.dumps(other))
    assert mt.main(["--allow-partial", "--no-rule", "--study", str(tmp_path / "study.json"), "--out", str(tmp_path / "o2"), str(tmp_path / "host.json"), str(tmp_path / "other.json")]) == 1
    assert not (tmp_path / "o2").exists()  # a commit or tree problem writes nothing, with or without the flag


def test_the_timing_command_writes_the_people_asked_for_the_commit_and_the_tree(tmp_path):
    from evalkit.http_replay import tree_state

    out = tmp_path / "t.json"
    rt.main(["--world", "multistate", "--level", "host", "--n", "3", "--repeats", "2", "--people", "0", "--json", str(out)])
    r = json.loads(out.read_text())
    assert r["people_arg"] == 0 and (r["commit"], r["tree_clean"]) == tree_state()
    rt.main(["--world", "multistate", "--level", "host", "--n", "3", "--repeats", "2", "--people", "40", "--json", str(out)])
    assert json.loads(out.read_text())["people_arg"] == 40
    assert all(v["repeats"] == 2 and len(v["gaps_ms"]) == 2 for v in mt.cases_of(r).values())


def test_a_run_during_which_the_code_changes_writes_nothing(tmp_path, monkeypatch):
    states = iter([("a" * 40, True), ("b" * 40, True)])
    from evalkit import http_replay

    monkeypatch.setattr(http_replay, "tree_state", lambda: next(states))
    out = tmp_path / "t.json"
    with pytest.raises(SystemExit, match="changed while the run was timing"):
        rt.main(["--world", "multistate", "--level", "host", "--n", "3", "--repeats", "2", "--json", str(out)])
    assert not out.exists()


def test_slices_of_two_commits_or_an_unclean_tree_give_exit_1_and_no_file_with_or_without_the_partial_flag(slices, tmp_path):
    (tmp_path / "study.json").write_text(json.dumps({"slices": STUDY}))
    other, dirty = copy.deepcopy(slices["http"]), copy.deepcopy(slices["http"])
    other["commit"], dirty["tree_clean"] = "b" * 40, False
    for n, bad in (("commit", other), ("dirty", dirty)):
        (tmp_path / "host.json").write_text(json.dumps(slices["host"]))
        (tmp_path / f"{n}.json").write_text(json.dumps(bad))
        for flag in ([], ["--allow-partial"]):
            out = tmp_path / f"out_{n}_{len(flag)}"
            assert mt.main([*flag, "--study", str(tmp_path / "study.json"), "--out", str(out), str(tmp_path / "host.json"), str(tmp_path / f"{n}.json")]) == 1
            assert not out.exists()


def test_a_gap_that_is_the_mean_of_uneven_gaps_and_not_their_median_is_refused(slices):
    d = distinct(slices)
    case = d["http"]["open/http/under_approval"]
    assert statistics.mean(case["gaps_ms"]) != statistics.median(case["gaps_ms"])
    case["gap_ms"] = statistics.mean(case["gaps_ms"])
    assert any("gap_ms is not the median of gaps_ms" in p for p in nr([d["host"], d["http"]], STUDY)[1])


def test_the_interval_must_be_two_numbers_and_the_states_are_handed_on(slices):
    for bad in ([None, None], [None, 0.1], ["a", 0.1], [0.1, 0.2, 0.3], "ab", None):
        ci = copy.deepcopy(slices["http"])
        ci["open/http/under_approval"]["gap_ci95_ms"] = bad
        assert any("not two numbers" in p for p in nr([slices["host"], ci], STUDY)[1]), bad
    host, http = copy.deepcopy(slices["host"]), copy.deepcopy(slices["http"])
    host["states"] = http["states"] = {"x": 1, "y": 2}
    merged, problems = nr([host, http], STUDY)
    assert problems == [] and next(iter(merged.values()))["states"] == {"x": 1, "y": 2}


def test_a_world_that_holds_more_people_than_were_asked_for_is_refused_too(slices):
    study = [dict(e, people_arg=5) for e in STUDY]
    asked = [dict(s, people_arg=5) for s in slices.values()]
    assert asked[0]["people"] > 5 and any("5 people were asked for" in p for p in nr(asked, study)[1])


def test_a_listed_slice_without_a_result_is_named_under_the_partial_flag(slices, tmp_path, capsys):
    (tmp_path / "study.json").write_text(json.dumps({"slices": STUDY + [{"world": "multistate", "people_arg": 3016, "level": "http", "n_pairs": 3, "repeats": 3}]}))
    for n in ("host", "http"):
        (tmp_path / f"{n}.json").write_text(json.dumps(slices[n]))
    assert mt.main(["--allow-partial", "--no-rule", "--study", str(tmp_path / "study.json"), "--out", str(tmp_path / "o"), str(tmp_path / "host.json"), str(tmp_path / "http.json")]) == 0
    assert "NOTE: multistate, 3016 people asked for, http: no result" in capsys.readouterr().out


def test_the_commit_and_tree_of_the_result_are_those_taken_before_the_run(tmp_path, monkeypatch):
    from evalkit import http_replay

    for first, clean in (("a" * 40, True), ("a" * 40, False)):
        calls = iter([(first, clean), (first, clean), ("c" * 40, not clean)])  # a third call would give other values
        monkeypatch.setattr(http_replay, "tree_state", lambda: next(calls))
        out = tmp_path / "t.json"
        rt.main(["--world", "multistate", "--level", "host", "--n", "3", "--repeats", "2", "--json", str(out)])
        r = json.loads(out.read_text())
        assert (r["commit"], r["tree_clean"]) == (first, clean)


def test_no_note_about_missing_slices_is_printed_when_a_problem_refused_the_slices_that_were_there(slices, tmp_path, capsys):
    other = copy.deepcopy(slices["http"])
    other["commit"] = "b" * 40
    (tmp_path / "study.json").write_text(json.dumps({"slices": STUDY}))
    (tmp_path / "host.json").write_text(json.dumps(slices["host"]))
    (tmp_path / "http.json").write_text(json.dumps(other))
    assert mt.main(["--allow-partial", "--no-rule", "--study", str(tmp_path / "study.json"), "--out", str(tmp_path / "o"), str(tmp_path / "host.json"), str(tmp_path / "http.json")]) == 1
    out = capsys.readouterr().out
    assert "PROBLEM:" in out and "NOTE:" not in out


def test_a_case_that_was_not_timed_on_two_refusals_as_not_found_is_refused(slices):
    for bad in ({"hidden": "404 not_found", "missing": "403 forbidden"}, {"hidden": "200 ok", "missing": "404 not_found"}, None):
        odd = copy.deepcopy(slices["http"])
        odd["open/http/under_approval"]["reply"] = bad
        assert any("not timed on two refusals as not found" in p for p in nr([slices["host"], odd], STUDY)[1]), bad
    merged, problems = nr([slices["host"], slices["http"]], STUDY)
    assert problems == [] and all(v["reply"] == {"hidden": "404 not_found", "missing": "404 not_found"} for v in mt.cases_of(next(iter(merged.values()))).values())


def test_a_control_run_is_not_a_slice_and_the_controls_are_keyed_by_their_name():
    for world, control in (("multistate", "same"), ("multistate", "ghost2")):
        r = rt.run(("host", "http"), 3, 1, 0, world, control)
        keys = [k for k, v in r.items() if isinstance(v, dict) and "gap_ms" in v]
        assert r["control"] == control and keys and all(k.endswith(f"/ctl_{control}") for k in keys)
        assert all(r[k]["reply"] == {"hidden": "404 not_found", "missing": "404 not_found"} for k in keys)
        r["commit"], r["tree_clean"], r["people_arg"] = COMMIT, True, 0
        assert any("does not list" in p for p in nr([r], STUDY)[1])
    with pytest.raises(SystemExit):
        rt.run(("host",), 3, 1, 0, "multistate", "twin")
    with pytest.raises(SystemExit):
        rt.run(("host",), 3, 1, 0, "multistate", "nonsense")


def test_the_repeats_made_in_processes_of_their_own_come_back_as_one_result_with_a_process_id_each(tmp_path):
    out = tmp_path / "p.json"
    rt.main(["--world", "multistate", "--level", "host", "--n", "3", "--repeats", "3", "--procs", "--json", str(out)])
    r = json.loads(out.read_text())
    cases = mt.cases_of(r)
    assert len(cases) == 6 and all(len(set(v["pids"])) == 3 and v["repeats"] == 3 and len(v["gaps_ms"]) == 3 and "_runs" not in v for v in cases.values())
    assert all(v["reply"] == {"hidden": "404 not_found", "missing": "404 not_found"} for v in cases.values())
    study = [dict(e, separate_processes=True) for e in STUDY]
    r["commit"], r["tree_clean"] = COMMIT, True
    host_only = [dict(study[0])]
    assert nr([r], host_only)[1] == []


def test_the_study_that_asks_for_separate_processes_refuses_repeats_made_in_one(slices):
    study = [dict(e, separate_processes=True) for e in STUDY]
    assert any("a process of its own for each repeat" in p for p in nr([slices["host"], slices["http"]], study)[1])
    assert nr([slices["host"], slices["http"]], STUDY)[1] == []
    odd = copy.deepcopy(slices["http"])
    odd["open/http/under_approval"]["pids"] = [1]
    assert any("one process id per repeat" in p for p in nr([slices["host"], odd], STUDY)[1])


def test_runs_whose_medians_do_not_give_their_gaps_are_refused(slices):
    odd = copy.deepcopy(slices["http"])
    odd["open/http/under_approval"]["hidden_runs_ms"][0] += 0.5
    assert any("medians of the runs do not give the gaps" in p for p in nr([slices["host"], odd], STUDY)[1])
    short = copy.deepcopy(slices["http"])
    short["open/http/under_approval"]["missing_runs_ms"] = short["open/http/under_approval"]["missing_runs_ms"][:1]
    assert any("medians of the runs do not give the gaps" in p for p in nr([slices["host"], short], STUDY)[1])


def test_a_case_without_an_interval_for_each_run_is_refused(slices):
    odd = copy.deepcopy(slices["http"])
    odd["open/http/under_approval"]["run_ci95_ms"] = odd["open/http/under_approval"]["run_ci95_ms"][:1]
    assert any("one interval of two numbers is needed for each run" in p for p in nr([slices["host"], odd], STUDY)[1])
    odd = copy.deepcopy(slices["http"])
    odd["open/http/under_approval"]["run_ci95_ms"][0] = [0.3, 0.1]
    assert any("one interval of two numbers" in p for p in nr([slices["host"], odd], STUDY)[1])


CONTROLS = [{"world": "multistate", "people_arg": 0, "control": c, "n_pairs": 3, "repeats": 3} for c in ("same", "ghost2")]


@pytest.fixture(scope="module")
def controls_made():
    out = {}
    for c in ("same", "ghost2"):
        r = rt.run(("host", "http"), 3, 3, 0, "multistate", c)
        r["commit"], r["tree_clean"], r["people_arg"] = COMMIT, True, 0
        out[c] = r
    return out


def test_the_controls_are_joined_by_their_own_name_and_the_study_lists_them(slices, controls_made):
    merged, problems = nr([slices["host"], slices["http"], *controls_made.values()], STUDY, controls=CONTROLS)
    assert problems == [] and set(merged) == {("multistate", 0), ("multistate", 0, "same"), ("multistate", 0, "ghost2")}
    assert merged[("multistate", 0, "same")]["control"] == "same" and len(mt.cases_of(merged[("multistate", 0, "same")])) == 6 * 2
    _, problems = nr([slices["host"], slices["http"], controls_made["same"]], STUDY, controls=CONTROLS)
    assert any("control ghost2: the study lists it and there is no result" in p for p in problems)
    _, problems = nr([slices["host"], slices["http"], *controls_made.values()], STUDY, controls=CONTROLS[:1])
    assert any("does not list" in p and "ghost2" in p for p in problems)
    merged, problems = nr([slices["host"], slices["http"], controls_made["same"]], STUDY, allow_partial=True, controls=CONTROLS)
    assert problems == [] and ("multistate", 0, "ghost2") not in merged


def test_slices_and_controls_must_all_be_of_one_commit_and_each_control_is_checked_like_a_slice(slices, controls_made):
    other = copy.deepcopy(controls_made["same"])
    other["commit"] = "b" * 40
    merged, problems = nr([slices["host"], slices["http"], other, controls_made["ghost2"]], STUDY, controls=CONTROLS)
    assert merged == {} and any("not all from one commit" in p for p in problems)
    odd = copy.deepcopy(controls_made["same"])
    odd["open/http/ctl_same"]["repeats"] = 1
    assert any("1 repeats" in p for p in nr([slices["host"], slices["http"], odd, controls_made["ghost2"]], STUDY, controls=CONTROLS)[1])
    dirty = copy.deepcopy(controls_made["ghost2"])
    dirty["tree_clean"] = False
    assert any("not known to be clean" in p for p in nr([slices["host"], slices["http"], controls_made["same"], dirty], STUDY, controls=CONTROLS)[1])


@pytest.fixture
def conditions_only(monkeypatch):
    """These tests read conditions 1 to 3, the bars and the growth rule. The family-wise layer (Holm over the t-test and TOST p-values, the calibration check) is
    tested in test_timing_states.py; here it lets through every case that meets the conditions and calls none equivalent."""
    monkeypatch.setattr(mt, "p_difference", lambda gaps: 0.0)
    monkeypatch.setattr(mt, "p_equivalence", lambda gaps, delta=mt.DELTA_MS: 1.0)
    monkeypatch.setattr(mt, "binomial_upper_limit", lambda n, rate=0.05, level=0.99: n)


def shaped(result, gaps, ci):
    """A copy of a slice or control whose every case has the process gaps `gaps` and the interval `ci`."""
    out = copy.deepcopy(result)
    for v in mt.cases_of(out).values():
        v["gaps_ms"], v["gap_ms"], v["gap_ci95_ms"] = list(gaps), statistics.median(gaps), list(ci)
        v["missing_runs_ms"] = [4.0] * len(gaps)
        v["hidden_runs_ms"] = [4.0 + g for g in gaps]
        v["run_ci95_ms"] = [[g - 0.01, g + 0.01] for g in gaps]
    return out


def verdicts(slices, controls_made, gaps, ci, control_gaps=(0.01, -0.02, 0.03), control_ci=(-0.05, 0.05)):
    host, http = shaped(slices["host"], gaps, ci), shaped(slices["http"], gaps, ci)
    ctl = [shaped(c, control_gaps, control_ci) for c in controls_made.values()]
    merged, problems = nr([host, http, *ctl], STUDY, controls=CONTROLS)
    assert problems == []
    return merged


def test_the_rule_the_largest_control_gap_and_the_reading_of_every_case(slices, controls_made, conditions_only):
    merged = verdicts(slices, controls_made, (0.3, 0.2, 0.4), (0.1, 0.5))
    result = merged[("multistate", 0)]
    assert result["control_max_abs_gap_ms"] == pytest.approx(0.01)  # the gap of a control case is the median of its process gaps (0.01, -0.02, 0.03): 0.01
    reading = result["rule"]["open/http/under_approval"]
    assert reading["verdict"] == mt.VERDICT_YES and reading["smallest_process_gap_ms"] == 0.2 and reading["process_gaps_one_sign"] and reading["interval_excludes_zero_on_that_side"]
    assert set(result["rule"]) == {k for k in result if isinstance(result[k], dict) and "gap_ms" in result[k]}


def test_each_part_of_the_rule_is_needed(slices, controls_made, conditions_only):
    no = mt.VERDICT_NO
    mixed = verdicts(slices, controls_made, (0.3, 0.2, -0.4), (0.1, 0.5))["multistate", 0]["rule"]["open/http/under_approval"]
    assert mixed["verdict"] == no and not mixed["process_gaps_one_sign"]
    zero = verdicts(slices, controls_made, (0.3, 0.0, 0.4), (0.1, 0.5))["multistate", 0]["rule"]["open/http/under_approval"]
    assert zero["verdict"] == no and not zero["process_gaps_one_sign"]  # a gap of 0 is no sign
    wide = verdicts(slices, controls_made, (0.3, 0.2, 0.4), (-0.1, 0.5))["multistate", 0]["rule"]["open/http/under_approval"]
    assert wide["verdict"] == no and wide["process_gaps_one_sign"] and not wide["interval_excludes_zero_on_that_side"]
    wrong_side = verdicts(slices, controls_made, (0.3, 0.2, 0.4), (-0.5, -0.1))["multistate", 0]["rule"]["open/http/under_approval"]
    assert wrong_side["verdict"] == no and not wrong_side["interval_excludes_zero_on_that_side"]
    small = verdicts(slices, controls_made, (0.3, 0.01, 0.4), (0.1, 0.5), control_gaps=(0.05, 0.05, 0.05))["multistate", 0]["rule"]["open/http/under_approval"]
    assert small["verdict"] == no and small["smallest_process_gap_ms"] == 0.01  # not larger than the largest control gap
    equal = verdicts(slices, controls_made, (0.3, 0.05, 0.4), (0.1, 0.5), control_gaps=(0.05, 0.05, 0.05))["multistate", 0]["rule"]["open/http/under_approval"]
    assert equal["verdict"] == no  # larger, not equal
    negative = verdicts(slices, controls_made, (-0.3, -0.2, -0.4), (-0.5, -0.1))["multistate", 0]["rule"]["open/http/under_approval"]
    assert negative["verdict"] == mt.VERDICT_YES


def test_an_interval_that_holds_or_touches_zero_is_not_a_difference_whichever_the_sign(slices, controls_made, conditions_only):
    """The interval must be on the side of the gaps: all gaps one sign and an interval that straddles or touches 0 reads no difference, for negative gaps as for positive."""
    for gaps, ci in (((-0.3, -0.2, -0.4), (-0.5, 0.1)),   # negative gaps, interval straddles 0 (a test of its upper end only would call this a difference)
                     ((0.3, 0.2, 0.4), (-0.1, 0.5)),      # positive gaps, interval straddles 0 (a test of its lower end only would not)
                     ((-0.3, -0.2, -0.4), (-0.5, 0.0)),   # touches 0 from below
                     ((0.3, 0.2, 0.4), (0.0, 0.5))):      # touches 0 from above
        r = verdicts(slices, controls_made, gaps, ci)[("multistate", 0)]["rule"]["open/http/under_approval"]
        assert r["process_gaps_one_sign"] and not r["interval_excludes_zero_on_that_side"] and r["verdict"] == mt.VERDICT_NO, (gaps, ci)
    for gaps, ci in (((-0.3, -0.2, -0.4), (-0.5, -0.1)), ((0.3, 0.2, 0.4), (0.1, 0.5))):  # the same gaps with the interval on their side: a difference
        assert verdicts(slices, controls_made, gaps, ci)[("multistate", 0)]["rule"]["open/http/under_approval"]["verdict"] == mt.VERDICT_YES


def test_a_large_control_gap_of_either_sign_sets_the_bar(slices, controls_made, conditions_only):
    merged = verdicts(slices, controls_made, (0.3, 0.2, 0.4), (0.1, 0.5), control_gaps=(-0.25, -0.25, -0.25), control_ci=(-0.3, -0.2))
    result = merged[("multistate", 0)]
    assert result["control_max_abs_gap_ms"] == pytest.approx(0.25) and result["rule"]["open/http/under_approval"]["verdict"] == mt.VERDICT_NO  # 0.2 is not larger than 0.25


GROWTH_WORLD = "states:regulation_single"


def states_world(slices, gaps_by_label, level="http", extra=None):
    """A result of the world of every state of regulation_single with, at `level`, every route of each label given with the process gaps given."""
    base = next(iter(mt.cases_of(slices["http"]).values()))
    out = {"world": GROWTH_WORLD, "people": 17, "people_arg": 0, "entries": {}, "commit": COMMIT, "tree_clean": True, **(extra or {})}
    labels = mt.state_labels(GROWTH_WORLD)
    for lb, gaps in gaps_by_label.items():
        for r in (labels[lb] if lb in labels else mt.state_control_routes(GROWTH_WORLD, lb[len("ctl_"):])):
            v = copy.deepcopy(base)
            v["gaps_ms"], v["gap_ms"] = list(gaps), statistics.median(gaps)
            v["gap_ci95_ms"] = [min(gaps) - 0.02, max(gaps) + 0.02] if min(gaps) > 0 else [min(gaps) - 0.05, max(gaps) + 0.05]
            v["missing_runs_ms"], v["hidden_runs_ms"] = [4.0] * len(gaps), [4.0 + g for g in gaps]
            v["run_ci95_ms"] = [[g - 0.01, g + 0.01] for g in gaps]
            v["reply"] = dict(mt.EMPTY if r in mt.ANSWERED else mt.NOT_FOUND)
            out[f"{r}/{level}/{lb}"] = v
    return out


def growth(slices, by_label):
    """The four histories of the first state; the later states are left out (a partial merge)."""
    study = [{"world": GROWTH_WORLD, "people_arg": 0, "level": "http", "n_pairs": 3, "repeats": 3}]
    ctl = [{"world": GROWTH_WORLD, "people_arg": 0, "control": "same", "n_pairs": 3, "repeats": 3}]
    control = states_world(slices, {"ctl_same": (0.01, -0.01, 0.0)}, "host", {"control": "same"})
    control.update({k.replace("/host/", "/http/"): v for k, v in list(control.items()) if isinstance(v, dict) and "gap_ms" in v})
    main = states_world(slices, {lb: g for lb, g in by_label.items() if lb != "h2000"})
    long = states_world(slices, {"h2000": by_label["h2000"]})
    merged, problems = nr([main, long, control], study, allow_partial=True, controls=ctl)
    assert problems == [], problems
    return merged[(GROWTH_WORLD, 0)]


UP = {"h4": (0.2, 0.25, 0.3), "h50": (0.3, 0.35, 0.4), "h500": (0.4, 0.45, 0.5), "h2000": (0.5, 0.55, 0.6)}


def test_the_gap_may_be_said_to_grow_with_history_only_if_every_history_passes_and_the_gaps_increase(slices, conditions_only):
    result = growth(slices, UP)
    assert all(result["history_growth"][f"{r}/http"] is True for r in mt.state_labels(GROWTH_WORLD)["h4"]) and result["control_max_abs_gap_ms"] == pytest.approx(0.0)
    flat = growth(slices, dict(UP, h500=(0.3, 0.35, 0.4)))  # equal to the one before it: not increasing
    assert all(v is False for v in flat["history_growth"].values())
    down = growth(slices, dict(UP, h2000=(0.35, 0.4, 0.45)))
    assert all(v is False for v in down["history_growth"].values())
    weak = growth(slices, dict(UP, h4=(0.2, -0.25, 0.3)))  # one history whose process gaps differ in sign
    assert all(v is False for v in weak["history_growth"].values()) and weak["rule"]["open/http/h4"]["verdict"] == mt.VERDICT_NO


def test_a_world_with_one_history_has_no_growth_reading(slices, controls_made):
    assert "history_growth" not in verdicts(slices, controls_made, (0.3, 0.2, 0.4), (0.1, 0.5))[("multistate", 0)]


def test_the_bar_is_the_largest_control_gap_over_all_the_controls_not_the_smallest(slices, controls_made):
    host, http = shaped(slices["host"], (0.3, 0.15, 0.4), (0.1, 0.5)), shaped(slices["http"], (0.3, 0.15, 0.4), (0.1, 0.5))
    small, large = ((0.01, 0.01, 0.01), (0.0, 0.02)), ((0.2, 0.2, 0.2), (0.1, 0.3))
    for same, ghost2 in ((small, large), (large, small)):  # whichever control holds the large gap, and whichever comes first in the merged order
        merged, problems = nr([host, http, shaped(controls_made["same"], *same), shaped(controls_made["ghost2"], *ghost2)], STUDY, controls=CONTROLS)
        assert problems == []
        result = merged[("multistate", 0)]
        assert result["control_max_abs_gap_ms"] == pytest.approx(0.2) and result["rule"]["open/http/under_approval"]["verdict"] == mt.VERDICT_NO  # 0.15 is above the small control and below the large


def test_the_rule_is_not_written_for_the_engine_level(slices):
    case = copy.deepcopy(next(iter(mt.cases_of(slices["http"]).values())))
    case["gaps_ms"], case["gap_ms"], case["gap_ci95_ms"] = [0.3, 0.2, 0.4], 0.3, [0.1, 0.5]
    merged = {("large", 0): {"world": "large", "open/http/large": case, "open/engine/large": case},
              ("large", 0, "same"): {"world": "large", "control": "same", "open/http/ctl_same": dict(case, gaps_ms=[0.01, 0.0, -0.01], gap_ms=0.0)}}
    mt.apply_rule(merged)
    assert set(merged[("large", 0)]["rule"]) == {"open/http/large"} and merged[("large", 0)]["control_max_abs_gap_ms"] == 0.0
    assert "rule" not in merged[("large", 0, "same")]  # a control is not read by the rule


def test_the_command_writes_the_controls_under_their_own_names_and_applies_the_rule(slices, controls_made, tmp_path):
    (tmp_path / "study.json").write_text(json.dumps({"slices": STUDY, "controls": CONTROLS}))
    files = []
    for n, r in {"host": slices["host"], "http": slices["http"], "same": controls_made["same"], "ghost2": controls_made["ghost2"]}.items():
        (tmp_path / f"{n}.json").write_text(json.dumps(r))
        files.append(str(tmp_path / f"{n}.json"))
    assert mt.main(["--study", str(tmp_path / "study.json"), "--out", str(tmp_path / "out"), *files]) == 0
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["timing_multistate_0.json", "timing_multistate_0_ctl_ghost2.json", "timing_multistate_0_ctl_same.json"]
    written = json.loads((tmp_path / "out" / "timing_multistate_0.json").read_text())
    assert "rule" in written and written["control_max_abs_gap_ms"] is not None


NEG = {"h4": (-0.1, -0.12, -0.08), "h50": (-0.3, -0.32, -0.28), "h500": (-0.5, -0.52, -0.48), "h2000": (-0.9, -0.92, -0.88)}


def test_growth_is_the_size_of_the_gap_with_all_gaps_of_one_sign(slices, conditions_only):
    """Gaps of -0.1, -0.3, -0.5, -0.9 over the four histories are growth (their sizes increase); a test of the signed values would call them shrinking."""
    assert all(v is True for v in growth(slices, NEG)["history_growth"].values())
    assert all(v is False for v in growth(slices, dict(NEG, h2000=(0.9, 0.92, 0.88)))["history_growth"].values())  # the last history on the other side of zero
    assert all(v is False for v in growth(slices, dict(NEG, h2000=(-0.4, -0.42, -0.38)))["history_growth"].values())  # the size does not increase
    assert all(v is False for v in growth(slices, dict(NEG, h500=(-0.3, -0.32, -0.28)))["history_growth"].values())  # equal sizes are not an increase
    assert all(v is True for v in growth(slices, {k: tuple(-x for x in g) for k, g in NEG.items()})["history_growth"].values())  # and for positive gaps the same


def test_the_control_cases_behind_the_bar_are_counted_and_a_partial_merge_says_which_controls_are_missing(slices, controls_made):
    merged, problems = mt.merge([slices["host"], slices["http"], *controls_made.values()], STUDY, controls=CONTROLS)
    result = merged[("multistate", 0)]
    assert problems == [] and result["control_cases_used"] == 24 and result["controls_used"] == ["ghost2", "same"] and "controls_missing" not in result and not result.get("partial")
    merged, problems = mt.merge([slices["host"], slices["http"], controls_made["same"]], STUDY, allow_partial=True, controls=CONTROLS)
    result = merged[("multistate", 0)]
    assert problems == [] and result["control_cases_used"] == 12 and result["controls_used"] == ["same"] and result["controls_missing"] == ["multistate@0:ghost2"] and result["partial"] is True


def test_a_merge_that_cannot_read_the_gaps_raises_and_so_does_one_with_no_control_result(slices, controls_made):
    with pytest.raises(ValueError, match="no control case"):
        mt.merge([slices["host"], slices["http"]], STUDY)  # the study given without its controls
    with pytest.raises(ValueError, match="no control case"):
        mt.merge([slices["host"], slices["http"]], STUDY, allow_partial=True, controls=CONTROLS)  # controls listed, none made
    merged, problems = mt.merge([slices["host"], slices["http"]], STUDY, rule=False)  # asked not to read them
    assert problems == [] and "rule" not in merged[("multistate", 0)]


def test_an_interval_with_its_lower_end_above_its_upper_end_is_refused(slices):
    odd = copy.deepcopy(slices["http"])
    odd["open/http/under_approval"]["gap_ci95_ms"] = [0.3, 0.1]
    assert any("lower end above its upper end" in p for p in nr([slices["host"], odd], STUDY)[1])


def test_the_bar_is_the_largest_control_gap_of_the_same_world_and_a_noisy_world_does_not_hide_the_gap_of_a_quiet_one(slices, conditions_only):
    case = copy.deepcopy(next(iter(mt.cases_of(slices["http"]).values())))

    def with_gaps(gaps, gap_ci=None):
        c = copy.deepcopy(case)
        c["gaps_ms"], c["gap_ms"], c["gap_ci95_ms"] = list(gaps), statistics.median(gaps), gap_ci or [min(gaps) - 0.01, max(gaps) + 0.01]
        c["missing_runs_ms"], c["hidden_runs_ms"] = [4.0] * len(gaps), [4.0 + g for g in gaps]
        c["run_ci95_ms"] = [[g - 0.01, g + 0.01] for g in gaps]
        return c

    real = (0.20, 0.22, 0.24)  # a real gap in the quiet world: one sign, interval off zero, and above the quiet world's controls
    merged = {("quiet", 3016): {"world": "quiet", "people_arg": 3016, "open/http/h4": with_gaps(real)},
              ("quiet", 3016, "same"): {"world": "quiet", "people_arg": 3016, "control": "same", "open/http/ctl_same": with_gaps((0.01, 0.0, -0.01))},
              ("noisy", 3016): {"world": "noisy", "people_arg": 3016, "open/http/h4": with_gaps((0.3, 0.32, 0.31))},
              ("noisy", 3016, "same"): {"world": "noisy", "people_arg": 3016, "control": "same", "open/http/ctl_same": with_gaps((0.5, 0.5, 0.5))}}
    mt.apply_rule(merged)
    quiet, noisy = merged[("quiet", 3016)], merged[("noisy", 3016)]
    assert quiet["control_max_abs_gap_ms"] == pytest.approx(0.0) and noisy["control_max_abs_gap_ms"] == pytest.approx(0.5)
    assert quiet["control_max_abs_gap_ms_pooled"] == pytest.approx(0.5) == noisy["control_max_abs_gap_ms_pooled"] and quiet["control_cases_used"] == 1 and quiet["control_cases_used_pooled"] == 2
    assert quiet["rule"]["open/http/h4"]["verdict"] == mt.VERDICT_YES  # flagged under its own world's bar
    pooled_reading = mt.reading(quiet["open/http/h4"], quiet["control_max_abs_gap_ms_pooled"])
    assert not pooled_reading["conditions_met"]  # and hidden under the pooled bar
    assert noisy["rule"]["open/http/h4"]["verdict"] == mt.VERDICT_NO  # the noisy world's own controls are above its gap


def test_a_world_without_controls_of_its_own_raises_even_when_others_have_them(slices):
    case = next(iter(mt.cases_of(slices["http"]).values()))
    merged = {("a", 0): {"world": "a", "open/http/h4": case}, ("a", 0, "same"): {"world": "a", "control": "same", "open/http/ctl_same": case},
              ("b", 0): {"world": "b", "open/http/h4": case}}
    with pytest.raises(ValueError, match="no control case of b"):
        mt.apply_rule(merged)


def test_the_bar_matches_the_world_and_the_size_and_a_gap_between_the_quiet_bar_and_the_pooled_one_is_flagged_only_under_its_own(slices, conditions_only):
    case = copy.deepcopy(next(iter(mt.cases_of(slices["http"])).values()) if False else next(iter(mt.cases_of(slices["http"]).values())))

    def with_gaps(gaps):
        c = copy.deepcopy(case)
        c["gaps_ms"], c["gap_ms"], c["gap_ci95_ms"] = list(gaps), statistics.median(gaps), [min(gaps) - 0.01, max(gaps) + 0.01]
        c["missing_runs_ms"], c["hidden_runs_ms"] = [4.0] * len(gaps), [4.0 + g for g in gaps]
        c["run_ci95_ms"] = [[g - 0.01, g + 0.01] for g in gaps]
        return c

    def group(world, size, gaps):
        return {"world": world, "people_arg": size, "open/http/h4": with_gaps(gaps)}

    def controls(world, size, name, gaps):
        return {"world": world, "people_arg": size, "control": name, "open/http/ctl_" + name: with_gaps(gaps)}

    merged = {("w", 20): group("w", 20, (0.30, 0.31, 0.32)), ("w", 3016): group("w", 3016, (0.30, 0.31, 0.32)),
              ("w", 20, "same"): controls("w", 20, "same", (0.9, 0.9, 0.9)),  # the small size is noisy
              ("w", 3016, "same"): controls("w", 3016, "same", (0.05, 0.05, 0.05)), ("w", 3016, "twin"): controls("w", 3016, "twin", (0.12, 0.12, 0.12)),
              ("v", 3016): group("v", 3016, (0.30, 0.31, 0.32)), ("v", 3016, "same"): controls("v", 3016, "same", (0.6, 0.6, 0.6))}
    mt.apply_rule(merged)
    big, small = merged[("w", 3016)], merged[("w", 20)]
    assert big["control_max_abs_gap_ms"] == pytest.approx(0.12) and big["controls_used"] == ["same", "twin"] and big["control_cases_used"] == 2  # the 20-people controls and the other world's do not count
    assert small["control_max_abs_gap_ms"] == pytest.approx(0.9) and merged[("v", 3016)]["control_max_abs_gap_ms"] == pytest.approx(0.6)
    assert small["controls_used"] == ["same"] and merged[("v", 3016)]["controls_used"] == ["same"] and small["control_cases_used"] == merged[("v", 3016)]["control_cases_used"] == 1  # each group lists its own controls, not those of the study
    assert big["control_max_abs_gap_ms_pooled"] == pytest.approx(0.9) and big["control_cases_used_pooled"] == 4
    reading = big["rule"]["open/http/h4"]
    assert reading["verdict"] == mt.VERDICT_YES and reading["verdict_pooled"] == mt.VERDICT_NO  # 0.30 is above 0.12 (its own bar), below 0.9 (the pooled one)
    assert small["rule"]["open/http/h4"]["verdict"] == mt.VERDICT_NO and merged[("v", 3016)]["rule"]["open/http/h4"]["verdict"] == mt.VERDICT_NO


def test_a_group_without_its_own_controls_names_its_world_and_size_and_the_command_reports_it(slices, tmp_path, capsys):
    (tmp_path / "study.json").write_text(json.dumps({"slices": STUDY, "controls": []}))
    (tmp_path / "host.json").write_text(json.dumps(slices["host"]))
    (tmp_path / "http.json").write_text(json.dumps(slices["http"]))
    assert mt.main(["--study", str(tmp_path / "study.json"), "--out", str(tmp_path / "o"), str(tmp_path / "host.json"), str(tmp_path / "http.json")]) == 1
    assert "PROBLEM:" in capsys.readouterr().out and not (tmp_path / "o").exists()


def test_what_a_world_timed_is_carried_into_the_merged_result_and_must_agree(slices):
    host, http = copy.deepcopy(slices["host"]), copy.deepcopy(slices["http"])
    for s in (host, http):
        s["who"], s["actions"], s["unoffered"] = "z_other_org", ["submit"], "amend"
    merged, problems = mt.merge([host, http], STUDY, rule=False)
    out = next(iter(merged.values()))
    assert problems == [] and (out["who"], out["actions"], out["unoffered"]) == ("z_other_org", ["submit"], "amend")
    http["who"] = "z_outsider"
    assert any("differ in `who`" in p for p in mt.merge([host, http], STUDY, rule=False)[1])


def test_the_totals_of_the_study_are_those_of_the_amendments():
    study, controls = mt.load_study(), mt.load_controls()
    group = lambda e: (e["world"], e["people_arg"])  # noqa: E731
    gaps = {g: len(mt.expected_for(g[0], [e for e in study if group(e) == g])) for g in {group(e) for e in study}}
    ctl = {g: sum(len(mt.expected_for(g[0], [dict(e, control=e["control"])])) for e in controls if group(e) == g) for g in {group(e) for e in controls}}
    assert sum(gaps.values()) == 1050 and sum(ctl.values()) == 376  # the totals of the study file
    per_level = {"card1_policy_analysis_simple": 44, "card2_policy_analysis_individual": 68, "card5_policy_analysis_sensitive": 77, "card7_official_document": 73, "knowledge_asset": 66,
                 "policy_analysis_other_unit_single": 77, "policy_analysis_team_single": 68, "regulation_single": 46}
    assert gaps == {("multistate", 0): 12, **{(f"states:{w}", 3016): 2 * n for w, n in per_level.items()}}
    assert ctl == {("multistate", 0): 24, **{(f"states:{w}", 3016): 44 for w in per_level}}
