"""The list of mutants to run against the current workflow files: the check and the remap."""

import copy
import json

import pytest

from evalkit import mutate
from evalkit.coverage import survivors as S, verdicts as V
from evalkit.worlds import load_spec

WF = "card1_policy_analysis_simple"
FIN = "change_version: finalized.access[0]: serve"
WORK = "change_version: working_document.access[0]: find"


def _real(prefix):
    return next((h, m) for h, m in V.current_mutants(WF).items() if V.full_desc(m).startswith(prefix))


def _claims(*prefixes, verdict="equivalent"):
    """Claims about mutants of the current workflow file."""
    out = {}
    for p in prefixes:
        h, m = _real(p)
        out[h] = {"desc": V.full_desc(m), "verdict": verdict, "reason": "r"}
    return {WF: out}


def _old_dir(tmp_path, edit=lambda raw: None, name="old"):
    raw = copy.deepcopy(mutate.load_raw(load_spec(WF).workflow_path))
    edit(raw)
    d = tmp_path / name
    d.mkdir(exist_ok=True)
    (d / f"{WF}.yml").write_text(mutate.dump(raw))
    return d


def _claims_in(folder, *prefixes, verdict="equivalent"):
    """Claims about mutants of the workflow file in `folder`: the list as it was made for that file."""
    made = V.mutants_of_file(folder / f"{WF}.yml")
    out = {}
    for p in prefixes:
        h, m = next((h, m) for h, m in made.items() if V.full_desc(m).startswith(p))
        out[h] = {"desc": V.full_desc(m), "verdict": verdict, "reason": "r"}
    return {WF: out}


def _narrower(raw):
    raw["states"]["finalized"]["access"][0]["who"] = ["author"]  # the unit had no access


def _extra_rule(raw):
    raw["states"]["working_document"]["access"].append({"who": "author", "serve": "latest"})  # a rule that the current file does not have


def test_a_hash_that_names_no_current_mutant_is_stale_and_stops_the_run():
    claims = _claims(FIN)
    claims[WF]["deadbeefdeadbeef"] = {"desc": "x", "verdict": "equivalent", "reason": "r"}
    assert V.stale(claims) == [(WF, "deadbeefdeadbeef")]
    with pytest.raises(SystemExit, match=f"1 of the mutants.*{WF}:deadbeefdeadbeef"):
        V.require_current(claims)
    V.require_current(_claims(FIN))  # a list of current mutants is accepted


def test_the_survivor_commands_stop_before_any_job_on_a_stale_list(tmp_path):
    claims = {WF: {"0123456789abcdef": {"desc": "x", "verdict": "equivalent", "reason": "r"}}}
    (tmp_path / "v.json").write_text(json.dumps(claims))
    for cmd in ("list", "run", "merge"):
        with pytest.raises(SystemExit, match="not mutants of the current workflow files"):
            S.main([cmd, "--walks", str(tmp_path), "--verdicts", str(tmp_path / "v.json"), "--out", str(tmp_path / "o.json")])


def test_the_same_workflow_file_carries_every_verdict_unchanged_with_the_same_hash(tmp_path):
    d = _old_dir(tmp_path)
    old = _claims_in(d, FIN, WORK)
    new, report = V.remap(old, d)
    assert set(new[WF]) == set(old[WF]) and all(e["carried"] == "unchanged" and e["old_hash"] in old[WF] for e in new[WF].values())
    assert report["totals"] == {"unchanged": 2, "fresh": 0, "unmapped": 0, "ambiguous": 0, "verdicts": 2, "equivalent_claims": 2}


def test_guidance_text_alone_does_not_change_a_claim(tmp_path):
    def guidance(raw):
        for st in raw["states"].values():
            st["guidance"] = "an older text"
    d = _old_dir(tmp_path, guidance)
    new, report = V.remap(_claims_in(d, FIN, WORK), d)
    assert report["totals"]["unchanged"] == 2 and report["totals"]["fresh"] == 0


def test_a_changed_neighbour_rule_in_the_same_state_needs_a_fresh_judgment_and_another_state_does_not(tmp_path):
    d = _old_dir(tmp_path, _narrower)
    new, report = V.remap(_claims_in(d, FIN, WORK), d)
    by = {e["desc"].split(": ")[1].split(".")[0]: e for e in new[WF].values()}
    assert by["finalized"]["carried"] == "fresh judgment needed" and "finalized changed" in by["finalized"]["why"][0]
    assert by["working_document"]["carried"] == "unchanged"
    assert report["totals"]["fresh"] == 1 and report["fresh"][0]["workflow"] == WF


def test_a_change_outside_the_states_needs_a_fresh_judgment_for_every_verdict(tmp_path):
    d = _old_dir(tmp_path, lambda raw: raw.update(default_access="own"))
    new, report = V.remap(_claims_in(d, FIN, WORK), d)
    assert report["totals"]["fresh"] == 2 and all("outside its states" in " ".join(e["why"]) for e in new[WF].values())


def test_a_verdict_that_matches_no_current_mutant_is_listed_and_not_written(tmp_path):
    d = _old_dir(tmp_path, _extra_rule)
    old = _claims_in(d, FIN, "change_version: working_document.access[1]: serve")
    new, report = V.remap(old, d)
    gone = next(h for h, v in old[WF].items() if "working_document.access[1]" in v["desc"])
    assert len(new[WF]) == 1 and report["unmapped"][0]["old_hash"] == gone and report["totals"]["unmapped"] == 1


def test_a_description_that_matches_several_mutants_is_listed_and_not_written(tmp_path, monkeypatch):
    d = _old_dir(tmp_path)
    old = _claims_in(d, FIN)
    real = V.current_mutants(WF)
    h = next(iter(old[WF]))
    m = real[h]  # the mutant the claim is about
    monkeypatch.setattr(V, "current_mutants", lambda wf: {**real, "f" * 16: dict(m)})
    new, report = V.remap(old, d)
    assert not new[WF] and report["ambiguous"][0]["hashes"] == sorted([h, "f" * 16]) and report["totals"]["ambiguous"] == 1


def test_a_claim_of_equivalence_that_the_graph_check_denies_on_the_current_file_needs_a_fresh_judgment(tmp_path):
    d = _old_dir(tmp_path)
    h, m = next((h, m) for h, m in V.mutants_of_file(d / f"{WF}.yml").items() if V.full_desc(m).startswith("change_version: working_document.access[0]: serve")
                and "latest" in m["desc"] and "from" in m["desc"])
    old = {WF: {h: {"desc": V.full_desc(m), "verdict": "equivalent", "reason": "claimed"}}}
    new, report = V.remap(old, d)
    entry = new[WF][h]
    assert entry["carried"] == "fresh judgment needed" and "graph check on the current file says" in entry["why"][-1]
    # the same mutant claimed as a gap is not denied by the graph
    old[WF][h]["verdict"] = "gap"
    assert V.remap(old, d)[0][WF][h]["carried"] == "unchanged"


def test_the_old_files_must_be_the_ones_the_list_was_made_for(tmp_path):
    made_for = _old_dir(tmp_path, _narrower, name="made_for")
    list_for_them = _claims_in(made_for, FIN, WORK)
    V.require_old_files(list_for_them, made_for)  # the files of the list are accepted
    V.remap(list_for_them, made_for)
    current_files = _old_dir(tmp_path, name="current_files")  # another folder: the current files given by mistake
    with pytest.raises(V.OldFilesMismatch, match=rf"{WF}: \d+ of 2 mutants of the list are not mutants of .*current_files.*the workflow files the list was made for"):
        V.remap(list_for_them, current_files)
    first_bad = sorted(h for h in list_for_them[WF] if h not in V.mutants_of_file(current_files / f"{WF}.yml"))[0]
    with pytest.raises(V.OldFilesMismatch, match=first_bad):
        V.require_old_files(list_for_them, current_files)


def test_a_hash_of_the_old_files_with_another_description_is_refused(tmp_path):
    d = _old_dir(tmp_path)
    old = _claims_in(d, FIN)
    next(iter(old[WF].values()))["desc"] = "change_version: finalized.access[0]: serve something else"
    with pytest.raises(V.OldFilesMismatch, match="same description"):
        V.remap(old, d)


def test_a_missing_old_file_is_refused_by_name(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(V.OldFilesMismatch, match=f"{WF}: there is no file"):
        V.remap(_claims(FIN), empty)


def _remap_args(tmp_path, claims, old_dir, tag):
    (tmp_path / f"v_{tag}.json").write_text(json.dumps(claims))
    return ["remap", "--verdicts", str(tmp_path / f"v_{tag}.json"), "--old-workflows", str(old_dir), "--out", str(tmp_path / f"n_{tag}.json"), "--report", str(tmp_path / f"r_{tag}.json")]


def test_the_remap_command_writes_the_list_and_the_report_when_every_verdict_maps(tmp_path, capsys):
    d = _old_dir(tmp_path)
    old = _claims_in(d, FIN, WORK)
    with pytest.raises(SystemExit) as e:
        V.main(_remap_args(tmp_path, old, d, "a"))
    assert e.value.code == 0 and set(json.loads((tmp_path / "n_a.json").read_text())[WF]) == set(old[WF])
    report = json.loads((tmp_path / "r_a.json").read_text())
    assert report["totals"]["unchanged"] == 2 and report["written"] is True
    assert "2 verdicts (2 claimed equivalent): 2 carried unchanged" in capsys.readouterr().out


def test_the_remap_command_writes_no_list_when_a_verdict_is_unmapped_or_ambiguous(tmp_path, capsys, monkeypatch):
    d = _old_dir(tmp_path, _extra_rule)
    old = _claims_in(d, FIN, "change_version: working_document.access[1]: serve")
    with pytest.raises(SystemExit) as e:
        V.main(_remap_args(tmp_path, old, d, "b"))
    assert e.value.code == 1 and not (tmp_path / "n_b.json").exists()
    report = json.loads((tmp_path / "r_b.json").read_text())
    assert report["written"] is False and len(report["unmapped"]) == 1
    assert "not written:" in capsys.readouterr().out
    # several mutants for one description
    d2 = _old_dir(tmp_path)
    old2 = _claims_in(d2, FIN)
    real = V.current_mutants(WF)
    h = next(iter(old2[WF]))
    monkeypatch.setattr(V, "current_mutants", lambda wf: {**real, "f" * 16: dict(real[h])})
    with pytest.raises(SystemExit) as e:
        V.main(_remap_args(tmp_path, old2, d2, "c"))
    assert e.value.code == 1 and not (tmp_path / "n_c.json").exists() and json.loads((tmp_path / "r_c.json").read_text())["written"] is False


def test_the_remap_command_stops_on_the_wrong_old_files_and_writes_neither_the_list_nor_the_report(tmp_path):
    made_for = _old_dir(tmp_path, _narrower, name="made_for")
    wrong = _old_dir(tmp_path, name="wrong")
    with pytest.raises(SystemExit, match="the workflow files the list was made for"):
        V.main(_remap_args(tmp_path, _claims_in(made_for, FIN, WORK), wrong, "d"))
    assert not (tmp_path / "n_d.json").exists() and not (tmp_path / "r_d.json").exists()


def test_the_check_command_names_a_hash_that_is_not_a_current_mutant(tmp_path, capsys):
    claims = _claims(FIN)
    claims[WF]["bbbbbbbbbbbbbbbb"] = {"desc": "change_version: gone.access[0]: serve a -> b", "verdict": "equivalent", "reason": "r"}
    (tmp_path / "v.json").write_text(json.dumps(claims))
    with pytest.raises(SystemExit) as e:
        V.main(["check", "--verdicts", str(tmp_path / "v.json")])
    assert e.value.code == 1 and "bbbbbbbbbbbbbbbb is not a mutant of the current file" in capsys.readouterr().out


def test_the_mutants_of_a_workflow_are_made_once_for_a_list_of_many_hashes_and_again_when_the_file_changes(tmp_path, monkeypatch):
    real = mutate.generate_mutants
    calls = []
    monkeypatch.setattr(mutate, "generate_mutants", lambda path: calls.append(str(path)) or real(path))
    V.clear_cache()
    every = {WF: {h: {"desc": V.full_desc(m), "verdict": "equivalent", "reason": "r"} for h, m in V.current_mutants(WF).items()}}
    assert len(every[WF]) > 20 and len(calls) == 1
    assert V.stale(every) == [] and len(calls) == 1  # one run for the whole list, and none for the next call
    # the same path with other content is not served from the cache
    path = tmp_path / "w.yml"
    path.write_text((load_spec(WF).workflow_path).read_text())
    V.mutants_of_file(path)
    path.write_text(path.read_text().replace("by: author", "by: unit", 1))
    V.mutants_of_file(path)
    assert len(calls) == 3


def test_the_module_text_claims_only_what_the_comparison_covers():
    text = V.__doc__
    assert "The rules of the other states are not compared, except through that graph check" in text
    assert "the access rules and actions of the state the mutant changes" in text and "the set of states" in text
    assert "neighbouring" not in text and "neighbourhood" not in text
    assert "The rules of other states are not compared" in V.changed_context.__doc__


def test_a_list_that_asks_for_a_fresh_judgment_keeps_the_request_when_it_is_remapped_again_with_the_current_files(tmp_path):
    d = _old_dir(tmp_path, _narrower)
    first, _ = V.remap(_claims_in(d, FIN, WORK), d)
    fresh = [h for h, e in first[WF].items() if e["carried"] == "fresh judgment needed"]
    assert len(fresh) == 1 and len(first[WF]) == 2  # the finalized rule changed, the working one did not
    again, report = V.remap(first, _old_dir(tmp_path, name="current_files"))  # the current files given as the old folder: nothing differs now
    assert {h for h, e in again[WF].items() if e["carried"] == "fresh judgment needed"} == set(fresh)
    assert report["totals"]["fresh"] == 1 and report["totals"]["unchanged"] == 1
    assert again[WF][fresh[0]]["why"] == first[WF][fresh[0]]["why"]  # the reasons stay


def test_an_entry_with_an_independent_verdict_is_not_asked_again_and_keeps_it(tmp_path):
    d = _old_dir(tmp_path, _narrower)
    first, _ = V.remap(_claims_in(d, FIN, WORK), d)
    h = next(h for h, e in first[WF].items() if e["carried"] == "fresh judgment needed")
    first[WF][h]["independent"] = {"verdict": "equivalent"}
    again, report = V.remap(first, _old_dir(tmp_path, name="current_files"))
    assert again[WF][h]["carried"] == "unchanged" and again[WF][h]["independent"] == {"verdict": "equivalent"} and "why" not in again[WF][h]
    assert report["totals"]["fresh"] == 0


def test_new_reasons_are_added_to_the_ones_a_list_already_carries(tmp_path):
    d = _old_dir(tmp_path, lambda raw: raw.update(default_access="allow"), name="other_default")  # differs outside the states from the current file
    claims = _claims_in(d, FIN)
    h = next(iter(claims[WF]))
    claims[WF][h].update(carried="fresh judgment needed", why=["an earlier reason"])
    again, _ = V.remap(claims, d)
    why = next(iter(again[WF].values()))["why"]
    assert why[0] == "an earlier reason" and sum("outside its states" in w for w in why) == 1 and len(why) == len(set(why))
    assert next(iter(again[WF].values()))["carried"] == "fresh judgment needed"


def test_a_refused_remap_deletes_the_list_of_an_earlier_run(tmp_path):
    d = _old_dir(tmp_path, _extra_rule)
    old = _claims_in(d, FIN, "change_version: working_document.access[1]: serve")  # the second matches no current mutant
    args = _remap_args(tmp_path, old, d, "z")
    (tmp_path / "n_z.json").write_text('{"earlier": "list"}')
    with pytest.raises(SystemExit):
        V.main(args)
    assert not (tmp_path / "n_z.json").exists()
    wrong = _old_dir(tmp_path, name="wrong_files")
    made_for = _old_dir(tmp_path, _narrower, name="made_for_files")
    args = _remap_args(tmp_path, _claims_in(made_for, FIN), wrong, "y")
    (tmp_path / "n_y.json").write_text('{"earlier": "list"}')
    with pytest.raises(SystemExit, match="the workflow files the list was made for"):
        V.main(args)
    assert not (tmp_path / "n_y.json").exists()


def test_the_list_that_is_read_cannot_be_the_output_file(tmp_path):
    d = _old_dir(tmp_path)
    claims = _claims_in(d, FIN)
    (tmp_path / "same.json").write_text(json.dumps(claims))
    with pytest.raises(SystemExit, match="must not be the file given as --verdicts"):
        V.main(["remap", "--verdicts", str(tmp_path / "same.json"), "--old-workflows", str(d), "--out", str(tmp_path / "same.json")])
    assert json.loads((tmp_path / "same.json").read_text()) == claims


def test_a_carried_value_other_than_the_two_is_refused_by_the_remap_and_names_the_entry(tmp_path):
    d = _old_dir(tmp_path)
    for bad in ("Fresh judgment needed", "fresh judgment needed ", "stale"):
        claims = _claims_in(d, FIN, WORK)
        h = sorted(claims[WF])[0]
        claims[WF][h]["carried"] = bad
        with pytest.raises(V.BadList, match=rf"1 entries carry a value other than 'unchanged' or 'fresh judgment needed': {WF}:{h} \({bad!r}\)"):
            V.remap(claims, d)
    claims = _claims_in(d, FIN, WORK)
    for e in claims[WF].values():
        e["carried"] = "unchanged"
    new, _ = V.remap(claims, d)
    assert {e["carried"] for e in new[WF].values()} == {"unchanged"}


def test_the_remap_command_writes_nothing_for_an_unknown_carried_value(tmp_path):
    d = _old_dir(tmp_path)
    claims = _claims_in(d, FIN)
    next(iter(claims[WF].values()))["carried"] = "Fresh judgment needed"
    args = _remap_args(tmp_path, claims, d, "u")
    with pytest.raises(SystemExit, match="entries carry a value other than"):
        V.main(args)
    assert not (tmp_path / "n_u.json").exists()
