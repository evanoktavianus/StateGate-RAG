"""Creation requests a coverage variant adds (`checks` with `create`): read from the world file, asked once where each walk creates the document,
compared with the oracle; and the new variants of the world files: the original agrees, the mutants they are for differ."""

import pytest

from evalkit import mutate_more as X
from evalkit.coverage import spec as spec_mod
from evalkit.coverage.suite import build_sets, make_run
from evalkit.mutate import load_mutant

NEW = {"card2_policy_analysis_individual": "added_checks", "card5_policy_analysis_sensitive": "added_checks", "card7_official_document": "three_approvers",
       "knowledge_asset": "km_reader", "policy_analysis_other_unit_single": "added_checks", "policy_analysis_team_single": "author_apart",
       "regulation_single": "added_checks"}


def _set(wf, label):
    return next(s for s in build_sets(wf, {"variants"}) if s.label == label)


def _create_records(wf, label, machine=None, walks=1):
    s = _set(wf, label)
    r = make_run(wf, s, s.walks[:walks], everyone=True, **({"machine": machine} if machine else {})).run()
    return r, [x for x in r.records if x["channel"] == "create_check"]


def test_the_new_variants_are_read_and_every_check_is_an_action_or_a_creation():
    for wf, v in NEW.items():
        cov = spec_mod.load(wf)
        assert v in cov.variants and cov.checks.get(v), wf
        for c in cov.checks[v]:
            assert ("action" in c) != ("create" in c)


def test_a_creation_check_is_asked_once_per_walk_and_the_original_agrees():
    r, recs = _create_records("card2_policy_analysis_individual", "variant:added_checks", walks=2)
    assert sorted({x["target"] for x in recs}) == ["analyst_of_other_unit", "two_analysts"]
    assert len(recs) == 2 * 2 and all(x["index"] == 0 for x in recs)  # two checks, two walks, at the creation only
    assert all(x["agree"] and x["want"] is False and x["got"] is False for x in recs)
    assert not r.step_findings and not [x for x in r.records if not x["agree"]]


def test_a_creation_the_original_accepts_is_accepted():
    r, recs = _create_records("policy_analysis_team_single", "variant:author_apart")
    no_team = [x for x in recs if x["target"] == "no_team"]
    assert no_team and all(x["want"] and x["got"] and x["agree"] for x in no_team)


@pytest.mark.parametrize("wf,label,h,target", [
    ("card2_policy_analysis_individual", "variant:added_checks", "3cb58f70de522a44", "two_analysts"),       # max 1 removed
    ("card2_policy_analysis_individual", "variant:added_checks", "c242d40911905b5b", "analyst_of_other_unit"),  # from unit -> anyone
    ("policy_analysis_team_single", "variant:author_apart", "67b6aa9240055768", "no_team"),                 # min 0 removed: the mutant refuses
    ("regulation_single", "variant:added_checks", "d3b0cf86014ebf7d", "nobody_invited"),
])
def test_a_creation_check_differs_on_the_mutant_it_is_for(wf, label, h, target):
    machine = load_mutant(X.texts_of([wf])[wf][h])
    _, recs = _create_records(wf, label, machine=machine)
    hit = [x for x in recs if x["target"] == target]
    assert hit and all(not x["agree"] for x in hit)


def test_a_check_must_name_an_action_or_a_creation(monkeypatch, tmp_path):
    import yaml
    from evalkit import worlds

    raw = yaml.safe_load((worlds.WORLDS / "regulation_single.yml").read_text())
    raw["scenario"] = str(worlds.ROOT / raw["scenario"])
    raw["coverage"]["variants"]["added_checks"]["checks"].append({"by": "lead"})
    (tmp_path / "regulation_single.yml").write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(spec_mod, "WORLDS", tmp_path)
    monkeypatch.setattr(worlds, "WORLDS", tmp_path)
    with pytest.raises(AssertionError):
        spec_mod.load("regulation_single")


def test_the_new_variants_are_left_out_of_the_blind_sample():
    for wf, v in NEW.items():
        assert v in spec_mod.load(wf).not_in_blind_sample, wf
    assert not spec_mod.load("card1_policy_analysis_simple").not_in_blind_sample
