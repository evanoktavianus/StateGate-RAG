"""The change study compares an edited workflow file as the engine releases it. A history whose release the engine refuses (parts of an
action the edit changes are half collected) is released at the latest point the engine allows and its parts are given again under the
edited version: compared when the engine writes the same entries, counted as not reachable otherwise, never dropped silently.

The edit is the committee's approval of a knowledge asset from `pass: all` (three members) to `pass: 2`: with one part recorded, the
part is given again the same way (still pending); with two, the second part given again completes the approval, so that history is not
reachable after a release. Standard walks only (about a minute)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalkit.change_study import compare, study

ROOT = Path(__file__).resolve().parents[1]
CS = ROOT / "eval" / "results" / "change_study"
OLD = 'requires: { type: approval, pass: all, choices: [level] }'


def _before(workflow: str) -> Path:
    """The "before" file of the change study: the fixture kept for the workflow if any, else the repository's file."""
    kept = CS / "fixtures" / f"base_{workflow}.yml"
    return kept if kept.exists() else ROOT / "workflows" / f"{workflow}.yml"


def _edited(tmp_path) -> Path:
    text = _before("knowledge_asset").read_text(encoding="utf-8")
    assert text.count(OLD) == 1, "the committee's approval rule is not where the test expects it"
    edited = tmp_path / "knowledge_asset.yml"
    edited.write_text(text.replace(OLD, OLD.replace("pass: all", "pass: 2")), encoding="utf-8")
    return edited


def test_parts_given_again_are_compared_or_counted_not_reachable(tmp_path):
    out = study("knowledge_asset", _before("knowledge_asset"), _edited(tmp_path))
    hc = out["histories_compared"]
    assert hc["after_replay"] > 0 and hc["not_reachable"] > 0
    assert sum(hc.values()) == out["distinct_histories"] - sum(out["states_missing_in_edited"].values())
    refused = {hid: h for hid, h in out["histories"].items() if h.get("release_refused")}
    assert refused and all(h["compared_as"] in ("after_replay", "not_reachable") for h in refused.values())
    for h in refused.values():  # one part recorded: given again the same way; two: the second one now completes the approval
        parts = sum(1 for v in h["pending"].values() for _ in v)
        if h["compared_as"] == "not_reachable":
            assert parts == 2 and h["replay"]["part"] == 2 and h["replay"]["answer"].startswith("to:disseminated")
        else:
            assert parts == 1
    # an approval by another member, with one part recorded, now completes it: measured on the replayed histories
    replayed = {hid for hid, h in out["histories"].items() if h.get("compared_as") == "after_replay"}
    assert any(r["history"] in replayed and r["what"] == "action:approve" and r["after"].startswith("to:disseminated") for r in out["rows"])


def _hist(how, replay=None):
    h = {"state": "s", "attrs": {}, "owner": "a", "invited": [], "assigned": {}, "people": {"a": {}}, "compared_as": how}
    return dict(h, replay=replay) if replay else h


APPROVE = {"state": "s", "persons": ["AUTHOR"], "what": "action:approve", "before": "refused:already_given", "after": "to:done|"}


def test_a_not_reachable_history_is_checked_by_the_answer_of_its_part_given_again():
    ok = {"outcome": "not_reachable", "part": 1, "by": "a", "action": "approve", "answer": "to:done|"}
    c = compare({"rows": [], "histories": {"h1": _hist("not_reachable", ok)}}, [APPROVE])
    assert c["equal"] and c["replay_checked"] == 1 and c["not_reachable_n"] == 1 and c["missing_n"] == 0


def test_a_part_given_again_with_another_answer_makes_the_change_unequal():
    other = {"outcome": "not_reachable", "part": 1, "by": "a", "action": "approve", "answer": "to:signed|"}
    c = compare({"rows": [], "histories": {"h1": _hist("not_reachable", other)}}, [APPROVE])
    # the answer is not the expected one, and so the expected row is left neither checked nor declared
    assert not c["equal"] and c["replay_mismatches_n"] == 2 and c["replay_mismatches"][0][-1] == "not the expected answer"


def test_a_not_reachable_history_no_rule_expects_is_unexpected():
    rp = {"outcome": "not_reachable", "part": 1, "by": "a", "action": "approve", "answer": "to:done|"}
    c = compare({"rows": [], "histories": {"h1": _hist("not_reachable", rp)}}, [])
    assert not c["equal"] and c["replay_mismatches"][0][-1] == "no expected row"


def test_expected_rows_in_a_not_observable_history_make_the_change_unequal():
    rule = {"state": "s", "persons": ["AUTHOR"], "what": "guidance", "before": "none", "after": "X"}
    c = compare({"rows": [], "histories": {"h2": _hist("not_observable")}}, [rule])
    assert c["not_observable_n"] == 1 and not c["equal"]
    assert compare({"rows": [], "histories": {}}, [rule])["status"] == "not_tested"  # nothing at all: not tested, never equal


@pytest.mark.parametrize("tag, workflow, rule, wrong", [("C9", "card7_official_document", 1, "to:signed|"),
                                                        ("C14", "knowledge_asset", 1, "to:working|")])
def test_a_wrong_answer_expected_only_where_the_release_is_refused_is_found(tag, workflow, rule, wrong):
    """The stated effects of C9 and C14 that only histories not reachable after a release show: a wrong expected answer is found."""
    rules = json.loads((CS / "expected" / f"{tag}.json").read_text(encoding="utf-8"))
    out = study(workflow, _before(workflow), CS / "edits" / f"{tag}.yml")
    assert compare(out, rules)["equal"]
    rules[rule]["after"] = wrong
    c = compare(out, rules)
    assert not c["equal"] and c["replay_mismatches_n"] > 0


def test_a_walk_that_cannot_be_replayed_fails_the_study(monkeypatch):
    from evalkit.coverage import walks as cov_walks

    real = cov_walks.replay

    def broken(spec, model, attrs, steps, path_id=None, *rest, **kw):
        if path_id is None:  # the package's own use while it makes the walks
            yield from real(spec, model, attrs, steps, *rest, **kw)
            return
        raise RuntimeError("cannot replay")  # the study's replay of a walk
    monkeypatch.setattr(cov_walks, "replay", broken)
    path = _before("card2_policy_analysis_individual")
    with pytest.raises(RuntimeError, match="could not be replayed"):
        study("card2_policy_analysis_individual", path, path, "coverage")


@pytest.fixture(scope="module")
def c14():
    out = study("knowledge_asset", _before("knowledge_asset"), CS / "edits" / "C14.yml")
    return out, json.loads((CS / "expected" / "C14.json").read_text(encoding="utf-8"))


def test_every_expected_row_of_a_not_reachable_history_is_checked_or_declared(c14):
    out, rules = c14
    c = compare(out, rules)
    nr = c["histories_compared"].get("not_reachable", 0)
    assert c["equal"] and c["rows_checked_by_replay"] == nr and c["rows_declared_unreachable"] == nr  # two members: one row each
    undeclared = [dict(r) for r in rules]
    for r in undeclared:
        r.pop("unreachable_after_release", None)
        r.pop("unreachable_reason", None)
    assert not compare(out, undeclared)["equal"]  # the first member's row, neither checked nor declared


def test_a_wrong_expected_answer_for_the_member_who_does_not_give_again_is_found(c14):
    """A rule for the first member (c1) alone, undeclared, expects to:working|; the rule for the others stays as declared."""
    out, rules = c14
    wrong = [rules[0], dict(rules[1], persons=["c2", "c3"]),
             {k: v for k, v in dict(rules[1], persons=["c1"], after="to:working|").items() if not k.startswith("unreachable")}]
    c = compare(out, wrong)
    assert not c["equal"] and any(m[1] == "c1" for m in c["replay_mismatches"])


def test_a_part_given_again_that_writes_other_entries_is_not_reachable(tmp_path):
    """The official document's approval made a signature: a part given again now also writes its evidence, so the history it gives is
    not the one recorded, though the document stays under approval. Such a history is not reachable, never compared as if it were."""
    text = _before("card7_official_document").read_text(encoding="utf-8")
    old = "requires: { type: approval, pass: all }"
    assert text.count(old) == 1
    edited = tmp_path / "card7_official_document.yml"
    edited.write_text(text.replace(old, "requires: { type: signature, pass: all }"), encoding="utf-8")
    out = study("card7_official_document", _before("card7_official_document"), edited)
    one = [h for h in out["histories"].values() if h.get("release_refused") and len(h["pending"].get("approve", [])) == 1]
    assert one and all(h["compared_as"] == "not_reachable" and h["replay"]["answer"].startswith("to:under_approval|evd:approve=")
                       for h in one)


def test_a_declaration_needs_its_reason(c14):
    out, rules = c14
    with pytest.raises(ValueError, match="unreachable_reason"):
        compare(out, [rules[0], {k: v for k, v in rules[1].items() if k != "unreachable_reason"}])


def test_a_part_with_no_valid_request_is_reported(tmp_path, monkeypatch):
    import evalkit.change_study as cs

    def no_input(*a, **k):
        raise ValueError("no request")
    monkeypatch.setattr(cs, "input_for", no_input)
    out = study("knowledge_asset", _before("knowledge_asset"), _edited(tmp_path))
    refused = [h for h in out["histories"].values() if h.get("release_refused")]
    assert refused and all(h["compared_as"] == "not_reachable" and h["replay"]["answer"] == "no_input:ValueError" for h in refused)


def test_the_reviewer_slot_of_c2_is_checked_by_its_table(monkeypatch):
    """C2's new slot (in working_document, a state its table does not check for answers) is compared and, if left out, flagged."""
    from dataclasses import replace
    import evalkit.change_study as cs

    real = cs.load_spec
    monkeypatch.setattr(cs, "load_spec", lambda name: replace(real(name), workflow_file=CS / "edits" / "C2.yml"))  # the edited file, read in place
    table = json.loads((CS / "expected" / "C2_table.json").read_text(encoding="utf-8"))
    res = cs.table_check("card2_policy_analysis_individual", table)
    assert res["equal"] and res["compared"].get("slot", 0) > 0
    table["slots"] = [s for s in table["slots"] if s["slot"] != "reviewer"]
    assert any("slot reviewer in the file, not in the table" in f for f in cs.table_check("card2_policy_analysis_individual", table)["flags"])
    table["slots"].append({"state": "working_document", "action": "submit_for_review", "slot": "reviewer", "from": ["UNIT:@doc"], "min": 1, "max": 1, "odd": False})
    assert not cs.table_check("card2_policy_analysis_individual", table)["equal"]  # the slot without its `except`: a mismatch


def test_every_before_file_is_kept_with_the_world_it_was_written_for():
    for base in sorted((CS / "fixtures").glob("base_*.yml")):
        name = base.stem[len("base_"):]
        assert (CS / "fixtures" / f"world_{name}.yml").is_file() and (CS / "fixtures" / f"scenario_{name}.yml").is_file(), name


def test_a_before_file_without_its_world_stops_the_study(tmp_path):
    for name in ("card7_official_document", "knowledge_asset"):
        alone = tmp_path / f"base_{name}.yml"
        alone.write_text((CS / "fixtures" / f"base_{name}.yml").read_text(encoding="utf-8"), encoding="utf-8")
        with pytest.raises(ValueError, match="no frozen world"):
            study(name, alone, alone)


def test_a_frozen_world_that_does_not_fit_its_before_file_stops_the_study(tmp_path):
    """The study of the official document replayed in the knowledge asset's frozen world is refused by the engine, not compared."""
    for f in (CS / "fixtures").glob("*knowledge_asset.yml"):
        (tmp_path / f.name.replace("knowledge_asset", "card7_official_document")).write_text(f.read_text(encoding="utf-8").replace("knowledge_asset", "card7_official_document"), encoding="utf-8")
    base = tmp_path / "base_card7_official_document.yml"
    base.write_text((CS / "fixtures" / "base_card7_official_document.yml").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(Exception):
        study("card7_official_document", base, base)
