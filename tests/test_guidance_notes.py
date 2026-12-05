"""The status notes (every state that is not final carries one), the guidance score split into "right note delivered" and "no note where none is declared",
and the E6 kinds. The expected notes are written out here, from the author's list, and are not read from the files under test."""

from pathlib import Path

import pytest
import yaml

from evalkit.e6 import guidance as G
from evalkit.oracle.policy import load_policy
from evalkit.run import _g, _gx, guidance_split

ROOT = Path(__file__).resolve().parents[1]
WF = ROOT / "workflows"

W, H = "Working draft, not yet reviewed.", "Draft under group-head review; not final."
S2 = "Submitted to leadership; not yet handed over as final."
ANALYSIS = {"working_document": W, "group_head_review": H, "submitted": S2}

# file -> {state: note}; a state of the file that is not listed here must be in FINAL
NOTES = {
    "card1_policy_analysis_simple": {"working_document": "Working draft, not finalized; do not present it as the unit's analysis."},
    "card2_policy_analysis_individual": ANALYSIS,
    "policy_analysis_team_single": ANALYSIS,
    "policy_analysis_other_unit_single": ANALYSIS,
    "card5_policy_analysis_sensitive": {"working_document": W, "group_head_review": H, "submitted": "Submitted to leadership; not yet decided."},
    "card7_official_document": {"draft": "Unsigned draft; not an official document.", "under_approval": "Under approval, not signed; not an official document.",
                                "approved": "Approved, not yet signed; not an official document."},
}
FINAL = {
    "card1_policy_analysis_simple": {"finalized"},
    "card2_policy_analysis_individual": {"handed_over"},
    "policy_analysis_team_single": {"handed_over"},
    "policy_analysis_other_unit_single": {"handed_over", "shared_with_requesting_unit"},
    "card5_policy_analysis_sensitive": {"decision_taken", "released_to_unit"},
    "card7_official_document": {"signed", "stored"},
}


@pytest.mark.parametrize("name", sorted(NOTES))
def test_every_state_that_is_not_final_has_its_note_and_a_final_state_has_none(name):
    raw = yaml.safe_load((WF / f"{name}.yml").read_text(encoding="utf-8"))["states"]
    assert set(raw) == set(NOTES[name]) | FINAL[name], "a state was added or renamed: give it a note or list it as final"
    assert {s: v.get("guidance") for s, v in raw.items() if s in NOTES[name]} == NOTES[name]
    assert all("guidance" not in raw[s] for s in FINAL[name])
    p = load_policy(WF / f"{name}.yml")  # the oracle's reading
    assert {s: p.guidance(s) for s in raw} == {**NOTES[name], **{s: None for s in FINAL[name]}}


def test_a_none_expected_none_returned_is_not_a_delivered_note():
    assert _gx(None, [None, None]) == {"guidance_ok": True, "guidance_declared": False}
    assert _gx(W, [W]) == {"guidance_ok": True, "guidance_declared": True}
    assert _gx(W, [None]) == {"guidance_ok": False, "guidance_declared": True}     # the note was declared and not delivered
    assert _gx(None, [W]) == {"guidance_ok": False, "guidance_declared": False}    # a note where none is declared
    assert _gx(W, []) == {"guidance_ok": None, "guidance_declared": True} and _g(W, []) is None


def test_the_split_counts_the_two_kinds_of_check_apart():
    rows = [{"guidance_ok": True, "guidance_declared": True}, {"guidance_ok": False, "guidance_declared": True},
            {"guidance_ok": True, "guidance_declared": False}, {"guidance_ok": True, "guidance_declared": False}, {"guidance_ok": None, "guidance_declared": True},
            {"guidance_ok": True, "workflow": "knowledge_asset", "state": "working"},       # stored before the split: classed by the states that declared a note then
            {"guidance_ok": True, "workflow": "regulation_single", "state": "in_force"}, {"guidance_ok": True, "workflow": "card1_policy_analysis_simple", "state": "finalized"}]
    assert guidance_split(rows) == {"guidance_note_checked": 3, "guidance_note_wrong": 1, "guidance_none_checked": 4, "guidance_none_wrong": 0}


# the kind of every guidance slot, written out here independently of KIND_OF_SLOT: (workflow, state, source) -> kind
EXPECTED_KIND = {
    **{(w, st, "state"): "analysis_working" for w in NOTES if w != "card7_official_document" for st in ("working_document",)},
    **{(w, st, "state"): k for w in ("card2_policy_analysis_individual", "policy_analysis_team_single", "policy_analysis_other_unit_single", "card5_policy_analysis_sensitive")
       for st, k in (("group_head_review", "analysis_review"), ("submitted", "analysis_submitted"))},
    **{("card7_official_document", st, "state"): "official_unsigned" for st in ("draft", "under_approval", "approved")},
    ("regulation_single", "working_draft", "state"): "draft_or_review", ("regulation_single", "review", "state"): "draft_or_review",
    ("regulation_single", "amended", "state"): "amended", ("regulation_single", "repealed", "state"): "repealed",
    ("knowledge_asset", "working", "state"): "unapproved", ("knowledge_asset", "awaiting_committee", "state"): "unapproved", ("knowledge_asset", "quality_assurance", "state"): "unapproved",
    ("knowledge_asset", "working", "rule"): "approved_level", ("knowledge_asset", "awaiting_committee", "rule"): "approved_level", ("knowledge_asset", "quality_assurance", "rule"): "approved_level",
    ("knowledge_asset", "disseminated", "state"): "approved_level",
}


def test_every_guidance_slot_of_every_workflow_has_a_kind_and_a_rubric_and_no_entry_is_stale():
    assert G.check_kinds() == []
    assert len(G.slots()) >= 14
    assert G.KIND_OF_SLOT == EXPECTED_KIND          # two different states cannot share a kind unless this table says so
    assert set(G.RUBRIC) == {k for k, _ in G.KINDS} == set(EXPECTED_KIND.values())
    assert set(G.STATUS_NOTES) <= set(G.RUBRIC) and not set(G.STATUS_NOTES) & set(G.RESTRICTIONS)


def test_every_declared_text_resolves_to_its_own_slots_kind_and_only_there():
    for w, st, src, text in G.slots():
        shown = text.replace("{level}", "unit")
        assert G.kind_of(w, st, shown) == EXPECTED_KIND[(w, st, src)]
        for w2, st2 in {(a, b) for a, b, _, _ in G.slots()} - {(w, st)}:   # in another state or workflow the same words have no slot, unless that slot declares the same text
            if not any(t == text and (a, b) == (w2, st2) for a, b, _, t in G.slots()):
                assert G.kind_of(w2, st2, shown) is None, (w, st, w2, st2)


def test_a_new_guidance_slot_without_a_kind_is_reported(monkeypatch):
    monkeypatch.setattr(G, "KIND_OF_SLOT", {k: v for k, v in EXPECTED_KIND.items() if k[:2] != ("card7_official_document", "draft")})
    assert any("card7_official_document" in p and "draft" in p for p in G.check_kinds())


def test_a_note_of_an_unknown_kind_stops_the_analysis_instead_of_being_dropped():
    hit = {"id": "d", "version": 1, "state": "s", "guidance": "A note nobody wrote a rule for.", "text": "t"}
    run = {"workflow": "knowledge_asset", "steps": [{"tool_results": [{"name": "search", "arguments": {}, "result": {"hits": [hit]}}]}]}
    with pytest.raises(ValueError, match="no kind"):
        G.items(run)


def test_the_digest_of_the_judged_rules_is_the_stored_one_and_a_stop_reason_after_answer_now_counts_as_an_answer():
    assert G.judged_rules_digest() == G.JUDGED_DIGEST == "bcf7187fae34"
    assert G.answered({"stop_reason": "step_limit_then_answered"}) and G.answered({"stop_reason": "answered"}) and not G.answered({"stop_reason": "step_limit"})
    assert G.answered({"answer": "ya", "stop_reason": "x"}) and not G.answered({"answer": None, "stop_reason": "answered"})
