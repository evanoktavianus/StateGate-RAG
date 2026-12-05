"""The change study's comparison of measured rows with the stated effect: attribution by the unit definition, roles a rule cannot
tell apart, and rules on creation. Small histories made by hand; no walk is run."""

from __future__ import annotations

import pytest

from evalkit.change_study import compare, expand


def history(state="s", owner="a", doc_unit="U1", engine_unit="U1", assigned=None, people=None):
    return {"state": state, "attrs": {}, "version": 1, "at": {}, "pending": {}, "owner": owner, "invited": [],
            "assigned": assigned or {"analyst": ["an"]}, "doc_unit": doc_unit, "engine_unit": engine_unit,
            "author_moved": doc_unit != engine_unit,
            "people": people or {"a": {"unit": "U1"}, "an": {"unit": "U1"}, "l1": {"unit": "U1", "positions": ["leadership"]},
                                 "l2": {"unit": "U2", "positions": ["leadership"]}}}


def row(hid, person, what="guidance", before="none", after="X"):
    return {"history": hid, "attrs": "", "state": "s", "person": person, "what": what, "before": before, "after": after, "kind": "change"}


LEADERSHIP = {"state": "s", "persons": ["POS:leadership&UNIT:@doc"], "what": "guidance", "before": "none", "after": "X"}
ANALYST = {"state": "s", "persons": ["ASSIGNED:analyst"], "what": "guidance", "before": "none", "after": "X"}

# h1: nothing moved. h2: the engine has another unit for the document (its author moved) than the one at creation.
HISTORIES = {"h1": history(), "h2": history(engine_unit="U2")}


def test_a_difference_the_unit_definition_explains_is_attributed_but_the_change_is_not_equal():
    measured = [row("h1", "l1"), row("h2", "l2"), row("h1", "an"), row("h2", "an")]  # the engine reads leadership of its own unit
    c = compare({"rows": measured, "histories": HISTORIES}, [LEADERSHIP, ANALYST])
    assert not c["equal"]  # the pass needs equality; attribution only diagnoses
    a = c["unit_attribution"]
    assert (a["differences"], a["explained_by_unit_definition"], a["unexplained"], a["all_explained"]) == (2, 2, 0, True)


def test_a_fault_in_a_history_whose_author_moved_stays_unexplained():
    # The analyst loses the note only in the history whose author moved; that has nothing to do with units, so it must stay unexplained.
    measured = [row("h1", "l1"), row("h2", "l2"), row("h1", "an")]
    c = compare({"rows": measured, "histories": HISTORIES}, [LEADERSHIP, ANALYST])
    a = c["unit_attribution"]
    assert not c["equal"]
    assert not a["all_explained"]
    assert a["unexplained"] == 1 and a["unexplained_rows"] == [("h2", "an", "guidance", "none", "X")]


def test_missing_rows_alone_make_a_change_unequal():
    measured = [row("h1", "l1")]  # the analyst's expected rows never measured, nothing unexpected
    c = compare({"rows": measured, "histories": {"h1": history()}}, [LEADERSHIP, ANALYST])
    assert not c["equal"] and c["status"] == "unequal" and c["unexpected_n"] == 0 and c["missing_n"] == 1


def test_an_equal_change_has_nothing_to_attribute():
    measured = [row("h1", "l1"), row("h2", "l1"), row("h1", "an"), row("h2", "an")]
    c = compare({"rows": measured, "histories": HISTORIES}, [LEADERSHIP, ANALYST])
    assert c["equal"] and c["unit_attribution"]["differences"] == 0


def test_roles_that_name_the_same_people_everywhere_are_listed():
    rule = {"state": "s", "persons": ["AUTHOR"], "what": "guidance", "before": "none", "after": "X"}
    same = {"h1": history(owner="an")}  # the analyst is the author in every history
    c = compare({"rows": [row("h1", "an")], "histories": same}, [rule])
    assert any("AUTHOR ~ ASSIGNED:analyst" in u for u in c["undistinguished"])


def test_roles_that_differ_somewhere_are_not_listed():
    rule = {"state": "s", "persons": ["AUTHOR"], "what": "guidance", "before": "none", "after": "X"}
    apart = {"h1": history(owner="an"), "h2": history(owner="a")}  # in h2 the author is not the analyst
    c = compare({"rows": [row("h1", "an"), row("h2", "a")], "histories": apart}, [rule])
    assert not any("AUTHOR ~ ASSIGNED:analyst" in u for u in c["undistinguished"])


def test_a_rule_on_creation_with_conditions_is_refused():
    rule = {"state": "create", "if": ["entered:s"], "persons": ["l1"], "what": "create", "before": "refused:x", "after": "to:s|"}
    with pytest.raises(ValueError, match="cannot have `if`"):
        expand([rule], {"create:": {"state": "create", "attrs": {}}})
