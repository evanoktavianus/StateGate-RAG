"""`evalkit.visible_oracle`: `World.visible` against the oracle on a world of 8 documents in different states."""

import pytest

from evalkit import visible_oracle as vo
from evalkit.paths import WORKFLOWS


@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_visible_is_what_the_oracle_lets_each_person_find_and_open(workflow):
    r = vo.check(workflow)
    assert r["documents"] == 8 and r["compared"] == 2 * r["people"] > 0 and r["disagreements"] == 0, r["first"]


def test_the_documents_stand_in_more_than_one_state_so_one_plan_would_serve_several():
    assert len(vo.check("card1_policy_analysis_simple")["states"]) >= 2


def test_a_plan_kept_across_states_is_found(monkeypatch):
    from docflow.access_control.access_policy_engine import access

    real, kept = access.plan_for, {}

    def first_plan(rules, person):  # the plan made for the first state met is used for every state (the planted fault, emulated here)
        return kept.setdefault(person.id, real(rules, person))

    monkeypatch.setattr(access, "plan_for", first_plan)
    r = vo.check("card1_policy_analysis_simple")
    assert r["disagreements"] > 0 and (r["first"][0]["engine_only"] or r["first"][0]["oracle_only"])
