"""`evalkit.units_asked`: a search over a repository with one index per unit opens only the units of the documents the oracle lets the person find."""

import pytest

from docflow.document_service import retrieve
from evalkit import units_asked as ua
from evalkit.paths import WORKFLOWS


@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_the_search_opens_exactly_the_units_of_the_visible_documents(workflow):
    r = ua.check(workflow)
    assert r["searches"] == 2 * r["people"] > 0 and r["disagreements"] == 0, r["first"]


def test_the_repository_spreads_the_documents_over_three_units_and_holds_one_no_person_may_find():
    repo, unit_of, oracle, people = ua.repository("card1_policy_analysis_simple")
    assert set(unit_of.values()) == set(ua.UNITS) and set(repo.units()) == {*ua.UNITS, ua.NOBODY[0]}
    assert ua.NOBODY[1] not in oracle and ua.NOBODY[1] in {r.doc_id for r in repo.documents()}  # in the repository, never in a visible list


def test_a_search_that_opens_every_unit_is_found(monkeypatch):
    real = retrieve.PartitionedIndex._by_unit

    def every_unit(self, visible):
        return dict(sorted({**{u: {} for u in self.repository.units()}, **real(self, visible)}.items()))

    monkeypatch.setattr(retrieve.PartitionedIndex, "_by_unit", every_unit)
    r = ua.check("card1_policy_analysis_simple")
    assert r["disagreements"] > 0 and ua.NOBODY[0] in r["first"][0]["units_asked"]


def test_the_counting_wrapper_notes_each_unit_opened_and_passes_everything_else_through():
    class Repo:
        def index(self, unit):
            return f"index of {unit}"

        def units(self):
            return ["U0"]

    c = ua.Counting(Repo())
    assert c.index("U0") == "index of U0" and c.asked == ["U0"] and c.units() == ["U0"]
