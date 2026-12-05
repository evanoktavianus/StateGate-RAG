"""Every transition and every access rule of every workflow file is reached by the walks the request grid runs (`evalkit.rule_reach`, read by the oracle
alone), so the grid tests each of them; and every alternative of every rule's `who` list covers someone on the grid's walks or on the coverage walks."""

import pytest

from evalkit import paths as P
from evalkit import rule_reach as R

# the alternatives the grid's own world never meets: nobody is invited to its knowledge asset; the coverage set `invited_one` invites someone
ONLY_ON_THE_COVERAGE_WALKS = {"knowledge_asset": {"invited"}}


@pytest.mark.parametrize("workflow", P.WORKFLOWS)
def test_the_grid_walks_take_every_transition_and_reach_every_rule(workflow):
    r = R.reach(workflow)
    assert r["transitions_not_reached"] == [] and r["rules_not_reached"] == []
    assert {x["who"].strip('"') for x in r["terms_not_reached"]} <= ONLY_ON_THE_COVERAGE_WALKS.get(workflow, set())


@pytest.mark.parametrize("workflow", sorted(ONLY_ON_THE_COVERAGE_WALKS))
def test_the_coverage_walks_reach_every_alternative_the_grid_walks_leave(workflow):
    r = R.reach(workflow, coverage=True)
    assert r["terms_not_reached"] == [] and r["rules_not_reached"] == []


def test_the_new_rules_are_among_those_reached():
    """The path without a group, the committee formed in its own step and its majority, the recipient as a post, the requesting unit's leadership."""
    edges = {w: {(e.state, e.action) for e in P.generate(w).model.edges} for w in ("card2_policy_analysis_individual", "knowledge_asset")}
    assert ("working_document", "submit_without_group") in edges["card2_policy_analysis_individual"]
    assert {("awaiting_committee", "form_committee"), ("quality_assurance", "request_changes")} <= edges["knowledge_asset"]
    card7 = R.reach("card7_official_document")
    assert card7["terms_not_reached"] == [] and any("recipient_post" in x for x in _who_texts("card7_official_document"))


def _who_texts(workflow):
    from evalkit.oracle.policy import load_policy
    import json

    p = load_policy(P.generate(workflow).spec.workflow_path)
    return [json.dumps(r.get("who")) for s in p.states for r in p.access_rules(s)]


def test_a_pair_walk_is_carried_through_a_state_with_one_way_out():
    """The knowledge asset: upload, then submit, leads to the state where the committee is still to be formed; the walk is carried on through
    form_committee, so the committee reviews a second version even in the path set without the upload rule (the one the corpus placement reads)."""
    ps = P.generate("knowledge_asset", upload_rule=False)
    cells = {(sit.state, sit.version) for p in ps.paths for sit, _ in P.situations(ps, p)}
    assert ("quality_assurance", 2) in cells and ("awaiting_committee", 2) in cells
    assert any("carried on to awaiting_committee --form_committee--> quality_assurance" in p.why for p in ps.paths)
