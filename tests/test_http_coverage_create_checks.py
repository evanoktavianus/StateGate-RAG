"""The HTTP replay of the walk sets sends the creation requests a variant adds (`create` checks of the world file) over POST /documents, once per
walk in its first situation, and compares each with the oracle's creation rule and the host's rule, as the grid's creations are compared; a
creation the engine accepts wrongly over HTTP is a disagreement."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from evalkit import model as model_mod  # noqa: E402
from evalkit.coverage import spec as spec_mod  # noqa: E402
from evalkit.coverage import suite  # noqa: E402
from evalkit.http_coverage import HttpCoverageRun  # noqa: E402

TEAM, CARD7 = "policy_analysis_team_single", "card7_official_document"


def variant_run(workflow: str, label: str, walks: int = 2) -> HttpCoverageRun:
    s = next(s for s in suite.build_sets(workflow, {"variants"}) if s.label == label)
    checks = spec_mod.load(workflow).checks[s.variant]
    model = model_mod.from_machine(workflow, s.spec.machine())
    return HttpCoverageRun(workflow, s.spec, model, s.walks[:walks], label=s.label, variant=s.variant, checks=checks).run()


def test_the_creation_checks_of_a_variant_are_sent_over_http_once_per_walk_and_agree():
    run = variant_run(TEAM, "variant:author_apart")
    made = [r for r in run.records if r["channel"] == "create_check"]
    assert {r["target"] for r in made} == {"two_chairs", "chair_of_other_unit", "member_of_other_unit", "no_team"}
    assert len(made) == 4 * 2 and all(r["index"] == 0 for r in made)                       # every creation request, in the first situation of each walk
    by = {r["target"]: r for r in made}
    assert by["no_team"]["want"] and by["no_team"]["got"]                                    # the original accepts an empty team
    assert not by["two_chairs"]["want"] and not by["two_chairs"]["got"]                      # and refuses two chairs in a slot of one
    assert all(r["agree"] for r in made) and run.disagreements() == [] and run.unexpected == []
    assert all("dkey" in r and r["dkey"] in run.decisions for r in made)


def test_a_variant_with_actions_and_a_creation_check_runs_every_check():
    run = variant_run(CARD7, "variant:three_approvers")
    made = [r for r in run.records if r["channel"] == "create_check"]
    assert made and all(r["target"] == "two_signers" and not r["want"] and not r["got"] and r["agree"] for r in made)
    assert run.disagreements() == []


def test_a_creation_the_engine_accepts_wrongly_is_a_disagreement(monkeypatch):
    """Planted: the host drops every chair but the first before it decides, so the request that names two chairs is accepted over HTTP; the oracle
    (the original file) refuses it."""
    from docflow.interface_host import Host

    orig = Host.create

    def create(self, user, workspace, workflow, owner, invited, assign, attrs, text):
        if assign and len(assign.get("chair") or []) > 1:
            assign = {**assign, "chair": assign["chair"][:1]}
        return orig(self, user, workspace, workflow, owner, invited, assign, attrs, text)

    monkeypatch.setattr(Host, "create", create)
    run = variant_run(TEAM, "variant:author_apart")
    bad = [r for r in run.disagreements() if r["channel"] == "create_check"]
    assert bad and all(r["target"] == "two_chairs" and r["leak"] for r in bad)
