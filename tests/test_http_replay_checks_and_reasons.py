"""The HTTP replay sends the requests a variant adds (the knowledge asset's `invited_member` checks) like every other action, and compares each
refused action's reason: the engine's against the oracle's, and the API's answer against the host's documented mapping (every refusal is a
word with no reason; `not_found` for a person who may not open the document, `forbidden` for one who may). Each comparison is shown to fail
on a fault planted for the test."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from docflow.interface_host import Host, NotFoundHere  # noqa: E402
from docflow.stores.state_history import Timeline  # noqa: E402
from docflow.stores.world import World  # noqa: E402
from docflow.support.model import Refused  # noqa: E402
from evalkit import model as model_mod  # noqa: E402
from evalkit.coverage import spec as spec_mod  # noqa: E402
from evalkit.coverage import suite  # noqa: E402
from evalkit.http_coverage import HttpCoverageRun  # noqa: E402
from evalkit.http_replay import HttpRun  # noqa: E402

KA = "knowledge_asset"


def invited_member_run(walks: int = 4) -> HttpCoverageRun:
    s = next(s for s in suite.build_sets(KA, {"variants"}) if s.label == "variant:invited_member")
    checks = spec_mod.load(KA).checks[s.variant]
    model = model_mod.from_machine(KA, s.spec.machine())
    return HttpCoverageRun(KA, s.spec, model, s.walks[:walks], label=s.label, variant=s.variant, checks=checks).run()


def test_the_invited_member_checks_are_sent_over_http_and_agree():
    run = invited_member_run()
    checks = [r for r in run.records if r["channel"] == "action_check"]
    assert checks, "no situation of these walks reached the state the checks name"
    assert {(r["person"], r["target"]) for r in checks} == {("km", "form_committee")}
    assert all(r["agree"] and not r["want"] and not r["got"] for r in checks)  # naming an invited person to the committee is refused, by both
    assert all(r["reason_engine"] == r["reason_oracle"] for r in checks)
    assert run.disagreements() == [] and run.reason_disagreements() == []


def test_a_check_the_api_accepts_wrongly_is_a_disagreement(monkeypatch):
    """Planted: the engine forms a committee that names an invited person (the invited member is dropped from it, so the action goes through)."""
    real = World.act

    def act(self, doc_id, user, action, **kw):
        inp = kw.get("input") or {}
        if action == "form_committee" and "c4" in (inp.get("committee") or []):
            kw["input"] = {**inp, "committee": [p for p in inp["committee"] if p != "c4"] + ["c3"]}
        return real(self, doc_id, user, action, **kw)

    monkeypatch.setattr(World, "act", act)
    run = invited_member_run()
    bad = [r for r in run.disagreements() if r["channel"] == "action_check"]
    assert bad and all(r["leak"] for r in bad)


def test_the_refusal_reasons_agree_on_the_grid():
    run = HttpRun("card1_policy_analysis_simple").run(4)
    refused = [r for r in run.records if r["channel"] == "action" and not r["want"]]
    assert refused and all(r["reason_oracle"] for r in refused)
    assert run.reason_disagreements() == []
    assert {r["reason_system"] for r in refused} <= {403, 404}


def test_an_api_answer_that_is_not_the_documented_one_is_found(monkeypatch):
    """Planted: every refused action is answered `not_found`, also to a person who may open the document (the mapping says `forbidden`). Allowed
    against refused is still right, so only the new comparison sees it."""

    def refuse(self, user, doc_id):
        raise NotFoundHere()

    monkeypatch.setattr(Host, "_refuse_action", refuse)
    run = HttpRun("card1_policy_analysis_simple").run(4)
    found = run.reason_disagreements()
    assert found and all(not r["api_agree"] and r["reason_agree"] for r in found)
    assert all(r["agree"] for r in run.records if r["channel"] == "action")


def test_an_engine_reason_that_is_not_the_oracles_is_found(monkeypatch):
    """Planted: the engine gives `not_accepted` where its rule says `not_permitted`. Allowed against refused is still right, and the API answer is
    the same word as before, so only the reason comparison sees it."""
    real = Timeline.act

    def act(self, action, ctx=None):
        try:
            return real(self, action, ctx)
        except Refused as e:
            if e.reason == "not_permitted":
                raise Refused("not_accepted", why="planted") from None
            raise

    monkeypatch.setattr(Timeline, "act", act)
    run = HttpRun("card1_policy_analysis_simple").run(4)
    found = run.reason_disagreements()
    assert found and all(not r["reason_agree"] and r["api_agree"] for r in found)
    assert {(r["reason_oracle"], r["reason_engine"]) for r in found} == {("not_permitted", "not_accepted")}
    assert all(r["agree"] for r in run.records if r["channel"] == "action")
