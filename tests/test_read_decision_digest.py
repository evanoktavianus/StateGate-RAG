"""A read decision (open, search, guidance), an action without a signature and a refused signature work out no digest: only a signature the checks let through reads it, and working it out hashes the version's
whole text. A signature step still reads the digest of the current version."""

import pytest

from docflow.stores.world import World


def test_a_read_decision_works_out_no_digest_and_a_signature_step_does(monkeypatch):
    pytest.importorskip("fastapi")
    from api_kit import Stack

    s = Stack("card7_official_document")
    doc = s.create()
    calls = []
    real = World.digest
    monkeypatch.setattr(World, "digest", lambda self, d, v: calls.append((d, v)) or real(self, d, v))
    for person in sorted(s.world.users):
        s.world.visible(person)
        s.world.visible(person, for_search=False)
        s.world.readable_version(doc, person)
        s.world.readable_version(doc, person, for_search=True)
        s.world.guidance(doc, person)
    assert calls == []
    bad = {"signature": {"ref": "r", "digest": "not the digest"}}
    with pytest.raises(Exception):
        s.world.act(doc, "signer", "sign", input=bad)  # a signature in a state that does not take it
    assert calls == []
    s.world.act(doc, "drafter", "submit")  # an action without a signature requirement
    with pytest.raises(Exception):
        s.world.act(doc, "drafter", "submit")  # and a refused one
    assert calls == []
    for approver in ("ap1", "ap2"):
        s.world.act(doc, approver, "approve")
    assert calls == []  # an approval counts people and reads no digest
    with pytest.raises(Exception):
        s.world.act(doc, "ap1", "sign", input=bad)  # a signature by a person who may not sign
    assert calls == []
    with pytest.raises(Exception):
        s.world.act(doc, "signer", "sign", input={"signature": {"ref": "r", "digest": "not the digest"}})
    assert calls  # the signature step reads the digest of the version it acts on


def test_the_impact_report_of_a_release_works_out_no_digest(monkeypatch):
    """The impact report decides every person's reading and actions on every live document, and reads no requirement: it works out no digest."""
    pytest.importorskip("fastapi")
    from api_kit import Stack
    from docflow.access_control.access_policy_engine.machine import Machine
    from docflow.stores.workflow_releases import impact

    s = Stack("card7_official_document")
    for _ in range(3):
        s.create()
    from pathlib import Path

    text = (Path(__file__).parent.parent / "workflows" / "card7_official_document.yml").read_text(encoding="utf-8")
    new = Machine.from_text(text.replace("Unsigned draft; not an official document.", "Unsigned draft."))
    calls = []
    real = World.digest
    monkeypatch.setattr(World, "digest", lambda self, d, v: calls.append((d, v)) or real(self, d, v))
    report = impact(s.world, "card7_official_document", new, s.world.workflows["card7_official_document"])
    assert report["documents"] == 3 and report["guidance_changes"]
    assert calls == []
