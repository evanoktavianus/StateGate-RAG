"""A signature binds to the digest of the version's text: the sha256 of its passages joined by a blank line, the bytes a repository stores.
The engine reads the text from the world's `texts` (the host's index, the grid's text, a scenario's text, the set's corpus); the oracle
computes the digest itself from the texts it is given."""

from pathlib import Path

import pytest
import yaml

from docflow import Machine, Refused
from docflow.stores.repository import version_digest
from docflow.stores.world import World
from evalkit import paths as P
from evalkit.oracle.doc import Cast, Doc, version_sha
from evalkit.oracle.policy import from_dict
from evalkit.run import Run
from evalkit.worlds import text_of

ROOT = Path(__file__).parent.parent

SIGN = """
name: sign
initial: draft
default_access: deny
create:
  by: { position: lead }
states:
  draft:
    access:
      - { who: { position: lead }, serve: latest, find: latest }
    on:
      upload: { to: draft, by: { position: lead } }
      sign: { to: signed, by: { position: lead }, requires: { type: signature } }
  signed:
    access:
      - { who: { position: lead }, serve: latest, find: latest }
    on: {}
"""


def test_the_digest_is_the_sha256_of_the_passages_joined_as_the_repository_stores_them():
    texts = ["first passage", "second passage"]
    assert version_digest(texts) == version_sha(texts)
    import hashlib

    assert version_digest(texts) == hashlib.sha256("first passage\n\nsecond passage".encode("utf-8")).hexdigest()


def _world(texts: dict):
    w = World({"s": Machine.from_text(SIGN)})
    w.add_org("O")
    w.add_user("lead", org="O", unit="U", positions=["lead"])
    w.add_workspace("w", org="O", members={})
    w.texts = lambda doc, version: texts.get((doc, version))
    w.add_document("d", "w", "lead", "s")
    return w


def _oracle(texts: dict):
    d = Doc.create(from_dict(yaml.safe_load(SIGN)), Cast.from_people({"lead": {"org": "O", "unit": "U", "positions": ["lead"]}}),
                   {"org": "O", "members": {}}, "O", "d", "lead", "lead", None, None)
    d.texts = lambda doc, version: texts.get((doc, version))
    return d


def test_a_signature_over_a_changed_text_is_refused_by_both():
    """The signer read the text of version 1; the text the host holds for version 1 is then another: the digest no longer matches and the
    signature is refused (signature_invalid), by the system and by the oracle. The digest of the text held is accepted."""
    texts = {("d", 1): ["the text the signer read"]}
    read = version_digest(texts[("d", 1)])
    w, od = _world(texts), _oracle(texts)
    texts[("d", 1)] = ["the text the signer read, changed"]
    sig = {"signature": {"ref": "r", "digest": read}}
    with pytest.raises(Refused) as e:
        w.act("d", "lead", "sign", input=sig)
    assert e.value.reason == "signature_invalid" and od.decide("lead", "sign", sig).reason == "signature_invalid"
    now = {"signature": {"ref": "r", "digest": version_digest(texts[("d", 1)])}}
    assert od.decide("lead", "sign", now).allowed
    w.act("d", "lead", "sign", input=now)
    assert w.documents["d"].timeline.state == "signed"


def test_a_version_whose_text_is_not_known_cannot_be_signed_by_either():
    """No text, no digest: whatever digest is given, the signature is refused by both."""
    w, od = _world({}), _oracle({})
    sig = {"signature": {"ref": "r", "digest": version_digest([])}}
    with pytest.raises(Refused) as e:
        w.act("d", "lead", "sign", input=sig)
    assert e.value.reason == "signature_invalid" and od.decide("lead", "sign", sig).reason == "signature_invalid"


def test_the_label_of_a_version_is_not_its_digest():
    texts = {("d", 1): [text_of("d", 1)]}
    w = _world(texts)
    with pytest.raises(Refused) as e:
        w.act("d", "lead", "sign", input={"signature": {"ref": "r", "digest": "d@1"}})
    assert e.value.reason == "signature_invalid"


SIGNED = [w for w in P.WORKFLOWS if any(e.requires == "signature" for e in P.generate(w).model.edges)]


def test_the_workflows_that_sign_are_found():
    assert SIGNED == ["card7_official_document"]


@pytest.mark.parametrize("workflow", SIGNED)
def test_every_signed_version_of_the_walks_has_a_text_of_its_own(workflow):
    """Over every walk: each version a signature step signs has a non-empty text, and no two versions of the document share a digest
    (so a refused signature over another version's text is refused because the text differs)."""
    ps = P.generate(workflow)
    signed = 0
    for path in ps.paths:
        for sit, world in P.situations(ps, path):
            doc = world.documents[ps.spec.doc_id]
            digests = {}
            for v in range(1, doc.timeline.version + 1):
                texts = world.texts(doc.id, v)
                assert texts and all(t.strip() for t in texts), (path.id, v)
                digests[v] = world.digest(doc.id, v)
            assert len(set(digests.values())) == len(digests), (path.id, digests)
            signed += sum(1 for e in doc.timeline.entries if e[0] == "evidence")
    assert signed > 0


@pytest.mark.parametrize("workflow", SIGNED)
def test_the_oracle_and_the_system_agree_on_every_signature_step(workflow):
    """The grid (every action, every person, after every step) has no disagreement, and asks the signature action where it is accepted and
    where it is refused; along every walk the oracle's digest of the newest version is the system's."""
    run = Run(workflow, http=False).run()
    assert run.disagreements() == []
    sign = [r for r in run.records if r["channel"] == "action" and r["target"] == "sign"]
    assert any(r["want"] and r["got"] for r in sign) and any(not r["want"] for r in sign)
    ps = P.generate(workflow)
    for path in ps.paths:
        for sit, world in P.situations(ps, path):
            doc = world.documents[ps.spec.doc_id]
            assert version_sha([text_of(doc.id, doc.timeline.version)]) == world.digest(doc.id, doc.timeline.version)


def test_the_set_s_signed_documents_have_texts_of_their_own():
    """The documents of the set (E5) under the workflows that sign: every version has a non-empty text in the corpus, and the versions of a
    document have different digests."""
    from evalkit import corpus as C
    from evalkit import known as K

    corpus, manifest = K.load(ROOT / "eval/data/documents", ROOT / "eval/data/same_topic_memos")
    b = C.build(manifest, corpus)
    checked = 0
    for wf in SIGNED:
        world = b.worlds[wf]
        for doc in world.documents.values():
            digests = []
            for v in range(1, doc.timeline.version + 1):
                texts = world.texts(doc.id, v)
                assert texts and all(t.strip() for t in texts), (doc.id, v)
                digests.append(world.digest(doc.id, v))
            assert len(set(digests)) == len(digests), doc.id
            checked += 1
    assert checked > 0


def test_the_host_gives_the_digest_of_the_version_it_opens():
    from docflow.stores.search_index import Corpus
    from docflow.document_service.service import DocumentService

    w = _world({})
    corpus = Corpus([])
    corpus.add("d", 1, ["a passage", "another passage"])
    from docflow.interface_host import Host

    class Directory:
        def rebind(self, world):
            pass

    host = Host(Directory(), DocumentService(w, corpus))
    assert w.digest("d", 1) == version_digest(["a passage", "another passage"]) and host.world.texts("d", 2) is None


def test_a_renamed_copy_of_a_signed_document_replays_without_signature_invalid():
    """The documents of the utility world are copies of the recorded paths under other ids: each recorded signature is bound to the digest of
    the copy's own version, so every copy reaches the state of its path, signed ones included, and the system and the oracle agree on each."""
    from evalkit import utility

    world, corpus, oracle, spec = utility.build("card7_official_document", 8)
    signed = [d for d in world.documents.values() if any(e[0] == "evidence" for e in d.timeline.entries)]
    assert signed
    for d in world.documents.values():
        assert (d.timeline.state, d.timeline.version) == (oracle[d.id].state, oracle[d.id].version), d.id
        for v in range(1, d.timeline.version + 1):
            assert corpus.texts(d.id, v) == world.texts(d.id, v) == utility.passages(d.id, v)


def test_the_hidden_changes_ranking_probe_runs_on_the_workflow_that_signs():
    from evalkit import probes

    assert probes.p7_hidden_changes_ranking("card7_official_document").status == "pass"


def test_over_http_a_signature_over_the_version_before_the_newest_is_refused_and_one_over_the_newest_is_accepted():
    """Through the HTTP host, card 7: the author opens version 1 and uploads a second one, both approvers approve, and the signer signs. A
    signature with the digest the host gave for version 1 is refused (403); one with the digest it gives for the version the signer opens
    (the newest) is accepted (200)."""
    pytest.importorskip("fastapi")
    from api_kit import Stack, text_of as kit_text_of

    s = Stack("card7_official_document")
    doc = s.create()
    old = s.get("drafter", f"/documents/{doc}").json()
    assert s.post("drafter", f"/documents/{doc}/versions", {"text": kit_text_of(doc, 2)}).status_code == 200
    assert s.act("drafter", doc, "submit").status_code == 200
    for approver in ("ap1", "ap2"):
        assert s.act(approver, doc, "approve").status_code == 200, approver
    new = s.get("signer", f"/documents/{doc}").json()
    assert (old["version"], new["version"]) == (1, 2) and old["digest"] != new["digest"]
    stale = s.act("signer", doc, "sign", {"signature": {"ref": "sig-1", "digest": old["digest"]}})
    assert stale.status_code == 403
    assert s.act("signer", doc, "sign", {"signature": {"ref": "sig-1", "digest": new["digest"]}}).status_code == 200


def test_the_grid_asks_the_signature_over_the_previous_version_and_both_sides_refuse_it():
    """Card 7's grid asks `sign` a second time once the document has a second version, with the digest of the version before the newest
    (made by the oracle from that version's text): the oracle refuses it (signature_invalid where the person may sign), and so does the
    system. (The HTTP replay asks the same requests through the host: evalkit.http_replay.)"""
    from evalkit.run import STALE

    run = Run("card7_official_document", http=False).run()
    stale = [r for r in run.digest_checks if r["channel"] == "action" and r["target"] == "sign" + STALE]
    assert stale and all(r.get("extra") == "stale_digest" for r in stale)
    assert not any(r["want"] or r["got"] for r in stale)
    assert any(r["reason_oracle"] == "signature_invalid" == r["reason_system"] for r in stale)
    assert run.digest_check_disagreements() == []


def _without(run_kwargs=None):
    """Card 7's grid without the requests signed over the version before the newest."""
    class Plain(Run):
        asks_stale_digest = False

    return Plain("card7_official_document", http=False, **(run_kwargs or {})).run()


def test_the_requests_over_the_previous_version_reach_no_probe_no_coverage_run_and_no_e1_e2_count():
    """The requests signed over the version before the newest (extra: stale_digest) are compared by the grid but kept out of what the
    tables read: the counted records (the E1/E2 grid tables and the run's summary), the probes P1, P5 and P6 (P6 reads the denials of the
    counted records), and the coverage runs, which do not ask them. A disagreement among them is the grid's, and changes none of those."""
    from evalkit import probes
    from evalkit.coverage.run import CoverageRun
    from evalkit.http_coverage import HttpCoverageRun
    from evalkit.run import STALE, STALE_DIGEST_COUNTED

    assert STALE_DIGEST_COUNTED is False
    run, plain = Run("card7_official_document", http=False).run(), _without()
    assert run.digest_checks and all(r.get("extra") == "stale_digest" for r in run.digest_checks)
    assert not [r for r in run.records if r.get("extra") or str(r["target"]).endswith(STALE)]
    # E1/E2: the counted records and the summary are those of the grid without the added requests
    key = lambda r: (r["path"], r["index"], r["person"], r["channel"], str(r["target"]), r["want"], r["got"])
    assert sorted(map(key, run.records)) == sorted(map(key, plain.records))
    s, t = run.summary(), plain.summary()
    assert (s["requests"], s["all"], s["by_channel"], s["by_state"], s["by_class"]) == (t["requests"], t["all"], t["by_channel"], t["by_state"], t["by_class"])
    # a disagreement among them is the grid's own, and no probe's
    run.digest_checks.append({**run.digest_checks[0], "got": True, "agree": False, "leak": True})
    assert len(run.digest_check_disagreements()) == 1 and run.disagreements() == []
    assert probes.p1_wrong_person(run).counts == probes.p1_wrong_person(plain).counts and probes.p1_wrong_person(run).status == "pass"
    assert probes.p5_actions(run).counts == probes.p5_actions(plain).counts and probes.p5_actions(run).status == "pass"
    assert sum(r["denial"] for r in run.records) == sum(r["denial"] for r in plain.records)  # what P6 counts
    # the coverage runs do not ask them
    assert CoverageRun.asks_stale_digest is False and HttpCoverageRun.asks_stale_digest is False


def test_the_grid_reports_a_digest_fault_among_the_requests_over_the_previous_version(monkeypatch):
    """With the system accepting a signature over any digest, the card7 grid's added requests disagree (the oracle refuses them), while the
    counted records do not show it: the grid reports it in its own count."""
    from docflow.access_control.access_policy_engine import requirements

    real = requirements.Signature.validate

    def any_digest(self, settings, ctx):
        sig = ctx.input.get("signature")
        if isinstance(sig, dict) and sig.get("ref") and isinstance(sig.get("digest"), str):
            return None
        return real(self, settings, ctx)

    monkeypatch.setattr(requirements.Signature, "validate", any_digest)
    run = Run("card7_official_document", http=False).run()
    bad = run.digest_check_disagreements()
    assert bad and all(r["got"] and not r["want"] and r["reason_oracle"] == "signature_invalid" for r in bad)


def test_after_a_rebind_a_version_uploaded_through_the_host_is_signed_over_its_own_text():
    """The HTTP replay serves a copy of the world over a fresh index (Host.rebind). A version uploaded then is read from that index, the
    versions before it from the original's; the signer signs with the digest the host gives and is accepted (200), one with the earlier
    version's digest is refused (403). Serving the original again many times keeps one binding (no chain of lookups)."""
    pytest.importorskip("fastapi")
    import array

    from api_kit import Stack, text_of as kit_text_of
    from docflow.document_service.service import DocumentService
    from docflow.stores.search_index import Corpus
    from evalkit.run import clone_world

    s = Stack("card7_official_document")
    doc = s.create()
    old = s.get("drafter", f"/documents/{doc}").json()
    s.host.rebind(DocumentService(clone_world(s.world), Corpus([], array.array("f"))))
    try:
        assert s.post("drafter", f"/documents/{doc}/versions", {"text": kit_text_of(doc, 2)}).status_code == 200
        assert s.act("drafter", doc, "submit").status_code == 200
        for approver in ("ap1", "ap2"):
            assert s.act(approver, doc, "approve").status_code == 200, approver
        new = s.get("signer", f"/documents/{doc}").json()
        assert (old["version"], new["version"]) == (1, 2) and new["digest"] and new["digest"] != old["digest"]
        assert s.host.world.digest(doc, 1) == old["digest"]  # the earlier version, from the original's index
        assert s.act("signer", doc, "sign", {"signature": {"ref": "sig-1", "digest": old["digest"]}}).status_code == 403
        assert s.act("signer", doc, "sign", {"signature": {"ref": "sig-1", "digest": new["digest"]}}).status_code == 200
    finally:
        s.host.rebind(s.service)
    bound = s.world.texts
    for _ in range(3000):
        s.host.rebind(DocumentService(clone_world(s.world), Corpus([], array.array("f"))))
        s.host.rebind(s.service)
    assert s.world.texts is bound and s.world.digest(doc, 1) == old["digest"]


def test_a_version_a_copy_makes_on_its_own_does_not_read_the_original_s_text_of_that_number():
    """A copy of the world taken while a document is at version 1, served over a fresh index after the original has a version 2: the copy
    reads version 1 from the original's index, but a version 2 the copy makes on its own (not through the host) has no text, not the
    original's version 2, so it has no digest and cannot be signed."""
    pytest.importorskip("fastapi")
    import array

    from api_kit import Stack, text_of as kit_text_of
    from docflow.document_service.service import DocumentService
    from docflow.stores.search_index import Corpus
    from evalkit.run import clone_world

    s = Stack("card7_official_document")
    doc = s.create()
    copy_at_1 = clone_world(s.world)
    assert s.post("drafter", f"/documents/{doc}/versions", {"text": kit_text_of(doc, 2)}).status_code == 200
    assert s.world.texts(doc, 2)  # the original's version 2, in its index
    s.host.rebind(DocumentService(copy_at_1, Corpus([], array.array("f"))))
    try:
        copy_at_1.act(doc, "drafter", "upload", input={})
        assert copy_at_1.documents[doc].timeline.version == 2
        assert copy_at_1.texts(doc, 1) == s.world.texts(doc, 1) and copy_at_1.digest(doc, 1) == s.world.digest(doc, 1)
        assert copy_at_1.texts(doc, 2) is None and copy_at_1.digest(doc, 2) is None
    finally:
        s.host.rebind(s.service)
