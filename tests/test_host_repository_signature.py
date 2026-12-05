"""A host over a repository index (PartitionedIndex over the repository, in memory and on PostgreSQL) signs over the text the repository holds:
after an upload, the digest the host gives for the newest version is the digest of that version's passages as the repository stores them, and a
signature with it is accepted; one with the digest of the version before is refused."""

from __future__ import annotations

import pytest

from docflow import Machine
from docflow.authentication_directory import AuthenticationDirectory
from docflow.document_service.retrieve import PartitionedIndex
from docflow.document_service.service import DocumentService
from docflow.interface_host import Host, Refusal
from docflow.stores.repository import version_digest
from docflow.stores.world import World
from docflow.stores.world_store import WriteThrough, release_all_first_versions
from test_repository import h, vec  # noqa: F401  (the repository fixture, on both implementations)

SIGN = """
name: signoff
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


def test_a_host_over_a_repository_signs_over_the_text_the_repository_holds(h):  # noqa: F811
    w = World({"signoff": Machine.from_text(SIGN)})
    w.set_release_rights(release_by="anyone", approve_by="anyone")
    w.add_org("O1")
    w.add_user("lead", "O1", unit="U1", positions=("lead",))
    w.add_user("rel", "O1", unit="U1")
    w.add_workspace("ws", "O1", {"lead": "contributor"})
    host = Host(AuthenticationDirectory(w), DocumentService(w, PartitionedIndex(h.repo)), embed=lambda text: vec(0.1), new_id=lambda: "d1")
    w.store = WriteThrough(h.repo, host.content)
    release_all_first_versions(w, by="lead", approved_by="rel")
    host.create("lead", "ws", "signoff", None, [], None, None, "the first text of the decision")
    first = host.open("lead", "d1")["digest"]
    assert host.upload("lead", "d1", "the second text of the decision, as signed") == {"version": 2}
    reply = host.open("lead", "d1")
    stored = [p.content for p in sorted(host.corpus.passages_of("d1", 2), key=lambda p: p.seq)]
    assert reply["version"] == 2 and stored and reply["digest"] == version_digest(stored) != first
    assert reply["digest"] == version_digest([p["text"] for p in reply["passages"]])
    with pytest.raises(Refusal):
        host.act("lead", "d1", "sign", {"signature": {"ref": "s1", "digest": first}})
    assert host.act("lead", "d1", "sign", {"signature": {"ref": "s1", "digest": reply["digest"]}}) == {"accepted": True}
    assert w.documents["d1"].timeline.state == "signed"
