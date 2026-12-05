"""The host over a repository, on both implementations: a version or a document the repository could not take is in neither the world nor the repository."""

from __future__ import annotations

import pytest

from conftest_ministry import world  # noqa: F401
from docflow.authentication_directory import AuthenticationDirectory
from docflow.document_service.retrieve import PartitionedIndex
from docflow.document_service.service import DocumentService
from docflow.interface_host import Host, Refusal
from docflow.stores.world_store import WriteThrough, release_all_first_versions
from test_repository import h, vec  # noqa: F401  (the repository fixture, on both implementations)


@pytest.fixture
def served(world, h):  # noqa: F811
    host = Host(AuthenticationDirectory(world), DocumentService(world, PartitionedIndex(h.repo)), embed=lambda text: vec(0.1), new_id=lambda: "d1")
    world.store = WriteThrough(h.repo, host.content)
    release_all_first_versions(world, by="ann", approved_by="bob")
    host.create("ann", "ws", "knowledge_asset", None, [], None, None, "evalkit text of d1 version 1")
    return host, world, h


def boom(*args, **kwargs):
    raise RuntimeError("the repository is down")


def test_an_upload_the_repository_cannot_take_leaves_no_version_in_the_world_or_in_the_repository(served, monkeypatch):
    host, world, h = served
    version, stored = world.documents["d1"].timeline.version, len(h.repo.versions("U1", "d1"))
    entries = list(world.documents["d1"].timeline.entries)
    with monkeypatch.context() as m:
        m.setattr(h.repo, "ingest_version", boom)
        with pytest.raises(RuntimeError):
            host.upload("ann", "d1", "evalkit text of d1 version 2")
    assert world.documents["d1"].timeline.version == version and list(world.documents["d1"].timeline.entries) == entries
    assert len(h.repo.versions("U1", "d1")) == stored
    assert host.upload("ann", "d1", "evalkit text of d1 version 2") == {"version": version + 1}  # the next upload gets the number
    assert len(h.repo.versions("U1", "d1")) == stored + 1


def test_a_creation_the_repository_cannot_take_makes_no_document_in_the_world_or_in_the_repository(served, monkeypatch):
    host, world, h = served
    host.new_id = lambda: "d2"
    with monkeypatch.context() as m:
        m.setattr(h.repo, "ingest_version", boom)
        with pytest.raises(RuntimeError):
            host.create("ann", "ws", "knowledge_asset", None, [], None, None, "evalkit text of d2 version 1")
    assert "d2" not in world.documents and h.repo.versions("U1", "d2") == []
    assert host.create("ann", "ws", "knowledge_asset", None, [], None, None, "evalkit text of d2 version 1")["id"] == "d2"


def test_a_creation_under_a_workflow_whose_first_release_has_not_been_approved_is_refused(world, h):  # noqa: F811
    host = Host(AuthenticationDirectory(world), DocumentService(world, PartitionedIndex(h.repo)), embed=lambda text: vec(0.1), new_id=lambda: "d1")
    world.store = WriteThrough(h.repo, host.content)  # no first release has been made: the engine refuses the creation, and so must the trial the host makes first
    staged = []
    host._stage = lambda *a, **k: staged.append(a)  # the trial refuses before anything is staged
    with pytest.raises(Refusal):
        host.create("ann", "ws", "knowledge_asset", None, [], None, None, "evalkit text of d1 version 1")
    assert "d1" not in world.documents and staged == []
