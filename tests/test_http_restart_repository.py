"""The HTTP service over a repository, restarted: a host built on a world that writes through to the repository answers requests for the
documents already there; a new host on a world loaded from the repository alone (`load_world`, no workflow file, no index in memory)
gives the same answers, byte for byte, to the same requests. On both implementations of the repository (`h`).

What the restart must keep (world_store.load_world): "a restart gives the answers the live world gave"."""

from __future__ import annotations

import hashlib

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from conftest_ministry import world  # noqa: E402,F401
from docflow.authentication_directory import AuthenticationDirectory  # noqa: E402
from docflow.document_service.retrieve import PartitionedIndex  # noqa: E402
from docflow.document_service.service import DocumentService  # noqa: E402
from docflow.interface_api import Interface  # noqa: E402
from docflow.interface_api_http import create_app  # noqa: E402
from docflow.interface_host import Host  # noqa: E402
from docflow.model_client import ModelClient, Scripted, Settings, chat_response  # noqa: E402
from docflow.stores.world_store import WriteThrough, load_world, release_all_first_versions  # noqa: E402
from evalkit.worlds import text_of  # noqa: E402
from test_repository import QUERY, h, vec  # noqa: E402,F401  (the repository fixture, on both implementations)

COMMITTEE = ["c1", "c2", "c3"]


def embed(text: str) -> list[float]:
    """A vector of its own for each text: along the first axis, tilted by a value read off the text's digest."""
    return vec(hashlib.sha256(text.encode()).digest()[0] / 64)


class Served:
    """A host, its interface and an HTTP client over `world`, whose index is the repository's; one token per person."""

    def __init__(self, world, repo, ids=()) -> None:
        self.ids = list(ids)
        self.service = DocumentService(world, PartitionedIndex(repo))
        self.directory = AuthenticationDirectory(world)
        self.host = Host(self.directory, self.service, embed=embed, new_id=lambda: self.ids.pop(0))
        self.interface = Interface(self.directory, self.service, ModelClient(Settings(), Scripted([chat_response("The answer.")] * 5)))
        self.client = TestClient(create_app(self.interface, self.host), raise_server_exceptions=False)
        self.token = {p: self.directory.issue(p) for p in world.users}

    def call(self, who, method, path, body=None):
        r = self.client.request(method, path, json=body, headers={"Authorization": f"Bearer {self.token[who]}"})
        return r.status_code, r.headers.get("content-type"), r.content


def requests_for(world) -> list[tuple]:
    """For every person: the list, every document opened (newest and each version by number, and one id that is no document), and the
    three searches."""
    out = []
    docs = sorted(world.documents) + ["d404"]
    for who in sorted(world.users):
        out.append((who, "GET", "/documents", None))
        for d in docs:
            out.append((who, "GET", f"/documents/{d}", None))
            for v in (1, 2, 3):
                out.append((who, "GET", f"/documents/{d}/versions/{v}", None))
        out.append((who, "POST", "/search/keyword", {"query": "evalkit text", "limit": 20}))
        out.append((who, "POST", "/search/semantic", {"vector": QUERY, "limit": 20}))
        out.append((who, "POST", "/search/hybrid", {"query": "evalkit text", "vector": QUERY, "limit": 20}))
    return out


def test_the_http_answers_for_existing_documents_are_the_same_after_a_restart_from_the_repository(world, h):  # noqa: F811
    first = Served(world, h.repo, ids=["d1", "d2", "d3"])
    world.store = WriteThrough(h.repo, first.host.content)
    release_all_first_versions(world, by="ann", approved_by="bob")
    for doc, who in (("d1", "ann"), ("d2", "bob"), ("d3", "cat")):  # three authors, two units
        body = {"workspace": "ws", "workflow": "knowledge_asset", "text": text_of(doc, 1)}
        assert first.call(who, "POST", "/documents", body)[0] == 200
    # d1: disseminated to the organization, then a version 2 under update (readers are served version 1, its author version 2)
    for who, action, inp in (("ann", "submit", None), ("km1", "form_committee", {"committee": COMMITTEE}),
                             ("c1", "set_level", {"level": "organization", "readers": []}), ("c1", "approve", None), ("c2", "approve", None),
                             ("ann", "start_update", None)):
        status, _, body = first.call(who, "POST", "/documents/d1/actions", {"action": action, "input": inp})
        assert status == 200, (action, body)
    assert first.call("ann", "POST", "/documents/d1/versions", {"text": text_of("d1", 2)})[0] == 200
    assert world.state_of("d1") == "working" and world.documents["d1"].timeline.version == 2
    # d2: submitted (bob's, in U1); d3: cat's working draft (U2)
    assert first.call("bob", "POST", "/documents/d2/actions", {"action": "submit", "input": None})[0] == 200
    assert world.store.in_sync(world)

    asked = requests_for(world)
    before = [first.call(*r) for r in asked]
    assert {s for s, _, _ in before} >= {200, 404}  # some are answered, some refused
    reader = before[asked.index(("u1x", "GET", "/documents/d1", None))]
    assert reader[0] == 200 and b'"version":1' in reader[2]  # a reader of the organization is served version 1, not the newest
    for kind in ("keyword", "semantic", "hybrid"):  # every search finds something for the author of d1
        found = [b for (who, _, path, _), (s, _, b) in zip(asked, before) if who == "ann" and path == f"/search/{kind}"]
        assert found and found[0].startswith(b'{"hits":[{'), (kind, found)
    del first

    reloaded = load_world(h.repo)  # the repository alone: no workflow file, no index held in memory
    second = Served(reloaded, h.repo)
    after = [second.call(*r) for r in asked]
    differ = [(r, b, a) for r, b, a in zip(asked, before, after) if b != a]
    assert differ == [], differ[:3]
