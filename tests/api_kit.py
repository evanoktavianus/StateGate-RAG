"""A served world for the API tests: a cast from an evaluation world, a host, an HTTP client, one token per person, and the host's own
credential. Nothing here reaches the engine or the stores except through the HTTP client, apart from the `snapshot` that tests use to
check that a refused request changed nothing."""

from __future__ import annotations

import array
import json
import secrets

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from docflow.authentication_directory import AuthenticationDirectory  # noqa: E402
from docflow.document_service.service import DocumentService  # noqa: E402
from docflow.interface_api import Interface  # noqa: E402
from docflow.interface_api_http import create_app  # noqa: E402
from docflow.interface_host import Host  # noqa: E402
from docflow.model_client import ModelClient, Scripted, Settings, chat_response  # noqa: E402
from docflow.stores.search_index import DIMS, Corpus  # noqa: E402
from evalkit.run import text_of  # noqa: E402
from evalkit.worlds import build_cast, load_spec  # noqa: E402

VECTOR = [1.0] + [0.0] * (DIMS - 1)


def embed(text: str) -> list[float]:
    return list(VECTOR)


def auth(token: str | None) -> dict:
    return {} if token is None else {"Authorization": f"Bearer {token}"}


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Stack:
    def __init__(self, workflow: str, releasers: set[str] = frozenset(), clock: Clock | None = None) -> None:
        self.spec = load_spec(workflow)
        self.clock = clock or Clock()
        self.world = build_cast(self.spec)
        self.corpus = Corpus([], array.array("f"))
        self.service = DocumentService(self.world, self.corpus)
        self.directory = AuthenticationDirectory(self.world, clock=self.clock)
        self.ids: list[str] = []  # the ids the host makes next (a test that needs to know a document's id before it exists puts it here)
        self.host = Host(self.directory, self.service, releasers=frozenset(releasers), embed=embed, new_id=lambda: self.ids.pop(0) if self.ids else "d" + secrets.token_hex(8))
        self.script = Scripted([chat_response("The answer.")] * 50)
        self.interface = Interface(self.directory, self.service, ModelClient(Settings(), self.script))
        self.client = TestClient(create_app(self.interface, self.host), raise_server_exceptions=False)
        self.token = {p: self.directory.issue(p) for p in self.spec.people}
        self.host_credential = self.directory.issue_host("signatures")

    # ── calls ──
    def get(self, who, path, **kw):
        return self.client.get(path, headers=auth(self.token.get(who, who)), **kw)

    def post(self, who, path, body=None, **kw):
        return self.client.post(path, json=body, headers=auth(self.token.get(who, who)), **kw)

    def create(self, who: str | None = None, **over) -> str:
        """The spec's document, made through HTTP by its creator; the id the host gave it."""
        s = self.spec
        self.ids.append("d" + secrets.token_hex(8))  # the text of a version names its document, so the id is known first
        body = {"workspace": s.workspace, "workflow": s.workflow, "owner": s.owner, "invited": s.invited,
                "assign": {k: v for k, v in s.assign.items() if self.world.workflows[s.workflow].create and k in self.world.workflows[s.workflow].create.assign} or None,
                "attrs": {k: v[0] for k, v in s.attrs.items()} or None, "text": text_of(self.ids[-1], 1), **over}
        if body["owner"] == (who or s.creator or s.owner):
            body["owner"] = None
        r = self.post(who or s.creator or s.owner, "/documents", body)
        assert r.status_code == 200, r.text
        assert r.json()["id"] == body["text"].split()[3], r.text
        return r.json()["id"]

    def act(self, who, doc, action, input=None):
        return self.post(who, f"/documents/{doc}/actions", {"action": action, "input": input})

    def snapshot(self) -> str:
        """Everything a request could have changed: every history, every document, the release log, the index size."""
        w = self.world
        return json.dumps({"docs": {d: [list(map(str, e)) for e in doc.timeline.entries] for d, doc in sorted(w.documents.items())},
                           "log": w.log, "releases": w.release_log, "passages": len(self.corpus.passages), "seq": w.seq}, sort_keys=True, default=str)


def raw(r) -> tuple:
    """What a caller sees of a response, byte for byte: status, the content type and the body."""
    return (r.status_code, r.headers.get("content-type"), r.content)
