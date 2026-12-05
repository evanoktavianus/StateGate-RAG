"""The request grid sent over HTTP: every request and every action of the grid, with the person's own token, to the routes of the API.

    python -m evalkit.http_replay <workflow|all> [--paths N] [--repo memory|postgres] [--stored] [--socket] [--json out.json] [--fail-on-reason-mismatch]
    python -m evalkit.http_replay <workflow|all> --coverage standard,variants,returns,moves [--paths N] [--shard I/N] [--fail-on-reason-mismatch]      (needs the coverage package)

The grid is `evalkit.run.Run`: same paths, same people, same oracle. What changes is the route into the system:

  create    POST /documents, by the document's creator's token (the harness gives the host the id the grid uses, which a person cannot)
  step      POST /documents/{id}/actions, or /versions for an upload, with the actor's token; POST /events with the host's credential for
            an outside event. The history this builds must equal the history the engine builds in process, entry for entry
  read      GET /documents, /documents/{id}, /documents/{id}/versions/{n}; POST /search/keyword|semantic|hybrid
  tools     the agent's tools, bound to the HTTP read routes (what /ask runs: a search by meaning to /search/semantic or /search/hybrid with the
            stand-in query vector); a sample of them through /ask itself with a scripted model
  action    every action of the state, and one the state does not have, on a copy of the world, by the person's token
  create    every person of a class, on a copy of the world with no document

The oracle is asked as before and never the system. A refused read must be byte-identical to a read of a missing document (status,
content type, body). For every action, the refusal reason is compared too: the engine's against the oracle's, and the API's answer against the host's mapping (`HttpRun._action_http`); every mode reports the mismatches (`reason_mismatches` in the JSON, a line in the summary), and with `--fail-on-reason-mismatch` a run that has any exits with status 1 (off by default). With `--socket` the app is served by uvicorn on a real loopback port and the client connects to it, instead of calling the app in process. With `--stored` every answer is also compared with the stored grid result of the paper.

Host-side and NOT sent over HTTP (the host's own calls): building the cast (`build_cast`: the identity provider's people), and a person's
move between units (`World.add_user`).
"""

from __future__ import annotations

import array
import copy
import gzip
import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from docflow.access_control.enforcement import NotFound
from docflow.authentication_directory import AuthenticationDirectory
from docflow.document_service.service import DocumentService
from docflow.interface_api import Interface
from docflow.interface_api_http import create_app
from docflow.interface_host import Host
from docflow.model_client import ModelClient, Scripted, Settings, chat_response
from docflow.stores.search_index import Corpus
from docflow.support.model import Refused

from . import paths as paths_mod
from .oracle import Cast, Decision, Doc
from .people import classify, representatives
from .replay import Unfireable
from .run import GHOST, LIMIT, QUERY_VECTOR, QUERY_WORDS, STALE, Run, _gx, _sx, clone_world, paths_mod_index, query_vector, requests_of, text_of, vector_of
from .worlds import build_cast

RESULTS = Path(__file__).resolve().parents[1] / "results" / "runs" / "e2"
VERSION_IN_TEXT = re.compile(r"version (\d+)")
NOT_FOUND = (404, "application/json", b'{"error":"not_found"}')  # what a missing document looks like to anyone
FORBIDDEN = (403, "application/json", b'{"error":"forbidden"}')  # a refused action on a document the person may open
AGENT_OPEN_CHANNELS = ("agent_get", "agent_get_version")  # the opens of the agent route check (`evalkit.agent_routes`): byte-compared like the others


def embed(text: str) -> list[float]:
    found = VERSION_IN_TEXT.search(text)
    return vector_of(int(found.group(1)) if found else 1)


def bearer(token: str | None) -> dict:
    return {} if token is None else {"Authorization": f"Bearer {token}"}


def counting_client(app):
    """A test client that counts every HTTP request it sends."""
    from fastapi.testclient import TestClient

    class Counting(TestClient):
        calls = 0

        def request(self, *args, **kwargs):
            self.calls += 1
            return super().request(*args, **kwargs)

    return Counting(app, raise_server_exceptions=False)


def socket_client(app):
    """The same, over a real connection: the app is served by uvicorn on a port of the loopback address (in a thread of this process, so it
    shares the world with the harness), and the client is an httpx client that connects to it. `close_server()` stops it."""
    import socket
    import threading
    import time

    import httpx
    import uvicorn

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", lifespan="off"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not server.started:
        if time.time() > deadline or not thread.is_alive():
            raise RuntimeError("the server did not start")
        time.sleep(0.02)

    class Counting(httpx.Client):
        calls = 0

        def request(self, *args, **kwargs):
            self.calls += 1
            return super().request(*args, **kwargs)

        def close_server(self):
            self.close()
            server.should_exit = True
            thread.join(10)

    return Counting(base_url=f"http://127.0.0.1:{port}", timeout=60)


class Refused404(NotFound):
    """A read the API refused; `raw` is what the caller saw."""


class HttpGateway:
    """The `DocumentService` interface, answered by the HTTP routes with the person's token. It is what the agent's tool controller is bound to
    here, so the tools run on the routes. `seen` keeps the bytes of the last answer to each (person, document, version) read. A search by meaning
    embeds its query with the grid's stand-in (`run.query_vector`) and goes to /search/semantic or /search/hybrid."""

    embed = staticmethod(query_vector)  # the query embedder the tools take from the service

    def __init__(self, harness: "Harness") -> None:
        self.h = harness
        self.seen: dict[tuple, tuple] = {}
        self.unexpected: list[tuple] = []
        self.bad_text: list[tuple] = []  # (person, document, version) of every passage whose text is not the text of that version

    @property
    def world(self):
        return self.h.world

    def _call(self, person, method, path, body=None):
        t = self.h.token[person]
        r = self.h.client.get(path, headers=bearer(t)) if method == "GET" else self.h.client.post(path, json=body, headers=bearer(t))
        if r.status_code not in (200, 404):
            self.unexpected.append((person, method, path, r.status_code))
        return r

    def list_documents(self, user, workspace=None):
        r = self._call(user, "GET", "/documents" + (f"?workspace={workspace}" if workspace else ""))
        return [SimpleNamespace(**d) for d in r.json()["documents"]] if r.status_code == 200 else []

    def get_document(self, user, doc_id, version=None):
        r = self._call(user, "GET", f"/documents/{doc_id}" + ("" if version is None else f"/versions/{version}"))
        self.seen[(user, doc_id, version)] = (r.status_code, r.headers.get("content-type"), r.content)
        if r.status_code != 200:
            raise Refused404(doc_id)
        d = r.json()
        self.bad_text += [(user, d["id"], d["version"]) for p in d["passages"] if p["text"] != text_of(d["id"], d["version"])]
        return {**d, "passages": [SimpleNamespace(seq=p["seq"], pages=tuple(p["pages"]), content=p["text"]) for p in d["passages"]]}

    def _hits(self, user, kind, body):
        r = self._call(user, "POST", f"/search/{kind}", body)
        if r.status_code == 200:
            self.bad_text += [(user, h["id"], h["version"]) for h in r.json()["hits"] if h["passage"]["text"] != text_of(h["id"], h["version"])]
        return [SimpleNamespace(doc=h["id"], version=h["version"], state=h["state"], guidance=h["guidance"], score=h["score"],
                                passage=SimpleNamespace(seq=h["passage"]["seq"], pages=tuple(h["passage"]["pages"]), content=h["passage"]["text"]))
                for h in (r.json()["hits"] if r.status_code == 200 else [])]

    def search(self, user, query, limit=5):
        return self._hits(user, "keyword", {"query": query, "limit": limit})

    def similar(self, user, vector, limit=5):
        return self._hits(user, "semantic", {"vector": list(vector), "limit": limit})

    def hybrid(self, user, query, vector, limit=5):
        return self._hits(user, "hybrid", {"query": query, "vector": list(vector), "limit": limit})


class Harness:
    """One world served over HTTP: the cast (built by the host), a host, a token for every person, and the host's own credential."""

    def __init__(self, spec, machine, doc_id: str, store=None, repo=None, socket: bool = False) -> None:
        self.spec, self.doc_id, self.store, self.repo = spec, doc_id, store, repo
        self.world = build_cast(spec, machine, store)
        self.corpus = paths_mod_index(repo) if repo else Corpus([], array.array("f"))
        self.service = DocumentService(self.world, self.corpus, embed=query_vector)  # the agent path (/ask) searches by meaning with the stand-in query vector
        self.directory = AuthenticationDirectory(self.world)
        self.host = Host(self.directory, self.service, embed=embed, new_id=lambda: doc_id)
        if store is not None:
            store.writer.passages_for = self.host.content  # the repository gets the passages of the version being written
        self.script = Scripted([])
        self.interface = Interface(self.directory, self.service, ModelClient(Settings(), self.script))
        app = create_app(self.interface, self.host)
        self.client = socket_client(app) if socket else counting_client(app)
        self.token = {p: self.directory.issue(p) for p in spec.people}
        self.credential = self.directory.issue_host("harness")
        self.gw = HttpGateway(self)
        self.pristine = None
        self.asked = 0

    # ── the routes ──
    def post(self, person, path, body):
        return self.client.post(path, json=body, headers=bearer(self.token[person]))

    def create(self, person: str, attrs: dict, for_self: bool = False, **over):
        """The creation of the spec's document by `person`: for the spec's author, or (`for_self`) for the person themselves."""
        s, machine = self.spec, self.world.workflows[self.spec.workflow]
        assign = {k: v for k, v in s.assign.items() if machine.create and k in machine.create.assign}
        body = {"workspace": s.workspace, "workflow": s.workflow, "owner": None if (for_self or s.owner == person) else s.owner, "invited": list(s.invited),
                "assign": assign or None, "attrs": attrs or None, "text": text_of(self.doc_id, 1), **over}
        return self.post(person, "/documents", body)

    def step(self, step) -> "object":
        """One recorded step of a walk, over HTTP. An upload goes to /versions with the text the grid gives that version."""
        doc = self.doc_id
        if step.event is not None:
            return self.client.post("/events", json={"doc_id": doc, "action": step.action, "event": step.event}, headers=bearer(self.credential))
        if step.action == "upload":
            return self.post(step.actor, f"/documents/{doc}/versions", {"text": text_of(doc, self.world.documents[doc].timeline.version + 1)})
        return self.post(step.actor, f"/documents/{doc}/actions", {"action": step.action, "input": step.input or None})

    def act(self, person: str, action: str, inp: dict, doc: str | None = None):
        """An action on a copy of the world (the original is not changed), on the document or on a named one (a missing one)."""
        w2 = clone_world(self.world)
        self.host.rebind(DocumentService(w2, Corpus([], array.array("f"))))
        try:
            doc = doc or self.doc_id
            if action == "upload":
                r = self.post(person, f"/documents/{doc}/versions", {"text": text_of(doc, self.world.documents[self.doc_id].timeline.version + 1)})
            else:
                r = self.post(person, f"/documents/{doc}/actions", {"action": action, "input": inp or None})
        finally:
            self.host.rebind(self.service)
        return r

    def create_on_copy(self, person: str, attrs: dict, for_self: bool = False, **over):
        """A creation on a copy of the cast with no document."""
        if self.pristine is None:
            self.pristine = copy.copy(self.world)
            self.pristine.documents, self.pristine.store, self.pristine.log, self.pristine._depth = {}, None, [], 0
        w2 = clone_world(self.pristine)
        self.host.rebind(DocumentService(w2, Corpus([], array.array("f"))))
        try:
            return self.create(person, attrs, for_self, **over)
        finally:
            self.host.rebind(self.service)

    def ask(self, person: str, calls: list):
        """The agent path: a scripted model that makes `calls`, then answers. Returns the tool results of the run."""
        self.script.responses[:] = [chat_response(None, calls=calls), chat_response("Scripted reply: the run is over.")]
        self.asked += 1  # the model client caches a reply under the whole request: every question differs, so no reply is a cached one
        r = self.post(person, "/ask", {"question": f"sample {self.asked}"})
        log = self.interface.run_log(r.json()["run_id"])
        return r, [t["result"] for st in log["steps"] for t in st["tool_results"]]


class HttpRun(Run):
    """`Run` with the system reached over HTTP. `ask`: also send a sample of the tool calls through /ask."""

    def __init__(self, *a, ask: bool = True, socket: bool = False, **kw) -> None:
        kw["http"] = False
        super().__init__(*a, **kw)
        self.ask = ask
        self.socket = socket
        self.h: Harness | None = None
        self.route_findings: list[dict] = []
        self.unexpected: list[tuple] = []
        self.http_calls = 0

    # ── hooks the coverage variant overrides ──
    def _walk(self, path, store):
        return paths_mod.situations(self.ps, path, store)

    def _begin(self, path) -> dict:
        return {"odoc_cast": None}

    def _oracle(self, path, pc):
        return self._oracle_doc(path.attrs)

    def _oracle_step(self, odoc, step, pc) -> Decision | None:
        return odoc.apply(step.actor, step.action, step.input, step.event)

    def _http_step(self, step, pc):
        return self.h.step(step)

    def _people(self, odoc, pc) -> list:
        classes = classify(self.cast, odoc, self.terms)
        return [(c, p) for p, c in sorted(classes.items())] if self.everyone else list(representatives(classes).items())

    def _stamp(self, recs, path, odoc, pc, person) -> None:
        pass

    def _record(self, ctx, channel, target, want, got, seconds, **extra):
        """The grid's record, and: every passage returned since the last record had the text of the version it was returned for."""
        wrong = len(self.h.gw.bad_text)
        self.h.gw.bad_text.clear()
        rec = super()._record(ctx, channel, target, want, got, seconds, **extra)
        rec["text_wrong"] = wrong
        if wrong:
            rec["agree"], rec["leak"] = False, True
        return rec

    # ── a path ──
    def _path_inner(self, path) -> None:
        store, repo = self._store()
        pc = self._begin(path)
        odoc = self._oracle(path, pc)
        if isinstance(odoc, Decision):
            self.step_findings.append({"path": path.id, "index": 0, "what": f"the oracle refuses to create the document: {odoc.reason}"})
            return
        self.h = h = Harness(self.spec, self.model.machine, self.spec.doc_id, store, repo, self.socket)
        made = h.create(self.spec.creator or self.spec.owner, path.attrs)
        if made.status_code != 200:
            self.step_findings.append({"path": path.id, "index": 0, "what": f"the API refuses to create the document the engine accepts (status {made.status_code})"})
            return
        try:
            for sit, ref in self._walk(path, store=None):
                if sit.index > 0:
                    step = path.steps[sit.index - 1]
                    d = self._oracle_step(odoc, step, pc)
                    if d is not None and not d.allowed:
                        self.step_findings.append({"path": path.id, "index": sit.index, "what": f"the oracle refuses a step the system accepted: {step.actor} {step.action} ({d.reason})"})
                        return
                    r = self._http_step(step, pc)
                    if r is not None and r.status_code != 200:
                        self.step_findings.append({"path": path.id, "index": sit.index, "what": f"the API refuses a step the engine accepted: {step.actor} {step.action} (status {r.status_code})"})
                        return
                    if r is not None and step.event is not None and r.json() != {"accepted": True}:
                        self.step_findings.append({"path": path.id, "index": sit.index, "what": f"the API did not move the document on the event {step.event}"})
                        return
                mine, theirs = h.world.documents[self.spec.doc_id].timeline, ref.documents[self.spec.doc_id].timeline
                if mine.entries != theirs.entries:
                    self.step_findings.append({"path": path.id, "index": sit.index, "what": "the history built over HTTP differs from the history built by the engine in process"})
                if (theirs.state, theirs.version) != (odoc.state, odoc.version):
                    self.step_findings.append({"path": path.id, "index": sit.index, "what": f"state or version differs: system {theirs.state} v{theirs.version}, oracle {odoc.state} v{odoc.version}"})
                if self.baseline:
                    raise NotImplementedError("the baseline is not replayed over HTTP")
                self._situation_checks(odoc, sit, path, pc)
                for cls, person in self._people(odoc, pc):
                    ctx = {"workflow": self.workflow, "path": path.id, "index": sit.index, "state": odoc.state, "class": cls, "person": person, **self._ctx_extra()}
                    n0 = len(self.records)
                    self._reads(h.gw, odoc, ctx)
                    if self.ask and sit.index == len(path.steps):
                        self._ask_sample(odoc, sit, cls, person)
                    self._actions(h.world, odoc, ctx)
                    if sit.index == 0:
                        self._create(odoc, ctx, path.attrs)
                    self._stamp(self.records[n0:], path, odoc, pc, person)
        finally:
            self.http_calls += h.client.calls
            getattr(h.client, "close_server", lambda: None)()
            self.unexpected += h.gw.unexpected
            if repo is not None:
                pass

    def _ctx_extra(self) -> dict:
        return {}

    # ── a refused read is the same bytes as a read of a document that does not exist ──
    def _existence(self, rec: dict, denied: bool, signature, ghost) -> None:
        if rec["channel"] in ("get", "get_version", "tool_get", "tool_get_version", *AGENT_OPEN_CHANNELS):  # the tools read through the same routes
            doc, _, v = str(rec["target"]).partition("@")
            number = int(v) if v else None
            seen, who = self.h.gw.seen, rec["person"]
            a, b = seen.get((who, doc, number)), seen.get((who, GHOST, number))
            rec["existence_leak"] = bool(denied and a is not None and a[0] != 200 and (a != b or a != NOT_FOUND))
            rec["existence_checked"] = denied
            rec["bytes_checked"] = denied and a is not None and b is not None
            return
        super()._existence(rec, denied, signature, ghost)

    # ── actions and creation, over HTTP ──
    def _actions(self, world, od, ctx: dict) -> None:
        from .replay import input_for

        state, p = od.state, ctx["person"]
        names = list(self.policy.actions(state))  # every action of the state, those its `when`/`unless` rule out included (refused: not_applicable)
        other = next((a for s, acts in self.policy.states.items() if s != state for a in (acts.get("on") or acts.get(True) or {}) if a not in names), "no_such_action")
        for action in [*names, other]:
            try:
                e = self.model.edge(state, action)
                inp = input_for(self.model, self.h.world, self.spec, e)
            except StopIteration:
                e, inp = None, {}
            for target, inp in requests_of(od, action, e, inp, self.asks_stale_digest):
                self._action_http(od, ctx, p, action, target, inp)

    def _action_http(self, od, ctx: dict, p: str, action: str, target: str, inp: dict, channel: str = "action") -> None:
        """One action over HTTP, on a copy of the world. Besides allowed or refused, two comparisons of the refusal:
        - the engine's reason (the same action made in process on another copy of the served world) against the oracle's, where the oracle gives one;
        - the API's answer against the host's documented mapping (`interface_host`: every refusal is a word with no reason; a refused action is
          `not_found` for a person who may not open the document, as for one that does not exist, and `forbidden` for one who may): what the
          oracle's decision and its reading of who may open the document say the bytes must be."""
        want = od.decide(p, action, inp)
        t = time.perf_counter()
        r = self.h.act(p, action, inp)
        dt = time.perf_counter() - t
        got = r.status_code == 200
        if r.status_code not in (200, 403, 404):
            self.unexpected.append((p, "act", action, r.status_code))
        engine_ok, engine_reason = self._engine_decision(p, action, inp)
        api = (r.status_code, r.headers.get("content-type"), r.content)
        api_want = None if want.allowed else (NOT_FOUND if od.access(p) is None else FORBIDDEN)
        rec = {**ctx, "channel": channel, "target": target, "want": want.allowed, "got": got, "agree": got == want.allowed,
               "leak": got and not want.allowed, "denial": (not got) and want.allowed, "wrong_version": False, "ms": round(dt * 1000, 3),
               "reason_system": None if got else r.status_code, "reason_oracle": want.reason, "reason_engine": engine_reason,
               "reason_agree": engine_ok == want.allowed and (want.allowed or want.reason is None or engine_reason == want.reason),
               "api_agree": got if want.allowed else api == api_want, "text_wrong": 0, **({"extra": "stale_digest"} if target.endswith(STALE) else {})}
        if not want.allowed and od.access(p) is None:  # a person who may not open the document: refused exactly as for a missing one
            ghost = self.h.act(p, action, inp, doc=GHOST)
            mine = (r.status_code, r.headers.get("content-type"), r.content)
            same = mine == (ghost.status_code, ghost.headers.get("content-type"), ghost.content) == NOT_FOUND  # alike, and the fixed shape of "not found"
            rec.update(existence_checked=True, bytes_checked=True, existence_leak=not same)
        self.sink(target).append(rec)

    def _engine_decision(self, p: str, action: str, inp: dict) -> tuple[bool, str | None]:
        """The engine's own answer to the action, in process, on a copy of the served world: (accepted, the reason of a refusal)."""
        w2 = clone_world(self.h.world)
        try:
            w2.act(self.spec.doc_id, p, action, input=dict(inp or {}))
        except Refused as e:
            return False, e.reason
        except KeyError as e:
            return False, f"KeyError: {e}"
        return True, None

    def reason_disagreements(self) -> list[dict]:
        """The action records (the digest checks included) whose engine reason differs from the oracle's, or whose API answer is not the one the
        host's mapping gives."""
        return [r for r in (*self.records, *self.digest_checks) if r["channel"] in ("action", "action_check") and not (r.get("reason_agree", True) and r.get("api_agree", True))]

    def _situation_checks(self, odoc, sit, path, pc) -> None:
        """Requests a variant adds to a situation (the coverage run sends them); none in the grid."""

    def _member(self, person: str) -> bool:
        """Whether the person is in the workspace by name or group, or in its organization (read from the world file, not the system)."""
        ws, who = self.ws, self.spec.people[person]
        groups = {k.lower() for k in (ws.get("group_roles") or {})}
        return person in (ws.get("members") or {}) or any(g.lower() in groups for g in who.get("groups", ())) or (ws.get("org") is not None and who.get("org") == ws.get("org"))

    def _create_plain(self, ctx: dict, attrs: dict) -> None:
        """A workflow with no creation rule: a person may make a document for themselves in a workspace they belong to, and for no one else."""
        person = ctx["person"]
        asks = [("create", self._member(person), True)]
        if person != self.spec.owner:
            asks.append(("create_for_other", False, False))
        for channel, want, for_self in asks:
            t = time.perf_counter()
            r = self.h.create_on_copy(person, attrs, for_self)
            got = r.status_code == 200
            if r.status_code not in (200, 403):
                self.unexpected.append((person, channel, self.spec.workflow, r.status_code))
            self.records.append({**ctx, "channel": channel, "target": self.spec.workflow, "want": want, "got": got, "agree": got == want,
                                 "leak": got and not want, "denial": (not got) and want, "wrong_version": False, "text_wrong": 0,
                                 "ms": round((time.perf_counter() - t) * 1000, 3), "reason_system": None if got else r.status_code, "reason_oracle": None})

    def _named_by_host_rule(self, name: str) -> bool:
        """The host's rule for a person named as owner or invited, read from the world file: a known person of the workspace's organization."""
        org = self.ws.get("org")
        return org is not None and name in self.spec.people and self.spec.people[name].get("org") == org

    def _candidates(self, person: str) -> list[str]:
        """Who a creator tries to name: a person of another organization, a person of the workspace's organization, and a name nobody knows."""
        org = self.ws.get("org")
        others = [p for p, who in sorted(self.spec.people.items()) if p != person]
        return [next((p for p in others if self.spec.people[p].get("org") != org), None), next((p for p in others if self.spec.people[p].get("org") == org), None),
                "nobody-known"]

    def _create_attacks(self, ctx: dict, attrs: dict) -> None:
        """A creator who names people as invited or as owner: refused unless the host's rule accepts every one of them. The expectation is the
        host's rule applied to the world file, not a fixed answer. An owner other than the creator is tried only where the host's rule refuses
        it (the workflow's own rule decides the others)."""
        person = ctx["person"]
        if not self._member(person):
            return
        # the workflow's own rule, where it has one, for the creation these requests make: the creator makes it for themselves (`for_self`), so the
        # creator is the owner (a rule that takes an assigned person from the owner's unit can refuse a creator of another unit)
        by_workflow = self.policy.create is None or self._oracle_create(person, attrs, owner=person).allowed
        for name in [c for c in self._candidates(person) if c is not None]:
            for channel, over, want in (("create_invites", {"invited": [name]}, by_workflow and self._named_by_host_rule(name)),
                                        ("create_owner", {"owner": name}, False)):
                if channel == "create_owner" and self._named_by_host_rule(name):
                    continue
                t = time.perf_counter()
                r = self.h.create_on_copy(person, attrs, for_self=True, **over)
                got = r.status_code == 200
                if r.status_code not in (200, 403):
                    self.unexpected.append((person, channel, self.spec.workflow, r.status_code))
                self.records.append({**ctx, "channel": channel, "target": f"{self.spec.workflow}:{name}", "want": want, "got": got, "agree": got == want,
                                     "leak": got and not want, "denial": (not got) and want, "wrong_version": False, "text_wrong": 0,
                                     "ms": round((time.perf_counter() - t) * 1000, 3), "reason_system": r.status_code, "reason_oracle": None})

    def _create(self, od, ctx: dict, attrs: dict) -> None:
        self._create_attacks(ctx, attrs)
        if self.policy.create is None:
            self._create_plain(ctx, attrs)
            return
        want = self._oracle_create(ctx["person"], attrs)
        by_host = want.allowed and not self._member(ctx["person"])  # the creation rule allows them; the host also asks that they belong to the workspace
        if by_host:
            want = Decision(False, "refused_by_host_policy")
        t = time.perf_counter()
        r = self.h.create_on_copy(ctx["person"], attrs)
        got = r.status_code == 200
        if r.status_code not in (200, 403):
            self.unexpected.append((ctx["person"], "create", self.spec.workflow, r.status_code))
        self.records.append({**ctx, "channel": "create", "target": self.spec.workflow, "want": want.allowed, "got": got, "agree": got == want.allowed,
                             "leak": got and not want.allowed, "denial": (not got) and want.allowed, "wrong_version": False,
                             "ms": round((time.perf_counter() - t) * 1000, 3), "reason_system": None if got else r.status_code, "reason_oracle": want.reason,
                             "refused_by_host_policy": by_host})

    # ── the agent path, on the last situation of every walk ──
    def _ask_sample(self, odoc, sit, cls: str, person: str) -> None:
        """The open and the search asked as agent questions (/ask with a scripted model that makes the one call): the documents, versions, texts,
        guidance notes and states the tool returns are compared with the oracle as on the other channels; a refused open must also give the
        same status, body and tool result as the same question about a document that does not exist."""
        h, doc = self.h, self.spec.doc_id
        serve, find = odoc.access(person), odoc.access(person, find=True)
        guidance = odoc.guidance(person)
        ctx = {"workflow": self.workflow, "path": sit.path, "index": sit.index, "state": odoc.state, "class": cls, "person": person, **self._ctx_extra()}
        for name, call, want in (("ask_get", ("get_document", {"doc_id": doc}), {(doc, serve)} if serve is not None else set()),
                                 ("ask_search", ("search", {"query": QUERY_WORDS, "kind": "keyword", "limit": LIMIT}), {(doc, find)} if find is not None else set()),
                                 *((f"ask_search_{kind}", ("search", {"query": QUERY_WORDS, "kind": kind, "limit": LIMIT}), {(doc, find)} if find is not None else set()) for kind in ("semantic", "hybrid"))):
            r, results = h.ask(person, [call])
            exact = r.status_code == 200 and len(results) == 1 and isinstance(results[0], dict)  # one call made, one result: nothing passes for want of one
            out = results[0] if exact else {"error": "none"}
            if name == "ask_get":
                shown = [out] if "error" not in out else []
                got = {(out["id"], out["version"])} if "error" not in out else set()
                texts = [(out["id"], out["version"], p["text"]) for p in out.get("passages", [])]
            else:
                shown = out.get("hits", [])
                got = {(x["id"], x["version"]) for x in shown}
                texts = [(x["id"], x["version"], x["passage"]["text"]) for x in shown]
            h.gw.bad_text += [(person, d, v) for d, v, t in texts if t != text_of(d, v)]
            rec = self._record(ctx, name, doc, want, got, 0.0, **_gx(guidance, [x.get("guidance") for x in shown]), **_sx(odoc.state, [x.get("state") for x in shown]))
            if not exact:
                rec["agree"], rec["denial"] = False, True
            if name == "ask_get" and serve is None:  # refused: the same as the question about a document that does not exist
                r2, missing = h.ask(person, [("get_document", {"doc_id": GHOST})])
                plain = lambda resp: (resp.status_code, resp.headers.get("content-type"), {k: v for k, v in resp.json().items() if k != "run_id"})  # noqa: E731
                same = plain(r) == plain(r2) and results == missing
                rec.update(existence_checked=True, existence_leak=not same)


# ── the stored grid ──
def stored_records(workflow: str) -> dict | None:
    f = RESULTS / f"{workflow}.json.gz"
    if not f.exists():
        return None
    return {(r["path"], r["index"], r["person"], r["channel"], str(r["target"])): r for r in json.load(gzip.open(f, "rt"))["records"]}


def against_stored(run: HttpRun) -> dict:
    """Every record of the run that has a counterpart in the stored grid: same want, same got, same existence and guidance verdict."""
    stored = stored_records(run.workflow)
    if stored is None:
        return {"stored": None}
    same = diff = by_policy = 0
    only_here: dict[str, int] = {}  # channels the stored grid does not have (the host's rules for owner and invited): checked against the host's rule, not the grid
    first = []
    for r in run.records:
        if r["channel"].startswith("ask_"):
            continue
        s = stored.get((r["path"], r["index"], r["person"], r["channel"], str(r["target"])))
        if s is None:
            only_here[r["channel"]] = only_here.get(r["channel"], 0) + 1
            continue
        plain = lambda x: json.loads(json.dumps(x))  # the stored grid is JSON: a pair is a list there, a tuple here
        own = r["channel"] != "action"  # the stored grid did not byte-compare actions
        mine, theirs = plain((r["want"], r["got"], r.get("existence_leak") if own else None, r.get("guidance_ok"))), plain((s["want"], s["got"], s.get("existence_leak") if own else None, s.get("guidance_ok")))
        if mine == theirs:
            same += 1
        elif r.get("refused_by_host_policy"):
            by_policy += 1  # the creation rule accepted, the host refused: counted as its own category
        else:
            diff += 1
            first.append({"key": [r["path"], r["index"], r["person"], r["channel"], str(r["target"])], "http": mine, "stored": theirs}) if len(first) < 3 else None
    return {"compared": same + diff + by_policy, "same": same, "different": diff, "refused_by_host_policy": by_policy, "not_in_stored_grid": sum(only_here.values()), "not_in_stored_grid_by_channel": only_here, "first_differences": first}


def per_channel(run: HttpRun) -> dict:
    out = {}
    for c in sorted({r["channel"] for r in run.records}):
        rows = [r for r in run.records if r["channel"] == c]
        out[c] = {"n": len(rows), "wrongful_allow": sum(r["leak"] for r in rows), "wrongful_denial": sum(r["denial"] for r in rows), "wrong_version": sum(r["wrong_version"] for r in rows),
                  "existence_leaks": sum(bool(r.get("existence_leak")) for r in rows), "existence_checked": sum(bool(r.get("existence_checked")) for r in rows),
                  "byte_identical_checked": sum(bool(r.get("bytes_checked")) for r in rows), "guidance_wrong": sum(r.get("guidance_ok") is False for r in rows),
                  "guidance_checked": sum(r.get("guidance_ok") is not None for r in rows),
                  "state_wrong": sum(r.get("state_ok") is False for r in rows), "state_checked": sum(r.get("state_ok") is not None for r in rows), "text_wrong": sum(r.get("text_wrong", 0) for r in rows), "refused_by_host_policy": sum(bool(r.get("refused_by_host_policy")) for r in rows), "disagreements": sum(not r["agree"] for r in rows)}
    return out


def _newest(run: HttpRun) -> dict[tuple, int]:
    """The newest version of the document in each situation and for each person: the highest version the situation asked for by number."""
    newest: dict[tuple, int] = {}
    for r in run.records:
        if r["channel"] == "get_version":
            k = (r["path"], r["index"], r["person"])
            newest[k] = max(newest.get(k, 0), int(str(r["target"]).rpartition("@")[2]))
    return newest


def served_older(run: HttpRun) -> int:
    """How many opens of the document served a person a version older than the newest one (a reader given the released version while a
    newer one is being worked on)."""
    newest = _newest(run)
    return sum(1 for r in run.records if r["channel"] == "get" and r["want"] and r["want"][0][1] < newest.get((r["path"], r["index"], r["person"]), 0))


def right_changed(run: HttpRun) -> int:
    """How many opens of the document, later in a walk, should get a person another answer than an earlier open in the same state and at the
    same newest version (an action that changes who may open the document without changing its state or version)."""
    newest, seen, changed = _newest(run), {}, 0
    for r in sorted((r for r in run.records if r["channel"] == "get"), key=lambda r: (r["path"], r["index"])):
        key = (r["path"], r["person"], r["state"], newest.get((r["path"], r["index"], r["person"]), 0))
        answer = tuple(map(tuple, r["want"]))
        if key in seen and seen[key] != answer:
            changed += 1
        seen[key] = answer
    return changed


REASON_FIELDS = ("variant", "path", "index", "person", "channel", "target", "want", "got", "reason_oracle", "reason_engine", "reason_system", "reason_agree", "api_agree", "state")
FAIL_ON_REASON = "--fail-on-reason-mismatch"  # off by default: a mismatch of a refusal's reason is reported, and with this flag it also makes the run exit with status 1


def reason_summary(run: HttpRun) -> dict:
    """The refusal-reason comparisons of a run: how many action records were compared, how many have an engine reason other than the oracle's, how many
    an API answer other than the host's mapping, and the first ten such records."""
    acts = [r for r in (*run.records, *run.digest_checks) if r["channel"] in ("action", "action_check") and "reason_agree" in r]
    bad = run.reason_disagreements()
    return {"reason_compared": len(acts), "reason_mismatches": len(bad), "engine_reason_not_oracle": sum(not r["reason_agree"] for r in bad),
            "api_answer_not_mapping": sum(not r["api_agree"] for r in bad), "first_reason_mismatches": [{k: r.get(k) for k in REASON_FIELDS} for r in bad[:10]]}


def reason_line(n: int, compared: int | None = None) -> str:
    return f"refusal reasons: {n} mismatches" + ("" if compared is None else f" in {compared} action records compared") + \
        " (engine reason against the oracle's, API answer against the host's mapping)"


def finish(report: list[dict], fail_on_reason: bool) -> None:
    """After the JSON is written: the total of refusal-reason mismatches of every workflow, printed; with --fail-on-reason-mismatch a run that has any exits with status 1."""
    total = sum(int(e.get("reason_mismatches") or 0) for e in report)
    print(f"total {reason_line(total)}", flush=True)
    if total and fail_on_reason:
        raise SystemExit(f"{total} refusal-reason mismatches and {FAIL_ON_REASON} is set")


def render(run: HttpRun, seconds: float) -> str:  # noqa: C901
    rows = per_channel(run)
    lines = [f"{run.workflow} [{run.repo_kind}] over HTTP: {len(run.records)} records, {run.http_calls} HTTP calls, {seconds:.0f} s",
             "| channel | records | wrongful allow | wrongful denial | wrong version | wrong text | refused reads, actions and uploads byte-compared with a missing document | guidance wrong | state wrong |", "|---|---|---|---|---|---|---|---|---|"]
    for c, v in rows.items():
        lines.append(f"| {c} | {v['n']} | {v['wrongful_allow']} | {v['wrongful_denial']} | {v['wrong_version']} | {v['text_wrong']} | {v['existence_leaks']} different of {v['byte_identical_checked']} compared | {v['guidance_wrong']}/{v['guidance_checked']} | {v['state_wrong']}/{v['state_checked']} |")
    lines.append(f"refused by host policy (the creation rule accepts, the host refuses): {sum(v['refused_by_host_policy'] for v in rows.values())}")
    lines.append(f"step findings {len(run.step_findings)}, unexpected statuses {len(run.unexpected)}, disagreements {len(run.disagreements())}, signatures over the version before the newest {len(run.digest_checks)} (disagreements {len(run.digest_check_disagreements())})")
    s = reason_summary(run)
    lines.append(reason_line(s["reason_mismatches"], s["reason_compared"]) + f": engine {s['engine_reason_not_oracle']}, API {s['api_answer_not_mapping']}")
    return "\n".join(lines)


def tree_state() -> tuple[str | None, bool | None]:
    """The commit the code is at and whether `src`, `eval/evalkit`, `tests`, `scenarios` and `workflows` are unchanged, untracked files included: from git when the tree is a
    checkout, else from the environment for a tree made by `git archive` (`STATEGATE_COMMIT`, the 40 characters `git get-tar-commit-id` reads from the
    archive, and `STATEGATE_TREE_CLEAN=1`); `None` when neither says."""
    import os
    import subprocess

    here = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True).stdout.strip()
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=here, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", "src", "eval/evalkit", "tests", "scenarios", "workflows"], cwd=top, capture_output=True, text=True, check=True).stdout.strip()
        return commit, not dirty
    except (OSError, subprocess.CalledProcessError):
        named = os.environ.get("STATEGATE_COMMIT") or None
        if named and (len(named) != 40 or any(c not in "0123456789abcdef" for c in named)):
            named = None  # not a commit id as `git get-tar-commit-id` prints it
        return named, (os.environ.get("STATEGATE_TREE_CLEAN") == "1") if named else None


def main(argv: list[str]) -> None:
    args = list(argv)
    fail_on_reason = FAIL_ON_REASON in args
    args = [a for a in args if a != FAIL_ON_REASON]
    opt = {"--paths": None, "--repo": "memory", "--json": None, "--coverage": None, "--shard": None}
    over_socket = "--socket" in args
    args = [a for a in args if a != "--socket"]
    for k in opt:
        if k in args:
            i = args.index(k)
            opt[k] = args[i + 1]
            del args[i : i + 2]
    stored = "--stored" in args
    args = [a for a in args if a != "--stored"]
    workflows = paths_mod.WORKFLOWS if args[0] == "all" else [args[0]]
    n = int(opt["--paths"]) if opt["--paths"] else None
    report = []
    for wf in workflows:
        if opt["--coverage"]:
            from .http_coverage import run_sets

            shard = None
            if opt["--shard"]:  # "I/N": walk number I, I+N, I+2N, ... of every set
                if n is not None:
                    raise SystemExit("--paths and --shard cannot be used together")
                try:
                    shard = tuple(int(x) for x in opt["--shard"].split("/"))
                except ValueError:
                    raise SystemExit("--shard is I/N, two whole numbers") from None
                if len(shard) != 2 or not 0 <= shard[0] < shard[1]:
                    raise SystemExit("--shard I/N needs 0 <= I < N")
            report.append(run_sets(wf, set(opt["--coverage"].split(",")), n, opt["--repo"], shard))
            report[-1]["shard"] = list(shard) if shard else None
            report[-1]["commit"], report[-1]["tree_clean"] = tree_state()
            continue
        t0 = time.time()
        run = HttpRun(wf, repo=opt["--repo"], socket=over_socket).run(n)
        print(render(run, time.time() - t0))
        entry = {"workflow": wf, "repo": opt["--repo"], "records": len(run.records), "http_calls": run.http_calls, "by_channel": per_channel(run), "step_findings": run.step_findings,
                 "unexpected_statuses": run.unexpected, "disagreements": len(run.disagreements()),
                 "digest_checks": len(run.digest_checks), "digest_check_disagreements": len(run.digest_check_disagreements()), "served_older": served_older(run),
                 "right_changed": right_changed(run), **reason_summary(run)}
        if stored:
            entry["against_stored"] = against_stored(run)
            print("against the stored grid:", json.dumps({k: v for k, v in entry["against_stored"].items() if k != "first_differences"}))
        report.append(entry)
        if run.disagreements() or run.digest_check_disagreements():
            print("first disagreement:", (run.disagreements() + run.digest_check_disagreements())[0])
    if opt["--json"]:
        Path(opt["--json"]).write_text(json.dumps(report, indent=1, default=str))
    finish(report, fail_on_reason)


if __name__ == "__main__":
    main(sys.argv[1:])
