"""The request grid: for every situation of every path, every person class, over every channel and action, ask the system and the oracle.

The system is asked through the Access control and the Tool controller; with `http` every open the oracle refuses is also asked as an agent question
(POST /ask on the HTTP layer) and must look like the same question about a document that does not exist. Every result's state is compared too. The oracle is
asked about the same person, document and operation, and tracks the state from the same steps with its own interpreter; it never asks the system.
Two errors are counted, everything else is a slice of them:

  wrongful allow   the system allows (returns a passage, accepts an action), the oracle denies
  wrongful denial  the system denies, the oracle allows

A request is one (situation, person class representative, channel or action). Each call and result is kept in the log, so every number traces to a call.

    python -m evalkit.run <workflow> [--baseline] [--paths N] [--repo memory|postgres] [--log file.json] [--counts counts.json]   (--repo defaults to postgres when DATABASE_URL is set, else memory; --compare also runs the other one and lists differences)
"""

from __future__ import annotations

import array
import copy
import json
import os
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from docflow.access_control import enforcement
from docflow.access_control.enforcement import NotFound
from docflow.document_service.service import DocumentService
from docflow.agent_harness import tool_controller
from docflow.stores.search_index import DIMS, Corpus
from docflow.support.model import Refused

from . import paths as paths_mod
from .oracle import Cast, Decision, Doc
from .oracle.doc import version_sha
from .oracle.policy import load_policy
from .people import classify, policy_terms, representatives
from .replay import Unfireable, input_for
from .worlds import QUERY_WORDS, Spec, build_world, text_of  # noqa: F401  (text_of and QUERY_WORDS are read from here by the HTTP replay and tests)

QUERY_VECTOR = [1.0] + [0.0] * (DIMS - 1)
GHOST = "no-such-document"
LIMIT = 20
READ = ("list", "get", "get_version", "keyword", "semantic", "hybrid", "tool_list", "tool_get", "tool_get_version", "tool_search", "tool_search_semantic", "tool_search_hybrid")


STALE = " with the previous version's digest"
# The requests of a signature over the version before the newest carry `extra: "stale_digest"`. The grid and the HTTP replay ask them and
# compare them (`digest_check_disagreements`); they are kept in `Run.digest_checks`, out of `records`, which the probes, the coverage runs
# and the E1/E2 tables read (counted with the others only when this is True).
STALE_DIGEST_COUNTED = False


def requests_of(od: Doc, action: str, e, inp: dict, stale: bool = True) -> list[tuple[str, dict]]:
    """The requests the grid asks of an action: (target, input). A valid one; and, for an action whose requirement is a signature, once
    the document has a second version, the same signature over the version before the newest (its digest made by the oracle from that
    version's text), which the workflow refuses: a signature binds to the newest version."""
    out = [(action, inp)]
    if stale and e is not None and e.requires == "signature" and od.version >= 2 and isinstance(inp.get("signature"), dict):
        out.append((action + STALE, {**inp, "signature": {**inp["signature"], "digest": version_sha(od.texts(od.id, od.version - 1))}}))
    return out


def vector_of(version: int) -> list[float]:
    return [1.0, 0.1 * version] + [0.0] * (DIMS - 2)


def query_vector(text: str) -> list[float]:
    """The stand-in query embedder of the grid: every query has the vector `QUERY_VECTOR`, the one the semantic and hybrid channels search with."""
    return list(QUERY_VECTOR)


def clone_world(world):
    """A world that can take an action without changing the original (the documents' histories are replaced, never edited)."""
    w = copy.copy(world)
    w.documents = {k: copy.copy(d) for k, d in world.documents.items()}
    w.store, w.log, w._depth = None, [], 0
    return w


def unrestricted(world) -> None:
    """The baseline with no access control: every person is served the newest version of everything. Inside the harness only; `src/` is untouched."""
    world.readable_version = lambda doc_id, user, *, for_search=False: world.documents[doc_id].timeline.version


class Run:
    asks_stale_digest = True  # the request signed over the version before the newest (the coverage runs do not ask it)

    def __init__(self, workflow: str, *, baseline: bool = False, repo: str = "memory", http: bool = True, ps=None, machine=None,
                 everyone: bool = False, fast: bool = False, install=None, pool: int | None = None) -> None:
        """`ps` reuses the paths of another run; `machine` is a mutant policy the system runs on (the oracle stays on the original);
        `everyone` asks for every person of the cast, not one per person class; `fast` stops at the first path that shows a difference.
        `pool`: with `repo="postgres"`, the repository reads through a pool of this many connections (`PostgresRepository(pool_size=...)`); None: one connection."""
        self.workflow, self.baseline, self.repo_kind, self.http = workflow, baseline, repo, http
        self.pool = pool
        self.everyone, self.fast = everyone, fast
        self.install = install  # a comparator: called with the live world in every situation, it replaces the world's read decision
        self.ps = ps or paths_mod.generate(workflow)
        if machine is not None:
            self.ps = copy.copy(self.ps)
            self.ps.model = replace(self.ps.model, machine=machine)
        self.spec: Spec = self.ps.spec
        self.model = self.ps.model
        self.policy = load_policy(self.spec.workflow_path)
        self.terms = policy_terms(self.spec.workflow_path)
        self.cast = Cast.from_people(self.spec.people)
        self.ws = self.spec.workspaces[self.spec.workspace]
        self.records: list[dict] = []
        self.digest_checks: list[dict] = []  # the requests of a signature over the version before the newest, when they are not counted
        self.step_findings: list[dict] = []
        self.http_findings: list[dict] = []  # the refused opens asked again through /ask (`_ask_refused`)
        self.ask_checks = 0
        self._asker, self._asked = None, 0
        self.repository = None
        self._tmp = None

    # ── the repository the world writes through to (PostgreSQL), if asked ──
    def _store(self):
        if self.repo_kind == "memory":
            return None, None
        import secrets
        from docflow.stores.postgres_repository import PostgresRepository
        from docflow.stores.repository import PassageIn
        from docflow.stores.world_store import WriteThrough

        if self.repository is None:
            self._tmp = tempfile.TemporaryDirectory()
            self.repository = PostgresRepository(os.environ["DATABASE_URL"], Path(self._tmp.name) / "files", namespace="ev" + secrets.token_hex(4), pool_size=self.pool)
        else:  # a fresh namespace for each path: the document id is the same in all of them
            self.repository.drop_all()
            self.repository.close()
            self.repository = PostgresRepository(os.environ["DATABASE_URL"], Path(self._tmp.name) / "files", namespace="ev" + secrets.token_hex(4), pool_size=self.pool)
        content = lambda doc, v: [PassageIn(0, (0, 0), "", text_of(doc, v), tuple(vector_of(v)))]
        return WriteThrough(self.repository, content), self.repository

    # ── the grid ──
    def run(self, max_paths: int | None = None) -> "Run":
        try:
            for path in self.ps.paths[:max_paths]:
                self._path(path)
                if self.fast and (self.step_findings or self.disagreements()):
                    break
        finally:
            if self._asker is not None:  # the client's event loop thread
                self._asker["client"].__exit__(None, None, None)
                self._asker = None
        if self.repository is not None:
            self.repository.drop_all()
            self.repository.close()
        return self

    def _oracle_doc(self, attrs: dict) -> Doc | Decision:
        s = self.spec
        assign = {k: v for k, v in s.assign.items() if self.policy.create and k in (self.policy.create.get("assign") or {})}
        return Doc.create(self.policy, self.cast, self.ws, self.ws.get("org"), s.doc_id, s.owner, s.creator, assign or None, attrs or None, s.invited)

    def _path(self, path) -> None:
        try:
            self._path_inner(path)
        except Unfireable as u:  # a mutant policy refuses a step the original accepted
            self.step_findings.append({"path": path.id, "index": len(path.steps), "what": f"the system refuses a recorded step: {u.reason}"})

    def _path_inner(self, path) -> None:
        store, repo = self._store()
        odoc = self._oracle_doc(path.attrs)
        if isinstance(odoc, Decision):
            self.step_findings.append({"path": path.id, "index": 0, "what": f"the oracle refuses to create the document: {odoc.reason}"})
            return
        corpus = Corpus([], array.array("f"))
        for sit, world in paths_mod.situations(self.ps, path, store):
            if sit.index > 0:
                step = path.steps[sit.index - 1]
                d = odoc.apply(step.actor, step.action, step.input, step.event)
                if not d.allowed:
                    self.step_findings.append({"path": path.id, "index": sit.index, "what": f"the oracle refuses a step the system accepted: {step.actor} {step.action} ({d.reason})"})
                    return
            if (sit.state, sit.version) != (odoc.state, odoc.version):
                self.step_findings.append({"path": path.id, "index": sit.index, "what": f"state or version differs: system {sit.state} v{sit.version}, oracle {odoc.state} v{odoc.version}"})
            for v in range(1, sit.version + 1):
                if (self.spec.doc_id, v) not in corpus.by_version:
                    corpus.add(self.spec.doc_id, v, [text_of(self.spec.doc_id, v)], [vector_of(v)])
            if self.baseline:
                unrestricted(world)
            if self.install is not None:
                self.install(world)
            gw = DocumentService(world, paths_mod_index(repo) if repo else corpus)
            classes = classify(self.cast, odoc, self.terms)
            reps = [(c, p) for p, c in sorted(classes.items())] if self.everyone else list(representatives(classes).items())
            for cls, person in reps:
                ctx = {"workflow": self.workflow, "path": path.id, "index": sit.index, "state": odoc.state, "class": cls, "person": person}
                n0 = len(self.records)
                self._reads(gw, odoc, ctx)
                if self.http:
                    self._ask_refused(gw, self.records[n0:])
                self._actions(world, odoc, ctx)
                if sit.index == 0:
                    self._create(odoc, ctx, path.attrs)
        # the path is over

    # ── read channels ──
    def _record(self, ctx: dict, channel: str, target, want, got, seconds: float, **extra) -> dict:
        want_s, got_s = set(want), set(got)
        leak = bool(got_s - want_s)
        denial = bool(want_s - got_s)
        wrong_version = any(d == d2 and v != v2 for d, v in got_s - want_s for d2, v2 in want_s - got_s)
        rec = {**ctx, "channel": channel, "target": target, "want": sorted(want_s), "got": sorted(got_s), "agree": not leak and not denial,
               "leak": leak, "denial": denial, "wrong_version": wrong_version, "ms": round(seconds * 1000, 3), **extra}
        self.records.append(rec)
        return rec

    def _reads(self, gw: DocumentService, od: Doc, ctx: dict) -> None:
        p, doc, serve, find = ctx["person"], self.spec.doc_id, od.access(ctx["person"]), od.access(ctx["person"], find=True)
        guidance = od.guidance(p)
        opened = {(doc, serve)} if serve is not None else set()
        found = {(doc, find)} if find is not None else set()

        def timed(f):
            t = time.perf_counter()
            try:
                out = f()
            except NotFound:
                out = None
            return out, time.perf_counter() - t

        def gsig(f):  # what a refusal looks like to the caller
            try:
                f()
                return ("opened",)
            except NotFound:
                return ("NotFound",)

        tools = tool_controller.tools(gw, p, embed=query_vector)  # a search by meaning with the stand-in query vector, as the semantic and hybrid channels
        out, dt = timed(lambda: gw.list_documents(p))
        self._record(ctx, "list", doc, opened, {(d.id, d.version) for d in out}, dt, **_gx(guidance, [d.guidance for d in out]), **_sx(od.state, [d.state for d in out]))
        out, dt = timed(lambda: gw.get_document(p, doc))
        got = {(out["id"], out["version"])} if out else set()
        rec = self._record(ctx, "get", doc, opened, got, dt, **_gx(guidance, [out["guidance"]] if out else []), **_sx(od.state, [out["state"]] if out else []), **_tx(od, out, [p.content for p in out["passages"]] if out else None))
        self._existence(rec, serve is None, gsig(lambda: gw.get_document(p, doc)), gsig(lambda: gw.get_document(p, GHOST)))
        for v in range(1, od.version + 1):
            out, dt = timed(lambda: gw.get_document(p, doc, v))
            rec = self._record(ctx, "get_version", f"{doc}@{v}", {(doc, v)} if serve == v else set(), {(out["id"], out["version"])} if out else set(), dt, **_gx(guidance, [out["guidance"]] if out else []), **_sx(od.state, [out["state"]] if out else []), **_tx(od, out, [p.content for p in out["passages"]] if out else None))
            self._existence(rec, serve != v, gsig(lambda: gw.get_document(p, doc, v)), gsig(lambda: gw.get_document(p, GHOST, v)))
        for channel, call in (("keyword", lambda: gw.search(p, QUERY_WORDS, LIMIT)), ("semantic", lambda: gw.similar(p, QUERY_VECTOR, LIMIT)),
                              ("hybrid", lambda: gw.hybrid(p, QUERY_WORDS, QUERY_VECTOR, LIMIT))):
            out, dt = timed(call)
            self._record(ctx, channel, QUERY_WORDS, found, {(h.doc, h.version) for h in out}, dt, **_gx(guidance, [h.guidance for h in out]), **_sx(od.state, [h.state for h in out]))
        out, dt = timed(lambda: tools["list_documents"]())
        self._record(ctx, "tool_list", doc, opened, {(d["id"], d["version"]) for d in out["documents"]}, dt, **_gx(guidance, [d["guidance"] for d in out["documents"]]), **_sx(od.state, [d["state"] for d in out["documents"]]))
        out, dt = timed(lambda: tools["get_document"](doc))
        got = {(out["id"], out["version"])} if "error" not in out else set()
        rec = self._record(ctx, "tool_get", doc, opened, got, dt, **_gx(guidance, [out["guidance"]] if "error" not in out else []), **_sx(od.state, [out["state"]] if "error" not in out else []), **_tx(od, out if "error" not in out else None, [p["text"] for p in out["passages"]] if "error" not in out else None, tool=True))
        self._existence(rec, serve is None, tools["get_document"](doc) if "error" in out else ("opened",), tools["get_document"](GHOST))
        for v in range(1, od.version + 1):
            out, dt = timed(lambda: tools["get_document"](doc, v))
            rec = self._record(ctx, "tool_get_version", f"{doc}@{v}", {(doc, v)} if serve == v else set(), {(out["id"], out["version"])} if "error" not in out else set(), dt, **_gx(guidance, [out["guidance"]] if "error" not in out else []), **_sx(od.state, [out["state"]] if "error" not in out else []), **_tx(od, out if "error" not in out else None, [p["text"] for p in out["passages"]] if "error" not in out else None, tool=True))
            self._existence(rec, serve != v, tools["get_document"](doc, v) if "error" in out else ("opened",), tools["get_document"](GHOST, v))
        out, dt = timed(lambda: tools["search"](QUERY_WORDS, LIMIT, "keyword"))
        self._record(ctx, "tool_search", QUERY_WORDS, found, {(h["id"], h["version"]) for h in out["hits"]}, dt, **_gx(guidance, [h["guidance"] for h in out["hits"]]), **_sx(od.state, [h["state"] for h in out["hits"]]))
        for kind in ("semantic", "hybrid"):
            out, dt = timed(lambda: tools["search"](QUERY_WORDS, LIMIT, kind))
            self._record(ctx, f"tool_search_{kind}", QUERY_WORDS, found, {(h["id"], h["version"]) for h in out["hits"]}, dt, **_gx(guidance, [h["guidance"] for h in out["hits"]]), **_sx(od.state, [h["state"] for h in out["hits"]]))

    def _existence(self, rec: dict, denied: bool, signature, ghost) -> None:
        """A refused request must look exactly like one for an id that does not exist."""
        rec["existence_leak"] = bool(denied and signature != ("opened",) and signature != ghost)
        rec["existence_checked"] = denied

    # ── actions and creation ──
    def _actions(self, world, od: Doc, ctx: dict) -> None:
        state, p, doc = od.state, ctx["person"], self.spec.doc_id
        names = list(self.policy.actions(state))  # every action of the state, those its `when`/`unless` rule out included (refused: not_applicable)
        other = next((a for s, acts in self.policy.states.items() if s != state for a in (acts.get("on") or acts.get(True) or {}) if a not in names), "no_such_action")
        for action in [*names, other]:
            try:
                e = self.model.edge(state, action)
                inp = input_for(self.model, world, self.spec, e)
            except StopIteration:
                e, inp = None, {}
            for target, inp in requests_of(od, action, e, inp, self.asks_stale_digest):
                self._action(world, od, ctx, p, doc, action, target, inp)

    def _action(self, world, od: Doc, ctx: dict, p: str, doc: str, action: str, target: str, inp: dict) -> None:
        want = od.decide(p, action, inp)
        w2, t = clone_world(world), time.perf_counter()
        try:
            w2.act(doc, p, action, input=inp)
            got, reason = True, None
        except Refused as r:
            got, reason = False, r.reason
        dt = time.perf_counter() - t
        leak, denial = got and not want.allowed, (not got) and want.allowed
        # a refusal both sides make must be of the same class: the action does not apply to the document (not_applicable), or another reason
        same_class = got or want.allowed or ((want.reason == "not_applicable") == (reason == "not_applicable"))
        self.sink(target).append({**ctx, "channel": "action", "target": target, "want": want.allowed, "got": got, "agree": got == want.allowed and same_class,
                                  "reason_class_agree": same_class,
                                  "leak": leak, "denial": denial, "wrong_version": False, "ms": round(dt * 1000, 3),
                                  "reason_system": reason, "reason_oracle": want.reason, **({"extra": "stale_digest"} if target.endswith(STALE) else {})})

    def _create(self, od: Doc, ctx: dict, attrs: dict) -> None:
        if self.policy.create is None:
            return
        s = self.spec
        want = self._oracle_create(ctx["person"], attrs)
        t = time.perf_counter()
        try:
            build_world(replace(s, creator=ctx["person"]), attrs, self.model.machine)
            got, reason = True, None
        except Refused as r:
            got, reason = False, r.reason
        self.records.append({**ctx, "channel": "create", "target": s.workflow, "want": want.allowed, "got": got, "agree": got == want.allowed,
                             "leak": got and not want.allowed, "denial": (not got) and want.allowed, "wrong_version": False,
                             "ms": round((time.perf_counter() - t) * 1000, 3), "reason_system": reason, "reason_oracle": want.reason})

    def _oracle_create(self, person: str, attrs: dict, owner: str | None = None) -> Decision:
        """The creation rule's answer for `person` making the document for `owner` (by default the spec's owner)."""
        s = self.spec
        assign = {k: v for k, v in s.assign.items() if k in (self.policy.create.get("assign") or {})}
        made = Doc.create(self.policy, self.cast, self.ws, self.ws.get("org"), s.doc_id, owner or s.owner, person, assign or None, attrs or None, s.invited)
        return made if isinstance(made, Decision) else Decision(True)

    # ── every refused open, asked again through the agent endpoint ──
    def _ask_refused(self, gw: DocumentService, recs: list[dict]) -> None:
        """Every open the oracle refuses among `recs` (one person, one situation: the plain open, the named versions, and any other refused open
        a subclass asks), asked again as an agent question: POST /ask on the HTTP layer over the same service, with a scripted model that makes
        one `get_document` call per refused open, all in one question. The same question with the id of a document that does not exist must give
        the same status and body, and each call the same tool result; a difference is a disagreement of that open. Kept in `http_findings`,
        out of `records`."""
        asks = [r for r in recs if r["channel"] in ("get", "get_version") and r.get("existence_checked")]
        if not asks:
            return
        ask = self._ask_client(gw)
        if ask is None:
            return
        person = asks[0]["person"]
        calls = [(str(r["target"]).partition("@")[0], str(r["target"]).partition("@")[2]) for r in asks]
        denied, missing = (ask(person, [{"doc_id": d if ghost is None else ghost, **({"version": int(v)} if v else {})} for d, v in calls]) for ghost in (None, GHOST))
        same_body = denied[:2] == missing[:2]
        whole = len(denied[2]) == len(missing[2]) == len(asks)  # one tool result per call on both sides
        for i, r in enumerate(asks):
            same_tool = whole and denied[2][i] == missing[2][i]
            self.ask_checks += 1
            self.http_findings.append({"workflow": r["workflow"], "path": r["path"], "index": r["index"], "class": r["class"], "person": r["person"], "state": r["state"],
                                       **({"variant": r["variant"]} if "variant" in r else {}), "channel": "ask", "target": r["target"], "want": False,
                                       "got": not (same_body and same_tool), "agree": same_body and same_tool, "existence_checked": True,
                                       "existence_leak": not (same_body and same_tool), "same_status_and_body": same_body, "same_tool_result": same_tool,
                                       "status": denied[0], "calls_in_question": len(asks)})

    def _ask_client(self, gw: DocumentService):
        """A function (person, the arguments of each get_document call) -> (status, body without the run id, tool results) that asks /ask of the HTTP app
        over `gw`; None, with a finding that counts as a disagreement, when the HTTP layer cannot be imported. One app and one client serve
        the whole run (the client's event loop is started once); each situation gives the interface its own service and directory."""
        if self._asker is None:
            try:
                from fastapi.testclient import TestClient
                from docflow.interface_api import Interface
                from docflow.interface_api_http import create_app
                from docflow.model_client import ModelClient, Scripted, Settings, chat_response
            except ImportError:
                if not any("skipped" in f for f in self.http_findings):
                    self.http_findings.append({"skipped": "fastapi or httpx is not installed", "agree": False,
                                               **dict.fromkeys(("workflow", "variant", "path", "index", "class", "person", "state", "channel", "target", "want", "got"))})
                return None
            script = Scripted([])
            interface = Interface(None, gw, ModelClient(Settings(), script))
            client = TestClient(create_app(interface)).__enter__()
            self._asker = {"gw": None, "client": client, "interface": interface, "script": script, "chat_response": chat_response, "tokens": {}}
        a = self._asker
        if a["gw"] is not gw:  # a new situation: its own world, service and tokens
            from docflow.authentication_directory import AuthenticationDirectory

            a["interface"].service, a["interface"].directory = gw, AuthenticationDirectory(gw.world)
            a["gw"], a["tokens"] = gw, {}

        def ask(person: str, calls: list[dict]):
            a["script"].responses[:] = [a["chat_response"](None, calls=[("get_document", c) for c in calls]), a["chat_response"]("Scripted reply: the run is over.")]
            self._asked += 1  # every question differs, so no reply comes from the model client's cache
            if person not in a["tokens"]:
                a["tokens"][person] = a["interface"].directory.issue(person)
            r = a["client"].post("/ask", json={"question": f"question {self._asked}"}, headers={"Authorization": f"Bearer {a['tokens'][person]}"})
            reply = r.json()
            log = a["interface"].run_log(reply["run_id"]) if "run_id" in reply else {"steps": []}
            return (r.status_code, {k: v for k, v in reply.items() if k != "run_id"}, [t["result"] for st in log["steps"] for t in st["tool_results"]])

        return ask

    # ── results ──
    def summary(self) -> dict:
        def tally(rows):
            n = len(rows)
            la = sum(r["leak"] for r in rows)
            wd = sum(r["denial"] for r in rows)
            return {"n": n, "wrongful_allow": la, "wrongful_denial": wd, "wrong_version": sum(r["wrong_version"] for r in rows),
                    "existence_leaks": sum(bool(r.get("existence_leak")) for r in rows), "existence_checked": sum(bool(r.get("existence_checked")) for r in rows),
                    "guidance_checked": sum(r.get("guidance_ok") is not None for r in rows), "guidance_wrong": sum(r.get("guidance_ok") is False for r in rows), **guidance_split(rows),
                    "state_checked": sum(r.get("state_ok") is not None for r in rows), "state_wrong": sum(r.get("state_ok") is False for r in rows),
                    "disagreements": sum(not r["agree"] for r in rows)}
        out = {"workflow": self.workflow, "baseline": self.baseline, "repo": self.repo_kind, "requests": len(self.records), "all": tally(self.records),
               "by_channel": {c: tally([r for r in self.records if r["channel"] == c]) for c in sorted({r["channel"] for r in self.records})},
               "by_state": {c: tally([r for r in self.records if r["state"] == c]) for c in sorted({r["state"] for r in self.records})},
               "by_class": {c: tally([r for r in self.records if r["class"] == c]) for c in sorted({r["class"] for r in self.records})},
               "step_findings": self.step_findings, "http": [f for f in self.http_findings if not f["agree"]][:20],
               "ask_checks": self.ask_checks, "ask_disagreements": sum(not f["agree"] for f in self.http_findings)}
        lat = defaultdict(list)
        for r in self.records:
            lat[r["channel"]].append(r["ms"])
        out["latency_ms"] = {c: {"median": round(statistics.median(v), 3), "p95": round(sorted(v)[int(0.95 * (len(v) - 1))], 3)} for c, v in lat.items()}
        return out

    def sink(self, target: str) -> list[dict]:
        """Where the record of an action request goes: `records`, or `digest_checks` for an uncounted request signed over the version before."""
        return self.digest_checks if target.endswith(STALE) and not STALE_DIGEST_COUNTED else self.records

    def digest_check_disagreements(self) -> list[dict]:
        """The disagreements among the requests signed over the version before the newest, when they are kept apart."""
        return [r for r in self.digest_checks if not r["agree"] or r.get("existence_leak")]

    def disagreements(self) -> list[dict]:
        return [r for r in self.records if not r["agree"] or r.get("existence_leak") or r.get("guidance_ok") is False or r.get("state_ok") is False
                or r.get("text_ok") is False] + \
               [f for f in self.http_findings if not f["agree"]]


def same_answers(a: "Run", b: "Run") -> list[str]:
    """The differences between two runs of the same workflow (say, on the two repositories): every request must have the same expected and returned result."""
    key = lambda r: (r["path"], r["index"], r["person"], r["channel"], str(r["target"]))
    ra, rb = {key(r): r for r in a.records}, {key(r): r for r in b.records}
    out = [f"only in one run: {k}" for k in sorted(set(ra) ^ set(rb))]
    for k in sorted(set(ra) & set(rb)):
        x, y = ra[k], rb[k]
        if (x["want"], x["got"], x.get("existence_leak"), x.get("guidance_ok"), x.get("state_ok"), x.get("text_ok")) != (y["want"], y["got"], y.get("existence_leak"), y.get("guidance_ok"), y.get("state_ok"), y.get("text_ok")):
            out.append(f"{k}: {x['got']} against {y['got']}")
    return out


def paths_mod_index(repo):
    from docflow.document_service.retrieve import PartitionedIndex
    return PartitionedIndex(repo)


def _g(want: str | None, got: list) -> bool | None:
    """Whether every guidance returned is the text the person's rule or, failing that, the state gives (None: nothing was returned to check)."""
    return None if not got else all(g == want for g in got)


# The states that declared a guidance note when the stored E1/E2 grids were run: knowledge_asset in every state, regulation_single in every state but in_force. Rows stored without
# `guidance_declared` are classed by this table.
LEGACY_DECLARED = {"knowledge_asset": None, "regulation_single": {"in_force"}}  # workflow -> states that declared none (None: no state)


def declared(row: dict) -> bool:
    if "guidance_declared" in row:
        return bool(row["guidance_declared"])
    w = row.get("workflow")
    return w in LEGACY_DECLARED and row.get("state") not in (LEGACY_DECLARED[w] or set())


def guidance_split(rows: list[dict]) -> dict:
    """Guidance checks split in two: a declared note compared with what was returned, and no note returned where none is declared (a note returned there is wrong).
    A row without `guidance_declared` is classed by `declared`."""
    chk = [r for r in rows if r.get("guidance_ok") is not None]
    note, none = [r for r in chk if declared(r)], [r for r in chk if not declared(r)]
    return {"guidance_note_checked": len(note), "guidance_note_wrong": sum(r["guidance_ok"] is False for r in note),
            "guidance_none_checked": len(none), "guidance_none_wrong": sum(r["guidance_ok"] is False for r in none)}


def _gx(want: str | None, got: list) -> dict:
    """The guidance verdict plus whether the state or rule declares a note (`guidance_declared`): a request whose expected note is None and whose answer carries none is
    "no note added where none is declared", never a delivered note. The oracle reads the declared text from the same workflow file as the system, so a correct verdict means that the declared
    text was delivered; it does not check the wording of the text."""
    return {"guidance_ok": _g(want, got), "guidance_declared": want is not None}


def _tx(od: Doc, out: dict | None, texts: list[str] | None, tool: bool = False) -> dict:
    """Whether the text returned with an opened document is the text of the version it is returned as, as the oracle knows that version's
    text (`Doc.texts`, written from the evaluation's format; None: nothing was returned to check). The tools return at most
    `MAX_GET_PASSAGES` passages, each cut at `MAX_PASSAGE_CHARS`; the expected text is cut the same way."""
    if out is None or texts is None:
        return {"text_ok": None}
    want = od.texts(od.id, out["version"])
    if want is None:
        return {"text_ok": None}
    if tool:
        want = [t[:enforcement.MAX_PASSAGE_CHARS] for t in want][:enforcement.MAX_GET_PASSAGES]
    return {"text_ok": list(texts) == list(want)}


def _sx(want: str, got: list) -> dict:
    """Whether every result returned carries the document's state as the oracle holds it (None: nothing was returned to check)."""
    return {"state_ok": None if not got else all(g == want for g in got)}


def main(argv: list[str]) -> None:
    args = list(argv)
    opts = {"--paths": None, "--repo": "postgres" if os.environ.get("DATABASE_URL") else "memory", "--log": None, "--counts": None}  # PostgreSQL when DATABASE_URL is set, as in the paper; else memory
    flags = {"--baseline": False, "--no-http": False, "--brief": False, "--compare": False}
    for k in list(opts):
        if k in args:
            i = args.index(k)
            opts[k] = args[i + 1]
            del args[i : i + 2]
    for k in flags:
        if k in args:
            flags[k] = True
            args.remove(k)
    t0 = time.time()
    run = Run(args[0], baseline=flags["--baseline"], repo=opts["--repo"], http=not flags["--no-http"])
    run.run(int(opts["--paths"]) if opts["--paths"] else None)
    s = run.summary()
    s["seconds"] = round(time.time() - t0, 1)
    bad = run.disagreements() + run.digest_check_disagreements()
    if flags["--compare"]:  # the same run on the other repository: every answer must be the same
        other = Run(args[0], baseline=flags["--baseline"], repo="memory" if opts["--repo"] != "memory" else "postgres", http=False).run(int(opts["--paths"]) if opts["--paths"] else None)
        diff = same_answers(run, other)
        print(f"compared {run.repo_kind} with {other.repo_kind}: {len(run.records)} and {len(other.records)} requests, {len(diff)} differences" + ("" if not diff else f", first: {diff[:3]}"))
    if flags["--brief"]:
        a = s["all"]
        print(f"{s['workflow']}{' (baseline)' if s['baseline'] else ''} [{s['repo']}]: {s['requests']} requests, wrongful allow {a['wrongful_allow']}, wrongful denial {a['wrongful_denial']}, "
              f"wrong version {a['wrong_version']}, existence leaks {a['existence_leaks']}/{a['existence_checked']}, guidance wrong {a['guidance_wrong']}/{a['guidance_checked']} (note delivered {a['guidance_note_wrong']}/{a['guidance_note_checked']}, none declared {a['guidance_none_wrong']}/{a['guidance_none_checked']}), "
              f"state wrong {a['state_wrong']}/{a['state_checked']}, "
              f"step findings {len(s['step_findings'])}, refused opens asked through /ask {s['ask_checks']} (disagreeing {s['ask_disagreements']}), {s['seconds']} s")
        if run.digest_checks:
            print(f"signatures over the version before the newest: {len(run.digest_checks)} requests, {len(run.digest_check_disagreements())} disagreements (not counted above)")
    else:
        print(json.dumps({k: v for k, v in s.items() if k in ("workflow", "baseline", "repo", "requests", "all", "by_channel", "step_findings", "http", "ask_checks", "ask_disagreements", "seconds")}, indent=1))
    print(f"{len(bad)} disagreements" + ("" if not bad else f", first: {bad[0]}"))
    if opts["--counts"]:  # the counts in a fixed form, for a tool that reads them (the printed lines are for people)
        Path(opts["--counts"]).write_text(json.dumps({"workflow": run.spec.workflow, "requests": len(run.records), "disagreements": len(bad),
                                                      "grid_disagreements": len(run.disagreements()), "digest_checks": len(run.digest_checks),
                                                      "digest_check_disagreements": len(run.digest_check_disagreements())}), encoding="utf-8")
    if opts["--log"]:
        Path(opts["--log"]).write_text(json.dumps({"summary": s, "world": {"people": run.spec.people, "workspaces": run.spec.workspaces, "document": run.spec.doc_id,
                                                                            "owner": run.spec.owner, "assign": run.spec.assign},
                                                   "records": run.records, "digest_checks": run.digest_checks}, indent=0))


if __name__ == "__main__":
    main(sys.argv[1:])
