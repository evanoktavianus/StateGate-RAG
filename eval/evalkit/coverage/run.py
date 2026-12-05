"""The request grid (`evalkit.run.Run`) over the walks of this package. Subclassed, not edited: the requests, the oracle calls and the
comparisons are the grid's own; this adds

  moves      a step `@move` changes a person of the world (`World.add_user`) and, on its own, the oracle's record of that person
             (`Doc.move`); from the next request on every answer is read again. Whoever has moved is asked in every later situation,
             beside the classes' representatives.
  versions   after the grid's requests for every version number 1..n, the number n+1, which does not exist, is requested on the direct
             and the agent-tool channel: it must be refused exactly as a document that does not exist.
  checks     requests a variant adds to every situation in a given state (`coverage.variants.<name>.checks` of the world file); the oracle says
             whether each is accepted, as it does for the actions of the grid.
             A check that names `create` instead of `action` is a creation request, asked once per walk where the document is created: the person,
             the people named (`assign`, merged over the cast's) and the walk's attributes; the oracle says whether the creation is accepted, as it
             does for the grid's own creation request.
  ask        with `http=True` (the final run of the sets), every open the oracle refuses, n+1 included, is asked again through /ask and must look
             exactly like the same question about a document that does not exist (`Run._ask_refused`).
  install    a comparator (`install`, as in `Run`) is called with the live world in every situation, before the service is built, including after a move;
             a run that was given one and never called it fails.
  decisions  each request carries `dkey`, the key of the decision it asks.

Why one person per class is enough. A person class (`evalkit.people.classify`) is built from the relations the workflow's rules read: author,
organization, unit, workspace role, the groups, positions and assigned names the workflow uses, invited, and the `same` tests. Two people in one class are
covered by exactly the same terms of every rule, so the first matching rule, the version it serves and the answer to every request for a version number
are the same for both. The grid asks one person per class (and, in the mutation analysis, every person of the cast, which checks that the classes hid nothing).
The classes come from the oracle's record of the document, never from the system's.

What a decision is. A request is one call of one channel. A decision is what the call asks, once: (workflow, the cast of the document (variant), creation attributes, situation, the
person as the oracle holds them at that moment, question). The situation is the oracle's key: state, newest version, the version as of each state, the choices
made, the people named, the approvals given, invited, author, document unit. The question is: open (list, get and the tool equivalents), find (keyword,
semantic, hybrid, tool search), open of version v, an action, or create. The same decision asked through several channels, or in several walks that reach
the same situation, is one decision. A person's record includes unit, organization, groups and positions, so a person who has moved is a different person in
this key. Counts are given per set of walks, and over a workflow with each decision counted once.
"""

from __future__ import annotations

import array
import json
import time
from dataclasses import replace

from docflow.access_control.enforcement import NotFound
from docflow.agent_harness import tool_controller
from docflow.document_service.service import DocumentService
from docflow.stores.search_index import Corpus

from .. import paths as paths_mod
from ..model import Model
from ..oracle import Cast, Decision, Doc
from ..people import classify, representatives
from docflow.support.model import Refused

from ..run import GHOST, Run, clone_world, paths_mod_index, text_of, vector_of
from ..worlds import Spec, build_world
from . import walks as W

OPEN = {"list", "get", "tool_list", "tool_get"}
FIND = {"keyword", "semantic", "hybrid", "tool_search", "tool_search_semantic", "tool_search_hybrid"}


def person_record(p) -> tuple:
    return (p.id, p.org, p.unit, p.groups, p.positions, p.org_admin, json.dumps(p.attrs, sort_keys=True, default=str))


def kind_of(r: dict) -> str:
    c = r["channel"]
    if r.get("missing_number"):
        return "open@missing"  # the version number that does not exist: a probe of its own, not counted with the decisions about versions
    if c in OPEN:
        return "open"
    if c in FIND:
        return "find"
    if c in ("get_version", "tool_get_version"):
        return "open@" + str(r["target"]).rsplit("@", 1)[1]
    return f"{c}:{r['target']}"  # action, create


class CoverageRun(Run):
    """`paths`: the walks (steps may hold `@move`); `spec`: the fixtures they were made for (a variant of the world)."""

    asks_stale_digest = False  # the coverage counts are of the grid's requests without the signature over the version before

    def __init__(self, workflow: str, spec: Spec, model: Model, paths: list, *, label: str = "base", variant: str | None = None, checks: list[dict] | None = None, **kw) -> None:
        ps = paths_mod.PathSet(workflow, model, spec, list(paths))
        kw.setdefault("http", False)
        super().__init__(workflow, ps=ps, **kw)
        self.label = label  # the set of walks (reported with every request)
        self.variant = variant or "base"  # the cast of the document: what a decision is keyed on, so the same decision in two sets of one cast is one decision
        self.situations = 0
        self.decisions: set = set()
        self.installs = 0
        self.checks: list[dict] = list(checks or [])
        if self.install is not None:
            inner = self.install

            def counted(world):
                self.installs += 1
                inner(world)

            self.install = counted

    def _oracle_doc_in(self, cast: Cast, attrs: dict):
        s = self.spec
        assign = {k: v for k, v in s.assign.items() if self.policy.create and k in (self.policy.create.get("assign") or {})}
        return Doc.create(self.policy, cast, self.ws, self.ws.get("org"), s.doc_id, s.owner, s.creator, assign or None, attrs or None, s.invited)

    def _path_inner(self, path) -> None:
        store, repo = self._store()
        cast = Cast(dict(self.cast))  # a move changes the oracle's cast: each walk has its own
        odoc = self._oracle_doc_in(cast, path.attrs)
        if isinstance(odoc, Decision):
            self.step_findings.append({"path": path.id, "index": 0, "what": f"the oracle refuses to create the document: {odoc.reason}"})
            return
        corpus = Corpus([], array.array("f"))
        moved: set[str] = set()
        for sit, world in W.replay(self.spec, self.model, path.attrs, path.steps, path.id, store):
            if sit.index > 0:
                step = path.steps[sit.index - 1]
                if step.action == W.MOVE:
                    odoc.move(step.input["person"], **W.changes_of(step))
                    moved.add(step.input["person"])
                else:
                    d = odoc.apply(step.actor, step.action, step.input, step.event)
                    if not d.allowed:
                        self.step_findings.append({"path": path.id, "index": sit.index, "what": f"the oracle refuses a step the system accepted: {step.actor} {step.action} ({d.reason})"})
                        return
            if (sit.state, sit.version) != (odoc.state, odoc.version):
                self.step_findings.append({"path": path.id, "index": sit.index, "what": f"state or version differs: system {sit.state} v{sit.version}, oracle {odoc.state} v{odoc.version}"})
            for v in range(1, sit.version + 1):
                if (self.spec.doc_id, v) not in corpus.by_version:
                    corpus.add(self.spec.doc_id, v, [text_of(self.spec.doc_id, v)], [vector_of(v)])
            self.situations += 1
            if self.install is not None:
                self.install(world)
            gw = DocumentService(world, paths_mod_index(repo) if repo else corpus)
            classes = classify(cast, odoc, self.terms)
            reps = [(c, p) for p, c in sorted(classes.items())] if self.everyone else list(representatives(classes).items())
            asked = {p for _, p in reps}
            reps += [(classes[p], p) for p in sorted(moved) if p not in asked]
            key = W.situation_key(odoc, self.model.states)
            self._checks(world, odoc, {"workflow": self.workflow, "path": path.id, "index": sit.index, "state": odoc.state, "variant": self.label,
                                       "attrs": tuple(sorted(path.attrs.items())), "key": key}, classes, cast)
            for cls, person in reps:
                ctx = {"workflow": self.workflow, "path": path.id, "index": sit.index, "state": odoc.state, "class": cls, "person": person, "variant": self.label}
                n0 = len(self.records)
                self._reads(gw, odoc, ctx)
                if self.http:
                    self._ask_refused(gw, self.records[n0:])
                self._actions(world, odoc, ctx)
                if sit.index == 0:
                    self._create(odoc, ctx, path.attrs)
                rec = person_record(cast[person])
                for r in self.records[n0:]:
                    r["dkey"] = (self.workflow, self.variant, tuple(sorted(path.attrs.items())), key, rec, kind_of(r))
                    self.decisions.add(r["dkey"])

    def run(self, max_paths: int | None = None):
        super().run(max_paths)
        self.check_installed()
        return self

    def check_installed(self) -> None:
        """A run given a comparator must have installed it once in every situation it reached."""
        if self.install is not None and (self.situations == 0 or self.installs != self.situations):
            raise RuntimeError(f"a comparator was given to the run and installed {self.installs} times in {self.situations} situations (it must be installed in every situation, and the run must reach one)")

    # ── requests a variant adds ──
    def _checks(self, world, od, base: dict, classes: dict, cast) -> None:
        for c in self.checks:
            if "create" in c:
                if base["index"] == 0:
                    self._create_check(c, base, classes, cast)
                continue
            if c.get("state") not in (None, od.state):
                continue
            person = c["by"]
            ctx = {**base, "class": classes[person], "person": person}
            n0 = len(self.records)
            inp = dict(c.get("input") or {})
            want = od.decide(person, c["action"], inp)
            w2, t = clone_world(world), time.perf_counter()
            try:
                w2.act(self.spec.doc_id, person, c["action"], input=inp)
                got, reason = True, None
            except Refused as r:
                got, reason = False, r.reason
            self.records.append({**ctx, "channel": "action_check", "target": c["action"], "want": want.allowed, "got": got, "agree": got == want.allowed,
                                 "leak": got and not want.allowed, "denial": (not got) and want.allowed, "wrong_version": False,
                                 "ms": round((time.perf_counter() - t) * 1000, 3), "reason_system": reason, "reason_oracle": want.reason})
            for r in self.records[n0:]:
                r["dkey"] = (self.workflow, self.variant, base["attrs"], base["key"], person_record(cast[person]), kind_of(r))
                self.decisions.add(r["dkey"])

    def _create_check(self, c: dict, base: dict, classes: dict, cast) -> None:
        """A creation request a variant adds (`create`: its name): `by` creates the document naming `assign` (merged over the cast's), with the walk's
        attributes. The system creates it with the machine of this run (a mutant's, in the mutation analysis), the oracle decides on the original file."""
        s, person = self.spec, c["by"]
        made_spec = replace(s, creator=person, owner=c.get("owner", s.owner), assign={**s.assign, **{k: list(v) for k, v in (c.get("assign") or {}).items()}})
        attrs = dict(base["attrs"])
        named = {k: v for k, v in made_spec.assign.items() if k in ((self.policy.create or {}).get("assign") or {})}
        made = Doc.create(self.policy, Cast(dict(self.cast)), self.ws, self.ws.get("org"), s.doc_id, made_spec.owner, person, named or None, attrs or None, made_spec.invited)
        want = made if isinstance(made, Decision) else Decision(True)
        t = time.perf_counter()
        try:
            build_world(made_spec, attrs, self.model.machine)
            got, reason = True, None
        except Refused as r:
            got, reason = False, r.reason
        self.records.append({**base, "class": classes[person], "person": person, "channel": "create_check", "target": c["create"], "want": want.allowed, "got": got,
                             "agree": got == want.allowed, "leak": got and not want.allowed, "denial": (not got) and want.allowed, "wrong_version": False,
                             "ms": round((time.perf_counter() - t) * 1000, 3), "reason_system": reason, "reason_oracle": want.reason})
        r = self.records[-1]
        r["dkey"] = (self.workflow, self.variant, base["attrs"], base["key"], person_record(cast[person]), kind_of(r))
        self.decisions.add(r["dkey"])

    def by_channel(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.records:
            out[r["channel"]] = out.get(r["channel"], 0) + 1
        return out

    # ── the number that does not exist ──
    def _reads(self, gw, od, ctx) -> None:
        super()._reads(gw, od, ctx)
        p, doc, v = ctx["person"], self.spec.doc_id, od.version + 1
        tools = tool_controller.tools(gw, p)

        def direct(d):
            try:
                out = gw.get_document(p, d, v)
                return ("opened",), {(out["id"], out["version"])}
            except NotFound:
                return ("NotFound",), set()

        def tool(d):
            out = tools["get_document"](d, v)
            return (("opened",), {(out["id"], out["version"])}) if "error" not in out else (out, set())

        for channel, ask in (("get_version", direct), ("tool_get_version", tool)):
            t0 = time.perf_counter()
            sig, got = ask(doc)
            dt = time.perf_counter() - t0
            rec = self._record(ctx, channel, f"{doc}@{v}", set(), got, dt, missing_number=True)
            self._existence(rec, True, sig, ask(GHOST)[0])

    def distinct_decisions(self) -> int:
        return len(self.decisions)
