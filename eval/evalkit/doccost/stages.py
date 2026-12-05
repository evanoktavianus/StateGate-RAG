"""One search request timed by stage, the same request untimed, and the same search on the permitted-only reference.

The timed request IS the Document service's own call (`DocumentService.search`, `.similar`, `.hybrid`), on a service whose two doors are
timed from outside, so that nothing the request does is changed:

  * the service's enforcement gets, on the instance, a `visible` that calls the enforcement's own `visible` between two clock reads
    (stage a: the person's visible set, `World.visible(user, for_search=True)`, reached through enforcement as in every request);
  * the service's index is `StagedIndex`, a `PartitionedIndex` whose methods call the inherited ones between clock reads: `_by_unit`
    (stage b: the visible list handed to the store, `units_of_documents` over every visible document and the split by unit; a hybrid
    request does it twice, once per ranking, as the engine does), `search` (keyword ranking: stage c is its time less its own stage b)
    and `similar` (vector ranking: stage d likewise).

Stage e is the whole call. `rest` = e - a - (time inside search) - (time inside similar): the reader lock, the limit, fusing, the
guidance and state of every hit and the decision-log entry. The visible list itself is also sent with every ranking statement; that part
is inside c and d (and is what the reference comparison isolates).

`World.readable_version` is never replaced (a world whose method is replaced makes `visible` decide document by document on another
path); `check_stock_world` stops a run whose world has it replaced."""
from __future__ import annotations

import math
import time
from collections import defaultdict

from docflow.document_service.retrieve import HYBRID_DEPTH, PartitionedIndex, fuse
from docflow.document_service.service import DocumentService, NotFound
from docflow.stores.world import World

SEARCHES = ("keyword", "vector", "hybrid")
MODES = SEARCHES
OPENS = ("open", "open_refused", "open_version", "open_version_refused")
DIRECT = (*SEARCHES, "list", *OPENS)
# the agent's read tools, called directly with no model; each beside the service call it makes. The search tool is called with each
# kind it offers (keyword, semantic, hybrid); a search by meaning gets the pair's stored query vector, as the direct searches do
TOOLS = {"tool_list": "list", "tool_open": "open", "tool_open_refused": "open_refused", "tool_open_version": "open_version",
         "tool_open_version_refused": "open_version_refused", "tool_search": "keyword", "tool_search_semantic": "vector",
         "tool_search_hybrid": "hybrid"}
TOOL_SEARCH_KINDS = {"tool_search": "keyword", "tool_search_semantic": "semantic", "tool_search_hybrid": "hybrid"}
CHANNELS = (*DIRECT, *TOOLS)


def _opened(channel: str, req: dict) -> tuple:
    """(document, version or None) a channel of the open kind asks for."""
    return {"open": (req.get("open_doc"), None), "open_refused": (req.get("hidden_doc"), None),
            "open_version": (req.get("open_doc"), req.get("open_version")), "open_version_refused": (req.get("refused_version_doc"), req.get("refused_version"))}[channel.removeprefix("tool_")]


def available(channel: str, req: dict) -> bool:
    """Whether the pair has what the channel asks for (a hidden document, a version it may not open)."""
    base = TOOLS.get(channel, channel)
    return base not in OPENS or _opened(base, req)[0] is not None
clock = time.perf_counter


def check_stock_world(world) -> None:
    if type(world).readable_version is not World.readable_version or getattr(world.readable_version, "__func__", None) is not World.readable_version:
        raise SystemExit("World.readable_version is replaced on this world: visible() would take its per-document path; not timed")


class StagedIndex(PartitionedIndex):
    def __init__(self, repository, spans: dict) -> None:
        super().__init__(repository)
        self.spans = spans
        self._in = "outside"

    def _by_unit(self, visible):
        t = clock()
        out = super()._by_unit(visible)
        dt = clock() - t
        self.spans["b"] += dt
        self.spans["b_in_" + self._in] += dt
        return out

    def search(self, query, visible, limit=5, units=None):
        self._in = "keyword"
        t = clock()
        try:
            return super().search(query, visible, limit, units)
        finally:
            self.spans["keyword_call"] += clock() - t
            self._in = "outside"

    def similar(self, vector, visible, limit=5, units=None):
        self._in = "vector"
        t = clock()
        try:
            return super().similar(vector, visible, limit, units)
        finally:
            self.spans["vector_call"] += clock() - t
            self._in = "outside"


def call(service, channel: str, user: str, req: dict, limit: int):
    """One request of `channel` through the Document service. `req` holds the pair's query, vector, the document it opens (`open_doc`)
    and a document the asker may not open (`hidden_doc`). A refused open returns the string "not found", as the caller sees nothing."""
    if channel == "keyword":
        return service.search(user, req["query"], limit)
    if channel == "vector":
        return service.similar(user, req["vector"], limit)
    if channel == "hybrid":
        return service.hybrid(user, req["query"], req["vector"], limit)
    if channel == "list":
        return service.list_documents(user)
    if channel in OPENS:
        doc, version = _opened(channel, req)
        try:
            return service.get_document(user, doc, version)
        except NotFound:
            return "not found"
    if channel in TOOLS:
        from docflow.agent_harness import tool_controller

        bound = tool_controller.tools(service, user, embed=lambda _text: req["vector"])
        if channel == "tool_list":
            return tool_controller.call(bound, "list_documents", {})
        if channel in TOOL_SEARCH_KINDS:
            return tool_controller.call(bound, "search", {"query": req["query"], "kind": TOOL_SEARCH_KINDS[channel], "limit": limit})
        doc, version = _opened(channel, req)
        return tool_controller.call(bound, "get_document", {"doc_id": doc} if version is None else {"doc_id": doc, "version": version})
    raise ValueError(channel)


class Plain:
    """The service as it is, timed only around the whole call."""

    def __init__(self, world, repository) -> None:
        self.service = DocumentService(world, PartitionedIndex(repository))

    def run(self, channel, user, req, limit):
        t = clock()
        out = call(self.service, channel, user, req, limit)
        e = clock() - t
        self.service.enforcement.log.clear()
        return out, e


class Staged:
    """The service with its doors timed (module docstring). `run` returns the answer and the stages in seconds.

    tool_*: the agent's read tool called directly (no model), timed as a whole (it calls the service method beside which it is reported).
    list: the world's `visible` (for opening) is timed by an attribute set on the world instance for the length of the call only (the
    enforcement's listing calls the world's method directly); per_document = the rest of the call (state, workflow and guidance of every
    listed document, and the log entry). open and open_refused: the read decision is timed as a separate call of
    `World.readable_version` with the request's arguments, made just before the request (the request's own decision is not wrapped:
    a wrapped `readable_version` would change the request's path); e_request is the request."""

    def __init__(self, world, repository) -> None:
        self.world = world
        self.spans: dict = defaultdict(float)
        self.service = DocumentService(world, StagedIndex(repository, self.spans))
        enforcement = self.service.enforcement
        inner = enforcement.visible  # the enforcement's own method, bound
        spans = self.spans

        def visible(user, *, for_search=True):
            t = clock()
            out = inner(user, for_search=for_search)
            spans["a"] += clock() - t
            spans["visible_docs"] = len(out)
            return out

        enforcement.visible = visible

    def _list(self, user, req, limit):
        world, spans = self.world, self.spans
        inner = world.visible

        def visible(u, *, for_search=True):
            t = clock()
            out = inner(u, for_search=for_search)
            spans["a"] += clock() - t
            spans["visible_docs"] = len(out)
            return out

        world.visible = visible
        try:
            t = clock()
            out = call(self.service, "list", user, req, limit)
            e = clock() - t
        finally:
            del world.visible
        return out, {"a_visible": spans["a"], "per_document": e - spans["a"], "e_request": e, "visible_docs": int(spans["visible_docs"])}

    def run(self, channel, user, req, limit):
        self.spans.clear()
        if channel == "list":
            out, stages = self._list(user, req, limit)
        elif channel in OPENS:
            doc, _ = _opened(channel, req)
            t = clock()
            self.world.readable_version(doc, user, for_search=False)
            decision = clock() - t
            t = clock()
            out = call(self.service, channel, user, req, limit)
            stages = {"decision": decision, "e_request": clock() - t}
        elif channel in TOOLS:
            t = clock()
            out = call(self.service, channel, user, req, limit)
            stages = {"e_request": clock() - t}
        else:
            t = clock()
            out = call(self.service, channel, user, req, limit)
            e = clock() - t
            s = self.spans
            stages = {"a_visible": s["a"], "b_store_list": s["b"], "c_keyword": s["keyword_call"] - s["b_in_keyword"],
                      "d_vector": s["vector_call"] - s["b_in_vector"], "e_request": e,
                      "rest": e - s["a"] - s["keyword_call"] - s["vector_call"], "visible_docs": int(s["visible_docs"])}
        self.service.enforcement.log.clear()
        return out, stages


def answer_rows(channel: str, out) -> list:
    """A service answer as plain rows, to compare two answers exactly."""
    if channel in TOOLS:
        return [out]
    if channel in SEARCHES:
        return hit_rows(out)
    if channel == "list":
        return [tuple(x.__dict__.values()) for x in out]
    if out == "not found":
        return ["not found"]
    return [out["id"], out["version"], out["state"], out["guidance"], [(p.doc, p.version, p.seq, p.content) for p in out["passages"]]]


def reference_call(index, units, mode: str, query: str, vector, limit: int):
    """The same ranking on the reference: no visible list, no decision, no guidance (`units=` with the filter folded away)."""
    if mode == "keyword":
        return index.search(query, {}, limit, units=units)
    if mode == "vector":
        return index.similar(vector, {}, limit, units=units)
    if mode == "hybrid":
        return fuse(index.search(query, {}, HYBRID_DEPTH, units=units), index.similar(vector, {}, HYBRID_DEPTH, units=units), limit=limit)
    raise ValueError(mode)


def timed_reference(index, units, mode, query, vector, limit):
    t = clock()
    out = reference_call(index, units, mode, query, vector, limit)
    return out, clock() - t


def hit_rows(hits) -> list[tuple]:
    """A service result as (doc, version, seq, score, guidance, state)."""
    return [(h.doc, h.version, h.passage.seq, h.score, h.guidance, h.state) for h in hits]


def ranked_rows(pairs) -> list[tuple]:
    """A ranking as (doc, version, seq, score): from service hits or from (score, passage) pairs."""
    out = []
    for x in pairs:
        if hasattr(x, "passage"):
            out.append((x.doc, x.version, x.passage.seq, float(x.score)))
        else:
            s, p = x
            out.append((p.doc, p.version, p.seq, float(s)))
    return out


def compare(a: list[tuple], b: list[tuple], rel: float = 1e-9, abs_: float = 1e-12) -> dict:
    """Same ids in the same order, and every score equal within the tolerance."""
    ids_a, ids_b = [r[:3] for r in a], [r[:3] for r in b]
    diffs = [abs(x[3] - y[3]) for x, y in zip(a, b)]
    scores_ok = all(math.isclose(x[3], y[3], rel_tol=rel, abs_tol=abs_) for x, y in zip(a, b))
    out = {"equal": ids_a == ids_b and scores_ok, "ids_equal": ids_a == ids_b, "n": [len(a), len(b)], "max_score_difference": max(diffs, default=0.0)}
    if not out["equal"]:
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x[:3] != y[:3] or not math.isclose(x[3], y[3], rel_tol=rel, abs_tol=abs_)), min(len(a), len(b)))
        out["first_difference"] = {"place": first, "normal": list(a[first]) if first < len(a) else None, "reference": list(b[first]) if first < len(b) else None}
    return out


def compare_scores(a: list[tuple], b: list[tuple], rel: float = 1e-9, abs_: float = 1e-12) -> dict:
    """Two ranked lists as lists of SCORES: the same length, every score equal position by position within the tolerance, and the
    passages the same up to ties: within every run of equal scores the same set of passages, except a last run of two or more tied
    passages, which the limit may cut through (identical passages, such as a copy and its original, tie and may come in either order). `ids_equal` says whether the
    passages are also in the same order."""
    close = lambda x, y: math.isclose(x, y, rel_tol=rel, abs_tol=abs_)
    out = {"n": [len(a), len(b)], "ids_equal": [r[:3] for r in a] == [r[:3] for r in b],
           "max_score_difference": max((abs(x[3] - y[3]) for x, y in zip(a, b)), default=0.0)}
    if len(a) != len(b) or not all(close(x[3], y[3]) for x, y in zip(a, b)):
        out["equal"] = False
        return out
    runs, i = [], 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and close(a[j + 1][3], a[i][3]):
            j += 1
        runs.append((i, j + 1))
        i = j + 1
    last = runs[-1] if runs else None
    out["equal"] = (all(sorted(r[:3] for r in a[x:y]) == sorted(r[:3] for r in b[x:y]) for x, y in runs[:-1])
                    and (last is None or last[1] - last[0] > 1 or a[last[0]][:3] == b[last[0]][:3]))  # a last run of one passage must be the same passage
    return out
