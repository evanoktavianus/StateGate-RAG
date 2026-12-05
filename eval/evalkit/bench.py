"""Overhead of the access decision. In one process, in memory, no model call.

    python -m evalkit.bench [--only decision,overhead,search,change] [--reps 5] [--pairs 300] [--out eval/results/runs/bench/bench.json]
                            [--wait-load 600] [--busy-ok yes] [--repo memory|postgres] [--aa yes] [--per-request yes] [--order-seed S] [--order per_request|per_pass]

  `--repo postgres` runs the grid of `decision` and `overhead` on PostgreSQL (DATABASE_URL), as evalkit.run does; `change` always runs in
  memory. The store is recorded in the run file (`repo`).

  Every timed call is one request on one thread, so the numerical libraries are held to one thread (OPENBLAS_NUM_THREADS,
  OMP_NUM_THREADS and MKL_NUM_THREADS = 1, set before numpy loads): a pool of BLAS threads turns a small matrix-vector product
  into a wait on threads that other work on the machine can hold up. The bench runs on an idle machine: it waits up to
  `--wait-load` seconds for the one-minute load average to fall to LOAD_LIMIT or below and otherwise stops (`--busy-ok yes`
  runs anyway, and says so in the run file). The run file records the commit and tree it was made by (`provenance`,
  evalkit.commit_record), the data it read (`data_sha`, evalkit.datasha), the thread settings, the load average, the CPU and the
  free disk at the start and at the end.

  decision  the time of every request of the request grid (all eight workflow files, the same situations, people and channels as E1 and E2), after a warm-up pass of the whole
            grid, over `--reps` passes; median, 95th percentile and maximum in microseconds, and requests per second; by group of channels. The time of one request is the
            time of the call of the access service (or of the agent's tool) that the grid makes. The time of the engine's own decision (`World.visible` and
            `World.readable_version`) is measured on its own, in a separate pass.
  overhead  the same requests with the access check on and switched off, in one process, alternating, paired by request. Per channel: the decision step's own time
            (World.visible and World.readable_version, timed in a pass of its own) and on minus off over the requests whose answers are the same on both sides,
            with the share of requests whose answers differ and the share of empty answers on each side; and how many list requests returned an empty list
            `--aa yes` adds the A/A control of the pairing: the same paired passes with BOTH slots read through the check (the slot read first alternates as in the real passes); the gap between the slots,
            per request and over the paths resampled whole, must have an interval that includes 0 and be under 5% of the real on-minus-off effect, or the pairing, not the check, makes the effect (`aa_control`).
            `--per-request yes` adds a diagnostic field `per_request` to the overhead part: each request's time in every repetition for both sides (and for both A/A slots), so a gap can be traced to the requests that
            carry it. No number of the summary is derived from it; without the flag the part is exactly as before.
            The default order reads every request on both sides at once, the side that goes first drawn at random per request from a seed (`--order-seed S`, default DEFAULT_ORDER_SEED; the same for the real pass and
            the A/A slots; the seed is recorded as `request_order`). `--order per_pass` is the old pairing (the whole situation on one side, then on the other), kept to show its bias.
  search    keyword, meaning and hybrid search with the filter (the asker's visible set, whose call is timed apart, once, and added) and with no access control over every unit that holds a document the asker may read
            (the units StateGate's search touches), searched whole: their documents' current versions, and every stored version of them. The
            current-version reference must hold every document the filter may return, the every-version reference every (document,
            version) the filter may return, and each exactly its units' passages (counted per unit in one pass over the corpus), or the
            run stops. Each search is timed after a warm-up as the median of 3, the filter and the two references in an order
            that turns from pair to pair; per query, over the original questions of E5 as written, with the stored vectors; up to `--pairs`
            (question, asker) pairs, spread evenly over the set. Medians are given per corpus (synthetic, regulations), never pooled.
  change    the cost of a state change: for every accepted step of every path of the grid, the time of the action and of the next requests (open the document, search), and
            whether those next requests already agree with the oracle for every person class of the new situation.
"""

from __future__ import annotations

import os
import sys

THREADS = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}  # one thread per request (see above)
THREADS_BEFORE = {k: os.environ.get(k) for k in THREADS}  # as the process was started, before they are set here
NUMPY_BEFORE_PIN = "numpy" in sys.modules  # numpy reads them when it loads: set later, they would change nothing
os.environ.update(THREADS)

import array  # noqa: E402 - after the thread settings, which must come before numpy loads
import json  # noqa: E402
import platform  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from docflow.access_control.enforcement import NotFound  # noqa: E402
from docflow.agent_harness import tool_controller  # noqa: E402
from evalkit.commit_record import commit_record  # noqa: E402
from evalkit.datasha import data_sha  # noqa: E402
from evalkit.scaling.common import conditions, reference_units, rotated, timed  # noqa: E402
from docflow.document_service import retrieve  # noqa: E402
from docflow.document_service.service import DocumentService  # noqa: E402
from docflow.stores.search_index import Corpus  # noqa: E402
from docflow.stores import world as world_mod  # noqa: E402
from docflow.stores.world import World  # noqa: E402

from . import paths as paths_mod  # noqa: E402
from . import run as run_mod  # noqa: E402
from . import retrieval_utility as U  # noqa: E402
from .paths import WORKFLOWS  # noqa: E402
from .people import classify, representatives  # noqa: E402
from .run import LIMIT, QUERY_VECTOR, QUERY_WORDS, READ, Run, text_of, vector_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LOAD_LIMIT = 1.0  # one-minute load average: at or below it the other work on the machine keeps less than one CPU busy on average
GROUPS = {
    "direct: list, open, open version": ("list", "get", "get_version"),
    "direct: keyword, meaning, hybrid search": ("keyword", "semantic", "hybrid"),
    "agent tools: list, open, open version": ("tool_list", "tool_get", "tool_get_version"),
    "agent tools: search": ("tool_search", "tool_search_semantic", "tool_search_hybrid"),
    "actions": ("action",),
}


def stats(xs: list[float], unit: float = 1.0) -> dict:
    xs = sorted(xs)
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "median": round(statistics.median(xs) / unit, 1), "p95": round(xs[min(len(xs) - 1, int(0.95 * len(xs)))] / unit, 1), "max": round(xs[-1] / unit, 1)}


def hardware() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform(), "cores": os.cpu_count()}
    try:
        if sys.platform == "darwin":
            out["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            out["cores_physical"] = int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True))
            out["ram_gb"] = round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)) / 2**30, 1)
        else:
            out["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
            out["ram_gb"] = round(int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal"))) / 2**20, 1)
    except Exception as e:  # not known: say so, do not guess
        out["hardware_note"] = f"not read: {e}"
    return out


# ── the access decision over the whole grid ──────────────────────────────────────────────

REPOS = ("memory", "postgres")
LISTS = ("list", "tool_list")


def one_pass(repo: str = "memory") -> list[dict]:
    records: list[dict] = []
    for wf in WORKFLOWS:
        records += Run(wf, repo=repo, http=False).run().records
    return records


def part_decision(reps: int, repo: str = "memory") -> dict:
    one_pass(repo)  # warm-up: imports, caches, the allocator
    by_group: dict[str, list[float]] = {g: [] for g in GROUPS}
    per_rep_total = []
    for _ in range(reps):
        recs = one_pass(repo)
        per_rep_total.append(len(recs))
        for r in recs:
            for g, chans in GROUPS.items():
                if r["channel"] in chans:
                    by_group[g].append(r["ms"] * 1000)
    res = {"repetitions": reps, "requests_per_pass": per_rep_total[0], "groups": {g: stats(v) for g, v in by_group.items()}}
    reads = [x for g, v in by_group.items() if g != "actions" for x in v]
    everything = [x for v in by_group.values() for x in v]
    res["all reads"] = {**stats(reads), "requests_per_second": round(len(reads) / (sum(reads) / 1e6))}
    res["all requests"] = {**stats(everything), "requests_per_second": round(len(everything) / (sum(everything) / 1e6))}
    # the engine's own decision, timed where the access service asks for it
    calls: dict[str, list[float]] = {"visible": [], "readable_version": []}
    orig = {n: getattr(World, n) for n in calls}

    def timed(name):
        f = orig[name]

        def wrapper(self, *a, **k):
            t = time.perf_counter()
            out = f(self, *a, **k)
            calls[name].append(time.perf_counter() - t)
            return out
        return wrapper

    for n in calls:
        setattr(World, n, timed(n))
    try:
        one_pass(repo)
    finally:
        for n, f in orig.items():
            setattr(World, n, f)
    res["engine_decision"] = {n: stats(v, 1e-6) for n, v in calls.items()}
    res["engine_decision_note"] = "one pass of the grid with the two engine calls wrapped in a timer; the timer itself adds about 0.2 microseconds to each call"
    return res


# ── the access check against no check ────────────────────────────────────────────────────

def one_mode_pass(check: bool, repo: str = "memory") -> list[dict]:
    records: list[dict] = []
    for wf in WORKFLOWS:
        records += Run(wf, baseline=not check, repo=repo, http=False).run().records
    return records


def empty_lists(records: list[dict]) -> dict:
    """The list requests (direct and agent tool) of one pass, and how many of them returned an empty list."""
    lists = [r for r in records if r["channel"] in LISTS]
    return {"list_requests": len(lists), "empty": sum(not r["got"] for r in lists)}


PAIR_KEY = ("workflow", "path", "index", "class", "person", "channel", "target")  # a request's identity: the two sides must ask the same requests in the same order


def decision_pass(repo: str = "memory") -> list[dict]:
    """One pass with the check on in which each read request also records `decision_us`: the time spent inside the engine's decision
    (`World.visible` and `World.readable_version`, outermost call only) while the request was served. A pass of its own: the timer adds
    a little to every call. `World.visible` makes the user once per workspace per call only while `World.readable_version` is the method it has recorded (`_READABLE_VERSION`);
    the timer replaces that method, so the recorded one is replaced with it for the pass, and the pass takes the same path as a request."""
    spent, depth, last, serving = [0.0], [0], [0.0], [0]
    orig = {n: getattr(World, n) for n in ("visible", "readable_version")}
    cls = run_mod.Run  # the class itself, which every run of the pass is made from
    record = cls._record

    def timed(f):
        def wrapper(self, *a, **k):
            depth[0] += 1
            t = time.perf_counter()
            try:
                return f(self, *a, **k)
            finally:
                depth[0] -= 1
                if depth[0] == 0:
                    spent[0] += time.perf_counter() - t
        return wrapper

    def recording(self, *a, **k):
        rec = record(self, *a, **k)
        rec["decision_us"] = last[0] * 1e6  # the decision time of the service call just made: the grid asks the service again after a record (what a refusal looks like), and those calls are not this request
        last[0] = 0.0
        return rec

    def serving_once(f):
        def wrapper(self, *a, **k):
            if serving[0]:
                return f(self, *a, **k)
            serving[0] += 1
            before = spent[0]
            try:
                return f(self, *a, **k)
            finally:
                serving[0] -= 1
                last[0] = spent[0] - before
        return wrapper

    service = {n: getattr(DocumentService, n) for n in ("list_documents", "get_document", "search", "similar", "hybrid")}

    recorded = world_mod._READABLE_VERSION
    for n, f in orig.items():
        setattr(World, n, timed(f))
    # the timed method counts as the engine's own where `World.visible` checks it: `visible` keeps making the user once per workspace per call
    world_mod._READABLE_VERSION = World.readable_version
    for n, f in service.items():
        setattr(DocumentService, n, serving_once(f))
    cls._record = recording
    try:
        return [r for r in one_mode_pass(True, repo) if r["channel"] in READ]
    finally:
        for n, f in orig.items():
            setattr(World, n, f)
        world_mod._READABLE_VERSION = recorded
        for n, f in service.items():
            setattr(DocumentService, n, f)
        cls._record = record


def paired_overhead(on: list[dict], off: list[dict], t_on: list[float], t_off: list[float], decision: list[float]) -> dict:
    """Per channel and over all read requests: (a) the decision step's own time per request (check on), and (b) the extra time of the
    check over the requests whose answers are the same with the check on and off, paired by request; with the share of requests whose
    answers differ and the share of empty answers on each side. On a request whose answer differs, the side with the check off does
    other work (it reads and ranks what the check would hide), so on minus off over all requests is not the cost of the check."""
    if [tuple(r.get(k) for k in PAIR_KEY) for r in on] != [tuple(r.get(k) for k in PAIR_KEY) for r in off]:
        raise SystemExit("the two sides did not ask the same requests in the same order: nothing is paired")
    out = {}
    for ch in ("all", *sorted({r["channel"] for r in on})):
        idx = [i for i, r in enumerate(on) if ch == "all" or r["channel"] == ch]
        same = [i for i in idx if on[i]["got"] == off[i]["got"]]
        out[ch] = {"requests": len(idx),
                   "decision_step_us": stats([decision[i] for i in idx]),
                   "same_answer_requests": len(same),
                   "extra_over_same_answers_us": stats([t_on[i] - t_off[i] for i in same]),
                   "share_answers_differ": round(1 - len(same) / len(idx), 4) if idx else None,
                   "share_empty": {"with_check": round(sum(not on[i]["got"] for i in idx) / len(idx), 4) if idx else None,
                                   "check_off": round(sum(not off[i]["got"] for i in idx) / len(idx), 4) if idx else None}}
    return out


def reads_with_timed(self, gw, od, ctx, timed) -> None:
    """`Run._reads` (evalkit/run.py) with the timing of each request given by `timed(f) -> (answer, seconds)`: the same requests in the same order, the same records. A copy, so that the interleaved pairing can time
    each request on both arms at once without a change to run.py (which would move every cell that imports it); a test holds the copy to the original."""
    _gx, _sx, _tx, GHOST = run_mod._gx, run_mod._sx, run_mod._tx, run_mod.GHOST
    p, doc, serve, find = ctx["person"], self.spec.doc_id, od.access(ctx["person"]), od.access(ctx["person"], find=True)
    guidance = od.guidance(p)
    opened = {(doc, serve)} if serve is not None else set()
    found = {(doc, find)} if find is not None else set()

    def gsig(f):  # what a refusal looks like to the caller
        try:
            f()
            return ("opened",)
        except NotFound:
            return ("NotFound",)

    tools = tool_controller.tools(gw, p, embed=run_mod.query_vector)  # a search by meaning with the stand-in query vector, as the semantic and hybrid channels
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


ORDER_STATS = {"requests": 0, "primary_first": 0}   # over the interleaved reads of a run: how many requests were read on the primary side first


def interleaved_reads(run, gw, od, ctx: dict) -> None:
    """The reads of one situation with both sides of every request taken together: the first execution of the reads times each request on BOTH sides, one right after the other, the side that goes first drawn at
    random from the seed (a fresh draw for every request); the second execution replays the stored answers and times of the second side. Records: side True from the first execution, side False from the second;
    each carries its own answer and its own time."""
    world = gw.world
    stash: list = []
    counter = [0]

    def measure(f):
        primary_first = run._rng.random() < 0.5
        res = {}
        for side in ((True, False) if primary_first else (False, True)):
            run._bind(world, side)
            t = time.perf_counter()
            try:
                out = f()
            except NotFound:
                out = None
            res[side] = (out, time.perf_counter() - t)
            if run.call_log is not None:
                run.call_log.append((len(stash), side))
        run._bind(world, True)
        stash.append(res[False])
        run.primary_first_flags.append(primary_first)
        ORDER_STATS["requests"] += 1
        ORDER_STATS["primary_first"] += primary_first
        return res[True]

    def replay(f):
        k = counter[0]
        counter[0] += 1
        return stash[k]

    run.side = True
    run._bind(world, True)
    reads_with_timed(run, gw, od, ctx, measure)
    run.side = False
    run._bind(world, False)
    reads_with_timed(run, gw, od, ctx, replay)
    assert counter[0] == len(stash), "the two executions asked a different number of requests"
    world.__dict__.pop("readable_version", None)


class PairedRun(Run):
    """The grid with both sides of the comparison read from ONE world and ONE repository: in each situation the reads are made twice, once with the check on (the
    world's own `readable_version`) and once with it switched off (`unrestricted`), the side that goes first given by `first_check`. Every record carries `check`.
    Two runs that each write their own PostgreSQL namespace do not read equal tables: the same statements with the same parameters took about 50 microseconds longer
    on one side, and the gap was 2 microseconds when both sides read one namespace."""

    def __init__(self, workflow: str, *, first_check: bool = True, interleave_seed=None, **kw) -> None:
        super().__init__(workflow, baseline=False, **kw)
        self.first_check = first_check
        self.side = True
        self.interleave_seed = interleave_seed  # None: the two sides are read one after the other (the old pairing); a seed: every request is read on both sides at once, in a seeded random order (`interleaved_reads`)
        self._rng = random.Random(f"{interleave_seed}|{workflow}") if interleave_seed is not None else None
        self.call_log: list | None = None  # a test sets a list: (request number, side) of every timed call
        self.primary_first_flags: list[bool] = []  # per timed request, in order: whether the check-on side (slot True) was read first

    def _bind(self, world, side: bool) -> None:
        """What a side reads through: the world's own `readable_version` (the check on) or `unrestricted` (the check off)."""
        if side:
            world.__dict__.pop("readable_version", None)
        else:
            run_mod.unrestricted(world)

    def _record(self, ctx: dict, *a, **k) -> dict:
        rec = super()._record(ctx, *a, **k)
        rec["check"] = self.side
        return rec

    def _reads(self, gw, od, ctx: dict) -> None:
        world = gw.world
        if self.interleave_seed is not None:
            return interleaved_reads(self, gw, od, ctx)
        for check in ((True, False) if self.first_check else (False, True)):
            self.side = check
            if check:
                world.__dict__.pop("readable_version", None)  # the world's own method again
            else:
                run_mod.unrestricted(world)
            super()._reads(gw, od, ctx)
        world.__dict__.pop("readable_version", None)


def paired_pass(first_check: bool, repo: str = "memory", seed=None) -> tuple[list[dict], list[dict]]:
    """(records with the check on, records with the check off) of one pass over every workflow, both read from the same world and repository. With a `seed` every request is read on both sides at once, in a seeded random order."""
    records: list[dict] = []
    for wf in WORKFLOWS:
        records += PairedRun(wf, first_check=first_check, repo=repo, http=False, interleave_seed=seed).run().records
    return split_sides(records)


UNPAIRED_CHANNELS = ("create", "action", "ask")  # records the grid appends itself (run.py: `_create`, the action checks, `_ask_refused`), once per situation, not once per side: they are not reads, they have no side and no pair


def split_sides(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """(records with the check on, records with the check off). A record made once per situation, not once per side (a creation, action or /ask check, `UNPAIRED_CHANNELS`) belongs to no side and is left out of both;
    any other record without a side is a fault of the pairing and stops the run (it would otherwise be silently dropped or paired with the wrong side)."""
    on, off = [], []
    for r in records:
        if "check" not in r:
            if r["channel"] in UNPAIRED_CHANNELS:
                continue
            raise ValueError(f"a record of channel {r['channel']!r} was made outside the paired reads and has no side: nothing is paired")
        (on if r["check"] else off).append(r)
    return on, off


class PairedRunAA(PairedRun):
    """The A/A control of the paired overhead: the same run, but BOTH slots read through the world's own `readable_version` (the check on). Slot True is read first in the repetitions where the real run
    reads the check-on side first, as in `PairedRun`, so the order effect is the real run's. Any gap between the slots is the artefact of the pairing (order, cache, namespace), not a cost of the check."""

    def _bind(self, world, side: bool) -> None:
        world.__dict__.pop("readable_version", None)  # both slots read through the check

    def _reads(self, gw, od, ctx: dict) -> None:
        world = gw.world
        if self.interleave_seed is not None:
            return interleaved_reads(self, gw, od, ctx)
        for slot in ((True, False) if self.first_check else (False, True)):
            self.side = slot
            world.__dict__.pop("readable_version", None)
            super(PairedRun, self)._reads(gw, od, ctx)
        world.__dict__.pop("readable_version", None)


def paired_pass_aa(first_check: bool, repo: str = "memory", seed=None) -> tuple[list[dict], list[dict]]:
    records: list[dict] = []
    for wf in WORKFLOWS:
        records += PairedRunAA(wf, first_check=first_check, repo=repo, http=False, interleave_seed=seed).run().records
    return split_sides(records)


AA_GAP_PCT_MAX = 5.0   # adoption rule, fixed before any data: the 95% interval of the A/A gap includes 0 AND the gap is under this share of the effect
AA_REPS = 2000


def aa_verdict(diffs: list[float], clusters: list, effect: float, reps: int = AA_REPS, seed: int = 1) -> dict:
    """The A/A gap of one cell: `diffs` = slot False minus slot True per request (microseconds, the mean of the repetitions), `clusters` the path of each request (the paths are resampled whole), `effect` the
    real on-minus-off mean over the same-answer requests of the cell. Adopted (the pairing is not the cause of the effect) iff the 95% interval of the mean gap includes 0 and |gap| < AA_GAP_PCT_MAX % of |effect|;
    an effect of 0 is never adopted (the share is undefined)."""
    n = len(diffs)
    if n == 0 or len(clusters) != n:
        return {"requests": n, "adopted": False, "reason": "no requests"}
    groups: dict = {}
    for d, c in zip(diffs, clusters):
        groups.setdefault(c, []).append(d)
    keys = sorted(groups, key=str)
    rng = random.Random(seed)
    boot = []
    for _ in range(reps):
        tot = cnt = 0
        for k in (keys[rng.randrange(len(keys))] for _ in keys):
            tot += sum(groups[k]); cnt += len(groups[k])
        boot.append(tot / cnt)
    boot.sort()
    lo, hi = boot[int(0.025 * reps)], boot[int(0.975 * reps) - 1]
    gap = sum(diffs) / n
    share = None if effect == 0 else abs(gap) / abs(effect) * 100
    includes0 = lo <= 0 <= hi
    ok = includes0 and share is not None and share < AA_GAP_PCT_MAX
    return {"requests": n, "paths": len(keys), "gap_mean_us": round(gap, 2), "gap_ci95_us": [round(lo, 2), round(hi, 2)], "ci_includes_0": includes0, "effect_mean_us": round(effect, 2),
            "gap_share_of_effect_pct": None if share is None else round(share, 2), "adopted": ok,
            "reason": "adopted" if ok else ("the interval of the A/A gap excludes 0" if not includes0 else "the A/A gap is not under %g%% of the effect" % AA_GAP_PCT_MAX)}


def cpu_sample() -> dict | None:
    """One reading of the machine's own counters (Linux): the one-minute load average and the cumulative CPU jiffies by kind (user, nice, system, idle, iowait, irq, softirq, steal); None where /proc is not there."""
    try:
        cpu = open("/proc/stat").readline().split()[1:9]
        return {"t": round(time.time(), 3), "load1": float(open("/proc/loadavg").read().split()[0]), "jiffies": [int(x) for x in cpu]}
    except (OSError, ValueError, IndexError):
        return None


class MachineLog:
    """Samples `cpu_sample` once a second on a thread of its own while the passes of the overhead run, and marks where each pass starts and ends (wall clock), so that a slow request can be placed in a pass and the
    machine's load, iowait and steal in that pass read off. Used only with `--per-request yes`; it makes no number of the summary."""

    def __init__(self) -> None:
        import threading
        self.samples: list[dict] = []
        self.passes: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(1.0):
            x = cpu_sample()
            if x:
                self.samples.append(x)

    def __enter__(self):
        x = cpu_sample()
        if x:
            self.samples.append(x)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        x = cpu_sample()
        if x:
            self.samples.append(x)

    def timed(self, kind: str, rep: int, fn, *a):
        t0 = time.time()
        out = fn(*a)
        self.passes.append({"kind": kind, "repetition": rep, "t0": round(t0, 3), "t1": round(time.time(), 3)})
        return out


DEFAULT_ORDER_SEED = "20261125"   # the seed of the per-request order when `--order-seed` is not given; recorded in the run file (`request_order`)


def order_seed(args: dict):
    """The seed of the interleaved order for this command: `--order-seed S`, else the default seed; `--order per_pass` (the old pairing: the whole situation on one side, then on the other, the side that goes first alternating by repetition) gives None.
    The old pairing is kept only so that a test can show its bias."""
    mode = args.get("--order", "per_request")
    if mode not in ("per_request", "per_pass"):
        sys.exit(f"--order is per_request (the default) or per_pass, not {mode!r}")
    return None if mode == "per_pass" else (args.get("--order-seed") or DEFAULT_ORDER_SEED)


def part_overhead(reps: int, repo: str = "memory", aa: bool = False, per_request: bool = False, seed=None) -> dict:
    log = MachineLog() if per_request else None
    if log is None:
        return _part_overhead(reps, repo, aa, per_request, None, seed)
    with log:
        return _part_overhead(reps, repo, aa, per_request, log, seed)


def _part_overhead(reps: int, repo: str, aa: bool, per_request: bool, log, seed=None) -> dict:
    ORDER_STATS["requests"] = ORDER_STATS["primary_first"] = 0
    """The same requests of the grid with the access check on and switched off (`unrestricted`: every person is served the newest version of everything), in one process,
    both sides read from the same world and repository (`PairedRun`), the side that goes first alternating from one repetition to the next, after a warm-up. A request is
    paired with itself. The cost of the check is given two ways, per channel (`by_channel`): the decision step's own time, and on minus off over the requests whose answers
    are the same on both sides; the medians over all requests are kept beside them."""
    paired_pass(True, repo)
    on: list[list[float]] = []
    off: list[list[float]] = []
    first: dict = {}
    empty: dict = {}
    decision: list[list[float]] = []
    for rep in range(reps):
        done = dict(zip((True, False), paired_pass(rep % 2 == 0, repo, None if seed is None else f"{seed}-real-r{rep}") if log is None else log.timed("overhead", rep, paired_pass, rep % 2 == 0, repo, None if seed is None else f"{seed}-real-r{rep}")))  # which side goes first alternates
        for check in (True, False):
            empty.setdefault("with_check" if check else "check_off", empty_lists(done[check]))  # the answers are the same in every repetition
        for check, sink in ((True, on), (False, off)):
            reads = [r for r in done[check] if r["channel"] in READ]
            first.setdefault(check, reads)
            sink.append([r["ms"] * 1000 for r in reads])
        decision.append([r["decision_us"] for r in (decision_pass(repo) if log is None else log.timed("decision", rep, decision_pass, repo))])
    n = len(on[0])
    mean = lambda runs: [sum(run[i] for run in runs) / len(runs) for i in range(n)]  # a request's time: the mean of its repetitions
    t_on, t_off = mean(on), mean(off)
    extra = [a - b for a, b in zip(t_on, t_off)]
    aa_out = None
    a_runs: list[list[float]] = []
    b_runs: list[list[float]] = []
    if aa:  # the A/A control, in the same run on the same machine: both slots with the check on, against the real effect
        paired_pass_aa(True, repo)
        a_first = None
        for rep in range(reps):
            done = dict(zip((True, False), paired_pass_aa(rep % 2 == 0, repo, None if seed is None else f"{seed}-aa-r{rep}") if log is None else log.timed("aa", rep, paired_pass_aa, rep % 2 == 0, repo, None if seed is None else f"{seed}-aa-r{rep}")))
            for slot, sink in ((True, a_runs), (False, b_runs)):
                reads = [r for r in done[slot] if r["channel"] in READ]
                a_first = a_first or reads
                sink.append([r["ms"] * 1000 for r in reads])
        if len(a_runs[0]) != n:
            raise SystemExit("the A/A passes asked another number of read requests than the overhead passes: nothing is compared")
        t_a, t_b = mean(a_runs), mean(b_runs)
        same_all = [i for i in range(n) if first[True][i]["got"] == first[False][i]["got"]]
        cells = {"all": list(range(n))}
        for ch in sorted({r["channel"] for r in first[True]}):
            cells[ch] = [i for i in range(n) if first[True][i]["channel"] == ch]
        aa_out = {"rule": f"adopted iff the 95% interval of the A/A gap (slot False minus slot True, both with the check on, paired by request, paths resampled) includes 0 AND |gap| < {AA_GAP_PCT_MAX:g}% of |effect| (on minus off over the requests whose answers are the same)", "cells": {}}
        for name, idx in cells.items():
            same = [i for i in idx if i in set(same_all)]
            if len(same) < 30:
                aa_out["cells"][name] = {"requests": len(idx), "same_answer_requests": len(same), "adopted": None, "reason": "under 30 requests with the same answer: descriptive only"}
                continue
            eff = sum(t_on[i] - t_off[i] for i in same) / len(same)
            aa_out["cells"][name] = aa_verdict([t_b[i] - t_a[i] for i in same], [(first[True][i]["workflow"], first[True][i]["path"]) for i in same], eff)
        decided = [c["adopted"] for c in aa_out["cells"].values() if c["adopted"] is not None]
        aa_out["adopted"] = bool(decided) and all(decided)
    diagnostic = {}
    if seed is not None:  # recorded only when the interleaved order is used: the summary keys are otherwise unchanged
        diagnostic["request_order"] = {"mode": "every request read on both sides at once, the side that goes first drawn at random per request (the same for the real pass and the A/A slots)", "seed": seed,
                                       "requests_read": ORDER_STATS["requests"], "primary_side_first_share": round(ORDER_STATS["primary_first"] / max(1, ORDER_STATS["requests"]), 4)}
    if per_request:  # a diagnostic field only: every request's time in every repetition, so that a gap can be traced to the requests that carry it; no number of the summary is derived from it
        diagnostic["per_request"] = {"request_key": list(PAIR_KEY), "requests": [[r.get(k) for k in PAIR_KEY] for r in first[True]], "unit": "microseconds",
                                      "check_slot_read_first_by_repetition": [rep % 2 == 0 for rep in range(reps)], "machine": {"passes": log.passes, "samples": log.samples, "jiffies_order": ["user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal"]}, "answers_same_on_both_sides": [first[True][i]["got"] == first[False][i]["got"] for i in range(n)],
                                      "with_check_us": [[round(x, 1) for x in run] for run in on], "check_off_us": [[round(x, 1) for x in run] for run in off],
                                      **({"aa_slot_true_us": [[round(x, 1) for x in run] for run in a_runs], "aa_slot_false_us": [[round(x, 1) for x in run] for run in b_runs]} if aa else {})}
    return {"repetitions": reps, "read_requests": n, **({"aa_control": aa_out} if aa else {}), **diagnostic, "with_check_us": stats(t_on), "check_off_us": stats(t_off), "extra_per_request_us": stats(extra),
            "ratio_of_medians": round(statistics.median(t_on) / statistics.median(t_off), 2),
            "requests_per_second": {"with_check": round(n / (sum(t_on) / 1e6)), "check_off": round(n / (sum(t_off) / 1e6))},
            "empty_lists": empty,
            "by_channel": paired_overhead(first[True], first[False], t_on, t_off, mean(decision)),
            "note": "each request's time is the mean over the repetitions, paired by request. extra_per_request_us is over all requests, including those whose answers "
                    "differ, where the side with the check off does other work: the cost of the check is by_channel's decision_step_us and extra_over_same_answers_us"}


# ── search with and without the filter ───────────────────────────────────────────────────

class Scope:
    """In place of the dict of versions a person may read: a fixed list of (document, version); the search reads only `items()`."""

    def __init__(self, items) -> None:
        self._items = list(items)

    def items(self):
        return self._items


def unit_table(world, corpus) -> dict:
    """Per unit of the world, the passages it holds, counted in one pass over the corpus: {unit: {"current": n, "every": n}}. The
    references are checked against it, so a reference built over the wrong documents does not check itself."""
    table: dict = {}
    for p in corpus.passages:
        doc = world.documents.get(p.doc)
        if doc is None:
            continue
        row = table.setdefault(world.unit_of(doc), {"current": 0, "every": 0})
        row["every"] += 1
        row["current"] += p.version == doc.timeline.version
    return table


def unit_scopes(world, corpus, units) -> tuple[dict, Scope]:
    """For a search with no access control over these units, whole: (the current version of each of their documents, every stored
    version of them). A system that indexes the current version of each document reads the first; one that indexes every version,
    the second."""
    docs = {d for d, doc in world.documents.items() if world.unit_of(doc) in set(units)}
    current = {d: world.documents[d].timeline.version for d in sorted(docs)}
    return current, Scope((d, v) for (d, v) in corpus.by_version if d in docs)


def check_references(visible, current: dict, every: Scope, corpus, table: dict, units, where: str) -> dict:
    """Fail closed: the current-version reference holds every document the filter may return, the every-version reference every
    (document, version) with passages that the filter may return, and each exactly the passages their units hold (from the unit
    table, counted apart from the references); otherwise the run stops. Returns the passages each holds."""
    if not set(visible) <= set(current):
        sys.exit(f"{where}: the current-version reference leaves out {len(set(visible) - set(current))} documents the asker may read")
    versions = {k for k in visible.items() if corpus.by_version.get(k)}
    if not versions <= set(every.items()):
        sys.exit(f"{where}: the every-version reference leaves out {len(versions - set(every.items()))} (document, version) the asker may read")
    held = {"current": len(corpus.candidates(current)), "every": sum(len(corpus.by_version.get(k, ())) for k in every.items())}
    want = {x: sum(table.get(u, {}).get(x, 0) for u in units) for x in ("current", "every")}
    if held != want:
        sys.exit(f"{where}: the references hold {held} passages, not the {want} their units hold")
    return want


def part_search(pairs: int) -> dict:
    U.setup()
    scored = [(i, q) for i, q in enumerate(U.G["questions"]) if q["kind"] != "status"]
    stride = max(1, round(len(scored) * 2 / pairs))  # up to two askers a question; looking an asker up costs the visible set of every person, so only the sampled questions are looked up
    chosen, items = [], len(scored) * 2
    for i, q in scored[::stride]:
        for cat, user, world, corpus in U.askers(q):
            chosen.append((i, q, cat, user, world, corpus))
        if len(chosen) >= pairs:
            break
    chosen = chosen[:pairs]
    sizes = {"synthetic passages": len(U.G["syn"][1].passages), "regulation passages": len(U.G["reg"][1].passages)}
    acc: dict = {}

    def add(key, seconds):
        acc.setdefault(key, []).append(seconds)

    def hybrid(corpus, text, vec, scope):
        return retrieve.fuse(corpus.search(text, scope, retrieve.HYBRID_DEPTH), corpus.similar(vec, scope, retrieve.HYBRID_DEPTH), limit=10)

    warmed = set()
    visible_passages, reference_passages, per_pair, tables = [], [], [], {}
    for n, (i, q, cat, user, world, corpus) in enumerate(chosen):
        if n % 25 == 0:
            print(f"  search: pair {n} of {len(chosen)}", flush=True)
        reg = q["workflow"] == "regulation_single"
        text, vec = q["text"], U.G["vec"][(q["id"], "question")]
        if id(corpus) not in warmed:  # the first call builds the matrix of vectors
            everything = U._everything(corpus)
            corpus.search(text, everything, 10)
            corpus.similar(vec, everything, 10)
            warmed.add(id(corpus))
        if id(world) not in tables:
            tables[id(world)] = unit_table(world, corpus)
        t = time.perf_counter()
        vis = world.visible(user, for_search=True)
        t_vis = time.perf_counter() - t
        visible_passages.append(sum(len(corpus.by_version.get(k, ())) for k in vis.items()))
        units = reference_units(world, vis)  # every unit holding a document the asker may read: the units StateGate's search touches
        current, every = unit_scopes(world, corpus, units)
        want = check_references(vis, current, every, corpus, tables[id(world)], units, f"search: pair {n}")
        reference_passages.append(want["current"])
        s = "regulation" if reg else "synthetic"
        # the passages each side searched, per pair: the filter's (what the person may read) beside each reference's
        per_pair.append({"pair": n, "corpus": s, "question": q["id"], "asker": user, "asker_category": cat, "units": units,
                         "filter_passages": visible_passages[-1], "current_versions_passages": want["current"], "every_version_passages": want["every"]})
        add((s, "visible set, single cold call", "filter"), t_vis)
        for mode, call in (("keyword", lambda sc: corpus.search(text, sc, 10)), ("semantic", lambda sc: corpus.similar(vec, sc, 10)), ("hybrid", lambda sc: hybrid(corpus, text, vec, sc))):
            for j, how in enumerate(rotated(("filter", "every", "current"), n)):  # the three in an order that turns from pair to pair
                scope = {"filter": vis, "every": every, "current": current}[how]
                _, dt = timed(lambda: call(scope))  # a warm-up, then the median of 3
                if how == "filter":
                    add((s, mode, "filter, search only"), dt)
                    add((s, mode, "filter, with the visible set"), dt + t_vis)
                else:
                    add((s, mode, "every version of the asker's units, no access control" if how == "every" else
                         "current versions of the asker's units, no access control"), dt)
    out = {"questions_as_written": True, "pairs": len(chosen), "of_about": items, "corpus": sizes, "store": "memory (in-process corpus); PostgreSQL was not used here",
           "timing": "each search a warm-up, then the median of 3, the filter and the two references in an order that turns from pair to pair; the visible set one call",
           "reference": "every unit that holds a document the asker may read, searched whole: its documents' current versions, and every stored version of them",
           "passages_median": {s: {"filter": statistics.median([r["filter_passages"] for r in per_pair if r["corpus"] == s]),
                                   "current_versions": statistics.median([r["current_versions_passages"] for r in per_pair if r["corpus"] == s])}
                               for s in sorted({r["corpus"] for r in per_pair})},
           "passages_per_pair": per_pair, "timings_ms": {}}
    for (s, mode, how), v in sorted(acc.items()):
        out["timings_ms"].setdefault(s, {}).setdefault(mode, {})[how] = stats(v, 1e-3)
    return out


# ── the cost of a state change ───────────────────────────────────────────────────────────

def part_change() -> dict:
    last: list[float] = []
    orig = {n: getattr(World, n) for n in ("act", "fire_event")}

    def timed(name):
        f = orig[name]
        depth = [0]

        def wrapper(self, *a, **k):
            depth[0] += 1
            t = time.perf_counter()
            try:
                return f(self, *a, **k)
            finally:
                depth[0] -= 1
                if depth[0] == 0:
                    last.append(time.perf_counter() - t)
        return wrapper

    for n in orig:
        setattr(World, n, timed(n))
    act_us, open_us, search_us, per_step_max = [], [], [], []
    checks = mismatches = steps = steps_new_version = 0
    try:
        for wf in WORKFLOWS:
            r = Run(wf, http=False)
            for path in r.ps.paths:
                odoc = r._oracle_doc(path.attrs)
                if not hasattr(odoc, "access"):
                    continue
                corpus = Corpus([], array.array("f"))
                seen_version = 0
                for sit, world in paths_mod.situations(r.ps, path, None):
                    new_version = sit.version > seen_version
                    n_before = len(corpus.passages)
                    for v in range(1, sit.version + 1):
                        if (r.spec.doc_id, v) not in corpus.by_version:
                            corpus.add(r.spec.doc_id, v, [text_of(r.spec.doc_id, v)], [vector_of(v)])
                    seen_version = sit.version
                    if sit.index == 0:
                        continue
                    step = path.steps[sit.index - 1]
                    odoc.apply(step.actor, step.action, step.input, step.event)
                    acted = last[-1]
                    steps += 1
                    steps_new_version += new_version and len(corpus.passages) > n_before
                    gw = DocumentService(world, corpus)
                    classes = classify(r.cast, odoc, r.terms)
                    worst = 0.0
                    for cls, person in representatives(classes).items():
                        serve, find = odoc.access(person), odoc.access(person, find=True)
                        t = time.perf_counter()
                        try:
                            got = gw.get_document(person, r.spec.doc_id)
                            got_open = (got["id"], got["version"])
                        except NotFound:
                            got_open = None
                        d_open = time.perf_counter() - t
                        t = time.perf_counter()
                        hits = {(h.doc, h.version) for h in gw.search(person, QUERY_WORDS, LIMIT)}
                        d_search = time.perf_counter() - t
                        checks += 2
                        mismatches += (got_open != ((r.spec.doc_id, serve) if serve is not None else None)) + (hits != ({(r.spec.doc_id, find)} if find is not None else set()))
                        open_us.append(d_open * 1e6)
                        search_us.append(d_search * 1e6)
                        worst = max(worst, d_open, d_search)
                    act_us.append(acted * 1e6)
                    per_step_max.append(worst * 1e6)
    finally:
        for n, f in orig.items():
            setattr(World, n, f)
    return {"accepted_steps": steps, "of_which_the_step_added_a_version": steps_new_version, "checks_after_a_step": checks, "disagreements_with_the_oracle": mismatches,
            "action_us": stats(act_us), "next_request_open_us": stats(open_us), "next_request_search_us": stats(search_us), "slowest_of_the_next_requests_per_step_us": stats(per_step_max),
            "index_writes_by_an_action": 0,
            "note": "the action call receives no index: it appends to the document's history. The first request after it is already answered from the new history for every person class."}


def threads_pinned() -> dict:
    """The thread settings as numpy saw them when it loaded, or the run stops: set here before numpy loads, or already 1 when the
    process started."""
    if NUMPY_BEFORE_PIN and any(THREADS_BEFORE[k] != v for k, v in THREADS.items()):
        sys.exit(f"numpy was loaded before the thread settings {THREADS} were made (as started: {THREADS_BEFORE}); "
                 "run the bench as python -m evalkit.bench, or start it with them set")
    if any(os.environ.get(k) != v for k, v in THREADS.items()):
        sys.exit(f"the thread settings are {[os.environ.get(k) for k in THREADS]}, not {THREADS}")
    return dict(THREADS)


def wait_until_idle(limit: float, wait_s: float, busy_ok: bool, load=None, sleep=None) -> dict:
    """Wait (up to wait_s seconds, every 15 s) for the one-minute load average to fall to `limit` or below; then the run goes on.
    Still above it: the run stops, unless busy_ok, which the run file records."""
    load, sleep = load or os.getloadavg, sleep or time.sleep
    waited, now = 0.0, load()
    while now[0] > limit and waited < wait_s:
        sleep(15)
        waited += 15
        now = load()
    if now[0] > limit and not busy_ok:
        sys.exit(f"the machine is not idle: one-minute load average {now[0]:.2f} above {limit} after {waited:.0f} s; "
                 "run the bench on an idle machine (or --busy-ok yes)")
    return {"load_limit": limit, "load_average_at_check": [round(x, 2) for x in now], "waited_s": waited,
            "ran_busy": bool(now[0] > limit)}


def main(argv: list[str]) -> int:
    args = dict(zip(argv[::2], argv[1::2]))
    only = set((args.get("--only") or "decision,overhead,search,change").split(","))
    repo = args.get("--repo", "memory")
    if repo not in REPOS:
        sys.exit(f"--repo is memory or postgres, not {repo!r}")
    if repo == "postgres" and not os.environ.get("DATABASE_URL"):
        sys.exit("--repo postgres needs DATABASE_URL")
    threads = threads_pinned()
    idle = wait_until_idle(LOAD_LIMIT, float(args.get("--wait-load", 600)), args.get("--busy-ok") == "yes")
    res = {"provenance": commit_record(), "data_sha": data_sha(),  # the commit and tree the run was made by, and the data it read
           "hardware": hardware(), "threads": threads, "idle_check": idle, "conditions_at_start": conditions(),
           "model_calls": 0, "database_url_set": bool(os.environ.get("DATABASE_URL")),
           "repo": {"decision": repo, "overhead": repo, "search": "memory", "change": "memory"}}
    t0 = time.time()
    for name, fn in (("decision", lambda: part_decision(int(args.get("--reps", 5)), repo)), ("overhead", lambda: part_overhead(int(args.get("--reps", 5)), repo, args.get("--aa") == "yes", args.get("--per-request") == "yes", order_seed(args))), ("search", lambda: part_search(int(args.get("--pairs", 300)))), ("change", part_change)):
        if name in only:
            t = time.time()
            res[name] = fn()
            res[name]["seconds"] = round(time.time() - t, 1)
            print(f"{name}: {res[name]['seconds']} s", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    res["conditions_at_end"] = conditions()
    out = Path(args.get("--out", ROOT / "eval" / "results" / "runs" / "bench" / "bench.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
