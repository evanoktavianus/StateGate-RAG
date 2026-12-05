"""Write-side times through the HTTP API with PostgreSQL: a document approval that widens access, and a workflow version swap.

    python -m evalkit.doccost.holdtimes all --dsn "host=SOCK port=P user=postgres" --database stategate --namespace union --files DIR \
        --pairs PAIRS --size x1 --out-dir OUT [--readers 8,0] [--repeats 3] [--swaps 10] [--budget-seconds 3300]
    python -m evalkit.doccost.holdtimes summary --out-dir OUT

`all` is the one entry point. It writes OUT/plan.json once, then runs the pieces not yet complete, one after the other; a piece is one
number of readers and one repeat, a folder OUT/r<readers>_k<repeat> with its raw rows and `piece.json`, and holds both parts: the
approvals, then the swaps. When the next piece would not fit in `--budget-seconds` it stops with exit status 75; the same command
line goes on from there. When every piece is complete it writes OUT/summary.json (exit 1 if any check failed). A piece starts by
stopping the server and clients its own folder lists from an earlier call that was killed (no other process, whatever its port) and
dropping its own copy database if one is left. A piece that failed as a whole is run once more (the first attempt's folder is kept
as <piece>_first_attempt); if it fails again it is reported failed. `--plan-only` makes the plan, prints the pieces and runs nothing.

The collection's database is never written: every piece works on a new database made from it as a template (`CREATE DATABASE ...
TEMPLATE ... STRATEGY FILE_COPY`), dropped at the end of the piece. The world loaded from each copy must have the digest
(`collection.world_digest`) the plan recorded, so every piece starts from the same state; a piece whose copy has another digest sends
nothing and fails as a whole.

The server of a piece is one process: `httpserve.build_app` (the engine's HTTP application, opened as a deployed server opens it,
written through to PostgreSQL, timers off), uvicorn with the settings of `httpserve.serve`, the host's list of releasers set to two
people. Around it, in the server process only: the engine's `lock.on_wait` hook (called by the engine at the end of every hold of the
world's reader-writer lock) and a timer around `World._evaluate` (the checks of a release, run on a copy of the world with no lock
held) add what they measured to the request being answered, and a response header (`x-lock-holds`) carries it to the client. A hold
taken inside another hold is reported by the engine as well; which holds are inside which is counted per thread as the lock is
entered and left (never guessed from times), and only the outermost counts. The waits and the times held are the engine's own,
measured inside its lock; the counting wrappers around the lock's `reading` and `writing` and the timer around the checks are this
harness's, installed in the test server only (`LOCK_MEASUREMENT`, kept in every piece's record).

Before anything is timed, in this order: the first writes of the piece are sent untimed (rows with `timed: false`): the warm-up
approvals of the plan, and for every workflow a swap to text B and back to text A, so that the write statements are prepared, both
texts of every workflow are stored, and what the first write after a start does (it writes every person, workspace and document row)
is over; a piece that has no such first write fails as a whole. Then the run waits until PostgreSQL's autovacuum has nothing left to
do on the collection's tables (no table past its vacuum or analyse threshold, no autovacuum worker in the database; if that is not
reached within `--autovacuum-wait-max` seconds the piece fails as a whole); then settling searches (`httpclient.settle_server`: every prepared statement of the server's
database session has run six times) and one round of every read request. Whether a table was vacuumed or analysed is read three times
(before the server starts, just before the clients start, after the server has stopped): if one of the unit tables (documents,
passages, histories: what requests read and write) or of the workflow tables was vacuumed or analysed during the timed writes, or
an autovacuum worker is still at work on one when the piece ends, the piece fails as a whole; for any other table it is recorded.
`--no-autovacuum-tables` switches autovacuum off for named tables of each copy (never of the collection); what the copy then holds
is read back and recorded. The plan works out, per unit, the history rows a piece inserts (its approvals and the document actions
beside the swaps) against the table's analyse and vacuum thresholds, and a size whose pieces would pass one is not run. The rows each part wrote per table and the checkpoints started during the
timed writes are recorded. Clients run on the same machine as the server.

Part `approvals`. Documents that have an action their people may take now, without input, that moves the document and gives it to
more people while nobody loses it. Which documents is fixed by a mix: a number of approvals per class (workflow, state, action), the
same at every size (`MIX`, and `WARM_MIX` for the untimed first ones); per class the first qualifying documents in identifier order;
the approvals are sent one workflow after the other in turn. A size that cannot supply the mix is not run. Who gains the document is
the independent oracle's answer (evalkit.oracle) before and after the action. Per approval the run records: the client's request
time; the writer-lock wait and hold of the request; for up to `--first-readers` of the people who gain, their first list request after
the approval and their next; and, from the readers' rows, the reader-lock wait of the reads that themselves asked for the reader lock
while the approval waited for or held the writer lock (the lock window: from the moment the request asked for the writer lock to
the moment it let it go, on the machine's one clock; each read's row holds the moment it asked), how many such reads there were per
approval and the longest of their waits. The reads whose request merely overlaps the window or the whole request are given apart,
named for what they are. After the approvals the state of every approved document, as the API shows it, must be the plan's (one
digest, the same in every repeat) before any timed swap; if an approval failed its checks the swaps of the piece are left out too.
Checks: every person who gains was refused the document before (404) and opens it after at the oracle's version; `--outsiders` people
who have no access after are refused; the action answered 200 accepted; after the server has stopped, the world loaded again from
PostgreSQL holds every document in the state the oracle gives.

Part `swaps`. Every workflow whose released text has a guidance line: text A is the released text, text B the same text with
" (text B)" added to every guidance. For each workflow in turn, `--swaps` times, the other text is released (POST
/workflows/{name}/release, which waits for a second person because the guidance differs) and approved by the second releaser (POST
.../releases/{id}/approve, which makes the swap). Per swap: both client request times; of each request the reader-lock hold of the
copy taken for the checks, the time of the checks made with no lock held (and, inside it, how long they waited for the reader lock
they take for a moment), and the writer-lock wait and hold (the release's is the note in the release log, the approval's is the swap
with its write to PostgreSQL); the reader-lock wait of the reads and the writer-lock wait of the document actions in the lock window
of either request. With readers, `--beside-writers` clients send document actions beside the swaps: one action at every
`--swaps-per-action`-th timed swap (4: 20 actions for 80 swaps, the same at every size), on `--cycle-docs` documents in turn that two
actions move forth and back (a size that has fewer is not run), each sent to arrive about when the swap's approval asks for the
writer lock (the time the last approval took to that moment after it was sent). Checks: the release answers pending and the approval accepted with
the digest of the text; a dry-run release of the same text is then refused as the version in force; a document of the workflow opened
by its author shows the guidance of that text; after the server has stopped, the world loaded again holds the expected version of
every workflow.

Readers (`--readers`, default 8 and 0): client processes, each with its own connection, going round the first 120 entries of the
fixed pairs list from different places, sending keyword, vector and hybrid searches, the list and the open of each entry for the whole
piece. Every answer must be 200 and hold only what the asker could read at the start, apart from the documents the piece writes. With
0 readers the writes are alone.

Any failed check is listed in the piece and in the summary and makes both fail. An event that failed its own checks is kept in the
raw rows and left out of every figure; a piece that failed as a whole (its start digest, its first writes, a client that died or
failed, the state loaded again, autovacuum on a table the requests use) has all its events left out; the summary says how many. A
cell (a part with one number of readers, its repeats together) with fewer valid timed events than `--min-approvals` (20) or
`--min-swaps` (40) is reported as too few: its numbers of events, no median, and the summary fails.
Times in the rows are seconds; `t0`/`t1` and the lock moments are CLOCK_MONOTONIC, one clock for every process of the machine. The
summary is in milliseconds: medians and 95th percentiles with bootstrap intervals (`stats.summary`: 2,000 resamples, seed 1, whole
documents or workflows resampled), each with the number of events it rests on."""
from __future__ import annotations

import argparse
import bisect
import contextvars
import hashlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import approvals, collection, httpclient, pairs as pairs_mod, record, run as run_mod, stages, stats, store
from .agents import mono

HEADER = "x-lock-holds"
MARK = " (text B)"
READ_CHANNELS = ("keyword", "vector", "hybrid", "list", "open")
PARTS = ("approvals", "swaps")
BUDGET_EXIT = 75
WORKFLOW_TABLES = ("workflows", "workflow_versions", "workflow_releases")
LOCK_MEASUREMENT = ("installed by this harness in the server process, not part of the engine: the engine's own hook lock.on_wait reports each hold's wait and time held, "
                    "measured by the engine inside its lock (the time held runs from the lock being got to its being let go); the lock instance's reading() and writing() are "
                    "wrapped by the harness only to count, per thread, which holds are open around a hold (a few attribute reads outside the engine's measured interval); a "
                    "timer of the harness runs around World._evaluate; the moments on the machine clock (asked, let go) are worked out from the harness's clock reading at "
                    "the report and the engine's two durations")
MIN_EVENTS = {"approvals": 20, "swaps": 40}  # valid timed events a cell needs for its figures to be given
STATS_SETTLE = 11.0 # seconds within which a database session's table statistics reach the shared counters

# Timed approvals per class (workflow/state/action), the same at every size: 30 over the seven workflows that have such an action.
MIX = {
    "card1_policy_analysis_simple/working_document/mark_finalized": 5,
    "card2_policy_analysis_individual/group_head_review/pass_to_leadership": 2,
    "card2_policy_analysis_individual/submitted/hand_over": 1,
    "card2_policy_analysis_individual/working_document/submit_for_review": 1,
    "card5_policy_analysis_sensitive/decision_taken/release": 2,
    "card5_policy_analysis_sensitive/group_head_review/pass_to_leadership": 1,
    "card5_policy_analysis_sensitive/working_document/submit_for_review": 1,
    "knowledge_asset/disseminated/start_update": 3,
    "policy_analysis_other_unit_single/group_head_review/pass_to_leadership": 2,
    "policy_analysis_other_unit_single/handed_over/share": 1,
    "policy_analysis_other_unit_single/submitted/hand_over": 1,
    "policy_analysis_other_unit_single/working_document/submit_for_review": 1,
    "policy_analysis_team_single/group_head_review/pass_to_leadership": 2,
    "policy_analysis_team_single/submitted/hand_over": 1,
    "policy_analysis_team_single/working_document/submit_for_review": 1,
    "regulation_single/working_draft/submit_for_review": 5,
}
# The untimed first approvals per class, the same at every size.
WARM_MIX = {
    "card1_policy_analysis_simple/working_document/mark_finalized": 1,
    "card2_policy_analysis_individual/group_head_review/pass_to_leadership": 1,
    "card5_policy_analysis_sensitive/group_head_review/pass_to_leadership": 1,
    "policy_analysis_other_unit_single/group_head_review/pass_to_leadership": 1,
    "policy_analysis_team_single/group_head_review/pass_to_leadership": 1,
    "regulation_single/working_draft/submit_for_review": 1,
}


# ── the server ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────

HOLDS: contextvars.ContextVar = contextvars.ContextVar("holdtimes_spans", default=None)


class _Counted:
    """A hold of the lock that notes, for the thread that takes it, which holds it is inside: the engine's own context manager is
    entered and left unchanged; when it has reported its hold (`lock.on_wait`), the report gets the number of writer holds and of
    reader holds of this thread that are still open around it."""

    __slots__ = ("inner", "kind", "local")

    def __init__(self, inner, kind: str, local) -> None:
        self.inner, self.kind, self.local = inner, kind, local

    def __enter__(self):
        out = self.inner.__enter__()
        if getattr(self.local, "open", None) is None:
            self.local.open = []
        self.local.open.append(self.kind)
        return out

    def __exit__(self, *exc):
        still = self.local.open
        still.pop()
        self.local.last = None
        out = self.inner.__exit__(*exc)
        span = getattr(self.local, "last", None)
        if span is not None:
            span[4], span[5] = still.count("write"), still.count("read")
        return out


def install_hold_timers(world) -> None:
    """Adds to the request being answered every hold of the world's lock (the engine's own `lock.on_wait`: kind, waited, held, at the
    end of the hold) and every run of the release checks (`World._evaluate`, which holds no lock). A span is [kind, waited, held, the
    clock when it was reported, writer holds of the thread open around it, reader holds open around it, inside the release checks].
    The lock's `reading` and `writing` on this lock instance return the engine's context manager inside a counter of the thread's open
    holds; the checks are timed by a subclass given to this world instance, so that a copy the host makes of the world runs its own.
    Nothing the engine does is changed."""
    base = type(world)
    lock = world.lock
    local = threading.local()
    reading, writing = lock.reading, lock.writing

    def on_wait(kind, waited, held):
        span = [kind, waited, held, mono(), None, None, getattr(local, "checks", 0) > 0]
        local.last = span
        spans = HOLDS.get()
        if spans is not None:
            spans.append(span)

    class Timed(base):
        def _evaluate(self, *args, **kwargs):
            t = mono()
            local.checks = getattr(local, "checks", 0) + 1
            try:
                return base._evaluate(self, *args, **kwargs)
            finally:
                local.checks -= 1
                spans = HOLDS.get()
                if spans is not None:
                    end = mono()
                    spans.append(["evaluate", 0.0, end - t, end, None, None, False])

    world.__class__ = Timed
    lock.reading = lambda: _Counted(reading(), "read", local)
    lock.writing = lambda: _Counted(writing(), "write", local)
    lock.on_wait = on_wait


class HoldHeaders:
    """ASGI: a list of spans per request, sent back in the `x-lock-holds` response header with the moment the application was entered
    and the time to the response start. The list belongs to the request (a context variable, carried to the thread that answers it)."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        spans: list = []
        token = HOLDS.set(spans)
        t0 = mono()

        async def timed_send(message):
            if message["type"] == "http.response.start":
                value = json.dumps({"t": t0, "total": mono() - t0, "spans": spans}, separators=(",", ":"))
                message = {**message, "headers": [*message.get("headers", []), (HEADER.encode(), value.encode())]}
            await send(message)

        try:
            await self.app(scope, receive, timed_send)
        finally:
            HOLDS.reset(token)


def serve(args) -> None:
    import anyio.to_thread
    import uvicorn

    from . import httpserve

    args.role, args.timers, args.askers = "normal", "off", None
    args.releasers = [p for p in (args.releasers or "").split(",") if p]
    app, world, info = httpserve.build_app(args)
    install_hold_timers(world)
    app = HoldHeaders(app)
    info["releasers"] = args.releasers
    info["hold_timers"] = LOCK_MEASUREMENT
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    kw = dict(host="127.0.0.1", port=args.port, log_level="warning", lifespan="off", workers=1, access_log=False, timeout_keep_alive=httpserve.KEEP_ALIVE)
    config = uvicorn.Config(app, **kw)
    server = uvicorn.Server(config)
    orig = server.startup

    async def startup(sockets=None):
        limiter = anyio.to_thread.current_default_thread_limiter()
        info["limits"] = {"uvicorn": {**{k: v for k, v in kw.items() if k != "host"}, "http": config.http, "loop": config.loop, "limit_concurrency": config.limit_concurrency,
                                      "backlog": config.backlog, "uvicorn_version": uvicorn.__version__},
                          "thread_pool_tokens": limiter.total_tokens, "pg_read_pool": info.get("pg_read_pool"),
                          "reader_writer_lock": "docflow.stores.workflow_releases.ReadWriteLock (many readers, one writer, a waiting writer first)"}
        with open(os.open(run / f"server_{args.port}.json", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            json.dump(info, f, default=str)
        await orig(sockets)
        (run / f"ready_{args.port}.json").write_text(json.dumps({"port": args.port, "pid": os.getpid(), "at": record.now()}))

    server.startup = startup
    server.run()


# ── what a response says about the lock (pure) ─────────────────────────────────────────────────────────────────────────────────

def lock_times(header: dict | None) -> dict:
    """One request's times from its header: the writer lock (the holds with no writer hold of their thread around them: how many, the
    wait for it, the time held, when it was asked for and when it was let go), the reader lock outside any hold of the request (the
    wait, the time held), the release checks made with no lock held (their time, and inside it the reader lock they take for a moment
    to read which documents the world holds: the wait for it and the time held), and the server's total."""
    if not header:
        return {}
    spans = header.get("spans", [])
    writes = [s for s in spans if s[0] == "write" and not s[4]]
    outer = [s for s in spans if s[0] == "read" and not s[4] and not s[5]]
    within = [s for s in outer if s[6]]
    reads = [s for s in outer if not s[6]]
    checks = [s for s in spans if s[0] == "evaluate"]
    return {"server_t": header.get("t"), "server_total": header.get("total"),
            "write_holds": len(writes), "write_wait": sum(s[1] for s in writes), "write_hold": sum(s[2] for s in writes),
            "write_asked": min((s[3] - s[2] - s[1] for s in writes), default=None), "write_end": max((s[3] for s in writes), default=None),
            "read_holds": len(reads), "read_wait": sum(s[1] for s in reads), "read_hold": sum(s[2] for s in reads),
            "read_asked": min((s[3] - s[2] - s[1] for s in reads), default=None),
            "checks": len(checks), "checks_no_lock": sum(s[2] for s in checks), "checks_read_wait": sum(s[1] for s in within), "checks_read_hold": sum(s[2] for s in within)}


def header_of(resp) -> dict | None:
    raw = resp.headers.get(HEADER)
    return json.loads(raw) if raw else None


def timed_call(conn, method: str, path: str, token: str, body=None):
    """(response, its row: the client's clock around the request, the client's wait, the status and the lock times)."""
    t0 = mono()
    r = conn.call(method, path, token, body)
    t1 = mono()
    return r, {"t0": t0, "t1": t1, "client": r.seconds, "status": r.status, **lock_times(header_of(r))}


def _json(resp) -> dict:
    try:
        out = json.loads(resp.body)
    except ValueError:
        return {}
    return out if isinstance(out, dict) else {}


# ── the plan ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def spaced(xs: list, k: int) -> list:
    """Up to `k` of `xs`, evenly spaced from the first."""
    n = len(xs)
    return list(xs) if n <= k else [xs[(i * n) // k] for i in range(k)]


def take_in_turn(groups: dict) -> list:
    """Every item of `groups` ({name: list}), one from each group in name order, round after round; a group that has run out is
    passed over."""
    live = {g: list(items) for g, items in sorted(groups.items()) if items}
    out: list = []
    at = 0
    while live:
        for g in list(live):
            if at < len(live[g]):
                out.append(live[g][at])
            else:
                del live[g]
        at += 1
    return out


def needs_input(name: str, t, timeline) -> bool:
    return bool(name == "upload" or t.assign or t.choose or t.event is not None or not t.applies(timeline.choices()))


def actor_of(world, doc, timeline, action: str):
    """(person, the timeline after) for the first person the engine lets take `action` now: the document's own people first (author,
    invited, assigned), then everyone, in identifier order; (None, None) if nobody may."""
    near = [p for p in approvals._people(doc, timeline) if p in world.users]
    for p in [*near, *(u for u in sorted(world.users) if u not in near)]:
        nxt = approvals._try(world, doc, timeline, p, action)
        if nxt is not None:
            return p, nxt
    return None, None


def gains(before: dict, after: dict) -> tuple[dict, list]:
    """({person: version} of the people who read nothing before and a version after, the people who read a version before and nothing after)."""
    return ({p: v for p, v in sorted(after.items()) if v is not None and before.get(p) is None},
            sorted(p for p, v in before.items() if v is not None and after.get(p) is None))


def widening_of(world, doc_id: str, action: str, policies: dict, first_readers: int, outsiders: int) -> dict:
    """What the plan holds for `action` on the document, with `qualifies` (it moves the document, somebody gains it to open and nobody
    loses it to open or to find) or `why` not. The engine, tried on the timeline in this process, says who may take the action; the
    oracle says who reads the document before and after."""
    from . import histories

    doc = world.documents[doc_id]
    tl = doc.timeline
    out = {"doc": doc_id, "workflow": doc.workflow, "state": tl.state, "action": action, "qualifies": False}
    t = world.workflows[doc.workflow].states[tl.state].get(action)
    if t is None or needs_input(action, t, tl):
        return {**out, "why": "it is not an action of the state that needs no input"}
    by, nxt = actor_of(world, doc, tl, action)
    if by is None:
        return {**out, "why": "nobody may take it"}
    if nxt.state == tl.state:
        return {**out, "why": "it does not move the document"}
    oracle = histories._oracle_doc(world, doc_id, tl.entries, policies)
    people = sorted(world.users)
    before = {find: {p: oracle.access(p, find=find) for p in people} for find in (False, True)}
    got = oracle.apply(by, action, {})
    if not got.allowed:
        return {**out, "why": f"the oracle refuses it ({got.reason}) where the engine accepts it", "problem": True}
    if oracle.state != nxt.state:
        return {**out, "why": f"the oracle moves to {oracle.state}, the engine to {nxt.state}", "problem": True}
    after = {find: {p: oracle.access(p, find=find) for p in people} for find in (False, True)}
    gained_open, lost_open = gains(before[False], after[False])
    gained_find, lost_find = gains(before[True], after[True])
    if not gained_open or lost_open or lost_find:
        return {**out, "why": "nobody gains it" if not gained_open else "somebody loses it"}
    without = [p for p in people if after[False][p] is None]
    return {**out, "qualifies": True, "by": by, "to": nxt.state, "gained_open": gained_open, "gained_find": gained_find,
            "readers_before": sum(v is not None for v in before[False].values()), "first_readers": spaced(sorted(gained_open), first_readers),
            "outsiders": spaced(without, outsiders)}


def plan_approvals(world, mix: dict, warm_mix: dict, first_readers: int = 8, outsiders: int = 8) -> dict:
    """The approvals of the mix: per class the first qualifying documents in identifier order, the first `mix[class]` timed and the
    next `warm_mix[class]` for the untimed first writes; each list in the order sent (one workflow after the other in turn). `short`
    names every class that has fewer than the mix asks."""
    policies: dict = {}
    looked = {"classes": {}, "problems": []}
    timed: dict = {}
    warm: dict = {}
    short = {}
    for key in sorted(set(mix) | set(warm_mix)):
        workflow, state, action = key.split("/")
        need_timed, need = mix.get(key, 0), mix.get(key, 0) + warm_mix.get(key, 0)
        ids = sorted(d for d, doc in world.documents.items() if doc.workflow == workflow and doc.timeline.state == state)
        note = looked["classes"][key] = {"documents": len(ids), "tried": 0, "qualified": 0, "asked": need, "why_not": {}}
        found = []
        for d in ids:
            if len(found) >= need:
                break
            item = widening_of(world, d, action, policies, first_readers, outsiders)
            note["tried"] += 1
            if item.get("problem"):
                looked["problems"].append({k: item[k] for k in ("doc", "action", "why")})
            if item["qualifies"]:
                found.append(item)
            else:
                note["why_not"][item["why"]] = note["why_not"].get(item["why"], 0) + 1
        note["qualified"] = len(found)
        if len(found) < need:
            short[key] = {"found": len(found), "asked": need}
        timed.setdefault(workflow, []).extend(found[:need_timed])
        warm.setdefault(workflow, []).extend(found[need_timed:need])
    cls = lambda items: _count(f"{i['workflow']}/{i['state']}/{i['action']}" for i in items)
    timed_list, warm_list = take_in_turn(timed), take_in_turn(warm)
    return {"timed": timed_list, "warm": warm_list, "mix": dict(sorted(mix.items())), "warm_mix": dict(sorted(warm_mix.items())),
            "approvals_by_class": cls(timed_list), "warm_by_class": cls(warm_list), "by_workflow": _count(i["workflow"] for i in timed_list),
            "short": short, "looked": looked}


def _count(keys) -> dict:
    out: dict = {}
    for k in keys:
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


GUIDANCE = re.compile(r'(guidance:\s*")((?:[^"\\]|\\.)*)(")')


def text_b(text: str) -> str:
    """The workflow text with " (text B)" added to the end of every guidance."""
    return GUIDANCE.sub(lambda m: m.group(1) + m.group(2) + MARK + m.group(3), text)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def plan_swaps(world, skip_docs=()) -> dict:
    """Per workflow: the two texts and their digests, how many documents it has, and a document whose author opens it and is shown a
    guidance (the witness of which text is in force); or why it is not swapped."""
    from docflow.stores.workflow_releases import check as check_release, machine_from_text, rules_changed

    out, left = [], {}
    for name in sorted(world.workflows):
        info = world.released.get(name) or {}
        a = info.get("text")
        if a is None:
            left[name] = "no released text"
            continue
        b = text_b(a)
        if b == a:
            left[name] = "its text has no guidance line"
            continue
        docs = [doc for doc in world.documents.values() if doc.workflow == name]
        ma, mb = world.workflows[name], machine_from_text(b)
        differs = rules_changed(ma, mb)
        problems = check_release(docs, ma, mb) + check_release(docs, mb, machine_from_text(a))
        if not differs or problems:
            left[name] = "text B is not a different version" if not differs else f"a document cannot be read under the other text: {problems[0]}"
            continue
        if sha256_text(a) != info.get("sha256"):
            left[name] = "the digest of the released text is not the one on record"
            continue
        witness = None
        for doc in sorted(docs, key=lambda d: d.id):
            if doc.id in skip_docs or world.readable_version(doc.id, doc.owner, for_search=False) is None:
                continue
            g = world.guidance(doc.id, doc.owner)
            if g:
                witness = {"doc": doc.id, "person": doc.owner, "guidance": {"A": g, "B": g + MARK}}
                break
        out.append({"name": name, "documents": len(docs), "texts": {"A": a, "B": b}, "shas": {"A": sha256_text(a), "B": sha256_text(b)},
                    "differs": differs, "witness": witness})
    return {"workflows": out, "not_swapped": left}


def find_cycles(world, n: int, skip=()) -> list:
    """Up to `n` documents, one per workflow in name order, that two actions without input move away and back: what a client that
    writes beside the swaps sends. [{doc, workflow, steps: [[person, action], [person, action]]}]"""
    out = []
    for name in sorted(world.workflows):
        if len(out) >= n:
            break
        machine = world.workflows[name]
        found = None
        tried = 0
        for d in sorted(d for d, doc in world.documents.items() if doc.workflow == name and d not in skip):
            doc = world.documents[d]
            tl = doc.timeline
            tried += 1
            if tried > 50:
                break
            for a1, t1 in sorted(machine.states[tl.state].items()):
                if needs_input(a1, t1, tl) or t1.requires is not None:
                    continue
                p1, tl1 = actor_of(world, doc, tl, a1)
                if p1 is None or tl1.state == tl.state:
                    continue
                for a2, t2 in sorted(machine.states[tl1.state].items()):
                    if needs_input(a2, t2, tl1) or t2.requires is not None:
                        continue
                    p2, tl2 = actor_of(world, doc, tl1, a2)
                    if p2 is not None and tl2.state == tl.state and approvals._try(world, doc, tl2, p1, a1) is not None:
                        found = {"doc": d, "workflow": name, "state": tl.state, "steps": [[p1, a1], [p2, a2]]}
                        break
                if found:
                    break
            if found:
                break
        if found:
            out.append(found)
    return out


def read_items(pairs_file: str, start: int, end: int, channels) -> list[dict]:
    """The entries [start, end) of the fixed list as read requests (those whose question has a stored vector)."""
    chosen, _ = run_mod.block(pairs_file, start, end)
    qs = pairs_mod.question_set()
    vecs = pairs_mod.vectors([p["question"] for p in chosen])
    out = []
    for i, p in enumerate(chosen):
        if p["question"] not in vecs:
            continue
        req = {"query": qs[p["question"]]["text"], "vector": vecs[p["question"]], "open_doc": p.get("open_doc")}
        out.append({"entry": start + i, "asker": p["asker"], "req": req, "channels": [c for c in channels if stages.available(c, req)]})
    return out


def tuple_counts(conn, schemas) -> dict:
    """Per table of the schemas: rows inserted, updated and deleted so far (pg_stat_all_tables)."""
    out = {}
    for s in schemas:
        for name, ins, upd, dele in conn.execute("SELECT relname, n_tup_ins, n_tup_upd, n_tup_del FROM pg_stat_all_tables WHERE schemaname = %s ORDER BY relname", (s,)).fetchall():
            out[f"{s}.{name}"] = [int(ins or 0), int(upd or 0), int(dele or 0)]
    return out


def tuple_changes(before: dict, after: dict) -> dict:
    """{table: [inserted, updated, deleted]} between two readings of `tuple_counts`, the tables with none left out."""
    out = {}
    for t in sorted(after):
        d = [x - y for x, y in zip(after[t], before.get(t, [0, 0, 0]))]
        if any(d):
            out[t] = d
    return out


def checkpoints(conn) -> dict:
    """The cluster's checkpoint counters (pg_stat_checkpointer: timed, requested, done)."""
    row = conn.execute("SELECT num_timed, num_requested, num_done FROM pg_stat_checkpointer").fetchone()
    return {"timed": int(row[0]), "requested": int(row[1]), "done": int(row[2])}


def past_threshold(row: dict, s: dict) -> bool:
    """Whether autovacuum has work on a table: its dead rows, its rows changed since the last analyse or its rows inserted since the
    last vacuum are past the cluster's thresholds (`s`: the autovacuum settings as numbers). Storage parameters of a table are not read."""
    n = max(row["reltuples"], 0.0)
    return (row["dead"] > s["autovacuum_vacuum_threshold"] + s["autovacuum_vacuum_scale_factor"] * n
            or row["changed"] > s["autovacuum_analyze_threshold"] + s["autovacuum_analyze_scale_factor"] * n
            or (s["autovacuum_vacuum_insert_threshold"] >= 0 and row["inserted"] > s["autovacuum_vacuum_insert_threshold"] + s["autovacuum_vacuum_insert_scale_factor"] * n))


def autovacuum_work(conn, schemas, quiet=()) -> dict:
    """The tables of the schemas autovacuum still has work on (`past_threshold`; tables whose autovacuum is switched off left out) and
    the autovacuum workers now in the database."""
    names = ("autovacuum_vacuum_threshold", "autovacuum_vacuum_scale_factor", "autovacuum_analyze_threshold", "autovacuum_analyze_scale_factor",
             "autovacuum_vacuum_insert_threshold", "autovacuum_vacuum_insert_scale_factor")
    s = {n: float(conn.execute(f"SHOW {n}").fetchone()[0]) for n in names}
    due = []
    for schema in schemas:
        rows = conn.execute("SELECT t.relname, t.n_dead_tup, t.n_mod_since_analyze, t.n_ins_since_vacuum, c.reltuples FROM pg_stat_all_tables t "
                            "JOIN pg_class c ON c.oid = t.relid WHERE t.schemaname = %s ORDER BY 1", (schema,)).fetchall()
        for name, dead, changed, inserted, reltuples in rows:
            table = f"{schema}.{name}"
            if table not in quiet and past_threshold({"dead": dead or 0, "changed": changed or 0, "inserted": inserted or 0, "reltuples": float(reltuples or 0)}, s):
                due.append(table)
    workers = int(conn.execute("SELECT count(*) FROM pg_stat_activity WHERE backend_type = 'autovacuum worker' AND datname = current_database()").fetchone()[0])
    return {"due": due, "workers": workers}


def wait_autovacuum(dsn: str, schemas, max_wait: float, quiet=(), every: float = 2.0, first: float = STATS_SETTLE) -> dict:
    """Waits (after `first` seconds, in which the server's session reports what it wrote) until autovacuum has no work left on the
    schemas' tables and no worker in the database, or `max_wait` seconds have passed."""
    t = time.monotonic()
    time.sleep(min(first, max_wait))
    looks = 0
    while True:
        conn = store.connect(dsn)
        try:
            work = autovacuum_work(conn, schemas, quiet)
        finally:
            conn.close()
        looks += 1
        done = not work["due"] and not work["workers"]
        if done or time.monotonic() - t >= max_wait:
            break
        time.sleep(every)
    return {"waited_seconds": round(time.monotonic() - t, 1), "looks": looks, "nothing_left": done, "tables_still_past_threshold": work["due"], "workers_at_end": work["workers"]}


def matters(table: str, namespace: str) -> bool:
    """Whether a vacuum or analyse of the table during the timed writes fails the piece: a unit table (documents, versions, passages,
    words, histories: what requests read and write) or a workflow table; not the other tables of the namespace's own schema."""
    schema, _, name = table.partition(".")
    return schema != namespace or name in WORKFLOW_TABLES


def git_tree_id(path: Path) -> str | None:
    """The identifier git gives the folder's tree (compiled Python files left out), or None for a folder with no file: what
    `git rev-parse <commit>:<folder>` prints for a clean checkout."""
    entries = []
    for p in Path(path).iterdir():
        if p.name == "__pycache__" or p.suffix == ".pyc":
            continue
        if p.is_symlink():
            data = os.readlink(p).encode()
            entries.append((p.name, b"120000", hashlib.sha1(b"blob %d\0" % len(data) + data).digest()))
        elif p.is_dir():
            sub = git_tree_id(p)
            if sub is not None:
                entries.append((p.name + "/", b"40000", bytes.fromhex(sub)))
        else:
            data = p.read_bytes()
            entries.append((p.name, b"100755" if os.access(p, os.X_OK) else b"100644", hashlib.sha1(b"blob %d\0" % len(data) + data).digest()))
    if not entries:
        return None
    body = b"".join(mode + b" " + name.rstrip("/").encode() + b"\0" + sha for name, mode, sha in sorted(entries, key=lambda e: e[0].encode()))
    return hashlib.sha1(b"tree %d\0" % len(body) + body).hexdigest()


def actions_beside(workflows: int, swaps: int, swaps_per_action: int) -> int:
    """Document actions sent beside the timed swaps of a piece: one at every `swaps_per_action`-th swap, from the first."""
    return len(range(0, workflows * swaps, max(swaps_per_action, 1)))


def planned_history_rows(unit_of: dict, approved: list, cycles: list, actions: int) -> dict:
    """{unit: history rows a piece inserts}: one per approval (the first and the timed ones) in the unit of its document, one per
    document action beside the swaps in the unit of the document it moves (the actions go round the documents in turn)."""
    out: dict = {}
    for d in approved:
        out[unit_of[d]] = out.get(unit_of[d], 0) + 1
    for j in range(actions if cycles else 0):
        u = unit_of[cycles[j % len(cycles)]]
        out[u] = out.get(u, 0) + 1
    return out


def history_room(planned: dict, tables: dict, s: dict) -> list[dict]:
    """Per unit a piece writes: the rows it inserts into the unit's history table against the fewest changed rows at which autovacuum
    would analyse or vacuum the table (`tables`: {unit: [table, reltuples]}; `s`: the autovacuum settings as numbers)."""
    out = []
    for unit, rows in sorted(planned.items()):
        table, reltuples = tables[unit]
        n = max(reltuples, 0.0)
        limits = [s["autovacuum_analyze_threshold"] + s["autovacuum_analyze_scale_factor"] * n]
        if s["autovacuum_vacuum_insert_threshold"] >= 0:
            limits.append(s["autovacuum_vacuum_insert_threshold"] + s["autovacuum_vacuum_insert_scale_factor"] * n)
        out.append({"unit": unit, "table": table, "rows_planned": rows, "reltuples": reltuples, "threshold": min(limits), "within": rows <= min(limits)})
    return out


def plan_problems(plan: dict, cycle_docs: int) -> list[str]:
    """Why a size is not run: a class of the mix it cannot supply, fewer documents for the clients beside the swaps than asked, no
    workflow to swap, the oracle and the engine disagreeing on an action, or a history table the planned writes would take past its
    autovacuum threshold."""
    ap = plan["approvals"]
    out = [f"the class {key} has {v['found']} qualifying documents, the mix asks {v['asked']}" for key, v in sorted(ap.get("short", {}).items())]
    out += [f"{p['action']} on {p['doc']}: {p['why']}" for p in (ap.get("looked") or {}).get("problems", [])]
    if len(plan.get("cycles", [])) != cycle_docs:
        out.append(f"{len(plan.get('cycles', []))} documents can be moved forth and back beside the swaps, {cycle_docs} are asked")
    if not plan["swaps"]["workflows"]:
        out.append("no workflow can be swapped")
    out += [f"a piece would insert {r['rows_planned']} rows into {r['table']}, past the {r['threshold']:.0f} changed rows at which autovacuum analyses or vacuums it"
            for r in plan.get("history_room", []) if not r["within"]]
    return out


def make_plan(a) -> dict:
    """Read on a copy of the collection's database (dropped afterwards): the state digest every piece must start from, the approvals
    of the mix, the workflows to swap, the documents of the clients that write beside the swaps, the two releasers."""
    copy = f"{a.copy_prefix}_plan"
    t = time.perf_counter()
    approvals.drop_copy(a.dsn, copy)
    seconds = approvals.make_copy(a.dsn, a.database, copy)
    try:
        repo, world = approvals._load(f"{a.dsn} dbname={copy}", a.namespace, a.files)
        digest = collection.world_digest(world)
        items = read_items(a.pairs, a.start, a.end, READ_CHANNELS)
        given = json.loads(Path(a.mix).read_text()) if a.mix else {"timed": MIX, "warm": WARM_MIX}
        mix, warm_mix = given["timed"], given["warm"]
        ap = plan_approvals(world, mix, warm_mix, a.first_readers, a.outsiders)
        opened = {i["req"]["open_doc"] for i in items}
        approved = {i["doc"] for i in ap["timed"] + ap["warm"]}
        cycles = find_cycles(world, a.cycle_docs, skip=opened | approved)
        sw = plan_swaps(world, skip_docs=approved | {c["doc"] for c in cycles})  # a witness is a document the piece does not write
        people = sorted(world.users)
        actions = actions_beside(len(sw["workflows"]), a.swaps, a.swaps_per_action) if a.beside_writers else 0
        unit_of = {d: world.unit_of(world.documents[d]) for d in approved | {c["doc"] for c in cycles}}
        conn = store.connect(f"{a.dsn} dbname={copy}")
        try:
            schemas = store.unit_schemas(conn, a.namespace)
            settings = {n: float(conn.execute(f"SHOW {n}").fetchone()[0]) for n in ("autovacuum_analyze_threshold", "autovacuum_analyze_scale_factor",
                                                                                   "autovacuum_vacuum_insert_threshold", "autovacuum_vacuum_insert_scale_factor")}
            tables = {u: [f"{schemas[u]}.history", float(conn.execute("SELECT reltuples FROM pg_class WHERE oid = %s::regclass",
                                                                      (f"{store.q(schemas[u])}.history",)).fetchone()[0])] for u in sorted(set(unit_of.values()))}
        finally:
            conn.close()
        room = history_room(planned_history_rows(unit_of, sorted(approved), [c["doc"] for c in cycles], actions), tables, settings)
        plan = {"history_room": room, "document_actions_beside_the_swaps": {"per_piece": actions, "one_per_timed_swaps": a.swaps_per_action, "swaps_per_workflow": a.swaps},
                "size": a.size, "state_digest": digest, "collection": {"documents": len(world.documents), "people": len(people), "workflows": sorted(world.workflows),
                                                                      "documents_by_workflow": _count(d.workflow for d in world.documents.values())},
                "releasers": people[:2], "approvals": ap, "swaps": sw, "cycles": cycles, "cycle_docs_asked": a.cycle_docs,
                "read_entries": len(items), "read_askers": len({i["asker"] for i in items}),
                "pairs": {"file": a.pairs, "sha256": pairs_mod.sha256_of(a.pairs), "entries": [a.start, a.end]},
                "copy_seconds": seconds}
        repo.close()
    finally:
        approvals.drop_copy(a.dsn, copy)
    plan["problems"] = plan_problems(plan, a.cycle_docs)
    plan["seconds"] = round(time.perf_counter() - t, 1)
    return plan


# ── the checks (pure) ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def approval_problems(item: dict, status, accepted: bool, before: dict, after: dict, outsiders: dict, firsts: list) -> list[str]:
    """Why an approval fails its checks. `before`: {person who gains: status of their open before}; `after`: {person: [status,
    version] of their open after}; `outsiders`: {person with no access after: status of their open}; `firsts`: the first and next list
    requests of some of the people who gain."""
    bad = []
    if status != 200 or not accepted:
        bad.append(f"the action answered {status} accepted={accepted}")
    for p, version in item["gained_open"].items():
        if before.get(p) != 404:
            bad.append(f"{p} gains the document but was answered {before.get(p)} before the approval (expected 404)")
        got = after.get(p)
        if got is None or got[0] != 200 or got[1] != version:
            bad.append(f"{p} should open version {version} after the approval and was answered {got}")
    for p, st in outsiders.items():
        if st != 404:
            bad.append(f"{p} has no access after the approval and was answered {st} (expected 404)")
    for f in firsts:
        if f["first_status"] != 200 or f["next_status"] != 200:
            bad.append(f"the list requests of {f['person']} answered {f['first_status']} and {f['next_status']}")
        elif not all(f["listed"]):
            bad.append(f"the list of {f['person']} does not hold the document after the approval")
    return bad


def swap_problems(sha: str, release: dict, approve: dict | None, dry: dict, witness, expected_guidance) -> list[str]:
    """Why a swap fails its checks. `release`, `approve`, `dry`: {status: the HTTP status, body: the reply}; `witness`: [status,
    guidance] of the witness document opened by its author, or None when the workflow has none."""
    bad = []
    rb = release.get("body") or {}
    if release.get("status") != 200 or rb.get("status") != "pending" or rb.get("sha256") != sha:
        bad.append(f"the release answered {release.get('status')} status={rb.get('status')} (expected 200 pending with the text's digest)")
    if approve is None:
        bad.append("no approval was sent")
    else:
        ab = approve.get("body") or {}
        if approve.get("status") != 200 or ab.get("status") != "accepted" or ab.get("sha256") != sha:
            bad.append(f"the approval answered {approve.get('status')} status={ab.get('status')} (expected 200 accepted with the text's digest)")
    db = dry.get("body") or {}
    # A release of the version in force is refused, with the one reason "version <sha> of <workflow> is the one in force: there is nothing to
    # release" (World._evaluate). The API gives the reasons as a number only (Host.release), so that refusal is read from the reply: a dry run
    # refused with one reason, whose text hashes to the version the reply names as in force, which is the text just approved.
    in_force = (db.get("status") == "refused" and db.get("dry_run") is True and db.get("reasons") == 1
                and db.get("sha256") == sha and db.get("previous_sha256") == sha)
    if dry.get("status") != 200 or not in_force:
        bad.append(f"after the swap a dry-run release of the same text answered {dry.get('status')} status={db.get('status')} with "
                   f"{db.get('reasons')} reason(s), text {str(db.get('sha256'))[:12]} and {str(db.get('previous_sha256'))[:12]} named as the version in force, "
                   f"not a refusal of {sha[:12]} as the version in force")
    if witness is not None and (witness[0] != 200 or witness[1] != expected_guidance):
        bad.append(f"the witness document shows {witness[1]!r} (status {witness[0]}), not the guidance of the released text {expected_guidance!r}")
    return bad


def answer_problem(channel: str, status: int, body: bytes, visible: dict, touched: set) -> str | None:
    """Why a reader's answer is wrong: not 200, or it holds something the asker could not read at the start that the piece does not
    write (a search hit, a listed document, the opened document), or a list misses a document of the start that the piece does not write."""
    if status != 200:
        return f"status {status}"
    data = json.loads(body)
    if channel in stages.SEARCHES:
        bad = [(h["id"], h["version"]) for h in data["hits"] if h["id"] not in touched and visible["find"].get(h["id"]) != h["version"]]
        return f"hits outside the visible set: {bad[:3]}" if bad else None
    if channel == "list":
        got = {d["id"]: d["version"] for d in data["documents"]}
        bad = sorted(d for d in set(got) | set(visible["open"]) if d not in touched and got.get(d) != visible["open"].get(d))
        return f"the list differs from the visible set on {len(bad)} documents the piece does not write: {bad[:3]}" if bad else None
    if data["id"] not in touched and visible["open"].get(data["id"]) != data["version"]:
        return f"opened {data['id']} version {data['version']} outside the visible set"
    return None


def client_problems(kinds: list, exit_codes: list, done: dict) -> list[str]:
    """Why the clients beside the writes fail the piece: one that did not exit normally, one that left no record of its end, one that
    sent nothing, one with a request that failed its check. `kinds`: the name of each client started ("reader_0", ...); `done`: {name:
    what it wrote at its end}."""
    bad = []
    for name, code in zip(kinds, exit_codes):
        d = done.get(name)
        if code != 0:
            bad.append(f"{name} did not exit normally (exit {code})")
        if d is None:
            bad.append(f"{name} left no record of its end")
        elif not d.get("requests"):
            bad.append(f"{name} sent no request")
        elif d.get("failed"):
            bad.append(f"{d['failed']} of {d['requests']} requests of {name} failed their check (rows with `fail`)")
    return bad


# ── the client processes beside the writes ─────────────────────────────────────────────────────────────────────────────────────

def _control(a, kind: str):
    control = Path(a.control)
    (control / f"ready_{kind}_{a.index}").write_text(json.dumps({"pid": os.getpid()}))
    while not (control / a.go).exists():
        time.sleep(0.005)
    return control


def reader(a) -> None:
    """One reading client: its own connection, round the entries from its own place until told to stop; one row per request."""
    piece = Path(a.piece_dir)
    info = json.loads((piece / f"server_{a.port}.json").read_text())
    expect = json.loads((piece / "expect.json").read_text())
    touched = set(expect["touched"])
    items = [i for i in read_items(a.pairs, a.start, a.end, tuple(a.channels.split(","))) if i["asker"] in info["tokens"]]
    n = len(items)
    first = (a.index * n) // max(a.clients, 1)
    conn = httpclient.Conn(a.port, a.request_timeout)
    control = _control(a, "reader")
    stop = control / "stop"
    k = failures = sent = 0
    with open(a.out, "w", encoding="utf-8") as out:
        try:
            while not stop.exists():
                item = items[(first + k) % n]
                for ch in item["channels"]:
                    t0 = mono()
                    r = httpclient.request(conn, ch, info["tokens"][item["asker"]], item["req"], a.limit)
                    t1 = mono()
                    lt = lock_times(header_of(r))
                    rec = {"c": a.index, "entry": item["entry"], "asker": item["asker"], "ch": ch, "round": k // n, "t0": t0, "t1": t1, "e": r.seconds,
                           "status": r.status, "lock_asked": lt.get("read_asked"), "lock_wait": lt.get("read_wait"), "lock_hold": lt.get("read_hold"), "server_total": lt.get("server_total")}
                    why = answer_problem(ch, r.status, r.body, expect["visible"][item["asker"]], touched)
                    if why:
                        rec["fail"] = why
                        failures += 1
                    out.write(json.dumps(rec) + "\n")
                    sent += 1
                    if stop.exists():
                        break
                k += 1
                out.flush()
        finally:
            conn.close()
            (control / f"done_reader_{a.index}").write_text(json.dumps({"requests": sent, "failed": failures, "t": mono()}))


def writer(a) -> None:
    """One client that writes beside the swaps: each time the run's tick moves (the file `tick` of the control folder: its number and
    a delay) it waits the delay and sends one document action, its documents in turn, each document's two actions alternately; one row
    per action. The run moves the tick just before the approval of every `--swaps-per-action`-th timed swap, with the time the last
    approval took from its sending to its asking for the writer lock as the delay, so that the action arrives about when the swap asks."""
    piece = Path(a.piece_dir)
    info = json.loads((piece / f"server_{a.port}.json").read_text())
    cycles = json.loads((piece / "cycles.json").read_text())
    mine = [c for i, c in enumerate(cycles) if i % max(a.clients, 1) == a.index]
    conn = httpclient.Conn(a.port, a.request_timeout)
    control = _control(a, "writer")
    stop, tick = control / "stop", control / "tick"
    seen = failures = sent = 0
    with open(a.out, "w", encoding="utf-8") as out:
        try:
            while mine and not stop.exists():
                try:
                    now = json.loads(tick.read_text())
                except (OSError, ValueError):
                    now = {"n": 0}
                if now["n"] <= seen or now["n"] % max(a.clients, 1) != a.index:
                    seen = max(seen, now["n"])
                    time.sleep(0.0005)
                    continue
                seen = now["n"]
                time.sleep(max(0.0, now.get("delay") or 0.0))
                c = mine[sent % len(mine)]
                person, action = c["steps"][(sent // len(mine)) % 2]
                r, row = timed_call(conn, "POST", f"/documents/{c['doc']}/actions", info["tokens"][person], {"action": action})
                rec = {"c": a.index, "doc": c["doc"], "action": action, "by": person, "tick": seen, "delay": now.get("delay"), **row}
                if not (r.status == 200 and bool(_json(r).get("accepted"))):
                    rec["fail"] = f"status {r.status}"
                    failures += 1
                out.write(json.dumps(rec) + "\n")
                out.flush()
                sent += 1
        finally:
            conn.close()
            (control / f"done_writer_{a.index}").write_text(json.dumps({"requests": sent, "failed": failures, "t": mono()}))


# ── one piece ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def pieces_of(readers, repeats: int) -> list[tuple]:
    """Every piece, in the order run: repeat by repeat, each number of readers."""
    return [(r, k) for k in range(1, repeats + 1) for r in readers]


def piece_name(readers: int, k: int) -> str:
    return f"r{readers}_k{k}"


def is_complete(piece_dir: Path) -> bool:
    f = Path(piece_dir) / "piece.json"
    try:
        return bool(json.loads(f.read_text()).get("complete"))
    except (OSError, ValueError):
        return False


def _py(*args) -> list[str]:
    return [sys.executable, "-m", "evalkit.doccost.holdtimes", *args]


def _wait_files(paths, procs, timeout: float, what: str) -> None:
    t = time.time()
    while not all(p.exists() for p in paths):
        for p in procs:
            if p.poll() is not None:
                raise RuntimeError(f"{what}: a process stopped (exit {p.returncode})")
        if time.time() - t > timeout:
            raise RuntimeError(f"{what}: not done in {timeout} s")
        time.sleep(0.02)


def is_ours(args: list[str], port: int) -> bool:
    """Whether a process's arguments are those of a server or client of this module on `port`."""
    if "evalkit.doccost.holdtimes" not in args:
        return False
    at = args.index("evalkit.doccost.holdtimes")
    rest = args[at + 1:]
    return bool(rest) and rest[0] in ("serve", "reader", "writer") and any(x == "--port" and y == str(port) for x, y in zip(rest, rest[1:]))


def note_pid(piece_dir: Path, pid: int) -> None:
    """Adds a process this piece started to the piece's own list (pids.json)."""
    f = Path(piece_dir) / "pids.json"
    pids = json.loads(f.read_text()) if f.exists() else []
    f.write_text(json.dumps([*pids, pid]))


def stop_orphans(piece_dir: Path, port: int, wait: float = 10.0) -> list[int]:
    """Stops the server and client processes this piece itself started in an earlier call that was killed: the process ids its
    folder lists (pids.json), each only if it is still a server or client of this module on `port` working in this folder. No other
    process is touched, whatever its port. The process ids stopped."""
    f = Path(piece_dir) / "pids.json"
    try:
        listed = [int(p) for p in json.loads(f.read_text())]
    except (OSError, ValueError):
        listed = []
    found = []
    for pid in listed:
        try:
            args = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        if pid != os.getpid() and is_ours(args, port) and str(piece_dir) in args:
            found.append(pid)
    for pid in found:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    t = time.time()
    while any(Path(f"/proc/{pid}").exists() for pid in found) and time.time() - t < wait:
        time.sleep(0.1)
    for pid in found:
        if Path(f"/proc/{pid}").exists():
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    return found


def approval_event(conn, tokens: dict, item: dict, gap: float) -> tuple[dict, list]:
    doc = item["doc"]
    path = f"/documents/{doc}"
    before = {p: conn.call("GET", path, tokens[p]).status for p in item["gained_open"]}
    time.sleep(gap)
    r, row = timed_call(conn, "POST", path + "/actions", tokens[item["by"]], {"action": item["action"]})
    accepted = bool(_json(r).get("accepted"))
    firsts = []
    for p in item["first_readers"]:
        one, row1 = timed_call(conn, "GET", "/documents", tokens[p])
        two, row2 = timed_call(conn, "GET", "/documents", tokens[p])
        listed = [any(d.get("id") == doc for d in _json(x).get("documents", [])) for x in (one, two)]
        firsts.append({"person": p, "first": one.seconds, "next": two.seconds, "first_status": one.status, "next_status": two.status, "listed": listed,
                       "first_lock_wait": row1.get("read_wait"), "next_lock_wait": row2.get("read_wait"), "first_server": row1.get("server_total"),
                       "next_server": row2.get("server_total"), "t0": row1["t0"], "t1": row2["t1"]})
    after = {}
    for p in item["gained_open"]:
        x = conn.call("GET", path, tokens[p])
        after[p] = [x.status, _json(x).get("version")]
    out = {p: conn.call("GET", path, tokens[p]).status for p in item["outsiders"]}
    problems = approval_problems(item, r.status, accepted, before, after, out, firsts)
    return ({"kind": "approval", "doc": doc, "workflow": item["workflow"], "state": item["state"], "action": item["action"], "by": item["by"],
             "gained": len(item["gained_open"]), "accepted": accepted, **row, "firsts": firsts,
             "checked": {"refused_before": len(before), "open_after": len(after), "outsiders": len(out)}, "problems": problems}, problems)


def swap_event(conn, tokens: dict, releasers: list, wf: dict, target: str, before_approve=None) -> tuple[dict, list]:
    name, text, sha = wf["name"], wf["texts"][target], wf["shas"][target]
    rel, rrow = timed_call(conn, "POST", f"/workflows/{name}/release", tokens[releasers[0]], {"text": text})
    rb = _json(rel)
    app = arow = None
    if rel.status == 200 and rb.get("status") == "pending" and rb.get("release_id") is not None:
        if before_approve is not None:
            before_approve()
        app, arow = timed_call(conn, "POST", f"/workflows/{name}/releases/{rb['release_id']}/approve", tokens[releasers[1]], {"text_sha": sha})
    dry = conn.call("POST", f"/workflows/{name}/release", tokens[releasers[0]], {"text": text, "dry_run": True})
    witness = None
    if wf.get("witness"):
        x = conn.call("GET", f"/documents/{wf['witness']['doc']}", tokens[wf["witness"]["person"]])
        witness = [x.status, _json(x).get("guidance")]
    problems = swap_problems(sha, {"status": rel.status, "body": rb}, None if app is None else {"status": app.status, "body": _json(app)},
                             {"status": dry.status, "body": _json(dry)}, witness, (wf.get("witness") or {}).get("guidance", {}).get(target))
    return ({"kind": "swap", "workflow": name, "documents": wf["documents"], "to": target, "sha256": sha, "release": rrow, "approve": arow,
             "release_reply": {k: rb.get(k) for k in ("status", "release_id", "impact", "reasons")}, "witness_checked": witness is not None,
             "t0": rrow["t0"], "t1": (arow or rrow)["t1"], "problems": problems}, problems)


def first_swaps(workflows: list) -> list[tuple]:
    """The untimed first swaps: every workflow to text B and back to text A, so that both texts of every workflow are stored."""
    return [(i, target) for i in range(len(workflows)) for target in ("B", "A")]


def swap_order(workflows: list, swaps: int) -> list[tuple]:
    """(workflow index, text) of the timed swaps in the order sent: swap after swap, each workflow in turn, to B and back to A
    alternately (after the first swaps every workflow stands at text A)."""
    return [(i, "B" if j % 2 == 0 else "A") for j in range(swaps) for i in range(len(workflows))]


class Env:
    """What a piece does outside its own process: the copy of the database, the world read from it, PostgreSQL's counters, the server
    and the client processes."""

    def __init__(self, a, plan: dict, readers: int, k: int, piece_dir: Path) -> None:
        self.a, self.plan, self.readers, self.piece_dir = a, plan, readers, piece_dir
        self.copy_name = f"{a.copy_prefix}_r{readers}_k{k}"
        self.dsn = f"{a.dsn} dbname={self.copy_name}"
        self.control = piece_dir / "control"
        self.server = None
        self.schemas: list = []
        self.quiet: list = []

    def clean(self) -> dict:
        stopped = stop_orphans(self.piece_dir, self.a.port)
        approvals.drop_copy(self.a.dsn, self.copy_name)
        return {"processes_stopped": stopped, "copy_dropped_if_left": self.copy_name}

    def copy(self) -> float:
        return approvals.make_copy(self.a.dsn, self.a.database, self.copy_name)

    def read_items(self) -> list:
        return read_items(self.a.pairs, self.a.start, self.a.end, tuple(self.a.channels.split(",")))

    def start_state(self, askers) -> dict:
        repo, world = approvals._load(self.dsn, self.a.namespace, self.a.files)
        try:
            return {"digest": collection.world_digest(world),
                    "visible": {p: {"find": world.visible(p, for_search=True), "open": world.visible(p, for_search=False)} for p in sorted(set(askers) & set(world.users))}}
        finally:
            repo.close()

    def postgres(self) -> dict:
        conn = store.connect(self.dsn)
        try:
            self.schemas = list(dict.fromkeys(store.namespace_schemas(conn, self.a.namespace) + list(store.unit_schemas(conn, self.a.namespace).values())))
            for name in [t for t in (self.a.no_autovacuum_tables or "").split(",") if t]:
                conn.execute(f"ALTER TABLE {store.q(self.a.namespace)}.{store.q(name)} SET (autovacuum_enabled = false)")
                self.quiet.append(f"{self.a.namespace}.{name}")
            rows = conn.execute("SELECT n.nspname || '.' || c.relname, c.reloptions FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                                "WHERE c.relkind = 'r' AND n.nspname = ANY(%s) AND c.reloptions IS NOT NULL ORDER BY 1", (self.schemas,)).fetchall()
            read_back = {t: list(o) for t, o in rows}
            off = sorted(t for t, o in read_back.items() if "autovacuum_enabled=false" in o)
            if off != sorted(self.quiet):
                raise RuntimeError(f"autovacuum is switched off on {off} of the copy, asked for {sorted(self.quiet)}")
            return {"postgres": record.postgres(conn), "visibility": {key: v for key, v in store.visibility(conn, self.schemas).items() if key != "per_table"},
                    "autovacuum_switched_off_on_the_copy": off, "table_storage_parameters_read_back_from_the_copy": read_back}
        finally:
            conn.close()

    def reading(self) -> dict:
        conn = store.connect(self.dsn)
        try:
            workers = [r[0] for r in conn.execute("SELECT query FROM pg_stat_activity WHERE backend_type = 'autovacuum worker' AND datname = current_database()").fetchall()]
            return {"vacuum": store.vacuum_counts(conn, self.schemas), "rows": tuple_counts(conn, self.schemas), "checkpoints": checkpoints(conn), "workers": workers}
        finally:
            conn.close()

    def wait_autovacuum(self) -> dict:
        return wait_autovacuum(self.dsn, self.schemas, self.a.autovacuum_wait_max, quiet=self.quiet)

    def start_server(self) -> dict:
        a = self.a
        log = open(self.piece_dir / "server.log", "a")
        self.server = subprocess.Popen(_py("serve", "--dsn", self.dsn, "--namespace", a.namespace, "--files", a.files, "--port", str(a.port), "--run-dir", str(self.piece_dir),
                                           "--releasers", ",".join(self.plan["releasers"]), *(["--prepared-max", str(a.prepared_max)] if a.prepared_max else [])),
                                       stdout=log, stderr=subprocess.STDOUT)
        note_pid(self.piece_dir, self.server.pid)
        _wait_files([self.piece_dir / f"ready_{a.port}.json"], [self.server], 3600, "the server")
        return json.loads((self.piece_dir / f"server_{a.port}.json").read_text())

    def conn(self):
        return httpclient.Conn(self.a.port, self.a.request_timeout)

    def settle(self, conn, tokens: dict, work: list) -> dict:
        return httpclient.settle_server(conn, tokens, work, self.a.settle, self.a.limit)

    def start_clients(self, kind: str, n: int) -> list:
        a = self.a
        common = ["--port", str(a.port), "--piece-dir", str(self.piece_dir), "--control", str(self.control), "--request-timeout", str(a.request_timeout),
                  "--clients", str(n)]
        extra = (["--pairs", a.pairs, "--start", str(a.start), "--end", str(a.end), "--channels", a.channels, "--limit", str(a.limit), "--go", "go"] if kind == "reader"
                 else ["--go", "go_writers"])
        procs = [subprocess.Popen(_py(kind, *common, *extra, "--index", str(i), "--out", str(self.piece_dir / f"{kind}_{i}.jsonl")),
                                  stdout=open(self.piece_dir / f"{kind}_{i}.log", "w"), stderr=subprocess.STDOUT) for i in range(n)]
        for p in procs:
            note_pid(self.piece_dir, p.pid)
        return procs

    def stop_server(self) -> None:
        if self.server is not None:
            self.server.send_signal(signal.SIGTERM)
            self.server.wait(120)
            self.server = None

    def end_state(self, docs: list, workflows: list) -> dict:
        repo, world = approvals._load(self.dsn, self.a.namespace, self.a.files)
        try:
            return {"digest": collection.world_digest(world), "states": {d: world.documents[d].timeline.state for d in docs},
                    "shas": {n: world.workflow_sha(n) for n in workflows}, "pending": len(world.pending_releases())}
        finally:
            repo.close()

    def kill(self) -> None:
        if self.server is not None:
            self.server.kill()
            self.server.wait(30)
            self.server = None

    def drop(self) -> None:
        approvals.drop_copy(self.a.dsn, self.copy_name)


SETTINGS = ("parts", "swaps", "first_readers", "outsiders", "channels", "start", "end", "limit", "autovacuum_wait_max", "no_autovacuum_tables", "settle", "warmup_rounds",
            "prepared_max", "idle_load", "gap", "lead", "tail", "beside_writers", "swaps_per_action", "cycle_docs", "request_timeout", "min_approvals", "min_swaps", "port")


def states_digest(states: dict) -> str:
    """The digest of {document: state}."""
    return hashlib.sha256(json.dumps(sorted(states.items())).encode()).hexdigest()


def run_piece(a, plan: dict, readers: int, k: int, piece_dir: Path, env=None, attempt: int = 1) -> dict:
    piece_dir.mkdir(parents=True, exist_ok=True)
    env = env or Env(a, plan, readers, k, piece_dir)
    cleaned = env.clean()  # before the folder is emptied: it lists the processes an earlier, killed call of this piece started
    for f in piece_dir.iterdir():
        if f.is_file():
            f.unlink()
    control = piece_dir / "control"
    control.mkdir(exist_ok=True)
    for f in control.iterdir():
        f.unlink()
    parts = [p for p in a.parts.split(",") if p]
    ap, wfs = plan["approvals"], plan["swaps"]["workflows"]
    writers = a.beside_writers if "swaps" in parts and readers else 0
    res = {"test": "hold times", "parts": parts, "readers": readers, "beside_writers": writers, "repeat": k, "size": a.size, "machine": a.machine, "complete": False, "ok": False,
           "failures": [], "failed_as_a_whole": [], "swaps_left_out_because": [], "attempt": attempt, "cleaned_at_start": cleaned, "lock_measurement": LOCK_MEASUREMENT,
           "provenance": record.provenance(),
           "engine_tree": {"src": git_tree_id(record.ROOT / "src"), "src/docflow": git_tree_id(record.ROOT / "src" / "docflow")},
           "pairs": plan["pairs"], "clients_on": "the same machine as the server", "copy_of": a.database, "started": record.now(),
           "approvals_by_class": ap["approvals_by_class"] if "approvals" in parts else {}, "documents_cycled_beside_the_swaps": len(plan["cycles"]) if writers else 0,
           "settings": {key: getattr(a, key, None) for key in SETTINGS}}

    def fail(what, whole=False, **kw):
        res["failures"].append({"what": what, **kw})
        if whole:
            res["failed_as_a_whole"].append(what)

    t_piece = time.perf_counter()
    procs, names, main = [], [], None
    try:
        if a.idle_load:
            res["idle_start"] = record.wait_idle(a.idle_load, a.idle_wait_max)
            if not res["idle_start"]["reached"]:
                fail(f"the machine was not idle (1-minute load under {a.idle_load}) within {a.idle_wait_max} s")
        res["load_average_before"] = record.load_average()
        res["copy_seconds"] = env.copy()
        items = env.read_items()
        first, timed = [], {"approvals": [], "swaps": []}
        if "approvals" in parts:
            first += [("approval", i) for i in ap["warm"]]
            timed["approvals"] = [("approval", i) for i in ap["timed"]]
            if not ap["warm"]:
                fail("the plan has no untimed first approval: the first timed one would carry what the first write after a start does", whole=True)
        if "swaps" in parts:
            first += [("swap", (wfs[i], target)) for i, target in first_swaps(wfs)]
            timed["swaps"] = [("swap", (wfs[i], target)) for i, target in swap_order(wfs, a.swaps)]
            if not wfs:
                fail("no workflow can be swapped: no untimed first swap and no timed one", whole=True)
        for p in plan.get("problems", []):
            fail(f"the plan: {p}", whole=True)
        cycles = plan["cycles"] if writers else []
        touched = sorted({i["doc"] for _, i in first + timed["approvals"] if "doc" in i} | {c["doc"] for c in cycles})
        start = env.start_state({i["asker"] for i in items})
        res["state_digest_start"] = start["digest"]
        if start["digest"] != plan["state_digest"]:
            fail(f"the copy's state digest {start['digest'][:12]} is not the plan's {plan['state_digest'][:12]}: nothing is sent", whole=True)
        (piece_dir / "expect.json").write_text(json.dumps({"touched": touched, "visible": start["visible"]}))
        (piece_dir / "cycles.json").write_text(json.dumps(cycles))
        if not res["failed_as_a_whole"]:
            facts = env.postgres()
            res["postgres"], res["collection_visibility"], res["autovacuum_switched_off_on_the_copy"] = facts["postgres"], facts["visibility"], facts["autovacuum_switched_off_on_the_copy"]
            res["table_storage_parameters_read_back_from_the_copy"] = facts.get("table_storage_parameters_read_back_from_the_copy")
            readings = [env.reading()]
            info = env.start_server()
            tokens = info["tokens"]
            res["server"] = {key: info.get(key) for key in ("opened", "load_seconds", "limits", "prepared_max", "pg_read_pool", "collection", "releasers", "hold_timers", "timers", "role")}
            main = env.conn()
            beside = {"swap": 0, "tick": 0, "delay": 0.0}  # the timed swaps sent, the ticks given to the clients that write beside them, the last approval's time to its lock

            def swap(x, is_timed):
                def tick():
                    beside["tick"] += 1
                    tmp = control / "tick.part"
                    tmp.write_text(json.dumps({"n": beside["tick"], "delay": beside["delay"]}))
                    os.replace(tmp, control / "tick")

                due = is_timed and writers and beside["swap"] % max(a.swaps_per_action, 1) == 0
                row, problems = swap_event(main, tokens, plan["releasers"], x[0], x[1], before_approve=tick if due else None)
                if is_timed:
                    beside["swap"] += 1
                    asked = lock_window(row["approve"])
                    if asked:
                        beside["delay"] = max(0.0, asked[0] - row["approve"]["t0"])
                row["action_beside"] = bool(due)
                return row, problems

            send = {"approval": lambda item, is_timed: approval_event(main, tokens, item, a.gap), "swap": swap}
            events = {"approvals": 0, "swaps": 0}
            with open(piece_dir / "writes.jsonl", "w", encoding="utf-8") as out:
                def go_through(sequence, is_timed):
                    for kind, x in sequence:
                        row, problems = send[kind](x, is_timed)
                        row["timed"] = is_timed
                        out.write(json.dumps(row) + "\n")
                        out.flush()
                        events[kind + "s"] += is_timed
                        for p in problems:
                            fail(p, **{key: row[key] for key in ("doc", "workflow", "to") if key in row}, timed=is_timed)
                        time.sleep(a.gap)

                t = time.perf_counter()
                go_through(first, False)
                res["first_writes"] = {"events": len(first), "approvals": sum(kind == "approval" for kind, _ in first), "swaps": sum(kind == "swap" for kind, _ in first),
                                       "seconds": round(time.perf_counter() - t, 1)}
                res["autovacuum_wait"] = env.wait_autovacuum()
                if not res["autovacuum_wait"]["nothing_left"]:
                    fail(f"autovacuum still had work after the first writes when the wait of {a.autovacuum_wait_max} s ended: {res['autovacuum_wait']}", whole=True)
                work =[(i["asker"], i["req"]) for i in items if i["asker"] in tokens]
                if a.settle and work:
                    res["settle"] = env.settle(main, tokens, work)
                    if not res["settle"]["settled"]:
                        fail("the server's statements were not settled before the timed work", detail=res["settle"])
                else:
                    res["settle"] = {"searches_per_channel_per_round": 0, "settled": None, "note": "no settling searches"}
                t = time.perf_counter()
                bad_warm = 0
                for _ in range(a.warmup_rounds):
                    for i in items:
                        for ch in i["channels"]:
                            bad_warm += httpclient.request(main, ch, tokens[i["asker"]], i["req"], a.limit).status != 200
                res["warmup"] = {"rounds": a.warmup_rounds, "seconds": round(time.perf_counter() - t, 1), "not_200": bad_warm}
                if bad_warm:
                    fail(f"{bad_warm} warm-up read requests did not answer 200")
                readings.append(env.reading())
                procs = env.start_clients("reader", readers) if readers else []
                names = [f"reader_{i}" for i in range(len(procs))]
                _wait_files([control / f"ready_{n}" for n in names], procs, 600, "the readers' start")
                res["load_average_at_go"] = record.load_average()
                (control / "go").write_text(json.dumps({"t": mono()}))
                res["go"] = mono()
                time.sleep(a.lead if procs else 0.0)
                res["timed_writes_from"] = record.now()
                t = time.perf_counter()
                go_through(timed["approvals"], True)
                # the state the approvals left, as the API shows it, against the plan's, before any timed swap
                approved = [i for kind, i in first + timed["approvals"] if kind == "approval"]
                shown = {}
                for i in approved:
                    x = main.call("GET", f"/documents/{i['doc']}", tokens[next(iter(i["gained_open"]))])
                    shown[i["doc"]] = _json(x).get("state") if x.status == 200 else f"status {x.status}"
                expected = {i["doc"]: i["to"] for i in approved}
                res["state_after_approvals"] = {"documents": len(approved), "digest": states_digest(shown), "expected_digest": states_digest(expected),
                                                "read": "GET /documents/{id} of every approved document by a person who gained it, before the timed swaps"}
                if shown != expected:
                    wrong = sorted(d for d in expected if shown.get(d) != expected[d])
                    fail(f"after the approvals {len(wrong)} documents are not shown in the expected state: {wrong[:3]}", whole=True)
                if approved and any(f.get("timed") is not None and "doc" in f for f in res["failures"]):
                    res["swaps_left_out_because"].append("an approval of this piece failed its checks: the swaps start from a state that is not the expected one")
                if writers:
                    more = env.start_clients("writer", writers)
                    procs += more
                    names += [f"writer_{i}" for i in range(len(more))]
                    _wait_files([control / f"ready_writer_{i}" for i in range(len(more))], more, 600, "the writers' start")
                    (control / "go_writers").write_text(json.dumps({"t": mono()}))
                    time.sleep(a.lead)
                go_through(timed["swaps"], True)
                res["timed_writes_seconds"] = round(time.perf_counter() - t, 1)
            res["timed_events"] = events
            time.sleep(a.tail if procs else 0.0)
            res["stop"] = mono()
            (control / "stop").write_text(json.dumps({"t": res["stop"]}))
            for p in procs:
                try:
                    p.wait(a.request_timeout + 60)
                except subprocess.TimeoutExpired:
                    p.kill()
            res["client_exit_codes"] = [p.returncode for p in procs]
            res["clients"] = {f.name.removeprefix("done_"): json.loads(f.read_text()) for f in sorted(control.glob("done_*"))}
            for p in client_problems(names, res["client_exit_codes"], res["clients"]):
                fail(p, whole=True)
            procs = []
            main.close()
            main = None
            env.stop_server()
            readings.append(env.reading())
            # what PostgreSQL holds after the server has stopped
            sent = [i for _, i in first + timed["approvals"] if "doc" in i]
            last = {wf["name"]: wf["shas"][target] for kind, x in first + timed["swaps"] if kind == "swap" for wf, target in [x]}
            end = env.end_state([i["doc"] for i in sent], sorted(last))
            res["state_digest_end"] = end["digest"]
            wrong = [{"doc": i["doc"], "state": end["states"].get(i["doc"]), "expected": i["to"]} for i in sent if end["states"].get(i["doc"]) != i["to"]]
            wrong_wf = [{"workflow": n, "sha256": end["shas"].get(n), "expected": s} for n, s in sorted(last.items()) if end["shas"].get(n) != s]
            res["reload"] = {"documents_checked": len(sent), "wrong_state": wrong, "workflows_checked": len(last), "wrong_version": wrong_wf, "pending_releases": end["pending"]}
            if wrong:
                fail(f"{len(wrong)} documents are not in the expected state when loaded again from PostgreSQL", whole=True, first=wrong[:3])
            if wrong_wf or (last and end["pending"]):
                fail("the workflows loaded again from PostgreSQL do not hold the last released versions, or a release is still pending", whole=True, first=wrong_wf[:3])
            during = store.vacuum_changes(readings[1]["vacuum"], readings[2]["vacuum"])
            hit = sorted(c["table"] for c in during if matters(c["table"], a.namespace))
            res["autovacuum_guard"] = {"tables": len(readings[0]["vacuum"]), "before_the_timed_writes": store.vacuum_changes(readings[0]["vacuum"], readings[1]["vacuum"]),
                                       "during_the_timed_writes": during, "during_the_timed_writes_on_tables_the_requests_use": hit,
                                       "read": "before the server started; after the first writes, the wait, the settling and the warm-up, just before the clients start; after the server stopped",
                                       "settings": {key: v for key, v in res["postgres"]["settings"].items() if key.startswith("autovacuum")}}
            if hit:
                fail(f"a table the timed requests read or write was vacuumed or analysed during the timed writes: {hit}", whole=True)
            res["autovacuum_guard"]["workers_at_the_end"] = readings[2].get("workers", [])
            busy = [q for q in readings[2].get("workers", []) if matters(str(q).split()[-1], a.namespace)]
            if busy:
                fail(f"an autovacuum worker was still at work on a table the timed requests use when the piece ended: {busy}", whole=True)
            res["rows_written"] = {"before_the_timed_writes": tuple_changes(readings[0]["rows"], readings[1]["rows"]),
                                   "during_the_timed_writes": tuple_changes(readings[1]["rows"], readings[2]["rows"]),
                                   "what": "per table [rows inserted, updated, deleted] (pg_stat_all_tables), tables with none left out"}
            res["checkpoints"] = {"before_the_timed_writes": readings[1]["checkpoints"], "after": readings[2]["checkpoints"],
                                  "started_during_the_timed_writes": {key: readings[2]["checkpoints"][key] - readings[1]["checkpoints"][key] for key in readings[1]["checkpoints"]},
                                  "read": "just before the clients start and after the server stopped (pg_stat_checkpointer, the whole cluster)"}
        res["load_average_after"] = record.load_average()
        res["complete"] = True
    except Exception as e:  # the piece is kept, named as not complete, and is run again by the next call
        fail(f"the piece stopped: {type(e).__name__}: {e}", whole=True)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        if main is not None:
            main.close()
        env.kill()
        if not a.keep_copies:
            try:
                env.drop()
            except Exception as e:
                fail(f"the copy could not be dropped: {e}")
        res["ok"] = res["complete"] and not res["failures"]
        res["seconds"] = round(time.perf_counter() - t_piece, 1)
        res["finished"] = record.now()
        (piece_dir / "piece.json").write_text(json.dumps(res, indent=1, default=str))
    return res


# ── the summary ────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def overlapping(starts: list, ends: list, t0: float, t1: float) -> list[int]:
    """The places of the intervals (sorted, not overlapping one another) that [t0, t1] overlaps."""
    i = bisect.bisect_left(ends, t0)
    out = []
    while i < len(starts) and starts[i] <= t1:
        out.append(i)
        i += 1
    return out


def beside(reads: list[dict], windows: list[tuple]) -> list[list[dict]]:
    """For each window (t0, t1), in the order given, the rows whose request overlaps it."""
    order = sorted(range(len(windows)), key=lambda i: windows[i][0])
    starts, ends = [windows[i][0] for i in order], [windows[i][1] for i in order]
    out: list[list[dict]] = [[] for _ in windows]
    for r in reads:
        for j in overlapping(starts, ends, r["t0"], r["t1"]):
            out[order[j]].append(r)
    return out


def merged(windows: list[tuple]) -> tuple[list, list]:
    starts, ends = [], []
    for t0, t1 in sorted(windows):
        if ends and t0 <= ends[-1]:
            ends[-1] = max(ends[-1], t1)
        else:
            starts.append(t0)
            ends.append(t1)
    return starts, ends


def figure(values: list, groups: list) -> dict:
    """`stats.summary` of the values (seconds) in milliseconds, with the number of events and of resampled groups named."""
    keep = [(v * 1e3, g) for v, g in zip(values, groups) if v is not None]
    if not keep:
        return {"events": 0}
    s = stats.summary([v for v, _ in keep], [g for _, g in keep])
    return {"events": s.pop("n"), "groups_resampled": s.pop("questions"), **s}


def per_entry(reads: list[dict], key: str) -> dict:
    """The figure of a large set of reads: each entry's median, the entries resampled; the number of requests beside it."""
    by: dict = {}
    for r in reads:
        if r.get(key) is not None:
            by.setdefault(r["entry"], []).append(r[key])
    out = figure([statistics.median(v) for v in by.values()], list(by))
    return {"requests": sum(len(v) for v in by.values()), "value": "each entry's median over its requests", **out}


def lock_window(row: dict | None):
    """(asked, let go) of a write request's writer lock, on the machine's clock; None if the request took none."""
    if not row or row.get("write_asked") is None or row.get("write_end") is None:
        return None
    return (row["write_asked"], row["write_end"])


def waits_in_windows(rows: list[dict], windows: list[tuple], key: str) -> dict:
    """The requests of `rows` sent or being answered inside each window (t0, t1, group), a write's lock window: their wait for the
    lock (`key`), how many there were per write, and the longest wait per write."""
    got = beside(rows, [(w[0], w[1]) for w in windows])
    waits, groups, counts, longest, longest_groups = [], [], [], [], []
    for w, rs in zip(windows, got):
        counts.append(len(rs))
        mine = [r[key] for r in rs if r.get(key) is not None]
        waits += mine
        groups += [w[2]] * len(mine)
        if mine:
            longest.append(max(mine))
            longest_groups.append(w[2])
    return {"writes": len(windows), "requests_in_the_window": {"total": sum(counts), "median_per_write": statistics.median(counts) if counts else None,
                                                               "max_per_write": max(counts, default=None), "writes_with_none": sum(1 for c in counts if c == 0)},
            "lock_wait_ms": figure(waits, groups), "longest_lock_wait_per_write_ms": figure(longest, longest_groups),
            "lock_waits_above_1ms": sum(1 for w in waits if w > 1e-3)}


def _reads_summary(pieces: list, lock_windows_of, request_windows_of) -> dict:
    """Over pieces, per kind of write: the reads in the writes' lock windows; the reads that overlap the client's whole request
    (labelled as that); and the reads that overlap no write request at all."""
    out: dict = {}
    for kind in sorted({kind for p in pieces for kind in lock_windows_of(p)}):
        reads, asked, windows = [], [], []
        pooled_waits, pooled_e, pooled_groups = [], [], []
        shift = 0.0
        for p in pieces:  # the pieces' clocks are put end to end so that one piece's reads cannot fall in another piece's windows
            ws = lock_windows_of(p).get(kind, [])
            lo = min([r["t0"] for r in p["reads"]] + [w[0] for w in ws], default=0.0)
            hi = max([r["t1"] for r in p["reads"]] + [w[1] for w in ws], default=0.0)
            reads += [{**r, "t0": r["t0"] - lo + shift, "t1": r["t1"] - lo + shift} for r in p["reads"]]
            asked += [{**r, "t0": r["lock_asked"] - lo + shift, "t1": r["lock_asked"] - lo + shift} for r in p["reads"] if r.get("lock_asked") is not None]
            windows += [(w[0] - lo + shift, w[1] - lo + shift, w[2]) for w in ws]
            shift += hi - lo + 1.0
            rw = request_windows_of(p).get(kind, [])
            for w, rs in zip(rw, beside(p["reads"], [(x[0], x[1]) for x in rw])):
                for r in rs:
                    pooled_waits.append(r["lock_wait"])
                    pooled_e.append(r["e"])
                    pooled_groups.append(w[2])
        out[kind] = {"reads_that_asked_for_the_lock_in_the_writer_lock_window": {
                         "window": "from the moment the write request asked for the writer lock to the moment it let it go; a read is in it if the read itself asked for "
                                   "the reader lock in that time (both moments from the server's reports, on the one machine clock): the reads the write made wait",
                         **waits_in_windows(asked, windows, "lock_wait")},
                     "reads_sent_or_being_answered_in_the_writer_lock_window": {
                         "what": "every read whose request overlaps the lock window, also those that already held the reader lock when the writer asked (the writer waited "
                                 "for them, they did not wait for it) and those not yet at the lock: a description, not the wait the write caused",
                         **waits_in_windows(reads, windows, "lock_wait")},
                     "reads_overlapping_the_whole_request": {"what": "every read that overlaps the client's whole write request, most of which never met the writer lock: a "
                                                                     "description of the load beside the request, not the wait the write caused",
                                                             "reader_lock_wait_ms": figure(pooled_waits, pooled_groups), "read_request_ms": figure(pooled_e, pooled_groups)}}
    others = []
    for p in pieces:
        starts, ends = merged(p["all_writes"])
        others += [r for r in p["reads"] if not overlapping(starts, ends, r["t0"], r["t1"])]
    out["reads_beside_no_write"] = {"read_request_ms": per_entry(others, "e"), "reader_lock_wait_ms": per_entry(others, "lock_wait"),
                                    "by_channel_median_ms": {ch: round(statistics.median([r["e"] for r in others if r["ch"] == ch]) * 1e3, 3)
                                                             for ch in sorted({r["ch"] for r in others})}}
    return out


def _group(pairs) -> dict:
    out: dict = {}
    for key, v in pairs:
        if v is not None:
            out.setdefault(key, []).append(v)
    return out


def summarise_cell(part: str, pieces: list[dict], minimum: int | None = None) -> dict:
    """One part with one number of readers, its repeats together. `pieces`: [{piece, writes, reads, writer}]; the events of a piece
    that failed as a whole and the events that failed their own checks are counted and left out of every figure."""
    kind = "approval" if part == "approvals" else "swap"
    out: dict = {"repeats": len(pieces), "pieces": [p["piece"]["piece_name"] for p in pieces]}
    minimum = MIN_EVENTS[part] if minimum is None else minimum
    out_whole = lambda p: bool(p["piece"].get("failed_as_a_whole") or (part == "swaps" and p["piece"].get("swaps_left_out_because")))
    mine = [(p, w) for p in pieces for w in p["writes"] if w["kind"] == kind and w.get("timed")]
    whole = [(p, w) for p, w in mine if out_whole(p)]
    own = [(p, w) for p, w in mine if not out_whole(p) and w.get("problems")]
    timed = [(p, w) for p, w in mine if not out_whole(p) and not w.get("problems")]
    good = [p for p in pieces if not out_whole(p)]
    keep = {id(w) for _, w in timed}
    out["timed_events"] = len(timed)
    out["events_left_out"] = {"failed_their_own_checks": len(own), "in_pieces_that_failed_as_a_whole": len(whole),
                              "pieces_that_failed_as_a_whole": sorted({p["piece"]["piece_name"] for p, _ in whole})}
    out["untimed_first_events"] = sum(1 for p in pieces for w in p["writes"] if w["kind"] == kind and not w.get("timed"))
    for p in pieces:
        windows = []
        for w in p["writes"]:
            windows += [(w["t0"], w["t1"])] if w["kind"] == "approval" else [(x["t0"], x["t1"]) for x in (w["release"], w["approve"]) if x]
        p["all_writes"] = windows + [(r["t0"], r["t1"]) for r in p["writer"]]
    kept = lambda p: [w for w in p["writes"] if id(w) in keep]
    if part == "approvals":
        g = [w["doc"] for _, w in timed]
        out["approvals_by_class"] = _count(f"{w['workflow']}/{w['state']}/{w['action']}" for _, w in timed)
        out["approval_request_ms"] = figure([w["client"] for _, w in timed], g)
        out["approval_writer_lock_wait_ms"] = figure([w.get("write_wait") for _, w in timed], g)
        out["approval_writer_lock_hold_ms"] = figure([w.get("write_hold") for _, w in timed], g)
        out["approval_server_total_ms"] = figure([w.get("server_total") for _, w in timed], g)
        out["writer_lock_holds_per_request"] = _count(str(w.get("write_holds")) for _, w in timed)
        firsts = [(w["doc"], f) for _, w in timed for f in w["firsts"]]
        fg = [d for d, _ in firsts]
        out["first_read_after_ms"] = figure([f["first"] for _, f in firsts], fg)
        out["next_read_after_ms"] = figure([f["next"] for _, f in firsts], fg)
        out["first_minus_next_ms"] = figure([f["first"] - f["next"] for _, f in firsts], fg)
        out["first_read"] = "GET /documents (the list: every document decided for the person) by people who gained the document, sent right after the approval; the same request again"
        out["people_gaining_per_approval"] = {"median": statistics.median([w["gained"] for _, w in timed]) if timed else None,
                                              "min": min((w["gained"] for _, w in timed), default=None), "max": max((w["gained"] for _, w in timed), default=None)}
        out["by_workflow"] = {name: {"events": len(ws), "writer_lock_hold_median_ms": round(statistics.median(ws) * 1e3, 4)}
                              for name, ws in sorted(_group((w["workflow"], w.get("write_hold")) for _, w in timed).items())}
        lock_windows_of = lambda p: {"approval": [(*lock_window(w), w["doc"]) for w in kept(p) if lock_window(w)]}
        request_windows_of = lambda p: {"approval": [(w["t0"], w["t1"], w["doc"]) for w in kept(p)]}
        if good and good[0]["piece"]["readers"]:
            out["reads"] = _reads_summary(good, lock_windows_of, request_windows_of)
    else:
        ok = [(p, w) for p, w in timed if w.get("approve")]
        g = [w["workflow"] for _, w in ok]
        rel, app = [w["release"] for _, w in ok], [w["approve"] for _, w in ok]
        out["release_request_ms"] = figure([x["client"] for x in rel], g)
        out["release_copy_under_reader_lock_ms"] = figure([x.get("read_hold") for x in rel], g)
        out["release_checks_no_lock_ms"] = figure([x.get("checks_no_lock") for x in rel], g)
        out["release_checks_wait_for_reader_lock_ms"] = figure([x.get("checks_read_wait") for x in rel], g)
        out["release_writer_lock_wait_ms"] = figure([x.get("write_wait") for x in rel], g)
        out["release_writer_lock_hold_ms"] = figure([x.get("write_hold") for x in rel], g)
        out["approve_request_ms"] = figure([x["client"] for x in app], g)
        out["approve_copy_under_reader_lock_ms"] = figure([x.get("read_hold") for x in app], g)
        out["approve_checks_no_lock_ms"] = figure([x.get("checks_no_lock") for x in app], g)
        out["approve_checks_wait_for_reader_lock_ms"] = figure([x.get("checks_read_wait") for x in app], g)
        out["checks_no_lock"] = ("the whole run of the checks before the commit (World._evaluate), on a copy of the world with no lock held; inside it the engine takes the "
                                 "reader lock for a moment to read which documents the world holds, and the time it waited for that lock (behind a writer) is given apart")
        out["swap_writer_lock_wait_ms"] = figure([x.get("write_wait") for x in app], g)
        out["swap_writer_lock_hold_ms"] = figure([x.get("write_hold") for x in app], g)
        out["by_workflow"] = {}
        for name in sorted(set(g)):
            ws = [w for _, w in ok if w["workflow"] == name]
            med = lambda xs: round(statistics.median(xs) * 1e3, 4)
            out["by_workflow"][name] = {"documents": ws[0]["documents"], "swaps": len(ws), "swap_writer_lock_hold_median_ms": med([w["approve"]["write_hold"] for w in ws]),
                                        "release_checks_no_lock_median_ms": med([w["release"]["checks_no_lock"] for w in ws]),
                                        "approve_checks_no_lock_median_ms": med([w["approve"]["checks_no_lock"] for w in ws]),
                                        "release_request_median_ms": med([w["release"]["client"] for w in ws]), "approve_request_median_ms": med([w["approve"]["client"] for w in ws])}
        swaps_of = lambda p: [w for w in kept(p) if w.get("approve")]
        lock_windows_of = lambda p: {"release": [(*lock_window(w["release"]), w["workflow"]) for w in swaps_of(p) if lock_window(w["release"])],
                                     "approve": [(*lock_window(w["approve"]), w["workflow"]) for w in swaps_of(p) if lock_window(w["approve"])]}
        request_windows_of = lambda p: {"release": [(w["release"]["t0"], w["release"]["t1"], w["workflow"]) for w in swaps_of(p)],
                                        "approve": [(w["approve"]["t0"], w["approve"]["t1"], w["workflow"]) for w in swaps_of(p)]}
        if good and good[0]["piece"]["readers"]:
            out["reads"] = _reads_summary(good, lock_windows_of, request_windows_of)
            acts: dict = {}
            for which in ("release", "approve"):
                rows, windows, shift = [], [], 0.0
                for p in good:
                    ws = lock_windows_of(p)[which]
                    lo = min([r["t0"] for r in p["writer"]] + [w[0] for w in ws], default=0.0)
                    hi = max([r["t1"] for r in p["writer"]] + [w[1] for w in ws], default=0.0)
                    rows += [{**r, "t0": r["write_asked"] - lo + shift, "t1": r["write_asked"] - lo + shift} for r in p["writer"] if r.get("write_asked") is not None]
                    windows += [(w[0] - lo + shift, w[1] - lo + shift, w[2]) for w in ws]
                    shift += hi - lo + 1.0
                got = waits_in_windows(rows, windows, "write_wait")
                acts[which] = {"document_actions_that_asked_for_the_writer_lock_in_the_swaps_lock_window": got}
            sent = [r for p in good for r in p["writer"]]
            acts["all_actions_sent_beside"] = {"what": "one document action per so many timed swaps, sent to arrive about when the swap's approval asks for the writer lock",
                                               "actions": len(sent), "action_writer_lock_wait_ms": figure([r.get("write_wait") for r in sent], [r["doc"] for r in sent]),
                                               "action_request_ms": figure([r["client"] for r in sent], [r["doc"] for r in sent])}
            out["document_actions"] = acts
    out["per_repeat_medians_ms"] = []
    for p in good:
        ws = kept(p)
        if part == "approvals":
            row = {"request": [w["client"] for w in ws], "writer_lock_wait": [w.get("write_wait") for w in ws], "writer_lock_hold": [w.get("write_hold") for w in ws]}
        else:
            ws = [w for w in ws if w.get("approve")]
            row = {"release_request": [w["release"]["client"] for w in ws], "release_checks_no_lock": [w["release"].get("checks_no_lock") for w in ws],
                   "approve_request": [w["approve"]["client"] for w in ws], "swap_writer_lock_wait": [w["approve"].get("write_wait") for w in ws],
                   "swap_writer_lock_hold": [w["approve"].get("write_hold") for w in ws]}
        out["per_repeat_medians_ms"].append({"repeat": p["piece"]["repeat"], "events": len(ws),
                                             **{key: (round(statistics.median([x for x in v if x is not None]) * 1e3, 4) if any(x is not None for x in v) else None) for key, v in row.items()}})
    out["minimum_events"] = minimum
    if len(timed) < minimum:
        out = too_few(out)
        out["too_few"] = f"{len(timed)} valid timed events, fewer than the {minimum} a cell needs: no figure is given"
    return out


def too_few(value):
    """`value` with every figure replaced by its number of events and the mark `too_few` (no median, no interval, no per-repeat or
    per-workflow median)."""
    if isinstance(value, dict):
        if "events" in value and ("median" in value or len(value) == 1):
            return {"events": value["events"], "too_few": True}
        if "median" in value:
            return {"too_few": True}
        return {k: ("left out: too few events" if k in ("per_repeat_medians_ms", "by_workflow", "by_channel_median_ms") else too_few(v)) for k, v in value.items()}
    return value


def summary(out_dir: Path, expected: list[tuple] | None = None) -> dict:
    """The summary of every complete piece under `out_dir`; `ok` only if every expected piece is there, complete and without a failure."""
    out_dir = Path(out_dir)
    plan = json.loads((out_dir / "plan.json").read_text())
    loaded, failures, missing = [], [], []
    names = [piece_name(*e) for e in expected] if expected is not None else sorted(d.name for d in out_dir.iterdir() if (d / "piece.json").exists())
    for name in names:
        d = out_dir / name
        if not is_complete(d):
            missing.append(name)
            if (d / "piece.json").exists():
                failures += [{"piece": name, **f} for f in json.loads((d / "piece.json").read_text()).get("failures", [])]
            continue
        piece = json.loads((d / "piece.json").read_text())
        piece["piece_name"] = name
        failures += [{"piece": name, **f} for f in piece["failures"]]
        loaded.append({"piece": piece, "writes": _rows(d / "writes.jsonl"), "reads": [r for f in sorted(d.glob("reader_*.jsonl")) for r in _rows(f) if "fail" not in r],
                       "writer": [r for f in sorted(d.glob("writer_*.jsonl")) for r in _rows(f) if "fail" not in r]})
    failures += [{"piece": "plan", "what": p} for p in plan.get("problems", [])]
    cells = {}
    for part in PARTS:
        for readers in sorted({p["piece"]["readers"] for p in loaded if part in p["piece"].get("parts", [])}, reverse=True):
            mine = sorted((p for p in loaded if part in p["piece"].get("parts", []) and p["piece"]["readers"] == readers), key=lambda p: p["piece"]["repeat"])
            asked = ((mine[0]["piece"].get("settings") or {}).get(f"min_{part}") if mine else None)
            cells[f"{part}, {readers} readers"] = summarise_cell(part, mine, asked)
    short = sorted(name for name, c in cells.items() if c.get("too_few"))
    failures += [{"piece": "summary", "what": f"{name}: {cells[name]['too_few']}"} for name in short]
    first = loaded[0]["piece"] if loaded else {}
    digests = {p["piece"]["piece_name"]: p["piece"].get("state_digest_start") for p in loaded}
    acted = lambda when: [p["piece"]["piece_name"] for p in loaded if (p["piece"].get("autovacuum_guard") or {}).get(when)]
    autovacuum = {"settings": (first.get("autovacuum_guard") or {}).get("settings"), "switched_off_on_the_copies_for": first.get("autovacuum_switched_off_on_the_copy"),
                  "pieces_where_a_table_was_vacuumed_or_analysed_before_the_timed_writes": acted("before_the_timed_writes"),
                  "pieces_where_a_table_was_vacuumed_or_analysed_during_the_timed_writes": acted("during_the_timed_writes"),
                  "pieces_failed_because_it_was_a_table_the_requests_use": acted("during_the_timed_writes_on_tables_the_requests_use"),
                  "note": "the tables and times are in each piece's autovacuum_guard"}
    by_class = {p["piece"]["piece_name"]: p["piece"].get("approvals_by_class") for p in loaded}
    cycled = {p["piece"]["piece_name"]: p["piece"].get("documents_cycled_beside_the_swaps") for p in loaded if p["piece"].get("beside_writers")}
    ap = plan["approvals"]
    return {"test": "hold times", "size": plan["size"], "documents": plan["collection"]["documents"], "people": plan["collection"]["people"],
            "ok": not failures and not missing and bool(loaded), "failures": failures, "pieces_missing_or_incomplete": missing, "pieces": [p["piece"]["piece_name"] for p in loaded],
            "pieces_failed_as_a_whole": {p["piece"]["piece_name"]: p["piece"]["failed_as_a_whole"] for p in loaded if p["piece"].get("failed_as_a_whole")},
            "state_digest": {"plan": plan["state_digest"], "every_piece_started_from_it": bool(digests) and all(v == plan["state_digest"] for v in digests.values())},
            "plan": {"mix": ap.get("mix"), "warm_mix": ap.get("warm_mix"), "approvals_by_class": ap.get("approvals_by_class"), "warm_by_class": ap.get("warm_by_class"),
                     "every_piece_sent_the_mix": all(v == ap.get("approvals_by_class") for v in by_class.values() if v),
                     "classes_looked_at": (ap.get("looked") or {}).get("classes"), "problems": plan.get("problems", []),
                     "workflows_swapped": [{"name": w["name"], "documents": w["documents"], "witness": w["witness"] is not None} for w in plan["swaps"]["workflows"]],
                     "workflows_not_swapped": plan["swaps"]["not_swapped"], "documents_cycled_beside_the_swaps": [c["doc"] for c in plan["cycles"]],
                     "documents_cycled_asked": plan.get("cycle_docs_asked"), "documents_cycled_per_piece": cycled, "releasers": plan["releasers"],
                     "document_actions_beside_the_swaps": plan.get("document_actions_beside_the_swaps"), "history_rows_against_autovacuum_thresholds": plan.get("history_room")},
            "lock_measurement": first.get("lock_measurement"),
            "table_storage_parameters_read_back_from_the_copy": first.get("table_storage_parameters_read_back_from_the_copy"),
            "autovacuum": autovacuum,
            "units": "milliseconds; median and p95 with 95% bootstrap intervals (2,000 resamples, seed 1) resampling whole documents (approvals) or workflows (swaps)",
            "cells": cells,
            "provenance": first.get("provenance"), "engine_tree": first.get("engine_tree"), "pairs": plan["pairs"], "postgres": first.get("postgres"),
            "server": first.get("server"), "clients_on": first.get("clients_on"), "settings": first.get("settings"),
            "per_piece": [{key: p["piece"].get(key) for key in ("piece_name", "machine", "ok", "attempt", "failed_as_a_whole", "swaps_left_out_because", "state_after_approvals", "seconds", "cleaned_at_start", "copy_seconds", "idle_start",
                                                                "load_average_before", "load_average_at_go", "load_average_after", "first_writes", "autovacuum_wait", "settle",
                                                                "warmup", "timed_events", "timed_writes_from", "timed_writes_seconds", "clients", "client_exit_codes",
                                                                "state_digest_start", "state_digest_end", "reload", "autovacuum_guard", "rows_written", "checkpoints",
                                                                "collection_visibility", "started", "finished")} for p in loaded],
            "description": __doc__}


# ── the entry point ────────────────────────────────────────────────────────────────────────────────────────────────────────────

def run_all(a) -> int:
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    plan_file = out_dir / "plan.json"
    if not plan_file.exists():
        plan = make_plan(a)
        tmp = plan_file.with_name("plan.json.part")
        tmp.write_text(json.dumps(plan, indent=1, default=str))
        os.replace(tmp, plan_file)
        print(f"wrote {plan_file} ({plan['seconds']} s)", file=sys.stderr, flush=True)
    plan = json.loads(plan_file.read_text())
    if plan["pairs"]["sha256"] != pairs_mod.sha256_of(a.pairs):
        raise SystemExit("the pairs file is not the one the plan was made with")
    if plan.get("problems"):
        print("not run: " + "; ".join(plan["problems"]), file=sys.stderr, flush=True)
        return 1
    beside_plan = plan.get("document_actions_beside_the_swaps") or {}
    if beside_plan and (beside_plan.get("swaps_per_workflow"), beside_plan.get("one_per_timed_swaps")) != (a.swaps, a.swaps_per_action):
        raise SystemExit("the plan was made for another number of swaps or of swaps per document action")
    readers = [int(r) for r in a.readers.split(",")]
    todo = pieces_of(readers, a.repeats)
    print(f"plan of {plan['size']}: {plan['collection']['documents']} documents; {len(todo)} pieces {[piece_name(*p) for p in todo]}, each "
          f"{sum(plan['approvals'].get('approvals_by_class', {}).values())} timed approvals and {len(plan['swaps']['workflows']) * a.swaps} timed swaps; "
          f"{beside_plan.get('per_piece')} document actions beside the swaps in the pieces with readers", file=sys.stderr, flush=True)
    if getattr(a, "plan_only", False):
        return 0
    longest = 0.0
    for r, k in todo:
        d = out_dir / piece_name(r, k)
        if is_complete(d):
            continue
        used = time.monotonic() - began
        if a.budget_seconds and longest and used + 1.2 * longest > a.budget_seconds:
            print(f"stopping before {d.name}: {used:.0f} s used of {a.budget_seconds}; the same command goes on from here", file=sys.stderr, flush=True)
            return BUDGET_EXIT
        t = time.monotonic()
        res = run_piece(a, plan, r, k, d)
        if res["failed_as_a_whole"]:  # run once more; the first attempt's folder is kept beside it
            print(f"{record.now()} {d.name}: failed as a whole ({res['failed_as_a_whole'][0]}); run once more", file=sys.stderr, flush=True)
            kept = d.with_name(d.name + "_first_attempt")
            if kept.exists():
                shutil.rmtree(kept)
            shutil.copytree(d, kept)
            res = run_piece(a, plan, r, k, d, attempt=2)
        longest = max(longest, time.monotonic() - t)
        print(f"{record.now()} {d.name}: complete={res['complete']} ok={res['ok']} failures={len(res['failures'])} failed_as_a_whole={len(res['failed_as_a_whole'])} "
              f"timed_events={res.get('timed_events')} seconds={res['seconds']}", file=sys.stderr, flush=True)
    s = summary(out_dir, todo)
    (out_dir / "summary.json").write_text(json.dumps(s, indent=1, default=str))
    print(f"wrote {out_dir / 'summary.json'}: ok={s['ok']} failures={len(s['failures'])} missing={s['pieces_missing_or_incomplete']}", file=sys.stderr, flush=True)
    return 0 if s["ok"] else 1


def main(argv=None) -> None:
    from . import httpserve

    ap = argparse.ArgumentParser(prog="python -m evalkit.doccost.holdtimes", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="the server of a piece (started by `all`)")
    httpserve.add_arguments(s)
    s.add_argument("--dsn", required=True)
    s.add_argument("--namespace", required=True)
    s.add_argument("--files", required=True)
    s.add_argument("--releasers", help="the two people who may release and approve a workflow version, comma-separated")
    for name in ("reader", "writer"):
        s = sub.add_parser(name, help=f"one {name} client beside the writes (started by `all`)")
        s.add_argument("--port", type=int, required=True)
        s.add_argument("--piece-dir", required=True)
        s.add_argument("--control", required=True)
        s.add_argument("--go", default="go", help="the file of the control folder the client waits for")
        s.add_argument("--clients", type=int, default=1)
        s.add_argument("--index", type=int, required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--request-timeout", type=float, default=600.0)
        if name == "reader":
            s.add_argument("--pairs", required=True)
            s.add_argument("--start", type=int, default=0)
            s.add_argument("--end", type=int, default=120)
            s.add_argument("--channels", default=",".join(READ_CHANNELS))
            s.add_argument("--limit", type=int, default=5)
    s = sub.add_parser("all", help="the plan, every piece not yet complete, the summary")
    s.add_argument("--dsn", required=True, help="the cluster, without dbname (e.g. host=SOCK port=P user=postgres)")
    s.add_argument("--database", default="stategate", help="the collection's database: the template of every copy, never written")
    s.add_argument("--namespace", default="union")
    s.add_argument("--files", required=True)
    s.add_argument("--pairs", required=True)
    s.add_argument("--size", required=True, help="the collection's label, kept in every record (x1, x3, x10)")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--port", type=int, default=8951)
    s.add_argument("--parts", default=",".join(PARTS), help="the parts of every piece, in this order")
    s.add_argument("--readers", default="8,0", help="numbers of reading clients, each a set of pieces (0: the writes alone)")
    s.add_argument("--repeats", type=int, default=3)
    s.add_argument("--mix", help='a JSON file {"timed": {class: n}, "warm": {class: n}} in place of the module\'s mix (for a small trial)')
    s.add_argument("--swaps", type=int, default=10, help="timed swaps per workflow per piece")
    s.add_argument("--first-readers", type=int, default=8, help="people who gain a document whose first and next list requests are timed, per approval")
    s.add_argument("--outsiders", type=int, default=8, help="people with no access after an approval whose refusal is checked, per approval")
    s.add_argument("--channels", default=",".join(READ_CHANNELS))
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--end", type=int, default=120)
    s.add_argument("--limit", type=int, default=5)
    s.add_argument("--autovacuum-wait-max", type=float, default=180.0, help="the longest wait, after the untimed first writes, for autovacuum to have nothing left to do, seconds")
    s.add_argument("--no-autovacuum-tables", default="", help="tables of the namespace's own schema whose autovacuum is switched off on each copy (never on the collection), "
                                                              "comma-separated, recorded; e.g. workflows,workflow_releases, which the timed swaps write past the thresholds")
    s.add_argument("--settle", type=int, default=6, help="settling searches per pair, channel and round before the timed work (httpclient.settle_server); 0: none")
    s.add_argument("--warmup-rounds", type=int, default=1, help="untimed rounds of every read request before the clients start")
    s.add_argument("--prepared-max", type=int, help="prepared statements the driver keeps per database session on the server (default: the driver's own, 100)")
    s.add_argument("--idle-load", type=float, default=0.0, help="before every piece wait until the 1-minute load average is under this (0: no wait)")
    s.add_argument("--idle-wait-max", type=float, default=900.0)
    s.add_argument("--gap", type=float, default=0.25, help="seconds between a check and the next timed write")
    s.add_argument("--lead", type=float, default=3.0, help="seconds the clients beside run before the first write")
    s.add_argument("--tail", type=float, default=1.0, help="seconds the clients beside run after the last write")
    s.add_argument("--beside-writers", type=int, default=1, help="clients sending document actions beside the swaps, in the pieces with readers")
    s.add_argument("--swaps-per-action", type=int, default=4, help="such a client sends one document action at every so-many-th timed swap (the same at every size)")
    s.add_argument("--min-approvals", type=int, default=MIN_EVENTS["approvals"], help="valid timed approvals a cell (one number of readers, its repeats together) needs for figures")
    s.add_argument("--min-swaps", type=int, default=MIN_EVENTS["swaps"], help="valid timed swaps a cell needs for figures")
    s.add_argument("--plan-only", action="store_true", help="make the plan, print the pieces, run nothing (exit 1 if the size cannot be run)")
    s.add_argument("--cycle-docs", type=int, default=4, help="documents such clients move forth and back: exactly this many, or the size is not run")
    s.add_argument("--request-timeout", type=float, default=600.0)
    s.add_argument("--budget-seconds", type=float, default=3300.0, help="no piece is started that would end after this many seconds (0: no limit); exit status 75 then")
    s.add_argument("--copy-prefix", default="holdtimes", help="the databases made are <prefix>_plan and <prefix>_r<readers>_k<repeat>")
    s.add_argument("--keep-copies", action="store_true")
    s.add_argument("--machine", default=__import__("socket").gethostname())
    s = sub.add_parser("summary", help="the summary of the pieces of a folder")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        serve(a)
    elif a.cmd == "reader":
        reader(a)
    elif a.cmd == "writer":
        writer(a)
    elif a.cmd == "all":
        sys.exit(run_all(a))
    else:
        res = summary(Path(a.out_dir))
        text = json.dumps(res, indent=1, default=str)
        if a.out:
            Path(a.out).write_text(text + "\n")
        print(text)
        if not res["ok"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
