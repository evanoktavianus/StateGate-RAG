"""The agents test, part A: N concurrent clients sending agent requests to one server, each client its own OS process.

    python -m evalkit.doccost.agents run --clients N --window 180 --dsn DSN --namespace union --files DIR --pairs PAIRS --port P --run-dir R
    python -m evalkit.doccost.agents summary --run-dir R [--out R/summary.json]

`run` starts one server (`serve`: the engine's HTTP application, one process, `httpserve.build_app` with timers on), lets one client go
once round the entries alone (warm-up, not counted), then starts N client processes (`client`). Each client keeps one persistent HTTP
connection, logs in as the asker of each entry (the asker's own token) and goes round the entries [start, end) of the fixed list (default
the first 120) from entry i * n / N, sending every channel of `--channels` for each entry, until it is told to stop. No model is called.

The counted window: from the moment the last client sent its first request (T) to T + window. The clients go on for `--tail` seconds
after T + window, so that a request sent inside the window is answered while every client is still sending; the window is complete only
if every client was still sending at T + window and every client exited normally (`window_of`); the summary refuses an incomplete one.
The unit is a channel call: one request of a plain channel, or one agent tool call (which makes one or more HTTP requests; the number is
in each record and summarised). Calls per second = successful calls answered inside the window / window, given with failed calls per
second and HTTP requests per second beside it. The waits are of the successful calls SENT inside the window (each is answered: a client
finishes its call before it stops). The reported waits are per channel; the figure over all channels mixed is a description only.

The reader-lock wait is about 0 by construction in part A: no request in it writes, so no writer ever holds or waits for the lock; it is
measured to show that, not because readers are expected to wait.

Per request (one line of `client_<i>.jsonl`, written as the run goes):
  e_request    the client's wait: from the request being written to the socket to its answer read (one persistent connection)
  server_total from the moment the ASGI application is entered (after uvicorn has read the request from the socket) to the response start
  queue_pool   waiting in line for a thread: the sum, over every hand-over of the request to the thread pool (each sync dependency and the
               route are separate hand-overs), of the time from the hand-over to the function starting in a worker thread (anyio's thread
               limiter and the worker queue; `pool_hops` of them). The pool has `thread_pool_tokens` threads (recorded in every run;
               anyio's default 40): with more clients than threads, calls wait here for a thread to be free, which is where the wait
               of every channel, list and open included, grows once the clients outnumber the threads
  queue_lock   waiting in line for the world: the time spent acquiring the world's reader lock (the engine's own `lock.on_wait` hook, called
               at the end of every hold; a writer holding or waiting makes readers wait)
  queue_db     waiting in line for the database: the time each database read waited for its connection (the repository's `_read`:
               without a read pool, the default, the one connection under the repository's lock; with `--pool-size`, a pooled one)
  a_visible    checking: the asker's visible set
  b_store_list the list of visible versions handed to the store (units of documents and the split), less its connection waits
  ranking      the database: keyword and vector ranking statements (keyword_call + vector_call less their own b), less their
               connection waits
  rest         server_total less all of the above: routing, body parsing and validation, the authentication, building the answer, and
               the event loop's own turns between hand-overs
  outside      e_request - server_total: loopback transport, the time the request waited for the single event loop to read it, for
               a tool the client's own work between its HTTP calls, and processor contention from the client processes on the same
               machine
For an agent tool (one tool call = one or more HTTP requests) every server part is the sum over its HTTP requests.
All times are wall-clock in one Python process that holds the interpreter lock: every part, the thread hand-over gap included,
contains the time its thread waited for the interpreter lock while other requests ran.
For the open channels the access decision (which version the person reads, the guidance) is not timed apart: it is inside `rest`, so no
checking figure is given for them, only the whole request and its waits in line.

Failures, counted over the whole run and inside the window, listed and left out of every time: any answer outside the asker's visible
set (`httpclient.check_visible`, also for each HTTP request an agent tool makes); any status other than the expected one (200; 404 for
the refused opens), for a tool any of its HTTP requests answered other than 200 (or 404 for the refused opens), since the tools' gateway
turns any other answer into an empty one.

Processor use: the run samples, every `--cpu-every` seconds, the user + system time of the server process, of every PostgreSQL process
(postmaster and its children) and of every client process (/proc); the summary gives each as cores used over the window."""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import httpclient, observe, pairs as pairs_mod, record, run as run_mod, stages

PARTS = ("queue_pool", "queue_lock", "queue_db", "a_visible", "b_store_list", "ranking", "rest")
TIMING_KEYS = ("total", "queue_pool", "pool_hops", "queue_lock", "lock_reads", "lock_held", "queue_db", "db_reads", "queue_db_b", "queue_db_rank", "queue_db_other",
               "a", "b", "keyword_call", "vector_call", "b_in_keyword", "b_in_vector")
HIT = 404  # the expected status of a refused open


def mono() -> float:
    """One clock shared by every process of the machine (CLOCK_MONOTONIC)."""
    return time.clock_gettime(time.CLOCK_MONOTONIC)


# ── the server ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def install_wait_timers(world, spans_var) -> None:
    """Times the two places a request waits in line, into the request's spans (`spans_var`, set by `httpserve.TimingMiddleware`):
    every hand-over to the thread pool (anyio.to_thread.run_sync, which Starlette and FastAPI call for every plain `def` dependency
    and route: the hand-over is timed from the call to the function starting in a worker) and every hold of the world's reader lock
    (the engine's `lock.on_wait`). Neither changes what runs: the function handed over is called with the same arguments in the same
    worker, the lock is the engine's."""
    import anyio.to_thread

    inner = anyio.to_thread.run_sync

    async def run_sync(func, *args, **kwargs):
        asked = time.perf_counter()

        def started(*a):
            s = spans_var.get()
            if s is not None:
                s["queue_pool"] += time.perf_counter() - asked
                s["pool_hops"] += 1.0
            return func(*a)

        return await inner(started, *args, **kwargs)

    anyio.to_thread.run_sync = run_sync

    def on_wait(kind, waited, held):
        s = spans_var.get()
        if s is not None and kind == "read":
            s["queue_lock"] += waited
            s["lock_reads"] += 1.0
            s["lock_held"] += held

    world.lock.on_wait = on_wait


def set_prepare_threshold(repo, value) -> list:
    """Diagnostic only (`--diag-prepare-threshold`), never in a measured run: psycopg's `prepare_threshold` on every connection the
    repository holds (its own and, with a pool, each idle pooled one): "0" prepares every statement at once, "none" never prepares.
    Returns the connections changed."""
    conns = [repo._conn, *(list(repo._pool._pool) if repo._pool is not None else [])]
    for c in conns:
        c.prepare_threshold = None if value == "none" else int(value)
    return conns


def install_connection_timer(spans_var, diag_prepare=None) -> None:
    """Times, in this process, how long each database read waits for its connection: every read of the repository (and of its index)
    takes one through the repository's `_read` (the one connection under its lock, or a pooled one); the repository opened by the
    server gets, on the instance, a `_read` that enters the repository's own and notes the time until the connection is handed over,
    by where the request is: in the list handed to the store (stage b), in a ranking, or elsewhere. The connection and the statement
    are the repository's."""
    from contextlib import contextmanager

    from . import httpserve, store

    opened = store.open_repository

    def open_repository(*args, **kwargs):
        repo = opened(*args, **kwargs)
        if diag_prepare is not None:
            set_prepare_threshold(repo, diag_prepare)
        inner = repo._read

        @contextmanager
        def timed():
            t = time.perf_counter()
            with inner() as conn:
                s = spans_var.get()
                if s is not None:
                    dt = time.perf_counter() - t
                    s["queue_db"] += dt
                    s["db_reads"] += 1.0
                    where = "b" if s.get("_b") else ("rank" if s.get("_in", "outside") in ("keyword", "vector") else "other")
                    s["queue_db_" + where] += dt
                yield conn

        repo._read = timed
        return repo

    store.open_repository = open_repository
    staged = httpserve._RequestStagedIndex._by_unit

    def by_unit(self, visible):
        s = spans_var.get()
        if s is not None:
            s["_b"] = "yes"
        try:
            return staged(self, visible)
        finally:
            if s is not None:
                s["_b"] = ""

    httpserve._RequestStagedIndex._by_unit = by_unit


def serve(args) -> None:
    import anyio.to_thread
    import uvicorn

    from . import httpserve

    args.role = "normal"
    args.pool_size = args.pool_size or None  # 0: the repository's default, one connection under its lock
    if args.timers == "on":
        install_connection_timer(httpserve.SPANS, args.diag_prepare_threshold)
    app, world, info = httpserve.build_app(args)
    info["diagnostic"] = {"prepare_threshold": args.diag_prepare_threshold} if args.diag_prepare_threshold is not None else None
    if args.timers == "on":  # with timers off: the same server with no timer at all (for what the timers cost)
        install_wait_timers(world, httpserve.SPANS)
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    kw = dict(host="127.0.0.1", port=args.port, log_level="warning", lifespan="off", workers=1, access_log=False, timeout_keep_alive=httpserve.KEEP_ALIVE,
              backlog=args.backlog)
    config = uvicorn.Config(app, **kw)
    server = uvicorn.Server(config)
    orig = server.startup

    async def startup(sockets=None):
        limiter = anyio.to_thread.current_default_thread_limiter()
        if args.threads:
            limiter.total_tokens = args.threads
        info["limits"] = {"uvicorn": {**{k: v for k, v in kw.items() if k != "host"}, "http": config.http, "loop": config.loop, "limit_concurrency": config.limit_concurrency,
                                      "uvicorn_version": uvicorn.__version__},
                          "thread_pool_tokens": limiter.total_tokens, "thread_pool": "anyio default thread limiter (every plain def dependency and route)",
                          "pg_read_pool": args.pool_size, "pg_read_pool_opened": info.get("pg_read_pool"),
                          "reader_writer_lock": "docflow.stores.workflow_releases.ReadWriteLock (many readers, one writer, a waiting writer first)"}
        with open(os.open(run / f"server_{args.port}.json", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            json.dump(info, f, default=str)
        await orig(sockets)
        (run / f"ready_{args.port}.json").write_text(json.dumps({"port": args.port, "pid": os.getpid(), "at": record.now()}))

    server.startup = startup
    server.run()


# ── one client ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────

class SeenConn(httpclient.Conn):
    """A connection that keeps every response since `reset` (the HTTP requests of one agent tool call)."""

    def __init__(self, port: int) -> None:
        super().__init__(port)
        self.seen: list = []

    def call(self, method, path, token, body=None):
        r = super().call(method, path, token, body)
        self.seen.append((method, path, r))
        return r


def channel_of(method: str, path: str) -> str | None:
    """The plain channel an HTTP request of an agent tool is (for its visible-set check)."""
    if method == "POST" and path.startswith("/search/"):
        return {"keyword": "keyword", "semantic": "vector", "hybrid": "hybrid"}.get(path.rsplit("/", 1)[1])
    if path == "/documents":
        return "list"
    if path.startswith("/documents/"):
        return "open_version" if "/versions/" in path else "open"
    return None


def split(channel: str, e_request: float, timings: list[dict]) -> dict:
    """One request's record from the client's wait and the Server-Timing of each HTTP request it made (one, or several for a tool)."""
    t = {k: sum(x.get(k, 0.0) for x in timings) for k in TIMING_KEYS}
    ranking = (t["keyword_call"] - t["b_in_keyword"]) + (t["vector_call"] - t["b_in_vector"])
    rec = {"e_request": e_request, "server_total": t["total"], "outside": e_request - t["total"], "queue_pool": t["queue_pool"], "pool_hops": int(t["pool_hops"]),
           "queue_lock": t["queue_lock"], "lock_reads": int(t["lock_reads"]), "lock_held": t["lock_held"], "queue_db": t["queue_db"], "db_reads": int(t["db_reads"]),
           "a_visible": t["a"], "b_store_list": t["b"] - t["queue_db_b"], "ranking": ranking - t["queue_db_rank"], "http_requests": len(timings)}
    # every part net of the database waits inside it, so that the parts add up to the server total
    rec["rest"] = rec["server_total"] - sum(rec[k] for k in PARTS if k != "rest")
    rec["waiting_in_line"] = rec["queue_pool"] + rec["queue_lock"] + rec["queue_db"]
    return rec


expected_status = httpclient.expected_status


def tool_http_failures(channel: str, statuses: list) -> list:
    """The statuses of a tool call's HTTP requests that are not allowed: every one must be 200, or 404 for a refused open (the
    gateway turns any other answer into an empty list, no hits or a refusal, so the tool's own answer cannot show it)."""
    allowed = {200, HIT} if expected_status(channel) == HIT else {200}
    return [s for s in statuses if s not in allowed]


def prepare(a, info: dict) -> list[dict]:
    """The entries [start, end) of the fixed list as requests: question text and stored vector, the documents and versions each channel
    names, the channels the entry has what they need for."""
    chosen, _ = run_mod.block(a.pairs, a.start, a.end)
    qs = pairs_mod.question_set()
    vecs = pairs_mod.vectors([p["question"] for p in chosen])
    visible = info["visible"]
    channels = tuple(a.channels.split(","))
    out = []
    for i, p in enumerate(chosen):
        if p["asker"] not in visible or p["question"] not in vecs:
            continue
        req = {"query": qs[p["question"]]["text"], "vector": vecs[p["question"]], "open_doc": p.get("open_doc"), "hidden_doc": p.get("hidden_doc"),
               **httpclient.named_versions(p, visible[p["asker"]], info)}
        out.append({"entry": a.start + i, "asker": p["asker"], "req": req, "channels": [c for c in channels if stages.available(c, req)]})
    return out


def send(conn: SeenConn, info: dict, item: dict, channel: str, limit: int):
    """(response or tool result, status, the server timings, why it fails or None)."""
    asker, req = item["asker"], item["req"]
    conn.seen = []
    if channel in stages.TOOLS:
        out = httpclient.tool_call(conn, info["tokens"], asker, channel, req, limit)
        status = httpclient.status_of(channel, out)
        timings = [httpclient.server_timing(r.headers.get("server-timing")) for _, _, r in conn.seen]
        why = None
        for method, path, r in conn.seen:
            ch = channel_of(method, path)
            if ch is not None and r.status == 200:
                why = why or httpclient.check_visible(ch, r, info["visible"][asker], req)
        bad = tool_http_failures(channel, [r.status for _, _, r in conn.seen])
        if bad:
            why = f"the tool's HTTP requests answered {bad}" + (f"; {why}" if why else "")
    else:
        out = httpclient.request(conn, channel, info["tokens"][asker], req, limit)
        status = out.status
        timings = [httpclient.server_timing(out.headers.get("server-timing"))]
        why = httpclient.check_visible(channel, out, info["visible"][asker], req) if status == 200 else None
    if status != expected_status(channel):
        doc = stages._opened(stages.TOOLS.get(channel, channel), req)[0] if stages.TOOLS.get(channel, channel) in stages.OPENS else None
        cause = " (the document id holds '/': no route matches it)" if doc and "/" in doc else ""
        why = f"status {status}, expected {expected_status(channel)}{cause}" + (f"; {why}" if why else "")
    return out, status, timings, why


def client(a) -> None:
    """One client process. With `--rounds R` it goes R times round the entries and stops (the warm-up); else it waits for `go`, goes
    round until `stop` exists. It writes `started_<i>` just before its first request is sent (the moment it starts sending)."""
    control = Path(a.control)
    info = json.loads((Path(a.run_dir) / f"server_{a.port}.json").read_text())
    items = prepare(a, info)
    n = len(items)
    first = (a.index * n) // a.clients
    conn = SeenConn(a.port)
    out = open(a.out, "w", encoding="utf-8")
    go, stop = control / "go", control / "stop"
    if not a.rounds:
        (control / f"ready_{a.index}").write_text(json.dumps({"pid": os.getpid(), "entries": n, "first_entry": first}))
        while not go.exists():
            time.sleep(0.005)
    k, started, failures = 0, False, 0
    try:
        while True:
            item = items[(first + k) % n]
            rnd = k // n
            if a.rounds and rnd >= a.rounds:
                break
            for ch in item["channels"]:
                t0 = mono()
                if not started:
                    (control / f"started_{a.index}").write_text(json.dumps({"t": t0}))
                    started = True
                resp, status, timings, why = send(conn, info, item, ch, a.limit)
                t1 = mono()
                rec = {"c": a.index, "entry": item["entry"], "asker": item["asker"], "ch": ch, "round": rnd, "t0": t0, "t1": t1, "status": status,
                       **split(ch, resp.seconds, timings)}
                if why:
                    rec["fail"] = why
                    failures += 1
                out.write(json.dumps(rec) + "\n")
                if not a.rounds and stop.exists():
                    return
            k += 1
            out.flush()
    finally:
        out.flush()
        out.close()
        conn.close()
        (control / f"done_{a.index}").write_text(json.dumps({"requests_failed": failures, "entries_sent": k, "t": mono()}))


# ── processor use ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

TICK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def cpu_seconds(pid: int) -> float | None:
    """User + system time of a live process (/proc/<pid>/stat), in seconds."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    fields = text[text.rindex(")") + 2:].split()
    return (int(fields[11]) + int(fields[12])) / TICK


def children_of(pid: int) -> list[int]:
    out = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                text = (d / "stat").read_text()
            except OSError:
                continue
            if int(text[text.rindex(")") + 2:].split()[1]) == pid:
                out.append(int(d.name))
    return out


def cpu_sample(server_pid: int, postmaster: int | None, clients: list[int]) -> dict:
    """Processor seconds so far; PostgreSQL's is None (not measured) when its postmaster is not known or not readable here."""
    s = lambda pids: sum(v for v in (cpu_seconds(p) for p in pids) if v is not None)
    pg = [postmaster, *children_of(postmaster)] if postmaster and cpu_seconds(postmaster) is not None else []
    return {"t": mono(), "server": cpu_seconds(server_pid), "postgres": s(pg) if pg else None, "postgres_processes": len(pg), "clients": s(clients)}


def cores_used(samples: list[dict], start: float, end: float) -> dict:
    """Each process group's processor time over [start, end] (the samples nearest each end) as cores used."""
    if not samples:
        return {}
    a = min(samples, key=lambda x: abs(x["t"] - start))
    b = min(samples, key=lambda x: abs(x["t"] - end))
    span = b["t"] - a["t"]
    if span <= 0:
        return {}
    out = {k: round((b[k] - a[k]) / span, 3) if a.get(k) is not None and b.get(k) is not None else "not measured" for k in ("server", "postgres", "clients")}
    out.update(sampled_from=a["t"], sampled_to=b["t"], note="cores used = processor seconds / wall seconds between the samples nearest the window's ends")
    return out


# ── the run ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _py(*args) -> list[str]:
    return [sys.executable, "-m", "evalkit.doccost.agents", *args]


def _wait(paths, procs, timeout, what):
    t = time.time()
    while not all(p.exists() for p in paths):
        for p in procs:
            if p.poll() is not None and p.returncode != 0:
                raise SystemExit(f"{what}: a process stopped (exit {p.returncode})")
        if time.time() - t > timeout:
            raise SystemExit(f"{what}: not done in {timeout} s")
        time.sleep(0.02)


def postmaster_pid(conn) -> int | None:
    data = conn.execute("SHOW data_directory").fetchone()[0]
    try:
        return int(Path(data, "postmaster.pid").read_text().split()[0])
    except OSError:
        return None


def run(a) -> None:
    from . import store

    run_dir = Path(a.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    control = run_dir / "control"
    control.mkdir(exist_ok=True)
    for f in control.iterdir():
        f.unlink()
    common = ["--dsn", a.dsn, "--namespace", a.namespace, "--files", a.files, "--port", str(a.port), "--run-dir", str(run_dir)]
    server = None
    if a.start_server:
        log = open(run_dir / f"server_{a.port}.log", "a")
        (run_dir / f"ready_{a.port}.json").unlink(missing_ok=True)
        server = subprocess.Popen(_py("serve", *common, "--askers", a.pairs, "--pool-size", str(a.pool_size), "--timers", a.timers,
                                      *(["--threads", str(a.threads)] if a.threads else []),
                                      *(["--diag-prepare-threshold", a.diag_prepare_threshold] if a.diag_prepare_threshold else []),
                                      *(["--prepared-max", str(a.prepared_max)] if getattr(a, "prepared_max", None) else [])),
                                  stdout=log, stderr=subprocess.STDOUT)
        _wait([run_dir / f"ready_{a.port}.json"], [server], 3600, "the server")
    ready = json.loads((run_dir / f"ready_{a.port}.json").read_text())
    info = json.loads((run_dir / f"server_{a.port}.json").read_text())
    conn = store.connect(a.dsn)
    header = {"test": "agents part A", "clients": a.clients, "window_seconds": a.window, "entries": [a.start, a.end], "channels": a.channels.split(","),
              "limit": a.limit, "warmup_rounds": a.warmup_rounds, "prepared_max": getattr(a, "prepared_max", None), "pairs_sha256": pairs_mod.sha256_of(Path(a.pairs)), "run_note": getattr(a, "run_note", None), "machine": getattr(a, "machine", None), "pairs": a.pairs, "provenance": record.provenance(), "server_pid": ready["pid"],
              "limits": {**info.get("limits", {}), "postgres_max_connections": conn.execute("SHOW max_connections").fetchone()[0]},
              "postgres": record.postgres(conn), "collection": info.get("collection"), "server_load_seconds": info.get("load_seconds"),
              "load_average_before": record.load_average(), "started": record.now(),
              "clients_on": "the same machine as the server", "description": __doc__}
    postmaster = postmaster_pid(conn)
    header["timers"] = a.timers
    header["diagnostic"] = info.get("diagnostic")
    header["postgres_cpu"] = "measured (postmaster and its children)" if postmaster else "not measured: postmaster.pid could not be read on this machine"
    conn.close()
    ccommon = [*common, "--pairs", a.pairs, "--start", str(a.start), "--end", str(a.end), "--channels", a.channels, "--limit", str(a.limit), "--control", str(control)]
    procs = []
    samples = []
    cpu_file = open(run_dir / "cpu.jsonl", "w")
    try:
        # autovacuum guard: vacuum and analyse counts of the collection and its unit tables before the warm-up and after the window
        gconn = store.connect(a.dsn)
        searched = set(store.namespace_schemas(gconn, a.namespace) + list(store.unit_schemas(gconn, a.namespace).values()))
        guard_schemas = store.all_schemas(gconn)  # every namespace of the database; a stop only for the searched tables
        guard_before = store.vacuum_counts(gconn, guard_schemas)
        header["collection_visibility"] = {k: v for k, v in store.visibility(gconn, sorted(searched)).items() if k != "per_table"}
        gconn.close()
        header["settling"] = {"warmup_rounds": a.warmup_rounds, "reference_settle": None, "normal_settle": None,
                              "note": "agents part A has one server and no reference side; its settling is the untimed warm-up rounds of one client before the window"}
        if a.warmup_rounds:
            t = time.perf_counter()
            w = subprocess.run(_py("client", *ccommon, "--clients", "1", "--index", "0", "--rounds", str(a.warmup_rounds), "--out", str(run_dir / "warmup.jsonl")))
            if w.returncode != 0:
                raise SystemExit("the warm-up client failed")
            header["warmup_seconds"] = round(time.perf_counter() - t, 1)
            for f in control.iterdir():
                f.unlink()
        if getattr(a, "idle_load", 0):  # an idle machine right before the timed window (after the warm-up, which keeps the cache warm)
            header["idle_start"] = record.wait_idle(a.idle_load, a.idle_wait_max)
        bconn = store.connect(a.dsn)
        buffers_before = observe.buffers(bconn)  # after the warm-up: what the window reads from disk is recorded (all sessions of the database)
        bconn.close()
        for i in range(a.clients):
            procs.append(subprocess.Popen(_py("client", *ccommon, "--clients", str(a.clients), "--index", str(i), "--out", str(run_dir / f"client_{i}.jsonl")),
                                          stdout=open(run_dir / f"client_{i}.log", "w"), stderr=subprocess.STDOUT))
        _wait([control / f"ready_{i}" for i in range(a.clients)], procs, 600, "the clients' start")
        pids = [p.pid for p in procs]

        def sample():
            s = cpu_sample(ready["pid"], postmaster, pids)
            samples.append(s)
            cpu_file.write(json.dumps(s) + "\n")
            cpu_file.flush()

        sample()
        (control / "go").write_text(json.dumps({"t": mono()}))
        header["go"] = mono()
        while not all((control / f"started_{i}").exists() for i in range(a.clients)):
            if any(p.poll() is not None for p in procs):
                raise SystemExit("a client stopped before every client had started")
            time.sleep(0.01)
        last_start = max(json.loads((control / f"started_{i}").read_text())["t"] for i in range(a.clients))
        until = last_start + a.window + a.tail
        nxt = mono()
        while mono() < until:
            if mono() >= nxt:
                sample()
                nxt += a.cpu_every
            if any(p.poll() is not None for p in procs):
                break
            time.sleep(min(0.05, max(0.0, until - mono())))
        sample()
        (control / "stop").write_text(json.dumps({"t": mono()}))
        for p in procs:
            try:
                p.wait(120)
            except subprocess.TimeoutExpired:
                p.kill()
        header["exit_codes"] = [p.returncode for p in procs]
        header["last_start"] = last_start
        gconn = store.connect(a.dsn)
        header["blocks_after_warmup"] = observe.hit_ratio(buffers_before, observe.buffers(gconn)) if buffers_before else None
        header["autovacuum_guard"] = {"tables": len(guard_before), "changed": store.vacuum_changes(guard_before, store.vacuum_counts(gconn, guard_schemas)),
                                      "read": "before the warm-up and after the window"}
        running = store.vacuums_running(gconn)
        hit = [c["table"] for c in header["autovacuum_guard"]["changed"] if c["table"].split(".")[0] in searched and c["table"].split(".")[1] in store.SEARCHED_TABLES]
        hit += [r["table"] for r in running if r["table"] and r["table"].split(".")[0] in searched and r["table"].split(".")[1] in store.SEARCHED_TABLES]
        header["autovacuum_guard"].update(vacuums_running_at_end=running, searched_tables_hit=sorted(set(hit)))
        gconn.close()
        header["load_average_after"] = record.load_average()
        header["finished"] = record.now()
    finally:
        cpu_file.close()
        for p in procs:
            if p.poll() is None:
                p.kill()
        (run_dir / "run.json").write_text(json.dumps(header, indent=1, default=str))
        if server is not None:
            server.send_signal(signal.SIGTERM)
            try:
                server.wait(30)
            except subprocess.TimeoutExpired:
                server.kill()
    print(f"wrote {run_dir / 'run.json'}; summary: python -m evalkit.doccost.agents summary --run-dir {run_dir}", file=sys.stderr)


# ── the summary (a separate step, from the raw records) ────────────────────────────────────────────────────────────────────────

def window_of(starts: list[float], last_answers: list[float], length: float) -> dict:
    """The counted window: from the last client's first request to `length` later; complete only if every client was still answered
    at or after its end (no client stopped inside it)."""
    start = max(starts)
    end = start + length
    first_stop = min(last_answers)
    return {"start": start, "end": end, "seconds": length, "complete": first_stop >= end, "first_client_stopped": first_stop}


def counted(recs: list[dict], w: dict) -> list[dict]:
    """Calls SENT inside the window (whenever answered: a client answers every call it sends before it stops), for the waits."""
    return [r for r in recs if w["start"] <= r["t0"] < w["end"]]


def answered_in(recs: list[dict], w: dict) -> list[dict]:
    """Calls ANSWERED inside the window, for the rate."""
    return [r for r in recs if w["start"] <= r["t1"] <= w["end"]]


def rates(recs: list[dict], w: dict) -> dict:
    """Per second over the window: successful channel calls, failed ones, and the HTTP requests of the successful ones."""
    ans = answered_in(recs, w)
    ok = [r for r in ans if "fail" not in r]
    return {"calls_per_second": round(len(ok) / w["seconds"], 3), "failed_calls_per_second": round((len(ans) - len(ok)) / w["seconds"], 3),
            "http_requests_per_second": round(sum(r.get("http_requests", 1) for r in ok) / w["seconds"], 3)}


class Refused(SystemExit):
    """The summary gives no numbers for this run."""


def check_usable(w: dict, exit_codes, cores: dict) -> None:
    why = []
    if not w["complete"]:
        why.append(f"the window is incomplete: a client stopped at {w['first_client_stopped']:.3f}, before the window's end {w['end']:.3f}")
    if exit_codes is None or any(c != 0 for c in exit_codes):
        why.append(f"not every client exited normally (exit codes {exit_codes})")
    for k in ("server", "postgres", "clients"):
        if not isinstance(cores.get(k), (int, float)):
            why.append(f"processor use of {k} not measured")
    if why:
        raise Refused("no numbers from this run: " + "; ".join(why))


def percentile(xs: list[float], q: float) -> float | None:
    """The q-th percentile by linear interpolation between order statistics (q in 0..100)."""
    if not xs:
        return None
    s = sorted(xs)
    pos = (len(s) - 1) * q / 100
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


OPEN_PARTS = ("queue_pool", "queue_lock", "queue_db", "waiting_in_line", "outside", "server_total")
OPEN_NOTE = "an open's access decision is not timed apart (it is inside the request): no checking figure; the whole request and its waits in line"


def describe(recs: list[dict], channel: str | None = None) -> dict:
    ms = lambda v: None if v is None else round(v * 1e3, 3)
    e = [r["e_request"] for r in recs]
    out = {"calls": len(recs), "http_requests": sum(r.get("http_requests", 1) for r in recs),
           "wait_ms": {"p50": ms(percentile(e, 50)), "p95": ms(percentile(e, 95)), "p99": ms(percentile(e, 99)), "max": ms(max(e) if e else None)}}
    is_open = channel is not None and stages.TOOLS.get(channel, channel) in stages.OPENS
    keys = OPEN_PARTS if is_open else (*PARTS, "waiting_in_line", "outside", "server_total")
    split_ms = {}
    for k in keys:
        v = [r[k] for r in recs]
        split_ms[k] = {"mean": ms(sum(v) / len(v)) if v else None, "p50": ms(percentile(v, 50)), "p95": ms(percentile(v, 95))}
    out["split_ms"] = split_ms
    if is_open:
        out["note"] = OPEN_NOTE
    return out


def _count(keys) -> dict:
    out: dict = {}
    for k in keys:
        out[" | ".join(k)] = out.get(" | ".join(k), 0) + 1
    return dict(sorted(out.items()))


def load_client(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except ValueError:  # a last line cut off by a stop
                pass
    return out


def summary(run_dir: Path) -> dict:
    head = json.loads((run_dir / "run.json").read_text())
    per = [load_client(run_dir / f"client_{i}.jsonl") for i in range(head["clients"])]
    per = [p for p in per if p]
    if len(per) != head["clients"]:
        return {"run": head, "error": f"{head['clients'] - len(per)} clients wrote no request"}
    w = window_of([p[0]["t0"] for p in per], [p[-1]["t1"] for p in per], head["window_seconds"])
    samples = [json.loads(l) for l in (run_dir / "cpu.jsonl").read_text().splitlines() if l.strip()]
    cores = cores_used(samples, w["start"], w["end"])
    check_usable(w, head.get("exit_codes"), cores)
    recs = [r for p in per for r in p]
    inside = counted(recs, w)
    channels = sorted({r["ch"] for r in recs})
    fails = [r for r in recs if "fail" in r]
    timed = [r for r in inside if "fail" not in r]  # a failed call is counted as a failure and kept out of the times
    late = sum(1 for r in inside if r["t1"] > w["first_client_stopped"])
    limits = head.get("limits") or {}
    carried = {k: head.get(k) for k in ("autovacuum_guard", "idle_start", "settling", "collection_visibility", "pairs_sha256", "blocks_after_warmup",
                                         "prepared_max", "run_note", "machine", "provenance", "postgres", "load_average_before", "load_average_after")}
    guard_stop = bool((head.get("autovacuum_guard") or {}).get("searched_tables_hit"))
    out = {"clients": head["clients"], "timers": head.get("timers", "on"), **carried, "guard_stop": guard_stop, "pool_size": limits.get("pg_read_pool_opened"),
           "thread_pool_tokens": limits.get("thread_pool_tokens"), "diagnostic": head.get("diagnostic"), "window": w,
           **rates(recs, w),
           "by_channel": {c: describe([r for r in timed if r["ch"] == c], c) for c in channels},
           "all_channels_mixed": {**describe(timed), "note": "a description only: the channels are mixed in the proportions of the entries; the reported waits are per channel"},
           "calls_per_client_in_window": {"min": min(len(counted(p, w)) for p in per), "max": max(len(counted(p, w)) for p in per)},
           "sent_in_window_answered_after_a_client_stopped": late,
           "cores_used": cores,
           "failures": {"whole_run": len(fails), "in_window": sum(1 for r in inside if "fail" in r),
                        "outside_visible_set": sum(1 for r in fails if "visible set" in r["fail"] or "the list is not" in r["fail"]),
                        "by_kind": _count((r["ch"], r["fail"].split(";")[0]) for r in fails),
                        "entries": sorted({r["entry"] for r in fails}), "first": fails[:10]},
           "calls_whole_run": len(recs), "limits": head.get("limits"), "load_average": [head.get("load_average_before"), head.get("load_average_after")],
           "exit_codes": head.get("exit_codes"), "warmup_seconds": head.get("warmup_seconds"),
           "definitions": ("times in milliseconds; unit: a channel call (a tool call makes one or more HTTP requests); waits over the successful calls "
                           "sent inside the window; calls per second = successful calls answered inside the window / window; the reader-lock wait is "
                           "about 0 by construction (no writer runs in part A); see the module text for each part")}
    return out


def add_server_arguments(s) -> None:
    from . import httpserve

    httpserve.add_arguments(s)
    s.add_argument("--dsn", required=True)
    s.add_argument("--namespace", required=True)
    s.add_argument("--files", required=True)
    s.add_argument("--pool-size", type=int, default=0, help="the repository's read pool (PostgresRepository pool_size); 0, the default: none, every read on "
                                                           "the one connection under its lock, as the repository opens when nothing is set")
    s.add_argument("--threads", type=int, help="the thread pool's size (default: anyio's, 40)")
    s.add_argument("--backlog", type=int, default=2048)
    s.add_argument("--diag-prepare-threshold", choices=("0", "none"), help="diagnostic only: psycopg's prepare_threshold on the repository's connections")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evalkit.doccost.agents", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="the server of part A (timers on, waits in line timed)")
    add_server_arguments(s)
    for name in ("client", "run"):
        s = sub.add_parser(name)
        s.add_argument("--dsn", required=True)
        s.add_argument("--namespace", required=True)
        s.add_argument("--files", required=True)
        s.add_argument("--pairs", required=True)
        s.add_argument("--port", type=int, default=8811)
        s.add_argument("--run-dir", required=True)
        s.add_argument("--start", type=int, default=0)
        s.add_argument("--end", type=int, default=120)
        s.add_argument("--channels", default=",".join(stages.CHANNELS))
        s.add_argument("--limit", type=int, default=5)
        s.add_argument("--clients", type=int, required=name == "run", default=1)
        if name == "client":
            s.add_argument("--index", type=int, required=True)
            s.add_argument("--control", required=True)
            s.add_argument("--out", required=True)
            s.add_argument("--rounds", type=int, default=0, help="go round this many times and stop (the warm-up); 0: until told to stop")
        else:
            s.add_argument("--window", type=float, default=180.0, help="the counted window, seconds")
            s.add_argument("--tail", type=float, default=30.0, help="seconds the clients go on after the window, so that a call sent inside it is answered under the same load")
            s.add_argument("--timers", choices=("on", "off"), default="on", help="off: the server with no timer (client waits only), for what the timers cost")
            s.add_argument("--diag-prepare-threshold", choices=("0", "none"), help="diagnostic only, never in a measured run: psycopg's prepare_threshold on the repository's connections")
            s.add_argument("--warmup-rounds", type=int, default=1)
            s.add_argument("--cpu-every", type=float, default=1.0)
            s.add_argument("--pool-size", type=int, default=0, help="0 (default): the repository's own default, no pool")
            s.add_argument("--threads", type=int)
            s.add_argument("--prepared-max", type=int, help="prepared statements the driver keeps per database session on the server (default: the driver's own, 100)")
            s.add_argument("--idle-load", type=float, default=0.0, help="right before the timed window (after the warm-up) wait until the 1-minute load average is under this (0: no wait)")
            s.add_argument("--run-note", help="a note written into the run record (the chain: its mode, the order of the runs and this one's place)")
            s.add_argument("--machine", help="a label for the machine, set by hand, kept in the run record (no host name: results are published)")
            s.add_argument("--idle-wait-max", type=float, default=900.0)
            s.add_argument("--start-server", action=argparse.BooleanOptionalAction, default=True)
    s = sub.add_parser("summary")
    s.add_argument("--run-dir", required=True)
    s.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        serve(a)
    elif a.cmd == "client":
        client(a)
    elif a.cmd == "run":
        run(a)
    else:
        try:
            res = summary(Path(a.run_dir))
        except Refused as e:
            if a.out:
                Path(a.out).write_text(json.dumps({"refused": str(e)}) + "\n")
            raise
        text = json.dumps(res, indent=1, default=str)
        if a.out:
            Path(a.out).write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
