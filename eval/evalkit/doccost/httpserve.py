"""The engine served over HTTP for the timed requests: one server process on a real loopback socket, the engine's own application
(`docflow.interface_api_http.create_app` over `docflow.interface_host.Host`), the collection opened from PostgreSQL.

Three kinds of server, chosen by `--role`:

  normal      the real collection, opened as a deployed server opens it (`world_store.open_world`: the world as the repository holds it,
              written through from then on; with `--multiplier` above 1 the world is loaded without a store and its histories are
              lengthened in this process first, `histories.lengthen`, so nothing is written to the collection). With `--timers on` every
              request's stages are measured by timers put around the service's doors (`stages.StagedIndex` and the enforcement's
              `visible`, as in the direct test) and returned in a `Server-Timing` response header; with `--timers off` the same
              server with no timer and no header.
  reference   the same application, the same login, each asker over that asker's own permitted-only namespace (`reference.build`;
              one server for all the askers of a run, `--ref-map`): the enforcement's
              visible set is empty and the guidance of a hit is not looked up (no access decision is made), and the index searches the
              namespace's units whole with the visible-list condition folded away (`PartitionedIndex` with `units`, the measurement mode
              of `PostgresRepository.fold_visible_filter`). The namespace holds only what that asker may read.

At start the server issues a token for every person (`AuthenticationDirectory.issue`, as a host hands each person theirs) and writes
them, with the visible sets of the given askers computed by direct engine calls before serving (finding and opening; the reference
for the checks), the engine's record and what was lengthened, into `--run-dir` (mode 0600), then `ready.json` once the socket listens.

    python -m evalkit.doccost serve --role normal --timers on --port 8711 --dsn DSN --namespace union --files DIR --run-dir R [--askers PAIRS]
    python -m evalkit.doccost serve --role reference --ref-map MAP.json --port 8713 --dsn DSN --namespace union --files DIR --run-dir R

Server-Timing names (milliseconds): a (the visible set), b (the list handed to the store: units of documents and the split),
keyword_call and vector_call (the time inside keyword and vector ranking, b included: c = keyword_call - b_in_keyword,
d = vector_call - b_in_vector), b_in_keyword, b_in_vector, total (the whole request inside the
server, from the first byte the application sees to the response start)."""
from __future__ import annotations

import contextvars
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from . import collection, record, stages, store

KEEP_ALIVE = 3600  # seconds an idle persistent connection stays open
SPANS: contextvars.ContextVar = contextvars.ContextVar("doccost_spans", default=None)


class _Spans:
    """Adds to the spans of the request being answered (a context variable the middleware sets; the route's thread sees it)."""

    def __getitem__(self, key):
        s = SPANS.get()
        return 0.0 if s is None else s[key]

    def __setitem__(self, key, value):
        s = SPANS.get()
        if s is not None:
            s[key] = value

    def clear(self):
        pass


class _RequestStagedIndex(stages.StagedIndex):
    """`StagedIndex` whose note of which ranking is running is kept with the request, so that requests answered at the same time by
    several threads do not mix their stages."""

    @property
    def _in(self):
        s = SPANS.get()
        return "outside" if s is None else s.get("_in", "outside")

    @_in.setter
    def _in(self, value):
        s = SPANS.get()
        if s is not None:
            s["_in"] = value


MEMORY_ROUTE = "/doccost-memory"  # this launcher's own route: the server process's resident and peak memory
PLANS_ROUTE = "/doccost-plans"  # this launcher's own route: the prepared statements of the server's database sessions and how often each was planned


def prepared_plans(repos: dict) -> dict:
    """{session name: {statement name: [runs with the kept plan, runs planned afresh, the statement's start]}} for each repository's own
    database session (pg_prepared_statements of that session)."""
    out = {}
    for key, repo in repos.items():
        with repo._read() as c:
            rows = c.execute("SELECT name, generic_plans, custom_plans, left(statement, 80) FROM pg_prepared_statements", prepare=False).fetchall()
        out[key] = {name: [int(g), int(cu), st] for name, g, cu, st in rows}
    return out


def process_memory() -> dict:
    out = {}
    for line in open("/proc/self/status"):
        if line.startswith(("VmRSS:", "VmHWM:")):
            out["rss_kb" if line.startswith("VmRSS") else "peak_kb"] = int(line.split()[1])
    return out


class TimingMiddleware:
    """ASGI: with `timed`, a fresh spans record per request and `Server-Timing` on the response start. After the response has been sent
    (outside the timed span) `after()` runs: it empties the decision log, which the engine appends one entry to per request and which
    would otherwise grow without bound over a run. GET /doccost-memory answers the process's memory; GET /doccost-plans the prepared
    statements of its database sessions (`plans()`)."""

    def __init__(self, app, timed: bool = True, after=None, plans=None) -> None:
        self.app, self.timed, self.after, self.plans = app, timed, after, plans

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        if scope["path"] in (MEMORY_ROUTE, PLANS_ROUTE):
            body = json.dumps(process_memory() if scope["path"] == MEMORY_ROUTE else (self.plans() if self.plans else {})).encode()
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
            await send({"type": "http.response.body", "body": body})
            return
        try:
            if self.timed:
                await self._timed(scope, receive, send)
            else:
                await self.app(scope, receive, send)
        finally:
            if self.after is not None:
                self.after()

    async def _timed(self, scope, receive, send):
        spans = defaultdict(float)
        token = SPANS.set(spans)
        t0 = time.perf_counter()

        async def timed_send(message):
            if message["type"] == "http.response.start":
                spans["total"] = time.perf_counter() - t0
                value = ", ".join(f"{k};dur={v * 1e3:.4f}" for k, v in sorted(spans.items()) if isinstance(v, float))
                message = {**message, "headers": [*message.get("headers", []), (b"server-timing", value.encode())]}
            await send(message)

        try:
            await self.app(scope, receive, timed_send)
        finally:
            SPANS.reset(token)


def _list_timer(world):
    """The listing reads `world.visible` directly: an attribute on the world instance times it into the request's spans (the method
    itself is the class's, unchanged, and every other caller reaches the same one)."""
    inner = world.visible
    spans = _Spans()

    def visible(user, *, for_search=True):
        t = stages.clock()
        out = inner(user, for_search=for_search)
        if not for_search:
            spans["a"] = spans["a"] + stages.clock() - t
        return out

    world.visible = visible


class _WholeUnits:
    """The reference index of several askers: each asker's searches are of the units of that asker's own permitted-only namespace,
    whole (no visible list). The asker is the person the request's token belongs to, noted by the enforcement's `visible` (called by
    every search before it ranks, in the request's thread)."""

    def __init__(self, indexes: dict) -> None:
        import threading

        self.indexes = indexes  # asker -> (PartitionedIndex over the asker's namespace, its units)
        self.local = threading.local()

    def note(self, user):
        self.local.user = user
        return {}

    def _mine(self):
        return self.indexes[self.local.user]

    def search(self, query, visible, limit=5, units=None):
        index, mine = self._mine()
        return index.search(query, {}, limit, units=mine)

    def similar(self, vector, visible, limit=5, units=None):
        index, mine = self._mine()
        return index.similar(vector, {}, limit, units=mine)

    def passages_of(self, doc, version):
        return []


def build_app(args) -> tuple:
    """(application, world, what to write to the run folder)."""
    from docflow.authentication_directory import AuthenticationDirectory
    from docflow.document_service.retrieve import PartitionedIndex
    from docflow.document_service.service import DocumentService
    from docflow.interface_api_http import create_app
    from docflow.interface_host import Host
    from docflow.stores.world_store import load_world, open_world

    from . import histories, reference

    info: dict = {"role": args.role, "timers": args.timers, "provenance": record.provenance(), "started": record.now()}
    if args.workflow_dir:
        histories.WORKFLOW_DIRS.insert(0, Path(args.workflow_dir))
    repo = store.open_repository(args.dsn, args.namespace, args.files, pool_size=getattr(args, "pool_size", None))
    if args.prepared_max:  # how many prepared statements the driver keeps per database session (its default: 100)
        repo._conn.prepared_max = args.prepared_max
    info["prepared_max"] = repo._conn.prepared_max
    pool = getattr(repo, "_pool", None)
    if args.prepared_max and pool is not None:  # the read pool's connections too: each taken once, set, given back (min = max size, so they are kept)
        taken = [pool.getconn() for _ in range(pool.max_size)]
        for c in taken:
            c.prepared_max = args.prepared_max
        for c in taken:
            pool.putconn(c)
        info["prepared_max_pool"] = args.prepared_max
    info["pg_read_pool"] = getattr(getattr(repo, "_pool", None), "max_size", None)
    t = time.perf_counter()
    lengthen = args.role == "normal" and (args.multiplier or 1) > 1
    if lengthen or args.role == "reference" or args.open == "load_world":
        world = load_world(repo, release_by=collection.RIGHTS, approve_by=collection.RIGHTS)
        info["opened"] = "world_store.load_world (no store: nothing is written)"
    else:
        world = open_world(repo, release_by=collection.RIGHTS, approve_by=collection.RIGHTS)
        info["opened"] = "world_store.open_world (as a deployed server: written through)"
    info["load_seconds"] = round(time.perf_counter() - t, 3)
    info["memory_after_load"] = process_memory()  # the world loaded, before any session is issued or anything is lengthened
    if not world.documents:  # a server needs a collection to serve: a restored snapshot, `synth`, or the union build
        raise SystemExit(f"the namespace {args.namespace} holds no documents: restore or build the collection first")
    stages.check_stock_world(world)
    if lengthen:
        index = PartitionedIndex(repo)
        texts = lambda d, v: [p.content for p in sorted(index.passages_of(d, v), key=lambda p: p.seq)] or None
        only = None
        if args.subset:
            first = [p.get("open_doc") for p in json.loads(Path(args.askers).read_text())["pairs"]] if args.askers else []
            only = histories.subset(world, args.subset, first, args.seed)
        before = histories.visible_sets(world, histories.oracle_people(world, args.check_people, args.seed) if args.check_people else None)
        originals = {d: doc.timeline for d, doc in world.documents.items()}
        done = histories.lengthen(world, args.multiplier, args.method, only=only, texts=texts)
        info["histories"] = {k: v for k, v in done.items() if k != "walks"}
        info["checks"] = {"same_access": histories.same_access(before, world)}
        if done["walks"]:
            sample = histories.oracle_sample(done, world, args.oracle_per_group, args.seed)
            info["checks"]["oracle"] = histories.oracle_check(world, done, originals, sample, histories.oracle_people(world, args.oracle_people, args.seed))
    ref_repos = {}
    if args.role == "reference":
        mapping = json.loads(Path(args.ref_map).read_text())  # asker -> the asker's permitted-only namespace
        conn = store.connect(args.dsn)
        indexes = {}
        for asker, ns in mapping.items():
            ref_repo = store.open_repository(args.dsn, ns, args.ref_files)
            ref_repo.fold_visible_filter = True
            if args.prepared_max:
                ref_repo._conn.prepared_max = args.prepared_max
            ref_repos[asker] = ref_repo
            indexes[asker] = (PartitionedIndex(ref_repo), list(store.unit_schemas(conn, ns)))
        conn.close()
        corpus = _WholeUnits(indexes)
        service = DocumentService(world, corpus)
        service.enforcement.visible = lambda user, *, for_search=True: corpus.note(user)  # no access decision: the namespace holds only what the asker may read
        service.enforcement.guidance = lambda doc_id, user=None: None
        info["reference"] = {"namespaces": mapping}
    elif args.timers == "on":
        service = DocumentService(world, _RequestStagedIndex(repo, _Spans()))
        inner = service.enforcement.visible
        spans = _Spans()

        def visible(user, *, for_search=True):
            t = stages.clock()
            out = inner(user, for_search=for_search)
            spans["a"] = spans["a"] + stages.clock() - t
            return out

        service.enforcement.visible = visible
        _list_timer(world)
    else:
        service = DocumentService(world, PartitionedIndex(repo))
    directory = AuthenticationDirectory(world)
    host = Host(directory, service, releasers=frozenset(getattr(args, "releasers", None) or ()))  # nobody unless a test names who may release
    app = create_app(None, host)
    if args.role == "reference":
        people = sorted(ref_repos)
    elif args.askers:  # a session for each asker of the run only (a session per person would add memory the test does not measure)
        people = sorted({p["asker"] for p in json.loads(Path(args.askers).read_text())["pairs"]} & set(world.users))
    else:
        people = sorted(world.users)
    info["tokens"] = {p: directory.issue(p) for p in people}
    info["sessions_issued"] = len(people)
    sessions = ref_repos if args.role == "reference" else {"normal": repo}
    app = TimingMiddleware(app, timed=args.timers == "on" or args.role == "reference", after=service.enforcement.log.clear,
                           plans=lambda: prepared_plans(sessions))
    if args.askers and args.role == "normal":
        askers = sorted({p["asker"] for p in json.loads(Path(args.askers).read_text())["pairs"]} & set(world.users))
        info["visible"] = {a: {"find": world.visible(a, for_search=True), "open": world.visible(a, for_search=False)} for a in askers}
    if args.role == "normal" and args.timers == "on":
        info["oracle_originals"] = histories.oracle_decisions(world, seed=args.seed)
    info["entries"] = histories.entry_stats(world)
    info["newest"] = {d: doc.timeline.version for d, doc in world.documents.items()} if args.role == "normal" else {}
    info["collection"] = {"documents": len(world.documents), "people": len(world.users), "history_entries_total": sum(len(d.timeline.entries) for d in world.documents.values())}
    info["peak_memory_kb_before_serving"] = record.peak_memory_kb()
    return app, world, info


def serve(args) -> None:
    import uvicorn

    app, world, info = build_app(args)
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    out = run / f"server_{args.port}.json"
    with open(os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(info, f, default=str)
    # a client keeps one connection per server for the whole run, idle while it builds a reference: kept open for an hour of idling
    config = uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning", lifespan="off", workers=1, access_log=False, timeout_keep_alive=KEEP_ALIVE)
    server = uvicorn.Server(config)
    orig = server.startup

    async def startup(sockets=None):
        await orig(sockets)
        (run / f"ready_{args.port}.json").write_text(json.dumps({"port": args.port, "pid": os.getpid(), "at": record.now()}))

    server.startup = startup
    server.run()


def add_arguments(s) -> None:
    s.add_argument("--role", choices=("normal", "reference"), default="normal")
    s.add_argument("--open", choices=("open_world", "load_world"), default="open_world",
                   help="how the normal server opens the collection: as a deployed server (open_world, the document test) or with no store (load_world, the history test at every length)")
    s.add_argument("--timers", choices=("on", "off"), default="on")
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--run-dir", required=True, help="where the tokens (mode 0600), visible sets, server record and ready file are written")
    s.add_argument("--askers", help="the pairs file: the visible sets of its askers are written for the client's checks")
    s.add_argument("--multiplier", type=int, default=1, help="history test: lengthen every history this many times before serving")
    s.add_argument("--method", choices=("walk", "append"), default="walk")
    s.add_argument("--subset", type=int)
    s.add_argument("--check-people", type=int)
    s.add_argument("--oracle-per-group", type=int, default=3)
    s.add_argument("--oracle-people", type=int, default=40)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--ref-map", help="reference: a JSON file {asker: the asker's permitted-only namespace}")
    s.add_argument("--ref-files", default="doccost_ref_files")
    s.add_argument("--prepared-max", type=int, help="prepared statements the driver keeps per database session, on every role (default: the driver's own)")
    s.add_argument("--workflow-dir", help="a folder of workflow files the oracle reads before workflows/ (the workflow test's generated file)")

