"""The client of the HTTP test: every timed request goes to the engine's web interface on a loopback socket, with the asker's own token.

Both sides of every comparison are HTTP requests to test servers started by `httpserve` (`http-run` starts them; `serve` starts one):

  on          the normal server, timers on: the client's time around the call, and the server's stages from `Server-Timing`
  off         the normal server, timers off: the same request with no timer, to show that the timers change no answer (the bodies are
              compared byte for byte) and what they cost (client time on - off of the same pass)
  reference   for the three searches, a server over the asker's permitted-only namespace (built per asker, directly in PostgreSQL, not
              timed): the same request, the same login, no visible list and no access decision. The namespace holds only what that
              asker may read. "access control adds" = the timed normal request (timers on) - the reference request of the same pass,
              client totals, split into checking (the visible-set stage) and enforcing (the rest).

Routes per channel: keyword POST /search/keyword, vector POST /search/semantic, hybrid POST /search/hybrid, list GET /documents, open
GET /documents/{id}, open_version GET /documents/{id}/versions/{n} (each also for a document or version the asker may not open), and
the agent's read tools (`docflow.agent_harness.tool_controller.tools`) bound to an HTTP gateway that calls those routes (no model; the
search tool with each kind, keyword, semantic and hybrid, a search by meaning with the pair's stored query vector).
One persistent HTTP/1.1 connection per server per client (http.client, keep-alive).

Per request the record holds: client total (e_request), server total (server_total), the server's stages, and the web interface and
transport (transport = client total - server total). Checks, every pass, failures listed and never dropped: on and off bodies equal;
the reference ranking equals the normal one (ids, versions, order, scores within 1e-9 relative); every search hit, every listed
document and every opened version is one of the asker's visible set (computed by direct engine calls in the server before serving);
an open or open-version the asker may not make is a 404 that cannot be told from one of a document that does not exist (status, body,
content type and length).

Several clients may run at once against one pair of servers: `--clients N --client-index i` gives client i the askers whose place in
the order of the pairs file is i modulo N, each client with its own connections and its own output."""
from __future__ import annotations

import http.client
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from . import hnsw, observe, pairs as pairs_mod, record, reference, run as run_mod, stages, stats, store
from .httpserve import MEMORY_ROUTE, PLANS_ROUTE
from .records import Records, load as load_records

HTTP_STAGES = {
    "keyword": ("a_visible", "b_store_list", "c_keyword", "rest", "server_total", "transport", "e_request"),
    "vector": ("a_visible", "b_store_list", "d_vector", "rest", "server_total", "transport", "e_request"),
    "hybrid": ("a_visible", "b_store_list", "c_keyword", "d_vector", "rest", "server_total", "transport", "e_request"),
    "list": ("a_visible", "per_document", "server_total", "transport", "e_request"),
    **{c: ("server_total", "transport", "e_request") for c in stages.OPENS},
    **{c: ("e_request",) for c in stages.TOOLS},
}
DESCRIPTION = ("Every timed request is an HTTP request to the engine's web interface on a test server (loopback socket, one server process, "
               "persistent connection per client), with the asker's own token: search (keyword, semantic, hybrid), list, open and open a named "
               "version (allowed and refused), and the agent's read tools bound to those routes (no model). Both sides of 'access control adds' "
               "are HTTP requests on test servers: the normal server on the real collection, and a reference server whose namespace contains "
               "only what that asker may read, searched with no visible list and no access decision. 'What access control adds' is only the "
               "paired difference, request by request, between the timed normal request and the reference request of the same pass (client "
               "totals), split into checking (the visible-set stage of that request) and enforcing (the difference less checking, per "
               "request). Enforcing contains: handing the visible list to the database (units of documents and the split by unit), the database "
               "applying the list in every ranking statement, the guidance and state looked up for each hit, the decision-log entry, and the "
               "timers themselves (microseconds). Stage times come from timers in the server (Server-Timing); 'transport' is client total minus server total. The "
               "visible-set stage runs in the engine's memory and does not read the database; ranking may read from disk where the "
               "database does not fit in memory (see 'memory'). Not timed: state-changing actions (a repetition would "
               "not be the same request) and any model call (none is made). Both sides are timed in their settled state: PostgreSQL plans a "
               "statement afresh on each of its first runs in a database session (the driver prepares it after five, and a prepared statement is "
               "planned afresh on its first five runs); the normal server's session serves every "
               "asker, while each asker on the reference server has a session of its own, so before the warm-up the reference server gets "
               "untimed keyword, semantic and hybrid searches for each of its pairs ('reference_settle' per channel, repeated while a "
               "round prepares a new statement or a statement it ran has run fewer than six times as a prepared statement; recorded per block). Statements the normal side plans afresh on every "
               "request stay so: that is part of what access control costs. normal_ranking_passK is the normal server's total less checking "
               "in timed pass K, reference_ranking_passK the reference server's total in pass K: a drift from pass to pass shows there. " + stats.DEFINITIONS)


class Conn:
    """One persistent HTTP/1.1 connection to a server."""

    timeout = 600.0  # seconds a request may take before it is given up (a listed failure; the run goes on)

    def __init__(self, port: int, timeout: float | None = None) -> None:
        self.port = port
        if timeout is not None:
            self.timeout = timeout
        self.c = http.client.HTTPConnection("127.0.0.1", port, timeout=self.timeout)

    def call(self, method: str, path: str, token: str, body=None):
        """The answer, timed by the client. A request that does not answer within the timeout, or whose connection breaks, gives status 0
        (and the connection is opened again for the next request)."""
        data = None if body is None else json.dumps(body).encode()
        headers = {"Authorization": f"Bearer {token}"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        t = time.perf_counter()
        try:
            self.c.request(method, path, body=data, headers=headers)
            r = self.c.getresponse()
            raw = r.read()
        except (OSError, http.client.HTTPException) as error:
            dt = time.perf_counter() - t
            self.c.close()
            self.c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
            return SimpleNamespace(status=0, headers={}, body=b"", seconds=dt, error=repr(error))
        dt = time.perf_counter() - t
        return SimpleNamespace(status=r.status, headers={k.lower(): v for k, v in r.getheaders()}, body=raw, seconds=dt)

    def close(self) -> None:
        self.c.close()


def server_timing(header: str | None) -> dict:
    out = {}
    for part in (header or "").split(","):
        name, _, dur = part.strip().partition(";dur=")
        if name and dur:
            out[name] = float(dur) / 1e3
    return out


class Gateway:
    """The Document service's read interface answered by the HTTP routes with the person's token: what the agent's tools are bound to."""

    def __init__(self, conn: Conn, tokens: dict) -> None:
        self.conn, self.tokens = conn, tokens
        self.seconds = 0.0

    def _call(self, user, method, path, body=None):
        r = self.conn.call(method, path, self.tokens[user], body)
        self.seconds += r.seconds
        return r

    def list_documents(self, user, workspace=None):
        r = self._call(user, "GET", "/documents")
        if r.status == 0:
            raise ValueError("no answer")
        return [SimpleNamespace(**d) for d in json.loads(r.body)["documents"]] if r.status == 200 else []

    def get_document(self, user, doc_id, version=None):
        from docflow.access_control.enforcement import NotFound

        r = self._call(user, "GET", f"/documents/{doc_id}" + ("" if version is None else f"/versions/{version}"))
        if r.status == 0:
            raise ValueError("no answer")
        if r.status != 200:
            raise NotFound(doc_id)
        d = json.loads(r.body)
        return {**d, "passages": [SimpleNamespace(seq=p["seq"], pages=tuple(p["pages"]), content=p["text"]) for p in d["passages"]]}

    def search(self, user, query, limit=5):
        return self._hits(self._call(user, "POST", "/search/keyword", {"query": query, "limit": limit}))

    def similar(self, user, vector, limit=5):
        return self._hits(self._call(user, "POST", "/search/semantic", {"vector": vector, "limit": limit}))

    def hybrid(self, user, query, vector, limit=5):
        return self._hits(self._call(user, "POST", "/search/hybrid", {"query": query, "vector": vector, "limit": limit}))

    @staticmethod
    def _hits(r):
        if r.status == 0:
            raise ValueError("no answer")
        return [SimpleNamespace(doc=h["id"], version=h["version"], state=h["state"], guidance=h["guidance"], score=h["score"],
                                passage=SimpleNamespace(seq=h["passage"]["seq"], pages=tuple(h["passage"]["pages"]), content=h["passage"]["text"]))
                for h in (json.loads(r.body)["hits"] if r.status == 200 else [])]


def request(conn: Conn, channel: str, token: str, req: dict, limit: int):
    if channel == "keyword":
        return conn.call("POST", "/search/keyword", token, {"query": req["query"], "limit": limit})
    if channel == "vector":
        return conn.call("POST", "/search/semantic", token, {"vector": req["vector"], "limit": limit})
    if channel == "hybrid":
        return conn.call("POST", "/search/hybrid", token, {"query": req["query"], "vector": req["vector"], "limit": limit})
    if channel == "list":
        return conn.call("GET", "/documents", token)
    doc, version = stages._opened(channel, req)
    return conn.call("GET", f"/documents/{doc}" + ("" if version is None else f"/versions/{version}"), token)


def tool_call(conn: Conn, tokens: dict, user: str, channel: str, req: dict, limit: int):
    from docflow.agent_harness import tool_controller

    gw = Gateway(conn, tokens)
    bound = tool_controller.tools(gw, user, embed=lambda _text: req["vector"])  # the pair's stored query vector, as the direct searches send
    t = time.perf_counter()
    try:
        out = _tool(tool_controller, bound, channel, req, limit)
    except (ValueError, KeyError, TypeError) as error:  # an answer the gateway could not read (a timed-out request has no body)
        out = {"error": "unreadable", "detail": repr(error)}
    return SimpleNamespace(status=200, body=json.dumps(out, sort_keys=True).encode(), headers={}, seconds=time.perf_counter() - t, value=out)


def _tool(tool_controller, bound, channel, req, limit):
    if channel == "tool_list":
        return tool_controller.call(bound, "list_documents", {})
    if channel in stages.TOOL_SEARCH_KINDS:
        return tool_controller.call(bound, "search", {"query": req["query"], "kind": stages.TOOL_SEARCH_KINDS[channel], "limit": limit})
    if True:
        doc, version = stages._opened(channel, req)
        out = tool_controller.call(bound, "get_document", {"doc_id": doc} if version is None else {"doc_id": doc, "version": version})
    return out


def hits_of(body: bytes) -> list[tuple]:
    return [(h["id"], h["version"], h["passage"]["seq"], float(h["score"])) for h in json.loads(body)["hits"]]


def stage_record(channel: str, on, timing: dict) -> dict:
    total = timing.get("total", 0.0)
    rec = {"e_request": on.seconds}
    if channel in stages.TOOLS:
        return rec
    rec.update(server_total=total, transport=on.seconds - total)
    if channel in stages.SEARCHES:
        kw, vec, a = timing.get("keyword_call", 0.0), timing.get("vector_call", 0.0), timing.get("a", 0.0)
        rec.update(a_visible=a, b_store_list=timing.get("b", 0.0), c_keyword=kw - timing.get("b_in_keyword", 0.0),
                   d_vector=vec - timing.get("b_in_vector", 0.0), rest=total - a - kw - vec)
    elif channel == "list":
        rec.update(a_visible=timing.get("a", 0.0), per_document=total - timing.get("a", 0.0))
    return rec


def check_visible(channel: str, resp, visible: dict, req: dict) -> str | None:
    """Why an answer holds something outside the asker's visible set, or None."""
    if channel in stages.TOOLS or resp.status != 200:
        return None
    body = json.loads(resp.body)
    if channel in stages.SEARCHES:
        bad = [(h["id"], h["version"]) for h in body["hits"] if visible["find"].get(h["id"]) != h["version"]]
        return f"hits outside the visible set: {bad[:3]}" if bad else None
    if channel == "list":
        got = {d["id"]: d["version"] for d in body["documents"]}
        return None if got == visible["open"] else f"the list is not the visible set ({len(got)} listed, {len(visible['open'])} visible)"
    if visible["open"].get(body["id"]) != body["version"]:
        return f"opened {body['id']} version {body['version']} outside the visible set"
    return None


def same_refusal(a, b) -> bool:
    keep = ("content-type", "content-length")
    return a.status == b.status == 404 and a.body == b.body and all(a.headers.get(k) == b.headers.get(k) for k in keep)


def start_server(args_list: list[str], run_dir: Path, port: int, log: Path, timeout: float = 3600):
    """Starts `serve` as its own process and waits for its ready file."""
    ready = run_dir / f"ready_{port}.json"
    ready.unlink(missing_ok=True)
    proc = subprocess.Popen([sys.executable, "-m", "evalkit.doccost", "serve", "--port", str(port), "--run-dir", str(run_dir), *args_list],
                            stdout=open(log, "a"), stderr=subprocess.STDOUT)
    t = time.time()
    while not ready.exists():
        if proc.poll() is not None:
            raise RuntimeError(f"the server on port {port} stopped before it was ready (see {log})")
        if time.time() - t > timeout:
            proc.kill()
            raise RuntimeError(f"the server on port {port} was not ready in {timeout} s")
        time.sleep(0.5)
    return proc, json.loads((run_dir / f"server_{port}.json").read_text())


def stop_server(proc) -> None:
    proc.terminate()
    try:
        proc.wait(30)
    except subprocess.TimeoutExpired:
        proc.kill()


EXPECTED = {**{c: 200 for c in (*stages.SEARCHES, "list", "open", "open_version")}, "open_refused": 404, "open_version_refused": 404}
ROTATIONS = (("on", "reference", "off"), ("reference", "off", "on"), ("off", "on", "reference"))


def status_of(channel: str, resp) -> int:
    """The status an answer stands for: the HTTP status, or for a tool the 404 its fixed error stands for (200 otherwise)."""
    if channel in stages.TOOLS:
        return 404 if resp.value == {"error": "not_found"} else (200 if "error" not in resp.value else 500)
    return resp.status


def expected_status(channel: str) -> int:
    return EXPECTED[stages.TOOLS.get(channel, channel)]


def order_of(ref_on: bool, with_off: bool, place: int, k: int) -> tuple:
    """The order of the requests of one pair and channel in pass k. With a reference and the untimed server: the three orders turn
    by (place among the pairs that have a reference + pass) mod 3, so over three passes every pair has each order once. With two
    requests: which goes first alternates by (place + pass)."""
    names = [n for n in ("on", "reference", "off") if (n != "reference" or ref_on) and (n != "off" or with_off)]
    if len(names) == 3:
        return ROTATIONS[(place + k) % 3]
    if len(names) == 2:
        return tuple(names) if (place + k) % 2 == 0 else tuple(reversed(names))
    return tuple(names)


KEYWORD_READERS = ("keyword", "hybrid", "tool_search", "tool_search_hybrid")  # the requests that read a question's keyword index rows
VECTOR_READERS = ("vector", "hybrid", "tool_search_semantic", "tool_search_hybrid")  # the requests that read the passages' vectors for a question
# the searches' order in pass k: over three passes each keyword reader is the first of them once; the vector readers are first
# 2 : 1 (vector in passes 0 and 2, hybrid in pass 1), as far as three passes allow
SEARCH_ORDERS = (("vector", "keyword", "hybrid", "tool_search"), ("hybrid", "tool_search", "keyword", "vector"), ("tool_search", "vector", "keyword", "hybrid"))
# the agent's searches by meaning come last in every pass, after all other channels of the pair, in turn first: the order of every
# other channel is the same as without them
LAST_ORDERS = (("tool_search_semantic", "tool_search_hybrid"), ("tool_search_hybrid", "tool_search_semantic"))


def order_channels(channels: list, k: int) -> list:
    """The order of a pair's channels in pass k: the searches first, in SEARCH_ORDERS[k mod 3]; then the other channels, forward in even
    passes and reversed in odd ones (so a tool and its direct call change which goes first); last the agent's searches by meaning, in
    LAST_ORDERS[k mod 2]."""
    searches = [c for c in SEARCH_ORDERS[k % 3] if c in channels]
    last = [c for c in LAST_ORDERS[k % 2] if c in channels]
    rest = [c for c in channels if c not in SEARCH_ORDERS[0] and c not in LAST_ORDERS[0]]
    return searches + (rest if k % 2 == 0 else list(reversed(rest))) + last


def data_read(channel: str) -> tuple:
    return tuple(kind for kind, readers in (("keyword rows", KEYWORD_READERS), ("vectors", VECTOR_READERS)) if channel in readers)


def table_blocks(conn, schemas) -> dict:
    """Blocks hit and read so far in the tables, indexes and TOAST of the schemas (pg_statio_all_tables: every session's)."""
    hit, read = conn.execute(
        "SELECT coalesce(sum(coalesce(heap_blks_hit, 0) + coalesce(idx_blks_hit, 0) + coalesce(toast_blks_hit, 0) + coalesce(tidx_blks_hit, 0)), 0), "
        "coalesce(sum(coalesce(heap_blks_read, 0) + coalesce(idx_blks_read, 0) + coalesce(toast_blks_read, 0) + coalesce(tidx_blks_read, 0)), 0) "
        "FROM pg_statio_all_tables WHERE schemaname = ANY(%s)", (list(schemas),)).fetchone()
    return {"hit": int(hit), "read": int(read)}


def blocks_delta(before: dict, after: dict) -> dict:
    hit, read = after["hit"] - before["hit"], after["read"] - before["read"]
    return {"hit": hit, "read": read, "hit_ratio": hit / (hit + read) if hit + read else None}


STATS_SETTLE = 11.0  # seconds: a session's table statistics reach the shared counters within 10 s of its last request


def server_memory(conn: Conn, token: str) -> dict | None:
    r = conn.call("GET", MEMORY_ROUTE, token)
    return json.loads(r.body) if r.status == 200 else None


# A statement is planned afresh on each of its first runs in a database session: the driver sends it unprepared five times and then
# prepares it, and PostgreSQL plans a prepared statement afresh on each of its first five runs; from the sixth it may keep one plan.
# Only prepared statements are listed by the server, so a statement counts as settled from its sixth run as a prepared statement.
SETTLED_RUNS = 6
SETTLE_ROUNDS = 5  # rounds of settling searches at most: at least two, until a round prepares no new statement and every statement it ran has run SETTLED_RUNS times


def server_plans(conn: Conn, token: str) -> dict:
    r = conn.call("GET", PLANS_ROUTE, token)
    return json.loads(r.body) if r.status == 200 else {}


def plans_state(plans: dict, only: set | None = None) -> dict:
    """How far the prepared statements of a server's sessions are from their settled state: the number of statements, the fewest runs
    of any, how many have run fewer than SETTLED_RUNS times, and how many are planned afresh on every run (no kept plan after their
    first five runs). `only`: (session, statement) keys to count, default all."""
    runs = {(sess, name): v for sess, st in plans.items() for name, v in st.items() if only is None or (sess, name) in only}
    total = {k: g + c for k, (g, c, _) in runs.items()}
    return {"statements": len(runs), "fewest_runs": min(total.values()) if total else None,
            "below_settled_runs": sum(t < SETTLED_RUNS for t in total.values()),
            "planned_afresh_every_run": sum(g == 0 and c >= SETTLED_RUNS for g, c, _ in runs.values())}


def ran_since(before: dict, after: dict) -> set:
    """The (session, statement) keys whose runs went up from `before` to `after`."""
    return {(sess, name) for sess, st in after.items() for name, v in st.items() if v[0] + v[1] > sum(before.get(sess, {}).get(name, [0, 0])[:2])}


def settle_server(ref_conn: Conn, tokens: dict, work: list[tuple[str, dict]], searches: int, limit: int) -> dict:
    """Untimed searches on a server before the warm-up (the reference server; with --normal-settle also the normal ones): for each
    (asker, request) of the block, `searches` keyword, semantic and hybrid searches per round, in rounds (at least two, at most SETTLE_ROUNDS) until a round prepares no new statement and every
    statement it ran in the asker's database session has run at least SETTLED_RUNS times as a prepared statement, so that the
    reference side, like the normal side, is timed in its settled state. Returns what was done and the state reached."""
    any_token = next(iter(tokens.values()))
    t = time.perf_counter()
    sent, bad, rounds = 0, [], 0
    before = server_plans(ref_conn, any_token)
    state, new = None, None
    while rounds < SETTLE_ROUNDS:
        rounds += 1
        for asker, req in work:
            for ch in ("keyword", "vector", "hybrid"):
                for _ in range(searches):
                    r = request(ref_conn, ch, tokens[asker], req, limit)
                    sent += 1
                    if r.status != 200:
                        bad.append({"asker": asker, "channel": ch, "status": r.status})
        after = server_plans(ref_conn, any_token)
        state = plans_state(after, ran_since(before, after))  # the statements this round ran
        new = sum(len(set(st) - set(before.get(sess, {}))) for sess, st in after.items())  # statements this round prepared
        before = after
        if rounds >= 2 and new == 0 and state["below_settled_runs"] == 0:
            break
    settled = bool(state) and rounds >= 2 and new == 0 and state["below_settled_runs"] == 0 and state["statements"] > 0
    return {"searches_per_channel_per_round": searches, "rounds": rounds, "requests": sent, "unexpected_status": bad[:10],
            "seconds": round(time.perf_counter() - t, 1), "settled": settled, "prepared_in_last_round": new, "plans": state}


def postgres_memory(conn) -> dict:
    """The resident memory of the database's server processes (each includes the shared buffers it has touched, so the sum counts
    those more than once), read from /proc on this machine."""
    pids = [r[0] for r in conn.execute("SELECT pid FROM pg_stat_activity WHERE pid IS NOT NULL").fetchall()]
    rss = 0
    for pid in pids:
        try:
            rss += next(int(line.split()[1]) for line in open(f"/proc/{pid}/status") if line.startswith("VmRSS:"))
        except (OSError, StopIteration):
            continue
    return {"processes": len(pids), "rss_kb_sum": rss, "note": "each process's RSS includes the shared buffers it touched"}


def asker_blocks(askers: list, ref_askers: set, est: dict, budget: float, max_askers: int = 15) -> list[list]:
    """The askers in blocks, in their order: those with a reference grouped while their references' estimated bytes stay within the
    budget and the block has at most `max_askers` of them (the reference server holds one database session per asker); at least one
    asker per block; the askers without one in a block of their own."""
    blocks, cur, used = [], [], 0.0
    for x in askers:
        if x not in ref_askers:
            continue
        if cur and (used + est[x] > budget or len(cur) >= max_askers):
            blocks.append(cur)
            cur, used = [], 0.0
        cur.append(x)
        used += est[x]
    if cur:
        blocks.append(cur)
    rest = [x for x in askers if x not in ref_askers]
    return blocks + ([rest] if rest else [])


def build_references(dsn: str, namespace: str, wanted: list[tuple[str, dict]], root, workers: int = 4) -> list[dict]:
    """The permitted-only references of `wanted` [(namespace to make, visible set)], built in up to `workers` database sessions at once
    (each its own connection; nothing is timed while they are built). Returns each one's record, in the order asked."""
    from concurrent.futures import ThreadPoolExecutor

    def one(item):
        ref_ns, vis = item
        c = store.connect(dsn)
        try:
            return reference.build(c, dsn, namespace, ref_ns, vis, root)
        finally:
            c.close()

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        built = list(pool.map(one, wanted))
    # Each build vacuums its own tables, but while another build of the block is still copying, that session's snapshot keeps the
    # pages from being marked all-visible. With every build session closed, each reference is vacuumed again and its visibility recorded.
    c = store.connect(dsn)
    try:
        for (ref_ns, _), rec in zip(wanted, built):
            schemas = store.namespace_schemas(c, ref_ns)
            rec["vacuum_after_block_seconds"] = store.analyze(c, schemas)
            rec["visibility"] = store.visibility(c, schemas)
    finally:
        c.close()
    return built


class Heartbeat:
    """A line on standard error at least every `every` seconds while the run goes:
        HEARTBEAT <UTC time> block=<b> pass=<k> pair=<i> requests=<n>"""

    def __init__(self, every: float = 60.0) -> None:
        import threading

        self.state = {"block": None, "pass": None, "pair": None, "requests": 0}
        self.every, self.stop = every, threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self.stop.wait(self.every):
            self.beat()

    def beat(self) -> None:
        st = self.state
        print(f"HEARTBEAT {record.now()} block={st['block']} pass={st['pass']} pair={st['pair']} requests={st['requests']}", file=sys.stderr, flush=True)

    def __enter__(self):
        self.beat()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.beat()


MARGIN_BYTES = 15 * 1024 ** 3  # free disk kept beyond a block's estimated references before the block starts


def data_directory_free(conn) -> int:
    import shutil

    d = conn.execute("SHOW data_directory").fetchone()[0]
    return shutil.disk_usage(d).free


def client(a, on_info: dict, off_info: dict, run_dir: Path, records=None, done_blocks=frozenset(), attempt: str | None = None) -> dict:
    """The timed pairs of this client, in blocks of askers whose permitted-only references fit a memory budget (`--ref-budget-gb`,
    default a quarter of RAM, from each reference's estimated size: the namespace's bytes in proportion to the passages it holds).
    For each block:

      1. its askers' references are built (not timed; in up to `--ref-workers` database sessions at once), a CHECKPOINT is made, and one
         reference server is started for them;
      2. `warmup` warm-up passes over every pair and channel of the block, discarded;
      3. `repetitions` timed passes, each over every pair of the block once, in the fixed order; for each pair and channel the
         normal request, the reference request and (with `--off-side yes`) the request to the server without timers, in an order
         that turns from pass to pass (`order_of`); a tool channel and its direct call are sent in the opposite order every other
         pass (the pair's channels are taken in reverse order in odd passes);
      4. the reference server is stopped and the references dropped.

    The blocks hit and read in the normal tables and in the reference tables over the timed passes, the references' bytes against
    RAM and shared buffers, and the memory of the servers and of PostgreSQL before and after, are recorded per block. Every answer's
    status is checked against the expected one; any other is a failure and that request is left out of the summaries."""
    chosen, block = run_mod.block(a.pairs, a.start, a.end)
    if a.slice:  # entries k, k+n, k+2n, ... of [start:end): every slice keeps the list's turn over workflows and asker thirds
        k, n = slice_of(a.slice)
        chosen = chosen[k::n]
        block["slice"] = a.slice
    askers_all = list(dict.fromkeys(p["asker"] for p in chosen))
    mine = {x for i, x in enumerate(askers_all) if i % a.clients == a.client_index}
    chosen = [p for p in chosen if p["asker"] in mine]
    qs = pairs_mod.question_set()
    vecs = pairs_mod.vectors([p["question"] for p in chosen])
    visible = on_info.get("visible", {})
    on, off = Conn(a.port, a.request_timeout), Conn(a.port + 1, a.request_timeout)
    with_off = a.off_side == "yes"
    attempt = attempt or record.now()
    beat = Heartbeat(a.heartbeat_seconds)
    channels = tuple(a.channels.split(","))
    answer_check = getattr(a, "answer_check", None)  # a test's own check of each answer: (asker, channel, response) -> why it is wrong, or None
    failures, refs, skipped, block_records = [], [], [], []
    conn = store.connect(a.dsn)
    count_passages = pairs_mod.passages_counter(conn, a.namespace)
    asker_passages: dict = {}
    todo = []
    for p in chosen:
        if p["asker"] not in visible:
            skipped.append(dict(p, reason="the asker is not a person of this collection"))
        elif p["question"] not in vecs:
            skipped.append(dict(p, reason="no stored vector"))
        else:
            todo.append(p)
    askers = list(dict.fromkeys(p["asker"] for p in todo))
    with_ref = a.reference == "http" and any(c in stages.SEARCHES for c in channels)
    ref_askers = set(askers[: a.reference_askers] if a.reference_askers is not None else askers) if with_ref else set()
    rows, reqs = [], []
    for p in todo:
        asker, vis = p["asker"], visible[p["asker"]]
        req = {"query": qs[p["question"]]["text"], "vector": vecs[p["question"]], "open_doc": p.get("open_doc"), "hidden_doc": p.get("hidden_doc"),
               **named_versions(p, vis, on_info)}
        if asker not in asker_passages:
            asker_passages[asker] = count_passages(vis["find"])
        row = {**p, "visible_documents_here": len(vis["find"]), "visible_passages_here": asker_passages[asker],
               "named_versions": {k: req[k] for k in ("open_version", "refused_version_doc", "refused_version")}, "channels": {},
               "has_reference": asker in ref_askers,
               **({"target_find_version": vis["find"].get(p.get("target"))} if a.keep_rows else {})}
        if req["hidden_doc"]:  # a refused open against an open of a document that does not exist (outside the timing)
            hid = on.call("GET", f"/documents/{req['hidden_doc']}", on_info["tokens"][asker])
            missing = on.call("GET", "/documents/doccost-no-such-document", on_info["tokens"][asker])
            row["refusal_indistinguishable"] = same_refusal(hid, missing)
            if not row["refusal_indistinguishable"]:
                failures.append({"asker": asker, "what": "a refused open can be told from an open of a missing document",
                                 "refused": [hid.status, hid.body.decode()[:80]], "missing": [missing.status, missing.body.decode()[:80]]})
        if a.record_vector_plans:  # untimed: whether the engine's vector statements of this pair scan the HNSW index
            row["vector_plans"] = hnsw.vector_plans(a.dsn, a.namespace, a.files, vis["find"], vecs[p["question"]])
        row["channels_timed"] = [c for c in channels if stages.available(c, req)]
        row["not_available"] = [c for c in channels if c not in row["channels_timed"]]
        if records is not None:
            records.write("row", index=len(rows), row={k: v for k, v in row.items() if k != "channels"})
        rows.append(row)
        reqs.append(req)
    ram = (record.machine().get("ram_gb") or 0) * 1024 ** 3
    budget = (a.ref_budget_gb * 1024 ** 3) if a.ref_budget_gb else ram / 4
    ns_bytes = store.size_bytes(conn, store.namespace_schemas(conn, a.namespace))
    total_passages = store.counts(conn, a.namespace)["chunks"] or 1
    est = {x: ns_bytes * asker_passages[x] / total_passages for x in askers}
    if a.reference_namespace:  # every reference asker searches one existing namespace: nothing is built, so nothing needs room
        est = {x: 0.0 for x in askers}
    blocks = asker_blocks(askers, ref_askers, est, budget, a.ref_block_askers)
    shared = conn.execute("SELECT setting::bigint * 8192 FROM pg_settings WHERE name = 'shared_buffers'").fetchone()[0]
    # the schemas the normal searches read: the namespace's own and its unit schemas (a namespace may share another's, as ppl<f> reads union's)
    normal_schemas = list(dict.fromkeys(store.namespace_schemas(conn, a.namespace) + list(store.unit_schemas(conn, a.namespace).values())))
    any_token = on_info["tokens"][askers[0]] if askers else None

    def send(name, ch, row, req, ref_conn, ref_info):
        asker = row["asker"]
        if ch in stages.TOOLS:
            return tool_call(on if name == "on" else off, (on_info if name == "on" else off_info)["tokens"], asker, ch, req, a.limit)
        target, info = {"on": (on, on_info), "off": (off, off_info), "reference": (ref_conn, ref_info)}[name]
        return request(target, ch, info["tokens"][asker], req, a.limit)

    place_of = {}
    for i, row in enumerate(rows):
        if row["has_reference"]:
            place_of[i] = len(place_of)
    def fail(d, bi):
        d = {**d, "block": bi, "attempt": attempt}
        failures.append(d)
        if records is not None:
            records.write("failure", **d)

    beat.__enter__()
    try:
        for bi, block_askers in enumerate(blocks):
            idx = [i for i, row in enumerate(rows) if row["asker"] in block_askers]
            if bi in done_blocks:
                continue
            beat.state.update(block=bi, **{"pass": None, "pair": None})
            brec = {"block": bi, "attempt": attempt, "machine": a.machine, "askers": block_askers, "pairs": len(idx), "budget_bytes": budget, "ram_bytes": ram, "shared_buffers_bytes": shared}
            if records is not None:
                records.write("block_start", block=bi, attempt=attempt)
            ref_map, ref_proc, ref_conn, ref_info, made = {}, None, None, None, []
            try:
                block_ref = [x for x in block_askers if x in ref_askers]
                need = sum(est[x] for x in block_ref)
                brec["free_disk_bytes_at_start"] = data_directory_free(conn)
                brec["memory_at_start"] = {"on": server_memory(on, any_token), "postgres": postgres_memory(conn)}
                if block_ref and brec["free_disk_bytes_at_start"] < need + MARGIN_BYTES:
                    raise RuntimeError(f"block {bi}: {brec['free_disk_bytes_at_start'] / 1e9:.1f} GB free, its references need about {need / 1e9:.1f} GB "
                                       f"and {MARGIN_BYTES / 1e9:.0f} GB are kept free: the block is not started")
                if block_ref and a.reference_namespace:  # an existing namespace, searched whole by every reference asker; never built, never dropped
                    ref_map.update({x: a.reference_namespace for x in block_ref})
                    brec["reference_namespace"] = a.reference_namespace
                    seen = store.visibility(conn, store.namespace_schemas(conn, a.reference_namespace))
                    brec["reference_visibility"] = {k: v for k, v in seen.items() if k != "per_table"}
                    if not seen["all_visible"] and a.collection_visibility == "require":
                        raise RuntimeError(f"block {bi}: the reference namespace {a.reference_namespace} is not all-visible, nothing is timed: {seen['not_all_visible']}")
                elif block_ref:
                    t = time.perf_counter()
                    names = {x: f"{a.ref_prefix}{a.client_index}b{bi}x{askers.index(x)}" for x in block_ref}
                    ref_map.update(names)
                    made = list(names.values())  # dropped at the end of the block whatever happens
                    for x, built in zip(block_ref, build_references(a.dsn, a.namespace, [(names[x], visible[x]["find"]) for x in block_ref], a.ref_root, a.ref_workers)):
                        built.update(asker=x, block=bi, estimated_bytes=est[x])
                        refs.append(built)
                        if not built["complete"]:
                            fail({"asker": x, "what": "the reference does not hold every permitted passage", "detail": built["permitted"]}, bi)
                    brec["build_seconds"] = round(time.perf_counter() - t, 1)
                    brec["build_sessions"] = min(a.ref_workers, len(block_ref))
                    short = {r["asker"]: r["visibility"]["not_all_visible"] for r in refs if r["block"] == bi and not r["visibility"]["all_visible"]}
                    brec["references_all_visible"] = not short
                    if short and getattr(a, "reference_visibility", "require") == "require":
                        raise RuntimeError(f"block {bi}: references not all-visible after the block's vacuum, nothing is timed: {short}")
                    t = time.perf_counter()
                    conn.execute("CHECKPOINT")
                    brec["checkpoint_seconds"] = round(time.perf_counter() - t, 1)
                    brec["reference_bytes"] = sum(r["bytes"] for r in refs if r["block"] == bi)
                    brec["references_fit_in_memory"] = "yes" if brec["reference_bytes"] + ns_bytes < ram else "no"
                    brec["database_bytes_with_references"] = int(conn.execute("SELECT pg_database_size(current_database())").fetchone()[0])
                if block_ref:
                    map_file = run_dir / f"ref_map_{a.client_index}_{bi}.json"
                    map_file.write_text(json.dumps(ref_map))
                    ref_port = a.port + 2 + a.client_index
                    ref_proc, ref_info = start_server(["--role", "reference", "--ref-map", str(map_file), "--ref-files", a.reference_files or a.ref_root,
                                                       *(["--prepared-max", str(a.prepared_max)] if a.prepared_max else []),
                                                       "--dsn", a.dsn, "--namespace", a.namespace, "--files", a.files], run_dir, ref_port, run_dir / f"server_{ref_port}.log")
                    ref_conn = Conn(ref_port)
                ref_schemas = [sch for ns in ref_map.values() for sch in store.namespace_schemas(conn, ns)]
                # autovacuum guard: vacuum and analyse counts of the collection, its unit tables and this block's references, read right
                # before settling and right after the last timed pass; a change means something vacuumed or analysed a table during the run
                guard_schemas = store.all_schemas(conn)  # every namespace of the database, kept earlier ones too; a stop only for the searched tables
                searched = set(normal_schemas + ref_schemas)
                guard_before = store.vacuum_counts(conn, guard_schemas)
                if ref_conn is not None and a.reference_settle:
                    beat.state.update(**{"pass": "settle"})
                    work = [(rows[i]["asker"], reqs[i]) for i in idx if rows[i]["asker"] in ref_map]
                    brec["reference_settle"] = settle_server(ref_conn, ref_info["tokens"], work, a.reference_settle, a.limit)
                    if not brec["reference_settle"]["settled"]:
                        fail({"what": "the reference server's statements were not past their first plans before the warm-up",
                              "detail": brec["reference_settle"]}, bi)
                elif ref_conn is not None:
                    brec["reference_settle"] = {"searches_per_channel_per_round": 0, "settled": None}
                else:
                    brec["reference_settle"] = {"searches_per_channel_per_round": 0, "settled": None, "note": "no reference side in this run (by the test's design or --reference none)"}
                if a.normal_settle:  # the normal server (and the one without timers) brought to the same settled state
                    beat.state.update(**{"pass": "settle normal"})
                    work = [(rows[i]["asker"], reqs[i]) for i in idx]
                    for side, c, info in (("normal", on, on_info), *((("off", off, off_info),) if with_off else ())):
                        brec[f"{side}_settle"] = settle_server(c, info["tokens"], work, a.normal_settle, a.limit)
                        if not brec[f"{side}_settle"]["settled"]:
                            fail({"what": f"the {side} server's statements were not past their first plans before the warm-up",
                                  "detail": brec[f"{side}_settle"]}, bi)
                else:
                    brec["normal_settle"] = {"searches_per_channel_per_round": 0, "settled": None, "note": "the normal side was not settled (--normal-settle 0)"}
                if a.idle_load:  # an idle machine before every timed block: the 1-minute load average under --idle-load
                    beat.state.update(**{"pass": "idle wait"})
                    brec["idle_start"] = record.wait_idle(a.idle_load, a.idle_wait_max)
                beat.state.update(**{"pass": "warmup"})
                plans0 = {"normal": server_plans(on, any_token), "reference": server_plans(ref_conn, ref_info["tokens"][block_ref[0]]) if ref_conn else None}
                for _ in range(a.warmup):
                    for i in idx:
                        row, req = rows[i], reqs[i]
                        for ch in row["channels_timed"]:
                            ref_on = ref_conn is not None and ch in stages.SEARCHES and row["asker"] in ref_map
                            for name in order_of(ref_on, with_off, place_of.get(i, i), 0):
                                send(name, ch, row, req, ref_conn, ref_info)
                brec["memory_before"] = {"on": server_memory(on, any_token), "off": server_memory(off, any_token) if with_off else None,
                                         "reference": server_memory(ref_conn, ref_info["tokens"][block_ref[0]]) if ref_conn else None, "postgres": postgres_memory(conn)}
                # the statements the warm-up ran, on each side, and how far they are from their settled state before the timed passes
                plans1 = {"normal": server_plans(on, any_token), "reference": server_plans(ref_conn, ref_info["tokens"][block_ref[0]]) if ref_conn else None}
                brec["plans_before_timed"] = {k: None if plans1[k] is None else plans_state(plans1[k], ran_since(plans0[k], plans1[k])) for k in plans1}
                time.sleep(STATS_SETTLE)
                b_normal, b_ref = table_blocks(conn, normal_schemas), table_blocks(conn, ref_schemas)
                t = time.perf_counter()
                for k in range(a.repetitions):
                    touched, touched_ref = set(), set()  # (question, data) the normal side has read in this pass; (asker, question, data) the reference side
                    for i in idx:
                        row, req = rows[i], reqs[i]
                        asker = row["asker"]
                        beat.state.update(**{"pass": k, "pair": i})
                        chans = order_channels(row["channels_timed"], k)
                        for pos, ch in enumerate(chans):
                            ref_on = ref_conn is not None and ch in stages.SEARCHES and asker in ref_map
                            order = order_of(ref_on, with_off, place_of.get(i, i), k)
                            got = {name: send(name, ch, row, req, ref_conn, ref_info) for name in order}
                            beat.state["requests"] += len(got)
                            rec = {**stage_record(ch, got["on"], server_timing(got["on"].headers.get("server-timing"))), "pass": k, "order": ">".join(order),
                                   "channel_position": pos, "block": bi, "attempt": attempt, "machine": a.machine}
                            kinds = data_read(ch)
                            if kinds:  # the first request of this pass to read this question's data, or a later one
                                first = [d for d in kinds if (row["question"], d) not in touched]
                                rec["first_reader"] = bool(first)
                                rec["first_reader_of"] = first
                                touched.update((row["question"], d) for d in kinds)
                                if ref_on:
                                    rfirst = [d for d in kinds if (asker, row["question"], d) not in touched_ref]
                                    rec["reference_first_reader"] = bool(rfirst)
                                    touched_ref.update((asker, row["question"], d) for d in kinds)
                            if with_off:
                                rec["plain_request"] = got["off"].seconds
                            want = expected_status(ch)
                            bad = {name: status_of(ch, r) for name, r in got.items() if status_of(ch, r) != (200 if name == "reference" else want)}
                            rec["status_ok"] = not bad
                            if bad:
                                doc = stages._opened(stages.TOOLS.get(ch, ch), req)[0] if stages.TOOLS.get(ch, ch) in stages.OPENS else None
                                fail({"asker": asker, "question": row["question"], "channel": ch, "pass": k, "what": "an unexpected status",
                                                 "statuses": bad, "expected": want, "document": doc,
                                                 **({"cause": "the document's id holds '/', which the route /documents/{doc_id} does not match"} if doc and "/" in doc else {}, bi)})
                            if with_off:
                                same = (status_of(ch, got["on"]), got["on"].body) == (status_of(ch, got["off"]), got["off"].body)
                                rec["staged_equals_plain"] = same
                                if not same:
                                    fail({"asker": asker, "question": row["question"], "channel": ch, "pass": k, "what": "timers on and off answered differently"}, bi)
                            why = check_visible(ch, got["on"], visible[asker], req)
                            if why:
                                fail({"asker": asker, "question": row["question"], "channel": ch, "pass": k, "what": why}, bi)
                            why = answer_check(asker, ch, got["on"]) if answer_check is not None else None
                            if why:
                                fail({"asker": asker, "question": row["question"], "channel": ch, "pass": k, "what": why}, bi)
                            if a.keep_rows and ch in stages.SEARCHES:  # the ranked rows returned: (document, version, passage, score), in rank order
                                rec["rows"] = hits_of(got["on"].body) if got["on"].status == 200 else None
                                if ref_on:
                                    rec["reference_rows"] = hits_of(got["reference"].body) if got["reference"].status == 200 else None
                            if ref_on and a.reference_namespace:  # a whole namespace, not the asker's permitted-only copy: its answers are not expected to equal the normal ones
                                ref = got["reference"]
                                rt = server_timing(ref.headers.get("server-timing"))
                                rec.update(reference_request=ref.seconds, reference_server=rt.get("total", 0.0), reference_namespace=a.reference_namespace)
                            elif ref_on:
                                ref = got["reference"]
                                cmp = stages.compare_scores(hits_of(got["on"].body), hits_of(ref.body)) if ref.status == 200 and got["on"].status == 200 else {"equal": False, "ids_equal": False, "max_score_difference": None}
                                rt = server_timing(ref.headers.get("server-timing"))
                                rec.update(reference_request=ref.seconds, reference_server=rt.get("total", 0.0), reference_equals_normal=cmp["equal"],
                                           reference_same_order=cmp["ids_equal"], max_score_difference=cmp["max_score_difference"])
                                if not cmp["equal"]:
                                    fail({"asker": asker, "question": row["question"], "channel": ch, "pass": k, "what": "the reference ranking differs from the normal request", **cmp}, bi)
                            row["channels"].setdefault(ch, []).append(rec)
                            if records is not None:
                                records.write("rep", index=i, channel=ch, rec=rec)
                    if records is not None:
                        records.sync()
                brec["timed_seconds"] = round(time.perf_counter() - t, 1)
                changed = store.vacuum_changes(guard_before, store.vacuum_counts(conn, guard_schemas))
                brec["autovacuum_guard"] = {"tables": len(guard_before), "changed": changed, "read": "before settling and after the last timed pass"}
                running = store.vacuums_running(conn)
                brec["autovacuum_guard"]["vacuums_running_at_end"] = running
                hit = [c["table"] for c in changed if c["table"].split(".")[0] in searched and c["table"].split(".")[1] in store.SEARCHED_TABLES]
                hit += [r["table"] for r in running if r["table"] and r["table"].split(".")[0] in searched and r["table"].split(".")[1] in store.SEARCHED_TABLES]
                if hit:
                    fail({"what": "autovacuum or analyse acted on a searched table during the timed block", "tables": sorted(set(hit))}, bi)
                plans2 = {"normal": server_plans(on, any_token), "reference": server_plans(ref_conn, ref_info["tokens"][block_ref[0]]) if ref_conn else None}
                brec["plans_after_timed"] = {k: None if plans2[k] is None else plans_state(plans2[k], ran_since(plans1[k], plans2[k])) for k in plans2}
                brec["complete"] = True
                time.sleep(STATS_SETTLE)
                brec["blocks_normal_tables"] = blocks_delta(b_normal, table_blocks(conn, normal_schemas))
                brec["blocks_reference_tables"] = blocks_delta(b_ref, table_blocks(conn, ref_schemas)) if ref_schemas else None
                # a warm cache in the timed passes: the searched tables (normal and reference) read at most --max-timed-reads blocks from disk
                if a.max_timed_reads is not None:
                    got = {k: (brec[k] or {}).get("read", 0) for k in ("blocks_normal_tables", "blocks_reference_tables")}
                    brec["timed_reads_rule"] = {"max": a.max_timed_reads, "read": got, "kept": all(v <= a.max_timed_reads for v in got.values())}
                    if not brec["timed_reads_rule"]["kept"]:
                        fail({"what": f"the timed passes read {got} blocks from disk (more than {a.max_timed_reads}): the cache was not warm"}, bi)
                brec["memory_after"] = {"on": server_memory(on, any_token), "off": server_memory(off, any_token) if with_off else None,
                                        "reference": server_memory(ref_conn, ref_info["tokens"][block_ref[0]]) if ref_conn else None, "postgres": postgres_memory(conn)}
            finally:
                if ref_proc is not None:
                    ref_conn.close()
                    stop_server(ref_proc)
                for ns in made:
                    reference.drop(conn, ns)
                brec["references"] = [r for r in refs if r.get("block") == bi]
                block_records.append(brec)
                if records is not None:
                    records.write("block", **brec)
                    records.sync()
    finally:
        beat.__exit__()
        on.close()
        off.close()
    plans = {}
    if rows:  # the ranking statements' plans, once per size, for the asker who may find the fewest documents and the one who may find the most
        few = min(rows, key=lambda r: r["visible_documents_here"])
        many = max(rows, key=lambda r: r["visible_documents_here"])
        for label, r in (("fewest", few), ("most", many)):
            plans[label] = {"asker": r["asker"], "visible_documents": r["visible_documents_here"], "question": r["question"],
                            "statements": observe.plans(a.dsn, a.namespace, a.files, visible[r["asker"]]["find"], qs[r["question"]]["text"], vecs[r["question"]])}
    return {"block": block, "plans": plans, "per_pair": rows, "references": refs, "blocks": block_records, "failures": failures, "skipped": skipped, "channels": channels}


def size_checks(res: dict, on_info: dict, a) -> dict:
    """Checks that nothing breaks at size, as counts checked / failed: each asker's visible documents and passages against the base
    run's times the copy factor (`--base-run`, `--factor`); every list answer is the visible set exactly and every search hit within it
    (counted from the per-request checks); the reference equal to the normal response; the oracle's decisions on original documents."""
    out = {}
    rows = res["per_pair"]
    reps = [(row, ch, r) for row in rows for ch, rs in row["channels"].items() for r in rs]
    bad_visible = [f for f in res["failures"] if "visible set" in f.get("what", "") or "the list is not" in f.get("what", "")]
    out["answers_within_visible_set"] = {"checked": sum(1 for _, ch, _ in reps if ch in (*stages.SEARCHES, "list", "open", "open_version")),
                                         "failed": len(bad_visible), "ok": not bad_visible}
    ref = [r for _, ch, r in reps if "reference_equals_normal" in r]
    if ref:
        out["reference_equals_normal"] = {"checked": len(ref), "failed": sum(not r["reference_equals_normal"] for r in ref),
                                          "same_order": sum(bool(r.get("reference_same_order")) for r in ref), "ok": all(r["reference_equals_normal"] for r in ref)}
    elif getattr(a, "reference", None) == "none":
        out["reference_equals_normal"] = {"not_run": "reference: not run in this test, by design"}
    elif getattr(a, "reference_namespace", None):
        out["reference_equals_normal"] = {"not_run": f"reference: the whole namespace {a.reference_namespace}, not compared with the normal answers"}
    else:
        out["reference_equals_normal"] = {"not_run": "reference: not run in this run (no asker with a reference, or no search channel)"}
    if a.base_run:
        base = {row["asker"]: (row["visible_documents_here"], row["visible_passages_here"]) for row in json.loads(Path(a.base_run).read_text())["per_pair"]}
        checked, bad = 0, []
        for row in rows:
            if row["asker"] in base:
                checked += 1
                want = (base[row["asker"]][0] * a.factor, base[row["asker"]][1] * a.factor)
                got = (row["visible_documents_here"], row["visible_passages_here"])
                if got != want:
                    bad.append({"asker": row["asker"], "visible": got, "expected": want})
        out["counts_against_base"] = {"base_run": a.base_run, "factor": a.factor, "checked": checked, "failed": len(bad), "first": bad[:10], "ok": not bad}
    if "oracle_originals" in on_info:
        o = on_info["oracle_originals"]
        out["oracle_on_originals"] = {"checked": o["decisions_compared"], "failed": o["mismatches"], "documents": o["documents"], "people": o["people"],
                                      "first": o["first_mismatches"], "ok": o["ok"]}
    out["note"] = "checks that nothing breaks at size, not new correctness evidence"
    return out


def named_versions(p: dict, vis: dict, info: dict) -> dict:
    """The version the asker opens of the open document, and a (document, version) the asker may not open by name: another version of
    the open document where it has one (below the opened one first), else the asker's hidden document at version 1."""
    mine = vis["open"].get(p["open_doc"])
    if mine is None:
        return {"open_version": None, "refused_version_doc": p.get("hidden_doc"), "refused_version": 1 if p.get("hidden_doc") else None}
    if mine > 1:
        return {"open_version": mine, "refused_version_doc": p["open_doc"], "refused_version": mine - 1}
    newest = (info.get("newest") or {}).get(p["open_doc"])
    if newest and newest > mine:
        return {"open_version": mine, "refused_version_doc": p["open_doc"], "refused_version": mine + 1}
    return {"open_version": mine, "refused_version_doc": p.get("hidden_doc"), "refused_version": 1 if p.get("hidden_doc") else None}


def slice_of(text: str) -> tuple[int, int]:
    """'k/n' -> (k, n), 0 <= k < n."""
    k, n = (int(x) for x in text.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"slice {text}: k must be in 0..n-1")
    return k, n


def merge_saved(saved: list[dict]) -> dict:
    """Several machines' records of one size (`records.load` of each) as one run: the same settings apart from the slice and the
    machine, and slices that together hold every entry once. Row, block and failure records keep their machine."""
    if len(saved) == 1:
        return saved[0]
    def same(h):
        st = {k: v for k, v in (h.get("settings") or {}).items() if k not in ("slice", "machine")}
        return st, h.get("size"), (h.get("collection") or {}).get("documents")
    first = saved[0]["header"]
    for s in saved[1:]:
        if same(s["header"]) != same(first):
            raise ValueError("the records are not of the same size and settings")
    slices = [s["header"]["settings"].get("slice") for s in saved]
    if None in slices or len({slice_of(x)[1] for x in slices}) != 1 or sorted(slice_of(x)[0] for x in slices) != list(range(slice_of(slices[0])[1])):
        raise ValueError(f"the slices {slices} are not k/n for k = 0..n-1, each once")
    keys = [(r["question"], r["asker"]) for s in saved for r in s["rows"]]
    if len(keys) != len(set(keys)):
        raise ValueError("a pair appears in more than one slice")
    machines = [s["header"]["settings"].get("machine") for s in saved]
    header = {**first, "settings": {**first["settings"], "slice": None, "slices": slices, "machine": None, "machines": machines}}
    tails = [s["tail"] for s in saved]
    tail = None
    if all(t is not None for t in tails):
        tail = {**tails[0], "failures": [f for t in tails for f in t.get("failures", [])], "skipped": [x for t in tails for x in t.get("skipped", [])],
                "timed_seconds": sum(t.get("timed_seconds") or 0 for t in tails)}
    out = {"header": header, "tail": tail, "rows": [], "blocks": [], "failures": [], "resumes": []}
    for s, m in zip(saved, machines):
        out["rows"] += [{**r, "machine": m} for r in s["rows"]]
        out["blocks"] += [{**b, "machine": m} for b in s["blocks"]]
        out["failures"] += [{**f, "machine": m} for f in s["failures"]]
        out["resumes"] += s["resumes"]
    return out


def http_run(a) -> dict:
    """Starts the normal servers (timers on and off), runs this process as the client, stops the servers, and writes the result."""
    run_dir = Path(a.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    study = "history cost" if a.multiplier > 1 or a.test == "histories" else {"people": "people cost", "workflows": "workflow cost"}.get(a.test, "document cost")
    if a.reference is None:  # the history test compares lengths of the same collection: it has no reference, by design
        a.reference = "none" if study == "history cost" else "http"
    out = run_mod.header(study, a.size, a.pairs, {"interface": "http", "repetitions": a.repetitions, "warmup": a.warmup, "reference_settle": a.reference_settle if a.reference != "none" else None, "normal_settle": a.normal_settle, "prepared_max": a.prepared_max, "run_note": a.run_note, "max_timed_reads": a.max_timed_reads,
                                               "keep_rows": a.keep_rows, "reference_namespace": a.reference_namespace, "limit": a.limit, "channels": a.channels.split(","),
                                               "reference": a.reference, "reference_askers": a.reference_askers, "clients": a.clients, "client_index": a.client_index,
                                               "multiplier": a.multiplier, "subset": a.subset, "method": a.method, "connection": "one persistent HTTP/1.1 connection per server",
                                               "slice": a.slice, "machine": a.machine, "collection_visibility": a.collection_visibility, "reference_visibility": getattr(a, "reference_visibility", "require"), "record_vector_plans": a.record_vector_plans})
    out["description"] = DESCRIPTION
    vconn = store.connect(a.dsn)
    try:  # the collection as the run takes it: every table of its unit schemas (what the timed statements read) all-visible
        seen = store.visibility(vconn, store.namespace_schemas(vconn, a.namespace))
        # the unit schemas from the namespace's own units table: a namespace may share another's (the people test's ppl<f> reads union's)
        unit_list = list(dict.fromkeys(store.unit_schemas(vconn, a.namespace).values()))
        units = store.visibility(vconn, unit_list)
        seen = store.visibility(vconn, list(dict.fromkeys(store.namespace_schemas(vconn, a.namespace) + unit_list)))
    finally:
        vconn.close()
    # the namespace's own small tables (people, workspaces, ...) are written when a server opens the world and are read only then
    out["collection_visibility"] = {**seen, "unit_schemas": {k: v for k, v in units.items() if k != "per_table"}}
    vconn = store.connect(a.dsn)
    try:
        out["hnsw"] = {"index": hnsw.INDEX, "unit_schemas_with_index": hnsw.present(vconn, a.namespace), "unit_schemas": len(store.unit_schemas(vconn, a.namespace))}
    finally:
        vconn.close()
    if out["hnsw"]["unit_schemas_with_index"]:
        out["hnsw"]["settings_of_a_new_session"] = hnsw.search_settings(a.dsn)
    if not units["all_visible"] and a.collection_visibility == "require":
        raise SystemExit(f"the collection {a.namespace} is not all-visible ({units['all_visible_pages']} of {units['pages']} pages of its unit tables; first tables "
                         f"{units['not_all_visible'][:5]}): vacuum it first (python -m evalkit.doccost maintain), nothing is timed")
    common = ["--open", "load_world" if study == "history cost" else "open_world", "--dsn", a.dsn, "--namespace", a.namespace, "--files", a.files, "--askers", a.pairs, "--multiplier", str(a.multiplier), "--method", a.method,
              "--seed", str(a.seed), *(["--prepared-max", str(a.prepared_max)] if a.prepared_max else []), *(["--subset", str(a.subset)] if a.subset else []), *(["--check-people", str(a.check_people)] if a.check_people else []),
              *(["--workflow-dir", a.workflow_dir] if getattr(a, "workflow_dir", None) else [])]
    procs = []
    try:
        if a.start_servers:
            t = time.perf_counter()
            on_proc, on_info = start_server(["--role", "normal", "--timers", "on", *common], run_dir, a.port, run_dir / f"server_{a.port}.log")
            procs.append(on_proc)
            if a.off_side == "yes":
                off_proc, off_info = start_server(["--role", "normal", "--timers", "off", *common], run_dir, a.port + 1, run_dir / f"server_{a.port + 1}.log")
                procs.append(off_proc)
            else:
                off_info = {"tokens": on_info["tokens"]}
            out["servers_start_seconds"] = round(time.perf_counter() - t, 1)
        else:
            on_info = json.loads((run_dir / f"server_{a.port}.json").read_text())
            off_info = json.loads((run_dir / f"server_{a.port + 1}.json").read_text())
        out["servers"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("tokens", "visible", "newest")} for k, v in (("on", on_info), ("off", off_info))}
        if "histories" in on_info:
            out["histories"] = on_info["histories"]
            out["checks"] = on_info["checks"]
        elif study == "history cost":  # multiplier 1: the histories as stored
            out["histories"] = {"multiplier": 1, "entries": on_info["entries"], "entries_before": on_info["entries"]}
        conn = store.connect(a.dsn)
        out["postgres"] = record.postgres(conn)
        out["collection"] = {"namespace": a.namespace, **on_info["collection"], "passages": store.counts(conn, a.namespace)["chunks"]}
        counts = store.counts(conn, a.namespace)
        out["collection"].update(versions=counts["versions"], history_entries_stored=counts["history"], units=counts["units"])
        out["memory"] = observe.memory(conn, a.namespace)
        out["load_average_before_timing"] = record.load_average()
        if "histories" not in out:
            out["collection"]["history_entries_total"] = on_info["collection"]["history_entries_total"]
        out["server_record"] = {k: on_info[k] for k in ("oracle_originals", "entries") if k in on_info}
        out["settings"].update(base_run=a.base_run, factor=a.factor)
        path = Path(str(a.out) + ".records.jsonl")
        done_blocks = set()
        if a.resume and path.exists():
            saved = load_records(path)
            done_blocks = {b["block"] for b in saved["blocks"]}
            records = Records(path, append=True)
            records.write("resume", at=record.now(), complete_blocks=sorted(done_blocks), load_average=record.load_average())
        else:
            records = Records(path)
            records.write("header", **out)
        records.sync()
        before = observe.buffers(conn)
        t = time.perf_counter()
        try:
            res = client(a, on_info, off_info, run_dir, records, done_blocks)
            records.write("tail", timed_seconds=round(time.perf_counter() - t, 1), buffers_timed_part=observe.hit_ratio(before, observe.buffers(conn)),
                          **{k: v for k, v in res.items() if k != "per_pair"}, client_peak_memory_kb=record.peak_memory_kb(),
                          load_average_after_timing=record.load_average(), finished=record.now())
        except BaseException as error:  # the records written so far stay; the run's result says what stopped it
            if isinstance(error, KeyboardInterrupt):
                records.close()
                raise
            import traceback

            records.write("tail", timed_seconds=round(time.perf_counter() - t, 1), failures=[{"what": "the client stopped", "error": repr(error),
                          "traceback": traceback.format_exc()[-2000:]}], references=[], plans={}, skipped=[], blocks=[],
                          block=out.get("block"), channels=out["settings"]["channels"], finished=record.now())
        finally:
            records.close()
    finally:
        for p in procs:
            stop_server(p)
    return finish(load_records(records.path))


CACHE_NOTE = ("the servers' statement cache is enlarged so that no plan is dropped during the run; with the driver's default of 100 the "
              "normal server, which serves everyone over one connection, keeps planning again, which cost about 4-5 ms per keyword search "
              "at 1,280 documents")


def server_settings(settings: dict) -> dict:
    """The three settings that decide whether the servers are timed in their settled state, as a run's settings hold them."""
    kept = settings.get("prepared_max")
    return {"reference_settle": settings.get("reference_settle") or 0, "normal_settle": settings.get("normal_settle") or 0,
            "prepared_max": kept if kept else "driver default (100)", **({"note": CACHE_NOTE} if kept else {})}


def finish(saved: dict) -> dict:
    """An HTTP run's result from what it saved (`records.load`): header, pairs with their timed requests, tail; checks counted and the
    summary computed here. A run that did not reach its tail is marked unfinished and summarised over what it timed."""
    out = {**saved["header"]}
    tail = saved["tail"]
    if tail is None:
        tail = {"failures": [{"what": "the run stopped before its end: summarised over the requests it timed"}], "references": [], "plans": {},
                "skipped": [], "block": out.get("block"), "channels": out["settings"]["channels"]}
        out["unfinished"] = True
    blocks = saved.get("blocks") or []
    tail_failures = [f for f in tail.get("failures", []) if f.get("block") is None]  # run-level ones; block failures are records of their own
    res = {**tail, "per_pair": saved["rows"], "blocks": blocks, "references": [r for b in blocks for r in b.get("references", [])],
           "failures": tail_failures + [f for f in saved.get("failures", []) if f not in tail_failures]}
    if saved.get("resumes"):
        out["resumed"] = saved["resumes"]
    guard = [{"block": b.get("block"), "changed": b["autovacuum_guard"]["changed"]} for b in blocks if (b.get("autovacuum_guard") or {}).get("changed")]
    out["autovacuum_during_run"] = {"blocks_checked": sum(1 for b in blocks if b.get("autovacuum_guard")), "blocks_changed": guard,
                                    "note": "vacuum or analyse counts of the collection, its unit tables or a block's references changed between settling and the last timed pass"}
    a = SimpleNamespace(base_run=out["settings"].get("base_run"), factor=out["settings"].get("factor") or 1, reference=out["settings"].get("reference"),
                        reference_namespace=out["settings"].get("reference_namespace"))
    out["size_checks"] = size_checks(res, out.get("server_record", {}), a)
    out["server_settings"] = server_settings(out["settings"])
    checks_failed = [{"what": f"check {k} failed"} for k, c in (out.get("checks") or {}).items() if not c.get("ok")]
    checks_failed += [{"what": f"size check {k} failed", **{kk: vv for kk, vv in c.items() if kk.startswith("first")}} for k, c in out["size_checks"].items() if isinstance(c, dict) and not c.get("ok", True)]
    out.update({k: v for k, v in tail.items() if k not in ("per_pair", "failures", "skipped", "channels", "blocks", "references")})
    out.update(blocks=res["blocks"], references=res["references"])
    out.update(block=res.get("block"), per_pair=res["per_pair"], failures=checks_failed + res["failures"],
               pairs={"timed": len(res["per_pair"]), "skipped": res.get("skipped", [])})
    out["summary"] = run_mod.summarise(res["per_pair"], res["channels"], out["collection"]["documents"],
                                       (out.get("histories") or {}).get("entries", {}).get("total") or out["collection"].get("history_entries_total"), HTTP_STAGES,
                                       instrumented=set(res["channels"]))
    return out


def add_arguments(s) -> None:
    s.add_argument("--dsn", required=True)
    s.add_argument("--namespace", required=True)
    s.add_argument("--files", required=True)
    s.add_argument("--pairs", required=True)
    s.add_argument("--size", required=True)
    s.add_argument("--test", choices=("documents", "histories", "people", "workflows"), default="documents")
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--end", type=int, default=120)
    s.add_argument("--repetitions", type=int, default=3)
    s.add_argument("--warmup", type=int, default=1)
    s.add_argument("--limit", type=int, default=5)
    s.add_argument("--channels", default=",".join(stages.CHANNELS))
    s.add_argument("--port", type=int, default=8711, help="the normal server with timers (the one without is port + 1; reference servers port + 2 + client index)")
    s.add_argument("--run-dir", required=True)
    s.add_argument("--start-servers", action=__import__("argparse").BooleanOptionalAction, default=True,
                   help="start the two normal servers here (default); --no-start-servers: they run already (serve), e.g. for several clients")
    s.add_argument("--clients", type=int, default=1)
    s.add_argument("--client-index", type=int, default=0)
    s.add_argument("--reference", choices=("http", "none"), help="default: http for the document test, none for the history test")
    s.add_argument("--reference-askers", type=int)
    s.add_argument("--reference-settle", type=int, default=6,
                   help="untimed keyword, semantic and hybrid searches per pair and round on the reference server before the warm-up "
                        "(at least two rounds, more while a round prepares a new statement or one it ran has run fewer than six times); 0: none")
    s.add_argument("--normal-settle", type=int, default=0,
                   help="the same untimed settling searches on the normal server (and the one without timers) before each block's warm-up; 0: none")
    s.add_argument("--prepared-max", type=int, help="prepared statements the driver keeps per database session on every server (default: the driver's own, 100)")
    s.add_argument("--record-vector-plans", action="store_true", help="record, before timing, whether each pair's vector statements (vector request and the vector half of a hybrid request) scan the HNSW index, for the plan of its values and the generic plan")
    s.add_argument("--reference-visibility", choices=("require", "record"), default="require",
                   help="require (default): every reference built must be all-visible after its block's vacuum, else nothing is timed; record: recorded only")
    s.add_argument("--collection-visibility", choices=("require", "record"), default="require",
                   help="require (default): the collection, the references and a --reference-namespace must have every page all-visible, "
                        "else nothing is timed; record: their visibility is recorded only")
    s.add_argument("--keep-rows", action="store_true", help="write each search's ranked rows (document, version, passage, score) to the records, for the normal and the reference request")
    s.add_argument("--reference-namespace", help="every reference asker searches this existing namespace whole (for example the collection itself, or its newest-version copy); nothing is built or dropped")
    s.add_argument("--reference-files", help="the files folder of --reference-namespace (default: --ref-root)")
    s.add_argument("--slice", help="k/n: only entries k, k+n, k+2n, ... of [start:end), for one of n machines")
    s.add_argument("--run-note", help="a note written into the run's settings (the chain: its mode, the size order and this run's place in it)")
    s.add_argument("--max-timed-reads", type=int, help="the most blocks the searched tables (normal, reference) may read from disk during a block's timed passes; more is a failure (the cache was not warm); unset: recorded only")
    s.add_argument("--idle-load", type=float, default=0.0, help="before every timed block wait until the 1-minute load average is under this (0: no wait); waited time and load recorded")
    s.add_argument("--idle-wait-max", type=float, default=900.0, help="the longest wait for --idle-load, seconds; the block then goes on and the record says the load was not reached")
    s.add_argument("--machine", default=None, help="a label for the machine, set by hand, kept in every record (no host name: results are published)")
    s.add_argument("--resume", action="store_true", help="continue a stopped run from its records: complete blocks are kept, the unfinished one is redone")
    s.add_argument("--request-timeout", type=float, default=600.0, help="seconds a request may take; one that takes longer is a listed failure and the run goes on")
    s.add_argument("--heartbeat-seconds", type=float, default=60.0, help="a HEARTBEAT line on standard error at least this often")
    s.add_argument("--ref-block-askers", type=int, default=15, help="at most this many askers per block (the reference server holds one database session per asker)")
    s.add_argument("--ref-workers", type=int, default=4, help="database sessions building a block's references at once (not timed)")
    s.add_argument("--ref-budget-gb", type=float, help="memory budget for one block of askers' references (default a quarter of RAM)")
    s.add_argument("--off-side", choices=("yes", "no"), default="yes", help="also send every request to the server without timers (what the timers cost)")
    s.add_argument("--base-run", help="the run file of the collection the copies were made from (x10): each asker's visible counts must be --factor times its")
    s.add_argument("--factor", type=int, default=1)
    s.add_argument("--ref-prefix", default="dchref")
    s.add_argument("--ref-root", default="doccost_ref_files")
    s.add_argument("--multiplier", type=int, default=1)
    s.add_argument("--method", choices=("walk", "append"), default="walk")
    s.add_argument("--subset", type=int)
    s.add_argument("--check-people", type=int)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--out", required=True)
