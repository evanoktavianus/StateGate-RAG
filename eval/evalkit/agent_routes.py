"""The agent's read routes against the oracle, without a model.

    python -m evalkit.agent_routes <workflow|all> [--paths N] [--repo memory|postgres] [--pool N] [--http] [--classes] [--json out.json] [--log records.json.gz]

The situations are those of the request grid (`evalkit.run`: the same walks, cast and oracle). In each situation every person of the
cast (with `--classes`, one person per person class, as in the grid) calls each agent tool through `tool_controller.call`, the way the
agent loop runs a model's tool call:

  agent_list               list_documents {}
  agent_list_workspace     list_documents {"workspace": the document's workspace}
  agent_get                get_document {"doc_id"}
  agent_get_version        get_document {"doc_id", "version": n}, for every version n of the document and the number after the newest
  agent_search_<kind>      search {"query", "kind", "limit"}, for kind keyword, semantic and hybrid
  agent_search_no_kind     search {"query", "limit"}: no kind named; it must be refused as a bad request (`{"error": "bad_request"}`), return nothing
                           and leave no entry in the decision log

Every result is compared with the independent oracle (`evalkit.oracle`), which never asks the system:

  wrongful allow / denial  a document and version returned that the oracle does not let the person read / withheld one that it does
  wrong version            the document returned at another version than the oracle's; and every passage returned must be the text of the
                           version it is returned as (`text_wrong`)
  state, guidance          every item carries the state the oracle holds and the guidance the oracle gives the person (`state_ok`,
                           `guidance_ok`), and has both fields (`fields_ok`)
  existence                a refused open is the same tool result as an open of a document that does not exist, with the same version named
  decision log             each call adds one entry to the decision log: its channel, the person, and what came back (`log_ok`)

A search by meaning embeds the query with the grid's stand-in query embedder (`run.query_vector`). With `--repo postgres` the world writes
through to PostgreSQL and the searches run on the partitioned index (DATABASE_URL). With `--http` the tools are bound to the HTTP read
routes (`http_replay.HttpGateway`: /documents, /documents/{id}, /documents/{id}/versions/{n}, /search/keyword|semantic|hybrid), every refused
open is also byte-compared with a missing document's, and on the last situation of each walk the opens and every search kind are asked
through /ask with a scripted model. Actions and creation are not asked here (the grid asks them).
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

from docflow.agent_harness import tool_controller

from . import paths as paths_mod
from .http_replay import HttpRun, tree_state
from .run import GHOST, LIMIT, QUERY_WORDS, Run, _gx, _sx, query_vector, text_of

KINDS = tool_controller.SEARCH_KINDS
LOG_CHANNEL = {"list_documents": "list", "get_document": "get", "keyword": "search", "semantic": "similar", "hybrid": "hybrid"}
CHECKS = ("fields_ok", "log_ok", "refused_ok")  # a False in any of these is a disagreement, as `agree` False is


def _items(out: dict) -> list[dict]:
    """The document items of a tool result: the listed documents, the hits, or the opened document."""
    if "error" in out:
        return []
    if "documents" in out:
        return out["documents"]
    if "hits" in out:
        return out["hits"]
    return [out]


def _texts(out: dict) -> list[tuple[str, int, str]]:
    """(document, version, passage text) of every passage a result holds."""
    if "hits" in out:
        return [(h["id"], h["version"], h["passage"]["text"]) for h in out["hits"]]
    if "passages" in out:
        return [(out["id"], out["version"], p["text"]) for p in out["passages"]]
    return []


def _decision_log(gw) -> list:
    """The decision log of the service the tools reach: the service's own, or over HTTP the one of the service behind the host."""
    return gw.log if hasattr(gw, "log") else gw.h.service.log


def agent_reads(run, gw, od, ctx: dict) -> None:
    """Every agent read route for one person in one situation, recorded through `run._record` with the checks above."""
    p, doc = ctx["person"], run.spec.doc_id
    serve, find = od.access(p), od.access(p, find=True)
    guidance = od.guidance(p)
    opened = {(doc, serve)} if serve is not None else set()
    found = {(doc, find)} if find is not None else set()
    bound = tool_controller.tools(gw, p, embed=query_vector)

    def ask(name: str, arguments: dict) -> tuple[dict, float, bool]:
        log = _decision_log(gw)
        n0 = len(log)
        t = time.perf_counter()
        out = tool_controller.call(bound, name, arguments)
        dt = time.perf_counter() - t
        new = log[n0:]
        if name == "search" and arguments.get("kind") not in KINDS:  # a refused call: nothing is decided, nothing is logged
            return out, dt, not new
        channel = LOG_CHANNEL[arguments["kind"]] if name == "search" else LOG_CHANNEL[name]
        got = sorted((x["id"], x["version"]) for x in _items(out))
        logged = len(new) == 1 and new[0]["channel"] == channel and new[0]["user"] == p and sorted((r["doc"], r["version"]) for r in new[0]["returned"]) == got
        return out, dt, logged

    def record(channel: str, target, want: set, out: dict, dt: float, logged: bool, **extra) -> dict:
        items = _items(out)
        wrong_text = sum(t != text_of(d, v) for d, v, t in _texts(out))
        rec = run._record(ctx, channel, target, want, {(x["id"], x["version"]) for x in items}, dt,
                          **_gx(guidance, [x.get("guidance") for x in items]), **_sx(od.state, [x.get("state") for x in items]),
                          fields_ok=None if not items else all("state" in x and "guidance" in x for x in items), log_ok=logged,
                          agent_text_wrong=wrong_text, **extra)
        if wrong_text:
            rec["agree"], rec["leak"] = False, True
        return rec

    for channel, arguments in (("agent_list", {}), ("agent_list_workspace", {"workspace": run.spec.workspace})):
        out, dt, logged = ask("list_documents", arguments)
        record(channel, doc, opened, out, dt, logged)

    out, dt, logged = ask("get_document", {"doc_id": doc})
    rec = record("agent_get", doc, opened, out, dt, logged)
    run._existence(rec, serve is None, out if "error" in out else ("opened",), ask("get_document", {"doc_id": GHOST})[0])

    for v in range(1, od.version + 2):  # every version, and the number after the newest (no such version)
        out, dt, logged = ask("get_document", {"doc_id": doc, "version": v})
        rec = record("agent_get_version", f"{doc}@{v}", {(doc, v)} if serve == v else set(), out, dt, logged)
        run._existence(rec, serve != v, out if "error" in out else ("opened",), ask("get_document", {"doc_id": GHOST, "version": v})[0])

    for kind in KINDS:
        out, dt, logged = ask("search", {"query": QUERY_WORDS, "kind": kind, "limit": LIMIT})
        record(f"agent_search_{kind}", QUERY_WORDS, found, out, dt, logged)
    out, dt, logged = ask("search", {"query": QUERY_WORDS, "limit": LIMIT})
    record("agent_search_no_kind", QUERY_WORDS, set(), out, dt, logged, refused_ok=out == tool_controller.BAD_REQUEST)


def disagreements_of(run) -> list[dict]:
    """The grid's disagreements, and every record where a check of this module failed."""
    seen = {id(r) for r in Run.disagreements(run)}
    return Run.disagreements(run) + [r for r in run.records if id(r) not in seen and any(r.get(c) is False for c in CHECKS)]


class AgentRoutes(Run):
    """The grid's situations, with only the agent's read routes asked, in process (memory or PostgreSQL)."""

    def __init__(self, workflow: str, *, repo: str = "memory", everyone: bool = True, **kw) -> None:
        super().__init__(workflow, repo=repo, http=False, everyone=everyone, **kw)

    def _reads(self, gw, od, ctx: dict) -> None:
        agent_reads(self, gw, od, ctx)

    def _actions(self, world, od, ctx: dict) -> None:
        pass

    def _create(self, od, ctx: dict, attrs: dict) -> None:
        pass

    def disagreements(self) -> list[dict]:
        return disagreements_of(self)


class HttpAgentRoutes(HttpRun):
    """The same over HTTP: the tools bound to the HTTP read routes, and a sample through /ask."""

    def __init__(self, workflow: str, *, repo: str = "memory", everyone: bool = True, socket: bool = False, **kw) -> None:
        super().__init__(workflow, repo=repo, everyone=everyone, ask=True, socket=socket, **kw)

    def _reads(self, gw, od, ctx: dict) -> None:
        agent_reads(self, gw, od, ctx)

    def _actions(self, world, od, ctx: dict) -> None:
        pass

    def _create(self, od, ctx: dict, attrs: dict) -> None:
        pass

    def _ask_sample(self, odoc, sit, cls: str, person: str) -> None:
        """The grid's /ask sample (an open, a search of each kind), and through /ask too: every version named, and a search that names no kind (refused)."""
        super()._ask_sample(odoc, sit, cls, person)
        h, doc = self.h, self.spec.doc_id
        serve, find = odoc.access(person), odoc.access(person, find=True)
        guidance = odoc.guidance(person)
        ctx = {"workflow": self.workflow, "path": sit.path, "index": sit.index, "state": odoc.state, "class": cls, "person": person, **self._ctx_extra()}
        calls = [("ask_search_no_kind", ("search", {"query": QUERY_WORDS, "limit": LIMIT}), set(), None)]
        calls += [("ask_get_version", ("get_document", {"doc_id": doc, "version": v}), {(doc, v)} if serve == v else set(), v) for v in range(1, odoc.version + 2)]
        for name, call, want, v in calls:
            r, results = h.ask(person, [call])
            exact = r.status_code == 200 and len(results) == 1 and isinstance(results[0], dict)
            out = results[0] if exact else {"error": "none"}
            items = _items(out)
            h.gw.bad_text += [(person, d, ver) for d, ver, t in _texts(out) if t != text_of(d, ver)]
            rec = self._record(ctx, name, doc if v is None else f"{doc}@{v}", want, {(x["id"], x["version"]) for x in items}, 0.0,
                               **_gx(guidance, [x.get("guidance") for x in items]), **_sx(odoc.state, [x.get("state") for x in items]),
                               fields_ok=None if not items else all("state" in x and "guidance" in x for x in items))
            if name == "ask_search_no_kind":
                rec["refused_ok"] = exact and out == tool_controller.BAD_REQUEST
            if not exact:
                rec["agree"], rec["denial"] = False, True
            if v is not None and serve != v:  # refused: the same as the question naming a document that does not exist
                r2, missing = h.ask(person, [("get_document", {"doc_id": GHOST, "version": v})])
                plain = lambda resp: (resp.status_code, resp.headers.get("content-type"), {k: x for k, x in resp.json().items() if k != "run_id"})  # noqa: E731
                rec.update(existence_checked=True, existence_leak=not (plain(r) == plain(r2) and results == missing))

    def disagreements(self) -> list[dict]:
        return disagreements_of(self)


def table(run) -> dict:
    """Per channel: requests and every count of the checks."""
    out = {}
    for c in sorted({r["channel"] for r in run.records}):
        rows = [r for r in run.records if r["channel"] == c]
        out[c] = {"n": len(rows), "wrongful_allow": sum(bool(r["leak"]) for r in rows), "wrongful_denial": sum(bool(r["denial"]) for r in rows),
                  "wrong_version": sum(bool(r["wrong_version"]) for r in rows),
                  "text_wrong": sum(r.get("agent_text_wrong", 0) + r.get("text_wrong", 0) for r in rows),
                  "existence_checked": sum(bool(r.get("existence_checked")) for r in rows), "existence_leaks": sum(bool(r.get("existence_leak")) for r in rows),
                  "state_checked": sum(r.get("state_ok") is not None for r in rows), "state_wrong": sum(r.get("state_ok") is False for r in rows),
                  "guidance_checked": sum(r.get("guidance_ok") is not None for r in rows), "guidance_wrong": sum(r.get("guidance_ok") is False for r in rows),
                  "fields_checked": sum(r.get("fields_ok") is not None for r in rows), "fields_missing": sum(r.get("fields_ok") is False for r in rows),
                  "log_checked": sum(r.get("log_ok") is not None for r in rows), "log_wrong": sum(r.get("log_ok") is False for r in rows),
                  "no_kind_not_refused": sum(r.get("refused_ok") is False for r in rows),
                  "disagreements": sum(not r["agree"] for r in rows)}
    return out


def main(argv: list[str]) -> None:
    args = list(argv)
    opt = {"--paths": None, "--repo": "memory", "--json": None, "--log": None, "--pool": None}
    for k in opt:
        if k in args:
            i = args.index(k)
            opt[k] = args[i + 1]
            del args[i : i + 2]
    flags = {f: f in args for f in ("--http", "--classes", "--socket")}
    args = [a for a in args if a not in flags]
    workflows = paths_mod.WORKFLOWS if args[0] == "all" else [args[0]]
    n = int(opt["--paths"]) if opt["--paths"] else None
    pool = int(opt["--pool"]) if opt["--pool"] else None
    if pool is not None and opt["--repo"] != "postgres":
        raise SystemExit("--pool needs --repo postgres")
    commit, clean = tree_state()
    report, logs = [], {}
    for wf in workflows:
        t0 = time.time()
        if flags["--http"]:
            run = HttpAgentRoutes(wf, repo=opt["--repo"], everyone=not flags["--classes"], socket=flags["--socket"], pool=pool).run(n)
        else:
            run = AgentRoutes(wf, repo=opt["--repo"], everyone=not flags["--classes"], pool=pool).run(n)
        bad = run.disagreements()
        rows = table(run)
        seconds = round(time.time() - t0, 1)
        total = {k: sum(v[k] for v in rows.values()) for k in next(iter(rows.values()), {})}
        print(f"{wf} [{opt['--repo']}{f', pool {pool}' if pool else ''}{', http' if flags['--http'] else ''}]: {len(run.records)} requests, {len(run.ps.paths[:n])} walks, "
              f"wrongful allow {total.get('wrongful_allow', 0)}, wrongful denial {total.get('wrongful_denial', 0)}, wrong version {total.get('wrong_version', 0)}, "
              f"text wrong {total.get('text_wrong', 0)}, existence leaks {total.get('existence_leaks', 0)}/{total.get('existence_checked', 0)}, "
              f"state wrong {total.get('state_wrong', 0)}/{total.get('state_checked', 0)}, guidance wrong {total.get('guidance_wrong', 0)}/{total.get('guidance_checked', 0)}, "
              f"fields missing {total.get('fields_missing', 0)}/{total.get('fields_checked', 0)}, log wrong {total.get('log_wrong', 0)}/{total.get('log_checked', 0)}, "
              f"search without a kind not refused {total.get('no_kind_not_refused', 0)}, step findings {len(run.step_findings)}, disagreements {len(bad)}, {seconds} s", flush=True)
        if bad:
            print("first disagreement:", json.dumps(bad[0], default=str))
        entry = {"workflow": wf, "repo": opt["--repo"], "pool": pool, "http": flags["--http"], "everyone": not flags["--classes"], "walks": len(run.ps.paths[:n]),
                 "requests": len(run.records), "by_channel": rows, "step_findings": run.step_findings, "disagreements": len(bad),
                 "first_disagreements": bad[:5], "seconds": seconds, "commit": commit, "tree_clean": clean}
        if flags["--http"]:
            entry["http_calls"], entry["unexpected_statuses"] = run.http_calls, run.unexpected
        report.append(entry)
        if opt["--log"]:
            logs[wf] = run.records
    if opt["--json"]:
        Path(opt["--json"]).write_text(json.dumps(report, indent=1, default=str))
    if opt["--log"]:
        with gzip.open(opt["--log"], "wt", encoding="utf-8") as f:
            json.dump(logs, f, default=str)
    if any(e["disagreements"] or e["step_findings"] for e in report):
        raise SystemExit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
