"""The agents test, part B: two approvals of one document arrive together through the HTTP API.

    python -m evalkit.doccost.approvals run --dsn DSN --database stategate --files DIR --port P --run-dir R [--documents 50] [--repetitions 2]
                                            [--fault lost-approval]

The run works on its own copy of the collection: a new database made from the collection's database as a template (`--copy-as`,
dropped at the end unless `--keep`), so that the collection other tests use is not changed. In it:

  1. Targets. Every (workflow, state, action) of the collection whose action's requirement counts people's approvals (`requires.type:
     approval`). A document qualifies if the engine, tried on its timeline in this process (nothing kept), can be walked from where it
     stands to such a state by actions that need no input (each taken by a person of the document the engine lets take it) and there at
     least two different people may give their approval. The first `--documents` qualifying documents, by identifier.
  2. One server process (the engine's HTTP application on the copy, opened as a deployed server opens it: written through to PostgreSQL).
     For each document and repetition: the walk is sent through the API (each step by its person, with that person's token); then the two
     approvers' requests are released together by a barrier (two threads, each with its own persistent connection) and sent at the same
     instant. Which approver is named first alternates across repetitions; the order the server took them is read from the history.
     After the two answers, the state the author is shown (GET /documents/{id}) is recorded.
  3. The server is stopped; it writes what it holds in memory for the documents (history, who took each entry, state). The world is
     then loaded again from PostgreSQL alone (the reload).

Checks, per document (failures listed, never dropped):
  * both approvals answered 200 and accepted, every walk step answered 200;
  * exactly once: in every repetition each of the two approvers took exactly one entry of the history after the walk (an approval that
    is not the last one needed is a ("given", action, person) entry; the one that completes it is the move to the next state), in memory
    and in the reload;
  * the oracle: the independent oracle (evalkit.oracle, no engine code), given the document's history as it stood before the run and the
    same steps (the walk, then both approvals in the order the server took them), ends with the same history and the same state as the
    engine in memory and in the reload; the state the API showed after each repetition is the oracle's state at that point;
  * no half-done action: memory and the reload hold the same history, the same actors and the same state, and each state is the one its
    history ends in.

`--fault lost-approval` runs the same test against a broken engine, made only inside the server process of this test: the world's `act`
reads the document's history, waits `--gap` seconds outside the writer lock, then makes the change on what it read, under the lock (a
read-modify-write gap). Two approvals taken together then both answer 200 and one of them is lost; the checks must report it."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

from . import collection, record, store
from .agents import mono


# ── targets and walks (the engine tried on a timeline; nothing is kept) ─────────────────────────────────────────────────────────

def approval_actions(world) -> dict:
    """workflow -> [(state, action)] whose action's requirement counts people's approvals."""
    out = {}
    for name, machine in sorted(world.workflows.items()):
        for state, actions in sorted(machine.states.items()):
            for action, t in sorted(actions.items()):
                if t.requires is not None and t.requires.get("type") == "approval":
                    out.setdefault(name, []).append((state, action))
    return out


def _try(world, doc, tl, user, action):
    """The timeline after `user` takes `action` on `tl`, or None if the engine refuses."""
    from docflow import Refused

    ctx = replace(world.context(doc, with_digest=False), actor=world.person(user, doc.workspace))
    try:
        return tl.act(action, ctx)
    except (Refused, KeyError):
        return None


def _people(doc, tl) -> list[str]:
    return list(dict.fromkeys([doc.owner, *sorted(doc.invited), *sorted(tl.assigned_everyone())]))


def voters(world, doc, tl, action) -> list[str]:
    """The people of the document who may give their approval now (each tried alone on `tl`)."""
    return [p for p in _people(doc, tl) if p in world.users and _try(world, doc, tl, p, action) is not None]


def plan_walk(world, doc_id: str, targets: list, depth: int = 5):
    """(steps [(person, action)], state, action, the two approvers) of the shortest walk to a state of `targets` where at least two people
    may approve, by actions that need no input; None if there is none within `depth` steps."""
    doc = world.documents[doc_id]
    machine = world.workflows[doc.workflow]
    seen = {doc.timeline.state}
    queue = deque([(doc.timeline, [])])
    while queue:
        tl, steps = queue.popleft()
        for state, action in targets:
            if tl.state == state:
                v = voters(world, doc, tl, action)
                if len(v) >= 2:
                    return steps, state, action, v[:2]
        if len(steps) >= depth:
            continue
        for name, t in sorted(machine.states[tl.state].items()):
            if t.assign or t.choose or t.event is not None or t.requires is not None or not t.applies(tl.choices()) or t.to in seen:
                continue
            for p in _people(doc, tl):
                if p not in world.users:
                    continue
                nxt = _try(world, doc, tl, p, name)
                if nxt is not None and nxt.state == t.to:
                    seen.add(t.to)
                    queue.append((nxt, [*steps, (p, name)]))
                    break
    return None


# ── the checks (pure: on histories as lists) ───────────────────────────────────────────────────────────────────────────────────

def norm(entries) -> list:
    """A history as JSON would hold it (tuples as lists), evidence entries without their detail, for comparing."""
    out = json.loads(json.dumps([list(e) for e in entries], default=lambda o: sorted(o) if isinstance(o, (set, frozenset)) else str(o)))
    return [e if e[0] != "evidence" else e[:3] for e in out]


def exactly_once(entries: list, actors: list, start: int, end: int, approvers: list) -> dict:
    """In entries[start:end] (the part a pair of approvals appended), how many approvals each approver is recorded with: entries they
    took that are a ("given", ...) part or a ("state", ...) move (an evidence entry kept with a part is not counted again); ok if one
    each and no entry of that part was taken by anyone else."""
    taken = {p: 0 for p in approvers}
    other = []
    for at in range(start, min(end, len(entries))):
        who = actors[at] if at < len(actors) else None
        if who in taken:
            taken[who] += entries[at][0] in ("given", "state")
        else:
            other.append([at, who, entries[at]])
    return {"taken": taken, "other": other, "ok": all(n == 1 for n in taken.values()) and not other}


def order_taken(entries: list, actors: list, start: int, approvers: list) -> list:
    """The approvers in the order their entries appear after `start` (those found)."""
    out = []
    for at in range(start, len(entries)):
        who = actors[at] if at < len(actors) else None
        if who in approvers and who not in out:
            out.append(who)
    return out


def state_of(entries: list) -> str | None:
    """The state a history ends in: its last ("state", name) entry."""
    return next((e[1] for e in reversed(entries) if e[0] == "state"), None)


def compare_doc(doc_id: str, reps: list, memory: dict, reload: dict, oracle_entries: list, oracle_states: list) -> list[dict]:
    """The failures of one document. `reps`: per repetition the approvers, the index the pair's entries start at in the history, how many
    entries the oracle says the pair appends, the two answers' statuses and acceptance, the state the API showed."""
    bad = []
    for name, side in (("memory", memory), ("reload", reload)):
        if side is None:
            bad.append({"doc": doc_id, "what": f"no {name} history"})
            continue
        if side["entries"] != oracle_entries:
            bad.append({"doc": doc_id, "what": f"{name} history is not the oracle's", "engine_tail": side["entries"][-6:], "oracle_tail": oracle_entries[-6:]})
        if side["state"] != state_of(side["entries"]):
            bad.append({"doc": doc_id, "what": f"{name} state {side['state']} is not the state its history ends in ({state_of(side['entries'])})"})
        if side["state"] != state_of(oracle_entries):
            bad.append({"doc": doc_id, "what": f"{name} state {side['state']}, the oracle's {state_of(oracle_entries)}"})
        for k, r in enumerate(reps):
            once = exactly_once(side["entries"], side["actors"], r["at"], r["at"] + r["appends"], r["approvers"])
            if not once["ok"]:
                bad.append({"doc": doc_id, "rep": k, "what": f"{name}: the approvals are not recorded exactly once each", **once})
    if memory is not None and reload is not None and (memory["entries"], memory["actors"], memory["state"]) != (reload["entries"], reload["actors"], reload["state"]):
        bad.append({"doc": doc_id, "what": "memory and the reload differ (history, actors or state)"})
    for k, r in enumerate(reps):
        for who, status, accepted in r["answers"]:
            if status != 200 or not accepted:
                bad.append({"doc": doc_id, "rep": k, "what": f"the approval of {who} answered {status} accepted={accepted}"})
        if r["api_state"] != oracle_states[k]:
            bad.append({"doc": doc_id, "rep": k, "what": f"the API showed {r['api_state']} after the pair, the oracle {oracle_states[k]}"})
        for st in r.get("walk_statuses", []):
            if st != 200:
                bad.append({"doc": doc_id, "rep": k, "what": f"a walk step answered {st}"})
    return bad


# ── the server of part B ───────────────────────────────────────────────────────────────────────────────────────────────────────

def plant_lost_approval(world, gap: float) -> None:
    """The broken engine of the planted fault, on this world instance only: `act` reads the history outside the writer lock, waits,
    and makes the change on what it read. It is a subclass given to this instance, so that the copies the host makes of the world to
    ask what the engine would decide (`copy.copy`) act on themselves under their own lock, as the engine's do."""
    from docflow.stores.world import World

    class LostApproval(type(world)):
        def act(self, doc_id, user, action, **kw):
            doc = self.documents[doc_id]
            read = doc.timeline
            time.sleep(gap)
            with self.lock.writing():
                doc.timeline = read
                return World.act(self, doc_id, user, action, **kw)

    world.__class__ = LostApproval


def dump(world, docs: list[str]) -> dict:
    return {d: {"entries": norm(world.documents[d].timeline.entries), "actors": list(world.documents[d].actors), "state": world.documents[d].timeline.state} for d in docs}


def serve(args) -> None:
    import uvicorn

    from . import httpserve

    args.role, args.timers, args.askers = "normal", "off", None
    app, world, info = httpserve.build_app(args)
    if args.fault == "lost-approval":
        plant_lost_approval(world, args.gap)
    info["fault"] = args.fault
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    with open(os.open(run / f"server_{args.port}.json", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(info, f, default=str)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning", lifespan="off", workers=1, access_log=False,
                                           timeout_keep_alive=httpserve.KEEP_ALIVE))
    orig, orig_shutdown = server.startup, server.shutdown

    async def startup(sockets=None):
        await orig(sockets)
        (run / f"ready_{args.port}.json").write_text(json.dumps({"port": args.port, "pid": os.getpid()}))

    async def shutdown(sockets=None):  # uvicorn raises the stopping signal again after its shutdown: what memory holds is written here
        await orig_shutdown(sockets)
        docs = json.loads(Path(args.dump_docs).read_text())
        (run / "memory.json").write_text(json.dumps(dump(world, docs)))

    server.startup, server.shutdown = startup, shutdown
    server.run()


# ── the run ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _admin(dsn_base: str):
    import psycopg

    return psycopg.connect(dsn_base + " dbname=postgres", autocommit=True)


def make_copy(dsn_base: str, source: str, target: str) -> float:
    t = time.perf_counter()
    with _admin(dsn_base) as c:
        c.execute(f"DROP DATABASE IF EXISTS {store.q(target)}")
        c.execute(f"CREATE DATABASE {store.q(target)} TEMPLATE {store.q(source)} STRATEGY FILE_COPY")
    return round(time.perf_counter() - t, 1)


def drop_copy(dsn_base: str, target: str) -> None:
    with _admin(dsn_base) as c:
        c.execute(f"DROP DATABASE IF EXISTS {store.q(target)} WITH (FORCE)")


def _load(dsn: str, namespace: str, files: str):
    from docflow.stores.world_store import load_world

    repo = store.open_repository(dsn, namespace, files)
    return repo, load_world(repo, release_by=collection.RIGHTS, approve_by=collection.RIGHTS)


def _act(conn, token, doc_id, action):
    r = conn.call("POST", f"/documents/{doc_id}/actions", token, {"action": action})
    try:
        accepted = bool(json.loads(r.body).get("accepted"))
    except ValueError:
        accepted = False
    return r, accepted


def pair(conns, tokens, doc_id, action, first, second):
    """The two approvals released together by a barrier, each on its own connection; (person, status, accepted, sent) of each."""
    barrier = threading.Barrier(2)
    out = {}

    def go(who, conn):
        barrier.wait()
        t = mono()
        try:
            r, accepted = _act(conn, tokens[who], doc_id, action)
            out[who] = (who, r.status, accepted, t)
        except OSError as e:  # the server closed the connection: recorded as a failed answer
            out[who] = (who, f"connection error: {e}", False, t)

    ts = [threading.Thread(target=go, args=(who, conns[k])) for k, who in enumerate((first, second))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return [out[first], out[second]]


def run(a) -> dict:
    from docflow.access_control.enforcement import NotFound  # noqa: F401  (the engine is importable)

    from . import histories, httpclient

    run_dir = Path(a.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    dsn = f"{a.dsn} dbname={a.copy_as}"
    res = {"test": "agents part B", "fault": a.fault, "provenance": record.provenance(), "started": record.now(), "copy_of": a.database, "copy": a.copy_as}
    res["copy_seconds"] = make_copy(a.dsn, a.database, a.copy_as)
    server = None
    try:
        repo, world = _load(dsn, a.namespace, a.files)
        targets = approval_actions(world)
        res["approval_actions"] = {w: [list(x) for x in v] for w, v in targets.items()}
        candidates = sorted(d for d, doc in world.documents.items() if doc.workflow in targets)
        chosen, plans = [], {}
        for d in candidates:
            p = plan_walk(world, d, targets[world.documents[d].workflow])
            if p is not None:
                chosen.append(d)
                plans[d] = p
            if len(chosen) >= a.documents:
                break
        res["documents"] = {"asked": a.documents, "candidates": len(candidates), "chosen": len(chosen), "first": chosen[:5],
                            "states_from": {s: sum(1 for d in chosen if world.documents[d].timeline.state == s) for s in sorted({world.documents[d].timeline.state for d in chosen})}}
        if len(chosen) < a.documents:
            res["documents"]["note"] = f"only {len(chosen)} documents can be walked to a state with two approvers"
        originals = {d: list(world.documents[d].timeline.entries) for d in chosen}
        (run_dir / "docs.json").write_text(json.dumps(chosen))
        repo.close()
        log = open(run_dir / "server.log", "a")
        (run_dir / f"ready_{a.port}.json").unlink(missing_ok=True)
        server = subprocess.Popen([sys.executable, "-m", "evalkit.doccost.approvals", "serve", "--dsn", dsn, "--namespace", a.namespace, "--files", a.files,
                                   "--port", str(a.port), "--run-dir", str(run_dir), "--dump-docs", str(run_dir / "docs.json"),
                                   *(["--fault", a.fault, "--gap", str(a.gap)] if a.fault else [])], stdout=log, stderr=subprocess.STDOUT)
        while not (run_dir / f"ready_{a.port}.json").exists():
            if server.poll() is not None:
                raise SystemExit("the server stopped before it was ready (see server.log)")
            time.sleep(0.2)
        info = json.loads((run_dir / f"server_{a.port}.json").read_text())
        tokens = info["tokens"]
        main, c1, c2 = httpclient.Conn(a.port), httpclient.Conn(a.port), httpclient.Conn(a.port)
        steps_of: dict = {d: [] for d in chosen}  # (person, action) in the order sent, for the oracle
        reps_of: dict = {d: [] for d in chosen}
        local = world  # the walks are planned on this process's world, kept in step with what was sent (no store)
        pairs_out = open(run_dir / "pairs.jsonl", "w", encoding="utf-8")  # one line per pair as it is sent and answered
        for d in chosen:
            for k in range(a.repetitions):
                p = plans[d] if k == 0 else plan_walk(local, d, targets[local.documents[d].workflow])
                if p is None:
                    reps_of[d].append({"skipped": f"no walk back from {local.documents[d].timeline.state} to a state with two approvers by actions that need no input"})
                    pairs_out.write(json.dumps({"doc": d, "rep": k, **reps_of[d][-1]}) + "\n")
                    pairs_out.flush()
                    break
                steps, state, action, approvers = p
                walk_statuses = []
                for who, act in steps:
                    r, _ = _act(main, tokens[who], d, act)
                    walk_statuses.append(r.status)
                    local.act(d, who, act)
                first, second = approvers if k % 2 == 0 else approvers[::-1]
                at = len(local.documents[d].timeline.entries)
                answers = pair((c1, c2), tokens, d, action, first, second)
                for who in (first, second):
                    local.act(d, who, action)
                appends = len(local.documents[d].timeline.entries) - at
                r = main.call("GET", f"/documents/{d}", tokens[world.documents[d].owner])
                api_state = json.loads(r.body).get("state") if r.status == 200 else f"status {r.status}"
                steps_of[d].append({"walk": steps, "pair": [first, second], "action": action})
                reps_of[d].append({"approvers": [first, second], "at": at, "appends": appends, "answers": [x[:3] for x in answers],
                                   "sent_apart_ms": round(abs(answers[0][3] - answers[1][3]) * 1e3, 3), "api_state": api_state, "walk_statuses": walk_statuses,
                                   "state": state, "action": action})
                pairs_out.write(json.dumps({"doc": d, "rep": k, "walk": steps, **reps_of[d][-1]}) + "\n")
                pairs_out.flush()
        pairs_out.close()
        for c in (main, c1, c2):
            c.close()
        server.send_signal(signal.SIGTERM)
        server.wait(120)
        server = None
        memory = json.loads((run_dir / "memory.json").read_text())
        repo2, again = _load(dsn, a.namespace, a.files)
        reload = dump(again, chosen)
        repo2.close()
        # the oracle, from the histories as they stood before the run
        policies: dict = {}
        failures, orders = [], {"named_order": 0, "other_order": 0, "one_found": 0}
        for d in chosen:
            o = histories._oracle_doc(world, d, originals[d], policies)
            states = []
            reps = [r for r in reps_of[d] if "skipped" not in r]
            for step, r in zip(steps_of[d], reps):
                for who, act in step["walk"]:
                    got = o.apply(who, act, {})
                    if not got.allowed:
                        failures.append({"doc": d, "what": f"the oracle refused the walk step {act} by {who}: {got.reason}"})
                taken = order_taken(memory[d]["entries"], memory[d]["actors"], r["at"], step["pair"])
                order = taken if len(taken) == 2 else step["pair"]
                orders["one_found" if len(taken) != 2 else ("named_order" if taken == step["pair"] else "other_order")] += 1
                for who in order:
                    got = o.apply(who, step["action"], {})
                    if not got.allowed:
                        failures.append({"doc": d, "what": f"the oracle refused the approval by {who}: {got.reason}"})
                states.append(o.state)
            failures += compare_doc(d, reps, memory.get(d), reload.get(d), norm(o.entries), states)
        skipped = [r["skipped"] for v in reps_of.values() for r in v if "skipped" in r]
        res.update(pairs=sum(len([r for r in v if "skipped" not in r]) for v in reps_of.values()), pairs_possible=len(chosen) * a.repetitions,
                   pairs_not_run={"count": len(chosen) * a.repetitions - sum(len([r for r in v if "skipped" not in r]) for v in reps_of.values()),
                                  "why": {w: skipped.count(w) for w in sorted(set(skipped))}},
                   fault_note=(None if not a.fault else f"the planted fault opens a {a.gap * 1e3:.0f} ms read-modify-write gap: it shows that the checks see a lost "
                               "update when one happens, not that this many pairs would catch a narrow race"),
                   order_taken=orders,
                   sent_apart_ms_max=max((r["sent_apart_ms"] for v in reps_of.values() for r in v if "skipped" not in r), default=None),
                   end_states={s: sum(1 for d in chosen if memory[d]["state"] == s) for s in sorted({memory[d]["state"] for d in chosen})},
                   failures=failures, failed_documents=len({f["doc"] for f in failures}), ok=not failures, per_document=reps_of)
    finally:
        if server is not None:
            server.kill()
        if not a.keep:
            drop_copy(a.dsn, a.copy_as)
        res["finished"] = record.now()
        (run_dir / "result.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def main(argv=None) -> None:
    from . import httpserve

    ap = argparse.ArgumentParser(prog="python -m evalkit.doccost.approvals", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    httpserve.add_arguments(s)
    s.add_argument("--dsn", required=True)
    s.add_argument("--namespace", required=True)
    s.add_argument("--files", required=True)
    s.add_argument("--dump-docs", required=True)
    s.add_argument("--fault", choices=("lost-approval",))
    s.add_argument("--gap", type=float, default=0.05)
    s = sub.add_parser("run")
    s.add_argument("--dsn", required=True, help="the cluster, without dbname (e.g. host=SOCK port=P user=postgres)")
    s.add_argument("--database", default="stategate", help="the collection's database (the template of the copy; not changed)")
    s.add_argument("--copy-as", default="agents_approvals")
    s.add_argument("--keep", action="store_true")
    s.add_argument("--namespace", default="union")
    s.add_argument("--files", required=True)
    s.add_argument("--port", type=int, default=8911)
    s.add_argument("--run-dir", required=True)
    s.add_argument("--documents", type=int, default=50)
    s.add_argument("--repetitions", type=int, default=2)
    s.add_argument("--fault", choices=("lost-approval",))
    s.add_argument("--gap", type=float, default=0.05)
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        serve(a)
    else:
        res = run(a)
        print(json.dumps({k: v for k, v in res.items() if k not in ("per_document", "provenance")}, indent=1, default=str))
        if not res.get("ok"):
            sys.exit(1)


if __name__ == "__main__":
    main()
