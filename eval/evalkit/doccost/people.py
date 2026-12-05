"""Cost against the number of people: the x1 collection with its people copied, so that 349 people become 349 x factor.

A copy of a person (`copy_people`) has a new id (`<original>-pc<j>`, j = 1 .. factor-1) and everything else of the original: the
organization, the unit, the positions, the groups, the attributes, whether they are an organization admin, and in every workspace the
original is a member of, the same role. A copy is named on no document (it is nobody's author, nobody opened a document to it, it holds
no slot and took no action) and it asks nothing: the timed questions are asked by the original askers.

Where the people are: in PostgreSQL. Each factor has a namespace of its own (`build_namespace`, e.g. `ppl3`) beside the x1 collection's:
its own people, workspaces, workflow definitions, release log, units and document map (copied from the x1 namespace, then the copies
added through the engine's repository, `put_person`, `put_workspace`), while its units table points at the x1 collection's unit
schemas, so that the documents, versions, passages, vectors and histories searched are the very same rows at every factor. The server
opens the namespace as a deployed server opens it (`world_store.open_world`): its start-up time and memory therefore include reading
and holding every person, and nothing is added in memory after loading. Dropping a factor's namespace drops only its own schema.

Checks (`check_people`), at every factor, by direct engine calls on the world the server loads:
  copies_as_originals   every copy has its original's organization, unit, positions, groups, attributes and admin flag, and in every
                        workspace exactly its original's role (and no other member was added or changed);
  originals_unchanged   every original person finds and opens exactly the documents and versions they do in the x1 namespace;
  new_people            for a seeded sample of copies, on every document, finding and opening: (a) the independent oracle
                        (eval/evalkit/oracle) gives the engine's answer for the copy; (b) the copy's answer is its original's on every
                        document that does not name the original. The engine's rules decide a person by their attributes and workspace
                        role (`who.class_key`) except where a term names WHICH person: `author`, `invited`, `assigned` (and, under
                        `default_access: own`, standing as author, invited or slot holder), and `user`. A document names the original when
                        the original is its owner, is invited to it, or appears anywhere in its history (an actor, a person chosen for a
                        slot), or its workflow has a `user` term naming the original's address. There the copy is a stranger with the same
                        attributes, and its answer may differ: it is then checked by (a) alone, and the documents where it differs are counted.
"""
from __future__ import annotations

import random
import time
from dataclasses import replace

from . import store

SUFFIX = "-pc"
GLOBAL_COPIED = ("orgs", "units", "people", "workspaces", "workflow_versions", "workflows", "workflow_releases", "document_units")  # in the order of their foreign keys


def copy_id(person: str, j: int) -> str:
    return f"{person}{SUFFIX}{j}"


def original_of(person: str) -> tuple[str, int]:
    """(the original's id, j) of a copy's id; (id, 0) for an original."""
    head, sep, tail = person.rpartition(SUFFIX)
    return (head, int(tail)) if sep and tail.isdigit() else (person, 0)


def copy_people(users: dict, workspaces: dict, factor: int) -> tuple[list, dict]:
    """(the copies, in the order copy 1 of every person, then copy 2, ...; every workspace with the copies of its members added after its
    own members, each with its original's role). The inputs are not changed."""
    if factor < 1:
        raise ValueError("the factor is 1 or more")
    clash = [u for u in users if original_of(u)[1]]
    if clash:
        raise ValueError(f"the people are already copies: {clash[:3]}")
    originals = list(users)
    new = [replace(users[u], id=copy_id(u, j), groups=tuple(users[u].groups), positions=tuple(users[u].positions), attrs=dict(users[u].attrs))
           for j in range(1, factor) for u in originals]
    out = {}
    for wid, ws in workspaces.items():
        members = dict(ws.members)
        for j in range(1, factor):
            for u, role in ws.members.items():
                members[copy_id(u, j)] = role
        out[wid] = replace(ws, members=members, group_roles=dict(ws.group_roles))
    return new, out


def world_with_people(world, factor: int):
    """The same world (changed in place) with the copies of `copy_people` added: what a factor's namespace loads as."""
    new, wss = copy_people(world.users, world.workspaces, factor)
    for u in new:
        world.users[u.id] = u
    world.workspaces.update(wss)
    return world


# ── in PostgreSQL ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def _columns(conn, schema: str, table: str) -> list[str]:
    return [r[0] for r in conn.execute("SELECT column_name FROM information_schema.columns WHERE table_schema = %s AND table_name = %s "
                                       "ORDER BY ordinal_position", (schema, table)).fetchall()]


def drop(conn, ns: str, src_ns: str) -> None:
    """Drops a factor's namespace: its own schema only (its units are the source's, which are never dropped)."""
    if ns == src_ns or ns in ("union", "docflow") or ns.startswith("union"):
        raise SystemExit(f"{ns} is not a people namespace")
    own_units = [s for s in store.namespace_schemas(conn, ns) if s != ns]
    shared = set(store.unit_schemas(conn, src_ns).values())
    for s in [ns, *own_units]:
        if s in shared:
            raise SystemExit(f"{s} is a unit schema of {src_ns}: not dropped")
        conn.execute(f"DROP SCHEMA IF EXISTS {store.q(s)} CASCADE")


def build_namespace(dsn: str, src_ns: str, dst_ns: str, files, factor: int) -> dict:
    """The namespace `dst_ns` for a factor: the x1 namespace's own tables copied row for row, then the copies of its people written by the
    engine's repository. The unit schemas are the source's (its units table is copied as it is). Replaces a namespace of that name."""
    from docflow.stores.postgres_repository import PostgresRepository

    t0 = time.perf_counter()
    conn = store.connect(dsn)
    if store.namespace_schemas(conn, dst_ns):
        drop(conn, dst_ns, src_ns)
    repo = PostgresRepository(dsn, files, namespace=dst_ns)  # its own migrations: the same tables as the source's
    try:
        with conn.transaction():
            for t in GLOBAL_COPIED:
                cols = _columns(conn, src_ns, t)
                if cols != _columns(conn, dst_ns, t):
                    raise SystemExit(f"{t}: the columns of {src_ns} and {dst_ns} differ")
                names = ", ".join(store.q(c) for c in cols)
                conn.execute(f"INSERT INTO {store.q(dst_ns)}.{store.q(t)} ({names}) SELECT {names} FROM {store.q(src_ns)}.{store.q(t)}")
                for c in cols:
                    seq = conn.execute("SELECT pg_get_serial_sequence(%s, %s)", (f"{store.q(dst_ns)}.{store.q(t)}", c)).fetchone()[0]
                    if seq:
                        conn.execute(f"SELECT setval(%s, (SELECT coalesce(max({store.q(c)}), 0) + 1 FROM {store.q(dst_ns)}.{store.q(t)}), false)", (seq,))
        repo._load_units()
        users = {u.id: u for u in repo.people()}
        workspaces = {w.id: w for w in repo.workspaces()}
        new, wss = copy_people(users, workspaces, factor)
        copied = time.perf_counter()
        with repo.transaction():
            for u in new:
                repo.put_person(u)
            for w in wss.values():
                repo.put_workspace(w)
        written = time.perf_counter()
    finally:
        repo.close()
    analyze_s = store.analyze(conn, [dst_ns])
    res = {"namespace": dst_ns, "source": src_ns, "factor": factor, "people_before": len(users), "people_after": len(users) + len(new),
           "copies": len(new), "workspaces": len(wss), "units_shared": store.unit_schemas(conn, dst_ns) == store.unit_schemas(conn, src_ns),
           "counts": store.counts(conn, dst_ns), "bytes_own_schema": store.size_bytes(conn, [dst_ns]),
           "copy_tables_seconds": round(copied - t0, 3), "write_people_seconds": round(written - copied, 3), "analyze_seconds": analyze_s}
    conn.close()
    return res


# ── checks ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def check_copies_as_originals(world) -> dict:
    """Every copy is its original but for its id; in every workspace a copy holds its original's role, and the originals' entries are
    those of a world without copies (every member who is not a copy is an original's own entry)."""
    bad = []
    copies = [u for u in world.users if original_of(u)[1]]
    for c in copies:
        o = original_of(c)[0]
        if o not in world.users:
            bad.append({"copy": c, "what": "no original"})
            continue
        if replace(world.users[c], id=o) != world.users[o]:
            bad.append({"copy": c, "what": "attributes differ", "copy_user": repr(world.users[c]), "original": repr(world.users[o])})
    for wid, ws in world.workspaces.items():
        for m, role in ws.members.items():
            o, j = original_of(m)
            if j and ws.members.get(o) != role:
                bad.append({"copy": m, "workspace": wid, "what": f"role {role!r}, the original's is {ws.members.get(o)!r}"})
        for c in copies:
            o = original_of(c)[0]
            if o in ws.members and c not in ws.members:
                bad.append({"copy": c, "workspace": wid, "what": "the original is a member, the copy is not"})
    return {"copies": len(copies), "mismatches": len(bad), "first": bad[:10], "ok": not bad}


def check_originals(base_world, world, people=None) -> dict:
    """Every original person (of `base_world`, the x1 namespace) finds and opens the same documents at the same versions in `world`."""
    from .histories import same_access, visible_sets

    return same_access(visible_sets(base_world, people or sorted(base_world.users)), world)


def _strings(x, out: set) -> set:
    if isinstance(x, str):
        out.add(x)
    elif isinstance(x, dict):
        for k, v in x.items():
            _strings(k, out), _strings(v, out)
    elif isinstance(x, (list, tuple, set, frozenset)):
        for v in x:
            _strings(v, out)
    return out


def names_of(world, doc_id: str, machines: dict | None = None) -> tuple:
    """(every string that may name a person on the document: its owner, who it is opened to, every actor and every string of its history;
    the text of its workflow, where a `user` term names an address)."""
    doc = world.documents[doc_id]
    out = _strings(doc.timeline.entries, {doc.owner, *doc.invited, *(a for a in (doc.actors or ()) if a)})
    machines = {} if machines is None else machines
    m = doc.timeline.machine
    if id(m) not in machines:
        machines[id(m)] = (repr(m).lower(), m)
    return out, machines[id(m)][0]


def named_on(world, doc_id: str, person: str, names: tuple | None = None) -> bool:
    """Whether the document names the person: its owner, invited to it, anywhere in its history (an actor, a person chosen), or named
    by a `user` term of its workflow (the person's address in the workflow's text)."""
    strings, text = names_of(world, doc_id) if names is None else names
    return person in strings or f"{person}@example.test".lower() in text


def check_new_people(world, sample: int = 20, seed: int = 1, docs=None) -> dict:
    """For `sample` copies (seeded, spread over the originals), on every document (or `docs`), finding and opening: the oracle's answer
    equals the engine's for the copy, and the copy's answer equals its original's wherever the document does not name the original."""
    from .histories import _oracle_doc

    t = time.perf_counter()
    copies = sorted(u for u in world.users if original_of(u)[1])
    who = sorted(random.Random(seed).sample(copies, min(sample, len(copies))))
    policies: dict = {}
    machines: dict = {}
    compared = oracle_bad = unlike_bad = named_cells = differ_where_named = 0
    first: list = []
    for d in (docs or list(world.documents)):
        o = _oracle_doc(world, d, world.documents[d].timeline.entries, policies)
        names = names_of(world, d, machines)
        for c in who:
            orig = original_of(c)[0]
            named = named_on(world, d, orig, names)
            named_cells += named
            for find in (True, False):
                compared += 1
                engine = world.readable_version(d, c, for_search=find)
                oracle = o.access(c, find=find)
                theirs = world.readable_version(d, orig, for_search=find)
                if oracle != engine:
                    oracle_bad += 1
                    first.append({"doc": d, "copy": c, "find": find, "oracle": oracle, "engine": engine})
                if not named and engine != theirs:
                    unlike_bad += 1
                    first.append({"doc": d, "copy": c, "original": orig, "find": find, "copy_reads": engine, "original_reads": theirs})
                if named and engine != theirs:
                    differ_where_named += 1
    return {"copies_sampled": len(who), "documents": len(docs or world.documents), "answers_compared": compared, "oracle_mismatches": oracle_bad,
            "unlike_original_where_not_named": unlike_bad, "cells_naming_the_original": named_cells,
            "answers_differing_where_the_original_is_named": differ_where_named, "first": first[:10],
            "ok": not oracle_bad and not unlike_bad, "seconds": round(time.perf_counter() - t, 1)}


def check_people(base_world, world, sample: int = 20, seed: int = 1) -> dict:
    t = time.perf_counter()
    out = {"copies_as_originals": check_copies_as_originals(world), "originals_unchanged": check_originals(base_world, world),
           "new_people": check_new_people(world, sample, seed) if any(original_of(u)[1] for u in world.users) else {"ok": True, "copies_sampled": 0}}
    out["people"] = {"originals": sum(1 for u in world.users if not original_of(u)[1]), "copies": sum(1 for u in world.users if original_of(u)[1])}
    out["ok"] = all(v["ok"] for k, v in out.items() if isinstance(v, dict) and "ok" in v)
    out["seconds"] = round(time.perf_counter() - t, 1)
    return out


def unit_table_writes(conn, ns: str) -> dict:
    """Rows of the namespace's unit tables, and the tuples ever inserted, updated and deleted in them (pg_stat_user_tables)."""
    schemas = list(store.unit_schemas(conn, ns).values())
    ins, upd, dele = conn.execute("SELECT coalesce(sum(n_tup_ins), 0), coalesce(sum(n_tup_upd), 0), coalesce(sum(n_tup_del), 0) "
                                  "FROM pg_stat_user_tables WHERE schemaname = ANY(%s)", (schemas,)).fetchone()
    rows = store.counts(conn, ns)
    digest = conn.execute("SELECT md5(string_agg(d, ',' ORDER BY d)) FROM (" + " UNION ALL ".join(
        f"SELECT concat_ws('|', doc_id, workflow, owner, workspace, invited::text) AS d FROM {store.q(s)}.documents" for s in schemas) + ") x").fetchone()[0]
    return {"rows": sum(rows[t] for t in store.UNIT_TABLES), "inserted": int(ins), "updated": int(upd), "deleted": int(dele), "documents_digest": digest}


# ── the run ────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def people_run(a) -> dict:
    """One factor: its namespace (built unless it is there and --reuse), the checks, then the HTTP run of the original askers against it."""
    from . import collection, httpclient

    src = a.namespace
    dst = a.people_namespace or f"ppl{a.people_factor}"
    conn = store.connect(a.dsn)
    have = bool(store.namespace_schemas(conn, dst))
    conn.close()
    built = None
    if not (have and a.reuse):
        built = build_namespace(a.dsn, src, dst, a.files, a.people_factor)
        built["after_build"] = store.after_build(a.dsn, [dst], f"the people namespace {dst} (its own schema; its unit tables are {src}'s, not built)")
    base = collection.load(a.dsn, src, a.files)
    loaded = collection.load(a.dsn, dst, a.files)
    if len(loaded.world.users) != len(base.world.users) * a.people_factor:
        raise SystemExit(f"{dst} holds {len(loaded.world.users)} people, not {len(base.world.users)} x {a.people_factor}")
    checks = check_people(base.world, loaded.world, a.oracle_sample, a.seed)
    checks["load_seconds_direct"] = {"x1": base.seconds, dst: loaded.seconds}
    for x in (base, loaded):
        x.repo.close()
    del base, loaded
    a.namespace = dst
    a.test = "people"
    c = store.connect(a.dsn)
    writes_before = unit_table_writes(c, src)
    c.close()
    res = httpclient.http_run(a)
    time.sleep(11)  # a session's table statistics reach the shared counters within 10 s of its last statement
    c = store.connect(a.dsn)
    writes_after = unit_table_writes(c, src)
    c.close()
    delta = {k: writes_after[k] - writes_before[k] for k in writes_before if k != "documents_digest"}
    same = delta["rows"] == delta["inserted"] == delta["deleted"] == 0 and writes_after["documents_digest"] == writes_before["documents_digest"]
    res["people"] = {"factor": a.people_factor, "source_namespace": src, "namespace": dst, "built": built, "checks": checks,
                     "server_memory_after_load": {k: (v or {}).get("memory_after_load") for k, v in res.get("servers", {}).items()},
                     "sessions_issued": {k: (v or {}).get("sessions_issued") for k, v in res.get("servers", {}).items()},
                     "x1_unit_tables": {"before": writes_before, "after": writes_after, "change": delta, "content_unchanged": same,
                                        "note": "rows, inserted, updated and deleted tuples of the x1 collection's unit tables (shared by every "
                                                "factor's namespace) and a digest of their documents rows, before the run and after it. Each "
                                                "server's start (world_store.open_world, its first flush) writes every document's record again "
                                                "with the same values (PostgresRepository.put_document, INSERT ... ON CONFLICT DO UPDATE): "
                                                "one updated tuple per document per server, the content unchanged"}}
    if not same:
        res["failures"] = [{"what": "the run changed the x1 collection's unit tables", "change": delta}, *res["failures"]]
    if not checks["ok"]:
        res["failures"] = [{"what": "people check failed", **{k: v.get("first") for k, v in checks.items() if isinstance(v, dict) and not v.get("ok", True)}}, *res["failures"]]
    if not a.keep_namespace:
        c = store.connect(a.dsn)
        drop(c, dst, src)
        c.close()
        res["people"]["namespace_dropped"] = True
    return res


def add_arguments(s) -> None:
    from . import httpclient

    httpclient.add_arguments(s)
    s.add_argument("--people-factor", type=int, required=True, help="people x factor: 1, 3, 10, 30, 100")
    s.add_argument("--people-namespace", help="the factor's namespace (default ppl<factor>)")
    s.add_argument("--reuse", action="store_true", help="use the factor's namespace if it is there (default: build it again)")
    s.add_argument("--keep-namespace", action="store_true", help="keep the factor's namespace after the run (default: drop it)")
    s.add_argument("--oracle-sample", type=int, default=20, help="copies whose answers the oracle and their originals' answers are checked against")
