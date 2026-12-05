"""Cost against the rules of a workflow: the eight real workflows (part A) and test workflows written by a generator (part B).

What a rule is. A state's `access` is a list of rules; each rule is `who` (the people it is for), optionally `when` (the document's
choices it needs), `role`, `serve`, `find` and its own `guidance`. The first rule whose `when` holds and whose `who` covers the person
decides (`access.covering_rule`); a person no rule covers gets nothing under `default_access: deny`.

Where the rules are read. `World.visible` (src/docflow/stores/world.py), the visible-set stage of a search and of a list, makes one
plan per (workspace, workflow, state) per call (`access.plan_for`, src/docflow/access_control/access_policy_engine/access.py): a term
that reads only the person (`access.PERSON_ONLY`: `position`, `group`, `role`, `attr`, `user`, `anyone`, ...) is settled there
(`access._reduced`), and a rule that cannot cover the person is left out before any document is read. Per document,
`access.readable_version_planned` reads the rules the plan kept: `author`, `invited`, `unit` and `assigned` written out in the function
as single comparisons, any other term (`same`, ...) through `who._matches`. Everything else that decides for one document, the
guidance of a listed document and of each search hit and every open, goes through `access.covering_rule`, which reads every rule up to
the one that fits, whatever its terms. So the saving of person-only rules applies to the visible-set stage only.

Three kinds of rule (`--rule-kind`), the only difference between two runs of the same size; each rule k carries its own guidance
"Decided by rule <k> of state <s>.":
  person            `{ who: { position: p<k> } }`: settled once per plan. A person fits rule k when they hold the position `p<k>`.
  document-inlined  `{ who: { assigned: s<k> } }`: read on every document as a single comparison (`pid in assigned.get(slot)`). The
                    workflow's `create` declares the slots s1 .. sR (`from: anyone, min: 0`); every test document is created with the
                    people who fit rule k assigned to slot s<k>, the other slots left empty. A person fits rule k when assigned to s<k>.
                    (`unit`, `author` and `invited` cannot give R distinct rules that fit different people: each names one relation.)
  document-general  `{ who: { same: { r<k>: tag } } }`: read on every document through `who._matches`; every test document is made with
                    `tag: t`, and a person fits rule k when their attribute `r<k>` is `t`. `same` is a term the real workflows use (card 5).

Part B1 (`--part rules`): states `draft` and `review`; `review` has N rules (1, 3, 10, 30, 100). Part B2 (`--part states`): `draft`
and N states s1 .. sN (1, 3, 10, 30, 100), each with the same `--rules-per-state` rules (default 10); document i is in state
s((i mod N) + 1). `visible` makes one plan per occupied (workspace, workflow, state), so a small rise with the number of states is the
engine's behaviour and is reported as measured. From `draft` one action leads to each state, so every document's history is the same
length: its creation (with its attribute and slots) and one move. No loop.

The test documents: one per document of the x1 collection, `wf-<x1 id>`, at version 1, written by the engine's writer (creation and
move), owned by the test author, in one workspace and one unit; the passages of the newest version of its x1 document (text, pages,
vectors, word counts) are copied into the test unit in PostgreSQL and indexed by the repository's own statement (`_index_terms`). The
version's stored file is empty; opening and searching read the passages. These searches are not comparable with the x1 searches: a
test person sees all 1,280 documents or none, all in one unit; wf-none's searches rank nothing, so only its visible-set stage means
"every rule read".

The test people (`PEOPLE`): wf-first fits rule 1, wf-middle the middle rule ((N + 1) // 2), wf-last only the last rule, wf-both the first
and the last (the first decides), wf-none no rule (refused everything). Each asks the paper's questions: the first N entries of the
fixed list, every entry asked by each of the five, about the test document that carries the entry's document (`pairs_for`). wf-none
times the refused opens and not the allowed ones; the others the reverse (`channels_timed` per person in the summary).

Checks (`check_workflow`), for every test person: on every test document, finding, opening and the guidance from the engine equal the
oracle's (eval/evalkit/oracle, reading the same generated file) and the generator's expectation (the guidance of `expected_rule`,
version 1 if a rule fits, nothing otherwise); and the visible sets of the timed path, `World.visible` for finding and for opening,
equal the oracle's set exactly. In the run: the server's visible sets of every test person have the expected size (every document or
none), and every answer over HTTP, of the direct routes and of the agent tools, holds only documents the person may read, at version 1,
with the guidance of the expected rule (`answer_check`).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from . import store

NAME = "wftest"
TAG, VALUE = "tag", "t"
ORG, UNIT, WS = "wforg", "wftest", "wfws"
AUTHOR, APPROVER = "wf-author", "wf-approver"
PEOPLE = ("wf-first", "wf-middle", "wf-last", "wf-both", "wf-none")
PREFIX = "wf-"
KINDS = ("person", "document-inlined", "document-general")
WHERE = {
    "person": "settled once per (workspace, workflow, state) in World.visible by access.plan_for / access._reduced (access.PERSON_ONLY), "
              "src/docflow/access_control/access_policy_engine/access.py; per document only the kept rule is read",
    "document-inlined": "kept by access.plan_for and read on every document by access.readable_version_planned as a single comparison "
                        "(`assigned`), same file",
    "document-general": "kept by access.plan_for and read on every document by access.readable_version_planned through who._matches "
                        "(`same`), src/docflow/access_control/access_policy_engine/who.py",
}
NOTES = {
    "visible_set_only": "the person-only saving applies to the visible-set stage only: the guidance of a listed document and of each hit, and "
                        "every open, are decided by access.covering_rule, which reads every rule up to the one that fits whatever its terms; "
                        "list and open are expected to grow with the rules read before a fit in all three kinds",
    "states": "World.visible makes one plan per (workspace, workflow, state): a small rise with the number of occupied states is engine behaviour, "
              "reported as measured",
    "searches": "not comparable with the x1 searches: a test person sees all 1,280 documents or none, all in one unit; wf-none's searches rank "
                "nothing, so only its visible-set stage means every rule read",
}


def middle(n: int) -> int:
    return (n + 1) // 2


def fits(person: str, n: int) -> tuple[int, ...]:
    """The rules (1 .. n) the test person fits."""
    return {"wf-first": (1,), "wf-middle": (middle(n),), "wf-last": (n,), "wf-both": tuple(sorted({1, n})), "wf-none": ()}[person]


def expected_rule(person: str, n: int) -> int | None:
    f = fits(person, n)
    return min(f) if f else None


def guidance_text(state: str, k: int) -> str:
    return f"Decided by rule {k} of state {state}."


def states_of(part: str, n: int) -> list[str]:
    return ["review"] if part == "rules" else [f"s{i}" for i in range(1, n + 1)]


def rules_of(part: str, n: int, rules_per_state: int = 10) -> int:
    return n if part == "rules" else rules_per_state


def who_of(kind: str, k: int) -> str:
    return {"person": f"{{ position: p{k} }}", "document-inlined": f"{{ assigned: s{k} }}", "document-general": f"{{ same: {{ r{k}: {TAG} }} }}"}[kind]


def person_fields(kind: str, rules: tuple[int, ...]) -> dict:
    """What a test person who fits `rules` holds: positions p<k> (person), attributes r<k> = t (document-general); nothing for
    document-inlined (they are assigned to the slots on each document)."""
    if kind == "person":
        return {"positions": tuple(f"p{k}" for k in rules)}
    if kind == "document-general":
        return {"attrs": {f"r{k}": VALUE for k in rules}}
    return {}


def slots_given(kind: str, r: int) -> dict:
    """document-inlined: who each document assigns to each slot (the people who fit that rule); only the slots someone fits."""
    if kind != "document-inlined":
        return {}
    out: dict = {}
    for p in PEOPLE:
        for k in fits(p, r):
            out.setdefault(f"s{k}", []).append(p)
    return out


def generate(part: str, n: int, rules_per_state: int = 10, order=None, kind: str = "document-general") -> str:
    """The workflow file of part B1 (`rules`: one state with n rules) or B2 (`states`: n states of `rules_per_state` rules), rules of
    `kind`. `order` (a list of rule numbers) writes the rules of every state in that order (a test's way to swap them); default 1 .. R."""
    if part not in ("rules", "states") or n < 1:
        raise ValueError("part is rules or states, n is 1 or more")
    if kind not in KINDS:
        raise ValueError(f"the rule kind is one of {KINDS}")
    states = states_of(part, n)
    r = rules_of(part, n, rules_per_state)
    order = list(order or range(1, r + 1))
    lines = [f"# Test workflow, part {'B1' if part == 'rules' else 'B2'}: {len(states)} state(s) after draft, {r} rule(s) of kind {kind} in each.",
             f"name: Test workflow {part} {n} {kind}", "initial: draft", "default_access: deny", "", "attributes:", f"  {TAG}: {{ values: [{VALUE}] }}",
             "", "create:", "  by: { position: writer }", f"  set: [{TAG}]"]
    if kind == "document-inlined":
        lines += ["  assign:"] + [f"    s{k}: {{ from: anyone, min: 0 }}" for k in range(1, r + 1)]
    lines += ["", "states:", "  draft:", '    guidance: "Draft."', "    access:", "      - { who: author, serve: latest, find: latest }", "    on:"]
    lines += [f"      move_{s}: {{ to: {s}, by: author }}" for s in states]
    for s in states:
        lines += ["", f"  {s}:", f'    guidance: "State {s}."', "    access:"]
        lines += [f'      - {{ who: {who_of(kind, k)}, serve: latest, find: latest, guidance: "{guidance_text(s, k)}" }}' for k in order]
        lines += ["    on: {}"]
    return "\n".join(lines) + "\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def state_of_document(part: str, n: int, i: int) -> str:
    return states_of(part, n)[i % len(states_of(part, n))]


def test_world(text: str, part: str, n: int, doc_ids: list[str], rules_per_state: int = 10, kind: str = "document-general"):
    """The test world in memory: the workflow released, the author, the approver and the five test people, one workspace, and one test
    document per id of `doc_ids` (`wf-<id>`), created by the author with `tag: t` (and, document-inlined, its slots) and moved to its state."""
    from docflow import Machine
    from docflow.stores.world import World
    from docflow.stores.world_store import release_all_first_versions

    r = rules_of(part, n, rules_per_state)
    world = World({NAME: Machine.from_text(text)})
    world.set_release_rights(release_by="anyone", approve_by="anyone")
    world.add_org(ORG)
    world.add_user(AUTHOR, ORG, unit=UNIT, positions=("writer",))
    world.add_user(APPROVER, ORG, unit=UNIT)
    for p in PEOPLE:
        world.add_user(p, ORG, unit=UNIT, **person_fields(kind, fits(p, r)))
    world.add_workspace(WS, ORG, members={AUTHOR: "editor", APPROVER: "viewer", **{p: "viewer" for p in PEOPLE}})
    release_all_first_versions(world, by=AUTHOR, approved_by=APPROVER)
    slots = slots_given(kind, r)
    for i, d in enumerate(doc_ids):
        tid = PREFIX + d
        world.add_document(tid, WS, AUTHOR, NAME, version=1, attrs={TAG: VALUE}, assign={k: list(v) for k, v in slots.items()} or None)
        world.act(tid, AUTHOR, f"move_{state_of_document(part, n, i)}")
    return world


# ── in PostgreSQL ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def build_namespace(dsn: str, src_ns: str, dst_ns: str, files, part: str, n: int, workflow_dir, rules_per_state: int = 10, kind: str = "document-general") -> dict:
    """Writes the generated workflow file to `workflow_dir` and the test collection to the namespace `dst_ns` (replaced if it is there):
    the world by the engine's writer, then the passages of each x1 document's newest version copied in SQL and indexed."""
    from docflow.stores.postgres_repository import PostgresRepository
    from docflow.stores.world_store import Writer

    from . import collection

    t0 = time.perf_counter()
    text = generate(part, n, rules_per_state, kind=kind)
    path = Path(workflow_dir) / f"{NAME}.yml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    src = collection.load(dsn, src_ns, files)
    newest = {d: doc.timeline.version for d, doc in src.world.documents.items()}
    src.repo.close()
    world = test_world(text, part, n, list(newest), rules_per_state, kind)
    conn = store.connect(dsn)
    if dst_ns == src_ns or dst_ns.startswith("union"):
        raise SystemExit(f"{dst_ns} is not a test namespace")
    store.drop_namespace(conn, dst_ns)
    repo = PostgresRepository(dsn, files, namespace=dst_ns)
    try:
        Writer(repo, lambda doc_id, version: []).sync(world)
        written = time.perf_counter()
        q = store.q
        dst = q(store.unit_schemas(conn, dst_ns)[UNIT])
        src_units = store.unit_schemas(conn, src_ns)
        unit_of = dict(conn.execute(f"SELECT doc_id, unit FROM {q(src_ns)}.document_units").fetchall())
        docs = list(newest)
        conn.execute("DROP TABLE IF EXISTS wf_newest")
        conn.execute("CREATE TEMP TABLE wf_newest (doc_id text PRIMARY KEY, version int NOT NULL, place int NOT NULL, unit text NOT NULL)")
        conn.execute("INSERT INTO wf_newest SELECT * FROM unnest(%s::text[], %s::int[], %s::int[], %s::text[])",
                     (docs, [newest[d] for d in docs], list(range(len(docs))), [unit_of[d] for d in docs]))
        with conn.transaction():
            for unit in sorted(set(unit_of[d] for d in docs)):
                s = q(src_units[unit])
                conn.execute(f"INSERT INTO {dst}.chunks (doc_id, version, seq, pages, breadcrumb, content, embedding) "
                             f"SELECT %s || c.doc_id, 1, c.seq, c.pages, c.breadcrumb, c.content, c.embedding FROM {s}.chunks c "
                             f"JOIN wf_newest n USING (doc_id, version) WHERE n.unit = %s ORDER BY n.place, c.row_no", (PREFIX, unit))
                conn.execute(f"INSERT INTO {dst}.chunk_words (doc_id, version, seq, n_words, words) SELECT %s || w.doc_id, 1, w.seq, w.n_words, w.words "
                             f"FROM {s}.chunk_words w JOIN wf_newest n USING (doc_id, version) WHERE n.unit = %s", (PREFIX, unit))
            repo._index_terms(UNIT, [PREFIX + d for d in docs], [1] * len(docs), conn=conn)
        copied = time.perf_counter()
        want = sum(int(conn.execute(f"SELECT count(*) FROM {q(src_units[u])}.chunks c JOIN wf_newest n USING (doc_id, version) WHERE n.unit = %s", (u,)).fetchone()[0])
                   for u in sorted(set(unit_of.values())))
        have = int(conn.execute(f"SELECT count(*) FROM {dst}.chunks").fetchone()[0])
    finally:
        repo.close()
    analyze_s = store.analyze(conn, store.namespace_schemas(conn, dst_ns))
    res = {"namespace": dst_ns, "part": part, "n": n, "rule_kind": kind, "states": len(states_of(part, n)), "rules_per_state": rules_of(part, n, rules_per_state),
           "workflow_file": str(path), "documents": len(world.documents), "passages": have, "passages_of_the_x1_newest_versions": want,
           "passages_complete": have == want, "history_entries_per_document": sorted({len(d.timeline.entries) for d in world.documents.values()}),
           "counts": store.counts(conn, dst_ns), "bytes": store.size_bytes(conn, store.namespace_schemas(conn, dst_ns)),
           "write_seconds": round(written - t0, 3), "copy_passages_seconds": round(copied - written, 3), "analyze_seconds": analyze_s}
    conn.close()
    return res


# ── checks ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def check_workflow(world, path, part: str, n: int, rules_per_state: int = 10, docs=None) -> dict:
    """The oracle, reading the workflow file `path`, against the engine on every test document (or `docs`) for every test person; and
    both against the generator's expectation (the guidance of the expected rule; version 1 or nothing)."""
    from evalkit.oracle import Cast, Doc, Person, load_policy

    t = time.perf_counter()
    r = rules_of(part, n, rules_per_state)
    policy = load_policy(path)
    cast = Cast({u.id: Person(u.id, u.org, u.unit, tuple(u.groups), tuple(u.positions), dict(u.attrs), bool(u.org_admin)) for u in world.users.values()})
    compared = oracle_bad = expect_bad = 0
    first: list = []
    per_person = {p: {"documents_found": 0, "documents_opened": 0} for p in PEOPLE}
    oracle_sets = {p: ({}, {}) for p in PEOPLE}  # the oracle's (finding, opening) per document
    for d in (docs or list(world.documents)):
        doc = world.documents[d]
        ws = world.workspaces[doc.workspace]
        o = Doc(policy, cast, {"members": dict(ws.members), "group_roles": dict(ws.group_roles)}, ws.org, d, doc.owner, doc.invited)
        o.unit = world.unit_of(doc)
        o.entries = [tuple(tuple(x) if isinstance(x, list) else x for x in e) for e in doc.timeline.entries]
        state = doc.timeline.state
        for p in PEOPLE:
            k = expected_rule(p, r)
            want_guidance = guidance_text(state, k) if k else None
            want_version = 1 if k else None
            got = {"find": world.readable_version(d, p, for_search=True), "open": world.readable_version(d, p, for_search=False),
                   "guidance": world.guidance(d, p) if k else None}
            ora = {"find": o.access(p, find=True), "open": o.access(p, find=False), "guidance": o.guidance(p) if k else None}
            compared += 1
            per_person[p]["documents_found"] += got["find"] is not None
            per_person[p]["documents_opened"] += got["open"] is not None
            if got != ora:
                oracle_bad += 1
                first.append({"doc": d, "person": p, "engine": got, "oracle": ora})
            if got != {"find": want_version, "open": want_version, "guidance": want_guidance}:
                expect_bad += 1
                first.append({"doc": d, "person": p, "engine": got, "expected_rule": k, "expected_guidance": want_guidance})
        for p in PEOPLE:
            oracle_sets[p][0][d], oracle_sets[p][1][d] = o.access(p, find=True), o.access(p, find=False)
    # the timed path: World.visible (the plan per workspace and state, the rules read per document) against the oracle's sets
    visible_bad = []
    for p in PEOPLE:
        for find, mine in ((True, 0), (False, 1)):
            want = {d: v for d, v in oracle_sets[p][mine].items() if v is not None}
            got = world.visible(p, for_search=find)
            if docs is not None:
                got = {d: v for d, v in got.items() if d in set(docs)}
            if got != want:
                visible_bad.append({"person": p, "find": find, "visible": len(got), "oracle": len(want),
                                    "differ": sorted(set(got.items()) ^ set(want.items()))[:3]})
    first += visible_bad
    return {"part": part, "n": n, "rules_per_state": r, "documents": len(docs or world.documents), "people": list(PEOPLE),
            "expected_rule": {p: expected_rule(p, r) for p in PEOPLE}, "per_person": per_person, "cells_compared": compared,
            "oracle_mismatches": oracle_bad, "unexpected_answers": expect_bad, "visible_set_mismatches": len(visible_bad), "first": first[:10],
            "ok": not oracle_bad and not expect_bad and not visible_bad, "seconds": round(time.perf_counter() - t, 1)}


def answer_check(part: str, n: int, rules_per_state: int = 10):
    """For the HTTP client, every channel (the direct routes and the agent tools): why an answer is wrong for the asker, or None. A
    person no rule fits must be given no document at all; any other person only test documents, at version 1, each with the guidance of
    the person's expected rule."""
    r = rules_of(part, n, rules_per_state)

    def check(asker: str, channel: str, resp) -> str | None:
        if asker not in PEOPLE or not resp.body:
            return None
        try:
            body = json.loads(resp.body)
        except ValueError:
            return f"not JSON (status {resp.status})" if resp.status == 200 else None
        if resp.status != 200 or not isinstance(body, dict):
            return None
        items = body["hits"] if "hits" in body else body["documents"] if "documents" in body else [body] if "id" in body else []
        k = expected_rule(asker, r)
        if k is None:
            return f"a person no rule fits was given {len(items)} document(s): {[x.get('id') for x in items[:2]]}" if items else None
        bad = [(x.get("id"), x.get("version"), x.get("guidance")) for x in items
               if not str(x.get("id", "")).startswith(PREFIX) or x.get("version") != 1 or x.get("guidance") != guidance_text(x.get("state"), k)]
        return f"not a test document at version 1 with the guidance of rule {k}: {bad[:2]}" if bad else None

    return check


# ── pairs and the run ──────────────────────────────────────────────────────────────────────────────────────────────────────

def pairs_for(x1_pairs: dict, questions: int) -> dict:
    """The first `questions` entries of the fixed list, each asked by every test person (entry by entry), about the test document of
    the entry's document: opened by the people a rule fits, refused to wf-none."""
    out = []
    for e in x1_pairs["pairs"][:questions]:
        doc = PREFIX + (e.get("open_doc") or e["target"])
        for p in PEOPLE:
            sees = p != "wf-none"
            out.append({"workflow": NAME, "question": e["question"], "asker": p, "target": doc, "x1_entry": e["asker"] + "|" + e["question"],
                        "open_doc": doc if sees else None, "hidden_doc": None if sees else doc})
    return {"pairs": out, "questions": questions, "people": list(PEOPLE), "from": x1_pairs.get("selected_on")}


def workflow_run(a) -> dict:
    """One size of part B: the generated workflow and test collection (built unless --reuse), the checks, the HTTP run of the five test
    people (no reference: the comparison is not run in this test), and the summary per person."""
    from . import collection, httpclient, run as run_mod

    src = a.namespace
    dst = a.workflow_namespace or f"wf{a.part[0]}{dict(zip(KINDS, 'pig'))[a.rule_kind]}{a.n}"
    wdir = Path(a.run_dir) / "workflow"
    conn = store.connect(a.dsn)
    have = bool(store.namespace_schemas(conn, dst))
    conn.close()
    built = None
    if not (have and a.reuse):
        built = build_namespace(a.dsn, src, dst, a.files, a.part, a.n, wdir, a.rules_per_state, a.rule_kind)
        c = store.connect(a.dsn)
        schemas = store.namespace_schemas(c, dst)
        c.close()
        built["after_build"] = store.after_build(a.dsn, schemas, f"the workflow namespace {dst}")
    loaded = collection.load(a.dsn, dst, a.files)
    held_text, held_sha = loaded.repo.workflows()[NAME]
    file_text = (wdir / f"{NAME}.yml").read_text() if (wdir / f"{NAME}.yml").exists() else None
    wanted = generate(a.part, a.n, a.rules_per_state, kind=a.rule_kind)
    if not held_text == file_text == wanted:
        raise SystemExit(f"{dst}: the workflow the database holds ({held_sha[:12]}) is not the generated file for --part {a.part} --n {a.n} "
                         f"--rule-kind {a.rule_kind} ({sha256_text(wanted)[:12]}) or not the file in {wdir}: build it again (no --reuse)")
    checks = check_workflow(loaded.world, wdir / f"{NAME}.yml", a.part, a.n, a.rules_per_state)
    loaded.repo.close()
    pairs_file = Path(a.run_dir) / "pairs_workflow.json"
    pairs_file.write_text(json.dumps(pairs_for(json.loads(Path(a.pairs).read_text()), a.questions)))
    a.pairs, a.start, a.end = str(pairs_file), 0, a.questions * len(PEOPLE)
    a.namespace, a.test, a.reference, a.workflow_dir = dst, "workflows", "none", str(wdir)
    a.answer_check = answer_check(a.part, a.n, a.rules_per_state)
    res = mark_reference_not_run(httpclient.http_run(a))
    r = rules_of(a.part, a.n, a.rules_per_state)
    server = json.loads((Path(a.run_dir) / f"server_{a.port}.json").read_text())
    sizes = {p: {"find": len(v["find"]), "open": len(v["open"])} for p, v in (server.get("visible") or {}).items()}
    docs = res["collection"]["documents"]
    sizes_bad = {p: sizes.get(p) for p in PEOPLE if sizes.get(p) != ({"find": docs, "open": docs} if expected_rule(p, r) else {"find": 0, "open": 0})}
    res["workflow"] = {"part": a.part, "n": a.n, "rule_kind": a.rule_kind, "where_the_rules_are_read": WHERE[a.rule_kind], "notes": NOTES,
                       "states": len(states_of(a.part, a.n)), "rules_per_state": r, "namespace": dst, "source_namespace": src, "built": built,
                       "checks": checks, "server_visible_sizes": sizes, "server_visible_sizes_ok": not sizes_bad,
                       "file": wanted, "file_sha256": sha256_text(wanted), "database_sha256": held_sha}
    res["per_person"] = {p: run_mod.summarise([row for row in res["per_pair"] if row["asker"] == p], res["settings"]["channels"],
                                              res["collection"]["documents"], None, httpclient.HTTP_STAGES, instrumented=set(res["settings"]["channels"]))
                         for p in PEOPLE}
    res["report"] = report(res, r)
    if not checks["ok"]:
        res["failures"] = [{"what": "workflow check failed", "first": checks["first"]}, *res["failures"]]
    if sizes_bad:
        res["failures"] = [{"what": "the server's visible sets of a test person do not have the expected size", "sizes": sizes_bad}, *res["failures"]]
    if not a.keep_namespace:
        c = store.connect(a.dsn)
        store.drop_namespace(c, dst)
        c.close()
        res["workflow"]["namespace_dropped"] = True
    return res


REFERENCE_NOT_RUN = "reference: not run in this test, by design"


def mark_reference_not_run(res: dict) -> dict:
    """The fair comparison is not run in the workflow test: its size check says so instead of a check passed with nothing checked."""
    checks = res.get("size_checks") or {}
    if "reference_equals_normal" in checks:
        checks["reference_equals_normal"] = {"run": False, "note": REFERENCE_NOT_RUN}
    res["settings"]["reference"] = REFERENCE_NOT_RUN
    return res


def report(res: dict, r: int) -> dict:
    """Per test person: the rule that decides, the channels the person times, the visible-set stage of the searches and of list, and the
    whole-request times of list and open (median ms, with the 95% interval)."""
    def cell(s, ch, k):
        m = (s.get(ch) or {}).get(k)
        return None if not m else {"median": m["median"], "ci95": m.get("median_ci95")}

    out = {}
    for p in PEOPLE:
        s = res["per_person"][p]
        timed = sorted({c for row in res["per_pair"] if row["asker"] == p for c in row["channels_timed"]})
        opened = "open" if "open" in timed else "open_refused"
        out[p] = {"decided_by_rule": expected_rule(p, r), "rules_read_before_a_fit": expected_rule(p, r) or r, "channels_timed": timed,
                  "visible_set_keyword_ms": cell(s, "keyword", "a_visible"), "visible_set_list_ms": cell(s, "list", "a_visible"),
                  "list_request_ms": cell(s, "list", "e_request"), f"{opened}_request_ms": cell(s, opened, "e_request")}
    return out


def add_arguments(s) -> None:
    from . import httpclient

    httpclient.add_arguments(s)
    s.add_argument("--part", choices=("rules", "states"), required=True, help="rules: B1, one state with N rules; states: B2, N states")
    s.add_argument("--n", type=int, required=True, help="rules (B1) or states (B2): 1, 3, 10, 30, 100")
    s.add_argument("--rules-per-state", type=int, default=10, help="B2: the rules of every state (default 10)")
    s.add_argument("--rule-kind", choices=KINDS, default="document-general",
                   help="person: settled once per workspace and state (position); document-inlined: read per document as one comparison "
                        "(assigned); document-general: read per document through who._matches (same); default document-general")
    s.add_argument("--questions", type=int, default=120, help="the first N entries of the fixed list, each asked by the five test people")
    s.add_argument("--workflow-namespace", help="default wf<r|s><n>")
    s.add_argument("--reuse", action="store_true")
    s.add_argument("--keep-namespace", action="store_true")


# ── part A: the eight real workflows ───────────────────────────────────────────────────────────────────────────────────────

def real_rules(world) -> dict:
    """For each real workflow: its states and the number of access rules in each (and the kinds of `who` term they use)."""
    from docflow.access_control.access_policy_engine.access import PERSON_ONLY

    def person_only(term) -> bool:
        return term.kind in PERSON_ONLY or (term.kind == "all" and all(person_only(p) for p in term.parts))

    out = {}
    for name, m in sorted(world.workflows.items()):
        states = {}
        for st in sorted(set(m.states) | set(m.access)):
            rules = m.access_rules(st)
            kinds = sorted({t.kind for r in rules for t in (r.who or ())} | ({"when"} if any(r.when for r in rules) else set()))
            settled = sum(1 for r in rules if not r.when and all(person_only(t) for t in (r.who or ())))
            states[st] = {"rules": len(rules), "person_only": settled, "per_document": len(rules) - settled, "terms": kinds}
        counts = [v["rules"] for v in states.values()]
        out[name] = {"states": len(states), "rules_per_state": states, "rules_min": min(counts), "rules_max": max(counts), "rules_total": sum(counts),
                     "person_only_total": sum(v["person_only"] for v in states.values()), "per_document_total": sum(v["per_document"] for v in states.values())}
    return out


def part_a(run_files: list[str], world) -> dict:
    """The times of an x1 run (HTTP) grouped by the workflow of each pair's document, with the rules per state of each workflow."""
    from . import httpclient, run as run_mod
    from .records import load as load_records

    rows, channels, documents = [], None, None
    for f in run_files:
        p = Path(f)
        r = httpclient.finish(load_records(str(p) + ".records.jsonl")) if p.with_name(p.name + ".records.jsonl").exists() else json.loads(p.read_text())
        rows += r["per_pair"]
        channels = channels or r["settings"]["channels"]
        documents = documents or r["collection"]["documents"]
    rules = real_rules(world)
    by = {}
    for name in sorted({row["workflow"] for row in rows}):
        mine = [row for row in rows if row["workflow"] == name]
        summary = run_mod.summarise(mine, channels, documents, None, httpclient.HTTP_STAGES, instrumented=set(channels))
        by[name] = {"pairs": len(mine), "askers": len({row["asker"] for row in mine}), "rules": rules.get(name),
                    "median_ms": {ch: {k: v.get("median") for k, v in m.items() if isinstance(v, dict) and "median" in v} for ch, m in summary.items() if ch in channels},
                    "summary": summary}
    return {"runs": run_files, "documents": documents, "channels": channels, "workflows": by, "rules": rules, "caveat": CAVEAT,
            "note": "each pair is placed by the workflow of its document (the question's target); searches and list read every document the "
                    "asker may see, of every workflow, so their times are those of the askers of that workflow's questions"}


CAVEAT = ("Each pair is placed by the workflow of its target document (the question's document). Only open is truly per workflow: it decides "
          "that one document. The visible-set columns describe the asker: a search or a list decides every document the asker may see, of "
          "every workflow. Rules per state are split into person-only rules (settled once per workspace and state by access.plan_for) and "
          "rules read on every document (a term that reads the document, or a `when`).")


def part_a_markdown(res: dict) -> str:
    chs = [c for c in ("keyword", "vector", "hybrid", "list", "open") if c in res["channels"]]
    head = ("| workflow (of the target document) | states | rules per state (min-max, total) | of them person-only / per document | pairs | "
            + " | ".join(f"{c} visible set (asker) ms | {c} request ms" if c != "open" else "open request ms (this workflow)" for c in chs) + " |")
    lines = [CAVEAT, "", head, "|" + "---|" * (head.count("|") - 1)]
    for name, w in res["workflows"].items():
        r = w["rules"] or {}
        cells = []
        for c in chs:
            m = w["median_ms"].get(c, {})
            if c != "open":
                cells.append(f"{m.get('a_visible', float('nan')):.3f}")
            cells.append(f"{m.get('e_request', float('nan')):.3f}")
        lines.append(f"| {name} | {r.get('states')} | {r.get('rules_min')}-{r.get('rules_max')}, {r.get('rules_total')} | "
                     f"{r.get('person_only_total')} / {r.get('per_document_total')} | {w['pairs']} | " + " | ".join(cells) + " |")
    lines += ["", "Rules per state (all; person-only + per document; the terms used):", ""]
    for name, r in res["rules"].items():
        lines.append(f"- {name}: " + ", ".join(f"{s} {v['rules']} ({v['person_only']} + {v['per_document']}; {'/'.join(v['terms'])})" for s, v in r["rules_per_state"].items()))
    return "\n".join(lines) + "\n"
