"""One repository of every E5 world, grown with generated documents: the data of the scalability tests.

The eight E5 worlds (strong_filter.WORLDS: the seven placed-document worlds and the regulations) are put into ONE engine World that
registers all eight workflows, as StateGate keeps a ministry's documents: each world's organizations, people, workspaces and
documents. A person or workspace held by two worlds must be the same in both (the same organization, unit, groups, positions and
attributes; the same members and group roles), a document id must not repeat across worlds, and a workflow held by two worlds must be
read from the same text; otherwise the build stops. Each document keeps its history, invited people, unit, and the released
version and actor of every history entry.

Size x k adds, for each document of every world, its siblings 1 .. k-1 (evalkit.scaling.growth): the siblings of ONE allocation over
the templates of every world, the same allocation strong_filter draws (strong_filter.templates_of, growth.siblings_all; its digest,
growth.allocation_digest, is recorded). A sibling is a document of its own id (<template>+<j>) that takes from its template the
workspace, owner, workflow, history, invited people, unit and the released version and actor of each history entry, so whoever may
read the template reads the sibling at the same version; its text and vectors are those of its pool document, and a signature its
history keeps names the digest of its own text of that version (`sign_own_texts`). x1 opens no pool.

Checks, each of which stops the build: every person's visible versions in the union (opening and finding) are those the documents'
own worlds give them when asked with the union's whole cast, with each sibling read as its template (growth.readable_at); the
(person, document) pairs a world gives people outside its own cast are counted per world; the world loaded back from PostgreSQL
(world_store.load_world) equals the built world in its workflows, organizations, people, workspaces, documents (history, version,
state, invited people, owner, workspace, unit, the released version and actor of each entry), release rights, and every person's
visible versions.

The world is written to PostgreSQL through the engine's Writer, a batch of documents per transaction, every version with its
passages and stored vectors (a world document's from its corpus, a sibling's from the pool); the union makes and approves the first
release of every workflow before it is written, and the build stops unless the repository then holds, per workflow, the world's
number of documents and versions (none may be 0). The written namespace is described by
`db_digest` (rows and an md5 of the rows of every table of the namespace and its unit schemas, and the sha256 of every version
file) and the loaded world by `world_digest`; a restored snapshot must give both again (`verify`).

    python -m evalkit.scaling.union build --size K --namespace NS --files DIR --out BUILD.json [--pool DIR] [--batch N] [--manifest DIR]
                                                         (--manifest: the oracle's manifest of the generated documents, write_manifest)
    python -m evalkit.scaling.union verify --build BUILD.json --namespace NS --files DIR     a restored copy against its build
    python -m evalkit.scaling.union digest --namespace NS --files DIR                         the digests of a namespace, printed
"""
from __future__ import annotations

import hashlib
import numpy as np
import json
import os
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from docflow.stores.documents import Document
from docflow.stores.repository import PassageIn
from docflow.stores.state_history import Timeline
from docflow.stores.world import World, _Dirty
from docflow.stores.world_store import Writer, load_world, release_all_first_versions, versions_of
from evalkit.scaling import growth
from evalkit.scaling import strong_filter as S
from evalkit.scaling.union_ids import QUALIFIER, Ids, UnionIdError, conflicts  # noqa: F401  (QUALIFIER: the rule, named in the build record)

WORLDS = S.WORLDS
RELEASE_BY = APPROVE_BY = "anyone"  # the release rights of the union world, given again when it is loaded back
BATCH = 500  # documents written per transaction


class UnionError(Exception):
    """The worlds cannot be put together, or a check of the union failed."""


@dataclass
class Built:
    """The union world of one size and what it was built from."""
    world: World
    size: int
    world_of_doc: dict  # document id -> the world it comes from (a sibling: its template's)
    template: dict  # document id -> the world document whose access it takes (itself for a world document)
    siblings: dict  # world -> [growth.Sibling]
    allocation_digest: str | None
    sources: dict = field(repr=False, default_factory=dict)  # world -> the source world (E5World or alike)
    pool: object = field(repr=False, default=None)
    _passages: dict = field(repr=False, default_factory=dict)  # (world document id, version) -> [(Passage, vector index)]
    ids: object = field(repr=False, default=None)  # Ids: the union's ids of each world's people and workspaces

    def person_id(self, world: str, pid: str) -> str:
        """The union id of a person of `world` (an asker of that world's question pairs)."""
        return self.ids.person(world, pid)

    def passages_for(self, doc_id: str, version: int):
        """The passages of one version, with their stored vectors, as the Writer takes them (None: no text of that version)."""
        t = self.template[doc_id]
        if t == doc_id:
            found = self._passages.get((doc_id, version))
            if not found:
                return None
            vecs = self.sources[self.world_of_doc[doc_id]].vectors
            return [PassageIn(p.seq, tuple(p.pages), p.breadcrumb, p.content, tuple(float(x) for x in vecs[i])) for p, i in found]
        sib = self._sibling[doc_id]
        if not 1 <= version <= sib.versions:
            return None
        rows = self.pool.rows_of(sib.pool_doc, version)
        texts, vecs = self.pool.texts(rows), self.pool.vectors(rows)
        return [PassageIn(seq, (0, 0), crumb, content, tuple(float(x) for x in v)) for seq, ((crumb, content), v) in enumerate(zip(texts, vecs))]

    def texts(self, doc_id: str, version: int):
        """The text of one version as the engine reads it for a signature: a world document's from its own world, a sibling's from the
        pool (its passages' contents in order)."""
        if doc_id not in self.template:
            return None
        if self.template[doc_id] == doc_id:
            return self.sources[self.world_of_doc[doc_id]].world.texts(doc_id, version)
        found = self.passages_for(doc_id, version)
        return None if found is None else [p.content for p in found]

    @property
    def _sibling(self) -> dict:
        if not hasattr(self, "_sib_by_id"):
            self._sib_by_id = {x.id: x for xs in self.siblings.values() for x in xs}
        return self._sib_by_id


def sources(names=WORLDS) -> dict:
    """The E5 worlds, built in this process as strong_filter builds them (strong_filter.world_of)."""
    return {n: S.world_of(n) for n in names}


def allocation(worlds: dict, pool, k: int, meta: dict | None = None) -> tuple[dict, str | None, dict]:
    """(siblings {world: [Sibling]}, allocation digest, templates) of size x k: the templates of every world as strong_filter makes
    them (strong_filter.unit_ids, strong_filter.templates_of), one allocation over all of them (growth.siblings_all), checked as
    strong_filter checks it (strong_filter.check_siblings). x1 opens no pool: no siblings, no digest."""
    owner = S.owners(worlds)
    if k == 1:
        return {}, None, {}
    if pool is None:
        raise UnionError(f"size x{k} needs the generated pool")
    if k > pool.k_max:
        raise UnionError(f"size x{k} asked for, the pool serves up to x{pool.k_max} (MANIFEST.json)")
    templates = S.templates_of(worlds, S.unit_ids(worlds), meta)
    digest = growth.allocation_digest(templates, pool)
    sibs = S.check_siblings(growth.siblings_all(templates, pool, k), owner)
    return sibs, digest, templates


def assemble(worlds: dict, sibs: dict) -> tuple[World, dict, dict, Ids]:
    """The union World (no store), with every world's documents and their siblings: (world, world_of_doc, template, ids)."""
    registry, from_world = {}, {}
    for name, w in worlds.items():
        for n in w.world.workflows:
            m = w.world.workflows[n]
            if n in registry:
                if registry[n].source != m.source:
                    raise UnionError(f"workflow {n!r} is read from different texts in {from_world[n]} and {name}")
                continue
            registry[n], from_world[n] = m, name
    ids = Ids(*conflicts(worlds))
    u = World(registry)
    for name, w in worlds.items():
        u.orgs |= set(w.world.orgs)
        for pid, user in w.world.users.items():
            uid = ids.person(name, pid)
            if uid in u.users and u.users[uid] != replace(user, id=uid):
                raise UnionError(f"person {uid!r} is held twice with different records")
            u.users[uid] = replace(user, id=uid, attrs=dict(user.attrs))
        for wid, ws in w.world.workspaces.items():
            k = ids.workspace(name, wid)
            mapped = replace(ws, id=k, members={ids.person(name, p): r for p, r in ws.members.items()}, group_roles=dict(ws.group_roles))
            if k in u.workspaces and u.workspaces[k] != mapped:
                raise UnionError(f"workspace {k!r} is held twice with different records")
            u.workspaces[k] = mapped
    world_of_doc, template = {}, {}

    def put(doc_id: str, t: Document, name: str, of: str) -> None:
        if doc_id in u.documents:
            raise UnionError(f"document {doc_id!r} of {name} is already a document of {world_of_doc[doc_id]}")
        entries = tuple(ids.entry(name, e) for e in t.timeline.entries)
        timeline = t.timeline if t.timeline.machine is registry[t.workflow] and entries == t.timeline.entries else Timeline(registry[t.workflow], entries)
        u.documents[doc_id] = Document(doc_id, ids.workspace(name, t.workspace), ids.person(name, t.owner), t.workflow, timeline,
                                       {ids.person(name, p) for p in t.invited}, list(t.shas), [ids.person(name, a) for a in t.actors],
                                       t.unit)
        world_of_doc[doc_id], template[doc_id] = name, of

    for name, w in worlds.items():
        for d, doc in w.base.items():
            put(d, doc, name, d)
    for name, xs in sibs.items():
        base = worlds[name].base
        for x in xs:
            put(x.id, base[x.template], name, x.template)
    u.set_release_rights(release_by=RELEASE_BY, approve_by=APPROVE_BY)
    return u, world_of_doc, template, ids


def build(worlds: dict, k: int, pool=None, meta: dict | None = None) -> Built:
    """The union world of size x k (see the module docstring), with its first releases made (the first two people of the cast make
    and approve them, as common.release_first_versions does) and its texts set."""
    sibs, digest, _ = allocation(worlds, pool, k, meta)
    u, world_of_doc, template, ids = assemble(worlds, sibs)
    by, approved_by = list(u.users)[:2]
    release_all_first_versions(u, by=by, approved_by=approved_by)
    passages = {}
    for name, w in worlds.items():
        ps = S.passages_of(w)
        if len(ps) != len(w.vectors):
            raise UnionError(f"{name}: {len(ps)} passages and {len(w.vectors)} vectors")
        for i, p in enumerate(ps):
            passages.setdefault((p.doc, p.version), []).append((p, i))
    b = Built(u, k, world_of_doc, template, sibs, digest, dict(worlds), pool, passages, ids)
    u.texts = b.texts
    sign_own_texts(b)
    return b


def sign_own_texts(b: Built) -> int:
    """A signature kept in a history names the digest of the version signed. A sibling's history is its template's, so each signature
    it holds is set to the digest of the sibling's own text of that version, as signing the sibling would have kept it; every other
    part of the entry stays. Stops if a template's signature does not name its own text's digest. Returns the entries set."""
    from docflow.stores.repository import version_digest
    n = 0
    for d, t in b.template.items():
        if t == d:
            continue
        doc = b.world.documents[d]
        if not any(e[0] == "evidence" for e in doc.timeline.entries):
            continue
        entries = []
        for e in doc.timeline.entries:
            if e[0] == "evidence" and isinstance(e[3], dict) and "digest" in e[3]:
                v = e[3]["version"]
                own = b.texts(t, v)
                if own is None or e[3]["digest"] != version_digest(own):
                    raise UnionError(f"template {t}: the signature of version {v} does not name the digest of its text")
                mine = b.texts(d, v)
                if mine is None:
                    raise UnionError(f"sibling {d}: no text of version {v}, which its template's history signs")
                e = (e[0], e[1], e[2], {**e[3], "digest": version_digest(mine)})
                n += 1
            entries.append(e)
        doc.timeline = Timeline(doc.timeline.machine, tuple(entries))
    return n


def expected_visible(b: Built, people: list, for_search: bool) -> tuple[dict, dict]:
    """What each person reads by the documents' own worlds: each world asked with the union's whole cast (its own people and every
    other world's, so a rule that reaches people outside the world's own cast is asked as the union asks it), each sibling read as its
    template (growth.readable_at), the worlds' answers put together. Returns ({person: visible}, {world: (person, document) pairs it
    gives people that are not of its own cast})."""
    out = {p: {} for p in people}
    outside = {}
    for name, w in b.sources.items():
        own, docs = w.world.users, w.world.documents
        guests = {b.ids.own(name, p): u for p, u in b.world.users.items() if b.ids.own(name, p) not in own}
        w.world.users = {**own, **{p: replace(u, id=p) for p, u in guests.items()}}
        w.world.documents = dict(w.base)
        try:
            for p in people:
                q = b.ids.own(name, p)
                got = growth.readable_at(dict(w.world.visible(q, for_search=for_search)), b.siblings.get(name, []))
                both = set(out[p]) & set(got)
                if both:
                    raise UnionError(f"{p}: documents read in two worlds, e.g. {sorted(both)[:3]}")
                out[p].update(got)
                if q not in own and got:
                    outside[name] = outside.get(name, 0) + len(got)
        finally:
            w.world.users, w.world.documents = own, docs
    return out, outside


_FORKED: dict = {}  # what the forked processes of a parallel check read (set before the fork, copied on write)


def _parts(people: list, procs: int) -> list[list]:
    return [people[i::procs] for i in range(procs) if people[i::procs]]


def _in_processes(fn, parts: list) -> list:
    """fn(part) for every part, each in a forked process of its own (the parent's objects are shared copy-on-write)."""
    import multiprocessing as mp
    if len(parts) <= 1:
        return [fn(x) for x in parts]
    with mp.get_context("fork").Pool(len(parts)) as pool:
        return pool.map(fn, parts)


def _visible_part(people: list) -> tuple[dict, str | None]:
    """A part of check_visible: (pairs outside each world's own cast, by find/open; the first difference, or None)."""
    b, outside = _FORKED["built"], {}
    for find in (True, False):
        want, out = expected_visible(b, people, find)
        outside["find" if find else "open"] = out
        for p in people:
            got = dict(b.world.visible(p, for_search=find))
            if got != want[p]:
                diff = sorted(d for d in set(got) | set(want[p]) if got.get(d) != want[p].get(d))
                return outside, (f"{p} {'finds' if find else 'opens'} in the union what the documents' own worlds do not give them, e.g. "
                                 f"{[(d, got.get(d), want[p].get(d)) for d in diff[:3]]} (document, union, own worlds)")
    return outside, None


def check_visible(b: Built, people=None, procs: int = 1) -> dict:
    """Every person's visible versions in the union, opening and finding, against `expected_visible`; stops at a difference. Every
    person is checked; with `procs` the people are split over that many forked processes. Records, per world, the (person, document)
    pairs the union gives people who are not of that world's own cast (a rule that reaches beyond the cast, such as a regulation in
    force read by the whole organization)."""
    t = time.perf_counter()
    people = sorted(b.world.users) if people is None else list(people)
    _FORKED["built"] = b
    try:
        results = _in_processes(_visible_part, _parts(people, max(1, procs)))
    finally:
        _FORKED.pop("built", None)
    outside = {"find": {}, "open": {}}
    for out, err in results:
        if err:
            raise UnionError(err)
        for kind, per in out.items():
            for w, n in per.items():
                outside[kind][w] = outside[kind].get(w, 0) + n
    if sum(len(x) for x in _parts(people, max(1, procs))) != len(people):
        raise UnionError("the parallel check did not cover every person")
    return {"people": len(people), "processes": max(1, procs), "seconds": round(time.perf_counter() - t, 1), "pairs_outside_own_cast": outside,
            "pairs_outside_own_cast_means": ("per world, the (person, document) pairs that world's rules give to people of the other worlds' "
                                             "casts when all worlds are held in one repository, counted over every person, finding and opening")}


def write(b: Built, repo, batch: int = BATCH) -> dict:
    """Writes the union world through the engine's Writer: the workflows, release log, organizations, people and workspaces with the
    first batch of documents, then a batch of documents per transaction. Stops unless the repository is then in step with the world."""
    t = time.perf_counter()
    w, writer = b.world, Writer(repo, b.passages_for)
    docs = list(w.documents)
    for n, start in enumerate(range(0, max(len(docs), 1), batch)):
        dirty = _Dirty()
        if n == 0:
            dirty.users, dirty.workspaces = set(w.users), set(w.workspaces)
        dirty.docs = set(docs[start:start + batch])
        writer.sync(w, dirty=dirty)
    if not writer.in_sync(w):
        raise UnionError("the repository is not in step with the union world after the write")
    w._dirty = _Dirty()
    stored = written_counts(repo)
    want = {}
    for doc in w.documents.values():
        n = want.setdefault(doc.workflow, [0, 0])
        n[0] += 1
        n[1] += len(versions_of(doc))
    if stored != want or not want or any(d == 0 or v == 0 for d, v in want.values()):
        raise UnionError(f"the repository holds (documents, versions) per workflow {stored}, the union world {want}")
    return {"documents": len(docs), "batches": -(-len(docs) // batch), "seconds": round(time.perf_counter() - t, 1),
            "per_workflow": {k: {"documents": d, "versions": v} for k, (d, v) in sorted(want.items())}}


def written_counts(repo) -> dict:
    """{workflow: [documents, versions]} as the repository's unit schemas hold them."""
    conn, out = repo._conn, {}
    for s in _schemas(conn, repo.ns):
        if s == repo.ns:
            continue
        for wf, d, v in conn.execute(f'SELECT d.workflow, count(DISTINCT d.doc_id), count(v.version) FROM "{s}".documents d '
                                     f'LEFT JOIN "{s}".versions v USING (doc_id) GROUP BY d.workflow').fetchall():
            n = out.setdefault(wf, [0, 0])
            n[0] += int(d)
            n[1] += int(v)
    return out


def _doc_record(world: World, d: Document) -> list:
    return [d.workspace, d.owner, d.workflow, [list(e) for e in d.timeline.entries], sorted(d.invited), list(d.shas), list(d.actors),
            world.unit_of(d), d.timeline.version, d.timeline.state]


def _user_record(u) -> list:
    return [u.org, list(u.groups), u.org_admin, u.unit, list(u.positions), sorted(u.attrs.items())]


def world_record(world: World) -> dict:
    """What a world holds, as plain data: the released version of each workflow, organizations, people, workspaces, release rights and
    every document (history, invited people, the released version and actor of each entry, unit, version, state)."""
    return {"workflows": {n: world.released[n]["sha256"] for n in sorted(world.workflows)},
            "orgs": sorted(world.orgs, key=str),
            "people": {p: _user_record(u) for p, u in sorted(world.users.items())},
            "workspaces": {k: [ws.org, sorted(ws.members.items()), sorted(ws.group_roles.items())] for k, ws in sorted(world.workspaces.items())},
            "rights": repr(world._rights),
            "documents": {d: _doc_record(world, doc) for d, doc in sorted(world.documents.items())}}


def world_digest(world: World) -> str:
    """The sha256 of world_record as canonical JSON."""
    return hashlib.sha256(json.dumps(world_record(world), sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _differences_part(people: list) -> list[str]:
    a, b, limit = _FORKED["a"], _FORKED["b"], _FORKED["limit"]
    out = []
    for p in people:
        for find in (True, False):
            va, vb = dict(a.visible(p, for_search=find)), dict(b.visible(p, for_search=find)) if p in b.users else {}
            if va != vb:
                out.append(f"{p} {'finds' if find else 'opens'} differently: {sorted(set(va.items()) ^ set(vb.items()))[:limit]}")
                if len(out) > 20:
                    return out
    return out


def world_differences(a: World, b: World, people=None, limit: int = 5, procs: int = 1) -> list[str]:
    """Where two worlds differ: in world_record, and in what each person may open and find (every person, or `people`; with `procs`
    the people are split over that many forked processes)."""
    out = []
    ra, rb = world_record(a), world_record(b)
    for key in ra:
        if ra[key] == rb[key]:
            continue
        if isinstance(ra[key], dict):
            keys = sorted(set(ra[key]) | set(rb[key]))
            bad = [k for k in keys if ra[key].get(k) != rb[key].get(k)]
            out.append(f"{key}: {len(bad)} differ, e.g. " + "; ".join(f"{k}: {ra[key].get(k)!r} / {rb[key].get(k)!r}" for k in bad[:limit]))
        else:
            out.append(f"{key}: {ra[key]!r} / {rb[key]!r}")
    people = sorted(a.users) if people is None else list(people)
    _FORKED.update(a=a, b=b, limit=limit)
    try:
        for part in _in_processes(_differences_part, _parts(people, max(1, procs))):
            out += part
    finally:
        for k in ("a", "b", "limit"):
            _FORKED.pop(k, None)
    return out


def loaded(repo) -> World:
    """The world as the repository holds it, with the union's release rights (load_world)."""
    return load_world(repo, release_by=RELEASE_BY, approve_by=APPROVE_BY)


def check_loaded(b: Built, repo, people=None, procs: int = 1) -> dict:
    """The world loaded back from the repository against the built one; stops at a difference."""
    t = time.perf_counter()
    back = loaded(repo)
    diff = world_differences(b.world, back, people, procs=procs)
    if diff:
        raise UnionError("the world loaded from PostgreSQL is not the built world: " + " | ".join(diff[:5]))
    return {"seconds": round(time.perf_counter() - t, 1), "world_digest": world_digest(back)}


def grown_corpus(base, sibs: list, pool):
    """A corpus (docflow Corpus, with stored vectors) of `base` and the generated documents `sibs`: every passage of `base` first, in its
    order, with its row and vector unchanged, then each sibling's versions 1 .. versions, each version's passages by seq under the
    sibling id, with the pool's breadcrumb, text and vector. Stops if `base` holds no vectors or a sibling id is a document of it."""
    import array
    from docflow.stores.search_index import DIMS, Corpus, Passage
    if base._embeddings is None:
        raise UnionError("the base corpus holds no vectors")
    held = {p.doc for p in base.passages}
    passages = list(base.passages)
    emb = array.array("f", base._embeddings)
    row = len(emb) // DIMS
    for x in sibs:
        if x.id in held:
            raise UnionError(f"sibling {x.id} is already a document of the corpus")
        for v in range(1, x.versions + 1):
            rows = pool.rows_of(x.pool_doc, v)
            for seq, ((crumb, content), vec) in enumerate(zip(pool.texts(rows), pool.vectors(rows))):
                passages.append(Passage(x.id, v, seq, (0, 0), crumb, content, row))
                emb.frombytes(np.asarray(vec, dtype=np.float32).tobytes())
                row += 1
    return Corpus(passages, emb)


def grown_world(b: Built, name: str) -> World:
    """World `name` grown with its siblings at the union's size, in its own ids: its workflows, people and workspaces as it holds them,
    its documents and each sibling (its template's workspace, owner, history, invited people, unit, the released version and actor of
    each entry, a signature naming the sibling's own text as the union holds it); its texts give a sibling's from the pool."""
    w = b.sources[name].world
    g = World({n: w.workflows[n] for n in w.workflows})
    g.orgs, g.users, g.workspaces = set(w.orgs), dict(w.users), dict(w.workspaces)
    g.released, g.versions, g.release_log, g._recorded = dict(w.released), dict(w.versions), list(w.release_log), set(w._recorded)
    g._rights = w._rights
    g.documents = dict(b.sources[name].base)
    for x in b.siblings.get(name, []):
        t = g.documents[x.template]
        signed = b.world.documents[x.id].timeline.entries
        entries = tuple(e if e[0] != "evidence" else (*e[:3], {**e[3], "digest": s[3]["digest"]}) for e, s in zip(t.timeline.entries, signed))
        g.documents[x.id] = Document(x.id, t.workspace, t.owner, t.workflow, Timeline(t.timeline.machine, entries), set(t.invited),
                                     list(t.shas), list(t.actors), t.unit)
    own = w.texts
    g.texts = lambda doc_id, version: b.texts(doc_id, version) if b.template.get(doc_id, doc_id) != doc_id else own(doc_id, version)
    return g


def e5_setup(b: Built, G: dict) -> dict:
    """E5's inputs (retrieval_utility.G's "syn" and "reg") at the union's size: each world grown with its siblings (grown_world) and
    each corpus grown with the generated documents of the worlds it serves (grown_corpus: the placed-document worlds share one corpus,
    the regulations have theirs), the documents' placement and the regulations as G holds them. E5's own scoring is not changed:
    retrieval_utility runs on these in place of G's."""
    worlds, corpus, assignment = G["syn"]
    rworld, rcorpus, regs = G["reg"]
    placed = [n for n in worlds if n in b.sources]
    syn = ({n: grown_world(b, n) if n in b.sources else worlds[n] for n in worlds},
           grown_corpus(corpus, [x for n in placed for x in b.siblings.get(n, [])], b.pool) if b.siblings else corpus, assignment)
    reg_name = next((n for n, w in b.sources.items() if w.world is rworld), None)
    reg = (grown_world(b, reg_name) if reg_name else rworld,
           grown_corpus(rcorpus, b.siblings.get(reg_name, []), b.pool) if reg_name and b.siblings.get(reg_name) else rcorpus, regs)
    return {"syn": syn, "reg": reg}


MANIFEST = "manifest.json"
CHUNKS = "chunks.jsonl.gz"  # the oracle's text file format (evalkit.oracle.texts): one passage per line, {doc, version, seq, content}


def manifest_rows(b: Built, cells: dict, regulations: dict | None = None) -> list[dict]:
    """One row per generated document, in the union's order: its id, template, world, j and pool document, and its template's cell as
    the placement holds it (`cells`: template document id -> its placement row, eval/data/placement.json's form: workflow, unit,
    organization, state, attrs, choices, versions, path, steps), with `doc` the generated document's id. A regulation's template is
    named by its regulation (`regulations`: template document id -> regulation id). Stops if a template has neither."""
    rows = []
    for name, xs in b.siblings.items():
        for x in xs:
            row = {"doc": x.id, "template": x.template, "world": name, "j": x.j, "pool_doc": x.pool_doc, "versions": x.versions}
            if x.template in cells:
                cell = dict(cells[x.template])
                if cell.get("doc", x.template) != x.template or cell.get("versions", x.versions) != x.versions:
                    raise UnionError(f"{x.id}: the cell of its template {x.template} is of another document or version count: {cell}")
                cell.pop("doc", None)
                row["cell"] = cell
            elif regulations and x.template in regulations:
                row["regulation"] = regulations[x.template]
            else:
                raise UnionError(f"{x.id}: its template {x.template} has no placement cell and no regulation")
            rows.append(row)
    return rows


def write_manifest(b: Built, out: Path, cells: dict, regulations: dict | None = None) -> dict:
    """The oracle's manifest of the generated documents in `out`: MANIFEST (manifest_rows, the size, the allocation digest and the
    pool's MANIFEST files) and CHUNKS, every version 1 .. versions of every generated document, each passage with its text as the
    pool gives it, read by the oracle from this file and never from PostgreSQL. Returns the manifest's summary (sha256 of both files)."""
    import gzip
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = manifest_rows(b, cells, regulations)
    n = 0
    with gzip.open(out / CHUNKS, "wt", encoding="utf-8") as f:
        for r in rows:
            for v in range(1, r["versions"] + 1):
                found = b.passages_for(r["doc"], v)
                if not found:
                    raise UnionError(f"{r['doc']}: no text of version {v}")
                for p in found:
                    f.write(json.dumps({"doc": r["doc"], "version": v, "seq": p.seq, "content": p.content}, ensure_ascii=False) + "\n")
                    n += 1
    man = {"size": b.size, "allocation_digest": b.allocation_digest,
           "pool_manifest_files": dict(sorted(b.pool.manifest["files"].items())) if b.pool is not None else None,
           "chunks": {"file": CHUNKS, "passages": n, "sha256": hashlib.sha256((out / CHUNKS).read_bytes()).hexdigest()},
           "documents": rows}
    (out / MANIFEST).write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return {"dir": str(out), "documents": len(rows), "passages": n, "chunks_sha256": man["chunks"]["sha256"],
            "manifest_sha256": hashlib.sha256((out / MANIFEST).read_bytes()).hexdigest()}


def read_manifest(path: Path) -> tuple[dict, object]:
    """(the manifest, the texts of its generated documents as the oracle reads them: evalkit.oracle.texts.FileTexts over its CHUNKS
    file). Stops if the chunks file is not the one the manifest names."""
    from evalkit.oracle.texts import FileTexts
    path = Path(path)
    man = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
    got = hashlib.sha256((path / man["chunks"]["file"]).read_bytes()).hexdigest()
    if got != man["chunks"]["sha256"]:
        raise UnionError(f"{path / man['chunks']['file']}: sha256 {got}, the manifest names {man['chunks']['sha256']}")
    return man, FileTexts(dirs=[path])


def _schemas(conn, ns: str) -> list[str]:
    return [r[0] for r in conn.execute("SELECT nspname FROM pg_namespace WHERE nspname = %s OR starts_with(nspname, %s) ORDER BY 1",
                                        (ns, ns + "_u_")).fetchall()]


def db_digest(conn, ns: str, files: Path | None = None) -> dict:
    """Every table of the namespace and its unit schemas: its rows and the md5 of its rows (each row's text form hashed, the hashes
    sorted and hashed together); with `files`, the number of version files under it and the sha256 of their paths and contents.
    `digest` is the sha256 of all of it as canonical JSON."""
    tables = {}
    for s in _schemas(conn, ns):
        for (t,) in conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = %s ORDER BY 1", (s,)).fetchall():
            n, h = conn.execute(f'SELECT count(*), md5(coalesce(string_agg(h, \'\' ORDER BY h), \'\')) FROM '
                                f'(SELECT md5(x::text) h FROM "{s}"."{t}" x) y').fetchone()
            tables[f"{s}.{t}"] = [int(n), h]
    out = {"namespace": ns, "tables": tables}
    if files is not None:
        files = Path(files)
        h, n = hashlib.sha256(), 0
        for p in sorted(x for x in files.rglob("*") if x.is_file()):
            h.update(str(p.relative_to(files)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
            n += 1
        out["files"] = {"count": n, "sha256": h.hexdigest()}
    out["digest"] = hashlib.sha256(json.dumps(out, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return out


def counts(b: Built) -> dict:
    w = b.world
    per_world = {n: {"people": sum(1 for x in w.world.users if x in b.ids.people), "workspaces": sum(1 for x in w.world.workspaces if x in b.ids.spaces)}
                 for n, w in b.sources.items()}
    return {"qualified_rule": (f"an id two worlds hold differently is <id>{QUALIFIER}<world> in every world that holds it; two records are "
                               "the same only when every part is equal: for a person organization, unit, groups, positions, administrator "
                               "flag, every attribute and every workspace membership with its role; for a workspace organization, "
                               "members with their roles and group roles"),
            "qualified_people": sorted(b.ids.people), "qualified_workspaces": sorted(b.ids.spaces), "qualified_per_world": per_world,"documents": len(w.documents), "generated_documents": sum(1 for d, t in b.template.items() if t != d),
            "documents_by_world": {n: sum(1 for x in b.world_of_doc.values() if x == n) for n in b.sources},
            "people": len(w.users), "workspaces": len(w.workspaces), "workflows": sorted(w.workflows), "orgs": len(w.orgs)}


def placement_cells() -> tuple[dict, dict]:
    """(the placement row of every placed E5 document, the regulation of every regulation text), as the E5 setup in this process
    holds them (retrieval_utility.G: "syn" and "reg")."""
    from docflow.support import regulations as R
    from evalkit import retrieval_utility as RU
    return dict(RU.G["syn"][2]), {R.text_id(r): rid for rid, r in RU.G["reg"][2].items()}


def _peak_kb() -> int | None:
    try:
        return next(int(line.split()[1]) for line in open("/proc/self/status") if line.startswith("VmHWM:"))
    except (OSError, StopIteration):
        return None


def _repo(ns: str, files: str | Path):
    from docflow.stores.postgres_repository import PostgresRepository
    if not os.environ.get("DATABASE_URL"):
        sys.exit("union: set DATABASE_URL to a PostgreSQL database with pgvector")
    return PostgresRepository(os.environ["DATABASE_URL"], Path(files), namespace=ns)


def main(argv: list[str]) -> None:
    import argparse
    from evalkit.scaling.common import machine, write as write_json
    ap = argparse.ArgumentParser(prog="python -m evalkit.scaling.union")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b_ = sub.add_parser("build")
    b_.add_argument("--size", type=int, required=True)
    b_.add_argument("--namespace", required=True)
    b_.add_argument("--files", required=True)
    b_.add_argument("--out", required=True)
    b_.add_argument("--pool", default=str(growth.POOL_DIR))
    b_.add_argument("--batch", type=int, default=BATCH)
    b_.add_argument("--procs", type=int, default=1, help="processes for the per-person checks (every person is checked)")
    b_.add_argument("--manifest", default=None, help="a new folder for the oracle's manifest of the generated documents")
    v_ = sub.add_parser("verify")
    v_.add_argument("--build", required=True)
    v_.add_argument("--namespace", required=True)
    v_.add_argument("--files", required=True)
    d_ = sub.add_parser("digest")
    d_.add_argument("--namespace", required=True)
    d_.add_argument("--files", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        if a.size < 1:
            sys.exit("union: the size is a whole number from 1")
        t0, times = time.perf_counter(), {}
        import psycopg
        if not os.environ.get("DATABASE_URL"):
            sys.exit("union: set DATABASE_URL to a PostgreSQL database with pgvector")
        with psycopg.connect(os.environ["DATABASE_URL"]) as c:
            if c.execute("SELECT 1 FROM pg_namespace WHERE nspname = %s OR starts_with(nspname, %s)", (a.namespace, a.namespace + "_u_")).fetchone():
                sys.exit(f"union: the namespace {a.namespace} already exists: a build writes into a new namespace")
        if Path(a.files).exists() and any(Path(a.files).iterdir()):
            sys.exit(f"union: {a.files} is not empty: a build writes its version files into a new folder")
        repo = _repo(a.namespace, a.files)
        worlds = sources()
        times["sources_s"] = round(time.perf_counter() - t0, 1)
        pool = growth.Pool(Path(a.pool)) if a.size > 1 else None
        try:
            b = build(worlds, a.size, pool)
            times["build_s"] = round(time.perf_counter() - t0 - times["sources_s"], 1)
            visible = check_visible(b, procs=a.procs)
            written = write(b, repo, a.batch)
            back = check_loaded(b, repo, procs=a.procs)
            manifest = write_manifest(b, Path(a.manifest), *placement_cells()) if a.manifest else None
        except (UnionError, UnionIdError, growth.PoolError) as e:
            sys.exit(f"union x{a.size}: {type(e).__name__}: {e}")
        digest = db_digest(repo._conn, a.namespace, Path(a.files))
        out = {"study": "union", "size": a.size, "namespace": a.namespace, "files": str(Path(a.files).resolve()), "allocation_digest": b.allocation_digest,
               "pool_k_max": getattr(pool, "k_max", None), "pool_manifest": getattr(pool, "manifest", None), **counts(b),
               "visible_check": visible, "written": written, "loaded_check": {"seconds": back["seconds"]}, "world_digest": back["world_digest"],
               "db_digest": digest, "manifest": manifest, "times": times, "total_s": round(time.perf_counter() - t0, 1), "peak_kb": _peak_kb(),
               "machine": machine(repo._conn)}
        write_json(a.out, out)
        print(json.dumps({k: out[k] for k in ("size", "documents", "generated_documents", "people", "allocation_digest", "world_digest", "total_s")}))
    elif a.cmd == "verify":
        built = json.loads(Path(a.build).read_text())
        repo = _repo(a.namespace, a.files)
        digest = db_digest(repo._conn, a.namespace, Path(a.files))
        if digest["digest"] != built["db_digest"]["digest"]:
            bad = sorted(k for k in set(digest["tables"]) | set(built["db_digest"]["tables"]) if digest["tables"].get(k) != built["db_digest"]["tables"].get(k))
            sys.exit(f"union verify: the restored namespace is not the build's: tables {bad[:5]}, files {digest.get('files')} / {built['db_digest'].get('files')}")
        got = world_digest(loaded(repo))
        if got != built["world_digest"]:
            sys.exit(f"union verify: the world loaded from the restored namespace has digest {got}, the build's {built['world_digest']}")
        print(json.dumps({"verified": True, "size": built["size"], "db_digest": digest["digest"], "world_digest": got}))
    else:
        repo = _repo(a.namespace, a.files)
        print(json.dumps(db_digest(repo._conn, a.namespace, Path(a.files)), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
