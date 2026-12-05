"""The union repository of the scalability tests (eval/evalkit/scaling/union.py), on small source worlds and a small pool made in
the tests (union_fixture): the allocation is strong_filter's, the union gives every person what their own worlds give them, and,
given DATABASE_URL, the world written to PostgreSQL loads back equal and the namespace's digest finds a changed row or file."""
import json
import os
import secrets

import pytest

import union_fixture as F
from evalkit.scaling import growth
from evalkit.scaling import strong_filter as S
from evalkit.scaling import union as U

K = 3


@pytest.fixture(scope="module")
def ws():
    return F.worlds()


@pytest.fixture(scope="module")
def pool(ws, tmp_path_factory):
    return F.pool_for(tmp_path_factory.mktemp("pool"), ws, K)


@pytest.fixture(scope="module")
def built(ws, pool):
    return U.build(ws, K, pool, meta=F.meta(ws))


def test_the_fixture_worlds_hold_documents_of_six_workflows_and_share_one_person(ws):
    assert {d.workflow for w in ws.values() for d in w.base.values()} == set(F.SCENARIOS.values())
    assert all(F.SHARED in w.world.users for w in ws.values())
    assert sum(len(w.base) for w in ws.values()) >= 10


def test_the_union_holds_every_world_document_and_k_minus_1_siblings_of_each(ws, built):
    n = sum(len(w.base) for w in ws.values())
    assert len(built.world.documents) == K * n
    assert sum(1 for d, t in built.template.items() if t != d) == (K - 1) * n
    for d, t in built.template.items():
        if t != d:
            assert d.startswith(t + "+") and built.world_of_doc[d] == built.world_of_doc[t]
    assert set(built.world.workflows) == set(F.SCENARIOS.values())


def test_a_sibling_takes_its_templates_history_owner_invited_and_unit(built):
    w = built.world
    for d, t in built.template.items():
        a, b = w.documents[d], w.documents[t]
        assert (_unsigned(a.timeline.entries), a.owner, a.workspace, a.workflow, a.invited, a.shas, a.actors) == \
               (_unsigned(b.timeline.entries), b.owner, b.workspace, b.workflow, b.invited, b.shas, b.actors)
        assert w.unit_of(a) == w.unit_of(b)
        assert a.timeline.machine is w.workflows[a.workflow]


def _unsigned(entries):
    return [e if e[0] != "evidence" else (*e[:3], {k: v for k, v in e[3].items() if k != "digest"}) for e in entries]


def test_a_siblings_signature_names_its_own_text_and_its_templates_names_the_templates(built):
    from docflow.stores.repository import version_digest
    signed = 0
    for d, t in built.template.items():
        for e in built.world.documents[d].timeline.entries:
            if e[0] == "evidence" and "digest" in e[3]:
                assert e[3]["digest"] == version_digest(built.texts(d, e[3]["version"]))
                signed += t != d
    assert signed > 0  # card7's signed documents have signed siblings


def test_a_template_whose_signature_is_not_of_its_text_stops_the_build(ws, pool):
    from docflow.stores.state_history import Timeline
    name = "card7_official_document"
    w = ws[name]
    d = next(x for x, doc in w.base.items() if any(e[0] == "evidence" for e in doc.timeline.entries))
    doc = w.base[d]
    old = doc.timeline
    doc.timeline = Timeline(old.machine, tuple((*e[:3], {**e[3], "digest": "0" * 64}) if e[0] == "evidence" else e for e in old.entries))
    try:
        with pytest.raises(U.UnionError, match="does not name the digest of its text"):
            U.build(ws, K, pool, meta=F.meta(ws))
    finally:
        doc.timeline = old


def test_the_union_allocation_is_the_one_strong_filter_draws(ws, pool, built, monkeypatch):
    """strong_filter.run is driven up to its database connection on the same worlds and pool; the digest it computes is the union's."""
    real = growth.allocation_digest
    got = {}
    monkeypatch.setattr(growth, "allocation_digest", lambda t, p: got.setdefault("digest", real(t, p)))
    monkeypatch.setattr(growth, "Pool", lambda *a, **k: pool)
    monkeypatch.setattr(S, "document_meta", lambda *a: F.meta(ws))
    monkeypatch.setattr(S, "world_of", lambda n: ws[n])

    class Reached(Exception):
        pass

    def stop(**_):
        raise Reached
    monkeypatch.setattr(S, "connect", stop)
    with pytest.raises(Reached):
        S.run(builds=1, names=tuple(ws), sizes=(1, K))
    assert built.allocation_digest is not None and got["digest"] == built.allocation_digest
    # the siblings themselves: those of strong_filter's own templates at this size
    sf = growth.siblings_all(S.templates_of(ws, S.unit_ids(ws), F.meta(ws)), pool, K)
    assert {w: [x.id for x in xs] for w, xs in sf.items()} == {w: [x.id for x in xs] for w, xs in built.siblings.items()}
    assert {x.id: x.pool_doc for xs in sf.values() for x in xs} == {x.id: x.pool_doc for xs in built.siblings.values() for x in xs}


def test_the_digest_differs_for_another_pool_or_another_set_of_worlds(ws, pool, built, tmp_path):
    other = F.pool_for(tmp_path / "other", ws, K + 1)
    assert U.build(ws, K, other, meta=F.meta(ws)).allocation_digest != built.allocation_digest
    fewer = dict(list(ws.items())[:-1])
    assert U.allocation(fewer, pool, K, F.meta(ws))[1] != built.allocation_digest


def test_x1_opens_no_pool_and_holds_the_worlds_alone(ws):
    b = U.build(ws, 1, None, meta=F.meta(ws))
    assert b.allocation_digest is None and len(b.world.documents) == sum(len(w.base) for w in ws.values())


def test_a_size_beyond_the_pool_or_without_one_stops(ws, pool):
    with pytest.raises(U.UnionError, match="serves up to"):
        U.build(ws, K + 1, pool, meta=F.meta(ws))
    with pytest.raises(U.UnionError, match="needs the generated pool"):
        U.build(ws, 2, None, meta=F.meta(ws))


def test_every_person_sees_in_the_union_what_their_own_worlds_give_them(built):
    out = U.check_visible(built)
    assert out["people"] == len(built.world.users)
    # the regulation in force is read by people of the other worlds' casts: counted, not refused
    assert out["pairs_outside_own_cast"]["find"].get("regulation_single", 0) > 0
    # some person reads documents of two worlds or more, so the union is more than any one world's answer
    assert max(len({built.world_of_doc[d] for d in built.world.visible(p)}) for p in built.world.users) >= 2


def test_the_visible_check_stops_on_a_sibling_that_lost_its_templates_access(ws, pool):
    b = U.build(ws, K, pool, meta=F.meta(ws))
    sib = next(d for d, t in b.template.items() if t != d and b.world.documents[t].invited | {b.world.documents[t].owner})
    b.world.documents[sib].owner = F.SHARED  # a planted fault: the sibling is no longer its template's
    with pytest.raises(U.UnionError, match="own worlds do not give them"):
        U.check_visible(b)


def test_the_checks_in_several_processes_cover_every_person_and_give_the_serial_answer(ws, pool):
    b = U.build(ws, K, pool, meta=F.meta(ws))
    one, three = U.check_visible(b), U.check_visible(b, procs=3)
    assert three["people"] == one["people"] == len(b.world.users) and three["processes"] == 3
    assert three["pairs_outside_own_cast"] == one["pairs_outside_own_cast"]
    assert U.world_differences(b.world, b.world, procs=3) == []


def test_a_difference_in_one_process_of_the_parallel_check_stops_it(ws, pool):
    """Planted: one sibling's owner changed after the build, so one person's union answer is not their worlds' answer."""
    b = U.build(ws, K, pool, meta=F.meta(ws))
    sib = next(d for d, t in b.template.items() if t != d)
    b.world.documents[sib].owner = F.SHARED
    with pytest.raises(U.UnionError, match="own worlds do not give them"):
        U.check_visible(b, procs=3)


@pytest.mark.parametrize("what", ["document", "workflow"])
def test_a_document_in_two_worlds_or_a_workflow_read_from_two_texts_is_refused(what):
    """Planted in fresh source worlds."""
    from docflow.stores.workflow_releases import machine_from_text
    two = dict(list(F.worlds().items())[:2])
    (a, wa), (b, wb) = two.items()
    if what == "document":
        d = next(iter(wa.base))
        wb.base[d] = wa.base[d]
    else:
        name = next(iter(wa.world.workflows))
        wb.world._registry[name] = machine_from_text(wa.world.workflows[name].source + "\n# another text\n")
    with pytest.raises(U.UnionError, match={"document": "already a document", "workflow": "different texts"}[what]):
        U.assemble(two, {})


def test_a_person_or_workspace_two_worlds_hold_differently_is_qualified_by_its_world_in_both(pool):
    """Planted: the shared person gets another unit in one world, and one world's workspace is given to another world with other
    members. Each becomes <id>@<world> in every world that holds it, everywhere that world names it; the visible check still holds."""
    from docflow.stores.people_roles_units import User, Workspace
    ws = F.worlds()
    names = list(ws)
    a, b = names[0], names[1]
    ws[b].world.users[F.SHARED] = User(F.SHARED, "O1", unit="U9")
    k = next(iter(ws[a].world.workspaces))
    ws[b].world.workspaces[k] = Workspace(k, "O1", {F.SHARED: "viewer"})
    bt = U.build(ws, K, F.pool_for(pool.root.parent / "q", ws, K), meta=F.meta(ws))
    u = bt.world
    assert bt.ids.people == {F.SHARED} and bt.ids.spaces == {k}
    assert F.SHARED not in u.users and {f"{F.SHARED}@{n}" for n in names} <= set(u.users)
    assert u.users[f"{F.SHARED}@{b}"].unit == "U9" and u.users[f"{F.SHARED}@{a}"].unit == "U0"
    assert k not in u.workspaces and u.workspaces[f"{k}@{b}"].members == {f"{F.SHARED}@{b}": "viewer"}
    for d, doc in u.documents.items():
        w = bt.world_of_doc[d]
        assert doc.workspace != k and (doc.workspace.endswith(f"@{w}") or doc.workspace in ws[w].world.workspaces)
    assert bt.person_id(b, F.SHARED) == f"{F.SHARED}@{b}" and bt.person_id(a, "c1.analyst") == "c1.analyst"
    assert U.check_visible(bt)["people"] == len(u.users)
    # the two personas stay two: each is held by its own world only, and each one's readable set and answers are its own world's
    pa, pb = f"{F.SHARED}@{a}", f"{F.SHARED}@{b}"
    assert bt.ids.holders(ws, pa) == {a: F.SHARED} and bt.ids.holders(ws, pb) == {b: F.SHARED}
    assert bt.ids.holders(ws, "c1.analyst") == {names[0]: "c1.analyst"}
    for p, w in ((pa, a), (pb, b)):
        own = U.expected_visible(bt, [p], True)[0][p]
        assert dict(u.visible(p)) == own
        ws[w].world.documents = dict(ws[w].base)
        mine = growth.readable_at(dict(ws[w].world.visible(F.SHARED)), bt.siblings.get(w, []))
        assert {d: v for d, v in own.items() if bt.world_of_doc[d] == w} == mine
    # a third world holds the shared person unchanged: still qualified there, as every world holding the id is
    c = names[2]
    assert f"{F.SHARED}@{c}" in u.users and bt.ids.holders(ws, f"{F.SHARED}@{c}") == {c: F.SHARED}


def test_identical_means_every_part_of_the_record_including_workspace_memberships():
    from evalkit.scaling.union_ids import conflicts
    ws = F.worlds()
    a, b = list(ws)[:2]
    assert conflicts(ws) == (set(), set())
    w = ws[b].world
    k = next(iter(w.workspaces))
    w.workspaces[k].members[F.SHARED] = "viewer"  # the shared person's record is the same, their membership in world b is not
    people, spaces = conflicts(ws)
    assert F.SHARED in people and spaces == set()


def test_the_world_record_and_digest_follow_every_part_of_a_document(built):
    d0 = U.world_digest(built.world)
    doc = next(iter(built.world.documents.values()))
    other = next(p for p in sorted(built.world.users) if p not in doc.invited)
    doc.invited.add(other)
    assert U.world_digest(built.world) != d0
    doc.invited.discard(other)
    assert U.world_digest(built.world) == d0


def _cells(b):
    return {d: {"doc": d, "workflow": doc.workflow, "state": doc.timeline.state, "versions": doc.timeline.version, "path": f"{doc.workflow}#000", "steps": 1}
            for d, doc in b.world.documents.items() if b.template[d] == d and doc.workflow != "regulation_single"}


def _regs(b):
    return {d: d.split("-", 1)[1] for d, doc in b.world.documents.items() if b.template[d] == d and doc.workflow == "regulation_single"}


def test_the_manifest_gives_each_generated_document_its_templates_cell_and_its_own_text_file(built, tmp_path):
    out = U.write_manifest(built, tmp_path / "m", _cells(built), _regs(built))
    man, texts = U.read_manifest(tmp_path / "m")
    gen = [d for d, t in built.template.items() if t != d]
    assert out["documents"] == len(gen) == len(man["documents"]) and man["allocation_digest"] == built.allocation_digest
    for r in man["documents"]:
        t = r["template"]
        assert r["doc"] == f"{t}+{r['j']}" and built.template[r["doc"]] == t
        if built.world.documents[t].workflow == "regulation_single":
            assert r["regulation"] == _regs(built)[t] and "cell" not in r
        else:
            assert r["cell"] == {k: v for k, v in _cells(built)[t].items() if k != "doc"}
        for v in range(1, r["versions"] + 1):
            assert texts(r["doc"], v) == built.texts(r["doc"], v) is not None
            assert texts(r["doc"], v) != built.texts(t, v)  # its own text, not its template's


def test_a_manifest_whose_text_file_changed_or_whose_template_has_no_cell_is_refused(built, tmp_path):
    import gzip
    U.write_manifest(built, tmp_path / "m", _cells(built), _regs(built))
    f = tmp_path / "m" / U.CHUNKS
    lines = gzip.decompress(f.read_bytes()).decode().splitlines()
    f.write_bytes(gzip.compress(("\n".join(lines[1:]) + "\n").encode()))
    with pytest.raises(U.UnionError, match="sha256"):
        U.read_manifest(tmp_path / "m")
    cells = _cells(built)
    cells.pop(next(iter(cells)))
    with pytest.raises(U.UnionError, match="no placement cell"):
        U.write_manifest(built, tmp_path / "m2", cells, _regs(built))


def _g(ws):
    """retrieval_utility.G's "syn" and "reg" for the fixture: the placed-document worlds share one corpus, the regulations have theirs."""
    import array
    from dataclasses import replace
    from docflow.stores.search_index import Corpus
    def corpus(sources):
        ps, emb = [], array.array("f")
        for s in sources:
            for (d, v, _), p, vec in zip(s.rows, [p for d, doc in s.base.items() for vv in range(1, doc.timeline.version + 1) for p in s.corpus.passages_of(d, vv)], s.vectors):
                ps.append(replace(p, row=len(ps)))
                emb.extend(float(f) for f in vec)
        return Corpus(ps, emb)
    placed = {n: s for n, s in ws.items() if n != "regulation_single"}
    return {"syn": ({n: s.world for n, s in placed.items()}, corpus(placed.values()), {}),
            "reg": (ws["regulation_single"].world, corpus([ws["regulation_single"]]), {})}


def test_e5_setup_grows_each_world_and_corpus_with_the_generated_documents_and_their_stored_vectors(ws, built):
    from docflow.stores.search_index import DIMS
    from evalkit import retrieval_utility as RU
    G = _g(ws)
    out = U.e5_setup(built, G)
    for key in ("syn", "reg"):
        base, grown = G[key][1], out[key][1]
        n = len(base.passages)
        assert grown.passages[:n] == base.passages and list(grown._embeddings[: n * DIMS]) == list(base._embeddings)
        sibs = [x for name, w in ws.items() if (name == "regulation_single") == (key == "reg") for x in built.siblings[name]]
        assert {p.doc for p in grown.passages[n:]} == {x.id for x in sibs}
        for x in sibs:
            for v in range(1, x.versions + 1):
                rows = built.pool.rows_of(x.pool_doc, v)
                got = grown.passages_of(x.id, v)
                assert [p.content for p in got] == [c for _, c in built.pool.texts(rows)]
                assert RU.served_texts(grown, x.id, v) == [RU.norm(c) for _, c in built.pool.texts(rows)]
                assert all(abs(a - b) < 1e-6 for p, r in zip(got, built.pool.vectors(rows)) for a, b in zip(grown.vector_of(p), r))
    for name, src in ws.items():
        g = out["reg"][0] if name == "regulation_single" else out["syn"][0][name]
        src.world.documents = dict(src.base)
        for p in src.world.users:
            assert dict(g.visible(p)) == growth.readable_at(dict(src.world.visible(p)), built.siblings[name])
        for x in built.siblings[name]:
            assert g.texts(x.id, 1) == built.texts(x.id, 1) and g.texts(x.template, 1) == src.world.texts(x.template, 1)


# ── PostgreSQL ────────────────────────────────────────────────────────────────────────────────────────────────────────────────

pg = pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="DATABASE_URL is not set: the union is not written to PostgreSQL")


@pytest.fixture(scope="module")
def written(built, tmp_path_factory):
    if not os.environ.get("DATABASE_URL"):
        pytest.skip("DATABASE_URL is not set: the union is not written to PostgreSQL")
    from docflow.stores.postgres_repository import PostgresRepository
    ns = "un" + secrets.token_hex(4)
    files = tmp_path_factory.mktemp("files")
    repo = PostgresRepository(os.environ["DATABASE_URL"], files, namespace=ns)
    try:
        U.write(built, repo, batch=4)
        yield repo, ns, files
    finally:
        repo.drop_all()
        repo.close()


@pg
def test_the_world_loaded_from_postgresql_equals_the_built_world(built, written):
    repo, _, _ = written
    out = U.check_loaded(built, repo)
    assert out["world_digest"] == U.world_digest(built.world)


def _schema_of(conn, ns: str, table: str, column: str, value: str) -> str:
    for (s,) in conn.execute("SELECT nspname FROM pg_namespace WHERE starts_with(nspname, %s) ORDER BY 1", (ns + "_u_",)).fetchall():
        if conn.execute(f'SELECT 1 FROM "{s}".{table} WHERE {column} = %s', (value,)).fetchone():
            return s
    raise AssertionError(f"no {table} row of {value}")


@pg
@pytest.mark.parametrize("fault", ["history", "invited", "person", "missing_document"])
def test_a_loaded_world_that_differs_is_refused(built, written, fault):
    """Planted in the database, inside a transaction that is rolled back: the loaded world must be refused."""
    import psycopg
    repo, ns, _ = written
    conn = repo._conn
    sib = next(d for d, t in built.template.items() if t != d)
    refused = None
    with conn.transaction():
        conn.execute("SET LOCAL session_replication_role = replica")  # the history tables refuse changes (append-only triggers)
        if fault == "history":
            s = _schema_of(conn, ns, "history", "subject_id", sib)
            conn.execute(f'DELETE FROM "{s}".history WHERE subject_id = %s AND seq = (SELECT max(seq) FROM "{s}".history WHERE subject_id = %s)', (sib, sib))
        elif fault == "invited":
            s = _schema_of(conn, ns, "documents", "doc_id", sib)
            inv = built.world.documents[sib].invited
            other = next(p for p in sorted(built.world.users) if p not in inv)
            conn.execute(f'UPDATE "{s}".documents SET invited = %s::jsonb WHERE doc_id = %s', (json.dumps(sorted(inv | {other})), sib))
        elif fault == "person":
            conn.execute(f'UPDATE "{ns}".people SET positions = %s::jsonb WHERE user_id = %s', (json.dumps(["leadership"]), F.SHARED))
        else:
            s = _schema_of(conn, ns, "documents", "doc_id", sib)
            for t in ("chunk_terms", "chunk_words", "chunks", "versions", "history"):
                col = "subject_id" if t == "history" else "doc_id"
                conn.execute(f'DELETE FROM "{s}".{t} WHERE {col} = %s', (sib,))
            conn.execute(f'DELETE FROM "{s}".documents WHERE doc_id = %s', (sib,))
            conn.execute(f'DELETE FROM "{ns}".document_units WHERE doc_id = %s', (sib,))
        try:
            U.check_loaded(built, repo)
        except U.UnionError as e:
            refused = str(e)
        raise psycopg.Rollback()
    assert refused is not None and "not the built world" in refused
    assert U.check_loaded(built, repo)["world_digest"] == U.world_digest(built.world)  # rolled back: equal again


@pg
def test_the_write_holds_every_workflows_documents_and_versions_and_a_shortfall_stops_it(built, written):
    repo, _, _ = written
    got = U.written_counts(repo)
    assert set(got) == set(F.SCENARIOS.values()) and all(d > 0 and v > 0 for d, v in got.values())
    assert sum(d for d, _ in got.values()) == len(built.world.documents)


def test_a_write_that_stores_nothing_stops(built, monkeypatch):
    """Planted: the Writer writes nothing (as when no workflow is released): the build stops, it does not pass with an empty repository."""
    from docflow.stores import world_store
    monkeypatch.setattr(world_store.Writer, "sync", lambda self, world, also=(), dirty=None: None)
    monkeypatch.setattr(world_store.Writer, "in_sync", lambda self, world, also=(), dirty=None: True)
    monkeypatch.setattr(U, "written_counts", lambda repo: {})
    with pytest.raises(U.UnionError, match="per workflow"):
        U.write(built, repo=None)


@pg
def test_the_namespace_digest_is_stable_and_finds_a_changed_row_or_file(written):
    repo, ns, files = written
    conn = repo._conn
    a = U.db_digest(conn, ns, files)
    assert U.db_digest(conn, ns, files) == a and a["files"]["count"] > 0
    assert any(t.endswith(".chunks") for t in a["tables"]) and all(n >= 0 for n, _ in a["tables"].values())
    s = next(t for t in a["tables"] if t.endswith(".chunks") and a["tables"][t][0] > 0)
    schema, table = s.split(".")
    import psycopg
    with conn.transaction():
        conn.execute("SET LOCAL session_replication_role = replica")
        conn.execute(f'UPDATE "{schema}".chunks SET content = content || %s WHERE ctid = (SELECT min(ctid) FROM "{schema}".chunks)', ("x",))
        b = U.db_digest(conn, ns, files)
        raise psycopg.Rollback()
    assert b["digest"] != a["digest"] and b["tables"][s] != a["tables"][s]
    f = next(p for p in sorted(files.rglob("*")) if p.is_file())
    old = f.read_bytes()
    f.write_bytes(old + b"x")
    try:
        assert U.db_digest(conn, ns, files)["files"] != a["files"]
    finally:
        f.write_bytes(old)
    assert U.db_digest(conn, ns, files) == a
