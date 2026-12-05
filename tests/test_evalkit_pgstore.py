"""evalkit.pgstore: a world and its corpus written into PostgreSQL answer a search like the in-memory corpus does (needs DATABASE_URL, else skipped)."""

import array
import os
import secrets

import pytest

from docflow.stores.search_index import Corpus
from conftest_ministry import world  # noqa: F401

pytestmark = pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="DATABASE_URL is not set: PostgreSQL is not tested")

DIMS = 1536


def vector(seed: float) -> list[float]:
    """Vectors that point in different directions, so no two similarities tie (on an exact tie the two stores may order the passages differently)."""
    return [seed, 1.0 - seed] + [0.0] * (DIMS - 2)


def build(world):
    world.add_document("d1", "ws", "ann", "knowledge_asset")
    world.add_document("d2", "ws", "bob", "knowledge_asset")
    corpus = Corpus([], array.array("f"))
    corpus.add("d1", 1, ["alpha beta gamma", "delta epsilon alpha"], [vector(1.0), vector(0.5)])
    corpus.add("d2", 1, ["beta gamma", "zeta alpha"], [vector(0.2), vector(0.9)])
    return corpus


def test_the_index_in_postgresql_answers_like_the_corpus(world):
    from evalkit import pgstore

    corpus = build(world)
    index = pgstore.LazyIndex(world, corpus, "unit-test-" + secrets.token_hex(4))
    try:
        for user in ("ann", "bob", "u1b", "ext"):
            visible = world.visible(user, for_search=True)
            for query in ("alpha", "beta gamma", "nothing here"):
                a, b = index.search(query, visible, 5), corpus.search(query, visible, 5)
                assert [(p.doc, p.version, p.seq) for _, p in a] == [(p.doc, p.version, p.seq) for _, p in b], (user, query)
            a, b = index.similar(vector(1.0), visible, 5), corpus.similar(vector(1.0), visible, 5)
            assert [(p.doc, p.version, p.seq) for _, p in a] == [(p.doc, p.version, p.seq) for _, p in b], user
        assert world.visible("ext", for_search=True) == {}  # the outsider sees nothing, here and in PostgreSQL
    finally:
        index.drop()


def test_a_second_index_for_the_same_world_reuses_what_was_loaded(world):
    from evalkit import pgstore

    corpus = build(world)
    key = "unit-test-" + secrets.token_hex(4)
    first = pgstore.LazyIndex(world, corpus, key)
    second = pgstore.LazyIndex(world, corpus, key)
    try:
        first.search("alpha", world.visible("ann", for_search=True), 5)
        # the second one finds the marker and loads nothing: making it fail on any load proves it
        second._load = lambda repo: (_ for _ in ()).throw(AssertionError("loaded twice"))
        assert second.search("alpha", world.visible("ann", for_search=True), 5)
    finally:
        first.drop()


# ── processes that start at once on a fresh database ──

STARTED_AT_ONCE = r'''
import os, sys, time
start, kind, key = float(sys.argv[1]), sys.argv[2], sys.argv[3]
import psycopg
from evalkit import pgstore
if kind == "index":
    import array
    from docflow import Machine
    from docflow.stores.search_index import Corpus
    from docflow.stores.world import World
    w = World({"knowledge_asset": Machine.load(os.environ["WORKFLOW_FILE"])})
    w.set_release_rights(release_by="anyone", approve_by="anyone")
    w.add_org("O1")
    for u in ("ann", "bob"):
        w.add_user(u, "O1", unit="U1")
    w.add_workspace("ws", "O1", {"ann": "contributor", "bob": "contributor"})
    w.add_document("d1", "ws", "ann", "knowledge_asset")
    corpus = Corpus([], array.array("f"))
    corpus.add("d1", 1, ["alpha beta"], [[1.0] + [0.0] * 1535])
    index = pgstore.LazyIndex(w, corpus, key)
    time.sleep(max(0.0, start - time.time()))
    print(len(index.search("alpha", w.visible("ann", for_search=True), 5)))
else:
    conn = psycopg.connect(os.environ["DATABASE_URL"], autocommit=True)
    time.sleep(max(0.0, start - time.time()))
    pgstore.ensure_marker_table(conn)
    print("ok")
'''


@pytest.fixture
def fresh_database():
    """A new, empty database on the same server (with pgvector), dropped afterwards: no marker table exists in it yet."""
    import psycopg
    from psycopg.conninfo import make_conninfo

    name = "evp_fresh_" + secrets.token_hex(4)
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as admin:
        try:
            admin.execute(f'CREATE DATABASE "{name}"')
        except psycopg.Error as error:
            pytest.skip(f"cannot create a database for this test: {error}")
    url = make_conninfo(os.environ["DATABASE_URL"], dbname=name)
    try:
        with psycopg.connect(url, autocommit=True) as c:
            c.execute("CREATE EXTENSION IF NOT EXISTS vector")
            assert c.execute("SELECT to_regclass('public.evp_loaded')").fetchone()[0] is None
        yield url
    finally:
        with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as admin:
            admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def start_at_once(url, kind, n, tmp_path):
    """`n` processes that each do `kind` at the same moment (a start time a few seconds ahead, after their imports); their exit codes and output."""
    import subprocess
    import sys
    import time
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    script = tmp_path / "at_once.py"
    script.write_text(STARTED_AT_ONCE)
    env = {**os.environ, "DATABASE_URL": url, "PYTHONPATH": f"{root / 'src'}:{root / 'eval'}", "WORKFLOW_FILE": str(root / "workflows" / "knowledge_asset.yml")}
    start = time.time() + 8
    procs = [subprocess.Popen([sys.executable, str(script), str(start), kind, f"at-once-{secrets.token_hex(4)}"], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for _ in range(n)]
    return [(p.wait(timeout=300), p.stdout.read()) for p in procs]


def test_many_processes_create_the_marker_table_at_once_on_a_fresh_database(fresh_database, tmp_path):
    results = start_at_once(fresh_database, "marker", 8, tmp_path)
    assert all(code == 0 for code, _ in results), results
    import psycopg

    with psycopg.connect(fresh_database) as c:
        assert c.execute("SELECT to_regclass('public.evp_loaded')").fetchone()[0] is not None


def test_two_indexes_opened_at_once_on_a_fresh_database_both_load(fresh_database, tmp_path):
    """Two processes, each with its own world (its own namespace), open their index at the same moment: both create, load and answer."""
    results = start_at_once(fresh_database, "index", 2, tmp_path)
    assert [(code, out.strip().splitlines()[-1] if out.strip() else "") for code, out in results] == [(0, "1"), (0, "1")], results
    import psycopg

    with psycopg.connect(fresh_database) as c:
        assert c.execute("SELECT count(*) FROM public.evp_loaded").fetchone()[0] == 2
