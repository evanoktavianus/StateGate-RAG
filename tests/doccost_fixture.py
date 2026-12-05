"""A tiny collection for the document-cost tests: the first documents of the synthetic manifest (eval/data/documents/docs.json) replayed into a
World under `policy_analysis`, with made-up passages and vectors (a few words of a small vocabulary; some passages repeated word for word and
vector for vector, so that scores tie), written to a PostgreSQL namespace of its own by the engine's writer."""
from __future__ import annotations

import array
import os
import random
import secrets
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATABASE_URL = os.environ.get("DATABASE_URL")
WORDS = ["pajak", "data", "digital", "lintas", "batas", "survei", "usaha", "kebijakan", "anggaran", "laporan", "unit", "versi"]
QUERIES = ["pajak digital", "survei usaha lintas batas", "anggaran laporan", "kebijakan data versi"]


def needs_postgres():
    if not DATABASE_URL:
        pytest.skip("DATABASE_URL is not set: the document-cost tests need PostgreSQL with pgvector")
    import psycopg

    with psycopg.connect(DATABASE_URL, autocommit=True) as c:
        if not c.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'").fetchone():
            pytest.skip("no pgvector in the database at DATABASE_URL")


def tiny_world(n_docs: int = 12):
    from docflow import Machine
    from docflow.support import synthetic

    docs, identity = synthetic.load(ROOT / "eval/data/documents/docs.json")
    return synthetic.build_world({"policy_analysis": Machine.load(ROOT / "tests/fixtures/policy_analysis.yml")}, docs[:n_docs], identity,
                                 release_by="anyone", approve_by="anyone")


def tiny_corpus(world, per_version: int = 3, seed: int = 7):
    from docflow.stores.search_index import DIMS, Corpus, Passage

    rng = random.Random(seed)
    shared_text = "pajak digital lintas batas"
    shared_vec = [rng.gauss(0, 1) for _ in range(DIMS)]
    passages, flat = [], array.array("f")
    for d, doc in world.documents.items():
        for v in range(1, doc.timeline.version + 1):
            for s in range(per_version):
                if s == 0:  # the same passage in every version of every document: ties in both rankings
                    text, vec = shared_text, shared_vec
                else:
                    text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(4, 12))) + f" {d} v{v}"
                    vec = [rng.gauss(0, 1) for _ in range(DIMS)]
                passages.append(Passage(d, v, s, (1, 1), f"{d} / section {s}", text, len(passages)))
                flat.extend(vec)
    return Corpus(passages, flat)


def query_vector(seed: int):
    from docflow.stores.search_index import DIMS

    rng = random.Random(seed)
    return [rng.gauss(0, 1) for _ in range(DIMS)]


@pytest.fixture
def tiny(tmp_path):
    """(dsn, namespace, files folder) of a freshly written tiny collection; dropped afterwards."""
    needs_postgres()
    from docflow.stores.world_store import save_world
    from evalkit.doccost import store

    ns = "dct" + secrets.token_hex(4)
    world = tiny_world()
    corpus = tiny_corpus(world)
    files = tmp_path / "files"
    repo = store.open_repository(DATABASE_URL, ns, files)
    people = sorted(world.users)
    save_world(world, repo, corpus, released_by=people[0], approved_by=people[1])
    repo.close()
    conn = store.connect(DATABASE_URL)
    store.analyze(conn, store.namespace_schemas(conn, ns))  # every page all-visible, as a run requires of its collection
    conn.close()  # no session of the fixture stays open during the test
    try:
        yield DATABASE_URL, ns, files
    finally:
        conn = store.connect(DATABASE_URL)
        for schema in [r[0] for r in conn.execute("SELECT nspname FROM pg_namespace WHERE starts_with(nspname, %s)", (ns,)).fetchall()]:
            conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        conn.execute("DELETE FROM doccost_meta.copies WHERE namespace = %s", (ns,)) if conn.execute("SELECT to_regclass('doccost_meta.copies')").fetchone()[0] else None
        conn.close()
