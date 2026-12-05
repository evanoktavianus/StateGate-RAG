"""The repository with a pool of connections for reads (`pool_size`): reads of several threads run at the same time, a thread inside a transaction reads
what it has written, and a read made by another thread sees only what has been committed. Needs DATABASE_URL (PostgreSQL with pgvector)."""

import os
import secrets
import threading
import time

import pytest

DATABASE_URL = os.environ.get("DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL is not set: the PostgreSQL repository is not tested")


@pytest.fixture
def repo(tmp_path):
    pytest.importorskip("psycopg_pool")
    from docflow.stores.postgres_repository import PostgresRepository

    r = PostgresRepository(DATABASE_URL, tmp_path / "files", namespace="t" + secrets.token_hex(4), pool_size=4)
    try:
        yield r
    finally:
        r.drop_all()
        r.close()


def test_reads_of_several_threads_run_at_the_same_time(repo):
    def read():
        with repo._read() as conn:
            conn.execute("SELECT pg_sleep(0.5)")

    threads = [threading.Thread(target=read) for _ in range(4)]
    t0 = time.perf_counter()
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert time.perf_counter() - t0 < 1.2  # one after another it would take 2 s


def test_a_read_waits_for_nothing_while_another_thread_writes(repo):
    repo.put_org("O1")
    inside, go, got = threading.Event(), threading.Event(), {}

    def write():
        with repo.transaction():
            repo.put_org("O2")
            got["own"] = repo.orgs()  # the thread sees its own uncommitted write
            inside.set()
            go.wait(10)

    w = threading.Thread(target=write)
    w.start()
    assert inside.wait(10)
    t0 = time.perf_counter()
    other = repo.orgs()  # another thread: no wait for the open transaction, and only what is committed
    assert time.perf_counter() - t0 < 1.0 and other == ["O1"]
    go.set()
    w.join(10)
    assert got["own"] == ["O1", "O2"] and repo.orgs() == ["O1", "O2"]


def test_a_rolled_back_write_is_never_seen(repo):
    repo.put_org("O1")
    with pytest.raises(RuntimeError):
        with repo.transaction():
            repo.put_org("O2")
            raise RuntimeError("stop")
    assert repo.orgs() == ["O1"]
    assert repo._tx_owner is None and repo._tx_depth == 0


def test_the_pool_has_the_size_asked_for(repo):
    stats = repo._pool.get_stats()
    assert stats["pool_min"] == stats["pool_max"] == 4 and stats["pool_size"] == 4


def _passages(n=2, version=1):
    from docflow.stores.repository import PassageIn
    from docflow.stores.search_index import DIMS

    return [PassageIn(i, (1, 1), "b", f"alpha text {version} {i}", tuple([0.1] * DIMS)) for i in range(n)]


def test_pooled_connections_are_autocommit(repo):
    for _ in range(4):
        with repo._pool.connection() as conn:
            assert conn.autocommit
            conn.execute("SELECT 1")
            assert conn.info.transaction_status == 0  # idle: no transaction is left open by a read


def test_a_unit_another_process_registered_is_found_with_a_pool_of_one(tmp_path):
    """The schema of a unit the repository has not seen is looked up before a read holds its connection: with a pool of one, a read that asked the pool for a second
    connection would wait for the first."""
    from docflow.stores.postgres_repository import PostgresRepository
    from docflow.stores.repository import DocumentRecord

    ns = "t" + secrets.token_hex(4)
    a = PostgresRepository(DATABASE_URL, tmp_path / "files", namespace=ns)
    b = PostgresRepository(DATABASE_URL, tmp_path / "files", namespace=ns, pool_size=1, pool_timeout=5)
    try:
        a.put_org("O")
        a.put_unit("U9", "O")  # b has not seen this unit
        a.put_document(DocumentRecord("d1", "U9", "wf", "u1", "", ()))
        a.ingest_version("U9", "d1", 1, b"x", _passages())
        t0 = time.perf_counter()
        assert [d.doc_id for d in b.documents()] == ["d1"]
        assert [v.version for v in b.versions("U9", "d1")] == [1] and b.read_version("U9", "d1", 1) == b"x" and b.events("U9", "d1") == []
        assert time.perf_counter() - t0 < 4
    finally:
        a.drop_all()
        a.close()
        b.close()


def test_a_whole_write_and_its_read_back_in_one_transaction(repo):
    """What the write-through does for a new unit: the unit, a document, a version and the reads of them, all inside one transaction. The reads see the uncommitted
    rows (they are on the writer connection) and the passages are counted at the ingest."""
    from docflow.stores.repository import DocumentRecord

    with repo.transaction():
        repo.put_org("O")
        repo.put_unit("U2", "O")
        repo.put_document(DocumentRecord("d1", "U2", "wf", "u1", "", ()))
        repo.ingest_version("U2", "d1", 1, b"x", _passages(3))
        assert [v.version for v in repo.versions("U2", "d1")] == [1]
        assert [d.doc_id for d in repo.documents()] == ["d1"]
        assert {p.seq for _, p in repo.index("U2").search("alpha text", {"d1": 1}, 10)} == {0, 1, 2}
    with repo._lock:
        words = repo._conn.execute(sql_count(repo, "U2", "chunk_words")).fetchone()[0]
        terms = repo._conn.execute(sql_count(repo, "U2", "chunk_terms")).fetchone()[0]
    assert words == 3 and terms > 0  # written at the ingest, not left for the first search
    assert [v.version for v in repo.versions("U2", "d1")] == [1]  # and still there after the commit, from the pool


def sql_count(repo, unit, table):
    return f"SELECT count(*) FROM {repo._x(unit, table).as_string(repo._conn)}"


def test_a_search_for_one_version_never_returns_the_passages_of_another(repo):
    from docflow.stores.repository import DocumentRecord

    repo.put_org("O")
    repo.put_unit("U1", "O")
    repo.put_document(DocumentRecord("d1", "U1", "wf", "u1", "", ()))
    repo.ingest_version("U1", "d1", 1, b"x", _passages(3, 1))
    stop, bad = threading.Event(), []

    def searcher():
        idx = repo.index("U1")
        while not stop.is_set():
            bad.extend(p.version for _, p in idx.search("alpha text", {"d1": 1}, 20) if p.version != 1)
            bad.extend(p.version for _, p in idx.similar([0.1] * len(_passages(1)[0].vector), {"d1": 1}, 20) if p.version != 1)

    ts = [threading.Thread(target=searcher) for _ in range(3)]
    [t.start() for t in ts]
    for v in (2, 3, 4):
        repo.ingest_version("U1", "d1", v, b"x", _passages(3, v))
    time.sleep(0.2)
    stop.set()
    [t.join(10) for t in ts]
    assert bad == []


def test_the_passages_of_a_version_are_that_versions_alone(repo):
    from docflow.stores.repository import DocumentRecord

    repo.put_org("O")
    repo.put_unit("U1", "O")
    repo.put_document(DocumentRecord("d1", "U1", "wf", "u1", "", ()))
    for v, n in ((1, 2), (2, 3)):
        repo.ingest_version("U1", "d1", v, b"x", _passages(n, v))
    idx = repo.index("U1")
    assert {(p.version, p.seq) for p in idx.passages_of("d1", 1)} == {(1, 0), (1, 1)}
    assert {(p.version, p.seq) for p in idx.passages_of("d1", 2)} == {(2, 0), (2, 1), (2, 2)}
    assert idx.passages_of("d1", 3) == []


@pytest.mark.parametrize("call", ["versions", "read_version", "events"])
def test_each_read_of_a_cold_repository_takes_one_connection_only(tmp_path, call):
    """Each read, called first on a repository that has not seen the unit and has a pool of one, looks the unit up before it takes its connection."""
    from docflow.stores.postgres_repository import PostgresRepository
    from docflow.stores.repository import DocumentRecord

    ns = "t" + secrets.token_hex(4)
    a = PostgresRepository(DATABASE_URL, tmp_path / "files", namespace=ns)
    b = PostgresRepository(DATABASE_URL, tmp_path / "files", namespace=ns, pool_size=1, pool_timeout=3)
    try:
        a.put_org("O")
        a.put_unit("U9", "O")
        a.put_document(DocumentRecord("d1", "U9", "wf", "u1", "", ()))
        a.ingest_version("U9", "d1", 1, b"x", _passages())
        assert "U9" not in b._schemas  # b opened before the unit existed
        got = {"versions": lambda: [v.version for v in b.versions("U9", "d1")], "read_version": lambda: b.read_version("U9", "d1", 1), "events": lambda: b.events("U9", "d1")}[call]()
        assert got in ([1], b"x", [])
    finally:
        a.drop_all()
        a.close()
        b.close()


def test_a_unit_registered_in_a_transaction_that_rolls_back_is_forgotten(repo):
    from docflow.stores.repository import DocumentRecord, UnknownUnit

    repo.put_org("O")
    with pytest.raises(RuntimeError):
        with repo.transaction():
            repo.put_unit("U7", "O")
            assert "U7" in [u for u in repo.units()]
            repo._unit("U7")  # the schema is cached inside the transaction
            raise RuntimeError("stop")
    assert "U7" not in repo.units()
    with pytest.raises(UnknownUnit):
        repo._unit("U7")
    with pytest.raises(UnknownUnit):
        repo.put_document(DocumentRecord("d1", "U7", "wf", "u1", "", ()))
