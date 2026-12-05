"""The filter-cost measurement uses the repository's own search statements. The filter is the visible list together with keyword
scoring's join on (document, version); folded, the list condition is written as (TRUE OR condition) and the join is on the
document alone, and nothing else in any statement changes."""
import contextlib
import os

import pytest

from docflow.stores.postgres_repository import _PostgresIndex
from docflow.stores.search_index import DIMS


class _Repo:
    fold_visible_filter = False


def _read_on(ix):
    """The repository's `_read` for a recording connection: it yields the connection the test gave the fake repository."""
    @contextlib.contextmanager
    def read():
        yield ix.repo._conn
    return read


def _index(fold: bool) -> _PostgresIndex:
    ix = _PostgresIndex.__new__(_PostgresIndex)
    ix.repo = _Repo()
    ix.repo.fold_visible_filter = fold
    return ix


def test_the_folded_condition_is_the_same_condition_made_always_true():
    clause = "(c.doc_id, c.version) IN " + _PostgresIndex.VISIBLE
    assert _index(False)._filter(clause) == clause
    assert _index(True)._filter(clause) == f"(TRUE OR {clause})"


def test_the_folded_condition_keeps_every_placeholder():
    clause = "(doc_id, version) IN (SELECT * FROM unnest(%s::text[], %s::int[]))"
    assert _index(True)._filter(clause).count("%s") == clause.count("%s")


class _Rows:
    def fetchone(self):
        return (3, 3, 30)

    def fetchall(self):
        return []


class _Recorder:
    def __init__(self):
        self.statements, self.params = [], []

    def execute(self, query, params=None, prepare=None):
        self.statements.append(repr(query))
        self.params.append(params)
        return _Rows()


def _statements(fold: bool) -> list[str]:
    """Every statement keyword search and semantic search send, with each piece of the visible-list filter replaced by <FILTER>."""
    import threading
    from psycopg import sql

    ix = _PostgresIndex.__new__(_PostgresIndex)
    ix.unit = "u1"
    ix.repo = type("Repo", (), {})()
    ix.repo.fold_visible_filter, ix.repo._lock, ix.repo._conn = fold, threading.Lock(), _Recorder()
    ix.repo._x = lambda unit, table: sql.SQL(f"{unit}.{table}")
    ix.repo._read = _read_on(ix)
    ix.t = {name: ix.repo._x("u1", name) for name in ("chunks", "chunk_words", "chunk_terms")}
    ix.repo._has_chunk_words = lambda unit: True
    pieces = []
    for name in ("_filter", "_versions_of"):
        real = getattr(_PostgresIndex, name)

        def wrapped(*a, _real=real):
            out = _real(ix, *a)
            pieces.append(out)
            return out
        setattr(ix, name, wrapped)
    # folded, a unit is searched whole with an empty part, as PartitionedIndex's units do (a visible list is refused then)
    visible = {} if fold else {"a~0": 1, "b~0": 2}
    ix.keyword_stats(["word"], visible)
    ix.keyword_top(["word"], visible, [1.5], 10.0, 10, {} if fold else {"a~0": 0, "b~0": 1})
    ix.similar([0.0] * DIMS, visible, 10)
    out = []
    ix.params = ix.repo._conn.params
    for s in ix.repo._conn.statements:
        for p in sorted(set(pieces), key=len, reverse=True):
            s = s.replace(p, "<FILTER>")
        out.append(s)
    return out, pieces, ix.params


def _lists(params) -> list:
    """The visible list among what a statement was sent (positional or named parameters): the lists that name a visible document."""
    values = params.values() if isinstance(params, dict) else (params or ())
    return [v for v in values if isinstance(v, list) and "a~0" in v]


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="DATABASE_URL is not set: PostgreSQL is not tested")
def test_settle_vacuums_and_checkpoints_and_says_so():
    """settle() leaves every page of a freshly loaded table all-visible and a checkpoint after the load; a settle that did neither
    would leave relallvisible at 0 and the redo point before the load."""
    import secrets
    from evalkit.scaling.common import connect, settle
    conn = connect()
    t = "settle_" + secrets.token_hex(3)  # a table of this process's own
    conn.execute(f"DROP TABLE IF EXISTS {t}")
    conn.execute(f"CREATE TABLE {t} AS SELECT g AS n, repeat('x', 200) AS pad FROM generate_series(1, 20000) g")
    before = conn.execute("SELECT pg_current_wal_insert_lsn()").fetchone()[0]
    try:
        settle(conn, [t])
        pages, visible = conn.execute(f"SELECT relpages, relallvisible FROM pg_class WHERE oid = '{t}'::regclass").fetchone()
        assert pages > 0 and visible == pages
        assert conn.execute("SELECT redo_lsn >= %s::pg_lsn FROM pg_control_checkpoint()", (before,)).fetchone()[0]
    finally:
        conn.execute(f"DROP TABLE {t}")


def test_units_are_searched_whole_only_with_the_filter_folded_away():
    from docflow.document_service.retrieve import PartitionedIndex
    repo = type("Repo", (), {"fold_visible_filter": False})()
    import pytest as _pytest
    with _pytest.raises(ValueError):
        PartitionedIndex(repo).search("zebra", {}, 10, units=["U1"])
    with _pytest.raises(ValueError):
        PartitionedIndex(repo).similar([0.0] * DIMS, {}, 10, units=["U1"])


def test_with_the_filter_folded_away_a_unit_refuses_a_visible_list():
    import threading
    from psycopg import sql
    ix = _PostgresIndex.__new__(_PostgresIndex)
    ix.unit, ix.repo = "u1", type("Repo", (), {})()
    ix.repo.fold_visible_filter, ix.repo._lock, ix.repo._conn = True, threading.Lock(), _Recorder()
    ix.repo._x = lambda unit, table: sql.SQL(f"{unit}.{table}")
    ix.repo._read = _read_on(ix)
    ix.t = {name: ix.repo._x("u1", name) for name in ("chunks", "chunk_words", "chunk_terms")}
    ix.repo._has_chunk_words = lambda unit: True
    for call in (lambda: ix.keyword_stats(["w"], {"a~0": 1}), lambda: ix.similar([0.0] * DIMS, {"a~0": 1}, 10),
                 lambda: ix.keyword_top(["w"], {"a~0": 1}, [1.0], 1.0, 10, {"a~0": 0})):
        with pytest.raises(ValueError):
            call()
    assert ix.repo._conn.statements == []  # refused before anything was sent


def test_the_service_refuses_a_visible_list_while_the_filter_is_folded_away():
    from docflow.document_service.retrieve import PartitionedIndex
    repo = type("Repo", (), {"fold_visible_filter": True})()
    for call in (lambda: PartitionedIndex(repo).search("zebra", {"a~0": 1}, 10), lambda: PartitionedIndex(repo).similar([0.0] * DIMS, {"a~0": 1}, 10)):
        with pytest.raises(ValueError):
            call()


def test_the_reference_searches_every_unit_holding_a_document_the_asker_may_read():
    from types import SimpleNamespace as N
    from evalkit.scaling.common import reference_units
    # d3 is shared with the asker from another organisation's unit: the reference must hold that unit too
    docs = {"d1": N(unit="U1"), "d2": N(unit="U1"), "d3": N(unit="U9"), "d4": N(unit="U5")}
    world = N(documents=docs, unit_of=lambda doc: doc.unit)
    assert reference_units(world, {"d1": 1, "d3": 2}) == ["U1", "U9"]
    assert reference_units(world, {"d2": 1}) == ["U1"]
