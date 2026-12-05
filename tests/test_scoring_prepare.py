"""Keyword scoring is prepared for visible lists of up to SCORING_PREPARED_UP_TO versions per unit and planned each time above; every
other search statement follows `_prepare`."""
import contextlib
import threading

import pytest
from psycopg import sql

from docflow.stores import postgres_repository as pr
from docflow.stores.postgres_repository import SCORING_PREPARED_UP_TO, _PostgresIndex
from docflow.stores.search_index import DIMS


class _Rows:
    def fetchone(self):
        return (3, 3, 30)

    def fetchall(self):
        return []


class _Recorder:
    def __init__(self):
        self.sent = []

    def execute(self, query, params=None, prepare=None):
        self.sent.append((repr(query), prepare))
        return _Rows()


def _index(fold: bool) -> _PostgresIndex:
    ix = _PostgresIndex.__new__(_PostgresIndex)
    ix.unit = "u1"
    ix.repo = type("Repo", (), {})()
    ix.repo.fold_visible_filter, ix.repo._lock, ix.repo._conn = fold, threading.Lock(), _Recorder()
    ix.repo._x = lambda unit, table: sql.SQL(f"{unit}.{table}")

    @contextlib.contextmanager
    def read():
        yield ix.repo._conn
    ix.repo._read = read
    ix.t = {name: ix.repo._x("u1", name) for name in ("chunks", "chunk_words", "chunk_terms")}
    ix.repo._has_chunk_words = lambda unit: True
    return ix


def _kind(text: str) -> str:
    if "count(*), count(w.doc_id)" in text:
        return "visible passages"
    if "GROUP BY t.term" in text:
        return "term rows"
    if "ORDER BY score DESC" in text:
        return "scoring"
    if "embedding" in text:
        return "vector"
    raise AssertionError(f"a statement of no known kind: {text[:120]}")


def _prepare_flags(n: int) -> dict:
    """Each statement a keyword and a semantic search send for a visible list of n versions (none: a unit searched whole, as a folded
    index does), by kind, with the prepare flag it was sent with."""
    ix = _index(fold=n == 0)
    visible = {f"d{i}~0": 1 for i in range(n)}
    place = {d: i for i, d in enumerate(visible)}
    ix.keyword_stats(["word"], visible)
    ix.keyword_top(["word"], visible, [1.5], 10.0, 5, place)
    ix.similar([0.0] * DIMS, visible, 5)
    out: dict = {}
    for text, prepare in ix.repo._conn.sent:
        out.setdefault(_kind(text), []).append(prepare)
    return out


def test_scoring_is_prepared_up_to_312_versions_and_planned_each_time_above():
    assert SCORING_PREPARED_UP_TO == 312
    assert pr._prepare_scoring(1) is None and pr._prepare_scoring(312) is None and pr._prepare_scoring(313) is False
    at, above = _prepare_flags(312), _prepare_flags(313)
    assert at["scoring"] == [None] and above["scoring"] == [False]


@pytest.mark.parametrize("n, scoring, others", [(0, None, None), (312, None, None), (313, False, None), (999, False, None), (1000, False, False)])
def test_each_statement_is_sent_once_with_its_prepare_flag(n, scoring, others):
    flags = _prepare_flags(n)
    assert {k: len(v) for k, v in flags.items()} == {"visible passages": 1, "term rows": 1, "scoring": 1, "vector": 1}
    assert flags["scoring"] == [scoring]
    assert flags["visible passages"] == flags["term rows"] == flags["vector"] == [others]
    assert others == pr._prepare(n)


def test_long_lists_are_planned_each_time_for_every_statement():
    flags = _prepare_flags(pr.PREPARED_BELOW)
    assert all(v == [False] for v in flags.values())
