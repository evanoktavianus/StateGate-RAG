"""The search statements sent through the filter are pinned: their text, parameters and prepare flag, for short and long visible
lists and for one and two query words, and the service's split of a visible list over units, must equal what the engine sent when
its search was frozen (tests/data/search_statements_through_the_filter.json). The filter-cost measurement may change only what is
sent with the filter folded away."""
import contextlib
import json
import threading
from pathlib import Path

from psycopg import sql

from docflow.document_service.retrieve import PartitionedIndex
from docflow.stores.postgres_repository import _PostgresIndex
from docflow.stores.search_index import DIMS

PINNED = Path(__file__).resolve().parent / "data" / "search_statements_through_the_filter.json"


class _Rows:
    def fetchone(self):
        return (3, 3, 30)

    def fetchall(self):
        return []


def _read_on(ix):
    """The repository's `_read` for a recording connection: it yields the connection the test gave the fake repository."""
    @contextlib.contextmanager
    def read():
        yield ix.repo._conn
    return read


class _Recorder:
    def __init__(self):
        self.log = []

    def execute(self, query, params=None, prepare=None):
        self.log.append([repr(query), repr(params), repr(prepare)])
        return _Rows()


def _index():
    ix = _PostgresIndex.__new__(_PostgresIndex)
    ix.unit = "u1"
    ix.repo = type("Repo", (), {})()
    ix.repo.fold_visible_filter, ix.repo._lock, ix.repo._conn = False, threading.Lock(), _Recorder()
    ix.repo._x = lambda unit, table: sql.SQL(f"{unit}.{table}")
    ix.repo._read = _read_on(ix)
    ix.t = {name: ix.repo._x("u1", name) for name in ("chunks", "chunk_words", "chunk_terms")}
    ix.repo._has_chunk_words = lambda unit: True
    return ix


class _Repo:
    """A stand-in repository for the service's split of a visible list over two units."""
    fold_visible_filter = False

    def units_of_documents(self, docs):
        return {d: ("U1" if d < "m" else "U2") for d in docs}

    def index(self, unit):
        class Ix:
            def keyword_stats(self, terms, part):
                return len(part), 10 * len(part), [1] * len(terms)

            def keyword_top(self, terms, part, idf, avg, limit, place):
                return [(1.0, place[d], i) for i, d in enumerate(part)][:limit]

            def passages_by_key(self, keys):
                return {k: type("P", (), {"doc": "x", "row": k})() for k in keys}

            def similar(self, vector, part, limit):
                return [(1.0, type("P", (), {"doc": d, "row": i})()) for i, d in enumerate(part)][:limit]
        return Ix()


def _sent() -> list:
    out = []
    for visible in ({"a~0": 1}, {"a~0": 1, "b~0": 2}, {f"d{i}~0": 1 + i % 3 for i in range(1500)}):  # both sides of the prepare rule
        for terms in (["word"], ["two", "words"]):
            ix = _index()
            ix.keyword_stats(terms, visible)
            ix.keyword_top(terms, visible, [1.5] * len(terms), 10.0, 10, {d: i for i, d in enumerate(visible)})
            ix.similar([0.25] * DIMS, visible, 10)
            out.append({"visible": len(visible), "terms": terms, "statements": ix.repo._conn.log})
    pi = PartitionedIndex(_Repo())
    v = {"a~0": 1, "z~0": 2, "b~0": 1}
    out.append({"service": [[(s, p.row) for s, p in pi.search("one two", v, 5)], [(s, p.doc, p.row) for s, p in pi.similar([0.0] * DIMS, v, 5)]]})
    return json.loads(json.dumps(out))


def test_the_search_statements_through_the_filter_are_those_of_the_frozen_engine():
    assert _sent() == json.loads(PINNED.read_text())
