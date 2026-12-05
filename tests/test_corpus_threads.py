"""Several threads searching by meaning at once, on a corpus whose matrix is not built yet: all of them get the same answer."""

import array
import threading
import time

import pytest

from docflow.stores import search_index
from docflow.stores.search_index import DIMS, Corpus

pytestmark = pytest.mark.skipif(search_index._np is None, reason="numpy is not installed: the search runs without a matrix")


def corpus():
    c = Corpus([], array.array("f"))
    for i in range(40):
        c.add(f"d{i}", 1, [f"text {i}"], [[(i + 1) * (j % 7 + 1) / 1000.0 for j in range(DIMS)]])
    return c


def test_threads_searching_by_meaning_while_the_matrix_is_built_all_get_the_same_answer(monkeypatch):
    c = corpus()
    visible = {f"d{i}": 1 for i in range(40)}
    query = [float(j % 5 + 1) for j in range(DIMS)]
    expected = [(round(s, 6), p.doc) for s, p in c.similar(query, visible, 5)]
    c._matrix = c._norms = None  # as after an addition: the next search builds them
    real = search_index._np.linalg.norm
    monkeypatch.setattr(search_index._np.linalg, "norm", lambda *a, **k: (time.sleep(0.3), real(*a, **k))[1])  # building takes a while
    results, errors, start = [], [], threading.Barrier(6)

    def search():
        try:
            start.wait()
            results.append([(round(s, 6), p.doc) for s, p in c.similar(query, visible, 5)])
        except Exception as error:  # noqa: BLE001
            errors.append(repr(error))

    threads = [threading.Thread(target=search) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert errors == [] and results == [expected] * 6


def test_adding_passages_is_all_or_nothing_and_vectors_always_match_the_passages():
    c = corpus()
    n, vectors = len(c.passages), len(c._embeddings)
    good = [[0.1] * DIMS]
    for bad in ([[0.1] * DIMS, [0.2] * DIMS], [[0.1] * (DIMS - 1)], None):
        with pytest.raises(ValueError):
            c.add("new", 1, ["one passage"], bad)
        assert len(c.passages) == n and len(c._embeddings) == vectors and ("new", 1) not in c.by_version
    c.add("new", 1, ["one passage"], good)
    assert len(c.passages) == n + 1 and len(c._embeddings) == vectors + DIMS and c.passages_of("new", 1)[0].row == n
