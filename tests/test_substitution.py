"""The substitution control's shared part (eval/evalkit/scaling/substitution.py): which documents are replaced, by which sibling, with
which passages, and the checks that stop a substitution that changes what the asker reads; with the fake pool of tests/growth_fake.py."""
import numpy as np
import pytest

import growth_fake
from evalkit.scaling import growth
from evalkit.scaling import substitution as SB


def _rows():
    """x1: a (2 versions, 2 passages each), b (1 version, 1 passage), c (1 version, 2 passages); 4-dim vectors."""
    rows = [("a", 1), ("a", 1), ("a", 2), ("a", 2), ("b", 1), ("c", 1), ("c", 1)]
    return rows, np.arange(len(rows) * 4, dtype=np.float32).reshape(len(rows), 4) + 1


def _first(pool):
    templates = {"w": {"a": ("t", "id", 2, "U0", ("k",)), "b": ("t", "id", 1, "U1", ("k",)), "c": ("t", "id", 1, "U0", ("k",))}}
    sibs = growth_fake.siblings({d: t[:4] for d, t in templates["w"].items()}, pool, 2)
    return {s.template: s for s in sibs}, {"a": 2, "b": 1, "c": 1}


@pytest.fixture
def pool(monkeypatch):
    return growth_fake.install(monkeypatch)


def test_every_hidden_document_is_replaced_by_its_sibling_where_it_stood(pool):
    rows, vecs = _rows()
    first, versions = _first(pool)
    readable = {"b": 1}
    assert SB.hidden([d for d, _ in rows], readable) == ["a", "c"]
    ry, vy, used = SB.substituted(rows, vecs, readable, first, pool)
    # a's sibling (2 versions, one passage each in the fake pool) where a stood, then b, then c's sibling (1 version)
    assert ry == [("a+1", 1), ("a+1", 2), ("b", 1), ("c+1", 1)] and [s.template for s in used] == ["a", "c"]
    assert np.array_equal(vy[2], vecs[4]) and np.array_equal(vy[0], pool.vectors(pool.rows_of(first["a"].pool_doc, 1))[0])
    assert SB.check(rows, vecs, ry, vy, readable, used, versions) == 1
    assert SB.sibling_passages(first["a"], pool) == [("a+1", 1, 0, pool.rows_of(first["a"].pool_doc, 1)[0]),
                                                     ("a+1", 2, 0, pool.rows_of(first["a"].pool_doc, 2)[0])]


def test_a_document_read_at_one_version_keeps_every_version(pool):
    rows, vecs = _rows()
    first, versions = _first(pool)
    ry, _, used = SB.substituted(rows, vecs, {"a": 2}, first, pool)
    assert ry[:4] == rows[:4] and [s.template for s in used] == ["b", "c"]


def test_a_hidden_document_without_a_sibling_stops(pool):
    rows, vecs = _rows()
    first, _ = _first(pool)
    del first["c"]
    with pytest.raises(SB.SubstitutionError, match="c has no sibling 1"):
        SB.substituted(rows, vecs, {"b": 1}, first, pool)


def test_each_planted_fault_of_a_substitution_is_caught(pool):
    rows, vecs = _rows()
    first, versions = _first(pool)
    readable = {"b": 1}
    ry, vy, used = SB.substituted(rows, vecs, readable, first, pool)
    with pytest.raises(SB.SubstitutionError, match="version count"):  # a replacement of another version count
        SB.check(rows, vecs, ry, vy, readable, [growth.Sibling(used[0].id, "a", 1, used[0].pool_doc, 1)] + used[1:], versions)
    with pytest.raises(SB.SubstitutionError, match="replace a readable document"):  # a readable document replaced
        SB.check(rows, vecs, ry, vy, {"b": 1, "a": 1}, used, versions)
    changed = vy.copy()
    changed[2] += 1  # the readable passage's vector differs in Y
    with pytest.raises(SB.SubstitutionError, match="does not read the same passages"):
        SB.check(rows, vecs, ry, changed, readable, used, versions)
    with pytest.raises(SB.SubstitutionError, match="does not read the same passages"):  # the readable passage dropped from Y
        SB.check(rows, vecs, ry[:2] + ry[3:], np.delete(vy, 2, axis=0), readable, used, versions)


def test_first_siblings_takes_sibling_1_of_the_one_allocation(pool, monkeypatch):
    seen = []

    def siblings_all(worlds, p, k):
        seen.append(k)
        merged = {d: t[:4] for w in worlds.values() for d, t in w.items()}
        return {"w": growth_fake.siblings(merged, p, k)}
    monkeypatch.setattr(growth, "siblings_all", siblings_all)
    templates = {"w": {"a": ("t", "id", 2, "U0", ("k",)), "b": ("t", "id", 1, "U1", ("k",))}}
    got = SB.first_siblings(templates, pool)
    assert seen == [2] and {d: s.id for d, s in got.items()} == {"a": "a+1", "b": "b+1"} and all(s.j == 1 for s in got.values())
