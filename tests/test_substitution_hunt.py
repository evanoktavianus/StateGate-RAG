"""The substitution control (evalkit.scaling.substitution), the Checker's four bug checks on a small pool, one test each, and the two properties the pilot data showed.

  1. documents: every hidden document is replaced by exactly one sibling and none is removed (at x1, where the corpus holds no sibling)
  2. passages: the replacement holds the pool document's passages, so the passage COUNT of arm Y is the pool's, not the original's; `check` does not compare it
  3. the hidden documents of an asker: the documents of which they read no version; a document read in one version is kept in every version
  4. the gold document is read by the asker, so it is never replaced; a replacement of a readable document is refused
  5. the asker reads the same passages (documents, versions, vectors) in X and Y; a changed vector or a missing passage is refused
  6. a replacement has its template's version count; a hidden document without a sibling 1 is refused
Run with PYTHONPATH=src:eval."""
from types import SimpleNamespace

import numpy as np
import pytest

from evalkit.scaling import substitution as SB

D = 4


class Pool:
    """pool_doc -> {version: number of passages}; the vector of pool row r is r+1 in every component."""
    def __init__(self, shape):
        self.shape, self._rows, n = shape, {}, 0
        for doc, versions in shape.items():
            for v, k in versions.items():
                self._rows[(doc, v)] = list(range(n, n + k))
                n += k

    def rows_of(self, doc, v):
        return self._rows[(doc, v)]

    def vectors(self, rows):
        return np.array([[r + 1.0] * D for r in rows], dtype=np.float32)


def sib(template, versions, pool_doc):
    return SimpleNamespace(id=f"{template}+1", template=template, versions=versions, pool_doc=pool_doc, j=1)


def corpus(docs):
    """rows (document, version) per passage and vectors, as the harness holds them: docs = {doc: {version: passages}}."""
    rows = [(d, v) for d, vs in docs.items() for v, k in vs.items() for _ in range(k)]
    return rows, np.array([[1000.0 + i] * D for i in range(len(rows))], dtype=np.float32)


ORIG = {"gold": {1: 3, 2: 3}, "other": {1: 4}, "h1": {1: 5, 2: 5}, "h2": {1: 6}}
READABLE = {"gold": 2, "other": 1}                        # the asker reads the newest of gold and the only version of other
POOL = Pool({"p1": {1: 2, 2: 2}, "p2": {1: 3}})            # shorter than the originals they replace: 2 + 2 passages for 10, 3 for 6
FIRST = {"h1": sib("h1", 2, "p1"), "h2": sib("h2", 1, "p2")}
VERSIONS = {"gold": 2, "other": 1, "h1": 2, "h2": 1}


def arm_y():
    rows, vecs = corpus(ORIG)
    return rows, vecs, *SB.substituted(rows, vecs, READABLE, FIRST, POOL)


def test_1_every_hidden_document_is_replaced_by_one_sibling_and_none_is_removed():
    rows, vecs, rows_y, vecs_y, used = arm_y()
    assert {d for d, _ in rows} == set(ORIG) and {d for d, _ in rows_y} == {"gold", "other", "h1+1", "h2+1"}
    assert len({d for d, _ in rows_y}) == len({d for d, _ in rows}) and [s.id for s in used] == ["h1+1", "h2+1"]
    assert {(d, v) for d, v in rows_y if d.endswith("+1")} == {("h1+1", 1), ("h1+1", 2), ("h2+1", 1)}      # every version of the template, the replacement's own


def test_2_the_replacement_has_the_pools_passage_count_and_check_does_not_compare_it():
    rows, vecs, rows_y, vecs_y, used = arm_y()
    assert len(rows) == 3 + 3 + 4 + 5 + 5 + 6 == 26 and len(rows_y) == 3 + 3 + 4 + 2 + 2 + 3 == 17          # the control's arm Y holds fewer passages here
    assert SB.check(rows, vecs, rows_y, vecs_y, READABLE, used, VERSIONS) == 7                              # and check accepts it: the count is not one of its checks


def test_3_hidden_means_no_readable_version_at_all():
    assert SB.hidden(list(ORIG), READABLE) == ["h1", "h2"]
    rows, vecs = corpus({"two": {1: 2, 2: 2}})
    rows_y, _, used = SB.substituted(rows, vecs, {"two": 1}, {}, POOL)        # an older version readable: the document stays whole, every version
    assert rows_y == rows and used == []


def test_4_the_gold_document_is_readable_and_never_replaced():
    rows, vecs, rows_y, vecs_y, used = arm_y()
    assert all(s.template != "gold" for s in used) and [(d, v) for d, v in rows_y if d == "gold"] == [(d, v) for d, v in rows if d == "gold"]
    wrong = FIRST | {"gold": sib("gold", 2, "p1")}
    rows2, vecs2 = corpus(ORIG)
    rows_y2, vecs_y2, used2 = rows2, vecs2, [wrong["gold"], *used]
    with pytest.raises(SB.SubstitutionError):
        SB.check(rows2, vecs2, rows_y2, vecs_y2, READABLE, used2, VERSIONS)                                  # a replacement of a readable document is refused


def test_5_the_asker_reads_the_same_passages_in_x_and_y():
    rows, vecs, rows_y, vecs_y, used = arm_y()
    bad = vecs_y.copy()
    i = rows_y.index(("gold", 2))                                         # a passage the asker reads
    bad[i] += 1
    with pytest.raises(SB.SubstitutionError, match="same passages"):
        SB.check(rows, vecs, rows_y, bad, READABLE, used, VERSIONS)
    with pytest.raises(SB.SubstitutionError, match="same passages"):
        SB.check(rows, vecs, rows_y[:i] + rows_y[i + 1:], np.delete(vecs_y, i, axis=0), READABLE, used, VERSIONS)


def test_6_a_replacement_has_its_templates_version_count_and_every_hidden_document_has_a_sibling():
    rows, vecs, rows_y, vecs_y, used = arm_y()
    with pytest.raises(SB.SubstitutionError, match="version count"):
        SB.check(rows, vecs, rows_y, vecs_y, READABLE, used, VERSIONS | {"h1": 3})
    with pytest.raises(SB.SubstitutionError, match="no sibling 1"):
        SB.substituted(rows, vecs, READABLE, {"h1": FIRST["h1"]}, POOL)
