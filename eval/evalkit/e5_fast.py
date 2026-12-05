"""A faster search for the E5 reference arms at large sizes, with the same results as `Corpus.search` and `Corpus.similar`: the same passages, the same scores (to the bit),
the same order including ties. It is imported only by `evalkit.e5_runner`; `search_index.py`, `retrieval_utility.py` and `e5_scale.py` do not use it.

Why: at x10 the two reference arms search every passage of the repository (about 300,000 to 450,000) for each of up to eight searches per question. `Corpus.search` walks every
candidate passage in Python for each query term, and `Corpus.similar` copies the candidate rows of the matrix (about 2-3 GB) for every query.

What changes, and why the results do not:

  BM25 (`search`)  the postings of a term (the rows that hold it, and their term counts) are read from the corpus once, the first time a term is asked for, and kept; the
                   candidate rows of a scope are turned into a position array once per scope object (a scope that is the same dict or object for every question, as the newest-version
                   and every-version scopes are, is made once). For a query: df of each term = the postings inside the scope; the average length = the integer sum of the
                   candidates' lengths over their number, as before; each term adds, to the rows that hold it, the same expression in the same order (idf and the length
                   normalisation are IEEE double operations on the same operands, accumulated term by term from 0.0), and a row is kept when its score is above 0; the order is
                   by score (largest first), ties by position in the candidate list, which is the order of the stable sort of the original.
  meaning (`similar`)  the candidate rows of a large scope that is the same object for every question are copied once and kept; the same product (matrix of the candidates times
                   the query vector, one vector at a time, so the same routine gives the same numbers), the same norms, the same stable argsort.

`install()` replaces `Corpus.search` and `Corpus.similar` for the process; `uninstall()` puts the originals back (the identity tests use it). Memory: the postings of the terms
asked for (a term of df d holds 12 bytes per row), and the one kept copy of the candidate matrix (about 4 bytes x 1536 per candidate passage: 1.9 GB for the newest-version scope,
2.8 GB for every version at x10); a scope smaller than KEEP_ROWS is not kept.
"""
from __future__ import annotations

import math

import numpy as np

from docflow.stores import search_index as SI
from docflow.stores.search_index import DIMS, Corpus, words

KEEP_ROWS = 100_000  # a scope with more candidate passages than this, asked again with the same object, keeps its matrix

_orig = {"search": Corpus.search, "similar": Corpus.similar}


class _State:
    """What is kept for one corpus: the postings of every term (one pass over the corpus's term counts, `build_postings`), the lengths, and the scope last used."""

    def __init__(self, corpus: Corpus) -> None:
        self.n_passages = len(corpus.passages)
        self.n_tf = len(corpus._tf)
        self.lengths = np.asarray(corpus._len, dtype=np.int64)
        self.term_id: dict | None = None
        self.indptr = self.prow = self.ptf = None
        self.scope_obj = None
        self.scope_rows = None
        self.scope_pos = None
        self.scope_key = None
        self.sub = None   # the kept copy of the candidates' matrix

    def build_postings(self, corpus: Corpus) -> None:
        """term -> its rows and term counts, for every term of the corpus, in CSR form: three flat arrays of 4 bytes an entry (about 0.5 GB at x10)."""
        import array
        term_id: dict = {}
        rows, tfs, ids = array.array("i"), array.array("i"), array.array("i")
        for row, counts in enumerate(corpus._tf):
            for term, f in counts.items():
                t = term_id.get(term)
                if t is None:
                    t = term_id[term] = len(term_id)
                rows.append(row), tfs.append(f), ids.append(t)
        ids_a = np.frombuffer(ids, dtype=np.int32)
        order = np.argsort(ids_a, kind="stable")                      # stable: within a term the rows stay in row order
        self.prow = np.frombuffer(rows, dtype=np.int32)[order].astype(np.int64)
        self.ptf = np.frombuffer(tfs, dtype=np.int32)[order].astype(np.float64)
        self.indptr = np.concatenate(([0], np.cumsum(np.bincount(ids_a, minlength=len(term_id)))))
        self.term_id = term_id

    def posting(self, corpus: Corpus, term: str):
        if self.term_id is None:
            self.build_postings(corpus)
        t = self.term_id.get(term)
        if t is None:
            return self.prow[:0], self.ptf[:0]
        a, b = self.indptr[t], self.indptr[t + 1]
        return self.prow[a:b], self.ptf[a:b]


def prepare(corpus: Corpus) -> None:
    """Builds the postings of a corpus now (once, in the parent, before workers fork and share them)."""
    st = _state(corpus)
    if st.term_id is None:
        st.build_postings(corpus)


def _state(corpus: Corpus) -> _State:
    st = getattr(corpus, "_fast", None)
    if st is None or st.n_passages != len(corpus.passages) or st.n_tf != len(corpus._tf) or st.lengths.shape[0] != len(corpus._len):
        st = corpus._fast = _State(corpus)
    return st


def _scope(corpus: Corpus, st: _State, visible):
    """The candidate rows of a scope in the order `Corpus.candidates` gives them, and each row's position in that list (-1 for a row that is not a candidate). Kept for the last
    scope object asked for (the same object, and the same number of (document, version) entries, so a changed dict is made again)."""
    items = visible.items()
    key = (id(visible), len(items))
    if st.scope_key == key and st.scope_obj is visible:
        return st.scope_rows, st.scope_pos
    rows = np.fromiter((i for doc, version in items for i in corpus.by_version.get((doc, version), ())), dtype=np.int64)
    pos = np.full(len(corpus.passages), -1, dtype=np.int64)
    pos[rows] = np.arange(rows.shape[0])
    if (pos[rows] != np.arange(rows.shape[0])).any():
        raise ValueError("a passage is a candidate twice: the scope names a (document, version) twice")
    st.scope_obj, st.scope_key, st.scope_rows, st.scope_pos = visible, key, rows, pos
    st.sub = None
    return rows, pos


def search(self: Corpus, query: str, visible, limit: int = 5):
    st = _state(self)
    terms = list(dict.fromkeys(words(query)))
    rows, pos = _scope(self, st, visible)
    n, k1, b = int(rows.shape[0]), 1.5, 0.75
    avg = int(st.lengths[rows].sum()) / max(n, 1)
    score = np.zeros(len(self.passages), dtype=np.float64)
    touched = []
    for t in terms:
        prow, ptf = st.posting(self, t)
        inside = pos[prow] >= 0
        r, f = prow[inside], ptf[inside]
        if not r.shape[0]:
            continue
        df = int(r.shape[0])
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        score[r] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * st.lengths[r] / avg))
        touched.append(r)
    if not touched:
        return []
    cand = np.flatnonzero(score > 0)        # a row has score > 0 only if some term added to it
    order = np.lexsort((pos[cand], -score[cand]))[:limit]
    return [(float(score[i]), self.passages[i]) for i in cand[order]]


def similar(self: Corpus, vector, visible, limit: int = 5):
    if self._embeddings is None:
        raise RuntimeError("no embeddings loaded")
    q = list(vector)
    qn = math.sqrt(sum(x * x for x in q)) or 1.0
    matrix, norms = self._matrix, self._norms
    if matrix is None or norms is None:
        with SI._BUILD_LOCK:
            matrix, norms = self._matrix, self._norms
            if matrix is None or norms is None:
                matrix = np.frombuffer(self._embeddings, dtype=np.float32).reshape(-1, DIMS)
                norms = np.maximum(np.linalg.norm(matrix, axis=1), 1e-12)
                self._norms, self._matrix = norms, matrix
    st = _state(self)
    rows, _ = _scope(self, st, visible)
    if rows.shape[0] > KEEP_ROWS:
        if st.sub is None:
            st.sub = matrix[rows]
        block = st.sub
    else:
        block = matrix[rows]
    sims = (block @ np.asarray(q, dtype=np.float32)) / (norms[rows] * qn)
    order = np.argsort(-sims, kind="stable")[:limit]
    return [(float(sims[j]), self.passages[rows[j]]) for j in order]


def install() -> None:
    Corpus.search, Corpus.similar = search, similar


def uninstall() -> None:
    Corpus.search, Corpus.similar = _orig["search"], _orig["similar"]
