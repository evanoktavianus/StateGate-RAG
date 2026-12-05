"""Passages of documents and a search that only looks where a person may.

`Corpus.search(query, visible)` takes `visible`, the `{document: version}` map a `World` gives for one
person, and ranks only the passages of those versions. Nothing else is ever scored, so a passage a
person may not read can't come back, whatever the query.
"""

from __future__ import annotations

import array
import gzip
import json
import math
import re
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

DIMS = 1536
_BUILD_LOCK = threading.Lock()  # one thread at a time builds the matrix of a corpus (a lock is not copied or pickled with a corpus, so it is not kept on it)
try:
    import numpy as _np
except ImportError:  # the pure-Python search below does the same, only slower
    _np = None
_WORD = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class Passage:
    doc: str
    version: int
    seq: int
    pages: tuple[int, int]
    breadcrumb: str
    content: str
    row: int


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


K1, B = 1.5, 0.75  # BM25's constants, as in rank_counted and Corpus.search


def bm25_idf(n: int, df: list[int]) -> list[float]:
    """Each term's weight from `n` scorable passages and the passages holding it (`df`), as rank_counted computes it."""
    return [math.log(1 + (n - d + 0.5) / (d + 0.5)) for d in df]


def bm25_score(idf: list[float], avg: float, length: int, tfs: list[int]) -> float:
    """One passage's BM25 score with the arithmetic of rank_counted, in the same order (so the same float, to the last bit).
    The SQL in `postgres_repository._PostgresIndex.keyword_top` writes this same expression."""
    score = 0.0
    for j, f in enumerate(tfs):
        if f:
            score += idf[j] * f * (K1 + 1) / (f + K1 * (1 - B + B * length / avg))
    return score


def rank_counted(terms: list[str], n: int, total: int, hits: list, limit: int) -> list:
    """BM25 exactly as `Corpus.search` computes it, from counts instead of the passages: `n` passages may be scored, with
    `total` words between them; `hits` are the passages holding a query word, as (order, length, count of each term, item).
    Ties keep `order` (the place `Corpus.search` would visit the passage in). Returns [(score, item)], best first."""
    k1, b = 1.5, 0.75
    avg = total / max(n, 1)
    df = [0] * len(terms)
    for _, _, tfs, _ in hits:
        for j, f in enumerate(tfs):
            if f:
                df[j] += 1
    scored = []
    for order, length, tfs, item in hits:
        score = 0.0
        for j, f in enumerate(tfs):
            if f:
                idf = math.log(1 + (n - df[j] + 0.5) / (df[j] + 0.5))
                score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * length / avg))
        if score > 0:
            scored.append((score, order, item))
    scored.sort(key=lambda s: (-s[0], s[1]))
    return [(s, item) for s, _, item in scored[:limit]]

class Corpus:
    def __init__(self, passages: list[Passage], embeddings: array.array | None = None) -> None:
        self.passages = passages
        self._embeddings = embeddings
        self._matrix = self._norms = None
        self.by_version: dict[tuple[str, int], list[int]] = defaultdict(list)
        for i, p in enumerate(passages):
            self.by_version[(p.doc, p.version)].append(i)
        self._tf = [Counter(words(p.breadcrumb + " " + p.content)) for p in passages]
        self._df: Counter = Counter(w for tf in self._tf for w in tf)
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = sum(self._len) / max(len(self._len), 1)

    @classmethod
    def load(cls, directory: str | Path, embeddings: bool = True) -> Corpus:
        d = Path(directory)
        passages = []
        plain = d / "chunks.jsonl"
        with (plain.open(encoding="utf-8") if plain.exists() else gzip.open(d / "chunks.jsonl.gz", "rt", encoding="utf-8")) as lines:  # a clean clone holds the packed file
            for line in lines:
                r = json.loads(line)
                passages.append(Passage(r["doc"], r["version"], r["seq"], tuple(r["pages"]), r["breadcrumb"], r["content"], r["row"]))
        vecs = None
        if embeddings and (d / "embeddings.f32").exists():
            vecs = array.array("f")
            with (d / "embeddings.f32").open("rb") as f:
                vecs.frombytes(f.read())
        return cls(passages, vecs)

    def add(self, doc: str, version: int, texts: list[str], vectors: list[list[float]] | None = None) -> None:
        """Adds a document version's passages (for documents created during a test)."""
        self.add_passages(doc, version, [(seq, (0, 0), "", text) for seq, text in enumerate(texts)], vectors)

    def add_passages(self, doc: str, version: int, items: list[tuple[int, tuple[int, int], str, str]], vectors: list[list[float]] | None = None) -> None:
        """Adds a version's passages as (seq, pages, breadcrumb, content), with their vectors if the index holds vectors. All or nothing: what
        is wrong (vectors that are not one per passage and DIMS long, or none for an index that holds vectors) is refused before anything
        is added, so the passages and the vectors always have the same length."""
        items = list(items)
        holds = self._embeddings is not None
        if holds and vectors is not None:
            if len(vectors) != len(items) or any(len(v) != DIMS for v in vectors):
                raise ValueError(f"an index with vectors needs one vector of {DIMS} numbers for each of the {len(items)} passages")
        elif holds and len(self._embeddings) > 0:
            raise ValueError("this index holds vectors: every passage needs its vector")
        start = len(self.passages)
        new = []
        for n, (seq, pages, crumb, text) in enumerate(items):
            tf = Counter(words(crumb + " " + text))
            new.append((Passage(doc, version, seq, tuple(pages), crumb, text, start + n), tf))
        if holds and vectors is not None:
            flat = array.array("f")
            for v in vectors:
                flat.extend(v)
        self._matrix = self._norms = None  # drop the numpy view first: it holds the array, and is rebuilt at the next search
        for p, tf in new:  # nothing below can fail
            self.passages.append(p)
            self.by_version[(doc, version)].append(p.row)
            self._tf.append(tf)
            self._df.update(tf.keys())
            self._len.append(sum(tf.values()))
        if holds and vectors is not None:
            self._embeddings.extend(flat)
        self._avg = sum(self._len) / max(len(self._len), 1)

    def discard_version(self, doc: str, version: int, rows: list[int] | None = None) -> None:
        """Takes back passages added for a version that did not come to exist (a version staged before the engine accepted it): all the passages
        of the version, or only the `rows` given (what one call added, beside what was there). Every way into a row (`candidates`,
        `passages_of`, `copy_version`) goes through `by_version`, so with the entry gone no search and no read reaches them, and a version of
        the same number added later has rows of its own. The rows themselves stay in the arrays: the cached matrix and norms are not touched."""
        key = (doc, version)
        if rows is None:
            self.by_version.pop(key, None)
            return
        gone = set(rows)
        left = [i for i in self.by_version.get(key, ()) if i not in gone]
        if left:
            self.by_version[key] = left  # a new list, in place at once
        else:
            self.by_version.pop(key, None)

    def texts(self, doc: str, version: int) -> list[str] | None:
        """The texts of one version's passages in order (by their number), or None when the index holds no passage of it."""
        rows = self.by_version.get((doc, version))
        return None if not rows else [p.content for p in sorted((self.passages[i] for i in rows), key=lambda p: p.seq)]

    def passages_of(self, doc: str, version: int) -> list[Passage]:
        """The passages of one version, in order."""
        return [self.passages[i] for i in self.by_version.get((doc, version), ())]

    def copy_version(self, src: str, dst: str, version: int | None = None) -> None:
        """Gives `dst` version 1 with the passages of `src` (its newest version, or the one given)."""
        version = version or max(v for d, v in self.by_version if d == src)
        rows = self.by_version[(src, version)]
        self.add(dst, 1, [self.passages[i].content for i in rows],
                 [self.vector_of(self.passages[i]) for i in rows] if self._embeddings is not None else None)

    # ── Searching ──────────────────────────────────────────────────────

    def candidates(self, visible: dict[str, int]) -> list[int]:
        """The rows of the versions in `visible`: the only passages a search may score."""
        return [i for doc, version in visible.items() for i in self.by_version.get((doc, version), ())]

    def search(self, query: str, visible: dict[str, int], limit: int = 5) -> list[tuple[float, Passage]]:
        """Keyword search (BM25) over the passages `visible` allows."""
        terms = list(dict.fromkeys(words(query)))
        rows = self.candidates(visible)
        # Statistics come from the passages the person may read and no others: a hidden document must not
        # move a score, an order or a count, whatever it says.
        n, k1, b = len(rows), 1.5, 0.75
        df = {t: sum(1 for i in rows if t in self._tf[i]) for t in terms}
        avg = sum(self._len[i] for i in rows) / max(n, 1)
        scored = []
        for i in rows:
            tf, score = self._tf[i], 0.0
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                    score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * self._len[i] / avg))
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda s: -s[0])
        return [(s, self.passages[i]) for s, i in scored[:limit]]

    def similar(self, vector, visible: dict[str, int], limit: int = 5) -> list[tuple[float, Passage]]:
        """Search by meaning: cosine similarity to `vector`, over the passages `visible` allows."""
        if self._embeddings is None:
            raise RuntimeError("no embeddings loaded")
        q = list(vector)
        qn = math.sqrt(sum(x * x for x in q)) or 1.0
        if _np is not None:  # the same cosine, on a matrix; identical order, much faster
            matrix, norms = self._matrix, self._norms  # read once: a reset elsewhere cannot leave one of them missing
            if matrix is None or norms is None:
                with _BUILD_LOCK:  # several threads may search at once: one builds, the others wait and use the result
                    matrix, norms = self._matrix, self._norms
                    if matrix is None or norms is None:
                        matrix = _np.frombuffer(self._embeddings, dtype=_np.float32).reshape(-1, DIMS)
                        norms = _np.maximum(_np.linalg.norm(matrix, axis=1), 1e-12)
                        self._norms, self._matrix = norms, matrix  # both are in place before either is seen
            rows = self.candidates(visible)
            sims = (matrix[rows] @ _np.asarray(q, dtype=_np.float32)) / (norms[rows] * qn)
            order = _np.argsort(-sims, kind="stable")[:limit]
            return [(float(sims[j]), self.passages[rows[j]]) for j in order]
        scored = []
        for i in self.candidates(visible):
            v = self._embeddings[i * DIMS : (i + 1) * DIMS]
            dot = sum(a * b for a, b in zip(q, v))
            vn = math.sqrt(sum(x * x for x in v)) or 1.0
            scored.append((dot / (qn * vn), i))
        scored.sort(key=lambda s: -s[0])
        return [(s, self.passages[i]) for s, i in scored[:limit]]

    def vector_of(self, passage: Passage) -> list[float]:
        return list(self._embeddings[passage.row * DIMS : (passage.row + 1) * DIMS])
