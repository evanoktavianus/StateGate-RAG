"""Retrieve: passages of the versions a search finds for a person, by words, by meaning, or both.

The visible versions are chosen first; the search ranks only those passages.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ..stores.search_index import Passage, bm25_idf, words

RRF_K = 60  # reciprocal rank fusion: a passage ranked r in a list adds 1 / (RRF_K + r)
HYBRID_DEPTH = 50  # how many passages of each list are fused


@dataclass(frozen=True)
class Hit:
    doc: str
    version: int
    score: float
    passage: Passage
    guidance: str | None
    state: str


def keyword(access, corpus, user: str, query: str, limit: int = 5) -> list[Hit]:
    visible = access.visible(user, for_search=True)
    return [Hit(p.doc, p.version, score, p, access.guidance(p.doc, user), access.state_of(p.doc)) for score, p in corpus.search(query, visible, limit)]


def semantic(access, corpus, user: str, vector, limit: int = 5) -> list[Hit]:
    """Search by meaning, over what a search finds for `user`."""
    visible = access.visible(user, for_search=True)
    return [Hit(p.doc, p.version, s, p, access.guidance(p.doc, user), access.state_of(p.doc)) for s, p in corpus.similar(vector, visible, limit)]


def fuse(*ranked: list, limit: int | None = None) -> list[tuple[float, Passage]]:
    """Reciprocal rank fusion of ranked lists of (score, passage), at passage level: a passage ranked r from the top of a
    list adds 1 / (RRF_K + r + 1). Best first; ties keep the order in which the passages first appeared."""
    key = lambda p: (p.doc, p.version, p.seq)
    score: dict = defaultdict(float)
    passages: dict = {}
    for ranking in ranked:
        for rank, (_, p) in enumerate(ranking):
            score[key(p)] += 1 / (RRF_K + rank + 1)
            passages[key(p)] = p
    order = sorted(score, key=lambda k: -score[k])
    return [(score[k], passages[k]) for k in (order if limit is None else order[:limit])]


def hybrid(access, corpus, user: str, query: str, vector, limit: int = 5) -> list[Hit]:
    """Words and meaning together: both rank the same visible passages, and reciprocal rank fusion combines the two lists."""
    visible = access.visible(user, for_search=True)
    fused = fuse(corpus.search(query, visible, HYBRID_DEPTH), corpus.similar(vector, visible, HYBRID_DEPTH), limit=limit)
    return [Hit(p.doc, p.version, score, p, access.guidance(p.doc, user), access.state_of(p.doc)) for score, p in fused]


class PartitionedIndex:
    """The search index of a repository, one index per unit.

    A person's search asks only the units that hold something they may read (`visible` already says which), and ranks the
    passages of all those units as one search over the visible passages would: the same scores and the same order as
    `Corpus.search` and `Corpus.similar` over the same passages.

    Keyword search: each unit reports its counts for the visible passages (how many, their total words, and the passages
    holding a query word), the counts are added up, and BM25 is computed once, so every passage is scored with statistics
    of all the passages the person may read and of no others. Search by meaning: a cosine score means the same in every
    unit, so each unit's best `limit` are merged by score, which gives the best `limit` overall. Ties keep the order of
    `visible`, then of the passages. (Ranking each unit alone and merging the lists by reciprocal rank fusion would put each
    unit's first passage level with every other unit's, whatever its score; that is why the counts are added up first.)
    """

    def __init__(self, repository) -> None:
        self.repository = repository

    def _by_unit(self, visible: dict[str, int]) -> dict[str, dict[str, int]]:
        parts: dict[str, dict[str, int]] = {}
        units = self.repository.units_of_documents(list(visible))
        for doc, version in visible.items():
            parts.setdefault(units[doc], {})[doc] = version
        return dict(sorted(parts.items()))

    def _whole(self, units) -> dict[str, dict[str, int]]:
        """Measurement only (the filter's own cost): these units searched whole, with no visible list. Allowed only while the
        repository's `fold_visible_filter` is set, so it never serves a search without the filter."""
        if not getattr(self.repository, "fold_visible_filter", False):
            raise ValueError("units are searched whole only with the visible-list filter folded away (a measurement)")
        return {unit: {} for unit in sorted(units)}

    def _not_folded(self) -> None:
        if getattr(self.repository, "fold_visible_filter", False):
            raise ValueError("the visible-list filter is folded away: search whole units with units=[...] (a measurement), "
                             "never a person's visible list")

    def search(self, query: str, visible: dict[str, int], limit: int = 5, units=None) -> list[tuple[float, Passage]]:
        if units is None:
            self._not_folded()
        terms = list(dict.fromkeys(words(query)))
        if units is not None:
            if not terms:
                return []
            place, parts = {}, self._whole(units)
        elif not visible or not terms:
            return []
        else:
            place = {doc: i for i, doc in enumerate(visible)}
            parts = self._by_unit(visible)
        indexes = {unit: self.repository.index(unit) for unit in parts}
        # BM25's statistics over every visible passage, added up across units before any passage is scored
        n = total = 0
        df = [0] * len(terms)
        for unit, part in parts.items():
            pn, pt, pdf = indexes[unit].keyword_stats(terms, part)
            n, total, df = n + pn, total + pt, [a + b for a, b in zip(df, pdf)]
        idf, avg = bm25_idf(n, df), total / max(n, 1)
        if units is not None:
            self.counted = n  # the passages BM25 counted, for the measurement's check that the units were searched whole
        # each unit's best `limit` with those statistics; the best `limit` of all is among them (same scores, same tie order)
        top = [(s, pl, key, unit) for unit, part in parts.items() for s, pl, key in indexes[unit].keyword_top(terms, part, idf, avg, limit, place)]
        top = sorted(top, key=lambda x: (-x[0], x[1], x[2]))[:limit]
        keys: dict[str, list] = {}
        for _, _, key, unit in top:
            keys.setdefault(unit, []).append(key)
        passages = {(unit, key): p for unit, ks in keys.items() for key, p in indexes[unit].passages_by_key(ks).items()}
        return [(s, passages[(unit, key)]) for s, _, key, unit in top]

    def similar(self, vector, visible: dict[str, int], limit: int = 5, units=None) -> list[tuple[float, Passage]]:
        if units is None:
            self._not_folded()
        if units is not None:
            merged = []
            for unit, part in self._whole(units).items():
                merged += self.repository.index(unit).similar(vector, part, limit)
            merged.sort(key=lambda sp: (-sp[0], sp[1].row))
            return merged[:limit]
        if not visible:
            return []
        place = {doc: i for i, doc in enumerate(visible)}
        merged = []
        for unit, part in self._by_unit(visible).items():
            merged += self.repository.index(unit).similar(vector, part, limit)
        merged.sort(key=lambda sp: (-sp[0], place[sp[1].doc], sp[1].row))
        return merged[:limit]

    def passages_of(self, doc: str, version: int) -> list[Passage]:
        return self.repository.index(self.repository.unit_of_document(doc)).passages_of(doc, version)
