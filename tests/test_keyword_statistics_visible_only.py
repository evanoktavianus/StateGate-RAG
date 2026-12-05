"""Keyword (BM25) scores come from the passages a person may search and no others.

The same query, for the same person, with the same visible versions, is run twice: once on an index that holds only the passages of
those versions, and once on an index that also holds passages the person may not see (other documents, and other versions of the
visible ones). The returned results must be identical in documents, versions, passages, order and scores, to the last bit.

Every keyword search that ranks with `Corpus.search` is covered:
  - the document service's keyword search, on a world of each of the eight workflows (the workflow decides which versions a person
    may search; the scoring itself does not depend on the workflow);
  - the hybrid search (`retrieve.hybrid`, words and meaning fused by rank), on passages whose keyword order a pooled count would change;
  - the in-memory repository's unit index (`InMemoryRepository.index(unit).search`).
The repository's per-unit search (`PartitionedIndex`) and the PostgreSQL index count their statistics with `keyword_stats` over the visible
list and do not rank with `Corpus.search` over a unit's whole index; they are tested in tests/test_repository.py.
"""

from __future__ import annotations

import array

import pytest

from docflow.document_service import retrieve
from docflow.document_service.service import DocumentService
from docflow.stores.repository import DocumentRecord, InMemoryRepository, PassageIn
from docflow.stores.search_index import Corpus
from evalkit import utility
from evalkit.paths import WORKFLOWS


def _hits(hits) -> list[tuple]:
    return [(h.doc, h.version, h.passage.seq, h.score) for h in hits]


def _visible_only(corpus: Corpus, visible: dict[str, int]) -> Corpus:
    """A corpus holding only the passages of the versions in `visible`, with their texts, breadcrumbs, pages and vectors."""
    small = Corpus([], array.array("f"))
    for doc, version in visible.items():
        ps = corpus.passages_of(doc, version)
        small.add_passages(doc, version, [(p.seq, p.pages, p.breadcrumb, p.content) for p in ps], [corpus.vector_of(p) for p in ps])
    return small


def _people_with_hidden_passages(workflow: str):
    """(world, the whole corpus, [(person, visible)]) for the people who may search something and for whom the corpus also holds
    passages they may not see."""
    world, corpus, _, spec = utility.build(workflow, 8)
    gw = DocumentService(world, corpus)
    people = []
    for person in sorted(spec.people):
        visible = gw.enforcement.visible(person, for_search=True)
        if visible and len(corpus.candidates(visible)) < len(corpus.passages):
            people.append((person, visible))
    return world, corpus, people


@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_keyword_search_is_the_same_with_and_without_passages_the_person_may_not_see(workflow):
    world, corpus, people = _people_with_hidden_passages(workflow)
    assert people, f"{workflow}: no person for whom the corpus holds passages they may not see"
    whole = DocumentService(world, corpus)
    for person, visible in people:
        alone = DocumentService(world, _visible_only(corpus, visible))
        got, want = _hits(whole.search(person, utility.QUERY, 50)), _hits(alone.search(person, utility.QUERY, 50))
        assert want, f"{workflow} {person}: the query finds nothing in the visible passages"
        assert got == want, f"{workflow} {person}: keyword results differ when passages the person may not see are indexed"


class _Sees:
    """What the hybrid search asks of the access layer for one person: the visible versions; no note and no state."""

    def __init__(self, visible: dict[str, int]) -> None:
        self._visible = visible

    def visible(self, user: str, for_search: bool = True) -> dict[str, int]:
        return dict(self._visible)

    def guidance(self, doc: str, user: str) -> None:
        return None

    def state_of(self, doc: str) -> str:
        return ""


def _corpus(items) -> Corpus:
    corpus = Corpus([], array.array("f"))
    for doc, version, text in items:
        corpus.add(doc, version, [text], [utility.vec(doc, version)])
    return corpus


def test_hybrid_search_is_the_same_with_and_without_passages_the_person_may_not_see():
    """Hybrid search fuses the keyword and the meaning rankings by rank, so the keyword order is what it takes from BM25. Over the visible
    passages `zebra` and `alpha` are each held by one passage, and a1 (`zebra` four times) ranks above a2; passages the person may not see
    that hold `zebra` would lower its weight and put a2 first, if they were counted."""
    seen = [("a1", 1, "zebra zebra zebra zebra"), ("a2", 1, "alpha"), ("a3", 1, "beta gamma")]
    unseen = [("a1", 2, "zebra zebra"), ("h1", 1, "zebra zebra"), ("h2", 1, "zebra zebra")]
    visible = {"a1": 1, "a2": 1, "a3": 1}
    access, query_vector = _Sees(visible), utility.vec("q", 0)
    small, big = _corpus(seen), _corpus(seen + unseen)
    assert [p.doc for _, p in small.search("zebra alpha", visible, 10)] == ["a1", "a2"]
    want = [(h.doc, h.version, h.passage.seq, h.score) for h in retrieve.hybrid(access, small, "p", "zebra alpha", query_vector, 10)]
    got = [(h.doc, h.version, h.passage.seq, h.score) for h in retrieve.hybrid(access, big, "p", "zebra alpha", query_vector, 10)]
    assert want
    assert got == want, "hybrid results differ when passages the person may not see are indexed"


def _unit_repository(items) -> InMemoryRepository:
    repo = InMemoryRepository()
    repo.put_unit("U1")
    for doc, version, text in items:
        if version == 1:
            repo.put_document(DocumentRecord(doc, "U1", "w", "ann"))
        repo.ingest_version("U1", doc, version, text.encode(), [PassageIn(0, (0, 0), "", text, None)])
    return repo


def test_unit_index_keyword_search_is_the_same_with_and_without_passages_the_person_may_not_see():
    seen = [("a1", 1, "zebra zebra zebra"), ("a2", 1, "zebra alpha"), ("a3", 1, "alpha beta zebra gamma")]
    unseen = [("a2", 2, "zebra " * 30 + "alpha"), ("h1", 1, "zebra " * 80 + "alpha beta"), ("h2", 1, "beta gamma delta")]
    visible = {"a1": 1, "a2": 1, "a3": 1}
    small, big = _unit_repository(seen), _unit_repository(seen + unseen)
    for query in ("zebra", "zebra alpha", "alpha beta gamma"):
        want = [(p.doc, p.version, p.seq, s) for s, p in small.index("U1").search(query, visible, 10)]
        got = [(p.doc, p.version, p.seq, s) for s, p in big.index("U1").search(query, visible, 10)]
        assert want, query
        assert got == want, f"{query!r}: unit index results differ when passages the person may not see are indexed"
