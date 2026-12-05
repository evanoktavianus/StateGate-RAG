"""The fast search of the E5 cell (evalkit.e5_fast) gives exactly what Corpus.search and Corpus.similar give: the same passages, the same scores to the bit, the same order including
ties, on random corpora built to have many ties (a small vocabulary, repeated passages and vectors), for scopes that are dicts, lists of pairs, empty, and repeated."""
import array
import random

import numpy as np
import pytest

from docflow.stores.search_index import Corpus, DIMS, Passage, words
from evalkit import e5_fast


def make(seed, docs=60, versions=3, per=4):
    rnd = random.Random(seed)
    vocab = [f"w{i}" for i in range(25)]
    passages, vecs = [], array.array("f")
    base = [[rnd.gauss(0, 1) for _ in range(DIMS)] for _ in range(6)]       # a few vectors, reused: ties in the meaning search
    row = 0
    for d in range(docs):
        for v in range(1, rnd.randint(1, versions) + 1):
            for s in range(rnd.randint(1, per)):
                text = " ".join(rnd.choice(vocab) for _ in range(rnd.randint(1, 12)))
                passages.append(Passage(f"d{d}", v, s, (0, 0), "", text, row))
                vecs.extend(base[rnd.randrange(6)])
                row += 1
    return Corpus(passages, vecs), rnd, vocab


class Pairs:
    def __init__(self, pairs): self._p = pairs
    def items(self): return self._p


def scopes(corpus, rnd):
    keys = sorted(corpus.by_version)
    newest = {}
    for d, v in keys:
        newest[d] = max(v, newest.get(d, 0))
    some = dict(rnd.sample(sorted(newest.items()), 20))
    return [newest, some, Pairs(rnd.sample(keys, 40)), Pairs(keys), {}, {"d1": 1}]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_search_and_similar_are_the_originals_exactly(seed):
    c, rnd, vocab = make(seed)
    for scope in scopes(c, rnd):
        for _ in range(6):
            query = " ".join(rnd.choice(vocab + ["unseen"]) for _ in range(rnd.randint(1, 6)))
            vec = [rnd.gauss(0, 1) for _ in range(DIMS)]
            for limit in (1, 5, 50, 10_000):
                e5_fast.uninstall()
                want_k, want_s = c.search(query, scope, limit), c.similar(vec, scope, limit)
                e5_fast.install()
                try:
                    got_k, got_s = c.search(query, scope, limit), c.similar(vec, scope, limit)
                finally:
                    e5_fast.uninstall()
                assert got_k == want_k, (query, limit)          # tuples (score, Passage): scores equal to the bit
                assert got_s == want_s, limit


def test_prepared_postings_give_the_same_results_and_a_term_not_in_the_corpus_gives_nothing():
    c, rnd, vocab = make(7)
    e5_fast.prepare(c)
    scope = scopes(c, rnd)[0]
    e5_fast.install()
    try:
        got = [c.search(q, scope, 20) for q in ("w1 w2", "w3", "never-seen words", "")]
    finally:
        e5_fast.uninstall()
    assert got == [c.search(q, scope, 20) for q in ("w1 w2", "w3", "never-seen words", "")] and got[2] == [] and got[3] == []


def test_a_scope_that_is_the_same_object_is_reused_and_a_changed_corpus_is_seen():
    c, rnd, vocab = make(4)
    scope = scopes(c, rnd)[0]
    e5_fast.install()
    try:
        a = c.search("w1 w2 w3", scope, 10)
        assert c.search("w1 w2 w3", scope, 10) == a
        c.add("dnew", 1, ["w1 w1 w2 fresh"], [[0.5] * DIMS])
        scope2 = dict(scope, dnew=1)
        got = c.search("w1 w2 fresh", scope2, 5)
    finally:
        e5_fast.uninstall()
    assert got == c.search("w1 w2 fresh", scope2, 5)
    assert got[0][1].doc == "dnew"


def test_a_kept_matrix_is_used_only_for_the_scope_it_was_made_for():
    c, rnd, vocab = make(5, docs=120)
    old = e5_fast.KEEP_ROWS
    e5_fast.KEEP_ROWS = 10
    try:
        s1, s2 = scopes(c, rnd)[0], scopes(c, rnd)[2]
        vec = [rnd.gauss(0, 1) for _ in range(DIMS)]
        e5_fast.install()
        r1, r2, r1b = c.similar(vec, s1, 8), c.similar(vec, s2, 8), c.similar(vec, s1, 8)
        e5_fast.uninstall()
        assert (r1, r2, r1b) == (c.similar(vec, s1, 8), c.similar(vec, s2, 8), c.similar(vec, s1, 8))
    finally:
        e5_fast.KEEP_ROWS = old
        e5_fast.uninstall()
