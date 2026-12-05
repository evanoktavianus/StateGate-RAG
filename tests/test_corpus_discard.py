"""`Corpus.discard_version`: the passages of a version that did not come to exist are reached by nothing, and a version of the same number added later is only its own."""

from __future__ import annotations

import array
import threading

from docflow.stores.search_index import DIMS, Corpus


def unit(i):
    v = [0.0] * DIMS
    v[i] = 1.0
    return v


def corpus():
    c = Corpus([], array.array("f"))
    c.add("d", 1, ["alpha first text"], [unit(0)])
    c.add("e", 1, ["alpha other document"], [unit(1)])
    return c


def texts(hits):
    return sorted(p.content for _, p in hits)


def test_a_discarded_version_is_reached_by_no_search_and_no_read():
    c = corpus()
    c.add("d", 2, ["alpha staged text"], [unit(2)])
    assert texts(c.search("alpha", {"d": 2})) == ["alpha staged text"]
    c.discard_version("d", 2)
    assert c.search("alpha", {"d": 2}) == [] and c.similar(unit(2), {"d": 2}) == [] and c.passages_of("d", 2) == []
    assert texts(c.search("alpha", {"d": 1, "e": 1})) == ["alpha first text", "alpha other document"]  # the other versions are as they were
    assert [p.content for p in c.passages_of("d", 1)] == ["alpha first text"]


def test_the_same_number_added_later_brings_back_only_its_own_passages():
    c = corpus()
    c.add("d", 2, ["alpha staged text"], [unit(2)])
    c.discard_version("d", 2)
    c.add("d", 2, ["alpha new text"], [unit(3)])
    assert texts(c.search("alpha", {"d": 2})) == ["alpha new text"]
    assert texts(c.similar(unit(2), {"d": 2}, 5)) == ["alpha new text"]  # the dead row has the vector asked for, and is not returned
    assert [p.content for p in c.passages_of("d", 2)] == ["alpha new text"]


def test_only_the_rows_given_are_taken_back_and_what_was_beside_them_stays():
    c = corpus()
    c.add("d", 2, ["alpha earlier text"], [unit(2)])
    before = list(c.by_version[("d", 2)])
    c.add("d", 2, ["alpha later text"], [unit(3)])
    added = c.by_version[("d", 2)][len(before):]
    c.discard_version("d", 2, added)
    assert [p.content for p in c.passages_of("d", 2)] == ["alpha earlier text"]
    c.discard_version("d", 2, before)
    assert c.passages_of("d", 2) == [] and ("d", 2) not in c.by_version


def test_discarding_what_is_not_there_changes_nothing():
    c = corpus()
    c.discard_version("d", 9)
    c.discard_version("zz", 1)
    assert texts(c.search("alpha", {"d": 1, "e": 1})) == ["alpha first text", "alpha other document"]


def test_searches_during_discards_only_ever_see_the_versions_that_stay_and_each_discarded_one_whole_or_not_at_all():
    c = corpus()
    for n in range(2, 300):
        c.add("d", n, [f"alpha staged {n} one", f"alpha staged {n} two"], [unit(2), unit(3)])
    stop, bad = threading.Event(), []
    visible = {"d": 1, "e": 1}

    def discarder():
        for n in range(2, 300):
            c.discard_version("d", n)
        stop.set()

    def searcher(n):
        while not stop.is_set():
            for hits in (c.search("alpha", {**visible, "x": 1}), c.similar(unit(0), visible)):
                if [t for t in texts(hits) if "staged" not in t] != ["alpha first text", "alpha other document"][: len([t for t in texts(hits) if "staged" not in t])]:
                    bad.append(texts(hits))
            staged = [p for _, p in c.search("alpha staged", {"d": n}, 5)]
            if len(staged) not in (0, 2):  # a version's two passages are both there or both gone
                bad.append(("half", n, len(staged)))

    threads = [threading.Thread(target=discarder)] + [threading.Thread(target=searcher, args=(n,)) for n in (100, 150, 299)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert bad == []
