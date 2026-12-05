"""retrieval_utility.check_vectors: a corpus must hold one vector of DIMS numbers for every passage, for the regulations as for the documents."""

import array
from types import SimpleNamespace

import pytest

from evalkit import retrieval_utility as U


def corpus(passages, numbers):
    return SimpleNamespace(passages=[object()] * passages, _embeddings=array.array("f", [0.0] * numbers) if numbers is not None else None)


def test_a_corpus_with_a_vector_for_every_passage_passes():
    U.check_vectors(corpus(3, 3 * U.DIMS), "the regulations")


def test_a_corpus_without_vectors_or_with_too_few_fails_and_names_the_set():
    for numbers in (None, 0, 2 * U.DIMS, 3 * U.DIMS + 1):
        with pytest.raises(ValueError, match="the vector files of the regulations do not hold one vector for every passage"):
            U.check_vectors(corpus(3, numbers), "the regulations")
