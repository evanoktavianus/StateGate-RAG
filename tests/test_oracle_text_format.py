"""The text the oracle writes for a version of an evaluation world is, byte for byte, the text the worlds give it (evalkit.worlds.text_of),
for every document and version the walks reach: else a signature's digest would differ between the two sides."""

import pytest

from evalkit import paths as P
from evalkit.oracle.doc import _evaluation_texts
from evalkit.worlds import load_spec, text_of


@pytest.mark.parametrize("workflow", P.WORKFLOWS)
def test_the_oracle_writes_the_text_the_worlds_give_for_every_version_the_walks_reach(workflow):
    spec = load_spec(workflow)
    deepest = max((sum(1 for s in p.steps if s.action == "upload") for p in P.generate(workflow).paths), default=0) + 1
    for doc in (spec.doc_id, f"{spec.doc_id}-copy", "missing"):
        for version in range(1, deepest + 2):
            assert _evaluation_texts(doc, version) == [text_of(doc, version)], (doc, version)
            assert _evaluation_texts(doc, version)[0].encode("utf-8") == text_of(doc, version).encode("utf-8")
