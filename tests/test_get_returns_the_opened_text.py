"""Getting a document returns the text of the version the person opens (`read.get_document`), not the text of a newer version of it: a reader
whose rule serves the version as of a state (`serve: { from: <state> }`) gets that version's passages after a newer version is uploaded."""

import array

from docflow import Machine
from docflow.document_service.service import DocumentService
from docflow.stores.search_index import Corpus
from docflow.stores.world import World

WORKFLOW = """
name: Released then revised
initial: draft
default_access: deny
states:
  draft:
    access:
      - { who: author, serve: latest }
    on:
      release: { to: released, by: author }
  released:
    access:
      - { who: author, serve: latest }
      - { who: unit, serve: { from: released } }
    on:
      upload: { to: released, by: author }
"""


def test_the_text_returned_is_the_text_of_the_version_opened():
    m = Machine.from_text(WORKFLOW)
    w = World({m.name: m})
    w.add_org("O")
    for p in ("a", "r"):
        w.add_user(p, "O", unit="U")
    w.add_workspace("W", "O", members={"a": "contributor", "r": "viewer"})
    w.add_document("d", "W", "a", m.name)
    w.act("d", "a", "release")
    w.act("d", "a", "upload")  # version 2, after the release
    corpus = Corpus([], array.array("f"))
    corpus.add("d", 1, ["the released text"])
    corpus.add("d", 2, ["the newer draft text"])
    got = DocumentService(w, corpus).get_document("r", "d")
    assert got["version"] == 1 and [p.content for p in got["passages"]] == ["the released text"]
    assert [p.content for p in DocumentService(w, corpus).get_document("a", "d")["passages"]] == ["the newer draft text"]
