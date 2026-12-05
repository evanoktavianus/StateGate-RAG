"""Units asked: a search over a repository with one index per unit must ask only the units that hold a document the person may find.

The documents of the utility world of a workflow (`evalkit.utility.build`: documents carried part-way along the recorded paths, with the
oracle's reading of each) are put in an in-memory repository over three units (document i in unit U<i mod 3>), and a fourth unit holds a
document nobody may find. For every person of the cast, the documents the ORACLE lets them find (`Doc.access(person, find=True)`) are the
visible list; the search layer (`retrieve.PartitionedIndex`) is asked by words and by meaning with that list, and the units it opens
(`repository.index(unit)`, counted by a wrapper in this module) are compared with the units of the visible documents. A unit opened that holds
no visible document, or a visible unit not opened, is a disagreement. A person who may find nothing must open no unit.

    python -m evalkit.units_asked [workflow ...] [--json out.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from docflow.document_service.retrieve import PartitionedIndex
from docflow.stores.repository import DocumentRecord, InMemoryRepository, PassageIn

from . import utility
from .paths import WORKFLOWS

UNITS = ("U0", "U1", "U2")
NOBODY = ("U_hidden", "hidden_doc")  # a unit with one document no person of the cast may find


class Counting:
    """The repository, with every unit whose index is opened noted in `asked`."""

    def __init__(self, repo) -> None:
        self.repo, self.asked = repo, []

    def index(self, unit):
        self.asked.append(unit)
        return self.repo.index(unit)

    def __getattr__(self, name):
        return getattr(self.repo, name)


def repository(workflow: str, n_docs: int = 8):
    """(repository, unit of each document, oracle documents, people)."""
    world, corpus, oracle, spec = utility.build(workflow, n_docs)
    repo = InMemoryRepository()
    for u in (*UNITS, NOBODY[0]):
        repo.put_unit(u)
    unit_of = {}
    for i, doc in enumerate(sorted(oracle)):
        unit = unit_of[doc] = UNITS[i % len(UNITS)]
        repo.put_document(DocumentRecord(doc, unit, workflow, spec.owner))
        for v in range(1, oracle[doc].version + 1):
            texts = utility.passages(doc, v)
            repo.ingest_version(unit, doc, v, b"x", [PassageIn(s, (0, 0), "", t, tuple(utility.vec(doc, v))) for s, t in enumerate(texts)])
    repo.put_document(DocumentRecord(NOBODY[1], NOBODY[0], workflow, spec.owner))
    repo.ingest_version(NOBODY[0], NOBODY[1], 1, b"x", [PassageIn(0, (0, 0), "", f"{utility.QUERY} hidden", tuple(utility.vec(NOBODY[1], 1)))])
    return repo, unit_of, oracle, sorted(spec.people)


def check(workflow: str) -> dict:
    repo, unit_of, oracle, people = repository(workflow)
    counting = Counting(repo)
    index = PartitionedIndex(counting)
    searches = disagreements = 0
    first = []
    for person in people:
        visible = {d: od.access(person, find=True) for d, od in sorted(oracle.items()) if od.access(person, find=True) is not None}
        want = {unit_of[d] for d in visible}
        for name, ask in (("keyword", lambda: index.search(utility.QUERY, visible, 5)), ("semantic", lambda: index.similar(utility.vec("q", 0), visible, 5))):
            counting.asked = []
            ask()
            got = set(counting.asked)
            searches += 1
            if got != want:
                disagreements += 1
                if len(first) < 5:
                    first.append({"person": person, "search": name, "units_asked": sorted(got), "units_visible": sorted(want)})
    return {"workflow": workflow, "people": len(people), "searches": searches, "disagreements": disagreements, "first": first}


def main(argv: list[str]) -> None:
    args = list(argv)
    out = None
    if "--json" in args:
        i = args.index("--json")
        out = args[i + 1]
        del args[i:i + 2]
    results = [check(wf) for wf in (args or WORKFLOWS)]
    for r in results:
        print(f"{r['workflow']}: {r['people']} people, {r['searches']} searches, {r['disagreements']} asked other units than those of the visible documents")
    print(f"all: {sum(r['searches'] for r in results)} searches, {sum(r['disagreements'] for r in results)} disagreements")
    if out:
        Path(out).write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
