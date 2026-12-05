"""Visible against the oracle: the documents and versions `World.visible` gives a person (the decision of listing and search, planned per
workspace, workflow and state) must be the ones the oracle lets that person find (`for_search=True`) and open (`for_search=False`), document
by document.

The world is the utility world of a workflow (`evalkit.utility.build`): 8 documents carried part-way along the recorded paths, so they stand in
different states, with the oracle's reading of each. For every person of the cast and both modes, the set of (document, version) pairs is
compared; any pair one side has and the other has not is a disagreement.

    python -m evalkit.visible_oracle [workflow ...] [--json out.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import utility
from .paths import WORKFLOWS


def check(workflow: str, n_docs: int = 8) -> dict:
    world, corpus, oracle, spec = utility.build(workflow, n_docs)
    people = sorted(spec.people)
    compared = disagreements = 0
    first = []
    for person in people:
        for find in (True, False):
            got = set(world.visible(person, for_search=find).items())
            want = {(d, v) for d, od in oracle.items() for v in (od.access(person, find=find),) if v is not None}
            compared += 1
            if got != want:
                disagreements += 1
                if len(first) < 5:
                    first.append({"person": person, "mode": "find" if find else "open", "engine_only": sorted(got - want), "oracle_only": sorted(want - got)})
    states = sorted({od.state for od in oracle.values()})
    return {"workflow": workflow, "documents": len(oracle), "states": states, "people": len(people), "compared": compared,
            "disagreements": disagreements, "first": first}


def main(argv: list[str]) -> None:
    args = list(argv)
    out = None
    if "--json" in args:
        i = args.index("--json")
        out = args[i + 1]
        del args[i:i + 2]
    results = [check(wf) for wf in (args or WORKFLOWS)]
    for r in results:
        print(f"{r['workflow']}: {r['documents']} documents in {len(r['states'])} states, {r['people']} people, {r['compared']} visible sets compared, "
              f"{r['disagreements']} differ from the oracle")
    print(f"all: {sum(r['compared'] for r in results)} compared, {sum(r['disagreements'] for r in results)} disagreements")
    if out:
        Path(out).write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
