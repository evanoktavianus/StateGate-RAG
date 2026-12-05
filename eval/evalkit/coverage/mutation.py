"""The coverage walks as an extra suite for `evalkit.mutate.analyse` (`python -m evalkit.mutate <workflow> --new-walks`).

`extra_kill_for(workflow)` makes the walk sets once and runs the original workflow on every one, asking one person per class, as the suite does. It raises
`OriginalDisagrees` at once if the original disagrees with the oracle on any set (a set on which the original fails says nothing about a mutant). It returns
`kill(machine)`: the system is run on the mutant policy over every set, the oracle stays on the original; `kill.verdict` decides (a request that differs, or a
step the original accepts that the mutant refuses, kills; a surviving mutant must have been asked as many requests as the original).

The sets are those without person moves (`standard`, `variants`, `returns`, `mixed`) unless `only` says otherwise: the move sets are most of the requests, and
`evalkit.coverage.survivors` runs them for the mutants that survive, split over many processes.
"""

from __future__ import annotations

from . import walkfile
from .kill import OriginalDisagrees, summarise, verdict
from .suite import build_sets, make_run

DEFAULT_KINDS = {"standard", "variants", "returns", "mixed"}


def extra_kill_for(workflow: str, only: set[str] | None = None, walks_dir=None):
    """With `walks_dir` the sets are read from the walk files of that directory (their bytes checked against its manifest), as the survivor jobs read them; without it they are made here."""
    kinds = set(only or DEFAULT_KINDS)
    if walks_dir is None:
        sets = build_sets(workflow, kinds)
    else:
        from .final import kind_of

        rows = walkfile.verify(walks_dir)
        sets = [walkfile.read_checked(walks_dir, r["file"]) for r in rows if r["workflow"] == workflow and r["walks"] > 0 and kind_of(r["set"]) in kinds]
    original = {}
    for cs in sets:
        original[cs.label] = summarise(make_run(workflow, cs).run())
        if original[cs.label]["bad"] or original[cs.label]["step_findings"]:
            verdict(original[cs.label], original[cs.label], f"{workflow} {cs.label}")  # raises OriginalDisagrees

    def kill(machine) -> bool:
        for cs in sets:
            if verdict(original[cs.label], summarise(make_run(workflow, cs, machine=machine, fast=True).run()), f"{workflow} {cs.label}") == "killed":
                return True
        return False

    kill.sets = ("suite sets " + ("with" if "moves" in kinds else "without") + " person moves: ") + ", ".join(sorted(kinds))
    return kill
