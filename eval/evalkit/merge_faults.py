"""Puts together the runs of the planted-fault tool made one fault to a machine, and checks them.

    python -m evalkit.merge_faults <dir> [<dir> ...] [--json merged.json]

Each directory is the `--out` of one run of `python -m evalkit.planted_faults --faults mN` (it holds `planted_faults.json` and `planted_meta.json`).
Checks: every fault of the tool except the control is the target of exactly one run and no other fault appears; every run's own control (`m0`)
has no failing test, on either run of the tests, and no replay disagreement; all runs name the same known commit and a clean tree; all runs used
the same workflows and number of paths; every fault is caught by the tests, and on every workflow it is caught by the replay or not applicable (each
machine's cells are judged on its own control). A fault whose machine's control is not clean is marked unreliable in the table. The exit status is 1 when
any check fails (an unreliable row counts as a failure).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import planted_faults as pf


def control_clean(result: dict) -> bool:
    c = result["m0"]
    return all(isinstance(c[k], dict) and c[k]["count"] == 0 and not c[k]["names"] for k in ("tests_failing", "tests_failing_again")) and all(v == 0 for v in c["replay_disagreements"].values())


def merge(runs: list[tuple[dict, dict]], expected: list[str]) -> dict:
    """`runs`: (the tool's result, its meta) of each machine; `expected`: the faults that must each appear once."""
    problems, rows, seen = [], {}, []
    for result, meta in runs:
        targets = [f for f in result if f != "m0"]
        if len(targets) != 1:
            problems.append(f"a machine ran {len(targets)} faults ({targets}), not one")
        seen += targets
        reliable = "m0" in result and control_clean(result)
        if not reliable:
            problems.append(f"the control of the machine of {targets} is not clean (or missing): unreliable")
        for f in targets:
            rows[f] = {**result[f], "reliable": reliable}
    for f in expected:
        if seen.count(f) != 1:
            problems.append(f"fault {f} appears {seen.count(f)} times, not once")
    problems += [f"fault {f} is not one of the tool's faults" for f in sorted(set(seen) - set(expected))]
    commits = {m.get("commit") for _, m in runs}
    if None in commits or len(commits) != 1:
        problems.append(f"the runs are not all from one known commit: {sorted(str(c) for c in commits)}")
    if any(m.get("tree_clean") is not True for _, m in runs):
        problems.append("a run was made on a tree that is not known to be clean")
    if len({(tuple(m.get("workflows", ())), m.get("paths")) for _, m in runs}) > 1:
        problems.append("the runs used different workflows or numbers of paths")
    problems += pf.problems(rows)  # a fault no test catches, a cell neither caught nor not applicable
    return {"commit": next(iter(commits)) if len(commits) == 1 else None, "faults": dict(sorted(rows.items(), key=lambda kv: int(kv[0][1:]))), "problems": problems,
            "workflows": list(runs[0][1].get("workflows", [])) if runs else []}


def main(argv: list[str]) -> None:
    args = list(argv)
    out = None
    if "--json" in args:
        i = args.index("--json")
        out = args[i + 1]
        del args[i : i + 2]
    runs = [(json.loads((Path(d) / "planted_faults.json").read_text()), json.loads((Path(d) / "planted_meta.json").read_text())) for d in args]
    merged = merge(runs, [f for f in pf.FAULTS if f != "m0"])
    shown = {k: {**v, "what": v["what"] + ("" if v["reliable"] else " [UNRELIABLE: the control of this machine is not clean]")} for k, v in merged["faults"].items()}
    print(pf.render(shown, merged["workflows"]) if shown else "no faults")
    for p in merged["problems"]:
        print("PROBLEM:", p)
    if out:
        Path(out).write_text(json.dumps(merged, indent=1))
    sys.exit(1 if merged["problems"] else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
