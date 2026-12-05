"""One result per workflow-file mutant of a mutation run: what the request grid, the further walk sets, every walk set and the added checks gave it.

    python -m evalkit.mutation_results --runs DIR --merged FILE [--merged FILE ...] --stored-manifest FILE --added-manifest FILE --out results.csv

Inputs:
  --runs             the run files of stage 1, the request grid over every person of the cast and the further walk sets: `mut-<workflow>.json` of the
                     sample (`evalkit.w1.mutate_published`) and `<set>-<workflow>.json` of S1, S2 and S2E (`evalkit.mutate_more run`).
  --merged           the merge of stage 2, every survivor of stage 1 on every walk set (`evalkit.mutate_more survivors-merge`). Several merges are
                     read in the order given; a later one decides a mutant only where the earlier ones did not kill it.
  --stored-manifest  the manifest of the walk files of the earlier runs: a stage-2 kill by one of these sets is a walk-set kill (a person-move walk
                     set when a `moves:` set killed it, otherwise a further walk set).
  --added-manifest   the manifest of the sets made for the added checks: a kill by these sets only is an added-check kill.
Output: id, set (sample, S1, S2, S2E), workflow, result (killed, survived) and killed_by (empty for a survivor), the input of
`evalkit.mutation_tables`. Stops on a mutant that ended neither killed nor survived, a survivor of stage 1 with no stage-2 result, a kill by a set
in neither manifest, an unknown kind of kill, and a mutant with two results.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

COLUMNS = ["id", "set", "workflow", "result", "killed_by"]
FURTHER = "further walk sets (standard, variants, returns, mixed)"
STAGE1 = {"request grid: answer differs": "request grid: answer differs", "request grid: step refused": "request grid: step refused",
          "crash": "crash on the mutant only (a creation step the original accepts is refused)", "further walk sets": FURTHER,
          "further walk sets: crash": f"{FURTHER}: crash on the mutant only"}


class ResultError(ValueError):
    """The run files do not give one result per mutant."""


def merged_of(files: list[Path]) -> dict[str, dict]:
    """The stage-2 result of every mutant over the merges in order: a later merge decides only where the earlier ones did not kill."""
    out: dict[str, dict] = {}
    for f in files:
        for k, v in json.loads(Path(f).read_text(encoding="utf-8"))["mutants"].items():
            if k not in out or not out[k]["killed"]:
                out[k] = v
    return out


def sets_of(manifest: Path) -> set[tuple[str, str]]:
    return {(r["workflow"], r["set"]) for r in json.loads(Path(manifest).read_text(encoding="utf-8"))}


def stage2(merged: dict, stored: set, added: set, wf: str, h: str) -> tuple[str, str]:
    m = merged.get(f"{wf}:{h}")
    if m is None:
        raise ResultError(f"{wf} {h} survived stage 1 and has no stage-2 result")
    if not m["killed"]:
        return "survived", ""
    slices = m["killed_by"]
    sets = list(dict.fromkeys(s.split(" ")[0] for s in slices))
    crash = ": crash on the mutant only" if m.get("crash") else ""
    old = [s for s in sets if (wf, s) in stored]
    if old:
        moves = [s for s in old if s.startswith("moves:")]
        kind = "person-move walk set" if moves else "further walk set"
        return "killed", f"{kind} {', '.join(moves or old)} (slices {', '.join(slices)}){crash}"
    if not all((wf, s) in added for s in sets):
        raise ResultError(f"{wf} {h} was killed by sets in neither manifest: {sets}")
    return "killed", f"added check, walk set {', '.join(sets)} (slices {', '.join(slices)}){crash}"


def results(runs: Path, merged: dict, stored: set, added: set) -> list[list[str]]:
    rows = []
    for f in sorted(Path(runs).glob("mut-*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        wf = j["workflow"]
        for r in j["records"]:
            if r.get("status") == "killed":
                rows.append([r["hash"], "sample", wf, "killed", "crash on the mutant only" if r.get("killed_by_crash") else "request grid"])
            elif r.get("status") != "survived":
                raise ResultError(f"sample {wf} {r.get('hash')}: {r.get('status')}")
            elif r.get("killed"):
                rows.append([r["hash"], "sample", wf, "killed", FURTHER])
            else:
                rows.append([r["hash"], "sample", wf, *stage2(merged, stored, added, wf, r["hash"])])
    for f in sorted(Path(runs).glob("S*-*.json")):
        for r in json.loads(f.read_text(encoding="utf-8"))["added_mutants"]:
            if r["outcome"] == "killed":
                if r["check"] not in STAGE1:
                    raise ResultError(f"{r['set']} {r['workflow']} {r['hash']}: unknown kind of kill {r['check']!r}")
                rows.append([r["hash"], r["set"], r["workflow"], "killed", STAGE1[r["check"]]])
            elif r["outcome"] == "survived":
                rows.append([r["hash"], r["set"], r["workflow"], *stage2(merged, stored, added, r["workflow"], r["hash"])])
            elif r["outcome"] == "timed out":
                raise ResultError(f"{r['set']} {r['workflow']} {r['hash']}: timed out")
    keys = [(r[2], r[0]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ResultError("a mutant has two results")
    return rows


def to_csv(rows: list[list[str]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLUMNS)
    w.writerows(rows)
    return buf.getvalue()


def main(argv: list[str]) -> None:
    args, merged_files, opts = list(argv), [], {"--runs": None, "--stored-manifest": None, "--added-manifest": None, "--out": None}
    while "--merged" in args:
        i = args.index("--merged")
        merged_files.append(Path(args[i + 1]))
        del args[i:i + 2]
    for k in opts:
        if k in args:
            i = args.index(k)
            opts[k] = args[i + 1]
            del args[i:i + 2]
    if args or not all(opts.values()):
        raise SystemExit(__doc__)
    try:
        rows = results(Path(opts["--runs"]), merged_of(merged_files), sets_of(Path(opts["--stored-manifest"])), sets_of(Path(opts["--added-manifest"])))
    except ResultError as e:
        raise SystemExit(f"no results: {e}")
    Path(opts["--out"]).write_text(to_csv(rows), encoding="utf-8")
    print(f"{opts['--out']}: {len(rows)} mutants, {sum(r[3] == 'killed' for r in rows)} killed, {sum(r[3] == 'survived' for r in rows)} survived")


if __name__ == "__main__":
    main(sys.argv[1:])
