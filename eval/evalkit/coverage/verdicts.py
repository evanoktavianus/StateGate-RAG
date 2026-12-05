"""The list of the mutants to run (`{workflow: {hash: {verdict, desc, reason}}}`) against the workflow files as they are now.

A mutant is named by the hash of the mutated workflow text, so a list made for other workflow files names mutants the current files do not make. Two things are done here:

    python -m evalkit.coverage.verdicts check --verdicts FILE
    python -m evalkit.coverage.verdicts remap --verdicts OLD.json --old-workflows DIR --out NEW.json [--report REPORT.json]
    python -m evalkit.coverage.verdicts reconcile --verdicts LIST.json --runs DIR [--workflows a,b] [--out NEW.json] [--report REPORT.json]

`check` names every hash that is not a mutant of the current workflow file (`survivors` stops on the same check).

`remap` writes the list again for the current files. `DIR` holds the workflow files the list was made for (`<workflow>.yml`); the mutants of those files are made again and the
run stops, writing nothing, unless every hash of the list is a mutant of them with the same description. The mutants of each current file are then made again, and a verdict is matched to the mutant
that has the same description (the operator, then the changed rule before and after), and the new hash is put in. A verdict that matches no current mutant, or more than one, stops the run:
the list and the report are not written as a result (with `--report` the report is written with `written: false`).

A matched verdict is `carried: unchanged` only if what the code compares is the same in the old and the current file: the access rules and actions of the state the mutant changes (the
guidance text is left out), everything of the workflow outside its states (initial state, default access, attributes, creation), the set of states and, for a version selector that
`evalkit.equivalence` reads, the answer of that graph check on the current file. The rules of the other states are not compared, except through that graph check. Otherwise the verdict is
`carried: fresh judgment needed`, with the reasons. An entry that already says `fresh judgment needed` and has no `independent` verdict keeps that status (its reasons stay, new ones are added),
whatever the old files are: running the remap again does not clear it. An entry with an `independent` verdict keeps it.

`--out` is deleted first, so a refused run leaves no list behind (it must not be the file given as `--verdicts`).

`reconcile` compares the list with the mutants that survived the standard suite in the analysis files `DIR/mut-<workflow>.json` (made by `evalkit.mutate` on this tree: the same
survivors `evalkit.coverage.scores` requires of the list). It prints the mutants that survived and are not in the list, and the mutants of the list that did not survive, and
exits 0 when there are none of either, 3 otherwise. With `--out` it writes the list as the analysis has it: the mutants that did not survive are left out, and each new survivor is
added as `{"verdict": "pending", "carried": "fresh judgment needed"}` with the reason, which has to be judged before `scores` accepts the list.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
import sys
from pathlib import Path

from .. import equivalence, mutate
from .. import model as model_mod
from ..worlds import load_spec

STATE_IN_DESC = re.compile(r"(?:^|[\s:])([A-Za-z_][A-Za-z0-9_]*)\.(?:access|on)\b")


def full_desc(m: dict) -> str:
    """The description a verdict carries: the operator, then the changed rule before and after (`change_version: finalized.access[0]: serve ... -> ...`)."""
    return f"{m['op']}: {m['desc']}"


class BadList(ValueError):
    """The list of verdicts cannot be remapped as it is."""


class OldFilesMismatch(BadList):
    """The folder given as the old workflow files is not the one the list was made for."""


@functools.lru_cache(maxsize=None)
def _pending_of(path: str, sha256: str) -> tuple[dict, ...]:
    return tuple(m for m in mutate.generate_mutants(Path(path)) if m.get("status") == "pending")


def clear_cache() -> None:
    _pending_of.cache_clear()


def mutants_of_file(path) -> dict[str, dict]:
    """The mutants of a workflow file that can be run: {hash: record}. Made once per file and content in a process."""
    p = str(path)
    return {m["hash"]: m for m in _pending_of(p, hashlib.sha256(Path(p).read_bytes()).hexdigest())}


def current_mutants(workflow: str) -> dict[str, dict]:
    """The mutants of the current workflow file that can be run: {hash: record}."""
    return mutants_of_file(load_spec(workflow).workflow_path)


def stale(verdicts: dict) -> list[tuple[str, str]]:
    """The (workflow, hash) pairs of the list that are not mutants of the current workflow file, in order."""
    out = []
    for wf in sorted(verdicts):
        current = current_mutants(wf)
        out += [(wf, h) for h in sorted(verdicts[wf]) if h not in current]
    return out


def require_old_files(old: dict, old_dir: Path) -> None:
    """Raises OldFilesMismatch unless every hash of the list is a mutant of the workflow file of `old_dir` with the description the list gives."""
    for wf in sorted(old):
        path = Path(old_dir) / f"{wf}.yml"
        if not path.exists():
            raise OldFilesMismatch(f"{wf}: there is no file {path}")
        made = mutants_of_file(path)
        bad = [h for h in sorted(old[wf]) if h not in made or full_desc(made[h]) != old[wf][h]["desc"]]
        if bad:
            raise OldFilesMismatch(f"{wf}: {len(bad)} of {len(old[wf])} mutants of the list are not mutants of {path} with the same description (first: {', '.join(bad[:3])}); "
                                   "the folder must hold the workflow files the list was made for")


CARRIED = ("unchanged", "fresh judgment needed")


def require_known_carried(old: dict) -> None:
    """Raises BadList naming the entries whose `carried` is neither `unchanged` nor `fresh judgment needed` (the spelling has to be exactly one of the two)."""
    bad = [f"{wf}:{h} ({e['carried']!r})" for wf in sorted(old) for h, e in sorted(old[wf].items()) if "carried" in e and e["carried"] not in CARRIED]
    if bad:
        raise BadList(f"{len(bad)} entries carry a value other than {' or '.join(repr(c) for c in CARRIED)}: {', '.join(bad[:5])}" + (f" and {len(bad) - 5} more" if len(bad) > 5 else ""))


def require_current(verdicts: dict) -> None:
    """Raises SystemExit naming the workflow and the first hashes if the list names a mutant that the current workflow files do not have."""
    bad = stale(verdicts)
    if bad:
        shown = ", ".join(f"{wf}:{h}" for wf, h in bad[:5])
        sys.exit(f"{len(bad)} of the mutants in the list are not mutants of the current workflow files (e.g. {shown}): the list was made for other workflow files; "
                 "make it again with `python -m evalkit.coverage.verdicts remap`")


def state_of(desc: str) -> str | None:
    m = STATE_IN_DESC.search(desc)
    return m.group(1) if m else None


def _without_guidance(state: dict) -> dict:
    return {k: v for k, v in (state or {}).items() if k != "guidance"}


def _outside_states(raw: dict) -> dict:
    return {k: v for k, v in raw.items() if k not in ("states", "name")}


def changed_context(old_raw: dict, new_raw: dict, desc: str) -> list[str]:
    """What differs, between the old and the current file, in what is compared for the mutant `desc`: the state it changes (access rules and actions, not the guidance),
    the workflow outside its states and the set of states. The rules of other states are not compared."""
    why = []
    state = state_of(desc)
    if state is None:
        why.append("the description names no state")
    elif _without_guidance((old_raw.get("states") or {}).get(state)) != _without_guidance((new_raw.get("states") or {}).get(state)):
        why.append(f"the access rules or actions of the state {state} changed")
    if _outside_states(old_raw) != _outside_states(new_raw):
        why.append("the workflow outside its states changed (initial state, default access, attributes or creation)")
    if set(old_raw.get("states") or {}) != set(new_raw.get("states") or {}):
        why.append("the states of the workflow changed")
    return why


def remap(old: dict, old_dir: Path) -> tuple[dict, dict]:
    """(the list for the current files, the report): per workflow the verdicts carried unchanged, needing a fresh judgment, matching no mutant or several.
    Raises OldFilesMismatch if `old_dir` does not hold the files the list was made for, BadList if an entry has an unknown `carried` value."""
    require_old_files(old, old_dir)
    require_known_carried(old)
    new, report = {}, {"workflows": {}, "unmapped": [], "ambiguous": [], "fresh": [], "totals": {}}
    for wf in sorted(old):
        mutants = current_mutants(wf)
        by_desc: dict[str, list[str]] = {}
        for h, m in mutants.items():
            by_desc.setdefault(full_desc(m), []).append(h)
        old_raw = mutate.load_raw(Path(old_dir) / f"{wf}.yml")
        spec = load_spec(wf)
        new_raw = mutate.load_raw(spec.workflow_path)
        model = model_mod.from_machine(wf, spec.machine())
        out, count = {}, {"unchanged": 0, "fresh": 0, "unmapped": 0, "ambiguous": 0}
        for h_old, v in sorted(old[wf].items()):
            hits = by_desc.get(v["desc"], [])
            if not hits:
                count["unmapped"] += 1
                report["unmapped"].append({"workflow": wf, "old_hash": h_old, "desc": v["desc"], "verdict": v["verdict"]})
                continue
            if len(hits) > 1:
                count["ambiguous"] += 1
                report["ambiguous"].append({"workflow": wf, "old_hash": h_old, "desc": v["desc"], "hashes": sorted(hits)})
                continue
            why = changed_context(old_raw, new_raw, v["desc"])
            graph = equivalence.decide(model, re.sub(r"^[a-z_]+: ", "", v["desc"]))
            if graph is not None and v["verdict"] == "equivalent" and graph["verdict"] != "equivalent":
                why.append(f"the graph check on the current file says {graph['verdict']}: {graph['reason']}")
            if v.get("carried") == "fresh judgment needed" and "independent" not in v:  # an earlier remap asked for a judgment that nobody has given
                why = [*(v.get("why") or ["an earlier remap asked for a fresh judgment"]), *[w for w in why if w not in (v.get("why") or [])]]
            entry = {**v, "carried": "fresh judgment needed" if why else "unchanged", "old_hash": h_old}
            entry.pop("why", None)
            if why:
                entry["why"] = why
                count["fresh"] += 1
                report["fresh"].append({"workflow": wf, "hash": hits[0], "desc": v["desc"], "verdict": v["verdict"], "why": why})
            else:
                count["unchanged"] += 1
            out[hits[0]] = entry
        new[wf] = out
        report["workflows"][wf] = {"verdicts": len(old[wf]), **count}
    for key in ("unchanged", "fresh", "unmapped", "ambiguous"):
        report["totals"][key] = sum(w[key] for w in report["workflows"].values())
    report["totals"]["verdicts"] = sum(w["verdicts"] for w in report["workflows"].values())
    report["totals"]["equivalent_claims"] = sum(1 for wf in old for v in old[wf].values() if v["verdict"] == "equivalent")
    return new, report


def reconcile(verdicts: dict, runs_dir: Path, workflows: list[str] | None = None) -> tuple[dict, dict]:
    """(the list as the analysis has it, a report of the differences). The survivors are read as `evalkit.coverage.scores.published` reads them."""
    from . import provenance, scores

    current = scores.Current()
    pub = scores.published(Path(runs_dir), {"code_sha256": provenance.code_hash()["sha256"]}, current, workflows)
    names = list(workflows) if workflows else sorted(pub["survivors"])
    out: dict = {}
    report: dict = {"workflows": {}, "new_survivors": [], "not_surviving": []}
    for wf in names:
        alive, listed = pub["survivors"][wf], set(verdicts.get(wf, {}))
        mutants = current.mutant_hashes(wf)
        if listed - mutants:
            raise BadList(f"{len(listed - mutants)} mutants of the list for {wf} are not mutants of the current file: make the list again with `remap`")
        by_hash = {m["hash"]: m for m in mutate.generate_mutants(load_spec(wf).workflow_path) if "hash" in m}
        out[wf] = {h: e for h, e in verdicts.get(wf, {}).items() if h in alive}
        for h in sorted(alive - listed):
            m = by_hash[h]
            out[wf][h] = {"desc": full_desc(m), "verdict": "pending", "carried": "fresh judgment needed",
                          "why": ["a survivor of the standard suite on the final workflow files that the list does not hold"], "reason": ""}
            report["new_survivors"].append({"workflow": wf, "hash": h, "desc": full_desc(m)})
        for h in sorted(listed - alive):
            report["not_surviving"].append({"workflow": wf, "hash": h, "desc": verdicts[wf][h]["desc"], "verdict": verdicts[wf][h]["verdict"]})
        report["workflows"][wf] = {"listed": len(listed), "surviving": len(alive), "both": len(alive & listed), "new": len(alive - listed), "not_surviving": len(listed - alive)}
    return out, report


def main(argv: list[str]) -> None:
    opts = {a: argv[i + 1] for i, a in enumerate(argv) if a in ("--verdicts", "--old-workflows", "--out", "--report", "--runs", "--workflows")}
    if argv and argv[0] == "reconcile":
        if "--verdicts" not in opts or "--runs" not in opts:
            sys.exit("reconcile needs --verdicts LIST.json and --runs DIR")
        lst = json.loads(Path(opts["--verdicts"]).read_text())
        try:
            new, rep = reconcile(lst, Path(opts["--runs"]), opts["--workflows"].split(",") if "--workflows" in opts else None)
        except Exception as e:  # noqa: BLE001  scores.ScoreError or BadList: nothing is compared
            sys.exit(f"cannot reconcile: {e}")
        for n in rep["new_survivors"]:
            print(f"survives and is not in the list: {n['workflow']}:{n['hash']} {n['desc']}")
        for n in rep["not_surviving"]:
            print(f"is in the list and does not survive: {n['workflow']}:{n['hash']} ({n['verdict']}) {n['desc']}")
        for wf, w in rep["workflows"].items():
            print(f"  {wf}: {w}")
        if "--report" in opts:
            Path(opts["--report"]).write_text(json.dumps(rep, indent=1, sort_keys=True))
        if "--out" in opts:
            Path(opts["--out"]).write_text(json.dumps(new, indent=1, sort_keys=True))
        same = not rep["new_survivors"] and not rep["not_surviving"]
        print("the survivors of the analysis are the mutants of the list" if same else f"{len(rep['new_survivors'])} survivors are not in the list, {len(rep['not_surviving'])} listed mutants do not survive")
        sys.exit(0 if same else 3)
    if not argv or argv[0] not in ("check", "remap") or "--verdicts" not in opts:
        sys.exit(__doc__)
    old = json.loads(Path(opts["--verdicts"]).read_text())
    if argv[0] == "check":
        bad = stale(old)
        for wf, h in bad:
            print(f"{wf}:{h} is not a mutant of the current file")
        print(f"{len(bad)} of {sum(len(v) for v in old.values())} verdicts name no mutant of the current workflow files")
        sys.exit(1 if bad else 0)
    if "--old-workflows" not in opts or "--out" not in opts:
        sys.exit("remap needs --old-workflows DIR and --out FILE")
    out = Path(opts["--out"])
    if out.exists() and out.resolve() == Path(opts["--verdicts"]).resolve():
        sys.exit("--out must not be the file given as --verdicts")
    out.unlink(missing_ok=True)  # a refused run leaves no list from an earlier run
    try:
        new, report = remap(old, Path(opts["--old-workflows"]))
    except BadList as e:
        sys.exit(f"{e}")
    t = report["totals"]
    report["written"] = not (t["unmapped"] or t["ambiguous"])
    if report["written"]:
        out.write_text(json.dumps(new, indent=1, sort_keys=True))
    if "--report" in opts:
        Path(opts["--report"]).write_text(json.dumps(report, indent=1, sort_keys=True))
    for u in report["unmapped"]:
        print(f"not written: {u['workflow']}:{u['old_hash']} matches no mutant of the current file: {u['desc']}")
    for a in report["ambiguous"]:
        print(f"not written: {a['workflow']}:{a['old_hash']} matches several mutants: {', '.join(a['hashes'])}")
    print(f"{t['verdicts']} verdicts ({t['equivalent_claims']} claimed equivalent): {t['unchanged']} carried unchanged, {t['fresh']} need a fresh judgment, "
          f"{t['unmapped']} match no mutant, {t['ambiguous']} match several")
    for wf, w in report["workflows"].items():
        print(f"  {wf}: {w}")
    sys.exit(0 if report["written"] else 1)


if __name__ == "__main__":
    main(sys.argv[1:])
