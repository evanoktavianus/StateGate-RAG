"""The two scores of the mutation analysis of the published sample, with the survivors of the standard suite run on the full sets.

    python -m evalkit.coverage.survivors scores --merged survivors_all.json --verdicts eval/results/survivor_verdicts.json [--judgments eval/results/survivor_judgments.json] [--runs eval/results/runs/e2]

The list (`survivor_verdicts.json`) is what the runs were made for and is never changed by a judgment. The judgments of the people go in a file of their own, `{workflow: {hash: {"independent": {"verdict": ...}}}}`
(`--judgments`; `evalkit.coverage.survivors` hashes only the list): `scores` puts each one on the entry of its mutant, and refuses a judgment for a mutant that is not in the list.

The analysis (`runs/e2/mut-*.json`, one file per workflow, made by `evalkit.mutate` on the tree that runs) killed `K0` of `N` mutants with the standard suite, counted as
`evalkit.mutate.DEFINITION` says: `N` holds the judged mutants and the crash kills (a crash on the mutant while the unmutated workflow does not crash), a crash kill is in `K0`,
and a harness fault (a crash on the unmutated workflow too) is in neither, only counted. The survivors of that analysis are the mutants of the list (`survivor_verdicts.json`); `survivors_all.json` (a complete
merge of `survivors`) says which of them the full sets kill. Raw score: (K0 + survivors killed) / N. Score after the equivalent mutants: the same numerator over the same
denominator minus the mutants judged equivalent. A mutant is judged equivalent by the independent judgment in its `independent` field (`{"verdict": "equivalent" | "not_equivalent" | "unsure"}`)
when it has one, else by the verdict in the list. A mutant that is killed is never left out of the count, and is listed when it was called equivalent. `unsure` is not equivalent.

Nothing is computed unless all of this holds, and the refusal names what differs:
  - there is exactly one analysis file for every workflow of `evalkit.paths.WORKFLOWS`, named `mut-<workflow>.json`, and no file for another workflow (a workflow whose suite killed every
    mutant has an analysis file and no survivors in the list: its kills count);
  - every analysis file can be read: it is a JSON object with the records, the totals, the sample size and the population, and its records (judged mutants and crash kills) and harness faults together are its sample size (an empty or
    hollow file is refused, naming the file); the score is printed with the sample and the population it comes from;
  - the analysis of every workflow carries `workflow_sha256` and `code_sha256` (an older file does not: make the analysis again on this tree), the first equals the sha256 of the
    workflow file as it is now, and the second equals the code hash of the merge;
  - the mutants of the list are mutants of the workflow files as they are now;
  - for every workflow the survivors of the analysis are exactly the mutants of the list (the same hashes, not only the same number);
  - the merge is complete, was made for this list, and holds exactly its mutants;
  - every `carried` value is `unchanged` or `fresh judgment needed`, no entry marked `fresh judgment needed` lacks an independent judgment, and every independent judgment is well formed.
"""

from __future__ import annotations

import glob
import hashlib
import json
import sys
from pathlib import Path

from ..mutate import DEFINITION
from .survivors import verdicts_hash

JUDGMENTS = ("equivalent", "not_equivalent", "unsure")
FRESH = "fresh judgment needed"
CARRIED = ("unchanged", FRESH)


class ScoreError(Exception):
    pass


class Current:
    """What the tree that runs says about a workflow: the sha256 of its file and the hashes of its mutants."""

    def __init__(self) -> None:
        self._mutants: dict[str, set[str]] = {}

    def workflows(self) -> list[str]:
        from ..paths import WORKFLOWS

        return list(WORKFLOWS)

    def workflow_sha256(self, workflow: str) -> str:
        from ..worlds import load_spec

        return hashlib.sha256(Path(load_spec(workflow).workflow_path).read_bytes()).hexdigest()

    def mutant_hashes(self, workflow: str) -> set[str]:
        from .. import mutate
        from ..worlds import load_spec

        if workflow not in self._mutants:
            self._mutants[workflow] = {m["hash"] for m in mutate.generate_mutants(load_spec(workflow).workflow_path) if "hash" in m}
        return self._mutants[workflow]


def _listing(items, shown: int = 5) -> str:
    items = sorted(items)
    return ", ".join(items[:shown]) + (f" and {len(items) - shown} more" if len(items) > shown else "")


def _read_analysis(f: str) -> dict:
    """The analysis in the file `f`, or a refusal that names the file: an empty file, text that is not JSON, JSON that is not an object, and an object without what an analysis holds."""
    name = Path(f).name
    try:
        d = json.loads(Path(f).read_text())
    except (OSError, ValueError) as e:
        raise ScoreError(f"{name}: cannot be read as JSON ({type(e).__name__}: {str(e)[:80]})") from None
    if not isinstance(d, dict):
        raise ScoreError(f"{name}: holds a JSON {type(d).__name__}, not the analysis of a workflow (an object)")
    lacking = [k for k in ("workflow", "records", "total", "sample_size", "population") if k not in d]
    if lacking:
        raise ScoreError(f"{name}: is not the analysis of a workflow made by evalkit.mutate (it has no {', '.join(lacking)})")
    wrong = _wrong_types(d)
    if wrong:
        raise ScoreError(f"{name}: is not the analysis of a workflow made by evalkit.mutate ({'; '.join(wrong)})")
    return d


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _wrong_types(d: dict) -> list[str]:
    """What an analysis holds that has the wrong type: the fields `published` reads (the workflow's name, the records with a hash and whether the suite killed the mutant, the totals,
    the crashed runs, the sample and the population, and the two stamps when they are there)."""
    out = []
    if not isinstance(d["workflow"], str):
        out.append("workflow is not a name")
    recs = d["records"]
    if not isinstance(recs, list):
        out.append("records is not a list")
    else:
        bad = [i for i, r in enumerate(recs) if not (isinstance(r, dict) and isinstance(r.get("hash"), str) and isinstance(r.get("killed_by_suite"), bool))]
        if bad:
            out.append(f"record {bad[0]} has no hash and a true or false killed_by_suite" + (f" ({len(bad)} records)" if len(bad) > 1 else ""))
    if not isinstance(d["total"], dict) or not _is_int(d["total"].get("judged")):
        out.append("total is not an object with a whole number judged")
    if not isinstance(d.get("crashed", []), list):
        out.append("crashed is not a list")
    out += [f"{k} is not a whole number" for k in ("sample_size", "population") if not _is_int(d[k])]
    out += [f"{k} is not text" for k in ("workflow_sha256", "code_sha256") if k in d and not isinstance(d[k], str)]
    return out


def published(runs_dir: Path, merged: dict, current: Current, workflows: list[str] | None = None) -> dict:
    """What the analysis of every workflow says, once it is certain that it was made for the workflow files and the code of the merge:
    {"killed_by_suite", "judged", "harness_faults", "survivors": {workflow: set of hashes}}. `workflows` names the workflows that have to be there (default: all of them)."""
    files = sorted(glob.glob(str(Path(runs_dir) / "mut-*.json")))
    if not files:
        raise ScoreError(f"no mut-*.json files in {runs_dir}")
    out = {"killed_by_suite": 0, "judged": 0, "harness_faults": 0, "sampled": 0, "population": 0, "survivors": {}}
    every = list(current.workflows())
    required = list(workflows) if workflows else every
    loaded, seen = [], {}
    for f in files:
        d = _read_analysis(f)
        name, wf = Path(f).name, d["workflow"]
        if wf in seen:
            raise ScoreError(f"the analysis of {wf} is in two files, {seen[wf]} and {name}: one file per workflow, named mut-<workflow>.json")
        seen[wf] = name
        loaded.append((name, d))
    for name, d in loaded:  # after the copies are found: a copy of a file has another name than its own
        if name != f"mut-{d['workflow']}.json" or d["workflow"] not in every:
            raise ScoreError(f"the file {name} holds the analysis of {d['workflow']}: a file is named mut-<workflow>.json, and the workflow is one of the workflows ({_listing(every)})")
    missing = [wf for wf in required if wf not in seen]
    if missing:
        raise ScoreError(f"there is no analysis file for {_listing(missing)} in {runs_dir}: one file mut-<workflow>.json for every workflow ({len(required)}); a workflow without survivors has its file too")
    for name, d in loaded:
        wf = d["workflow"]
        if "workflow_sha256" not in d or "code_sha256" not in d:
            raise ScoreError(f"the analysis of {wf} ({name}) carries no workflow_sha256 and code_sha256: it was made before they were recorded; make the analysis again on this tree")
        have = current.workflow_sha256(wf)
        if d["workflow_sha256"] != have:
            raise ScoreError(f"the analysis of {wf} was made for the workflow file {d['workflow_sha256']}, the file now is {have}: make the analysis again on this tree")
        if d["code_sha256"] != merged.get("code_sha256"):
            raise ScoreError(f"the analysis of {wf} was made by code {d['code_sha256']}, the merge by code {merged.get('code_sha256')}: both have to be made on the same tree")
        records, total = d["records"], d["total"]
        if "definition" in total:  # written under evalkit.mutate.DEFINITION: the records are the denominator, harness faults are apart
            if len(records) != total["denominator"]:
                raise ScoreError(f"the analysis of {wf} holds {len(records)} records and says a denominator of {total['denominator']}")
            faults = total["harness_faults"]
        else:  # an older file: no crash may be in it (its crashes were not classed)
            if len(records) != total["judged"]:
                raise ScoreError(f"the analysis of {wf} holds {len(records)} records and says {total['judged']} judged")
            if d.get("crashed"):
                raise ScoreError(f"the analysis of {wf} ({name}) has crashes that are not classed as crash kills or harness faults: make the analysis again on this tree")
            faults = 0
        if len(records) + faults != d["sample_size"]:
            raise ScoreError(f"the analysis of {wf} ({name}) holds {len(records)} records and {faults} harness faults, and says it covers a sample of {d['sample_size']} mutants: it is incomplete")
        killed = (lambda r: r["killed"]) if "definition" in total else (lambda r: r["killed_by_suite"])
        survivors = {r["hash"] for r in records if not killed(r) or r.get("killed_by_new_walks")}  # killed by the standard suite alone is a kill of the suite
        out["killed_by_suite"] += len(records) - len(survivors)
        out["judged"] += len(records)
        out["harness_faults"] += faults
        out["sampled"] += d["sample_size"]
        out["population"] += d["population"]
        out["survivors"][wf] = survivors
    return out


def judgment_of(entry: dict) -> tuple[bool, str]:
    """(is equivalent, where the judgment comes from: 'independent' or 'claim')."""
    ind = entry.get("independent")
    if ind is not None:
        return ind["verdict"] == "equivalent", "independent"
    return entry["verdict"] == "equivalent", "claim"


def compute(merged: dict, verdicts: dict, runs_dir: Path, current: Current | None = None) -> dict:
    current = current or Current()
    if not merged.get("complete") or not merged.get("all"):
        raise ScoreError("the merge is not complete: it was not run with --all over every set with walks")
    if merged.get("verdicts_sha256") != verdicts_hash(verdicts):
        raise ScoreError("the merge was made for another list of mutants than the one given")
    listed = {f"{wf}:{h}" for wf, d in verdicts.items() for h in d}
    if set(merged["mutants"]) != listed:
        raise ScoreError("the merge and the list do not hold the same mutants")
    for wf, d in sorted(verdicts.items()):
        gone = set(d) - current.mutant_hashes(wf)
        if gone:
            raise ScoreError(f"{len(gone)} mutants of the list for {wf} are not mutants of the workflow file as it is now ({_listing(gone)}): the list was made for another file; make it again")
    pub = published(runs_dir, merged, current)
    for wf in sorted(set(pub["survivors"]) | set(verdicts)):
        alive, listed_wf = pub["survivors"].get(wf, set()), set(verdicts.get(wf, {}))
        if alive != listed_wf:
            raise ScoreError(f"the survivors of the analysis of {wf} are not the mutants of the list: alive but not listed: [{_listing(alive - listed_wf)}]; listed but not alive: [{_listing(listed_wf - alive)}]")
    bad = [f"{wf}:{h}" for wf, d in sorted(verdicts.items()) for h, e in sorted(d.items())
           if "independent" in e and not (isinstance(e["independent"], dict) and e["independent"].get("verdict") in JUDGMENTS)]
    if bad:
        raise ScoreError(f"{len(bad)} independent judgments are malformed (each is {{\"verdict\": one of {', '.join(JUDGMENTS)}}}): {_listing(bad)}")
    odd = [f"{wf}:{h} ({e['carried']!r})" for wf, d in sorted(verdicts.items()) for h, e in sorted(d.items()) if "carried" in e and e["carried"] not in CARRIED]
    if odd:
        raise ScoreError(f"{len(odd)} entries carry a value other than 'unchanged' or {FRESH!r}: {_listing(odd)}")
    waiting = [f"{wf}:{h}" for wf, d in sorted(verdicts.items()) for h, e in sorted(d.items()) if e.get("carried") == FRESH and "independent" not in e]
    if waiting:
        raise ScoreError(f"{len(waiting)} mutants need a fresh judgment and have no independent judgment yet ({_listing(waiting)})")
    k0, n, faults = pub["killed_by_suite"], pub["judged"], pub["harness_faults"]
    killed_more = sum(1 for m in merged["mutants"].values() if m["killed"])
    left_out, claim_only, killed_called_equivalent, unsure = 0, 0, [], 0
    claim_equivalent_judged_not, claim_not_judged_equivalent = [], []
    for key, m in sorted(merged["mutants"].items()):
        entry = verdicts[m["workflow"]][m["hash"]]
        eq, source = judgment_of(entry)
        if source == "independent":
            claimed = entry["verdict"] == "equivalent"
            if claimed and entry["independent"]["verdict"] == "not_equivalent":
                claim_equivalent_judged_not.append(key)
            elif not claimed and eq:
                claim_not_judged_equivalent.append(key)
        if eq and m["killed"]:
            killed_called_equivalent.append(key)
        elif eq:
            left_out += 1
            claim_only += source == "claim"
        elif source == "independent" and entry["independent"]["verdict"] == "unsure":
            unsure += 1
    return {"judged": n, "harness_faults": faults, "definition": DEFINITION, "sampled": pub["sampled"], "population": pub["population"], "killed_by_suite": k0, "killed_more": killed_more, "killed": k0 + killed_more, "left_out": left_out, "left_out_by_claim": claim_only,
            "killed_called_equivalent": killed_called_equivalent, "unsure": unsure, "claimed_equivalent_judged_not": claim_equivalent_judged_not,
            "claimed_not_equivalent_judged_equivalent": claim_not_judged_equivalent}


def render(r: dict) -> str:
    n, k, out = r["judged"], r["killed"], r["left_out"]
    lines = [f"Standard suite: {r['killed_by_suite']} of {r['judged']} mutants killed (crash kills included)" + (f"; {r['harness_faults']} harness faults left out of the count" if r.get("harness_faults") else "")
             + f". Full sets: {r['killed_more']} more of the survivors killed. Killed in all: {k}.",
             f"Raw score: {k}/{n} = {k / n:.4f} (a sample of {r['sampled']} of the {r['population']} mutants of the workflow files).",
             f"Score without the mutants judged equivalent ({out} left out): {k}/{n - out} = {k / (n - out):.4f}."]
    lines.append(f"The judgments of equivalence are independent for {out - r['left_out_by_claim']} of the {out} mutants left out"
                 + (f"; using the author's claims for {r['left_out_by_claim']} mutants." if r["left_out_by_claim"] else "."))
    if r["unsure"]:
        lines.append(f"{r['unsure']} mutants judged 'unsure' are kept in the count.")
    if r["killed_called_equivalent"]:
        lines.append(f"{len(r['killed_called_equivalent'])} mutants called equivalent are killed and are not left out: " + ", ".join(r["killed_called_equivalent"]))
    if r["claimed_equivalent_judged_not"]:
        lines.append(f"Claimed equivalent, judged not equivalent independently ({len(r['claimed_equivalent_judged_not'])}): " + ", ".join(r["claimed_equivalent_judged_not"]))
    if r["claimed_not_equivalent_judged_equivalent"]:
        lines.append(f"Not claimed equivalent, judged equivalent independently ({len(r['claimed_not_equivalent_judged_equivalent'])}): " + ", ".join(r["claimed_not_equivalent_judged_equivalent"]))
    return "\n".join(lines)


def with_judgments(verdicts: dict, judgments: dict) -> dict:
    """The list with each judgment of the people put on the entry of its mutant (the list itself is not changed)."""
    out = {wf: {h: dict(e) for h, e in d.items()} for wf, d in verdicts.items()}
    for wf, d in judgments.items():
        for h, j in d.items():
            if h not in out.get(wf, {}):
                raise ScoreError(f"a judgment is given for {wf}:{h}, which is not a mutant of the list")
            if not isinstance(j, dict) or "independent" not in j:
                raise ScoreError(f"the judgment of {wf}:{h} has no `independent` field")
            out[wf][h]["independent"] = j["independent"]
    return out


def main(argv: list[str]) -> int:
    o = {"--merged": None, "--verdicts": None, "--runs": "eval/results/runs/e2", "--judgments": None}
    for i in range(0, len(argv), 2):
        if argv[i] not in o or i + 1 >= len(argv):
            print(f"unknown or incomplete option {argv[i]!r}: --merged, --verdicts, --judgments, --runs", file=sys.stderr)
            return 2
        o[argv[i]] = argv[i + 1]
    if not o["--merged"] or not o["--verdicts"]:
        print("--merged survivors_all.json and --verdicts FILE are required", file=sys.stderr)
        return 2
    try:
        verdicts = json.loads(Path(o["--verdicts"]).read_text())
        if o["--judgments"]:
            verdicts = with_judgments(verdicts, json.loads(Path(o["--judgments"]).read_text()))
        print(render(compute(json.loads(Path(o["--merged"]).read_text()), verdicts, Path(o["--runs"]))))
    except ScoreError as e:
        print(f"no score: {e}", file=sys.stderr)
        return 1
    return 0
