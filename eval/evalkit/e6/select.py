"""The one selection step of the E6 records: one record per run key, and the questions to leave out read from a file.

    python -m evalkit.e6.select --results RUN/results.jsonl [--nostate RUN/nostate_results.jsonl] --per-key last|first --out DIR
    python -m evalkit.e6.select plan --plan PLAN.json --leave-out FILE|none --out PLAN2.json      (a run plan without some questions)

writes `DIR/results.jsonl.gz` (and `DIR/nostate_results.jsonl.gz`): one record per run key, chosen by `--per-key` (`last`: the record written last, the one a restart
keeps; `first`), every question kept. These are the files that ship. The questions a reported figure leaves out are not removed here: every tool that makes a figure
takes them as a file (`--drop-questions FILE|none`, one id per line or a JSON list, the format of `evalkit.e6.guidance_analysis`), so the shipped records give both
the figures without them and the figures with them. Every step prints what it removed.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

PER_KEY = ("last", "first")


def read(path) -> list[dict]:
    """The records of a results file, `.jsonl` or `.jsonl.gz`, in file order; a line that is not JSON (a write cut by a crash) is skipped and counted by `read_counted`."""
    return read_counted(path)[0]


def read_counted(path) -> tuple[list[dict], int]:
    path = Path(path)
    opener = gzip.open if path.name.endswith(".gz") else open
    out, cut = [], 0
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                cut += 1
    return out, cut


def write(path, records: list[dict]) -> None:
    """`.jsonl.gz` with one record per line, written with a fixed gzip header (no file name, time 0), so the same records give the same bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as z:
        for r in records:
            z.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))


def one_per_key(records: list[dict], rule: str = "last") -> tuple[list[dict], dict]:
    """One record per `key` by `rule` (PER_KEY), in the order the keys first appear; and the counts: records read, kept, removed, keys that had more than one."""
    if rule not in PER_KEY:
        raise ValueError(f"--per-key must be one of {PER_KEY}, not {rule!r}")
    chosen: dict[str, dict] = {}
    seen: dict[str, int] = {}
    for r in records:
        k = r["key"]
        seen[k] = seen.get(k, 0) + 1
        if rule == "last" or k not in chosen:
            chosen[k] = r
    kept = list(chosen.values())
    return kept, {"rule": rule, "read": len(records), "kept": len(kept), "removed": len(records) - len(kept), "keys_with_more_than_one": sum(n > 1 for n in seen.values())}


class Incomplete(ValueError):
    """The records are not a complete run: a counted key whose last record ended without an answer, a planned key with no record, or a record whose key is not planned."""


def incomplete(kept: list[dict], planned=None) -> dict:
    """What makes the kept records (one per key) not a complete run: the keys whose record ended without an answer (`runcheck.RUN_AGAIN`), and, when the planned keys are
    given, the planned keys with no record and the record keys that are not planned."""
    from .runcheck import RUN_AGAIN

    have = {r["key"] for r in kept}
    out = {"no_answer": sorted(r["key"] for r in kept if r.get("stop_reason") in RUN_AGAIN), "missing": [], "not_planned": []}
    if planned is not None:
        planned = set(planned)
        out["missing"], out["not_planned"] = sorted(planned - have), sorted(have - planned)
    return out


def require_complete(kept: list[dict], planned=None, what: str = "records") -> None:
    """Raises `Incomplete`, with the counts and the first keys, unless every kept record ended with an answer and (with `planned`) the keys are exactly the planned ones,
    as `evalkit.e7.score.final_records` requires of E7: an unfinished or missing run is run again before anything is counted."""
    bad = incomplete(kept, planned)
    parts = [f"{len(bad['no_answer'])} run key(s) whose last record ended without an answer (e.g. {bad['no_answer'][:3]})" if bad["no_answer"] else "",
             f"{len(bad['missing'])} planned key(s) with no record (e.g. {bad['missing'][:3]})" if bad["missing"] else "",
             f"{len(bad['not_planned'])} record key(s) not in the plan (e.g. {bad['not_planned'][:3]})" if bad["not_planned"] else ""]
    parts = [p for p in parts if p]
    if parts:
        raise Incomplete(f"refused: {what}: " + "; ".join(parts) + ": the run is not complete (a restart of the runner or the no-state arm runs these keys)")


def read_drop_list(arg: str) -> list[str]:
    """The question ids of `--drop-questions`: `none` is the empty list; otherwise a JSON list of ids or one id per line (the format of `evalkit.e6.guidance_analysis`)."""
    from .guidance_analysis import read_drop_list as same

    return same(arg)


def drop_questions(records: list[dict], ids) -> tuple[list[dict], dict]:
    """The records without the questions in `ids`, and the counts removed: questions listed, listed questions present, runs, question-asker pairs."""
    gone = set(ids)
    kept = [r for r in records if r.get("qid") not in gone]
    out = [r for r in records if r.get("qid") in gone]
    return kept, {"listed": len(gone), "present": len({r.get("qid") for r in out}), "not_present": sorted(gone - {r.get("qid") for r in out}),
                  "runs_removed": len(out), "pairs_removed": len({(r.get("qid"), r.get("user"), r.get("model")) for r in out})}


def say(step: str, counts: dict) -> None:
    print(f"{step}: " + ", ".join(f"{k} {v}" for k, v in counts.items()), flush=True)


def plan_without(plan: list[dict], ids) -> tuple[list[dict], dict]:
    """A run plan without the runs of the questions in `ids` (to leave questions out of a run, not only out of its figures), and the counts removed."""
    return drop_questions(plan, ids)


def main(argv: list[str]) -> int:
    if argv[:1] == ["plan"]:  # python -m evalkit.e6.select plan --plan PLAN.json --leave-out FILE|none --out PLAN2.json
        kv = dict(zip(argv[1::2], argv[2::2]))
        if not {"--plan", "--leave-out", "--out"} <= set(kv):
            print("usage: python -m evalkit.e6.select plan --plan PLAN.json --leave-out FILE|none --out PLAN2.json")
            return 2
        plan, counts = plan_without(json.loads(Path(kv["--plan"]).read_text(encoding="utf-8")), read_drop_list(kv["--leave-out"]))
        say(f"plan: questions left out of the run ({kv['--leave-out']})", counts)
        Path(kv["--out"]).write_text(json.dumps(plan), encoding="utf-8")
        return 0
    kv = dict(zip(argv[::2], argv[1::2]))
    if "--results" not in kv or "--out" not in kv or "--per-key" not in kv:
        print(__doc__)
        return 2
    out = Path(kv["--out"])
    report = {}
    for name, flag in (("results", "--results"), ("nostate_results", "--nostate")):
        if flag not in kv:
            continue
        records, cut = read_counted(kv[flag])
        kept, counts = one_per_key(records, kv["--per-key"])
        counts["cut_lines_skipped"] = cut
        say(f"{name}: one record per run key", counts)
        write(out / f"{name}.jsonl.gz", kept)
        report[name] = counts
    (out / "SELECT.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
