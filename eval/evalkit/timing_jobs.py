"""The refusal-timing study on many machines: each repeat on a machine of its own, then the repeats of each slice and control joined.

    python -m evalkit.timing_jobs plan [--study FILE]                      the jobs, one per world, number of people asked for and repeat (JSON on stdout)
    python -m evalkit.timing_jobs run JOB --out DIR [--study FILE] [--collector-off]   one job: every slice and control of its world, each in a process of its own with one repeat
    python -m evalkit.timing_jobs join PARTS_DIR OUT_DIR [--study FILE]    the repeats of each slice and control joined into one result (refusal_timing.combine)

A job holds every slice and every control of one world at one number of people, for one repeat, so the controls that set a world's bar are timed on
the machine its cases are timed on. The study file (`timing_study.json`) gives the slices, the controls, the pairs and the repeats. A part is the
`--keep` output of one process (`refusal_timing --repeats 1 --keep`); `join` puts the parts of a slice or control together in the order of the
repeats and refuses a slice or control that does not have exactly the study's number of repeats, each made in a process of its own, or a part whose base seed
is not the one the plan gives its repeat (or a base seed two repeats share). The joined results are what `merge_timing` reads.
Each command of repeat r is given `--seed r`, the base seed of the order of its pairs (refusal_timing.pair_order), so every repeat
has its own order and the same again when it is run again; `--collector-off` (a cross-check only) is passed to every command of the job."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .merge_timing import load_controls, load_study
from .refusal_timing import combine


def safe(text: str) -> str:
    return text.replace(":", "-")


def part_name(world: str, people: int, what: str, repeat: int) -> str:
    """The file of one part: the world, the people asked for, the level (or `ctl-<control>`) and the repeat."""
    return f"{safe(world)}_{people}_{what}_r{repeat}.json"


def plan(study_file: str | None = None) -> list[dict]:
    """The jobs: for each world and number of people of the study, one job per repeat, each with the commands of every slice and control of that world."""
    study, controls = load_study(study_file), load_controls(study_file)
    groups: dict = {}
    for e in study:
        groups.setdefault((e["world"], e["people_arg"]), {"slices": [], "controls": []})["slices"].append(e)
    for e in controls:
        groups.setdefault((e["world"], e["people_arg"]), {"slices": [], "controls": []})["controls"].append(e)
    jobs = []
    for (world, people), g in sorted(groups.items(), key=str):
        repeats = {e["repeats"] for e in g["slices"] + g["controls"]}
        if len(repeats) != 1:
            raise SystemExit(f"{world} at {people} people: the study gives more than one number of repeats: {sorted(repeats)}")
        for r in range(repeats.pop()):
            commands = []
            for e in g["slices"]:
                commands.append({"part": part_name(world, people, e["level"], r), "args": ["--world", world, "--level", e["level"], "--people", str(people), "--n", str(e["n_pairs"]), "--seed", str(r)]})
            for e in g["controls"]:
                commands.append({"part": part_name(world, people, f"ctl-{e['control']}", r), "args": ["--world", world, "--level", "both", "--control", e["control"], "--people", str(people), "--n", str(e["n_pairs"]), "--seed", str(r)]})
            jobs.append({"job": f"{safe(world)}_{people}_r{r}", "world": world, "people": people, "repeat": r, "commands": commands})
    return jobs


def run_job(job: str, out: str, study_file: str | None = None, collector_off: bool = False) -> int:
    """Runs the commands of one job, one process each; stops at the first that fails. `collector_off`: the cross-check switch of refusal_timing, given to each."""
    found = [j for j in plan(study_file) if j["job"] == job]
    if not found:
        raise SystemExit(f"no job {job!r} in the plan")
    Path(out).mkdir(parents=True, exist_ok=True)
    for c in found[0]["commands"]:
        cmd = [sys.executable, "-m", "evalkit.refusal_timing", *c["args"], "--repeats", "1", "--keep", *(["--collector-off"] if collector_off else []), "--json", str(Path(out) / c["part"])]
        done = subprocess.run(cmd)
        if done.returncode:
            print(f"FAILED {c['part']}: exit {done.returncode}", flush=True)
            return done.returncode
        print(f"done {c['part']}", flush=True)
    return 0


def join(parts_dir: str, out_dir: str, study_file: str | None = None) -> list[str]:
    """Joins the parts of each slice and control; returns the problems (nothing is written for a slice or control with a problem)."""
    problems, wanted = [], {}
    for j in plan(study_file):
        for c in j["commands"]:
            stem = c["part"].rsplit("_r", 1)[0]
            planned = int(c["args"][c["args"].index("--seed") + 1])  # the base seed the plan gives this repeat
            wanted.setdefault(stem, []).append((j["repeat"], Path(parts_dir) / c["part"], planned))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for stem, parts in sorted(wanted.items()):
        missing = [p.name for _, p, _ in parts if not p.exists()]
        if missing:
            problems.append(f"{stem}: no part {missing}")
            continue
        children = [json.loads(p.read_text()) for _, p, _ in sorted(parts)]
        seeds = [(p.name, planned, c["order"].get("base_seed")) for (_, p, planned), c in zip(sorted(parts), children) if isinstance(c.get("order"), dict)]
        wrong = [f"{name} has the base seed {got}, the plan gives {planned}" for name, planned, got in seeds if got != planned]
        repeated = sorted({got for _, _, got in seeds if [g for _, _, g in seeds].count(got) > 1}, key=str)
        if wrong or repeated:
            problems.append(f"{stem}: " + "; ".join(wrong + [f"two or more repeats have the base seed {s}: {[n for n, _, g in seeds if g == s]}" for s in repeated]))
            continue
        pids = [next(v for v in c.values() if isinstance(v, dict) and "pids" in v)["pids"][0] for c in children]
        if len(set(pids)) != len(pids):
            problems.append(f"{stem}: two repeats were made in one process: {pids}")
            continue
        try:
            joined = combine(children)
        except RuntimeError as e:
            problems.append(f"{stem}: {e}")
            continue
        (Path(out_dir) / f"{stem}.json").write_text(json.dumps(joined, indent=1))
    return problems


def main(argv: list[str]) -> int:
    args = list(argv)
    study = None
    if "--study" in args:
        i = args.index("--study")
        study = args[i + 1]
        del args[i:i + 2]
    if args[:1] == ["plan"]:
        print(json.dumps(plan(study), indent=1))
        return 0
    if args[:1] == ["run"] and "--out" in args:
        off = "--collector-off" in args
        args = [a for a in args if a != "--collector-off"]
        i = args.index("--out")
        return run_job(args[1], args[i + 1], study, off)
    if args[:1] == ["join"] and len(args) == 3:
        problems = join(args[1], args[2], study)
        for p in problems:
            print("PROBLEM:", p)
        return 1 if problems else 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
