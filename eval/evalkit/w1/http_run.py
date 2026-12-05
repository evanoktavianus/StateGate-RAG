"""The request grid over HTTP, compared with the request grid of the workflow engine run on the same tree, and the coverage replay with a progress line for each set.

    python -m evalkit.w1.http_run <workflow|all> [--paths N] [--repo memory|postgres] [--grid] [--socket] [--json out.json] [--fail-on-reason-mismatch]
    python -m evalkit.w1.http_run <workflow|all> --coverage standard,variants,returns,moves [--paths N | --shard I/N] [--repo memory|postgres] [--json out.json] [--fail-on-reason-mismatch]

The replay is `evalkit.http_replay` (the routes, the people, the oracle, the checks). With `--grid` every answer is also compared with the answer of the request grid of the workflow
engine (`evalkit.run.Run`, run in memory on this tree for the same paths): HTTP must serve what the engine serves on the same tree. The result names the grid it was compared with
(`against_grid.reference`: the commit, the number of records, their sha256, and the grid's own count of disagreements with the oracle and of step findings, which must be 0).
The commit of a result is the one of `evalkit.commit_record` (the COMMIT file of an archive). Every set of a coverage replay prints `PROGRESS n/N seconds`, which a job guard reads.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

from .. import paths as paths_mod
from ..http_coverage import HttpCoverageRun
from ..coverage import spec as spec_mod
from ..coverage import suite
from ..http_replay import FAIL_ON_REASON, HttpRun, finish, per_channel, reason_summary, render, right_changed, served_older
from .. import model as model_mod
from ..run import Run


# ── the grid of the engine ──
def grid_records(workflow: str, max_paths: int | None) -> tuple[dict, "Run"]:
    """The request grid of the workflow engine for the same paths, made now on this tree in memory (the records by key, and the run): the reference an answer over HTTP is compared with."""
    g = Run(workflow, http=False).run(max_paths)
    return {(r["path"], r["index"], r["person"], r["channel"], str(r["target"])): r for r in g.records}, g


def against_grid(run: HttpRun, max_paths: int | None = None) -> dict:
    """Every record of the run that has a counterpart in the grid of the engine: same want, same got, same existence and guidance verdict."""
    stored, grid = grid_records(run.workflow, max_paths)
    same = diff = by_policy = 0
    only_here: dict[str, int] = {}  # channels the grid does not have (the host's rules for owner and invited): checked against the host's rule, not the grid
    first = []
    for r in run.records:
        if r["channel"].startswith("ask_"):
            continue
        s = stored.get((r["path"], r["index"], r["person"], r["channel"], str(r["target"])))
        if s is None:
            only_here[r["channel"]] = only_here.get(r["channel"], 0) + 1
            continue
        plain = lambda x: json.loads(json.dumps(x))  # a pair may be a list in one record and a tuple in the other
        own = r["channel"] != "action"  # the grid does not byte-compare actions
        mine, theirs = plain((r["want"], r["got"], r.get("existence_leak") if own else None, r.get("guidance_ok"))), plain((s["want"], s["got"], s.get("existence_leak") if own else None, s.get("guidance_ok")))
        if mine == theirs:
            same += 1
        elif r.get("refused_by_host_policy"):
            by_policy += 1  # the creation rule accepted, the host refused: counted as its own category
        else:
            diff += 1
            first.append({"key": [r["path"], r["index"], r["person"], r["channel"], str(r["target"])], "http": mine, "grid": theirs}) if len(first) < 3 else None
    commit, clean = tree_state()
    digest = hashlib.sha256(json.dumps(sorted([list(k), json.loads(json.dumps(v["want"])), json.loads(json.dumps(v["got"]))] for k, v in stored.items()), sort_keys=True, default=str).encode()).hexdigest()
    reference = {"commit": commit, "tree_clean": clean, "records": len(stored), "sha256": digest, "disagreements_with_the_oracle": len(grid.disagreements()), "step_findings": len(grid.step_findings)}
    return {"reference": reference, "compared": same + diff + by_policy, "same": same, "different": diff, "refused_by_host_policy": by_policy, "not_in_grid": sum(only_here.values()), "not_in_grid_by_channel": only_here, "first_differences": first}


def tree_state() -> tuple[str | None, bool | None]:
    """The commit the code is at and whether the tree is that commit's (`evalkit.commit_record`: from git in a checkout, from the COMMIT file of an archive); `None` when the tree does not say."""
    from ..commit_record import commit_record

    record = commit_record(Path(__file__).resolve().parents[3])
    return record.get("commit"), (None if record.get("dirty") is None else not record["dirty"])


def run_sets(workflow: str, only: set[str] | None, max_walks: int | None = None, repo: str = "memory", shard: tuple[int, int] | None = None) -> dict:
    t0 = time.time()
    res = {"workflow": workflow, "repo": repo, "sets": {}, "disagreements": [], "channels": {}}
    decisions: set = set()
    total = 0
    checks = spec_mod.load(workflow).checks  # the requests each variant adds, as `suite.make_run` gives them to the in-process run
    all_sets = suite.build_sets(workflow, only)
    for k, s in enumerate(all_sets, 1):
        label, spec, walks = s.label, s.spec, s.walks
        walks = walks[:max_walks] if shard is None else walks[shard[0] :: shard[1]]  # a shard: every N-th walk of each set, so N machines together run every walk once
        model = model_mod.from_machine(workflow, spec.machine())
        run = HttpCoverageRun(workflow, spec, model, walks, label=label, variant=s.variant, checks=checks.get(s.variant, []), repo=repo).run()
        bad = run.disagreements()
        reasons = run.reason_disagreements()
        decisions |= run.decisions
        total += len(run.records)
        for c, v in per_channel(run).items():
            acc = res["channels"].setdefault(c, {k: 0 for k in v})
            for key in v:  # not `k`: it numbers the sets for the PROGRESS line below
                acc[key] += v[key]
        res["sets"][label] = {"walks": len(walks), "records": len(run.records), "http_calls": run.http_calls, "decisions": len(run.decisions), "disagreements": len(bad),
                              "step_findings": run.step_findings, "unexpected_statuses": len(run.unexpected), "reason_disagreements": len(reasons), "walk_ids": [w.id for w in walks]}
        res["disagreements"] += [{k: r[k] for k in ("variant", "path", "index", "person", "channel", "target", "want", "got", "state")} for r in bad[:10]]
        res.setdefault("reason_disagreements", []).extend({k: r.get(k) for k in ("variant", "path", "index", "person", "channel", "target", "want", "got", "reason_oracle", "reason_engine", "reason_system", "reason_agree", "api_agree", "state")} for r in reasons[:10])
        print(f"   {label:34s} walks {len(walks):4d} records {len(run.records):7d} HTTP calls {run.http_calls:7d} decisions {len(run.decisions):6d} disagreements {len(bad)} step findings {len(run.step_findings)} unexpected {len(run.unexpected)}", flush=True)
        print(f"PROGRESS {k}/{len(all_sets)} {time.time() - t0:.0f}", flush=True)  # the line a job guard reads (sets done of the sets of the run)
    res["records"], res["decisions"], res["seconds"] = total, len(decisions), round(time.time() - t0, 1)
    res["reason_mismatches"] = sum(v["reason_disagreements"] for v in res["sets"].values())  # the refusal-reason mismatches of every set (`reason_disagreements` holds the first ten of each)
    res["http_calls"] = sum(v["http_calls"] for v in res["sets"].values())
    print(f"{workflow}: {total} records, {res['http_calls']} HTTP calls, {len(decisions)} distinct decisions, {len(res['disagreements'])} disagreements, {res['reason_mismatches']} refusal-reason mismatches, {res['seconds']} s", flush=True)
    return res


def main(argv: list[str]) -> None:
    args = list(argv)
    fail_on_reason = FAIL_ON_REASON in args
    args = [a for a in args if a != FAIL_ON_REASON]
    opt = {"--paths": None, "--repo": "memory", "--json": None, "--coverage": None, "--shard": None}
    over_socket = "--socket" in args
    args = [a for a in args if a != "--socket"]
    for k in opt:
        if k in args:
            i = args.index(k)
            opt[k] = args[i + 1]
            del args[i : i + 2]
    against = "--grid" in args
    args = [a for a in args if a != "--grid"]
    workflows = paths_mod.WORKFLOWS if args[0] == "all" else [args[0]]
    n = int(opt["--paths"]) if opt["--paths"] else None
    report = []
    for wf in workflows:
        if opt["--coverage"]:
            shard = None
            if opt["--shard"]:  # "I/N": walk number I, I+N, I+2N, ... of every set
                if n is not None:
                    raise SystemExit("--paths and --shard cannot be used together")
                try:
                    shard = tuple(int(x) for x in opt["--shard"].split("/"))
                except ValueError:
                    raise SystemExit("--shard is I/N, two whole numbers") from None
                if len(shard) != 2 or not 0 <= shard[0] < shard[1]:
                    raise SystemExit("--shard I/N needs 0 <= I < N")
            report.append(run_sets(wf, set(opt["--coverage"].split(",")), n, opt["--repo"], shard))
            report[-1]["shard"] = list(shard) if shard else None
            report[-1]["commit"], report[-1]["tree_clean"] = tree_state()
            continue
        t0 = time.time()
        run = HttpRun(wf, repo=opt["--repo"], socket=over_socket).run(n)
        print(render(run, time.time() - t0))
        entry = {"workflow": wf, "repo": opt["--repo"], "records": len(run.records), "http_calls": run.http_calls, "by_channel": per_channel(run), "step_findings": run.step_findings,
                 "unexpected_statuses": run.unexpected, "disagreements": len(run.disagreements()),
                 "digest_checks": len(run.digest_checks), "digest_check_disagreements": len(run.digest_check_disagreements()), "served_older": served_older(run),
                 "right_changed": right_changed(run), **reason_summary(run)}
        if against:
            entry["against_grid"] = against_grid(run, n)
            print("against the grid of the engine:", json.dumps({k: v for k, v in entry["against_grid"].items() if k != "first_differences"}))
        report.append(entry)
        if run.disagreements() or run.digest_check_disagreements():
            print("first disagreement:", (run.disagreements() + run.digest_check_disagreements())[0])
    if opt["--json"]:
        Path(opt["--json"]).parent.mkdir(parents=True, exist_ok=True)
        Path(opt["--json"]).write_text(json.dumps(report, indent=1, default=str))
    finish(report, fail_on_reason)


if __name__ == "__main__":
    main(sys.argv[1:])
