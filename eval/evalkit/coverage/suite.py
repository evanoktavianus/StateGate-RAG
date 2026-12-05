"""The coverage walk sets of a workflow, and a command that runs them through the grid.

    python -m evalkit.coverage.suite <workflow|all> [--repo memory|postgres] [--only standard,variants,returns,mixed,moves,splits] [--json out.json]

A set is (label, spec, walks). `standard`: the paths of `evalkit.paths` (the standard suite's walks, for comparison and for the counts of
distinct decisions). `variants`: the same standard walks made again for each variant of the world file's `coverage:` section. `returns`: repeated
returns with uploads in between (every workflow), also for each variant. `mixed`: returns through two different cycles one after the other. `moves`: a person moves partway through the standard walks and the returns (each distinct situation).
`splits`: where the members vote between two actions, a split vote decided by the last member, on the base and on each variant (see `walks.split_walks`).
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .. import model as model_mod
from .. import paths as paths_mod
from ..paths import WORKFLOWS, Path_
from . import spec as spec_mod
from . import walks as W
from .run import CoverageRun


@dataclass
class CoverageSet:
    label: str
    variant: str | None  # the variant of the world file the walks were made for (None: the world as the grid has it)
    spec: object
    walks: list[Path_]
    notes: dict = field(default_factory=dict)  # for the returns sets: how many routes the walks leave out (see `walks.return_walks`)


def build_sets(workflow: str, only: set[str] | None = None) -> list[CoverageSet]:
    """Every set of walks of a workflow, in a fixed order. `only` limits the kinds: standard, variants, returns, mixed, moves, splits."""
    cov = spec_mod.load(workflow)
    base = cov.base
    model = model_mod.from_machine(workflow, base.machine())
    want = lambda k: only is None or k in only
    out: list[CoverageSet] = []
    if want("standard"):
        out.append(CoverageSet("standard", None, base, paths_mod.generate(workflow, spec=base).paths))
    for name, vspec in cov.variants.items():
        if want("variants"):
            out.append(CoverageSet(f"variant:{name}", name, vspec, paths_mod.generate(workflow, spec=vspec).paths))
    limits = W.route_limits(model)
    if want("returns"):
        out.append(CoverageSet("returns", None, base, W.return_walks(base, model, f"{workflow}:ret")[0], limits))
        for name, vspec in cov.variants.items():
            out.append(CoverageSet(f"returns:{name}", name, vspec, W.return_walks(vspec, model, f"{workflow}:ret:{name}")[0], limits))
    if want("mixed"):
        out.append(CoverageSet("returns:mixed", None, base, W.return_walks(base, model, f"{workflow}:mix", mixed=True)[0], limits))
    if want("moves"):
        by_variant: dict[str | None, list[Path_]] = {}
        for mv in cov.moves:
            spec = cov.spec_of(mv.variant)
            if mv.variant not in by_variant:
                by_variant[mv.variant] = paths_mod.generate(workflow, spec=spec).paths + W.return_walks(spec, model, f"{workflow}:ret")[0]
            out.append(CoverageSet(f"moves:{mv.name}", mv.variant, spec, W.moved_walks(spec, model, by_variant[mv.variant], [mv], f"{workflow}:mv")))
    if want("splits"):
        for name, vspec in [(None, base), *cov.variants.items()]:
            walks = W.split_walks(vspec, model, paths_mod.generate(workflow, spec=vspec).paths, f"{workflow}:split" + (f":{name}" if name else ""))
            if walks:
                out.append(CoverageSet("splits" + (f":{name}" if name else ""), name, vspec, walks))
    return out


def sets_for(workflow: str, only: set[str] | None = None) -> list[tuple[str, object, list[Path_]]]:
    """`build_sets` as (label, spec, walks)."""
    return [(s.label, s.spec, s.walks) for s in build_sets(workflow, only)]


def make_run(workflow: str, s: CoverageSet, walks: list[Path_] | None = None, **kw) -> CoverageRun:
    """The grid over the walks of one set (or over `walks`, some of them), with the checks its variant adds."""
    cov = spec_mod.load(workflow)
    model = model_mod.from_machine(workflow, s.spec.machine())
    return CoverageRun(workflow, s.spec, model, s.walks if walks is None else walks, label=s.label, variant=s.variant, checks=cov.checks.get(s.variant, []), **kw)


def run_sets(workflow: str, only: set[str] | None, repo: str = "memory") -> dict:
    t0 = time.time()
    res = {"workflow": workflow, "sets": {}, "disagreements": []}
    decisions: set = set()
    total_req = 0
    for cs in build_sets(workflow, only):
        label, walks = cs.label, cs.walks
        run = make_run(workflow, cs, repo=repo, http=True).run()  # every refused open also asked through /ask
        bad = run.disagreements()
        decisions |= run.decisions
        total_req += len(run.records)
        res["sets"][label] = {"walks": len(walks), "situations": sum(len(w.steps) + 1 for w in walks), "requests": len(run.records),
                              "decisions": len(run.decisions), "disagreements": len(bad), "step_findings": run.step_findings, "ask_checks": run.ask_checks}
        res["disagreements"] += [{k: r[k] for k in ("variant", "path", "index", "person", "channel", "target", "want", "got", "state")} for r in bad[:10]]
    res["requests"], res["decisions"], res["seconds"] = total_req, len(decisions), round(time.time() - t0, 1)
    return res


def main(argv: list[str]) -> None:
    args = list(argv)
    opts = {"--repo": "memory", "--only": None, "--json": None}
    for k in opts:
        if k in args:
            i = args.index(k)
            opts[k] = args[i + 1]
            del args[i : i + 2]
    names = WORKFLOWS if args and args[0] == "all" else args
    only = set(opts["--only"].split(",")) if opts["--only"] else None
    out = [run_sets(w, only, opts["--repo"]) for w in names]
    for r in out:
        print(f"{r['workflow']}: {r['requests']} requests, {r['decisions']} distinct decisions, {len(r['disagreements'])} disagreements, {r['seconds']} s")
        for label, s in r["sets"].items():
            print(f"   {label:34s} walks {s['walks']:4d} situations {s['situations']:5d} requests {s['requests']:7d} decisions {s['decisions']:6d} disagreements {s['disagreements']} step findings {len(s['step_findings'])}")
        for d in r["disagreements"][:5]:
            print("   first:", d)
    if opts["--json"]:
        Path(opts["--json"]).write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
