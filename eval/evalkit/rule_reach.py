"""Which transitions and which access rules the request grid's walks reach, read by the oracle alone.

    python -m evalkit.rule_reach [--coverage] [<workflow> ...]          every workflow when none is named; --coverage: the coverage walks as well

A walk of `evalkit.paths.generate` is replayed on the oracle (never the engine): after the creation and after every step, every person of the cast is
matched to the access rule of the state that covers them (the first rule whose `when` the document meets and whose `who` covers the person). A rule is
reached when it covers some person in some situation, and each alternative of its `who` list when it covers such a person; a transition is reached when a walk takes it. The grid tests what its walks reach, so a rule or a
transition that no walk reaches is not tested: the report lists them, and the command exits with status 1 if there is one.
"""

from __future__ import annotations

import json
import sys

from . import paths as P
from .coverage.walks import MOVE, changes_of, oracle_doc
from .oracle import who as W
from .oracle.doc import Cast
from .oracle.policy import load_policy


def reach(workflow: str, coverage: bool = False) -> dict:
    """The grid's walks (`paths.generate`), and with `coverage` every set of walks of `evalkit.coverage.suite` as well (variants of the cast,
    returns, person moves)."""
    ps = P.generate(workflow)
    sets = [(ps.spec, ps.paths)]
    if coverage:
        from .coverage.suite import build_sets

        sets += [(s.spec, s.walks) for s in build_sets(workflow)]
    policy = load_policy(ps.spec.workflow_path)
    reached: set[tuple[str, int]] = set()
    terms: set[tuple[str, int, int]] = set()  # (state, rule, alternative of its who list) that covered someone

    def mark(od, cast) -> None:
        rules = policy.access_rules(od.state)
        for pid in cast:
            rule = od._rule(pid)
            if rule is not None:
                i = next(i for i, r in enumerate(rules) if r is rule)
                reached.add((od.state, i))
                alts = rule["who"] if isinstance(rule["who"], list) else [rule["who"]]
                for j, alt in enumerate(alts):
                    if W.covers(alt, cast[pid], od, "access", policy.default_access):
                        terms.add((od.state, i, j))

    for spec, walks in sets:
        for path in walks:
            cast = Cast.from_people(spec.people)
            od = oracle_doc(spec, policy, cast, path.attrs)
            mark(od, cast)
            for s in path.steps:
                if s.action == MOVE:
                    od.move(s.input["person"], **changes_of(s))
                    cast = od.cast
                elif not od.apply(s.actor, s.action, s.input, s.event).allowed:
                    raise RuntimeError(f"{workflow} {path.id}: the oracle refuses {s.action} by {s.actor}, which the walk took")
                mark(od, cast)
    rules = [(state, i, json.dumps(r.get("who"), default=str)) for state in policy.states for i, r in enumerate(policy.access_rules(state))]
    alts = [(state, i, j, json.dumps(a, default=str)) for state in policy.states for i, r in enumerate(policy.access_rules(state))
            for j, a in enumerate(r["who"] if isinstance(r["who"], list) else [r["who"]])]
    edges = [(e.state, e.action) for e in ps.model.edges]
    taken = ps.edges_covered()
    return {"workflow": workflow, "rules": len(rules), "rules_reached": sum((s, i) in reached for s, i, _ in rules),
            "rules_not_reached": [{"state": s, "rule": i, "who": w} for s, i, w in rules if (s, i) not in reached],
            "terms": len(alts), "terms_reached": sum((s, i, j) in terms for s, i, j, _ in alts),
            "terms_not_reached": [{"state": s, "rule": i, "term": j, "who": w} for s, i, j, w in alts if (s, i, j) not in terms],
            "transitions": len(edges), "transitions_reached": sum(e in taken for e in edges),
            "transitions_not_reached": [{"state": s, "action": a, "why": ps.uncoverable_edges.get((s, a), "")} for s, a in edges if (s, a) not in taken]}


def main(argv: list[str]) -> int:
    coverage = "--coverage" in argv
    names = [a for a in argv if a != "--coverage"]
    res = [reach(w, coverage) for w in (names or P.WORKFLOWS)]
    for r in res:
        print(f"{r['workflow']}: rules {r['rules_reached']}/{r['rules']}, terms of the who lists {r['terms_reached']}/{r['terms']}, transitions {r['transitions_reached']}/{r['transitions']}")
        for x in r["rules_not_reached"]:
            print(f"  rule not reached: {x['state']} [{x['rule']}] who {x['who']}")
        for x in r["terms_not_reached"]:
            print(f"  term not reached: {x['state']} [{x['rule']}].who[{x['term']}] {x['who']}")
        for x in r["transitions_not_reached"]:
            print(f"  transition not reached: {x['state']} --{x['action']}-- {x['why']}")
    return 1 if any(r["rules_not_reached"] or r["terms_not_reached"] or r["transitions_not_reached"] for r in res) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
