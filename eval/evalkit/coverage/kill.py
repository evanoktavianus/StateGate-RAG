"""When does a mutant count as killed by a set of walks.

The original workflow is run on the set, then the mutant. `summarise` reduces a run to what the decision needs. `verdict(original, mutant)`:

  - raises `OriginalDisagrees` if the original itself has a request that differs from the oracle or a step the oracle refuses: such a set says nothing about a
    mutant and is never counted, either way;
  - says `killed` if the mutant has a request that differs from the oracle, or refuses a step of a walk the original accepts (the original having none of either, a
    difference is a difference the mutant made);
  - otherwise says `survives`, and raises `RequestCountDiffers` if the mutant was asked a different number of requests than the original (a run that stopped or
    changed shape without a visible difference is an error, not a survival).
"""

from __future__ import annotations

from ..mutate import differs


class OriginalDisagrees(Exception):
    pass


class RequestCountDiffers(Exception):
    pass


def summarise(run) -> dict:
    bad = [r for r in run.records if differs(r)]
    return {"requests": len(run.records), "bad": len(bad), "step_findings": len(run.step_findings),
            "first": [[r["path"], r["index"], r["person"], r["channel"], str(r["target"])] for r in bad[:3]] + [[f["path"], f["index"], "step", f["what"][:80]] for f in run.step_findings[:3] if "path" in f]}


def verdict(original: dict, mutant: dict, where: str = "") -> str:
    if original["bad"] or original["step_findings"]:
        raise OriginalDisagrees(f"the original workflow disagrees with the oracle on {where or 'this set'}: {original['bad']} requests, {original['step_findings']} steps, first {original['first'][:1]}")
    if mutant["bad"] or mutant["step_findings"]:
        return "killed"
    if mutant["requests"] != original["requests"]:
        raise RequestCountDiffers(f"the mutant was asked {mutant['requests']} requests on {where or 'this set'}, the original {original['requests']}")
    return "survives"
