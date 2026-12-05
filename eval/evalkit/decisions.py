"""The distinct decisions of a request grid, and the 95% Wilson upper bound over them next to the bound over requests.

What a distinct decision is: one question asked by one person in one situation, whatever the channel, counted once over all channels. The
channel is therefore not part of the key. The key is the one the walk sets use
(`coverage.run`, "What a decision is"), so the grid and the walk sets count decisions the same way:

  (workflow, creation attributes, situation, the person as the oracle holds them, question)

  situation  the oracle's key of the point of the walk (`coverage.walks.situation_key`: state, newest version, the version as of each state, the
             choices made, the people named, the approvals given, invited, author, document unit). A grid record names its point as (walk, index);
             the key of every point is rebuilt from the grid's own walks (`paths.generate`) with `coverage.walks.keys_of`. Two walks that reach the
             same situation ask the same decision there.
  person     `coverage.run.person_record` of the person in the fixture's cast (the grid moves nobody).
  question   `coverage.run.kind_of`: open (list, get and the tool equivalents), find (keyword, semantic, hybrid and the tool searches), open of
             version v (get_version, tool_get_version), an action, or create.

A decision is a wrongful allow when any of its requests is one, a wrongful denial likewise, and a disagreement when any of its requests disagrees
with the oracle in the sense of `run.Run.disagreements` (allow or denial, existence leak, guidance, state or text). The upper bound is the upper end
of the two-sided 95% Wilson interval (`report.wilson_upper`); at zero it is 3.8415/(n + 3.8415). It indicates scale
only: the decisions are not independent.

Channel groups: direct (list, get, get_version, keyword, semantic, hybrid), agent tools (the tool_ channels), reads (the two
together), actions (action, create), all. A decision asked on a direct channel and on an agent tool is one decision in `reads` and in `all`, and one
in each of the two groups, so the groups do not add up to `all`.

    python -m evalkit.decisions --logs DIR [--baseline] [--json OUT] [WORKFLOW ...]

reads `<workflow>.json` (with --baseline: `<workflow>.baseline.json`) of DIR (`.json.gz` accepted), every workflow of the article by default, and
prints per workflow and channel group the requests and the distinct decisions, each with its wrongful allows, wrongful denials and disagreements
and their upper bound, then the same over all workflows counted (decisions of different workflows are different decisions). A log made
on walks other than the grid's walks of today is not counted: its situations cannot be rebuilt. It is named with the reason, the total leaves
it out, and the command then exits with an error after printing.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

from . import paths as paths_mod
from .coverage.run import kind_of, person_record
from .coverage.walks import keys_of
from .oracle import Cast
from .oracle.policy import load_policy
from .report import ITERATION_1, ITERATION_2, load, rate, wilson_upper

DEFINITION = ("A distinct decision is one question asked by one person in one situation, whatever the channel: "
              "key (workflow, creation attributes, the oracle's situation key, the person's record, question), the key of the walk sets (coverage.run).")
WORKFLOWS = [ITERATION_1, *ITERATION_2, "knowledge_asset", "card7_official_document", "regulation_single"]
DIRECT = ("list", "get", "get_version", "keyword", "semantic", "hybrid")
TOOLS = ("tool_list", "tool_get", "tool_get_version", "tool_search", "tool_search_semantic", "tool_search_hybrid")
ACTIONS = ("action", "create")
GROUPS: dict[str, tuple[str, ...]] = {"direct": DIRECT, "agent tools": TOOLS, "reads": DIRECT + TOOLS, "actions": ACTIONS, "all": DIRECT + TOOLS + ACTIONS}


def disagrees(r: dict) -> bool:
    """A request that disagrees with the oracle, as `run.Run.disagreements` counts it."""
    return (not r["agree"] or bool(r.get("existence_leak")) or r.get("guidance_ok") is False or r.get("state_ok") is False
            or r.get("text_ok") is False)


def grid_points(workflow: str, ps=None) -> tuple[dict[tuple[str, int], tuple], dict[str, tuple]]:
    """For the grid's walks of `workflow` (`paths.generate`, or `ps`): (walk id, index) -> (creation attributes, situation key), and person id ->
    the person's record."""
    ps = ps or paths_mod.generate(workflow)
    policy = load_policy(ps.spec.workflow_path)
    where = {}
    for p in ps.paths:
        attrs = tuple(sorted(p.attrs.items()))
        for i, k in enumerate(keys_of(ps.spec, ps.model, p.attrs, p.steps, policy)):
            where[(p.id, i)] = (attrs, k)
    cast = Cast.from_people(ps.spec.people)
    return where, {pid: person_record(cast[pid]) for pid in cast}


def key_of(workflow: str, where: dict, people: dict) -> Callable[[dict], tuple]:
    """The decision a grid record asks (the module's definition). A record whose point is not on the walks, or whose person is not in the cast,
    is refused: the log was made on other walks or another cast."""
    def key(r: dict) -> tuple:
        point = (r["path"], r["index"])
        if point not in where:
            raise ValueError(f"{workflow}: the request at {point} is not on the grid's walks (the log was made on other walks)")
        if r["person"] not in people:
            raise ValueError(f"{workflow}: the request of {r['person']!r} names a person who is not in the cast")
        if r["channel"] not in GROUPS["all"]:
            raise ValueError(f"{workflow}: the request at {point} is on a channel this count does not know: {r['channel']!r}")
        return (workflow, *where[point], people[r["person"]], kind_of(r))
    return key


def count(records: Iterable[dict], key: Callable[[dict], tuple]) -> dict:
    """Requests and distinct decisions (`key`), each with its wrongful allows, wrongful denials and disagreements and their upper bounds; `keys` is
    the set of decisions with their three verdicts, for pooling."""
    recs = list(records)
    dec: dict[tuple, list[bool]] = {}
    for r in recs:
        d = dec.setdefault(key(r), [False, False, False])
        d[0] |= bool(r["leak"])
        d[1] |= bool(r["denial"])
        d[2] |= disagrees(r)
    return summarise(len(recs), sum(bool(r["leak"]) for r in recs), sum(bool(r["denial"]) for r in recs), sum(disagrees(r) for r in recs), dec)


def summarise(n: int, leak: int, denial: int, wrong: int, dec: dict[tuple, list[bool]]) -> dict:
    m = len(dec)
    dl, dd, dw = (sum(v[i] for v in dec.values()) for i in range(3))
    return {"requests": n, "requests_wrongful_allow": leak, "requests_wrongful_denial": denial, "requests_disagreeing": wrong,
            "upper_wrongful_allow_over_requests": wilson_upper(leak, n), "upper_wrongful_denial_over_requests": wilson_upper(denial, n),
            "upper_disagreeing_over_requests": wilson_upper(wrong, n),
            "distinct_decisions": m, "decisions_wrongful_allow": dl, "decisions_wrongful_denial": dd, "decisions_disagreeing": dw,
            "upper_wrongful_allow_over_decisions": wilson_upper(dl, m), "upper_wrongful_denial_over_decisions": wilson_upper(dd, m),
            "upper_disagreeing_over_decisions": wilson_upper(dw, m), "keys": dec}


def by_group(records: list[dict], key: Callable[[dict], tuple]) -> dict[str, dict]:
    return {g: count([r for r in records if r["channel"] in chans], key) for g, chans in GROUPS.items()}


def pooled(parts: Iterable[dict]) -> dict:
    """The counts of several workflows together; a decision is counted once (the keys name the workflow)."""
    parts = list(parts)
    dec: dict[tuple, list[bool]] = {}
    for p in parts:
        for k, v in p["keys"].items():
            d = dec.setdefault(k, [False, False, False])
            for i in range(3):
                d[i] |= v[i]
    s = lambda f: sum(p[f] for p in parts)
    return summarise(s("requests"), s("requests_wrongful_allow"), s("requests_wrongful_denial"), s("requests_disagreeing"), dec)


def workflow_counts(workflow: str, records: list[dict], ps=None) -> dict[str, dict]:
    """The counts of one workflow's grid log, per channel group."""
    where, people = grid_points(workflow, ps)
    return by_group(records, key_of(workflow, where, people))


def public(c: dict) -> dict:
    return {k: v for k, v in c.items() if k != "keys"}


def table(per: dict[str, dict[str, dict]]) -> list[str]:
    head = ["workflow", "channels", "requests (n)", "distinct decisions", "wrongful allow: requests", "wrongful allow: decisions",
            "wrongful denial: requests", "wrongful denial: decisions", "disagreements: requests", "disagreements: decisions"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for wf, groups in per.items():
        for g, c in groups.items():
            n, m = c["requests"], c["distinct_decisions"]
            out.append(f"| {wf} | {g} | {n} | {m} | {rate(c['requests_wrongful_allow'], n)} | {rate(c['decisions_wrongful_allow'], m)} | "
                       f"{rate(c['requests_wrongful_denial'], n)} | {rate(c['decisions_wrongful_denial'], m)} | "
                       f"{rate(c['requests_disagreeing'], n)} | {rate(c['decisions_disagreeing'], m)} |")
    return out


def build(d: Path, workflows: list[str], baseline: bool = False) -> tuple[list[str], dict]:
    """The table and the counts of the grid logs of `workflows` in `d`. A log made on walks other than the grid's walks of today (its situations
    cannot be rebuilt) is not counted: it is listed under `not_counted` with the reason, and the total covers the workflows counted only."""
    per: dict[str, dict[str, dict]] = {}
    not_counted: dict[str, str] = {}
    for wf in workflows:
        log = load(d, f"{wf}.baseline.json" if baseline else f"{wf}.json")
        if log is None:
            continue
        try:
            per[wf] = workflow_counts(wf, log["records"])
        except ValueError as e:
            not_counted[wf] = str(e)
    if per:
        per["all workflows counted"] = {g: pooled(groups[g] for groups in per.values()) for g in GROUPS}
    lines = ["Distinct decisions: " + DEFINITION, "Cells: k/n; at k = 0 with the 95% Wilson upper bound (scale only; the decisions are not independent).", ""]
    lines += table(per)
    if not_counted:
        lines += ["", "Not counted (the total above leaves them out):"] + [f"- {wf}: {why}" for wf, why in not_counted.items()]
    data = {wf: {g: public(c) for g, c in groups.items()} for wf, groups in per.items()}
    return lines, {"counts": data, "not_counted": not_counted}


def main(argv: list[str]) -> None:
    args = list(argv)
    opts = {"--logs": None, "--json": None}
    for k in opts:
        if k in args:
            i = args.index(k)
            opts[k] = args[i + 1]
            del args[i:i + 2]
    baseline = "--baseline" in args
    if baseline:
        args.remove("--baseline")
    if not opts["--logs"]:
        raise SystemExit(__doc__)
    lines, data = build(Path(opts["--logs"]), args or WORKFLOWS, baseline)
    if not data["counts"] and not data["not_counted"]:
        raise SystemExit(f"no grid log of {args or WORKFLOWS} in {opts['--logs']}")
    if opts["--json"]:
        Path(opts["--json"]).parent.mkdir(parents=True, exist_ok=True)
        Path(opts["--json"]).write_text(json.dumps({"definition": DEFINITION, "baseline": baseline, **data}, indent=1))
    print("\n".join(lines))
    if data["not_counted"]:
        raise SystemExit(f"{len(data['not_counted'])} grid log(s) not counted: {', '.join(data['not_counted'])}")


if __name__ == "__main__":
    main(sys.argv[1:])
