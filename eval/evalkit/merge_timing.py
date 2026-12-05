"""Puts the results of the refusal-timing study together: one result per world and number of people, one per control, checked to be complete, with the rule for reading a gap applied.

    python -m evalkit.merge_timing [--study timing_study.json] [--allow-partial] [--no-rule] --out DIR result_1.json result_2.json ...

Each result is the `--json` output of `python -m evalkit.refusal_timing` (one world, one number of people asked for, one level or more; or a control). The study is the file
`timing_study.json`: its `slices` (world, number of people asked for, level, pairs per run, runs per case, whether each repeat is a process of its own) and its `controls`
(world, number of people asked for, control, pairs, runs). Edit that file alone to run fewer slices. The slices of one world and one number of people asked for are
joined into `DIR/timing_<world>_<people asked for>.json` with the same keys as a single run (`entries`, `people`, `world`, and one record per case, key
`<route>/<level>/<label>`, engine cases `<route>/engine/<label>`), plus `people_arg`, `commit`, `tree_clean`, `slices`, the control gap `control_max_abs_gap_ms` and, per case, the reading
of the rule (`rule`, see below). A control is joined into `DIR/timing_<world>_<people asked for>_ctl_<control>.json`. It stops, with every problem named, when
- a result of the study has no result, or a result is of a world, size, level, history or control that the study does not list;
- a case that a listed slice has is missing, or a case is in two slices, or a case is not one of the study's;
- the results of one world and size name different commits, or one of them was made on a tree that is not known to be that commit's, or they differ in `entries` or `states`, or the world holds
  a number of people other than were asked for (when a number was asked for); or the slices and the controls together are not all of one commit;
- the results differ in how their pairs were ordered or in the collector switch (`order`: scheme, seed rule, warm-up, `collector_off`), or the slices of one world differ
  in the base seeds of their repeats or ran on Python versions of more than one major.minor; the merged result keeps the base seeds and, per case and repeat, the
  seed, the pairs each side went first and the digest of the order;
- a case does not have the fields of a case, its pairs or its repeats are not the study's, `gaps_ms` does not have one gap per repeat, `gap_ci95_ms` is not two numbers, a case at the host or HTTP level
  read the text index or was not timed on two refusals as not found, or its `gap_ms` is not the median of its `gaps_ms`.
The cases of a world are those the study lists (`expected_for`: every route at each level and history of an entry); a run on fewer histories or levels than
the study lists is not complete and is refused. `--allow-partial` (for a pilot) relaxes only the missing cases and slices: what is written then carries `"partial": true` and the list of what is
missing, under the name `..._partial.json`; the commit, tree, pairs and repeats checks are never relaxed.

The merge needs the study's controls to read the gaps and raises without any control case; `--no-rule` merges and checks without reading them. Each group of the study carries `control_max_abs_gap_ms` (its own bar), `control_cases_used`, `controls_used`, the pooled values beside them (`control_max_abs_gap_ms_pooled`, `control_cases_used_pooled`) and, when a listed control has no result, `controls_missing` (as `world@people:control`) and `partial`; each case of `rule` has the verdict under its own bar and `verdict_pooled`.

The rule (fixed before the measurements): `C` is the largest `|gap_ms|` over the control cases of the SAME world at the same number of people (the pooled maximum over every control is recorded beside it). A case reads `difference` only if all 7 process gaps (`gaps_ms`) have one sign
(none 0), its interval excludes 0 on that side, the smallest process gap in absolute value is larger than `C`, and Holm's procedure at 0.05 over the t-test p-values of every gap case
of the study (two-sided, one-sample, of the process gaps) rejects it. A case that is not a difference reads `equivalent within ±0.1 ms` when Holm over the TOST p-values of every case
(margin 0.1 ms) rejects it, else `undecided at this resolution`. A calibration check on the controls comes first: when more of them have p < 0.05 than the one-sided 99 % binomial
limit for a rate of 5 % allows, no case is called either (`family`). For a world with several histories,
`history_growth` per route and level is true only if every history reads `difference`, all their gaps have the same sign and their sizes (absolute values) increase in the order of the histories."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

STATES = "states:"  # the world of every state of a workflow (`refusal_timing.run_states`)
STATE_WORKFLOWS = ("card1_policy_analysis_simple", "card2_policy_analysis_individual", "card5_policy_analysis_sensitive", "card7_official_document", "knowledge_asset",
                   "policy_analysis_other_unit_single", "policy_analysis_team_single", "regulation_single")  # `refusal_timing.STATE_WORKFLOWS`, a test keeps the two equal
NOTHING_HIDDEN = {"regulation_single": ("amended", "in_force", "repealed")}  # states in which every person of the cast may open the document: no document there (a test compares with the grid)
SEARCHES = ("keyword", "semantic", "hybrid")
ANSWERED = ("list", *SEARCHES)  # requests that are answered (with nothing), not refused
HISTORY_LABELS = ("h4", "h50", "h500", "h2000")
ROUTES = {"multistate": ("act_approve", "act_return", "act_submit", "act_unoffered", "open", "upload"), "large": ("open", "act")}
LABELS = {"multistate": ("under_approval",), "large": ("large",)}
LEVELS = ("host", "http")
CASE_FIELDS = {"n_pairs", "repeats", "hidden_ms", "missing_ms", "gap_ms", "gaps_ms", "gap_ci95_ms", "gap_spread_ms", "text_reads", "reply", "pids", "hidden_runs_ms", "missing_runs_ms", "run_ci95_ms"}


STUDY_FILE = Path(__file__).with_name("timing_study.json")
NOT_FOUND = {"hidden": "404 not_found", "missing": "404 not_found"}
EMPTY = {"hidden": "200 empty", "missing": "200 empty"}
VERDICT_YES, VERDICT_NO = "difference", "undecided at this resolution"
DELTA_MS = 0.1  # the equivalence margin of the TOST
ALPHA = 0.05  # the family-wise rate of Holm's procedure over all the gap cases of the study
VERDICT_EQ = f"equivalent within ±{DELTA_MS} ms"


def is_states(world: str) -> bool:
    return world.startswith(STATES) and world[len(STATES):] in STATE_WORKFLOWS


def known_world(world) -> bool:
    return isinstance(world, str) and (world in ROUTES or is_states(world))


def state_labels(world: str) -> dict[str, list[str]]:
    """The labels of the world of every state and the routes of each: the first state at each history, then each later state that hides something; each with
    open, open a version, upload, each action the state offers (upload apart), one it does not offer, list and the three searches."""
    from docflow import Machine
    from .worlds import load_spec

    workflow = world[len(STATES):]
    machine = Machine.load(load_spec(workflow).workflow_path)
    later = [st for st in sorted(machine.states) if st != machine.initial and st not in NOTHING_HIDDEN.get(workflow, ())]
    out = {}
    for label, state in [*((h, machine.initial) for h in HISTORY_LABELS), *((st, st) for st in later)]:
        acts = sorted(a for a in machine.states[state] if a != "upload")
        out[label] = ["open", "open_version", "upload", *(f"act_{a}" for a in acts), "act_unoffered", *ANSWERED]
    return out


def state_control_routes(world: str, control: str) -> list[str]:
    """The routes of a control in the world of every state: same (identifier routes, searches, list), ghost2 (identifier routes, searches), twin (identifier routes)."""
    from docflow import Machine
    from .worlds import load_spec

    machine = Machine.load(load_spec(world[len(STATES):]).workflow_path)
    first = sorted(a for a in machine.states[machine.initial] if a != "upload")[0]
    ids = ["open", "open_version", "upload", f"act_{first}", "act_unoffered"]
    return {"same": [*ids, *SEARCHES, "list"], "ghost2": [*ids, *SEARCHES], "twin": ids}[control]


def load_study(path: Path | str | None = None) -> list[dict]:
    """The slices of the study: dicts with `world`, `people_arg`, `level` and, for one history only, `history`."""
    return json.loads(Path(path or STUDY_FILE).read_text())["slices"]


def load_controls(path: Path | str | None = None) -> list[dict]:
    """The controls of the study: dicts with `world`, `people_arg` and `control`."""
    return json.loads(Path(path or STUDY_FILE).read_text()).get("controls", [])


def labels_of_entry(entry: dict) -> tuple:
    """The labels a study entry asks for: the world's own (`history` absent or "all") or the one history named."""
    if entry.get("control"):
        return (f"ctl_{entry['control']}",)
    h = entry.get("history", "all")
    return LABELS[entry["world"]] if h == "all" else (f"h{h}",)


def study_plan(study: list[dict], world: str, people_arg: int) -> tuple[set, set]:
    """The pairs per run and the runs per case that the study lists for a world and a number of people asked for."""
    mine = [e for e in study if (e["world"], e["people_arg"]) == (world, people_arg)]
    return {e.get("n_pairs") for e in mine}, {e.get("repeats") for e in mine}


def study_separate(study: list[dict], world: str, people_arg: int) -> bool:
    """Whether the study asks for each repeat of a case to be made in a process of its own."""
    return any(e.get("separate_processes") for e in study if (e["world"], e["people_arg"]) == (world, people_arg))


def expected_cases(world: str, levels: tuple = LEVELS) -> set[str]:
    """Every case of a world with its own labels: each route at the listed levels and each label; the large world also has the engine alone, once per route."""
    out = {f"{r}/{lv}/{lb}" for r in ROUTES[world] for lv in levels for lb in LABELS[world]}
    if world == "large":
        out |= {f"{r}/engine/{lb}" for r in ROUTES[world] for lb in LABELS[world]}
    return out


def expected_for(world: str, entries: list[dict]) -> set[str]:
    """The cases the entries of the study ask for: each route at the level and the labels of each entry (a control: both levels); the large world also has the engine alone."""
    if is_states(world):
        out = set()
        for e in entries:
            levels = LEVELS if e.get("control") else (e["level"],)
            if e.get("control"):
                out |= {f"{r}/{lv}/ctl_{e['control']}" for r in state_control_routes(world, e["control"]) for lv in levels}
            else:
                out |= {f"{r}/{lv}/{lb}" for lb, routes in state_labels(world).items() for r in routes for lv in levels}
        return out
    out = set()
    for e in entries:
        levels = LEVELS if e.get("control") else (e["level"],)
        out |= {f"{r}/{lv}/{lb}" for r in ROUTES[world] for lv in levels for lb in labels_of_entry(e)}
    if world == "large":
        out |= {f"{r}/engine/{lb}" for r in ROUTES[world] for e in entries for lb in labels_of_entry(e)}
    return out


def order_of(result: dict):
    """What must be the same in every result merged: how the pairs were ordered and whether the collector was off (not the base seeds or the seeds of the runs)."""
    o = result.get("order")
    return {k: o.get(k) for k in ("scheme", "seed_from", "warm_up", "collector_off")} if isinstance(o, dict) else o


def cases_of(result: dict) -> dict:
    return {k: v for k, v in result.items() if isinstance(v, dict) and "gap_ms" in v}


def levels_of(result: dict) -> set[str]:
    """The levels (host, http) a result has cases of."""
    return {k.split("/")[1] for k in cases_of(result) if k.split("/")[1] in LEVELS}


def check_case(tag: str, k: str, v: dict, pairs: set, repeats: set, separate: bool, problems: list[str]) -> None:
    """The checks of one case."""
    if set(v) != CASE_FIELDS:
        problems.append(f"{tag}: case {k} has the fields {sorted(v)}")
        return
    if v["n_pairs"] not in pairs or v["repeats"] not in repeats:
        problems.append(f"{tag}: case {k} has {v['n_pairs']} pairs and {v['repeats']} repeats; the study asks for {sorted(pairs, key=str)} and {sorted(repeats, key=str)}")
    if len(v["gaps_ms"]) != v["repeats"]:
        problems.append(f"{tag}: case {k} has {len(v['gaps_ms'])} gaps for {v['repeats']} repeats")
    elif v["gap_ms"] != statistics.median(v["gaps_ms"]) and abs(v["gap_ms"] - statistics.median(v["gaps_ms"])) > 1e-12:
        problems.append(f"{tag}: case {k}: gap_ms is not the median of gaps_ms")
    runs_h, runs_m = v["hidden_runs_ms"], v["missing_runs_ms"]
    if not (isinstance(runs_h, list) and isinstance(runs_m, list) and len(runs_h) == len(runs_m) == len(v["gaps_ms"]) == v["repeats"]
            and all(abs((h - m) - g) < 1e-9 for h, m, g in zip(runs_h, runs_m, v["gaps_ms"]))):
        problems.append(f"{tag}: case {k}: the medians of the runs do not give the gaps of the runs")
    if not (isinstance(v["run_ci95_ms"], list) and len(v["run_ci95_ms"]) == v["repeats"] and all(isinstance(c, list) and len(c) == 2 and c[0] <= c[1] for c in v["run_ci95_ms"])):
        problems.append(f"{tag}: case {k}: one interval of two numbers is needed for each run")
    if not isinstance(v["pids"], list) or len(v["pids"]) != v["repeats"]:
        problems.append(f"{tag}: case {k}: one process id per repeat is needed, got {v['pids']}")
    elif separate and len(set(v["pids"])) != v["repeats"]:
        problems.append(f"{tag}: case {k}: the study asks for a process of its own for each repeat; the process ids are {v['pids']}")
    ci = v["gap_ci95_ms"]
    if not (isinstance(ci, list) and len(ci) == 2 and all(isinstance(x, (int, float)) for x in ci)):
        problems.append(f"{tag}: case {k}: gap_ci95_ms is not two numbers")
    elif ci[0] > ci[1]:
        problems.append(f"{tag}: case {k}: gap_ci95_ms has its lower end above its upper end: {ci}")
    answered = k.split("/")[0] in ANSWERED
    if k.split("/")[1] != "engine" and v["reply"] != (EMPTY if answered else NOT_FOUND):
        problems.append(f"{tag}: case {k} was not timed on two " + ("answers with nothing" if answered else "refusals as not found") + f": {v['reply']}")
    if k.split("/")[1] != "engine" and v["text_reads"] != 0:
        problems.append(f"{tag}: case {k} read the text index {v['text_reads']} times; a refused request must not")


def merge_group(tag: str, group: list[dict], entries: list[dict], world: str, people_arg: int, allow_partial: bool, problems: list[str]) -> dict:
    """One group of results (a world and size, or a control) joined and checked against the entries that list it."""
    people = group[0].get("people")
    levels = {lv for e in entries for lv in ((e["level"],) if not e.get("control") else LEVELS)}
    have = set().union(*[levels_of(s) for s in group])
    if have - levels:
        problems.append(f"{tag}: cases at levels that the study does not list: {sorted(have - levels)}")
    if len({s.get("people") for s in group}) > 1:
        problems.append(f"{tag}: the results differ in the number of people the world holds")
    if people_arg > 0 and people != people_arg:
        problems.append(f"{tag}: {people_arg} people were asked for and the world holds {people}")
    pairs, repeats = {e.get("n_pairs") for e in entries}, {e.get("repeats") for e in entries}
    if len(pairs) != 1 or len(repeats) != 1 or None in pairs | repeats:
        problems.append(f"{tag}: the study must give one `n_pairs` and one `repeats` for this world and size")
    separate = any(e.get("separate_processes") for e in entries)
    commits = {s.get("commit") for s in group}
    if None in commits or len(commits) != 1:
        problems.append(f"{tag}: the slices are not all from one known commit: {sorted(str(c) for c in commits)}")
    if any(s.get("tree_clean") is not True for s in group):
        problems.append(f"{tag}: a slice was made on a tree that is not known to be clean")
    for key in ("entries", "states", "who", "actions", "unoffered", "labels", "nothing_hidden"):
        if len({json.dumps(s.get(key), sort_keys=True) for s in group}) > 1:
            problems.append(f"{tag}: the slices differ in `{key}`")
    if len({json.dumps(order_of(s), sort_keys=True) for s in group}) > 1:
        problems.append(f"{tag}: the slices differ in how their pairs were ordered or in the collector switch (`order`)")
    orders = [s["order"] for s in group if isinstance(s.get("order"), dict)]
    if len({json.dumps(o.get("base_seeds")) for o in orders}) > 1:
        problems.append(f"{tag}: the slices differ in the base seeds of their repeats: {[o.get('base_seeds') for o in orders]}")
    if len({".".join(str(v).split(".")[:2]) for o in orders for v in o.get("pythons") or [None]}) > 1:
        problems.append(f"{tag}: the slices ran on Python versions of more than one major.minor: {[o.get('pythons') for o in orders]}")
    out: dict = {"world": world, "people": people, "people_arg": people_arg, "entries": group[0].get("entries"), "commit": group[0].get("commit"),
                 "tree_clean": group[0].get("tree_clean"), "slices": len(group)}
    if orders:  # what every order of the merged cases can be rebuilt from: the base seed of each repeat, and the seed, counts and digest of each run
        out["order"] = {**order_of(group[0]), "base_seeds": orders[0].get("base_seeds"), "pythons": orders[0].get("pythons"), "runs": {k: r for o in orders for k, r in (o.get("runs") or {}).items()}}
    if group[0].get("control"):
        out["control"] = group[0]["control"]
    for key in ("states", "who", "actions", "unoffered", "labels", "nothing_hidden"):  # what the world timed: the people, the states, the person who may not open, the actions asked for
        if key in group[0]:
            out[key] = group[0][key]
    seen: dict[str, int] = {}
    for n, s in enumerate(group):
        for k, v in cases_of(s).items():
            if k in seen:
                problems.append(f"{tag}: case {k} is in slice {seen[k]} and in slice {n}")
                continue
            seen[k] = n
            check_case(tag, k, v, pairs, repeats, separate, problems)
            out[k] = v
    want = expected_for(world, entries)
    extra, missing = sorted(set(seen) - want), sorted(want - set(seen))
    if extra:
        problems.append(f"{tag}: cases that are not the study's: {extra[:4]}")
    if missing:
        if allow_partial:
            out["partial"], out["missing"] = True, missing
        else:
            problems.append(f"{tag}: {len(missing)} of the study's {len(want)} cases are missing, e.g. {missing[:3]}")
    return out


def _betacf(a: float, b: float, x: float) -> float:
    """The continued fraction of the regularized incomplete beta function (Lentz's method)."""
    tiny, qab, qap, qam = 1e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def incomplete_beta(a: float, b: float, x: float) -> float:
    """I_x(a, b), the regularized incomplete beta function."""
    import math

    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    return front * _betacf(a, b, x) / a if x < (a + 1.0) / (a + b + 2.0) else 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_upper(t: float, df: int) -> float:
    """P(T > t) for Student's t with `df` degrees of freedom."""
    half = 0.5 * incomplete_beta(df / 2.0, 0.5, df / (df + t * t))
    return half if t > 0 else 1.0 - half


def _mean_se(gaps: list[float]) -> tuple[float, float]:
    n = len(gaps)
    return statistics.mean(gaps), statistics.stdev(gaps) / n ** 0.5


def p_difference(gaps: list[float]) -> float:
    """Two-sided one-sample t-test of the process gaps against 0 (n - 1 degrees of freedom); gaps that are all equal give 0 or 1."""
    m, se = _mean_se(gaps)
    if se == 0:
        return 0.0 if m != 0 else 1.0
    return min(1.0, 2.0 * t_upper(abs(m / se), len(gaps) - 1))


def p_equivalence(gaps: list[float], delta: float = DELTA_MS) -> float:
    """TOST: the larger p of the one-sided t-tests that the mean gap is above -delta and below +delta."""
    m, se = _mean_se(gaps)
    if se == 0:
        return 0.0 if abs(m) < delta else 1.0
    df = len(gaps) - 1
    return max(t_upper((m + delta) / se, df), 1.0 - t_upper((m - delta) / se, df))


def holm(pvalues: dict, alpha: float = ALPHA) -> set:
    """The keys whose null Holm's step-down procedure rejects at family-wise rate `alpha`."""
    order = sorted(pvalues, key=lambda k: (pvalues[k], str(k)))
    m, out = len(order), set()
    for i, k in enumerate(order):
        if pvalues[k] > alpha / (m - i):
            break
        out.add(k)
    return out


def binomial_upper_limit(n: int, rate: float = 0.05, level: float = 0.99) -> int:
    """The smallest count k with P(X > k) <= 1 - level for X ~ Binomial(n, rate)."""
    import math

    tail = 1.0
    for k in range(n + 1):
        tail -= math.comb(n, k) * rate ** k * (1 - rate) ** (n - k)
        if tail <= 1 - level + 1e-15:
            return k
    return n


def reading(v: dict, control_max: float, pooled_max: float | None = None) -> dict:
    """The rule for one case: its process gaps, its interval and the largest control gap (`pooled_max`: the largest over all the controls of the study, beside it)."""
    g = v["gaps_ms"]
    lo, hi = v["gap_ci95_ms"]
    same = all(x > 0 for x in g) or all(x < 0 for x in g)
    excludes = same and ((lo > 0 and g[0] > 0) or (hi < 0 and g[0] < 0))
    smallest = min(abs(x) for x in g)
    yes = same and excludes and smallest > control_max
    out = {"process_gaps_one_sign": same, "interval_excludes_zero_on_that_side": excludes, "smallest_process_gap_ms": smallest, "control_max_abs_gap_ms": control_max,
           "conditions_met": yes, "p_difference": p_difference(g), "p_equivalence": p_equivalence(g)}
    if pooled_max is not None:
        out["conditions_met_pooled"] = same and excludes and smallest > pooled_max
    return out


def family_rule(merged: dict) -> dict:
    """The fourth condition, over the whole study as one family: Holm at `ALPHA` over the t-test p-values of every gap case
    (difference) and, apart, over their TOST p-values (equivalence within ±`DELTA_MS`); a calibration check on the controls first. Sets each case's `verdict`
    (and `verdict_pooled`, under the pooled bar) and returns what the family was."""
    cases = {(key, k): rd for key, r in merged.items() if not r.get("control") for k, rd in r.get("rule", {}).items()}
    control_p = [p_difference(v["gaps_ms"]) for r in merged.values() if r.get("control") for k, v in cases_of(r).items() if k.split("/")[1] != "engine"]
    significant = sum(p < 0.05 for p in control_p)
    limit = binomial_upper_limit(len(control_p))
    calibrated = significant <= limit
    diff = holm({c: rd["p_difference"] for c, rd in cases.items()}) if calibrated else set()
    equiv = holm({c: rd["p_equivalence"] for c, rd in cases.items()}) if calibrated else set()
    for c, rd in cases.items():
        rd["holm_difference"], rd["holm_equivalence"] = c in diff, c in equiv
        for suffix, met in (("", rd["conditions_met"]), ("_pooled", rd.get("conditions_met_pooled"))):
            if met is None:
                continue
            rd["verdict" + suffix] = VERDICT_YES if met and c in diff else VERDICT_EQ if c in equiv else VERDICT_NO
    return {"family_cases": len(cases), "alpha": ALPHA, "delta_ms": DELTA_MS, "holm_differences": len(diff), "holm_equivalences": len(equiv),
            "calibration": {"control_cases": len(control_p), "control_p_below_0_05": significant, "binomial_99_upper_limit": limit, "calibrated": calibrated}}


def apply_rule(merged: dict, controls_missing: list | None = None) -> None:
    """Adds, to each group of the study (a world at a number of people), the largest control gap OF THAT WORLD AT THAT SIZE (the bar of the rule), how many control cases it is the largest of,
    the largest over all the controls of the study beside it (`..._pooled`: a noisy world's controls must not set the bar of a quiet one), the reading of every case and, where there are several
    histories, whether the gap may be said to grow with them. Raises when a group has no control case of its own: the rule has nothing to compare with. `controls_missing`: the listed controls
    that have no result (a partial merge); they are named in every output."""
    controls = {k: r for k, r in merged.items() if r.get("control")}
    pooled = [abs(v["gap_ms"]) for r in controls.values() for v in cases_of(r).values()]
    if not pooled:
        raise ValueError("the rule has no control case to compare with: pass the controls of the study, or ask for a merge without the rule")
    for key, r in merged.items():
        if r.get("control"):
            continue
        mine = [c for k, c in controls.items() if k[:2] == key[:2]]
        values = [abs(v["gap_ms"]) for c in mine for v in cases_of(c).values()]
        if not values:
            raise ValueError(f"the rule has no control case of {key[0]} at {key[1]} people asked for to compare with: its own controls set its bar")
        control_max = max(values)
        r["control_max_abs_gap_ms"] = control_max
        r["control_cases_used"] = len(values)
        r["controls_used"] = sorted(c["control"] for c in mine)
        r["control_max_abs_gap_ms_pooled"] = max(pooled)
        r["control_cases_used_pooled"] = len(pooled)
        if controls_missing:
            r["controls_missing"] = sorted(controls_missing)
            r["partial"] = True
        r["rule"] = {k: reading(v, control_max, max(pooled)) for k, v in cases_of(r).items() if k.split("/")[1] != "engine"}
    family = family_rule(merged)
    for key, r in merged.items():
        if r.get("control"):
            continue
        r["family"] = family
        growth = {}
        by_route: dict[str, list[tuple[int, str]]] = {}
        for k in r["rule"]:
            route, level, label = k.split("/")
            if label.startswith("h") and label[1:].isdigit():
                by_route.setdefault(f"{route}/{level}", []).append((int(label[1:]), k))
        for rl, items in by_route.items():
            items.sort()
            if len(items) > 1:
                gaps = [r[k]["gap_ms"] for _, k in items]
                sizes = [abs(g) for g in gaps]
                growth[rl] = (all(r["rule"][k]["verdict"] == VERDICT_YES for _, k in items) and (all(g > 0 for g in gaps) or all(g < 0 for g in gaps))
                              and all(a < b for a, b in zip(sizes, sizes[1:])))
        if growth:
            r["history_growth"] = growth


def merge(slices: list[dict], study: list[dict] | None = None, allow_partial: bool = False, controls: list[dict] | None = None, rule: bool = True) -> tuple[dict[tuple, dict], list[str]]:
    """The merged results by (world, people asked for) and, for a control, (world, people asked for, control), and the problems (empty when all is well). `study`: the slices that
    were to be run (`load_study`); `controls`: the controls (`load_controls`; none when a study is given and no controls). The rule is applied to the merged results (`rule=True`) and
    needs control cases: without any, this raises (`rule=False` merges and checks without reading the gaps)."""
    if study is None:
        study, controls = load_study(), load_controls() if controls is None else controls
    controls = controls or []
    problems: list[str] = []
    groups: dict[tuple, list[dict]] = {}
    for i, s in enumerate(slices):
        if not known_world(s.get("world")):
            problems.append(f"slice {i}: the world {s.get('world')!r} is not one of {sorted(ROUTES)} or {STATES}<workflow>")
            continue
        if "people_arg" not in s:
            problems.append(f"slice {i}: the result does not say how many people were asked for (`people_arg`)")
            continue
        key = (s["world"], s["people_arg"], s["control"]) if "control" in s else (s["world"], s["people_arg"])
        groups.setdefault(key, []).append(s)
    listed: dict[tuple, list[dict]] = {}
    for e in study:
        listed.setdefault((e["world"], e["people_arg"]), []).append(e)
    for e in controls:
        listed.setdefault((e["world"], e["people_arg"], e["control"]), []).append(dict(e, level=None))
    for key in sorted(set(listed) - set(groups), key=str):
        if not allow_partial:
            problems.append(f"{key[0]}, {key[1]} people asked for{', control ' + key[2] if len(key) == 3 else ''}: the study lists it and there is no result")
    merged: dict[tuple, dict] = {}
    for key, group in sorted(groups.items(), key=str):
        world, people_arg = key[0], key[1]
        tag = f"{world}, {group[0].get('people')} people" + (f", control {key[2]}" if len(key) == 3 else "")
        if key not in listed:
            problems.append(f"{tag}: the study does not list {world} with {people_arg} people asked for" + (f" and the control {key[2]}" if len(key) == 3 else ""))
            continue
        entries = [dict(e, control=key[2]) if len(key) == 3 else e for e in listed[key]]
        merged[key] = merge_group(tag, group, entries, world, people_arg, allow_partial, problems)
    if len({r.get("commit") for r in merged.values()}) > 1:
        problems.append(f"the slices and the controls are not all from one commit: {sorted(str(r.get('commit')) for r in merged.values())}")
    if len({json.dumps(order_of(r), sort_keys=True) for r in merged.values()}) > 1:
        problems.append("the slices and the controls were not all timed with one order of the pairs and one collector switch (`order`)")
    if problems:
        return {}, problems  # a result with a problem is never handed on: a caller that fills a table from it must not find cases that look complete
    if rule:
        apply_rule(merged, [f"{key[0]}@{key[1]}:{key[2]}" for key in listed if len(key) == 3 and key not in merged])
    return merged, problems


def main(argv: list[str]) -> int:
    args = list(argv)
    allow = "--allow-partial" in args
    args = [a for a in args if a != "--allow-partial"]
    no_rule = "--no-rule" in args
    args = [a for a in args if a != "--no-rule"]
    study = controls = None
    if "--study" in args:
        j = args.index("--study")
        study, controls = load_study(args[j + 1]), load_controls(args[j + 1])
        del args[j : j + 2]
    if "--out" not in args:
        raise SystemExit("give --out DIR")
    i = args.index("--out")
    out_dir = Path(args[i + 1])
    del args[i : i + 2]
    try:
        merged, problems = merge([json.loads(Path(f).read_text()) for f in args], study, allow, controls, rule=not no_rule)
    except ValueError as e:
        print("PROBLEM:", e)
        return 1
    for p in problems:
        print("PROBLEM:", p)
    if allow and not problems:  # with a problem nothing is handed on, and a slice that was refused is not one that had no result
        have = {k for k in merged}
        for e in study if study is not None else load_study():
            if (e["world"], e["people_arg"]) not in have:
                print(f"NOTE: {e['world']}, {e['people_arg']} people asked for, {e['level']}: no result; left out because of --allow-partial")
        for e in controls if controls is not None else load_controls():
            if (e["world"], e["people_arg"], e["control"]) not in have:
                print(f"NOTE: {e['world']}, {e['people_arg']} people asked for, control {e['control']}: no result; left out because of --allow-partial")
    if not problems:
        out_dir.mkdir(parents=True, exist_ok=True)
        for key, result in merged.items():
            name = f"timing_{key[0].replace(':', '-')}_{key[1]}{'_ctl_' + key[2] if len(key) == 3 else ''}{'_partial' if result.get('partial') else ''}.json"
            (out_dir / name).write_text(json.dumps(result, indent=1))
            print(f"{name}: {result['slices']} slices, {len(cases_of(result))} cases{', PARTIAL: ' + str(len(result['missing'])) + ' missing' if result.get('partial') else ''}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
