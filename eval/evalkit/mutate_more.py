"""Added workflow-file mutants, reported beside the published sample (`evalkit.mutate`, `evalkit.w1.mutate_published`), which they leave as it is.

Two sets. Both are run through the analysis of the published sample (`evalkit.w1.mutate_published.analyse`: the request grid over every person of the cast with the
oracle on the original file, the survivors of the suite run on the further walk sets with `--new-walks`), on every mutant of the set (no sample):

S1  every mutant the twelve operators of `evalkit.mutate` make at a site on an element of the workflow file that is new or changed against the file the published sample was drawn on
    (`eval/results/published_sample/workflows/<workflow>.yml`). The operators are not changed; their sites are filtered (`s1_sites`). A mutant the published
    sample already holds on the current file (the same operator and description, `carried_over`) is listed and not run again.
S2E the mutants of S2 marked equivalent by definition, run as any other mutant to check that mark (`--set S2E`).
S2  the operators of this module (`OPERATORS`), for parts of the language the twelve do not change, at every site of the current file; one edit per
    operator per site (`s2_sites`).

A mutant the engine will not load is invalid: reported, and left out of the run, as in `evalkit.mutate`. A mutant that behaves as the original by the
definition of the language is equivalent: reported with the reason, and left out of the run (removing a `min` equal to the default of 1; changing `pass`
between any, all and majority where only one person can give the part; giving a rule the guidance its state already gives).

Elements. An element is one part of a workflow file (`elements`): `initial`, `default_access`, each attribute, `create.by`, each `create.assign` entry,
`create.set`, each state's `guidance`, each access rule (`<state>.access[i]`) and each action (`<state>.on.<action>`). An element is
new or changed when the file the published sample was drawn on has no element of that name or a different value under it (`changed`). A mutant touches the element its edit is in
(`touched`). Core elements are the access rules, the actions and `default_access` (the parts the twelve operators of `evalkit.mutate` edit); the others
(state guidance, attributes, create, initial) are the rest of all elements.

    python -m evalkit.mutate_more run <workflow> --set S1|S2|S2E [--seed N] [--limit K] [--new-walks [--workers N]] [--json file] [--md file]
    python -m evalkit.mutate_more list <workflow> --set S1|S2
    python -m evalkit.mutate_more survivors-run --walks DIR --survivors TSV --shard I/N [--workers W] --out FILE     (the survivors on every walk set, `evalkit.coverage.survivors`)
    python -m evalkit.mutate_more survivors-merge --walks DIR --survivors TSV --out FILE --after TSV SHARD.json ...
    python -m evalkit.mutate_more check-published --published-runs DIR     (exit 1 unless the published sample made here is that of the published run)
    python -m evalkit.mutate_more report --runs DIR --published-runs DIR --out DIR
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from . import mutate as M

SUBMITTED = Path(__file__).resolve().parents[1] / "results" / "published_sample" / "workflows"
WORKFLOWS = ("card1_policy_analysis_simple", "card2_policy_analysis_individual", "card5_policy_analysis_sensitive", "card7_official_document",
             "knowledge_asset", "policy_analysis_other_unit_single", "policy_analysis_team_single", "regulation_single")

# The operators of S2 and the error each one stands for.
OPERATORS = {
    "action_guard_drop": "an action's `when` or `unless` left out: the action is offered for documents it must not apply to",
    "action_guard_invert": "`when` written for `unless` (or the reverse): the action applies exactly where it must not",
    "pass_change": "the wrong `pass` of an approval or signature: all for majority, majority for all, all for any (also when `pass` is left out), n+1 for n",
    "choices_drop": "an approval's `choices` left out: it can be given before the choice it depends on is made",
    "choose_drop_value": "an option missing from `choose` (the last one listed): that choice cannot be made",
    "assign_odd_drop": "`odd: true` left out of an assign entry: an even number of people can be named",
    "assign_except_drop": "`except` left out of an assign entry: people who must not be named can be",
    "assign_max_drop": "`max` left out of an assign entry: more people than allowed can be named",
    "assign_from_widen": "an assign entry's `from` written as `anyone` (or `unit` where it is `anyone`): the wrong pool of people can be named",
    "create_min_drop": "`min` left out of a create assign entry: the default (1) applies instead",
    "create_by": "the wrong `create.by`: `anyone` (or leadership where it is `anyone`): the wrong people can create the document",
    "create_assign_drop": "a create assign entry left out: the role is never filled",
    "create_set_drop": "an attribute left out of `create.set`: the creator cannot give it",
    "attr_values_drop": "an allowed value missing from an attribute's `values` (the first one listed)",
    "all_drop_conjunct": "one condition left out of an `all: [...]`: the term covers people who meet only the others",
    "guidance_state_drop": "a state's `guidance` left out",
    "guidance_state_copy": "a state's `guidance` copied from another state (the nearest one before it with other text, else after it)",
    "guidance_rule_drop": "an access rule's `guidance` left out: the state's guidance is given instead",
    "event_swap": "the wrong outside event named (the next other event of the file): the action fires on that event",
    "event_drop": "`event` left out of an action: no event fires it and, with no `by`, nobody can take it",
    "event_wrong_target": "an action fired by an event leads to the wrong state (the next state of the file after its target)",
    "initial_change": "the wrong `initial` state (the next state of the file)",
    "same_swap": "the wrong pair in a `same` (the next other pair of the file, e.g. position/recipient_post for unit/recipient_unit; where the file has one pair, unit/unit for group/group): people are matched on the wrong attribute",
    "same_drop": "a `same` term left out of a list of terms (outside an `all`)",
    "by_value_swap": "the wrong value in a term of an action's or the creation's `by`: another declared role for `assigned`, another position, another group",
    "action_guard_value": "the wrong value in an action's `when` or `unless`: the next allowed value of the attribute or choice, or, where any value is allowed, the value with a capital first letter (a spelling no document can hold)",
    "requires_type_swap": "the wrong requirement type: signature for approval, approval for signature",
    "guidance_rule_copy": "an access rule given the guidance of the nearest other rule with other text (a rule copied with its guidance)",
    "attr_values_copy": "an attribute that takes any value given the `values` of the nearest attribute that has them (a declaration copied from the line next to it)",
}


# Operators with no site in the final workflow files, and why.
NO_SITE = {"same_drop": "in the final files every `same` is one of the conditions of an `all`; none is a term of a list of terms or a whole `who`, so there is "
                         "nothing to leave out on its own; leaving a `same` out of its `all` is `all_drop_conjunct`"}
KNOWN_EQUIVALENT = "equivalent by definition"  # the start of the reason of a mutant marked equivalent by the definition of the language
SAME_AS = "same behaviour as"  # a mutant that behaves as another mutant of the set: listed, not run, not counted as separate evidence
FALLBACK_PAIRS = [{"unit": "unit"}, {"group": "group"}]  # the pair a `same` is swapped to where the file has a single pair


# ---------------------------------------------------------------- elements


def elements(raw: dict) -> dict[str, object]:
    """Every element of a workflow file, by name, with its value."""
    out: dict[str, object] = {}
    for k in ("initial", "default_access"):
        if k in raw:
            out[k] = raw[k]
    for a, v in (raw.get("attributes") or {}).items():
        out[f"attributes.{a}"] = v
    create = raw.get("create") or {}
    if "by" in create:
        out["create.by"] = create["by"]
    for n, v in (create.get("assign") or {}).items():
        out[f"create.assign.{n}"] = v
    if "set" in create:
        out["create.set"] = create["set"]
    for s, st in (raw.get("states") or {}).items():
        st = st or {}
        if "guidance" in st:
            out[f"{s}.guidance"] = st["guidance"]
        for i, rule in enumerate(st.get("access") or []):
            out[f"{s}.access[{i}]"] = rule
        for a, t in (st.get("on") or {}).items():
            out[f"{s}.on.{a}"] = t
    return out


def is_core(name: str) -> bool:
    return name == "default_access" or ".access[" in name or ".on." in name


def changed(raw: dict, submitted: dict) -> set[str]:
    """The elements of `raw` that are new or changed against `submitted`."""
    old = elements(submitted)
    return {n for n, v in elements(raw).items() if n not in old or old[n] != v}


def touched(raw: dict, op: str, desc: str) -> set[str]:
    """The elements a mutant of `raw` edits, from its operator and description (the twelve operators of `evalkit.mutate`; S2 mutants carry theirs)."""
    if op == "default_flip":
        return {"default_access"}
    m = re.match(r"^([^.:]+)\.access: swap (\d+) and (\d+)$", desc)
    if m:
        return {f"{m.group(1)}.access[{m.group(2)}]", f"{m.group(1)}.access[{m.group(3)}]"}
    m = re.match(r"^([^.:]+\.access\[\d+\]): ", desc) or re.match(r"^([^.:]+\.on\.[^.:]+): ", desc)
    if m:
        return {m.group(1)}
    m = re.match(r"^([^.:]+): (remove|add) upload$", desc)
    if m:
        return {f"{m.group(1)}.on.upload"}
    raise ValueError(f"no element for {op}: {desc}")


# ---------------------------------------------------------------- S1


def s1_sites(raw: dict, submitted: dict):
    """The sites of the twelve operators (`evalkit.mutate.sites`, unchanged) on elements new or changed since `submitted`. Adding an upload where there is
    none edits no existing element: it is in S1 when its state is new."""
    new = changed(raw, submitted)
    old_states = set((submitted.get("states") or {}))
    for op, desc, fn in M.sites(raw):
        t = touched(raw, op, desc)
        if t & new or (op == "upload" and desc.endswith(": add upload") and desc.split(":")[0] not in old_states):
            yield op, desc, fn, t


# ---------------------------------------------------------------- S2


def _get(root, path):
    for p in path:
        root = root[p]
    return root


def _who_places(raw: dict):
    """(element, path to a who value): access rules' who, actions' by, assign entries' from and except, create.by."""
    for s, st in (raw.get("states") or {}).items():
        st = st or {}
        for i, rule in enumerate(st.get("access") or []):
            if "who" in rule:
                yield f"{s}.access[{i}]", f"{s}.access[{i}].who", ("states", s, "access", i, "who")
        for a, t in (st.get("on") or {}).items():
            if not isinstance(t, dict):
                continue
            if "by" in t:
                yield f"{s}.on.{a}", f"{s}.on.{a}.by", ("states", s, "on", a, "by")
            for n, e in (t.get("assign") or {}).items():
                for k in ("from", "except"):
                    if isinstance(e, dict) and k in e:
                        yield f"{s}.on.{a}", f"{s}.on.{a}.assign.{n}.{k}", ("states", s, "on", a, "assign", n, k)
    create = raw.get("create") or {}
    if "by" in create:
        yield "create.by", "create.by", ("create", "by")
    for n, e in (create.get("assign") or {}).items():
        for k in ("from", "except"):
            if isinstance(e, dict) and k in e:
                yield f"create.assign.{n}", f"create.assign.{n}.{k}", ("create", "assign", n, k)


def _all_nodes(v, path=()):
    """(path, list) of every `all: [...]` inside a who value."""
    if isinstance(v, list):
        for i, t in enumerate(v):
            yield from _all_nodes(t, path + (i,))
    elif isinstance(v, dict) and list(v) == ["all"] and isinstance(v["all"], list):
        yield path + ("all",), v["all"]
        yield from _all_nodes(v["all"], path + ("all",))


def _assign_entries(raw: dict):
    """(element, label, path) of every assign entry: of actions and of create."""
    for s, st in (raw.get("states") or {}).items():
        for a, t in ((st or {}).get("on") or {}).items():
            if isinstance(t, dict):
                for n, e in (t.get("assign") or {}).items():
                    if isinstance(e, dict):
                        yield f"{s}.on.{a}", f"{s}.on.{a}.assign.{n}", ("states", s, "on", a, "assign", n)
    for n, e in ((raw.get("create") or {}).get("assign") or {}).items():
        if isinstance(e, dict):
            yield f"create.assign.{n}", f"create.assign.{n}", ("create", "assign", n)


def _pop(path, key):
    return lambda r: _get(r, path).pop(key)


def _set(path, key, value):
    return lambda r: _get(r, path).__setitem__(key, copy.deepcopy(value))


PASS_TO = {"all": "majority", "majority": "all", "any": "all"}
MIN_DEFAULT = 1  # the language: `min` is at least this many when left out


def _term_nodes(v, path=(), in_all=False):
    """(path, term, inside an all) of every term of a who value, descending into `all`."""
    if isinstance(v, list):
        for i, t in enumerate(v):
            yield from _term_nodes(t, path + (i,), in_all)
    else:
        yield path, v, in_all
        if isinstance(v, dict) and list(v) == ["all"] and isinstance(v["all"], list):
            yield from _term_nodes(v["all"], path + ("all",), True)


def _at(q) -> str:
    return "".join(f"[{x}]" if isinstance(x, int) else f".{x}" for x in q)


def _put(path, value):
    def f(r):
        _get(r, path[:-1])[path[-1]] = copy.deepcopy(value)
    return f


def _max_of(raw: dict) -> dict[str, int]:
    """The `max` of every assign entry, by name (of the creation and of actions)."""
    out = {}
    for _, label, p in _assign_entries(raw):
        e = _get(raw, p)
        if isinstance(e.get("max"), int):
            out[label.rsplit(".", 1)[-1]] = e["max"]
    return out


def single_person(raw: dict, by) -> bool:
    """Whether at most one person can be covered by an action's `by`: the author, or one assigned name whose entries all have `max: 1`."""
    terms = by if isinstance(by, list) else [by]
    if len(terms) != 1:
        return False
    t = terms[0]
    if t == "author":
        return True
    return isinstance(t, dict) and list(t) == ["assigned"] and _max_of(raw).get(t["assigned"]) == 1


def known_equivalent(raw: dict, op: str, desc: str) -> str | None:
    """The reason a mutant of the twelve operators behaves as the original by the definition of the language, or None: removing `min` where it is the default."""
    m = re.match(r"^([^.:]+)\.on\.([^.:]+): remove assign\.([^.:]+)\.min$", desc)
    if op == "transition_guard" and m:
        e = raw["states"][m.group(1)]["on"][m.group(2)]["assign"][m.group(3)]
        if e.get("min") == MIN_DEFAULT:
            return f"equivalent by definition: min defaults to {MIN_DEFAULT}"
    return None


def s2_sites(raw: dict):
    """Yields (operator, description, mutate, touched elements, reason) for every site of the operators of S2 in `raw`; mutate(copy_of_raw) edits it in place.
    The reason is None, or why the mutant behaves as the original by the definition of the language (it is then not run)."""
    for item in _s2_sites(raw):
        yield item if len(item) == 5 else (*item, None)


def _s2_sites(raw: dict):
    states = raw.get("states") or {}
    names = list(states)
    j = lambda x: json.dumps(x, ensure_ascii=False)
    attrs = raw.get("attributes") or {}
    choices = defaultdict(list)
    for st in states.values():
        for t in ((st or {}).get("on") or {}).values():
            for n, opts in ((t.get("choose") or {}) if isinstance(t, dict) else {}).items():
                choices[n] += [o for o in (opts or []) if o not in choices[n]]
    declared = list(dict.fromkeys(label.rsplit(".", 1)[-1] for _, label, _ in _assign_entries(raw)))
    used = defaultdict(list)  # the values of position and group terms of the file (not the attribute names inside a `same`)
    for _, _, p in _who_places(raw):
        for _, t, _ in _term_nodes(_get(raw, p)):
            if isinstance(t, dict) and len(t) == 1 and list(t)[0] in ("position", "group") and isinstance(t[list(t)[0]], str) and t[list(t)[0]] not in used[list(t)[0]]:
                used[list(t)[0]].append(t[list(t)[0]])
    # actions
    events = []
    for st in states.values():
        for t in ((st or {}).get("on") or {}).values():
            if isinstance(t, dict) and "event" in t and t["event"] not in events:
                events.append(t["event"])
    for s, st in states.items():
        st = st or {}
        for a, t in (st.get("on") or {}).items():
            if not isinstance(t, dict):
                continue
            el, p = f"{s}.on.{a}", ("states", s, "on", a)
            for k, other in (("when", "unless"), ("unless", "when")):
                if k in t:
                    yield "action_guard_drop", f"{el}: remove {k} {j(t[k])}", _pop(p, k), {el}
                    if other not in t:
                        yield "action_guard_invert", f"{el}: {k} {j(t[k])} -> {other}", (lambda r, p=p, k=k, o=other: _get(r, p).__setitem__(o, _get(r, p).pop(k))), {el}
                    for name, v in (t[k] or {}).items() if isinstance(t[k], dict) else []:
                        if not isinstance(v, str):
                            continue
                        pool = list(((attrs.get(name) or {}).get("values") or []) if isinstance(attrs.get(name), dict) else []) or choices.get(name, [])
                        if len(pool) >= 2 and v in pool:
                            new = pool[(pool.index(v) + 1) % len(pool)]
                        else:
                            new = v[:1].upper() + v[1:]
                        held = len(pool) >= 2 and v in pool  # the new value is one a document can hold
                        why = None if held or k == "when" else f"{SAME_AS} action_guard_drop: no document holds {new!r}, so the unless never applies, as with no unless"
                        if new != v:
                            yield "action_guard_value", f"{el}: {k}.{name} {j(v)} -> {j(new)}", _set(p + (k,), name, new), {el}, why
            req = t.get("requires")
            if isinstance(req, dict) and req.get("type") in ("approval", "signature"):
                old = req.get("pass", "any")
                new = old + 1 if isinstance(old, int) and not isinstance(old, bool) else PASS_TO.get(old)
                if new is not None:
                    label = j(old) if "pass" in req else f"(absent, {old})"
                    why = "equivalent by definition: single person (max 1)" if (not isinstance(new, int) and single_person(raw, t.get("by"))) else None
                    yield "pass_change", f"{el}: requires.pass {label} -> {j(new)}", _set(p + ("requires",), "pass", new), {el}, why
                other_type = "signature" if req["type"] == "approval" else "approval"
                yield "requires_type_swap", f"{el}: requires.type {req['type']} -> {other_type}", _set(p + ("requires",), "type", other_type), {el}
                if "choices" in req:
                    yield "choices_drop", f"{el}: remove requires.choices {j(req['choices'])}", _pop(p + ("requires",), "choices"), {el}
            for n, opts in (t.get("choose") or {}).items():
                if isinstance(opts, list) and len(opts) >= 2:
                    yield "choose_drop_value", f"{el}: choose.{n} remove {j(opts[-1])}", (lambda r, p=p, n=n: _get(r, p + ("choose", n)).pop()), {el}
            if "event" in t:
                others = [e for e in events if e != t["event"]]
                if others:
                    nxt = others[(events.index(t["event"])) % len(others)]
                    yield "event_swap", f"{el}: event {t['event']} -> {nxt}", _set(p, "event", nxt), {el}
                yield "event_drop", f"{el}: remove event {t['event']}", _pop(p, "event"), {el}
                if "to" in t and t["to"] in names and len(names) > 1:
                    k = names.index(t["to"])
                    nxt = next(names[(k + d) % len(names)] for d in range(1, len(names)) if names[(k + d) % len(names)] != t["to"])
                    yield "event_wrong_target", f"{el}: to {t['to']} -> {nxt}", _set(p, "to", nxt), {el}
    # assign entries (actions and create)
    for el, label, p in _assign_entries(raw):
        e = _get(raw, p)
        if e.get("odd") is True:
            yield "assign_odd_drop", f"{label}: remove odd", _pop(p, "odd"), {el}
        if "except" in e:
            yield "assign_except_drop", f"{label}: remove except {j(e['except'])}", _pop(p, "except"), {el}
        if "max" in e:
            yield "assign_max_drop", f"{label}: remove max {j(e['max'])}", _pop(p, "max"), {el}
        if "from" in e:
            new = "unit" if e["from"] == "anyone" else "anyone"
            yield "assign_from_widen", f"{label}: from {j(e['from'])} -> {j(new)}", _set(p, "from", new), {el}
        if el.startswith("create.") and "min" in e:
            why = f"equivalent by definition: min defaults to {MIN_DEFAULT}" if e["min"] == MIN_DEFAULT else None
            yield "create_min_drop", f"{label}: remove min {j(e['min'])}", _pop(p, "min"), {el}, why
    # create
    create = raw.get("create") or {}
    if "by" in create:
        new = {"position": "leadership"} if create["by"] == "anyone" else "anyone"
        yield "create_by", f"create.by {j(create['by'])} -> {j(new)}", _set(("create",), "by", new), {"create.by"}
    for n in (create.get("assign") or {}):
        yield "create_assign_drop", f"create.assign: remove {n}", _pop(("create", "assign"), n), {f"create.assign.{n}"}
    for i, a in enumerate(create.get("set") or []):
        yield "create_set_drop", f"create.set: remove {a}", (lambda r, i=i: _get(r, ("create", "set")).pop(i)), {"create.set"}
    # attributes
    for a, spec in (raw.get("attributes") or {}).items():
        vals = (spec or {}).get("values") if isinstance(spec, dict) else None
        if isinstance(vals, list) and len(vals) >= 2:
            yield "attr_values_drop", f"attributes.{a}: values remove {j(vals[0])}", (lambda r, a=a: r["attributes"][a]["values"].pop(0)), {f"attributes.{a}"}
    with_values = [a for a, spec in attrs.items() if isinstance(spec, dict) and isinstance(spec.get("values"), list)]
    anames = list(attrs)
    for n, (a, spec) in enumerate(attrs.items()):
        if not (isinstance(spec, dict) and "values" in spec) and with_values:
            src = min(with_values, key=lambda b: (abs(anames.index(b) - n), anames.index(b)))
            yield "attr_values_copy", f"attributes.{a}: values -> those of {src}", (lambda r, a=a, src=src: r["attributes"].__setitem__(a, {**(r["attributes"][a] or {}), "values": list(r["attributes"][src]["values"])})), {f"attributes.{a}"}
    # one conjunct of an all
    for el, label, p in _who_places(raw):
        for q, terms in _all_nodes(_get(raw, p)):
            if len(terms) >= 2:
                for k, term in enumerate(terms):
                    yield "all_drop_conjunct", f"{label}{_at(q)}: remove {j(term)}", (lambda r, p=p, q=q, k=k: _get(r, p + q).pop(k)), {el}
    # same: the wrong pair; a same left out of a list of terms
    places = list(_who_places(raw))
    pairs = []
    for _, _, p in places:
        for q, t, _ in _term_nodes(_get(raw, p)):
            if isinstance(t, dict) and list(t) == ["same"] and isinstance(t["same"], dict) and t["same"] not in pairs:
                pairs.append(t["same"])
    for el, label, p in places:
        v = _get(raw, p)
        for q, t, in_all in _term_nodes(v):
            if not (isinstance(t, dict) and list(t) == ["same"] and isinstance(t["same"], dict)):
                continue
            others = [x for x in pairs if x != t["same"]] or [x for x in FALLBACK_PAIRS if x != t["same"]]
            if others:
                new = others[pairs.index(t["same"]) % len(others)] if len(pairs) > 1 else others[0]
                parent = _get(v, q[:-1]) if q else None
                why = (f"{SAME_AS} all_drop_conjunct: the all then holds {j({'same': new})} twice"
                       if in_all and isinstance(parent, list) and {"same": new} in parent else None)
                yield "same_swap", f"{label}{_at(q)}: same {j(t['same'])} -> {j(new)}", _put(p + q + ("same",), new), {el}, why
            if not in_all and q and isinstance(_get(v, q[:-1]), list) and len(_get(v, q[:-1])) >= 2:
                yield "same_drop", f"{label}{_at(q)}: remove {j(t)}", (lambda r, p=p, q=q: _get(r, p + q[:-1]).pop(q[-1])), {el}
    # the wrong value in a term of a by
    pools = {"assigned": declared, "position": sorted(used["position"]), "group": sorted(used["group"])}
    for el, label, p in places:
        if not (label.endswith(".by") or label == "create.by"):
            continue
        for q, t, _ in _term_nodes(_get(raw, p)):
            if isinstance(t, dict) and len(t) == 1:
                (k, v), = t.items()
                pool = pools.get(k, [])
                if isinstance(v, str) and v in pool and len(pool) >= 2:
                    new = pool[(pool.index(v) + 1) % len(pool)]
                    yield "by_value_swap", f"{label}{_at(q)}: {k} {v} -> {new}", _put(p + q + (k,), new), {el}
    # guidance
    texts = [(s, (states[s] or {}).get("guidance")) for s in names]
    for n, (s, g) in enumerate(texts):
        if g is not None:
            yield "guidance_state_drop", f"{s}: remove guidance", _pop(("states", s), "guidance"), {f"{s}.guidance"}
        before = [(o, h) for o, h in reversed(texts[:n]) if h is not None and h != g]
        after = [(o, h) for o, h in texts[n + 1:] if h is not None and h != g]
        src = (before or after or [None])[0]
        if src is not None:
            yield "guidance_state_copy", f"{s}: guidance -> that of {src[0]}", _set(("states", s), "guidance", src[1]), {f"{s}.guidance"}
    for s in names:
        for i, rule in enumerate((states[s] or {}).get("access") or []):
            if "guidance" in rule:
                yield "guidance_rule_drop", f"{s}.access[{i}]: remove guidance", _pop(("states", s, "access", i), "guidance"), {f"{s}.access[{i}]"}
    ruled = [(s, i, r["guidance"]) for s in names for i, r in enumerate((states[s] or {}).get("access") or []) if "guidance" in r]
    order = [(s, i) for s in names for i, _ in enumerate((states[s] or {}).get("access") or [])]
    for s in names:
        for i, rule in enumerate((states[s] or {}).get("access") or []):
            own = rule.get("guidance")
            given = own if own is not None else (states[s] or {}).get("guidance")  # what a person this rule covers is told
            n = order.index((s, i))
            near = sorted((x for x in ruled if (x[0], x[1]) != (s, i) and x[2] != own), key=lambda x: (abs(order.index((x[0], x[1])) - n), order.index((x[0], x[1]))))
            if near:
                o_s, o_i, text = near[0]
                if text == given:
                    why = "equivalent by definition: the rule's state already gives this guidance"
                elif rule.get("serve") == "nothing" and rule.get("find", "nothing") == "nothing":
                    why = "equivalent by definition: guidance goes out only with a document a person can open, list or find, and this rule's people can do none of these"
                else:
                    why = None
                yield "guidance_rule_copy", f"{s}.access[{i}]: guidance -> that of {o_s}.access[{o_i}]", _set(("states", s, "access", i), "guidance", text), {f"{s}.access[{i}]"}, why
    # initial
    if raw.get("initial") in names and len(names) > 1:
        nxt = names[(names.index(raw["initial"]) + 1) % len(names)]
        yield "initial_change", f"initial {raw['initial']} -> {nxt}", (lambda r, n=nxt: r.__setitem__("initial", n)), {"initial"}


# ---------------------------------------------------------------- mutants


def generate(raw: dict, items) -> list[dict]:
    """The mutants of `items` ((operator, description, mutate[, touched]) of `raw`), as `evalkit.mutate.generate_mutants` makes them: a site that cannot be
    applied is invalid, a policy identical to the original is equivalent, one identical to an earlier mutant is a duplicate. Each carries the elements it touches."""
    base = M.dump(raw)
    out, seen = [], {}
    for item in items:
        op, desc, fn = item[:3]
        els = sorted(item[3]) if len(item) > 3 else None
        known = item[4] if len(item) > 4 else None
        m = copy.deepcopy(raw)
        try:
            fn(m)
            text = M.dump(m)
        except Exception as e:  # a site that cannot be applied
            rec = {"op": op, "desc": desc, "status": "invalid", "why": f"site not applicable: {e}"}
            if els is not None:
                rec["elements"] = els
            out.append(rec)
            continue
        h = hashlib.sha256(text.encode()).hexdigest()[:16]
        rec = {"op": op, "desc": desc, "hash": h, "text": text}
        if text == base:
            rec["status"] = "equivalent"
            rec["why"] = "the mutated policy is identical to the original"
        elif known:
            rec["status"] = "duplicate" if known.startswith(SAME_AS) else "equivalent"
            rec["why"] = known
        elif h in seen:
            rec["status"] = "duplicate"
            rec["why"] = f"same policy as {seen[h]}"
        else:
            seen[h] = desc
            rec["status"] = "pending"
        if els is not None:
            rec["elements"] = els
        out.append(rec)
    return out


def submitted_path(workflow_path: Path) -> Path:
    return SUBMITTED / Path(workflow_path).name


PUBLISHED_SEED = 1  # the seed of the run of the published sample on the current files
PUBLISHED = "in the published sample"  # the status of an S1 mutant the published sample already holds: not run again


def carried_over(workflow_path: Path) -> set[tuple[str, str]]:
    """(operator, description) of every mutant of the published sample as it is run on the current file: `carry_over_published` with the seed and the size of
    that run (the whole population where it was run without a limit, as for the simple workflow, whose sample was all of its mutants). The
    population is made by `evalkit.mutate.generate_mutants` itself (not through the generator `run` puts in place), with the same check that each mutant loads."""
    from .w1.mutate_published import carry_over_published

    published = json.loads((SUBMITTED.parent / f"{Path(workflow_path).stem}.json").read_text())
    work = [m for m in loadable(M.generate_mutants(Path(workflow_path))) if m["status"] not in ("invalid", "equivalent", "duplicate")]
    limit = published.get("limit")
    sample = carry_over_published(work, published["records"], PUBLISHED_SEED)[0] if limit and len(work) > limit else work
    return {(m["op"], m["desc"]) for m in sample}


def generate_set(which: str, workflow_path: Path) -> list[dict]:
    """The mutants of a set. In S1, a mutant whose operator and description match a mutant of the published sample on the current file is marked
    `PUBLISHED` (it is not run again: the published run judged it); a mutant that removes a `min` equal to the default is equivalent by definition."""
    raw = M.load_raw(Path(workflow_path))
    if which == "S1":
        sub = M.load_raw(submitted_path(workflow_path))
        out = generate(raw, ((op, d, fn, t, known_equivalent(raw, op, d)) for op, d, fn, t in s1_sites(raw, sub)))
        pub = carried_over(workflow_path)
        for m in out:
            if (m["op"], m["desc"]) in pub:
                m.update(status=PUBLISHED, why="the same operator and description as a mutant of the published sample on the current file")
        return out
    if which == "S2":
        return generate(raw, s2_sites(raw))
    if which == "S2E":  # the S2 mutants marked equivalent by the definition of the language, run as any other to check that mark
        out = [m for m in generate(raw, s2_sites(raw)) if m["status"] == "equivalent" and m.get("why", "").startswith(KNOWN_EQUIVALENT)]
        for m in out:
            m.update(status="pending", known=m.pop("why"))
        return out
    raise ValueError(f"the set is S1, S2 or S2E, got {which!r}")


def loadable(mutants: list[dict]) -> list[dict]:
    """Marks every mutant the engine will not load as invalid, with the reason (as `evalkit.w1.mutate_published.loadable_mutants`)."""
    for m in mutants:
        if m["status"] == "pending":
            try:
                M.load_mutant(m["text"])
            except Exception as e:
                m.update(status="invalid", why=str(e)[:200])
    return mutants


# ---------------------------------------------------------------- run


def check_of(rec: dict, m: dict) -> str:
    """Which check killed a counted mutant: a crash of the run on the mutant that the unmutated workflow does not have; the further walk sets; or the request
    grid, by a step of the walk the mutant refuses where the original accepts it, or by an answer that differs from the oracle's."""
    if rec.get("killed_by_crash"):
        return "crash"
    if rec.get("killed_by_new_walks"):
        return "further walk sets"
    if rec.get("killed"):
        return "request grid: step refused" if m.get("step_findings") else "request grid: answer differs"
    return ""


WALK_TIMEOUT = 900  # seconds a mutant may take on the further walk sets; one that takes longer is reported as timed out


class _WalkTimeout(Exception):
    pass


def guard_kill(kill, timeout: int = WALK_TIMEOUT):
    """`kill(machine) -> bool` (the further walk sets) made safe for every mutant: an error of the run on the mutant, where the original ran the same sets
    without one (`extra_kill_for` checks it), is a kill by a crash, as in the published definition of a crash kill; a run longer than `timeout` seconds is
    stopped and reported as timed out, not killed. `guarded.outcome` keeps, by mutant hash, what happened ("crash" or "timed out", with the error); the hash
    is that of the text last loaded (`note_text`), as the analysis loads each mutant just before it asks."""
    import signal

    state = {"text": None}
    outcome: dict[str, tuple[str, str]] = {}

    def on_alarm(signum, frame):
        raise _WalkTimeout()

    def guarded(machine) -> bool:
        h = hashlib.sha256(state["text"].encode()).hexdigest()[:16] if state["text"] is not None else "?"
        old = signal.signal(signal.SIGALRM, on_alarm)
        signal.alarm(timeout)
        try:
            return bool(kill(machine))
        except _WalkTimeout:
            outcome[h] = ("timed out", f"over {timeout} s on the further walk sets")
            return False
        except Exception as e:
            outcome[h] = ("crash", f"{type(e).__name__}: {e}"[:200])
            return True
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)

    def note_text(text: str) -> None:
        state["text"] = text

    guarded.sets = getattr(kill, "sets", None)
    guarded.outcome = outcome
    guarded.note_text = note_text
    return guarded


def run(workflow: str, which: str, seed: int = 1, new_walks: bool = True, workers: int = 1, progress=None, progress_kill=None, limit: int | None = None) -> dict:
    """The analysis of the published sample (`evalkit.w1.mutate_published.analyse`, unchanged) on every mutant of the set: its mutant generator is replaced,
    for this call only, by the one of the set. `limit` (for a smallest run only) runs a sample of that many, drawn as the published pipeline draws one (`stratified_sample`, with `seed`). Returns its result with the set, the mutants (invalid, equivalent and duplicate ones too) and their elements."""
    from .w1 import mutate_published as MP

    made: list[dict] = []

    def gen(path):
        made[:] = generate_set(which, path)
        return [m for m in made if m["status"] != PUBLISHED]

    extra = None
    if new_walks:  # the further walk sets are run in this process, guarded (`guard_kill`): `workers` is not used for them
        extra = guard_kill(__import__("evalkit.coverage.mutation", fromlist=["x"]).extra_kill_for(workflow))
    saved, saved_load = MP.generate_mutants, MP.load_mutant

    def load(text):
        if extra is not None:
            extra.note_text(text)
        return saved_load(text)

    MP.generate_mutants, MP.load_mutant = gen, load
    try:
        res = MP.analyse(workflow, seed, limit, None, progress=progress, extra_kill=extra, published=None, kill_workers=1, progress_kill=progress_kill)
    finally:
        MP.generate_mutants, MP.load_mutant = saved, saved_load
    walk = extra.outcome if extra is not None else {}
    by_hash = {r["hash"]: r for r in res["records"]}
    crash_class = {c["hash"]: c["crash_class"] for c in res["crashed"]}
    rows = []
    for m in made:
        row = {"workflow": workflow, "set": which, "op": m["op"], "desc": m["desc"], "elements": m.get("elements"), "hash": m.get("hash")}
        if m.get("known"):
            row["marked"] = m["known"]
        r = by_hash.get(m.get("hash")) if m["status"] not in ("invalid", "equivalent", "duplicate", PUBLISHED) else None
        if r is not None:
            row.update(outcome="killed" if r["killed"] else "survived", check=check_of(r, m),
                       differs_outside_suite=(not r["killed"] and r["status"] == "killed"))
            if m["hash"] in walk:
                kind, err = walk[m["hash"]]
                row.update(outcome="timed out", check="") if kind == "timed out" else row.update(check="further walk sets: crash")
                row["walk_error"] = err
        elif m.get("hash") in crash_class:
            row.update(outcome="harness fault", check="")
        else:  # a mutant left out of the run (a pending one only with `limit`)
            row.update(outcome="not in the sample" if m["status"] == "pending" else m["status"], check="", why=m.get("why", ""))
        rows.append(row)
    res["walk_outcomes"] = {h: list(v) for h, v in walk.items()}
    res.update(added_set=which, added_mutants=rows, operators={o: OPERATORS[o] for o in sorted({m["op"] for m in made}) if o in OPERATORS})
    return res


def to_markdown(res: dict) -> str:
    rows = res["added_mutants"]
    out = [f"## {res['workflow']}, set {res['added_set']}", "", M.to_markdown(res), "", "| operator | element(s) | mutant | outcome | check |", "|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['op']} | {', '.join(r['elements'] or [])} | {r['desc']} | {r['outcome']} | {r['check']} |")
    return "\n".join(out)


# ---------------------------------------------------------------- report


def _published_touched(raw: dict, records: list[dict]) -> set[str]:
    return set().union(*[touched(raw, r["op"], r["desc"]) for r in records]) if records else set()


def published_matches(published_runs: Path) -> dict[str, bool]:
    """For each workflow, whether the published sample as `carried_over` makes it (operator and description) is exactly the sample of the published run on the
    current files (`mut-<workflow>.json` in `published_runs`). Checked before a run of S1, which leaves that sample out."""
    from .worlds import load_spec

    out = {}
    for wf in WORKFLOWS:
        recs = json.loads((Path(published_runs) / f"mut-{wf}.json").read_text())["records"]
        out[wf] = carried_over(load_spec(wf).workflow_path) == {(r["op"], r["desc"]) for r in recs}
    return out


def _state_of(row: dict) -> str:
    """The state a mutant's elements are in (`-` for elements of the whole file: attributes, create, initial, default_access)."""
    states = sorted({e.split(".")[0] for e in row.get("elements") or [] if ".access[" in e or ".on." in e or e.endswith(".guidance")})
    return ",".join(states) or "-"


def report(runs: Path, published_runs: Path, out: Path) -> dict:
    """Counts by set, workflow and operator; survivors; element coverage of the added sets, of the 451 on the current files, and of the 451 on the submitted files."""
    from .worlds import load_spec

    rows, per_wf = [], {}
    for which in ("S1", "S2", "S2E"):
        for wf in WORKFLOWS:
            f = Path(runs) / f"{which}-{wf}.json"
            if which == "S2E" and not f.exists():  # S2E is run only to check the marks of S2
                continue
            res = json.loads(f.read_text())
            rows += res["added_mutants"]
            per_wf[(which, wf)] = res
    def count(rs):
        c = defaultdict(int)
        for r in rs:
            c["generated"] += 1
            c[r["outcome"]] += 1
        c["run"] = c["killed"] + c["survived"] + c["timed out"]
        return dict(c)
    by = {"set": defaultdict(list), "workflow": defaultdict(list), "operator": defaultdict(list)}
    for r in rows:
        by["set"][r["set"]].append(r)
        by["workflow"][(r["set"], r["workflow"])].append(r)
        by["operator"][(r["set"], r["op"])].append(r)
        by.setdefault("state", defaultdict(list))[(r["set"], r["workflow"], _state_of(r))].append(r)
    counts = {k: {(" ".join(x) if isinstance(x, tuple) else x): count(v) for x, v in sorted(d.items())} for k, d in by.items()}
    checks = defaultdict(int)
    for r in rows:
        if r["outcome"] in ("killed", "harness fault"):
            checks[(r["set"], r["check"] or r["outcome"])] += 1
    notes = {}
    for (which, op), rs in sorted(by["operator"].items()):
        if not any(r["outcome"] in ("killed", "survived") for r in rs):
            whys = sorted({r.get("why", "") for r in rs})
            notes[f"{which} {op}"] = f"no mutant run: {len(rs)} generated, outcomes {sorted({r['outcome'] for r in rs})}; " + " | ".join(whys)[:600]
    excluded = [{k: r.get(k) for k in ("workflow", "set", "op", "desc", "outcome", "why")} for r in rows if r["outcome"] in (PUBLISHED, "equivalent", "duplicate")]
    carried_check = published_matches(published_runs)
    # coverage
    cov = {"current": {}, "submitted": {}}
    tot = defaultdict(lambda: defaultdict(set))
    for wf in WORKFLOWS:
        path = load_spec(wf).workflow_path
        raw, sub = M.load_raw(Path(path)), M.load_raw(submitted_path(path))
        els, new = set(elements(raw)), changed(raw, sub)
        run_rows = [r for r in rows if r["workflow"] == wf and r["set"] in ("S1", "S2") and r["outcome"] in ("killed", "survived")]  # S2E is not counted in coverage
        added = set().union(*[set(r["elements"] or []) for r in run_rows]) & els if run_rows else set()
        added_killed = set().union(*[set(r["elements"] or []) for r in run_rows if r["outcome"] == "killed"]) & els if run_rows else set()
        pub_now = json.loads((Path(published_runs) / f"mut-{wf}.json").read_text())["records"]
        p_now = _published_touched(raw, pub_now) & els
        pub_sub = json.loads((SUBMITTED.parent / f"{wf}.json").read_text())["records"]
        sub_els = set(elements(sub))
        p_sub = _published_touched(sub, pub_sub) & sub_els
        for key, val in (("all", els), ("core", {e for e in els if is_core(e)}), ("new_or_changed", new), ("new_or_changed_core", {e for e in new if is_core(e)}),
                         ("by_451", p_now), ("by_added", added), ("by_added_killed", added_killed), ("by_451_or_added", p_now | added),
                         ("sub_all", sub_els), ("sub_core", {e for e in sub_els if is_core(e)}), ("sub_by_451", p_sub)):
            tot[key][wf] = {f"{wf}:{e}" for e in val}
        cov["current"][wf] = {"elements": len(els), "core": len([e for e in els if is_core(e)]), "new_or_changed": sorted(new),
                              "new_or_changed_touched_by_451": sorted(new & p_now), "new_or_changed_touched_by_added": sorted(new & added),
                              "not_touched_by_any": sorted(els - p_now - added)}
    U = {k: set().union(*v.values()) for k, v in tot.items()}

    def frac(a, b):
        return {"touched": len(a & b), "of": len(b), "share": round(len(a & b) / len(b), 3) if b else None}

    core = U["core"]
    summary = {
        "submitted files, 451 published": {"core": frac(U["sub_by_451"], U["sub_core"]), "all": frac(U["sub_by_451"], U["sub_all"])},
        "current files, 451 carried over": {"core": frac(U["by_451"], core), "all": frac(U["by_451"], U["all"]), "new_or_changed": frac(U["by_451"], U["new_or_changed"])},
        "current files, added S1+S2 (run)": {"core": frac(U["by_added"], core), "all": frac(U["by_added"], U["all"]), "new_or_changed": frac(U["by_added"], U["new_or_changed"])},
        "current files, added S1+S2 (killed)": {"core": frac(U["by_added_killed"], core), "all": frac(U["by_added_killed"], U["all"]), "new_or_changed": frac(U["by_added_killed"], U["new_or_changed"])},
        "current files, 451 or added": {"core": frac(U["by_451_or_added"], core), "all": frac(U["by_451_or_added"], U["all"]), "new_or_changed": frac(U["by_451_or_added"], U["new_or_changed"])},
    }
    result = {"counts": counts, "kills_by_check": {f"{s} {c}": n for (s, c), n in sorted(checks.items())}, "operator_notes": {**notes, **{f"S2 {o}": "no site: " + w for o, w in NO_SITE.items()}}, "excluded": excluded,
              "published_sample_matches_published_run": carried_check, "coverage": summary, "coverage_by_workflow": cov["current"],
              "survivors": [r for r in rows if r["outcome"] == "survived"], "invalid": [r for r in rows if r["outcome"] == "invalid"],
              "operators": OPERATORS, "workflow_sha256": {f"{s} {w}": per_wf[(s, w)]["workflow_sha256"] for (s, w) in per_wf},
              "code_sha256": sorted({r["code_sha256"] for r in per_wf.values()})}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    cols = ["workflow", "set", "op", "elements", "desc", "outcome", "check", "differs_outside_suite", "why", "hash"]
    import csv

    with open(out / "mutants.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([" ".join(r.get(c) or []) if c == "elements" else r.get(c, "") for c in cols])
    return result


# ---------------------------------------------------------------- survivors on every walk set


SURVIVOR_COLUMNS = ("set", "workflow", "hash", "op", "elements", "desc", "note", "mark")  # the columns of survivors.tsv


def read_survivors(path: Path) -> list[dict]:
    """The rows of a survivors file (tab-separated, `SURVIVOR_COLUMNS`, no header), as `report` lists the survivors."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            cells = line.split("\t")
            rows.append(dict(zip(SURVIVOR_COLUMNS, cells + [""] * (len(SURVIVOR_COLUMNS) - len(cells)))))
    return rows


def survivor_list(rows: list[dict]) -> dict:
    """The list of mutants for `evalkit.coverage.survivors` (`{workflow: {hash: {verdict, desc}}}`): every survivor, with the verdict `survived` (none is judged here)."""
    out: dict[str, dict] = {}
    for r in rows:
        if r["hash"] in out.setdefault(r["workflow"], {}):
            raise ValueError(f"{r['workflow']} {r['hash']} is listed twice")
        out[r["workflow"]][r["hash"]] = {"verdict": "survived", "desc": f"{r['set']} {r['op']}: {r['desc']}"}
    return out


def texts_of(workflows) -> dict[str, dict[str, str]]:
    """The policy text of every mutant of `evalkit.mutate` (the published sample's operators) and of S1, S2 and S2E, by workflow and hash."""
    from .worlds import load_spec

    out = {}
    for wf in workflows:
        path = load_spec(wf).workflow_path
        out[wf] = {m["hash"]: m["text"] for m in M.generate_mutants(path) if "hash" in m}
        out[wf].update({m["hash"]: m["text"] for s in ("S1", "S2", "S2E") for m in generate_set(s, path) if "hash" in m})
    return out


def _fill_texts(texts: dict) -> None:
    """In a worker process: the mutant texts `evalkit.coverage.survivors.run_job` looks up (it makes those of `evalkit.mutate` only)."""
    from .coverage import survivors as S

    S._TEXTS.clear()
    S._TEXTS.update(texts)


def survivors_run(walks: Path, survivors: Path, index: int, count: int, workers: int, out: Path, progress=print) -> dict:
    """Shard `index` of `count` of the jobs of `evalkit.coverage.survivors` (every set with walks, every listed mutant: `--all`, no `--only`) for the added survivors,
    run by its `run_job`, unchanged, on `workers` processes; writes the shard file as `survivors run` does."""
    from .coverage import provenance, survivors as S, walkfile

    verdicts = survivor_list(read_survivors(survivors))
    texts = texts_of(sorted(verdicts))
    missing = [f"{wf}:{h}" for wf, d in verdicts.items() for h in d if h not in texts[wf]]
    if missing:
        raise SystemExit(f"{len(missing)} listed mutants are not mutants of the workflow files (evalkit.mutate or the added sets), e.g. {missing[:3]}")
    mine = S.shard_of(S.jobs(walks, True, None, verdicts), index, count)
    rows = {r["file"]: r for r in S.manifest(walks)}
    tasks = [(walks, rows, j) for j in mine]
    results = []
    t0 = time.time()
    if workers > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(workers, initializer=_fill_texts, initargs=(texts,)) as pool:
            for r in pool.imap_unordered(S._worker, tasks):
                results.append(r)
                progress(f"{S._line(len(results), len(tasks), r)}\nPROGRESS {len(results)}/{len(tasks)} {time.time() - t0:.0f}")
    else:
        _fill_texts(texts)
        for t in tasks:
            results.append(S._worker(t))
            progress(f"{S._line(len(results), len(tasks), results[-1])}\nPROGRESS {len(results)}/{len(tasks)} {time.time() - t0:.0f}")
    shard = S.shard_file(walkfile.manifest_hash(walks), index, count, results, True, None, S.verdicts_hash(verdicts), provenance.code_hash()["sha256"])
    Path(out).write_text(json.dumps(shard, indent=1))
    return shard


def survivors_merge(walks: Path, survivors: Path, shard_files: list[Path], walks_hash: str | None = None) -> dict:
    """The merge of `evalkit.coverage.survivors` (`merge_shards`, unchanged, every set with walks) over the shard files, with one addition: a job of a mutant that
    ended in an error, where the job of the original on the same slice did not, is a crash kill on that set (the rule of a crash kill in `evalkit.mutate`); such
    mutants are left out of `merge_shards`, which refuses any error, and added to its result with `killed_by` the set and `crash` the error."""
    from .coverage import survivors as S, walkfile

    verdicts = survivor_list(read_survivors(survivors))
    shards = [json.loads(Path(p).read_text()) for p in shard_files]
    expected = S.jobs(walks, True, None, verdicts)
    got = {r["id"]: r for s in shards for r in s["results"]}
    original_error = {(j["workflow"], j["file"], tuple(j["slice"])) for j in expected if j["hash"] is None and "error" in got.get(j["id"], {})}
    crashed: dict[tuple[str, str], list] = {}
    for j in expected:
        r = got.get(j["id"])
        if j["hash"] is not None and r is not None and "error" in r and (j["workflow"], j["file"], tuple(j["slice"])) not in original_error:
            crashed.setdefault((j["workflow"], j["hash"]), []).append((f"{j['set']} {j['slice'][0]}/{j['slice'][1]}", r["error"]))
    keep = lambda wf, h: h is None or (wf, h) not in crashed
    expected_rest = [j for j in expected if keep(j["workflow"], j["hash"])]
    wanted, every_id = {j["id"] for j in expected_rest}, {j["id"] for j in expected}
    shards_rest = [{**s, "results": [r for r in s["results"] if r["id"] in wanted or r["id"] not in every_id]} for s in shards]  # a job not expected at all is left for merge_shards to refuse
    res = S.merge_shards(shards_rest, expected_rest, walks_hash or walkfile.manifest_hash(walks), verdicts, True, None, S.manifest(walks))
    for (wf, h), where in sorted(crashed.items()):
        res["mutants"][f"{wf}:{h}"] = {"workflow": wf, "hash": h, "killed": True, "killed_by": [w for w, _ in where], "crash": where[0][1],
                                       "jobs": sum(1 for j in expected if j["workflow"] == wf and j["hash"] == h), "verdict_before": verdicts[wf][h]["verdict"], "desc": verdicts[wf][h]["desc"]}
    for wf, d in sorted(verdicts.items()):  # a listed mutant with no job: its workflow has no set in this walk folder, so nothing was run on it
        for h, v in sorted(d.items()):
            res["mutants"].setdefault(f"{wf}:{h}", {"workflow": wf, "hash": h, "killed": False, "killed_by": [], "jobs": 0, "no_jobs": True, "verdict_before": v["verdict"], "desc": v["desc"]})
    res["killed"] = sum(m["killed"] for m in res["mutants"].values())
    res["mutants_total"] = len(res["mutants"])
    res["crash_kills"] = len(crashed)
    res["mutants_without_jobs"] = sum(1 for m in res["mutants"].values() if m.get("no_jobs"))
    return res


def survivors_after(rows: list[dict], merged: dict) -> list[dict]:
    """The rows of the survivors file whose mutant no walk set killed."""
    return [r for r in rows if not merged["mutants"][f"{r['workflow']}:{r['hash']}"]["killed"]]


# ---------------------------------------------------------------- command line


def main(argv: list[str]) -> None:
    args = list(argv)
    cmd = args.pop(0)
    flags = {"--new-walks": False}
    for f in list(flags):
        if f in args:
            flags[f] = True
            args.remove(f)
    opts = {"--set": None, "--seed": "1", "--limit": None, "--workers": "1", "--json": None, "--md": None, "--runs": None, "--published-runs": None, "--out": None, "--walks": None, "--survivors": None, "--shard": None, "--after": None}
    for k in list(opts):
        if k in args:
            i = args.index(k)
            opts[k] = args[i + 1]
            del args[i : i + 2]
    if cmd == "survivors-run":
        i, n = (int(x) for x in opts["--shard"].split("/"))
        r = survivors_run(Path(opts["--walks"]), Path(opts["--survivors"]), i, n, int(opts["--workers"]), Path(opts["--out"]), progress=lambda s: print(s, flush=True))
        print(f"{sum('error' in x for x in r['results'])} errors in {len(r['results'])} jobs")
        return
    if cmd == "survivors-merge":
        rows = read_survivors(Path(opts["--survivors"]))
        res = survivors_merge(Path(opts["--walks"]), Path(opts["--survivors"]), [Path(a) for a in args])
        Path(opts["--out"]).write_text(json.dumps(res, indent=1, sort_keys=True))
        after = survivors_after(rows, res)
        Path(opts["--after"]).write_text("".join("\t".join(r[c] for c in SURVIVOR_COLUMNS) + "\n" for r in after), encoding="utf-8")
        for m in sorted(res["mutants"].values(), key=lambda m: (m["workflow"], m["hash"])):
            print(f"{'KILLED  ' if m['killed'] else ('NO SET  ' if m.get('no_jobs') else 'SURVIVES')} {m['workflow']} {m['hash']} {m['desc']}  by {m['killed_by'][:4]}" + (f"  crash: {m['crash']}" if m.get("crash") else ""))
        print(f"{res['killed']} of {res['mutants_total']} killed ({res['crash_kills']} by a crash; {res['mutants_without_jobs']} with no set to run on); {res['jobs']} jobs, {res['shards']} shards, {res['requests']:,} requests; complete: {res['complete']}; {len(after)} survive")
        return
    if cmd == "check-published":
        r = published_matches(Path(opts["--published-runs"]))
        print(json.dumps(r, indent=1))
        raise SystemExit(0 if all(r.values()) else 1)
    if cmd == "report":
        r = report(Path(opts["--runs"]), Path(opts["--published-runs"]), Path(opts["--out"]))
        print(json.dumps({k: r[k] for k in ("counts", "kills_by_check", "coverage", "operator_notes", "published_sample_matches_published_run")}, indent=1))
        return
    from .worlds import load_spec

    wf = args[0]
    if cmd == "list":
        for m in loadable(generate_set(opts["--set"], load_spec(wf).workflow_path)):
            print(json.dumps({k: m.get(k) for k in ("op", "desc", "elements", "status", "why", "hash")}, ensure_ascii=False))
        return
    if cmd != "run":
        raise SystemExit(__doc__)
    t0 = time.time()
    res = run(wf, opts["--set"], int(opts["--seed"]), flags["--new-walks"], int(opts["--workers"]),
              progress=lambda n, N, m: print(f"PROGRESS {n}/{N} {m['op']} {m['status']} {time.time() - t0:.0f}", flush=True),
              progress_kill=lambda n, N, m: print(f"PROGRESS walks {n}/{N} {time.time() - t0:.0f}", flush=True),
              limit=int(opts["--limit"]) if opts["--limit"] else None)
    text = to_markdown(res)
    print(text)
    if opts["--json"]:
        Path(opts["--json"]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    if opts["--md"]:
        Path(opts["--md"]).write_text(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
