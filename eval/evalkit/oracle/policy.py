"""A workflow file read with `yaml.safe_load`, into plain dictionaries. PyYAML reads the key `on` as the boolean True; it is handled here."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import re

import yaml


class Loader(yaml.SafeLoader):
    """`yaml.safe_load`, except that only true and false are booleans: `on` and `off` stay words (a state's `on:`, a person called `off`)."""


Loader.yaml_implicit_resolvers = {
    k: [(tag, rx) for tag, rx in v if tag != "tag:yaml.org,2002:bool"] for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
Loader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF"))


COUNTS_PEOPLE = ("approval", "signature")  # the requirement types met by enough people giving their part: each one is a vote and waits for more people


def counts_people(requires: Any) -> bool:
    return isinstance(requires, dict) and requires.get("type") in COUNTS_PEOPLE


def _on(state: dict | None) -> dict:
    if not state:
        return {}
    return state.get("on", state.get(True)) or {}


@dataclass
class Policy:
    name: str
    initial: str
    default_access: str  # "deny" (the default of the language) or "own" (only when written)
    states: dict[str, dict]
    create: dict | None
    attributes: dict

    # ── reading ──
    def actions(self, state: str) -> dict[str, dict]:
        return _on(self.states.get(state))

    def access_rules(self, state: str) -> list[dict]:
        return (self.states.get(state) or {}).get("access") or []

    def guidance(self, state: str) -> str | None:
        return (self.states.get(state) or {}).get("guidance")

    def named_places(self) -> tuple[set[str], set[str]]:
        """The attributes a `same` term compares with a person's position, and those it compares with a person's group, wherever a who
        stands: an access rule's `who`, an action's `by`, an `assign`'s `from` and `except`, the creation's `by` and its `assign`."""
        out: dict[str, set[str]] = {"position": set(), "group": set()}

        def walk(who: Any) -> None:
            for term in who if isinstance(who, list) else [who]:
                if not isinstance(term, dict):
                    continue
                if isinstance(term.get("all"), list):
                    walk(term["all"])
                same = term.get("same")
                if isinstance(same, dict):
                    for k, v in same.items():
                        if k in out and isinstance(v, str):
                            out[k].add(v)

        def walk_assign(rules: Any) -> None:
            for a in (rules or {}).values():
                walk((a or {}).get("from"))
                walk((a or {}).get("except"))

        for state in self.states:
            for rule in self.access_rules(state):
                walk(rule.get("who"))
            for t in self.actions(state).values():
                walk((t or {}).get("by"))
                walk_assign((t or {}).get("assign"))
        if self.create:
            walk(self.create.get("by"))
            walk_assign(self.create.get("assign"))
        return out["position"], out["group"]


def load_policy(path: str | Path) -> Policy:
    raw = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=Loader)
    return from_dict(raw)


class InvalidPolicy(ValueError):
    pass


def from_dict(raw: dict[str, Any]) -> Policy:
    """The workflow, or `InvalidPolicy` for one the language does not allow: an access rule without `serve` or without `who` (fail closed, never read as covering everyone), a `when` or `unless` value that is not a word (a number, a
    boolean, nothing), alone or in a list, an allowed value of an attribute that is not a word or allowed values that are not a list of one or more words, or an action an outside event fires
    (`event`) that requires people's approvals or signatures."""
    for name, spec in (raw.get("attributes") or {}).items():
        if isinstance(spec, dict) and "values" in spec and not (isinstance(spec["values"], list) and spec["values"]):
            raise InvalidPolicy(f"attribute {name}: the allowed values are a list of one or more words, got {spec['values']!r}")
        values = (spec or {}).get("values") if isinstance(spec, dict) else None
        if values is not None and not all(isinstance(v, str) for v in values):
            raise InvalidPolicy(f"attribute {name}: an allowed value that is not a word: {values!r}")
    for state, body in (raw.get("states") or {}).items():
        for i, rule in enumerate((body or {}).get("access") or []):
            if not isinstance(rule, dict) or "serve" not in rule:
                raise InvalidPolicy(f"{state}: access rule {i + 1} has no `serve` (refused at load)")
            if "who" not in rule or rule["who"] is None:
                raise InvalidPolicy(f"{state}: access rule {i + 1} has no `who` (refused at load, fail closed)")
        for action, t in _on(body).items():
            req = (t or {}).get("requires")
            if (t or {}).get("event") is not None and counts_people(req):
                raise InvalidPolicy(f"{state}.{action}: an action an outside event fires counts no people (`event` with a {req['type']} requirement)")
            for key in ("when", "unless"):
                for name, v in ((t or {}).get(key) or {}).items():
                    if not all(isinstance(x, str) for x in (v if isinstance(v, list) else [v])):
                        raise InvalidPolicy(f"{state}.{action}: `{key}` gives {name} a value that is not a word: {v!r}")
    return Policy(
        name=raw.get("name"), initial=raw["initial"], default_access=raw.get("default_access", "deny"),
        states={k: (v or {}) for k, v in raw["states"].items()}, create=raw.get("create"), attributes=raw.get("attributes") or {},
    )
