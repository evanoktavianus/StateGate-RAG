"""What a state says about who reaches the document, as an answer for one person.

Under a workflow a person keeps their own role on the document and opens
and finds the latest version, unless the state the document is in says
otherwise. A state's `access` is a list of rules; the first one that covers
the person is theirs. Opening and finding are two answers: `serve` is the
version they open, `find` the version a search finds for them.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import who as whomod
from .machine import Serve
from ...support.model import Context, Person
from ...stores.state_history import Timeline


@dataclass(frozen=True)
class Access:
    """What the workflow gives one person here. `role` is `None` for their own, else
    `editor` / `contributor` / `viewer` / `none`. `serve` and `find` are version numbers,
    `None` for nothing."""

    role: str | None
    serve: int | None
    find: int | None
    guidance: str | None = None  # the covering rule's own guidance, if it has one


def resolve(timeline: Timeline, person: Person, ctx: Context | None = None) -> Access | None:
    """The first rule of the current state that speaks of `person`, or `None` when none does
    (then their own role and the latest version stand)."""
    rule = covering_rule(timeline, person, ctx)
    if rule is None:
        return None
    return Access(rule.role, _version(rule.serve, timeline), _version(rule.find, timeline), rule.guidance)


_EMPTY = Context()


def with_history(ctx: Context | None, timeline: Timeline, choices: dict) -> Context:
    """`ctx` with who is assigned and what was chosen as the timeline says them, never as the caller does: the Context
    `dataclasses.replace(ctx, assigned=timeline.assigned(), choices=choices)` gives, made by copying its fields."""
    made = object.__new__(Context)
    fields = made.__dict__
    fields.update((ctx or _EMPTY).__dict__)
    fields["assigned"] = timeline.assigned()
    fields["choices"] = choices
    return made


def covering_rule(timeline: Timeline, person: Person, ctx: Context | None = None):
    """The first access rule of the current state whose `when` holds and whose `who` covers `person`, or `None`. The context a `who` is
    read with holds the timeline's assignments and choices; it is made only when a rule with a `who` is reached."""
    rules = timeline.machine.access_rules(timeline.state)
    if not rules:
        return None
    choices = timeline.choices()
    full = None
    for rule in rules:
        if rule.when and any(choices.get(name) not in values for name, values in rule.when.items()):
            continue
        if rule.who is not None:  # a rule with no `who` covers everyone and reads no context
            if full is None:
                full = with_history(ctx, timeline, choices)
            if not whomod.covers(rule.who, person, full, "access"):
                continue
        return rule
    return None


def readable_version(timeline: Timeline, person: Person, ctx: Context | None = None, *, for_search: bool = False) -> int | None:
    """The one version `person` reads (or, with `for_search`, is shown by a search), or `None` for none.

    Someone no rule speaks of reads the latest version under `default_access: own` if they have standing on the document: a role in its
    workspace, or the document is opened to them, or they are its author, or they hold one of its slots now.
    """
    rule = covering_rule(timeline, person, ctx)
    if rule is None:
        if timeline.machine.default_access == "deny":
            return None  # nothing says they may: default deny
        return timeline.version if standing(timeline, person, ctx) else None
    if rule.role == "none":
        return None
    return _version(rule.find if for_search else rule.serve, timeline)


def standing(timeline: Timeline, person: Person, ctx: Context | None = None) -> bool:
    """Whether `person` stands in a relation to the document: a role in its workspace, invited, its author, or a current slot holder."""
    ctx = ctx or Context()
    return (person.role is not None or person.id in ctx.invited or (ctx.author_id is not None and person.id == ctx.author_id)
            or person.id in timeline.assigned_everyone())


def _version(serve: Serve, timeline: Timeline) -> int | None:
    match serve:
        case ("latest",):
            return timeline.version
        case ("from", state):
            return timeline.version_at(state)
    return None


# ── One person, every document of a call ───────────────────────────────
# `World.visible` decides every document for one person. Within that one call, the terms of a rule that read only the person have the
# same answer on every document of a (workspace, workflow, state): `plan_for` answers them once for such a group, and
# `readable_version_planned` reads, per document, the terms that read the document. The caller holds the plans for the length of the
# call only.

# Terms whose answer `who._matches` takes from the person and the mode alone (never from the context).
PERSON_ONLY = frozenset(("anyone", "everyone", "public", "organization", "attr", "position", "role", "user", "group", "org_admin"))


def _reduced(term, person):
    """True or False when the term's answer for `person` reads nothing of the document; else the term to read on each document (an
    `all` keeps only its parts that read it). Any kind not in PERSON_ONLY is read on each document."""
    kind = term.kind
    if kind in PERSON_ONLY:
        return whomod._matches(term, person, _EMPTY, "access")
    if kind == "all":
        rest = []
        for part in term.parts:
            r = _reduced(part, person)
            if r is False:
                return False
            if r is not True:
                rest.append(r)
        return True if not rest else whomod.Term("all", parts=tuple(rest))
    return term


def plan_for(rules, person) -> tuple:
    """The access rules of one state, in order, for `person`: (when, cover, rule) per rule, where `when` is the rule's conditions (None
    when it has none) and `cover` is True when the rule covers the person on every document, or the terms to read on each document. A
    rule that covers the person on no document is left out."""
    out = []
    for rule in rules:
        if rule.who is None:
            cover = True
        else:
            rest, cover = [], None
            for term in rule.who:
                r = _reduced(term, person)
                if r is True:
                    cover = True
                    break
                if r is not False:
                    rest.append(r)
            if cover is None:
                cover = tuple(rest) if rest else False
        if cover is not False:
            out.append((rule.when if len(rule.when) else None, cover, rule))
    return tuple(out)


def readable_version_planned(timeline: Timeline, steps: tuple, person: Person, author: str | None, invited, unit: str | None, for_search: bool) -> int | None:
    """`readable_version(timeline, person, Context(author_id=author, invited=invited, unit=unit), for_search=for_search)`, with the
    rules of the document's state given as `plan_for(rules, person)`. The terms `author`, `invited`, `unit` and `assigned` are read here
    as `who._matches` reads them; any other term is given to `_matches` with the whole context."""
    choices = ctx = assigned = None
    pid = person.id
    for when, cover, rule in steps:
        if when is not None:
            if choices is None:
                choices = timeline.choices()
            if any(choices.get(name) not in values for name, values in when.items()):
                continue
        if cover is not True:
            for term in cover:
                kind = term.kind
                if kind == "author":
                    hit = pid is not None and pid == author
                elif kind == "invited":
                    hit = pid in invited
                elif kind == "unit":
                    hit = person.unit is not None and person.unit == unit
                elif kind == "assigned":
                    if assigned is None:
                        assigned = timeline.assigned()
                    hit = pid in assigned.get(term.values[0], ())
                else:
                    if ctx is None:
                        if choices is None:
                            choices = timeline.choices()
                        if assigned is None:
                            assigned = timeline.assigned()
                        ctx = Context(author_id=author, invited=frozenset(invited), unit=unit, assigned=assigned, choices=choices)
                    hit = whomod._matches(term, person, ctx, "access")
                if hit:
                    break
            else:
                continue
        if rule.role == "none":
            return None
        return _version(rule.find if for_search else rule.serve, timeline)
    if timeline.machine.default_access == "deny":
        return None  # nothing says they may: default deny
    if person.role is not None or pid in invited or (author is not None and pid == author) or pid in timeline.assigned_everyone():
        return timeline.version
    return None
