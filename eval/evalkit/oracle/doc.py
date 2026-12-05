"""One document under a policy: its history, and the answers the policy gives for it. Written from the language reference, not from the engine.

The history is kept as entries, oldest first, as the reference describes them: ("version", n), ("state", name), ("assigned", name, ids),
("chose", name, value), ("given", action, who), ("evidence", action, who), and ("completed", action, ids, "staff_change") for an action
completed with no person acting after a staff change. Where the document stands is read off them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import who as W
from .policy import Policy, counts_people

ORDER = ("admin", "editor", "contributor", "viewer")


@dataclass(frozen=True)
class Person:
    id: str
    org: str | None = None
    unit: str | None = None
    groups: tuple[str, ...] = ()
    positions: tuple[str, ...] = ()
    attrs: dict = field(default_factory=dict, hash=False, compare=False)
    org_admin: bool = False


class Cast(dict):
    """id -> Person, in the order of the fixture: the host's record of every person (Dir). It also keeps the documents made with it
    (`documents`), so that a change to a person's record recounts every one of them (the reference, `staff changes`: "every document whose
    people's parts of an action are being collected in the round is counted again")."""

    @property
    def documents(self) -> list:
        return self.__dict__.setdefault("_documents", [])

    @classmethod
    def from_people(cls, people: dict[str, dict]) -> "Cast":
        return cls({pid: Person(pid, p.get("org"), p.get("unit"), tuple(g.lower() for g in p.get("groups", ())),
                                tuple(x.lower() for x in p.get("positions", ())), dict(p.get("attrs") or {}), bool(p.get("org_admin")))
                    for pid, p in people.items()})


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str | None = None


YES = Decision(True)


def no(reason: str) -> Decision:
    return Decision(False, reason)


def _evaluation_texts(doc_id: str, version: int) -> list[str]:
    """The text of a version in the evaluation worlds, as their format writes it: the word `evalkit`, then the document and the number, as one
    passage. Written here from the format, as the oracle reads nothing of the system."""
    return [f"evalkit text of {doc_id} version {version}"]


def version_sha(texts) -> str | None:
    """A version's digest: the sha256 of its passages' texts, each in order, joined by a blank line (None when no text is known)."""
    import hashlib

    return None if texts is None else hashlib.sha256("\n\n".join(texts).encode("utf-8")).hexdigest()


class Doc:
    def __init__(self, policy: Policy, cast: Cast, workspace: dict, workspace_org: str | None, doc_id: str, owner: str, invited=()) -> None:
        self.policy, self.cast, self.workspace, self.workspace_org = policy, cast, workspace, workspace_org
        self.id, self.owner, self.invited = doc_id, owner, set(invited)
        # The document's unit is its author's unit when it was created, and stays. A person who moves later (`move`) changes
        # what the unit terms give *that person*; the document does not move with its author.
        self.unit = cast[owner].unit
        self.entries: list[tuple] = []
        # the texts of the document's versions, as given (a list of passage texts per version, or None): what a signature binds to. By
        # default the evaluation worlds' text, the one passage the grid indexes for each version
        self.texts = _evaluation_texts
        self.not_completed: list[tuple] = []  # (action, why): met after a staff change but not completed; the round stays where it is (`after_staff_change`)
        if isinstance(cast, Cast):
            cast.documents.append(self)

    # ── creating ──
    @classmethod
    def create(cls, policy, cast, workspace, workspace_org, doc_id, owner, creator=None, assign=None, attrs=None, invited=()) -> "Doc | Decision":
        doc = cls(policy, cast, workspace, workspace_org, doc_id, owner, invited)
        rule = policy.create
        assign, attrs = dict(assign or {}), dict(attrs or {})
        if rule is None:
            if assign or attrs:
                return no("not_accepted")
        else:
            who = cast[creator or owner]
            if not W.covers(rule.get("by"), who, doc, "act", policy.default_access):
                return no("not_permitted")
            bad = doc.check_assign(rule.get("assign") or {}, assign)
            if bad:
                return bad
            for name in rule.get("set") or []:
                allowed = (policy.attributes.get(name) or {}).get("values")
                given = attrs.get(name)
                if given is None or (allowed is not None and given not in allowed):
                    return no("attribute_needed")
                if not isinstance(given, str):
                    return no("attribute_needed")  # an attribute's value is a word: guards and `same` compare words
                if given != "none" and given.strip().lower() == "none":
                    return no("attribute_needed")  # the value that says there is none is spelled `none`, exactly
                positions, groups = policy.named_places()
                if name in positions and (given != given.lower() or any(c.isspace() for c in given)):
                    return no("attribute_needed")  # compared with a position (`same`): lower case without spaces, as a person's are held
                if name in groups and (given != given.lower() or given != given.strip()):
                    return no("attribute_needed")  # compared with a group (`same`): lower case, spaces inside kept, as a person's are held
            if set(attrs) - set(rule.get("set") or []):
                return no("attribute_needed")  # the creation sets only the attributes `set` names: an unchecked value could still be read by a guard
            if set(assign) - set(rule.get("assign") or {}):
                return no("assignment_invalid")  # the creation names people only for the slots `assign` declares
        doc.entries = [("version", 1), *(("assigned", n, tuple(ids)) for n, ids in sorted(assign.items())),
                       *(("chose", n, v) for n, v in sorted(attrs.items())), ("state", policy.initial)]
        return doc

    # ── reading the history ──
    @property
    def state(self) -> str:
        return next(e[1] for e in reversed(self.entries) if e[0] == "state")

    @property
    def version(self) -> int:
        return max(e[1] for e in self.entries if e[0] == "version")

    @property
    def assigned(self) -> dict[str, tuple]:
        return {e[1]: tuple(e[2]) for e in self.entries if e[0] == "assigned"}

    @property
    def choices(self) -> dict[str, str]:
        return {e[1]: e[2] for e in self.entries if e[0] == "chose"}

    def arrived(self, state: str) -> int | None:
        """The version the document had when it last arrived in `state`."""
        newest = at = None
        for e in self.entries:
            if e[0] == "version":
                newest = e[1] if newest is None else max(newest, e[1])
            elif e == ("state", state):
                at = newest
        return at

    def given(self, action: str) -> list[str]:
        """Who has done their part of `action` since anything else was last recorded."""
        out = []
        for e in reversed(self.entries):
            if e[0] not in ("given", "evidence"):
                break
            if e[0] == "given" and e[1] == action:
                out.append(e[2])
        return out

    def voted(self) -> set[str]:
        """Who has voted in the current round, where the state's members vote between actions (two or more of its actions need people's
        approvals or signatures: the committee approves or requests changes). A round starts with anything else recorded: the committee formed, the
        level set, the vote decided; so each vote is one given since then. Elsewhere nobody votes."""
        votes = {a for a, t in self.policy.actions(self.state).items() if counts_people(t.get("requires"))}
        if len(votes) < 2:
            return set()
        out = set()
        for e in reversed(self.entries):
            if e[0] not in ("given", "evidence"):
                break
            if e[0] == "given" and e[1] in votes:
                out.add(e[2])
        return out

    # ── a person moves ──
    def move(self, person_id: str, **changes) -> None:
        """A person's unit, organization, groups or positions change (a transfer, a promotion). The cast is the record of who is who:
        every later answer is read from it. What the history names (the people assigned, invited, the author) is a name, not a place, and
        does not change; only the terms that read a unit, group or position now give different answers for that person. Every document made
        with this cast is counted again, not only this one (the reference, `staff changes`)."""
        from dataclasses import replace

        p = self.cast[person_id]
        norm = {"groups": lambda v: tuple(g.lower() for g in v), "positions": lambda v: tuple(x.lower() for x in v)}
        self.cast[person_id] = replace(p, **{k: norm.get(k, lambda v: v)(v) for k, v in changes.items()})
        self._recount_all()

    def _siblings(self) -> list:
        """This document and every other document made with the same cast, in the order they were made."""
        docs = self.cast.documents if isinstance(self.cast, Cast) else []
        return docs if self in docs else [*docs, self]

    def _recount_all(self) -> None:
        for d in self._siblings():
            if d.entries:
                d.after_staff_change()

    def set_workspace(self, members: dict | None = None, group_roles: dict | None = None) -> None:
        """Who has which role in the document's workspace changes (a staff change, as a move is). It changes for every document of that
        workspace (made with the same cast and the same workspace), and every document made with the cast is counted again."""
        old = self.workspace
        new = {**old, "members": dict(members or {}), "group_roles": {k.lower(): v for k, v in (group_roles or {}).items()}}
        for d in self._siblings():
            if d is self or d.workspace is old or (old.get("name") is not None and d.workspace.get("name") == old.get("name")):
                d.workspace = new
        self._recount_all()

    def _asked_now(self, action: str) -> set[str]:
        """Everyone the action's `by` covers, among every known person, as they are now."""
        t = self._transition(action) or {}
        return {pid for pid, p in self.cast.items() if W.covers(t.get("by"), p, self, "act", self.policy.default_access)}

    def tally(self, action: str) -> tuple[set[str], int]:
        """(whose parts given in this round count, how many people are asked), from the reference's `counted people` rule: a part given in
        the round stays valid after its giver has moved, so every part counts; the people asked are everyone `by` covers now together with
        everyone who gave a part in the round. While `by` covers nobody now the requirement is not met whatever was given: no part counts."""
        gave, now = set(self.given(action)), self._asked_now(action)
        if not now:
            return set(), 0
        return gave, len(now | gave)

    def after_staff_change(self) -> None:
        """The reference's `staff changes` rule: every action whose people's parts are being collected in the round is counted again
        (`tally`); one that is now met is completed with no person acting: its own entry ("completed", action, the people whose parts met it,
        "staff_change"), then the move. Not an outside event. Not completed, and noted in `not_completed`, when it assigns people or makes
        a choice, when its `when`/`unless` does not hold, when a choice its requirement needs is not made, or when two actions are met at once;
        the round then stays where it is: those who voted are refused a second vote, so it moves on only when someone not yet voting comes
        under `by`, or another action ends the round."""
        round_ = []
        for e in reversed(self.entries):
            if e[0] not in ("given", "evidence"):
                break
            if e[0] == "given" and e[1] not in round_:
                round_.append(e[1])
        met = []
        for action in round_:
            t = self._transition(action)
            if t is None or not counts_people(t.get("requires")):
                continue
            parts, asked = self.tally(action)
            if len(parts) >= self._needed(t["requires"], t, asked):
                met.append((action, parts))
        if not met:
            return
        why = None
        action, parts = met[0]
        t = self._transition(action)
        if len(met) > 1:
            why = "more than one action is met"
        elif not self.applies(t):
            why = "when/unless"
        elif t.get("assign") or t.get("choose"):
            why = "names people or makes a choice"
        elif any(name not in self.choices for name in t["requires"].get("choices") or []):
            why = "choice not made"
        if why is not None:
            self.not_completed.append((action, why))
            return
        self.entries.append(("completed", action, tuple(sorted(parts)), "staff_change"))
        if t["to"] != self.state:
            self.entries.append(("state", t["to"]))

    # ── what a person is given ──
    def access(self, person_id: str, find: bool = False) -> int | None:
        """The version the person opens (or, with `find`, is shown by a search); None for none."""
        rule = self._rule(person_id)
        if rule is not None:
            if rule.get("role") == "none":
                return None
            sel = rule.get("find", rule.get("serve", "latest")) if find else rule.get("serve", "latest")
            return self._version(sel)
        person = self.cast[person_id]
        if self.policy.default_access == "deny":
            return None
        standing = (W.person_role(person, self) is not None or person.id in self.invited or person.id == self.owner
                    or any(person.id in ids for ids in self.assigned.values()))
        return self.version if standing else None  # under own: anyone with standing on the document, a role or not

    def _rule(self, person_id: str) -> dict | None:
        """The first rule of the state that applies now and covers the person, or None."""
        person = self.cast[person_id]
        for rule in self.policy.access_rules(self.state):
            if any(str(self.choices.get(n)) not in [str(x) for x in (v if isinstance(v, list) else [v])] for n, v in (rule.get("when") or {}).items()):
                continue
            if W.covers(rule["who"], person, self, "access", self.policy.default_access):  # every rule has `who`: one without is refused at load
                return rule
        return None

    def _version(self, sel: Any) -> int | None:
        if sel == "latest":
            return self.version
        if sel == "nothing":
            return None
        return self.arrived(sel["from"])

    def guidance(self, person_id: str | None = None) -> str | None:
        """The text of the rule that covers the person if that rule has one, else the state's; `{name}` filled in from the choices."""
        rule = self._rule(person_id) if person_id is not None else None
        text = rule["guidance"] if rule and isinstance(rule.get("guidance"), str) else self.policy.guidance(self.state)
        for name, value in self.choices.items():
            text = text and text.replace("{" + name + "}", str(value))
        return text

    # ── actions ──
    def available(self) -> list[str]:
        """The actions the state accepts now: those whose `when` and `unless` the document meets."""
        return [a for a, t in self.policy.actions(self.state).items() if self.applies(t)]

    def applies(self, t: dict) -> bool:
        """The reference: an action applies only while each attribute or choice named in `when` has one of the given values (an attribute the
        document does not hold never does), and does not apply while any named in `unless` has one of its values."""
        def values(v):
            return {str(x) for x in (v if isinstance(v, list) else [v])}

        held = self.choices
        if any(name not in held or str(held[name]) not in values(v) for name, v in (t.get("when") or {}).items()):
            return False
        return not any(name in held and str(held[name]) in values(v) for name, v in (t.get("unless") or {}).items())

    def _transition(self, action: str) -> dict | None:
        return self.policy.actions(self.state).get(action)

    def check_assign(self, rules: dict, given: dict) -> Decision | None:
        for name, rule in sorted(rules.items()):
            ids = list(dict.fromkeys(given.get(name, [])))
            lo, hi = rule.get("min", 1), rule.get("max")
            if len(ids) < lo:
                return no("assignment_needed")
            pool = {p.id for p in self.cast.values()
                    if W.covers(rule["from"], p, self, "act", self.policy.default_access)
                    and not (rule.get("except") is not None and W.covers(rule["except"], p, self, "act", self.policy.default_access))}
            if (hi is not None and len(ids) > hi) or not set(ids) <= pool:
                return no("assignment_invalid")
            if rule.get("odd") and len(ids) % 2 == 0:
                return no("assignment_invalid")
        return None

    def decide(self, person_id: str, action: str, inp: dict | None = None, event: str | None = None) -> Decision:
        """Whether the system must accept `action` by this person now (or, with `event`, fired by the host). Changes nothing."""
        inp = inp or {}
        person, p = self.cast[person_id] if person_id else None, self.policy
        if person is not None and p.default_access != "deny":  # with or without an event: the host fires one as the author, who stands
            standing = (W.person_role(person, self) is not None or person.id in self.invited or person.id == self.owner
                        or any(person.id in ids for ids in self.assigned.values()))
            if not standing:
                return no("not_permitted")
        t = self._transition(action)
        if t is None:
            return no("not_accepted")
        if t.get("event") is not None or event is not None:
            if t.get("event") != event:
                return no("event_only")
        else:
            by = t.get("by")
            if by is None and p.default_access == "deny":
                return no("not_permitted")
            if not W.covers(by, person, self, "act", p.default_access):
                return no("not_permitted")
        if not self.applies(t):
            return no("not_applicable")
        if person_id is not None and counts_people(t.get("requires")) and person_id not in self.given(action) and person_id in self.voted():
            return no("not_applicable")  # one vote per member in a round (PMK 226 Pasal 18(6), suara terbanyak): no vote on the other side; the same vote again is already_given
        # a slot or an option the action does not declare is refused, as at creation; the signature evidence is the only other input
        declared = set(t.get("assign") or {}) | set(t.get("choose") or {}) | ({"signature"} if (t.get("requires") or {}).get("type") == "signature" else set())
        for name in sorted(set(inp) - declared):
            return no("assignment_invalid" if isinstance(inp[name], (list, tuple)) else "choice_needed")
        bad = self.check_assign(t.get("assign") or {}, inp)
        if bad:
            return bad
        for name, options in (t.get("choose") or {}).items():
            if str(inp.get(name)) not in [str(o) for o in options]:
                return no("choice_needed")
        req = t.get("requires")
        if req:
            if req["type"] == "signature":
                sig = inp.get("signature")
                if not (isinstance(sig, dict) and sig.get("ref") and isinstance(sig.get("digest"), str)):
                    return no("signature_needed")
                want = version_sha(self.texts(self.id, self.version))
                if want is None or sig["digest"] != want:  # the digest of the text of the newest version
                    return no("signature_invalid")
            for name in req.get("choices") or []:
                # the specification: "an approval may require that a choice, such as a level, has already been made (requires: choices)": only a
                # choice recorded in h counts, never a value typed into this request
                if name not in self.choices:
                    return no("choice_needed")
            earlier = self.given(action)
            if person_id is not None and person_id in earlier:
                return no("already_given")  # the same part again in a round, whether or not the requirement would now be met
            parts, asked = self.tally(action)
            if len(parts | ({person_id} if person_id else set())) < self._needed(req, t, asked):
                return YES
        return YES

    def _needed(self, req: dict, t: dict, asked: int | None = None) -> int:
        """How many parts the requirement needs; `asked` as `tally` counts it (left out: for the action `t` where the document stands).
        `all` and `majority` need at least one part, even when nobody is asked any more (the reference)."""
        n = req.get("pass", "any")
        if n == "any":
            return 1
        if n in ("all", "majority"):
            if asked is None:
                here = next((a for a, x in self.policy.actions(self.state).items() if x is t or x == t), None)
                asked = self.tally(here)[1] if here is not None else sum(1 for p in self.cast.values() if W.covers(t.get("by"), p, self, "act", self.policy.default_access))
            return max(1, asked if n == "all" else asked // 2 + 1)  # majority: more than half of the people asked (PMK 226 Pasal 18(6), suara terbanyak)

        return int(n)

    def apply(self, person_id: str | None, action: str, inp: dict | None = None, event: str | None = None) -> Decision:
        """Decides, and when the action is accepted, records what it does."""
        inp = inp or {}
        d = self.decide(person_id, action, inp, event)
        if not d.allowed:
            return d
        t = self._transition(action)
        req = t.get("requires")
        if req:
            parts, asked = self.tally(action)
            if len(parts | {person_id}) < self._needed(req, t, asked):  # their part is recorded; the action waits for more people
                if req["type"] == "signature":
                    self.entries.append(("evidence", action, person_id))
                self.entries.append(("given", action, person_id))
                return d
            if req["type"] == "signature":
                self.entries.append(("evidence", action, person_id))
        if action == "upload":
            self.entries.append(("version", self.version + 1))
        for name in sorted(t.get("assign") or {}):
            self.entries.append(("assigned", name, tuple(dict.fromkeys(inp.get(name, [])))))
        for name in sorted(t.get("choose") or {}):
            self.entries.append(("chose", name, inp[name]))
        if t["to"] != self.state:
            self.entries.append(("state", t["to"]))
        return d
