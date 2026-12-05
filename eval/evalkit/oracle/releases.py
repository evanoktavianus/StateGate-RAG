"""The expected outcome of workflow release and approval attempts, written from the specification's text of the release rules only.

Sources: the specification (rows Create, Release, Approve, Rollback); the
written reference of the workflow language (workflows/language_reference.txt); and the rest of this oracle. Where these leave a question open,
the reading taken is stated in QUESTIONS (Q1, Q2, Q9 and Q10 follow the specification). It imports nothing from `docflow`.

Given a sequence of attempts (a release of a text, an approval naming a release and a digest, a rollback naming a digest), each with who
made it, the workflow, the time and the live documents of the workflow at that moment, it gives for each attempt the expected status
(accepted, pending, refused, expired) and the rules in force afterwards (the digest of the released text of every workflow).

Where the written rules are silent, the oracle follows the literal text and names the open question on the verdict (`questions`). Where
the sources give no answer or disagree, and the difference changes the outcome, the verdict is `undetermined` with the open questions
it depends on, unless `Assumptions` settles them. The questions are listed in `QUESTIONS`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Iterable

import yaml

from .policy import InvalidPolicy, Loader, Policy, from_dict

ACCEPTED, PENDING, REFUSED, EXPIRED, UNDETERMINED = "accepted", "pending", "refused", "expired", "undetermined"

# Open questions: where the written rules are silent or disagree.
QUESTIONS = {
    "Q1": "time limit of a pending release. Settled by the specification, Approve: 'the release was made no more than 24 hours ago' (24 h; exactly 24 h is in time)",
    "Q2": "a release whose text has the digest of a release still pending. Settled by the specification, Release: refused 'if a release of the same text, made against the same current version of w, is still pending'",
    "Q3": "whether a new pending release ends an older pending release of the same workflow",
    "Q4": "an approval that is both refused (person, list, digest) and finds the release expired. Settled by the specification, Approve: 'If r′, the right to approve or H fails, the approval is refused and W′ stays pending' (refused)",
    "Q5": "an approval naming a release that is no longer pending (accepted, refused or expired). Settled by the specification, Approve: 'an "
          "approval of a release already approved or expired is refused'",
    "Q6": "which differences make an action 'defined differently'. Settled by the specification, Release: '(in its target, who may take it, compared as the set of terms named, requirement, slots, options, event, when or unless)'; open only for a key outside that list",
    "Q7": "'who may take it as a set'. Settled by the specification, Release: 'compared as the set of terms named'",
    "Q8": "whether a value set by a `choose` option is 'declared' by the new version through its options. Taken here: yes",
    "Q9": "the missing-document rule. Settled by the specification, Release: refused 'if the system does not hold every document of w that the repository holds' (one direction), and at approval 'the premises of Release hold again'",
    "Q10": "the target of a rollback. Settled by the specification, Rollback: 'Release of any earlier version of w that the system holds (every version submitted is kept, released or not)'",
    "Q11": "a rollback naming the version in force. Settled by the specification, Release: refused 'if W′ is the text of the version in force (a "
           "release or rollback of the version in force is refused; an approval of a pending release is not affected)'",
    "Q12": "white space inside a value (guidance text). Settled by the specification: 'any change to a guidance text as read, white space included, is a rule change'",
    "Q13": "the bytes of the digest of a workflow text (taken here: SHA-256 of its UTF-8 bytes, exactly as submitted)",
    "Q14": "one list of people who may release or approve, or two (taken here: two lists; one list is the same list given twice)",
    "Q15": "a release in force at once (comments or white space only) while another release is pending: the pending one then expires at its approval",
}


def digest(text: str) -> str:
    """The digest of a workflow text: the SHA-256 of its UTF-8 bytes, as submitted (Q13)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ── inputs ──


@dataclass(frozen=True)
class DocView:
    """A live document as the release check sees it: its state, the values recorded for its attributes and choices (cho(h)), and the
    people whose part of each action is pending (pend(h, a), non-empty lists only)."""

    id: str
    state: str
    values: dict = field(default_factory=dict, hash=False, compare=False)
    pending: dict = field(default_factory=dict, hash=False, compare=False)

    @classmethod
    def from_oracle(cls, doc) -> "DocView":
        """From a document of this oracle (oracle/doc.py): its state, choices, and the pending parts of the actions of its state."""
        pend = {a: list(doc.given(a)) for a in doc.policy.actions(doc.state)}
        return cls(doc.id, doc.state, dict(doc.choices), {a: p for a, p in pend.items() if p})


@dataclass(frozen=True)
class Release:
    who: str
    workflow: str
    text: str
    at: datetime
    docs: tuple | None = None  # the live documents of the workflow now (None: as at the previous attempt; at first none)
    repository: frozenset | None = None  # the identifiers of the workflow's documents the repository holds (None: those of `docs`)
    id: str | None = None  # the name the approval uses (None: "r<n>", n counting attempts from 1)
    valid: bool | None = None  # whether the text is a valid workflow file (None: the oracle's own reading, see `_parse`)


@dataclass(frozen=True)
class Approve:
    who: str
    workflow: str
    release: str | None  # the release it names
    digest: str | None  # the digest it gives
    at: datetime
    docs: tuple | None = None
    repository: frozenset | None = None


@dataclass(frozen=True)
class Rollback:
    who: str
    workflow: str
    digest: str  # the earlier version, by its digest
    at: datetime
    docs: tuple | None = None
    repository: frozenset | None = None
    id: str | None = None


@dataclass(frozen=True)
class Assumptions:
    """Answers to the open questions. None leaves the question open (undetermined where it changes the outcome); the defaults are the specification's answers where it gives one."""

    pending_lifetime: timedelta | None = timedelta(hours=24)  # Q1, the specification: 24 h; None: no limit
    at_limit_expired: bool | None = False  # Q1, the specification "no more than 24 hours ago": exactly at the limit is in time; None: undetermined
    identical_pending: str | None = "refused"  # Q2, the specification: "refused" when the pending twin was made against the same version in force; None or "new": kept as pending, "same" (the pending one stands; nothing new), "refused"
    new_pending_ends_older: bool | None = None  # Q3: None or False (literal): the older stays pending; True: it expires
    refusal_before_expiry: bool | None = True  # Q4, the specification "If r′, the right to approve or H fails, the approval is refused and W′ stays pending": refused; None: undetermined
    approve_not_pending: str | None = "refused"  # Q5, the specification "an approval of a release already approved or expired is refused"; "expired"; None: undetermined
    any_difference_counts: bool | None = None  # Q6, for a key outside the list of the specification, Release, only: True: a change; False: none; None: undetermined
    choose_declares: bool | None = True  # Q8: options of a `choose` declare a value; False: only `attributes`; None: open (named)
    world_not_in_repo_at_release: bool | None = False  # Q9, the specification (one direction): a live document the repository lacks is no reason, at release or approval; True refuses; None undetermined
    rollback_any_earlier: bool | None = True  # Q10, the specification "any earlier version": True: any earlier released version; False: only the previous; None: undetermined beyond the previous
    rollback_unreleased: bool | None = True  # Q10, the specification "released or not": True: a submitted, never released text may be the target; False: refused; None: undetermined
    rollback_current: str | None = "refused"  # Q11, the specification: "a release or rollback of the version in force is refused"; "accepted"; None: undetermined
    value_whitespace_is_layout: bool | None = False  # Q12, the specification, "white space included": a rule change, pending; True: at once; None: undetermined


@dataclass(frozen=True)
class Verdict:
    status: str  # accepted, pending, refused, expired, undetermined
    in_force: dict  # workflow -> digest of the released text (None: no release yet; "?" : unknown after an undetermined step)
    release: str | None = None  # the release the attempt made or settles
    reasons: tuple = ()
    questions: tuple = ()  # the open questions this verdict rests on
    possible: tuple = ()  # for undetermined: the statuses the readings give


UNKNOWN = "?"


# ── reading a text ──


def _parse(text: str) -> Policy | None:
    """The workflow of a text, or None when it is not a valid workflow file by the oracle's reading: YAML that `yaml.safe_load` (with only
    true and false as booleans) reads, a mapping with `initial` among its `states`, and accepted by `policy.from_dict`. The engine's loader
    refuses more (the specification: "the validator checks a file’s keys against this definition and its access-rule keys and who-terms against lists consistent with it"); an attempt can state `valid` instead."""
    try:
        raw = yaml.load(text, Loader=Loader)
        if not isinstance(raw, dict) or not isinstance(raw.get("states"), dict) or raw.get("initial") not in raw["states"]:
            return None
        return from_dict(raw)
    except (yaml.YAMLError, InvalidPolicy, KeyError, TypeError, AttributeError, ValueError):
        return None


def _rules(text: str) -> Any:
    """The rules a text reads as: the YAML read with the oracle's Loader (comments, layout, key order and quoting are gone)."""
    try:
        return yaml.load(text, Loader=Loader)
    except yaml.YAMLError:
        return None


def _squash(v: Any) -> Any:
    """The rules with every white space inside a value removed (for Q12)."""
    if isinstance(v, dict):
        return {k: _squash(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_squash(x) for x in v]
    return "".join(v.split()) if isinstance(v, str) else v


def layout_only(old: str, new: str) -> bool | None:
    """The specification, Release: whether `new` "has the same rules as Rel(w), differing only in comments, white space outside values, or a layout
    read as the identical rules, such as another key order or quoting". True when the two texts read as the same rules (the parsed YAML,
    keys in any order); False when the rules differ otherwise; None when they differ only in white space inside values, which the specification counts
    as a rule change ("any change to a guidance text as read, white space included, is a rule change"; Q12, `value_whitespace_is_layout`, False by default)."""
    a, b = _rules(old), _rules(new)
    if a is None or b is None:
        return False
    if _canon(a) == _canon(b):
        return True
    return None if _canon(_squash(a)) == _canon(_squash(b)) else False


# ── the release check ──


def _canon(v: Any) -> str:
    return json.dumps(v, sort_keys=True, default=str)


def _terms(by: Any) -> set[str] | None:
    if by is None:
        return None
    return {_canon(t) for t in (by if isinstance(by, list) else [by])}


# the specification, Release: "(in its target, who may take it, compared as the set of terms named, requirement, slots, options, event, when or unless)"
RELEASE_CHECK_PARTS = ("to", "requires", "assign", "choose", "event", "when", "unless")


def action_change(old: dict | None, new: dict | None) -> tuple[bool | None, tuple]:
    """The specification, Release: whether "W′ removes or defines differently" an action; the same row lists the parts compared, with `by` "compared as
    the set of terms named" (the people they cover are not compared). (True, ()) or (False, ()); (None, ("Q6",)) only when the actions
    differ in a key outside that list."""
    if new is None:
        return (old is not None), ()
    if old is None:
        return True, ()
    old, new = old or {}, new or {}
    listed = any(_canon(old.get(k)) != _canon(new.get(k)) for k in RELEASE_CHECK_PARTS) or _terms(old.get("by")) != _terms(new.get("by"))
    if listed:
        return True, ()
    rest = lambda t: {k: v for k, v in t.items() if k not in RELEASE_CHECK_PARTS + ("by",)}
    if _canon(rest(old)) == _canon(rest(new)):
        return False, ()  # the same, or only another order of the terms of `by`
    return None, ("Q6",)  # differs in a key outside the list of the specification, Release


def value_allowed(new: Policy, name: str, value: Any, choose_declares: bool) -> bool:
    """The specification, Release ("a value in cho(h(d)) that W′ does not declare (in attributes or as an option of choose) or allow"): whether the new version allows a value recorded on a document. A value of an attribute the new version lists, among its
    allowed values (none listed: any); or, with `choose_declares` (Q8), an option some action of the new version offers under that name."""
    if name in new.attributes:
        allowed = (new.attributes.get(name) or {}).get("values") if isinstance(new.attributes.get(name), dict) else None
        return allowed is None or str(value) in [str(x) for x in allowed]
    if choose_declares:
        for state in new.states:
            for t in new.actions(state).values():
                if str(value) in [str(o) for o in ((t or {}).get("choose") or {}).get(name) or []]:
                    return True
    return False


def release_check(old: Policy | None, new: Policy, docs: Iterable[DocView], assume: Assumptions) -> tuple[list[str], tuple]:
    """The specification, Release: the reasons the new version cannot read the live documents, and the questions an
    undecided reason rests on (reasons starting with `?`)."""
    reasons: list[str] = []
    questions: list[str] = []
    for d in docs:
        if d.state not in new.states:
            reasons.append(f"state_missing:{d.id}:{d.state}")
            continue
        for name, value in sorted(d.values.items()):
            if not value_allowed(new, name, value, assume.choose_declares is not False):
                reasons.append(f"value_not_allowed:{d.id}:{name}={value}")
            elif name not in new.attributes and assume.choose_declares is None:
                questions.append("Q8")  # allowed only through a `choose` option
        for action, people in sorted(d.pending.items()):
            if not people or old is None:  # with no release in force there is nothing to compare (no document exists before the first)
                continue
            changed, qs = action_change(old.actions(d.state).get(action), new.actions(d.state).get(action))
            questions.extend(qs)
            if changed is None:
                if assume.any_difference_counts is None:
                    reasons.append(f"?parts_pending_changed_action:{d.id}:{action}")
                elif assume.any_difference_counts:
                    reasons.append(f"parts_pending_changed_action:{d.id}:{action}")
            elif changed:
                reasons.append(f"parts_pending_changed_action:{d.id}:{action}")
    return reasons, tuple(dict.fromkeys(questions))


def missing_documents(docs: Iterable[DocView], repository: frozenset | None, at_approval: bool, assume: Assumptions) -> tuple[list[str], tuple]:
    """The specification, Release: refused "if the system does not hold every document of w that the repository holds"; Approve: "the premises of
    Release hold again in the current σ", so the same rule at approval (`at_approval` changes nothing). A live document the repository
    lacks is no reason in the specification (Q9: `world_not_in_repo_at_release`, False by default)."""
    world = {d.id for d in docs}
    repo = world if repository is None else set(repository)
    reasons = [f"world_lacks:{x}" for x in sorted(repo - world)]
    questions: tuple = ()
    extra = sorted(world - repo)
    if extra:
        if assume.world_not_in_repo_at_release:
            reasons += [f"not_in_repository:{x}" for x in extra]
        elif assume.world_not_in_repo_at_release is None:
            reasons += [f"?not_in_repository:{x}" for x in extra]
            questions = ("Q9",)
    return reasons, questions


# ── the sequence ──


@dataclass
class _Rel:
    id: str
    workflow: str
    who: str
    text: str
    digest: str
    at: datetime
    released_count: int  # how many versions of the workflow had been released when it was made
    status: str = PENDING  # pending, accepted, expired, refused, or UNKNOWN
    questions: tuple = ()  # what an unknown status rests on


@dataclass
class _Workflow:
    in_force: str | None = None  # the released text
    digest: str | None = None
    released: list = field(default_factory=list)  # digests in force, in order
    released_count: int = 0
    unknown: tuple = ()  # questions, when the rules in force are not known
    docs: tuple = ()
    repository: frozenset | None = None
    submitted: dict = field(default_factory=dict)  # digest -> text, every text submitted


class ReleaseOracle:
    """The written release rules over a sequence of attempts. `known` is the host's directory of people; `release_rights` and
    `approve_rights` are the people the host's grant Rt covers (the specification, Rt: "nobody holds either right until the host grants it. Read at
    each step"); the host may replace the grant (the specification, Grant rights: "The host replaces Rt by a new grant"), and release_steps.ReleaseWorld changes these sets between steps."""

    def __init__(self, known: Iterable[str], release_rights: Iterable[str] = (), approve_rights: Iterable[str] = (),
                 assume: Assumptions = Assumptions()) -> None:
        self.known, self.release_rights, self.approve_rights = set(known), set(release_rights), set(approve_rights)
        self.assume = assume
        self.workflows: dict[str, _Workflow] = {}
        self.releases: dict[str, _Rel] = {}
        self.count = 0

    # reading
    def in_force(self) -> dict:
        return {w: (UNKNOWN if s.unknown else s.digest) for w, s in sorted(self.workflows.items())}

    def text_in_force(self, workflow: str) -> str | None:
        return (self.workflows.get(workflow) or _Workflow()).in_force

    def can_create(self, workflow: str) -> bool:
        """The specification, Create: "The first release of w is approved"."""
        s = self.workflows.get(workflow)
        return bool(s and s.digest)

    def _verdict(self, status: str, release: str | None = None, reasons=(), questions=(), possible=()) -> Verdict:
        return Verdict(status, self.in_force(), release, tuple(reasons), tuple(dict.fromkeys(questions)), tuple(possible))

    def run(self, steps: Iterable) -> list[Verdict]:
        return [self.step(s) for s in steps]

    def step(self, s) -> Verdict:
        self.count += 1
        if isinstance(s, Approve) and s.workflow not in self.workflows:
            return self._verdict(REFUSED, s.release, ["unknown_workflow"])
        wf = self.workflows.setdefault(s.workflow, _Workflow())
        if s.docs is not None:
            wf.docs, wf.repository = tuple(s.docs), s.repository
        elif s.repository is not None:
            wf.repository = s.repository
        if isinstance(s, Approve):
            return self._approve(s, wf)
        if isinstance(s, Rollback):
            return self._rollback(s, wf)
        return self._release(s.who, s.workflow, s.text, s.at, s.id, s.valid, wf)

    # Release (the specification)
    def _release(self, who: str, workflow: str, text: str, at: datetime, rid: str | None, valid: bool | None, wf: _Workflow,
                 questions: tuple = (), in_force_taken: bool = False) -> Verdict:
        """`in_force_taken`: only for the reopened reading of Q11 (`rollback_current="accepted"`), which takes the text in force again."""
        rid = rid or f"r{self.count}"
        h = digest(text)
        wf.submitted.setdefault(h, text)
        if wf.unknown:
            self.releases[rid] = _Rel(rid, workflow, who, text, h, at, wf.released_count, UNKNOWN, tuple(questions) + wf.unknown)
            return self._verdict(UNDETERMINED, rid, ["rules_in_force_unknown"], questions + wf.unknown, (ACCEPTED, PENDING, REFUSED))
        reasons: list[str] = []
        qs = list(questions)
        new = _parse(text)
        if valid is False or (valid is None and new is None):
            reasons.append("invalid_file")
        if who not in self.known or who not in self.release_rights:
            reasons.append("no_right_to_release")  # the specification, Release: "if r is not covered by Rt_rel"; a grant to no known person is refused (RS3 of release_steps.QUESTIONS)
        if wf.digest is not None and h == wf.digest and not in_force_taken:
            # the specification, Release: refused "if W′ is the text of the version in force (a release or rollback of the version in force is
            # refused; an approval of a pending release is not affected)". The same text, byte for byte; a text that differs only in layout
            # is not the text in force and is still in force at once.
            reasons.append("text_in_force")
        if new is not None and not reasons:
            old = _parse(wf.in_force) if wf.in_force is not None else None
            r1, q1 = release_check(old, new, wf.docs, self.assume)
            r2, q2 = missing_documents(wf.docs, wf.repository, False, self.assume)
            reasons += r1 + r2
            qs += list(q1) + list(q2)
        sure = [r for r in reasons if not r.startswith("?")]
        if sure:
            self.releases[rid] = _Rel(rid, workflow, who, text, h, at, wf.released_count, REFUSED)
            return self._verdict(REFUSED, rid, sure, qs)
        # not refused, or undecided
        if wf.in_force is None:
            outcome, oq = PENDING, ()  # "w has no release yet"
        else:
            same = layout_only(wf.in_force, text)
            if same is None and self.assume.value_whitespace_is_layout is not None:
                same = self.assume.value_whitespace_is_layout
            outcome, oq = (ACCEPTED, ()) if same else (PENDING, ()) if same is False else (None, ("Q12",))
        qs += list(oq)
        # the specification, Release: refused "if a release of the same text, made against the same current version of w, is still pending" (Q2).
        # The version in force a release was made against is the count of versions released before it (each release adds one).
        twin = next((r for r in self.releases.values() if r.workflow == workflow and r.status == PENDING and r.digest == h
                      and r.released_count == wf.released_count), None)
        if outcome == PENDING and twin is not None:
            if self.assume.identical_pending is None:
                qs.append("Q2")
            mode = self.assume.identical_pending or "new"
            if mode == "refused":
                self.releases[rid] = _Rel(rid, workflow, who, text, h, at, wf.released_count, REFUSED)
                return self._verdict(REFUSED, rid, ["identical_pending"], qs)
            if mode == "same":
                return self._verdict(PENDING, twin.id, ["identical_pending"], qs)
        if reasons:  # only undecided reasons
            possible = (REFUSED, outcome) if outcome else (REFUSED, ACCEPTED, PENDING)
            self.releases[rid] = _Rel(rid, workflow, who, text, h, at, wf.released_count, UNKNOWN, tuple(qs))
            if ACCEPTED in possible:
                wf.unknown = tuple(dict.fromkeys(qs))
            return self._verdict(UNDETERMINED, rid, reasons, qs, possible)
        if outcome is None:
            self.releases[rid] = _Rel(rid, workflow, who, text, h, at, wf.released_count, UNKNOWN, tuple(qs))
            wf.unknown = tuple(dict.fromkeys(qs))
            return self._verdict(UNDETERMINED, rid, ["whitespace_inside_values"], qs, (ACCEPTED, PENDING))
        if outcome == ACCEPTED:
            if any(r.workflow == workflow and r.status == PENDING for r in self.releases.values()):
                qs.append("Q15")
            self.releases[rid] = _Rel(rid, workflow, who, text, h, at, wf.released_count, ACCEPTED)
            self._put_in_force(wf, text, h)
            return self._verdict(ACCEPTED, rid, ["comments_or_white_space_only"], qs)
        # pending
        older = [r for r in self.releases.values() if r.workflow == workflow and r.status == PENDING]
        if older:
            qs.append("Q3")
            if self.assume.new_pending_ends_older:
                for r in older:
                    r.status = EXPIRED
        self.releases[rid] = _Rel(rid, workflow, who, text, h, at, wf.released_count, PENDING)
        return self._verdict(PENDING, rid, ["first_release"] if wf.in_force is None else ["rules_change"], qs)

    def _put_in_force(self, wf: _Workflow, text: str, h: str) -> None:
        wf.in_force, wf.digest = text, h
        wf.released.append(h)
        wf.released_count += 1

    # Approve (the specification)
    def _approve(self, s: Approve, wf: _Workflow) -> Verdict:
        rel = self.releases.get(s.release) if s.release is not None else None
        if rel is not None and rel.workflow != s.workflow:
            rel = None  # a release of another workflow is not there for this one
        refusals = []
        if not (wf.submitted or wf.digest):
            refusals.append("unknown_workflow")
        if rel is None:
            refusals.append("release_not_there")
        if s.who not in self.known or s.who not in self.approve_rights:
            refusals.append("no_right_to_approve")
        if rel is not None and s.who == rel.who:
            refusals.append("same_person")
        if not s.digest:
            refusals.append("digest_missing")
        elif rel is not None and s.digest != rel.digest:
            refusals.append("digest_other")
        if rel is None:
            return self._verdict(REFUSED, s.release, refusals)
        if rel.status == UNKNOWN or wf.unknown:
            return self._verdict(UNDETERMINED, rel.id, ["follows_an_undetermined_step"], rel.questions + wf.unknown,
                                 (REFUSED, EXPIRED, ACCEPTED))
        qs: list[str] = []
        # why the release would be expired
        expiry: list[str] = []
        undecided_expiry: list[str] = []
        if rel.status in (ACCEPTED, REFUSED, EXPIRED):
            # the specification, Approve: "an approval of a release already approved or expired is refused"
            mode = self.assume.approve_not_pending
            if mode is None:
                qs.append("Q5")
            if mode is None:
                return self._verdict(UNDETERMINED, rel.id, [f"release_{rel.status}"] + refusals, qs, (REFUSED, EXPIRED))
            (refusals if mode == "refused" else expiry).append(f"release_{rel.status}")
        life = self.assume.pending_lifetime
        if rel.status == PENDING and life is None:
            qs.append("Q1")  # the limit, when the setting leaves it open; the specification, Approve, gives 24 h
        if life is not None and rel.status == PENDING:
            late = s.at - rel.at
            if late > life:
                expiry.append("time_limit")
            elif late == life:
                if self.assume.at_limit_expired is None:
                    undecided_expiry.append("?time_limit_exactly")
                elif self.assume.at_limit_expired:
                    expiry.append("time_limit")
        if rel.status == PENDING and wf.released_count != rel.released_count:
            expiry.append("another_version_released")  # "no other version of w was released since"
        if rel.status == PENDING and not expiry:
            new = _parse(rel.text)
            old = _parse(wf.in_force) if wf.in_force is not None else None
            r1, q1 = release_check(old, new, wf.docs, self.assume)
            r2, _ = missing_documents(wf.docs, wf.repository, True, self.assume)
            qs += list(q1)
            if rel.who not in self.known or rel.who not in self.release_rights:
                r1.append("releaser_without_right")
            for r in r1 + r2:
                (undecided_expiry if r.startswith("?") else expiry).append(f"check:{r}")
        if refusals:
            if not expiry and not undecided_expiry:
                return self._verdict(REFUSED, rel.id, refusals, qs)
            if self.assume.refusal_before_expiry is not True:
                qs.append("Q4")
            if self.assume.refusal_before_expiry is True:  # the release stays pending
                return self._verdict(REFUSED, rel.id, refusals, qs)
            if self.assume.refusal_before_expiry is False and expiry:
                if rel.status == PENDING:
                    rel.status = EXPIRED
                return self._verdict(EXPIRED, rel.id, expiry, qs)
            if rel.status == PENDING:
                rel.status, rel.questions = UNKNOWN, tuple(dict.fromkeys(qs))  # pending or expired
            return self._verdict(UNDETERMINED, rel.id, refusals + expiry + undecided_expiry, qs, (REFUSED, EXPIRED))
        if expiry:
            if rel.status == PENDING:
                rel.status = EXPIRED
            return self._verdict(EXPIRED, rel.id, expiry, qs)
        if undecided_expiry:
            rel.status, rel.questions = UNKNOWN, tuple(dict.fromkeys(qs))
            wf.unknown = rel.questions
            return self._verdict(UNDETERMINED, rel.id, undecided_expiry, qs, (EXPIRED, ACCEPTED))
        rel.status = ACCEPTED
        self._put_in_force(wf, rel.text, rel.digest)
        return self._verdict(ACCEPTED, rel.id, [], qs)

    # Rollback (the specification, Rollback: "Release of any earlier version of w that the system holds (every version submitted is kept, released or
    # not), named by its digest. A rollback to the version in force is refused." "As Release and Approve.")
    def _rollback(self, s: Rollback, wf: _Workflow) -> Verdict:
        rid = s.id or f"r{self.count}"
        target = wf.submitted.get(s.digest)

        def unsure(reason, qs, possible):
            if target is not None and PENDING in possible:  # it may have been kept as pending: an approval of it is undetermined
                self.releases[rid] = _Rel(rid, s.workflow, s.who, target, s.digest, s.at, wf.released_count, UNKNOWN, tuple(qs))
            return self._verdict(UNDETERMINED, rid, [reason], qs, possible)

        if s.who not in self.known or s.who not in self.release_rights:
            return self._verdict(REFUSED, rid, ["no_right_to_release"])
        if wf.unknown:
            return unsure("rules_in_force_unknown", wf.unknown, (REFUSED, PENDING, ACCEPTED))
        qs: list[str] = []
        if s.digest == wf.digest:
            mode = self.assume.rollback_current
            if mode is None:
                qs.append("Q11")
            if mode is None:
                return self._verdict(UNDETERMINED, rid, ["rollback_to_version_in_force"], qs, (ACCEPTED, REFUSED))
            if mode == "refused":
                return self._verdict(REFUSED, rid, ["rollback_to_version_in_force"], qs)
            return self._release(s.who, s.workflow, wf.in_force, s.at, rid, None, wf, tuple(qs), in_force_taken=True)
        if s.digest in wf.released:
            previous = wf.released[-2] if len(wf.released) >= 2 else None
            if s.digest != previous:
                if self.assume.rollback_any_earlier is None:
                    qs.append("Q10")
                    return unsure("rollback_beyond_previous", qs, (REFUSED, PENDING))
                if not self.assume.rollback_any_earlier:
                    return self._verdict(REFUSED, rid, ["rollback_beyond_previous"], qs)
            return self._release(s.who, s.workflow, wf.submitted[s.digest], s.at, rid, None, wf, tuple(qs))
        if s.digest in wf.submitted:
            if self.assume.rollback_unreleased is None:
                qs.append("Q10")
                return unsure("rollback_to_unreleased_text", qs, (REFUSED, PENDING))
            if not self.assume.rollback_unreleased:
                return self._verdict(REFUSED, rid, ["rollback_to_unreleased_text"], qs)
            return self._release(s.who, s.workflow, wf.submitted[s.digest], s.at, rid, None, wf, tuple(qs))
        return self._verdict(REFUSED, rid, ["no_such_version"])


# ── widening, for the reasons a release is pending (the specification: "widens access (a gain, a newer version, a new action, or a way out of a final state)") ──


def widening(old_text: str, new_text: str, docs: Iterable, people: Iterable[str]) -> list[str]:
    """What a new version widens for documents of this oracle (oracle/doc.py), each read under the old and the new version: a person who
    gains opening or finding, a newer version opened or found, an action a person gains (the guard holds up to the input), and a state with
    no action that gains one. Information only: every rule change is pending whether or not it widens (the specification), so the status never rests
    on it."""
    import copy

    old, new = _parse(old_text), _parse(new_text)
    out: list[str] = []
    for state in old.states:
        if not old.actions(state) and state in new.states and new.actions(state):
            out.append(f"way_out:{state}")
    blocking = ("not_permitted", "not_accepted", "not_applicable", "event_only")
    for d in docs:
        a, b = copy.copy(d), copy.copy(d)
        a.policy, b.policy = old, new
        for p in people:
            for find in (False, True):
                va, vb = a.access(p, find), b.access(p, find)
                kind = "find" if find else "open"
                if va is None and vb is not None:
                    out.append(f"gain_{kind}:{d.id}:{p}")
                elif va is not None and vb is not None and vb > va:
                    out.append(f"newer_{kind}:{d.id}:{p}")
            if b.state in new.states:
                acts_a = {x for x in old.actions(a.state) if a.decide(p, x).reason not in blocking} if a.state in old.states else set()
                acts_b = {x for x in new.actions(b.state) if b.decide(p, x).reason not in blocking}
                out += [f"new_action:{d.id}:{p}:{x}" for x in sorted(acts_b - acts_a)]
    return out
