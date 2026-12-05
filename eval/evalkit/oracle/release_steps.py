"""Release and approval steps next to other steps: a step that lands between a release's check and its commit, the host's grant of the
rights to release and to approve, a dry run, an outside event, and a store whose rules or release log differ from those released.

Sources, and nothing else: the workflow language reference (workflows/language_reference.txt); the specification (row Rt, rows Event, Release, Approve, Rollback, Grant rights, Dry run, and its
closing lines); and the rest of this oracle (releases.py for the release rules, doc.py for
documents, who.py for who-terms). It imports nothing from `docflow`.

The closing lines of the specification: "Each step is applied as a whole while no read request is being answered, and each read request is
answered in one state σ; when two steps overlap, the result is that of one of their two serial orders. ... While the rules or the release log
stored in the repository differ from those released, every step that writes to the repository (Create, Move, Pending, Upload, Event, Person
change, Invite, Release, Approve and Rollback) is refused (σ′ = σ) until the stored rules and log again equal those released". So when another step
lands between an engine's check and its commit, the outcome must be that of one of the two serial orders (`serial_orders`, `conforms`); a
mix, checked in one σ and committed in another, matches neither. The specification adds: "An overlapping Release or Approve is decided in the state
in which it takes effect: if the person taking the step has lost the right to take it before then, the step is refused; if, for an
approval, the releaser has lost the right to release, the release expires, as the Approve row states." So for an overlapping
Release, Approve or Rollback (the specification, Rollback: "As Release and Approve") only the order in which the other step comes first is a
result; `either_order` still gives both orders.

What the commit of an approval must read again, in the σ it commits in (the specification, Approve: "W′ expires unless r is still covered by Rt_rel,
no other version of w was released since (a newer pending release does not count), the release was made no more than 24 hours ago, and the
premises of Release hold again in the current σ"; Release: "if r is not covered by Rt_rel, if the system does not hold every document of w
that the repository holds, or if some document d under w has state(h(d)) outside the states of W′, a value in cho(h(d)) that W′ does not
declare (in attributes or as an option of choose) or allow, or pend(h(d), a) not empty for an action a that W′ removes or defines differently in that state"):
  - that the approver r′ is covered by Rt_app, and the releaser r still by Rt_rel (read at each step, the specification, Rt);
  - that no other version of w was released since the release was made;
  - the time since the release (24 hours);
  - for every document of w: its state, the values of cho(h), and pend(h, a) for each action a W′ removes or changes;
  - that the system holds every document of w the repository holds.
A document's version number is in none of these premises; an upload matters through pend (the specification, Upload: "pend(h′, a) is empty for
every a").

Where the sources are silent, the reading taken is stated in `QUESTIONS`; these readings are the defaults of `StepAssumptions`. Setting a
field to None reopens the question (undetermined answers), for testing.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Iterable

from . import who as W
from .doc import Decision, Doc, Person
from .releases import (
    ACCEPTED, EXPIRED, PENDING, REFUSED, UNDETERMINED, UNKNOWN, Approve, Assumptions, DocView, Release, ReleaseOracle, Rollback, Verdict,
    _parse, widening,
)

# Questions of these steps, and the sentence that answers each or, where no sentence does, the reading taken here.
QUESTIONS = {
    "RS1": "serial order of overlapping steps. The specification: 'the result is that of one of their two serial orders' (either order); the "
           "specification: 'An overlapping Release or Approve is decided in the state in which it takes effect: if the person taking the step has lost "
           "the right to take it before then, the step is refused; if, for an approval, the releaser has lost the right to release, the "
           "release expires, as the Approve row states' (only the other step first, for a Release, Approve or Rollback)",
    "RS2": "how the rights are given. The specification, Rt: the host's lists, as who-terms, 'Read at each step'; the specification, Grant rights: 'The host replaces Rt by a new grant'",
    "RS3": "a grant that is missing, covers people only through a document, or names an unknown address: refused, σ′ = σ; an empty grant "
           "leaves nobody holding the right (the specification, Grant rights)",
    "RS4": "a dry run. The specification, Dry run: 'σ′ = σ'; status and reasons the step would receive, and who gains or loses opening, finding or "
           "an action",
    "RS5": "rules or release log stored in the repository differing from those released: every step that writes to the repository is "
           "refused (the specification, closing lines; taken here: the whole store, whichever workflow diverged)",
    "RS6": "the reason name of a refused event (taken here: the status is compared, not the reason)",
    "RS7": "which who-terms 'cover people only through a document'. Answered by the specification, Grant rights: 'author, invited, unit, assigned, "
           "same, public, role or organization'; 'in a grant, anyone and everyone cover every known person, and org_admin the organization's "
           "administrators'",
    "RS8": "whether a grant with one list left out is 'missing'. Answered by the specification, Grant rights: 'The grant is refused if either list is missing'",
    "RS11": "a grant whose term covers no known person now (a group with no members). Taken here: the grant is taken; the term is read at each step",
    "RS9": "which steps 'write to the repository'. Answered by the specification, closing lines: '(Create, Move, Pending, Upload, Event, Person "
           "change, Invite, Release, Approve and Rollback)'; a grant of rights is not named",
    "RS10": "how a divergence ends. Answered by the specification, closing lines: only when the stored rules and log equal those released again",
}


@dataclass(frozen=True)
class StepAssumptions:
    """The readings taken where the sources are silent (`QUESTIONS`), as defaults. None reopens the question (undetermined answers), for testing."""

    bad_grant: str | None = "refused"  # RS3: refused, σ′ = σ; "accepted": the bad terms cover nobody; None: undetermined
    diverged: str | None = "refuse"  # RS5: every write of the whole store refused; "as_released": decided under Rel(w); None: undetermined


# The release oracle's defaults are the specification's answers (Q1, Q2, Q9, Q10).
TABLE_S2 = Assumptions()

# Who-terms that cover people only through a document (RS7). The specification, Grant rights: "The grant is refused ... if a term covers people only
# through a document (author, invited, unit, assigned, same, public, role or organization)". Exactly these eight.
THROUGH_A_DOCUMENT = {"author", "invited", "unit", "assigned", "same", "public", "role", "organization"}
# the specification, Grant rights: "in a grant, anyone and everyone cover every known person, and org_admin the organization's administrators".
EVERY_KNOWN_PERSON = {"anyone", "everyone"}
WORDS = EVERY_KNOWN_PERSON | {"org_admin"} | THROUGH_A_DOCUMENT


# ── steps ──


@dataclass(frozen=True)
class Act:
    """A person takes an action on a document (the specification, Move, Pending, Again, Refuse). `event` set: the host reports that outside event for
    the action (the specification, Event), and `who` is ignored."""

    who: str | None
    doc: str
    action: str
    input: dict = field(default_factory=dict, hash=False, compare=False)
    event: str | None = None


@dataclass(frozen=True)
class Rights:
    """The specification, Grant rights: "The host replaces Rt by a new grant." `release` and `approve` are Rt_rel and Rt_app, each a list of
    who-terms; None is a list left out (RS8). A bare string that is not a word of the language is short for `{user: <it>}`."""

    release: tuple | None = None
    approve: tuple | None = None


@dataclass(frozen=True)
class Reload:
    """What the repository stores for workflow w is read again: `digest`, the digest of the rules it holds (None: Rel(w)); `log`, the
    digests its release log records as released, oldest first (None: those released)."""

    workflow: str
    digest: str | None = None
    log: tuple | None = None


@dataclass(frozen=True)
class PersonChange:
    """The specification, Person change: "The host replaces the record of person p (organization, unit, positions, groups, attributes, or roles)."
    `record`: the fields of the record that change (org, unit, groups, positions, attrs, org_admin); `role`: the person's new role in the
    workspace of the world's documents (absent: unchanged; None: no role)."""

    person: str
    record: dict = field(default_factory=dict, hash=False, compare=False)
    role: Any = "unchanged"


@dataclass(frozen=True)
class Invite:
    """The specification, Invite: "The host opens d to person p." -> "inv′(d) = inv(d) ∪ {p}"."""

    doc: str
    person: str


@dataclass(frozen=True)
class Create:
    """The specification, Create: person `creator` creates document `doc` under workflow w for author `owner`, with slots `assign` and attributes
    `attrs`, in the world's workspace."""

    workflow: str
    doc: str
    owner: str
    creator: str | None = None
    assign: dict = field(default_factory=dict, hash=False, compare=False)
    attrs: dict = field(default_factory=dict, hash=False, compare=False)


@dataclass(frozen=True)
class Diverged:
    """The rules (`kind` "rules") or the release log (`kind` "log") stored in the repository for workflow w differ from those released."""

    workflow: str
    kind: str = "rules"


# the specification, closing lines: "every step that writes to the repository (Create, Move, Pending, Upload, Event, Person change, Invite, Release,
# Approve and Rollback) is refused (σ′ = σ)". Act is Move, Pending, Upload and Event; a grant of rights is not named.
WRITES = (Release, Approve, Rollback, Act, Create, Invite, PersonChange)


@dataclass(frozen=True)
class Stored:
    """What the repository holds for one workflow at a start: the released version (its digest; None: none) and the digests its release log
    records as released, oldest first."""

    released: str | None
    log_released: tuple = ()


def start_problems(stored: dict) -> list[str]:
    """The specification, closing lines: "the system does not start from a repository whose released version is not the last one its
    release log records as released." A workflow with no release and nothing recorded as released starts."""
    out = []
    for w, s in sorted(stored.items()):
        last = s.log_released[-1] if s.log_released else None
        if s.released != last:
            out.append(f"released_not_last_in_log:{w}")
    return out


@dataclass(frozen=True)
class Answer:
    """The oracle's answer to one step: its status (accepted, pending, refused, expired, undetermined), the reasons, the open questions it
    rests on, and for undetermined the statuses the readings give. `verdict` is the release oracle's verdict of a release step."""

    status: str
    reasons: tuple = ()
    questions: tuple = ()
    possible: tuple = ()
    verdict: Verdict | None = None


@dataclass(frozen=True)
class Outcome:
    order: str  # "between_first" or "step_first"
    answers: tuple  # the answers of the two steps, in the order they were applied
    state: dict  # `ReleaseWorld.snapshot()` after both


@dataclass(frozen=True)
class DryRun:
    """The specification, Dry run: "σ′ = σ. The report gives the status and reasons that the step itself would receive, and its impact as in the
    impact report ...: for each document and person, who gains or loses opening and finding, whose version or guidance changes, who
    gains or loses an action, and which states get a way out." Of this impact, `impact` gives who gains or loses opening, finding or an
    action; whose version or guidance changes and which states get a way out are not computed here. The impact entries are `gain_open`, `gain_find`, `new_action`
    (releases.widening) and `lose_open`, `lose_find`, `lose_action`, each with the document and the person."""

    answer: Answer
    impact: tuple = ()


# ── who holds a right ──


def _term(t: Any) -> Any:
    return {"user": t} if isinstance(t, str) and t not in WORDS else t


def _addresses(person_id: str) -> set[str]:
    return {person_id, f"{person_id}@example.test"}  # the addresses who.py reads for a `user` term


def grant_problems(terms: Iterable, known: Iterable[str]) -> list[str]:
    """The specification, Grant rights: "The grant is refused ... if a term covers people only through a document (author, invited, unit, assigned,
    same, public, role or organization), or if a user term names the address of no known person"."""
    out: list[str] = []
    addresses = set().union(*(_addresses(p) for p in known)) if known else set()

    def walk(t: Any) -> None:
        t = _term(t)
        if isinstance(t, list):
            for x in t:
                walk(x)
        elif isinstance(t, str):
            if t in THROUGH_A_DOCUMENT:
                out.append(f"covers_through_a_document:{t}")
        elif isinstance(t, dict) and len(t) == 1:
            ((kind, value),) = t.items()
            if kind == "all":
                for x in value:
                    walk(x)
            elif kind in THROUGH_A_DOCUMENT:
                out.append(f"covers_through_a_document:{kind}")
            elif kind == "user":
                for a in value if isinstance(value, list) else [value]:
                    if a not in addresses:
                        out.append(f"unknown_address:{a}")
            elif kind not in ("group", "position", "attr"):
                out.append(f"not_a_who_term:{kind}")
        else:
            out.append(f"not_a_who_term:{t!r}")

    for t in terms:
        walk(t)
    return out


def covered(terms: Iterable, person: Person, org: str | None = None) -> bool:
    """Whether a grant's who-terms cover a known person, read from the person's record now (the specification, Rt: "Read at each step").

    The specification, Grant rights: "in a grant, anyone and everyone cover every known person, and org_admin the organization's administrators".
    The language reference, `org_admin`: "an admin of the organization". With no document, the person's record says it: they are an
    administrator (`org_admin`) of an organization, and that organization is `org`, the organization of the host's workspace, when the
    caller knows it (None: any organization the record names)."""

    def one(t: Any) -> bool:
        t = _term(t)
        if isinstance(t, str) and t in EVERY_KNOWN_PERSON:
            return True
        if t == "org_admin":
            return bool(person.org_admin) and person.org is not None and (org is None or person.org == org)
        if isinstance(t, list):
            return any(one(x) for x in t)
        if isinstance(t, dict) and set(t) == {"all"}:
            return all(one(x) for x in t["all"])
        if isinstance(t, dict) and len(t) == 1 and next(iter(t)) in ("user", "group", "position", "attr"):
            return W.covers(t, person, None, "act")  # these read the person only
        return False  # a term through a document covers nobody without one

    return any(one(t) for t in terms)


# ── the world ──


class ReleaseWorld:
    """The release oracle (releases.py), the documents of each workflow (doc.py) and Rt, together: a release is checked on the documents as
    they are, every document reads under Rel(w) (the specification, Approve: "Rel′(w) = W′, in one step for every document under w. h(d) is
    unchanged for every d"), and Rt is read at each step.

    `release_rights` and `approve_rights` are the first grant (person ids, short for `user` terms); the default, none, is the specification's
    "nobody holds either right until the host grants it". `directory` holds the records of the known people (Dir) for `group`, `position` and
    `attr` terms; a known person without a record has none of these."""

    def __init__(self, known: Iterable[str], release_rights: Iterable = (), approve_rights: Iterable = (),
                 assume: Assumptions = TABLE_S2, step_assume: StepAssumptions = StepAssumptions(), directory: dict | None = None) -> None:
        self.releases = ReleaseOracle(known, (), (), assume)
        self.step_assume = step_assume
        self.directory = directory if directory is not None else {}
        self.cast = None  # the record of the people the documents are made with (set by `add`, or given for `Create`)
        self.workspace, self.workspace_org = {}, None
        self.rt: tuple = (tuple(release_rights), tuple(approve_rights))
        self.docs: dict[str, Doc] = {}
        self.workflow_of: dict[str, str] = {}
        self.repository: dict[str, frozenset] = {}
        self.diverged: dict[str, str] = {}  # workflow -> "log" or "rules"
        self.rights_open: tuple = ()  # questions, while a grant is undetermined (bad_grant=None)
        self._other_rt: tuple | None = None
        self.serving = True  # False after a refused start: nothing is served, every step is refused
        self._read_rights()

    # setting up
    def add(self, workflow: str, doc: Doc) -> None:
        """A document of workflow w, created under Rel(w) (the specification, Create: "The first release of w is approved")."""
        assert self.releases.can_create(workflow), "Create: the first release of w is approved"
        doc.policy = _parse(self.releases.text_in_force(workflow))
        if self.cast is None:
            self.cast, self.workspace, self.workspace_org = doc.cast, doc.workspace, doc.workspace_org
        self.docs[doc.id] = doc
        self.workflow_of[doc.id] = workflow

    def set_repository(self, workflow: str, ids: Iterable[str]) -> None:
        self.repository[workflow] = frozenset(ids)

    # reading
    def person(self, pid: str) -> Person:
        """Dir(p): the directory's record, else the documents' record of that person, else a record with nothing in it."""
        cast = self._cast()
        return self.directory.get(pid) or (cast.get(pid) if cast is not None else None) or Person(pid)

    def _cast(self):
        return next(iter(self.docs.values())).cast if self.docs else self.cast

    def holders(self, terms: Iterable) -> set[str]:
        return {p for p in self.releases.known if covered(terms, self.person(p), self.workspace_org)}

    def _read_rights(self) -> None:
        """Rt read at this step: the release oracle's lists are the known people the terms cover now."""
        self.releases.release_rights, self.releases.approve_rights = self.holders(self.rt[0]), self.holders(self.rt[1])

    def views(self, workflow: str) -> tuple:
        return tuple(DocView.from_oracle(d) for i, d in sorted(self.docs.items()) if self.workflow_of[i] == workflow)

    def snapshot(self) -> dict:
        """What a step can change, for comparing two worlds: the digest in force of each workflow, the status of each release, the history of
        each document and the digest of the rules it reads under, Rt (as given, and the people it covers now), and the diverged workflows."""
        o = self.releases
        return {
            "in_force": o.in_force(),
            "releases": {r.id: r.status for r in o.releases.values()},
            "docs": {i: tuple(d.entries) for i, d in sorted(self.docs.items())},
            "rules_of_doc": {i: o.in_force().get(self.workflow_of[i]) for i in sorted(self.docs)},
            "rights": (tuple(sorted(self.holders(self.rt[0]))), tuple(sorted(self.holders(self.rt[1])))),
            "rt": repr(self.rt),
            "diverged": dict(self.diverged),
        }

    # stepping
    def run(self, steps: Iterable) -> list[Answer]:
        return [self.step(s) for s in steps]

    def stored(self) -> dict:
        """The repository as this world would leave it: for each workflow, the released version and the versions its log records as released."""
        return {w: Stored(s.digest, tuple(s.released)) for w, s in sorted(self.releases.workflows.items())}

    def start(self, stored: dict | None = None) -> Answer:
        """A start (a restart) from what the repository holds (default: `stored()`). Refused when a workflow's released version is not the
        last its release log records as released; then nothing is served (`open` gives none) and every step is refused."""
        problems = start_problems(self.stored() if stored is None else stored)
        self.serving = not problems
        return Answer(REFUSED, tuple(problems)) if problems else Answer(ACCEPTED, ("started",))

    def open(self, person: str, doc: str, find: bool = False) -> int | None:
        """The version a person opens (or a search shows them) now; none when nothing is served."""
        d = self.docs.get(doc)
        if not self.serving or d is None:
            return None
        return d.access(person, find)

    def step(self, s: Any) -> Answer:
        if not self.serving:
            return Answer(REFUSED, ("not_started",))
        if isinstance(s, Rights):
            return self._rights(s)
        if isinstance(s, Reload):
            return self._reload(s)
        if isinstance(s, Diverged):
            self.diverged[s.workflow] = s.kind
            return Answer(ACCEPTED, (f"store_diverged:{s.kind}",))
        if self.diverged and isinstance(s, WRITES):
            return self._diverged(s)
        if self.rights_open and isinstance(s, (Release, Approve, Rollback)):
            return self._rights_unknown(s)
        if isinstance(s, (Release, Approve, Rollback)):
            return self._release_step(s)
        if isinstance(s, Act):
            return self._act(s)
        if isinstance(s, PersonChange):
            return self._person_change(s)
        if isinstance(s, Invite):
            return self._invite(s)
        if isinstance(s, Create):
            return self._create(s)
        raise TypeError(s)

    def _release_step(self, s) -> Answer:
        self._read_rights()
        w = s.workflow
        s = _with(s, docs=self.views(w), repository=self.repository.get(w))
        v = self.releases.step(s)
        if v.status == ACCEPTED:
            self._follow(w)
        return Answer(v.status, v.reasons, v.questions, v.possible, v)

    def _follow(self, workflow: str) -> None:
        """Every document of w reads under the text in force, in the same step; its history is unchanged."""
        text = self.releases.text_in_force(workflow)
        new = _parse(text) if text is not None else None
        for i, d in self.docs.items():
            if self.workflow_of[i] == workflow and new is not None:
                d.policy = new

    def _act(self, s: Act) -> Answer:
        """The specification, Move, Pending, Again and Refuse; and Event: "As Move or Refuse, with the author as requester and the check of who may act
        (by) replaced by: a is declared for e. ... A refused event is logged by the host, not in h." A refused step leaves σ unchanged."""
        d = self.docs.get(s.doc)
        if d is None:
            return Answer(REFUSED, ("no_such_document",))
        before = list(d.entries)
        got: Decision = d.apply(None, s.action, s.input, event=s.event) if s.event is not None else d.apply(s.who, s.action, s.input)
        if not got.allowed:
            assert d.entries == before, "Refuse: σ′ = σ"
            return Answer(REFUSED, (got.reason,))  # RS6: the status is compared, not the reason
        return Answer(ACCEPTED)

    # Person change, Invite, Create (the specification)
    def _person_change(self, s: PersonChange) -> Answer:
        """The specification, Person change: "Dir′ is Dir with the new record for p. ... Later requests read Dir′ ... need(σ′, d, a) is counted again";
        the reference: "every document whose people's parts of an action are being collected in the round is counted again". Rt is read
        from Dir′ at the next step (the specification, Rt: "Read at each step")."""
        from dataclasses import replace

        norm = {"groups": lambda v: tuple(g.lower() for g in v), "positions": lambda v: tuple(x.lower() for x in v)}
        record = {k: norm.get(k, lambda v: v)(v) for k, v in s.record.items()}
        if s.person in self.directory:
            self.directory[s.person] = replace(self.directory[s.person], **record)
        cast = self._cast()
        first = next(iter(self.docs.values()), None)
        if cast is not None and s.person in cast:
            if first is not None:
                first.move(s.person, **record)  # changes the shared record and counts every document again
            else:
                cast[s.person] = replace(cast[s.person], **record)
        elif s.person not in self.directory:
            self.directory[s.person] = replace(Person(s.person), **record)
        if s.role != "unchanged" and first is not None:
            members = dict(first.workspace.get("members") or {})
            if s.role is None:
                members.pop(s.person, None)
            else:
                members[s.person] = s.role
            first.set_workspace(members, first.workspace.get("group_roles"))  # every document of the workspace, counted again
            self.workspace = first.workspace
        return Answer(ACCEPTED, ("person_changed",))

    def _invite(self, s: Invite) -> Answer:
        """The specification, Invite: "inv′(d) = inv(d) ∪ {p}"."""
        d = self.docs.get(s.doc)
        if d is None:
            return Answer(REFUSED, ("no_such_document",))
        d.invited.add(s.person)
        return Answer(ACCEPTED, ("invited",))

    def _create(self, s: Create) -> Answer:
        """The specification, Create: "The first release of w is approved; ... C covers p ...; x gives exactly the slots and attributes C asks for".
        The document is made under Rel(w) with the world's record of people and workspace."""
        if not self.releases.can_create(s.workflow):
            return Answer(REFUSED, ("no_release",))
        if s.doc in self.docs:
            return Answer(REFUSED, ("document_exists",))
        made = Doc.create(_parse(self.releases.text_in_force(s.workflow)), self._cast(), self.workspace, self.workspace_org, s.doc, s.owner,
                          s.creator, dict(s.assign), dict(s.attrs))
        if isinstance(made, Decision):
            return Answer(REFUSED, (made.reason,))
        self.add(s.workflow, made)
        return Answer(ACCEPTED, ("created",))

    # Grant rights (the specification)
    def _rights(self, s: Rights) -> Answer:
        """The specification, Grant rights: "The host replaces Rt by a new grant. The grant is refused if either list is missing, if a term covers
        people only through a document (author, invited, unit, assigned, same, public, role or organization), or if a user term names the
        address of no known person; in a grant, anyone and everyone cover every known person, and org_admin the organization's
        administrators. Refused: σ′ = σ. Otherwise Rt′ is the new grant; its terms are read at each later step, ... and an empty grant leaves
        nobody holding the right." """
        if s.release is None or s.approve is None:
            return Answer(REFUSED, ("grant_missing",))  # RS8: a list left out is a grant missing
        new = (tuple(s.release), tuple(s.approve))
        reasons = tuple(grant_problems(new[0] + new[1], self.releases.known))
        if not reasons:
            self.rt, self.rights_open, self._other_rt = new, (), None
            self._read_rights()
            return Answer(ACCEPTED, ("rights_changed",) if any(new) else ("nobody_holds_the_rights",))
        mode = self.step_assume.bad_grant
        if mode == "refused":
            return Answer(REFUSED, reasons)
        if mode == "accepted":  # testing only: the bad terms taken, covering nobody
            self.rt, self.rights_open, self._other_rt = new, (), None
            self._read_rights()
            return Answer(ACCEPTED, reasons, ("RS3",))
        # reopened (bad_grant=None): keep Rt, remember the other reading; release steps are undetermined where the readings differ
        self.rights_open, self._other_rt = ("RS3",), new
        return Answer(UNDETERMINED, reasons, ("RS3",), (REFUSED, ACCEPTED))

    def _rights_unknown(self, s) -> Answer:
        """While a grant is undetermined, a release step is answered under both readings; where they agree that is the answer."""
        other = copy.deepcopy(self)
        other.rt, other.rights_open = other._other_rt, ()
        mine = copy.deepcopy(self)
        mine.rights_open = ()
        a, b = mine.step(s), other.step(s)
        if a.status == b.status and mine.snapshot()["in_force"] == other.snapshot()["in_force"]:
            questions, other_rt = self.rights_open, self._other_rt
            self.__dict__.update(mine.__dict__)
            self.rights_open, self._other_rt = questions, other_rt
            return Answer(a.status, a.reasons, tuple(dict.fromkeys(a.questions + self.rights_open)), (), a.verdict)
        return Answer(UNDETERMINED, a.reasons + b.reasons, tuple(dict.fromkeys(a.questions + b.questions + self.rights_open)),
                      tuple(dict.fromkeys((a.status, b.status))))

    # storage (RS5)
    def _reload(self, s: Reload) -> Answer:
        """Rules read again from storage. The specification: "A saved workflow file is only staged until it is released; a restart loads the released version, and the rules in force are checked against the released text before every write."
        Stored rules and log both equal to those released end a divergence (RS10); a difference in
        either starts one."""
        wf = self.releases.workflows.get(s.workflow)
        released_log = tuple(wf.released) if wf else ()
        rules_ok = s.digest is None or self.releases.in_force().get(s.workflow) == s.digest
        log_ok = s.log is None or tuple(s.log) == released_log
        if rules_ok and log_ok:  # RS10: a divergence ends only when the stored rules and log equal those released again
            if self.diverged.pop(s.workflow, None) is not None:
                return Answer(ACCEPTED, ("store_matches_again",))
            return Answer(ACCEPTED, ("same_rules",))
        self.diverged[s.workflow] = "rules" if not rules_ok else "log"
        return Answer(ACCEPTED, (f"store_diverged:{self.diverged[s.workflow]}",))

    def _diverged(self, s) -> Answer:
        """The specification, closing lines: "While the rules or the release log stored in the repository differ from those released, every step that
        writes to the repository (Create, Move, Pending, Upload, Event, Person change, Invite, Release, Approve and Rollback) is refused
        (σ′ = σ)". Every write of the whole store is refused, whichever workflow diverged (RS5)."""
        kinds = tuple(f"store_diverged:{w}:{k}" for w, k in sorted(self.diverged.items()))
        mode = self.step_assume.diverged
        if mode == "refuse":
            return Answer(REFUSED, kinds)
        shadow = copy.deepcopy(self)
        shadow.diverged = {}
        a = shadow.step(s)
        if mode == "as_released":  # testing only: decided under Rel(w), never under the rules storage holds
            kept = dict(self.diverged)
            self.__dict__.update(shadow.__dict__)
            self.diverged = kept
            return Answer(a.status, a.reasons, tuple(dict.fromkeys(a.questions + ("RS5",))), (), a.verdict)
        return Answer(UNDETERMINED, kinds + a.reasons, tuple(dict.fromkeys(a.questions + ("RS5",))), tuple(dict.fromkeys((REFUSED, a.status))))


def _with(s, **changes):
    from dataclasses import replace

    return replace(s, **changes)


# ── two steps whose check and commit overlap ──


# the specification, Rollback: "Release of any earlier version of w ... As Release and Approve."
DECIDED_WHERE_IT_TAKES_EFFECT = (Release, Approve, Rollback)


def either_order(world: ReleaseWorld, step: Any, between: Any) -> list[Outcome]:
    """Both serial orders of two overlapping steps: `between` first and then `step`, or `step` first and then `between`. The world is
    unchanged. Which of them are results is `serial_orders`."""
    out = []
    for order, seq in (("between_first", (between, step)), ("step_first", (step, between))):
        w = copy.deepcopy(world)
        answers = tuple(w.step(x) for x in seq)
        out.append(Outcome(order, answers, w.snapshot()))
    return out


def serial_orders(world: ReleaseWorld, step: Any, between: Any) -> list[Outcome]:
    """The results allowed when `between` lands between the check and the commit of `step`. The specification, closing lines: "when two steps
    overlap, the result is that of one of their two serial orders. An overlapping Release or Approve is decided in the state in which it
    takes effect: if the person taking the step has lost the right to take it before then, the step is refused; if, for an approval, the
    releaser has lost the right to release, the release expires, as the Approve row states." For a Release, Approve or Rollback
    `step`, the state in which it takes effect is the one after `between`: only the order `between_first`. For every other step, either
    order. The world is unchanged."""
    outs = either_order(world, step, between)
    if isinstance(step, DECIDED_WHERE_IT_TAKES_EFFECT):
        return [o for o in outs if o.order == "between_first"]
    return outs


def conforms(world: ReleaseWorld, step: Any, between: Any, observed: dict) -> bool:
    """Whether a state observed after the two steps (in the form of `ReleaseWorld.snapshot()`) is the state of a result `serial_orders`
    allows."""
    return any(o.state == observed for o in serial_orders(world, step, between))


# ── dry run ──


def impact(old_text: str, new_text: str, docs: Iterable[Doc], people: Iterable[str]) -> tuple:
    """Who gains or loses opening, finding or an action, per document and person, when `new_text` replaces `old_text` (of the impact the specification,
    Dry run, names, these three kinds only)."""
    docs, people = list(docs), list(people)
    keep = ("gain_open:", "gain_find:", "new_action:")
    gains = [x for x in widening(old_text, new_text, [copy.copy(d) for d in docs], people) if x.startswith(keep)]
    lost = {"gain_open:": "lose_open:", "gain_find:": "lose_find:", "new_action:": "lose_action:"}
    losses = [lost[k] + x[len(k):] for x in widening(new_text, old_text, [copy.copy(d) for d in docs], people) for k in keep if x.startswith(k)]
    return tuple(gains + losses)


def dry_run(world: ReleaseWorld, step: Any, people: Iterable[str] = ()) -> DryRun:
    """The specification, Dry run: "A Release, Approve or Rollback requested as a preview." "σ′ = σ. The report gives the status and reasons that the
    step itself would receive, and its impact as in the impact report ...: for each document and person, who gains or loses opening
    and finding, whose version or guidance changes, who gains or loses an action, and which states get a way out." Of this impact, the report
    here gives who gains or loses opening, finding or an action (`impact`). The impact is
    read against Rel(w), on the documents of the workflow now, for a step that would put a text in force or keep it pending."""
    trial = copy.deepcopy(world)
    a = trial.step(step)
    out: tuple = ()
    if isinstance(step, (Release, Approve, Rollback)) and a.status in (ACCEPTED, PENDING):
        old = world.releases.text_in_force(step.workflow)
        if isinstance(step, Approve):
            rel = world.releases.releases.get(step.release)
            new = rel.text if rel is not None else None
        elif isinstance(step, Rollback):
            new = world.releases.workflows[step.workflow].submitted.get(step.digest)
        else:
            new = step.text
        if old is not None and new is not None and _parse(new) is not None:
            out = impact(old, new, [d for i, d in sorted(world.docs.items()) if world.workflow_of[i] == step.workflow], people)
    return DryRun(Answer(a.status, a.reasons, a.questions, a.possible, a.verdict), out)


__all__ = ["Act", "Answer", "Create", "Diverged", "DryRun", "Invite", "Outcome", "PersonChange", "QUESTIONS", "Reload", "ReleaseWorld", "Rights", "StepAssumptions", "Stored",
           "TABLE_S2", "conforms", "covered", "dry_run", "either_order", "grant_problems", "impact", "serial_orders", "start_problems", "ACCEPTED", "PENDING", "REFUSED", "EXPIRED",
           "UNDETERMINED", "UNKNOWN"]
