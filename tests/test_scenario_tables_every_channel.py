"""Every handwritten access table of the scenarios, checked on the channels `scenario.Runner` does not ask: search by meaning, hybrid search, and
the agent's list, open and search tools.

A scenario runs through the same steps as in `test_scenarios.py`. What is expected comes from the table alone (its letters, `find`, `versions`
and `guidance`); neither the engine nor the oracle is asked for it. The tables hold no answer for a request that names a version, so none is made.

Every version has one passage, with a token and a direction (an axis of the vector space) no other version has. A corpus never holds more passages
than a search may return or a hybrid search fuses, so no document is missing because of its rank. The control shows the rest: with every person
served one chosen version of the document, each channel returns it (a search returns it first), so a refused document is one that would be found.

What is checked, per kind:
    access     a document the table allows is in the answers, one it refuses is not
    version    the version the table states, and no other (a search for it returns it first)
    guidance   the guidance the table states, on every row of the document
    token      the words of a refused document's passages are nowhere in any answer, under any id
    words      hybrid search, asked for the words of a version in the direction farthest from it: the words list must bring it
    direction  hybrid search, asked in the direction of a version with words of no passage: the meaning list must bring it
    row        every row is a document and a version the steps made, with that version's text; no row comes twice in an answer, and a person
               gets one version of a document in all the answers of a channel
    control    without the access decision, the channel returns the version
    missing    the open tool answers a document that does not exist with `not_found`
    asked      the requests made (the control's aside)
"""

import array
import re
from collections import Counter
from pathlib import Path

import pytest
import yaml

from docflow.access_control import enforcement
from docflow.agent_harness import tool_controller
from docflow.document_service.retrieve import HYBRID_DEPTH
from docflow.document_service.service import DocumentService
from docflow.stores.search_index import DIMS, Corpus
from docflow.stores.workflow_definitions import _Loader
from docflow.support import scenario

ROOT = Path(__file__).parent.parent
FILES = sorted((ROOT / "scenarios").glob("*.yml"))
LIMIT = enforcement.MAX_SEARCH_LIMIT
OPENS = ("tool_list", "tool_open")  # channels that answer as the table's letters; the others answer as its `find`
SEARCHES = ("semantic", "hybrid", "tool_search")
CHANNELS = OPENS + SEARCHES

# What each file's tables hold, counted on the file: its cells (a person and a document), the cells allowed, those of them with a stated
# version and with a stated guidance, the rows (a person), and the versions there are of the document, added up over the cells.
PINNED = {
    "card1_policy_analysis_simple": (8, 3, 3, 3, 8, 16),
    "card2_policy_analysis_individual": (48, 19, 11, 19, 48, 84),
    "card5_policy_analysis_sensitive": (36, 17, 3, 17, 36, 54),
    "card7_official_document": (188, 75, 47, 75, 53, 215),
    "knowledge_asset": (164, 103, 63, 52, 69, 244),
    "knowledge_asset_votes": (0, 0, 0, 0, 0, 0),  # it has no table
    "policy_analysis_other_unit_single": (56, 18, 6, 18, 56, 72),
    "policy_analysis_team_single": (42, 23, 11, 23, 42, 90),
    "regulation_single": (40, 31, 31, 31, 40, 80),
}


def load(path: Path) -> dict:
    return yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)


def pinned(name: str, control: bool = True) -> Counter:
    """The checks of each kind on each channel that the numbers of `PINNED` ask for (no table states a `find` of its own)."""
    cells, allowed, stated, guided, people, versions = PINNED[name]
    n = Counter()
    for channel in CHANNELS:
        search = channel in SEARCHES
        n.update({(channel, "access"): cells, (channel, "version"): stated, (channel, "guidance"): guided, (channel, "token"): cells - allowed,
                  (channel, "row"): people, (channel, "control"): versions * control, (channel, "asked"): versions if search else cells})
    n.update({("hybrid", "words"): cells, ("hybrid", "direction"): cells, ("hybrid", "asked"): 2 * versions, ("tool_open", "missing"): people})
    return +n


class Runner(scenario.Runner):
    def __init__(self, sc: dict, control: bool = True, omit: tuple = ()) -> None:
        super().__init__(sc, ROOT / "workflows")
        self.axis: dict[tuple[str, int], int] = {}
        self.made: dict[str, int] = {}  # how many versions of each document the steps have made
        self.corpus = Corpus([], array.array("f"))
        self.gw = DocumentService(self.world, self.corpus)
        self.control, self.omit = control, omit
        self.done = Counter()
        self.failed = Counter()

    # ── the steps ──
    def _sync(self) -> None:
        pass  # the passages are added once the step is counted, in `do`

    def do(self, step: dict) -> None:
        super().do(step)  # a refused step leaves here
        (kind, a), = step.items()
        if kind == "add_document":
            self.made[a["id"]] = a.get("version", 1)
        elif kind == "upload" or (kind == "act" and a["action"] == "upload"):
            self.made[a["doc"]] += 1
        for doc in self.made:
            for v in self.versions_of(doc):
                if (doc, v) not in self.axis:
                    self.axis[doc, v] = len(self.axis)
                    if (doc, v) not in self.omit:
                        self.corpus.add(doc, v, [scenario.text(doc, v)], [self.vector(doc, v)])
        assert len({scenario.token(*key) for key in self.axis}) == len(self.axis)
        assert len(self.axis) <= min(LIMIT, HYBRID_DEPTH, DIMS, enforcement.MAX_LIST)

    def vector(self, doc: str, version: int, length: float = 1.0) -> list[float]:
        v = [0.0] * DIMS
        v[self.axis[doc, version]] = length
        return v

    def versions_of(self, doc: str) -> list[int]:
        return list(range(1, self.made[doc] + 1))

    # ── the channels: every answer as rows (document, version, guidance, text), in the order returned, and as it was returned ──
    def ask(self, channel: str, person: str, doc: str, version: int) -> tuple[list[tuple], str]:
        """What `person` gets on a channel: from a search, for the words and the direction of that version of `doc`; from the list, everything;
        from the open tool, `doc` (no version is named)."""
        words, vector = scenario.token(doc, version), self.vector(doc, version)
        if channel == "semantic":
            return self.hits(self.gw.similar(person, vector, LIMIT))
        if channel == "hybrid":
            return self.hits(self.gw.hybrid(person, words, vector, LIMIT))
        if channel == "tool_search":
            out = self.call(person, "search", query=words, kind="keyword", limit=LIMIT)  # the agent names the kind of search; this channel is its search by words
            return [(h["id"], h["version"], h["guidance"], h["passage"]["text"]) for h in out["hits"]], repr(out)
        if channel == "tool_list":
            out = self.call(person, "list_documents")
            assert out["truncated"] is False
            return [(d["id"], d["version"], d["guidance"], None) for d in out["documents"]], repr(out)
        out = self.call(person, "get_document", doc_id=doc)
        if out == {"error": "not_found"}:
            return [], repr(out)
        return [(out["id"], out["version"], out["guidance"], p["text"]) for p in out["passages"]] or [(out["id"], out["version"], out["guidance"], "")], repr(out)

    def half(self, kind: str, person: str, doc: str, version: int) -> tuple[list[tuple], list[float], str]:
        """Hybrid search with one list that can bring the version: by words, the direction is the opposite of the version's, so every other
        passage is nearer; by direction, the words are in no passage."""
        if kind == "words":
            hits = self.gw.hybrid(person, scenario.token(doc, version), self.vector(doc, version, -1.0), LIMIT)
        else:
            hits = self.gw.hybrid(person, "nosuchword", self.vector(doc, version), LIMIT)
        rows, raw = self.hits(hits)
        return rows, [h.score for h in hits], raw

    @staticmethod
    def hits(hits) -> tuple[list[tuple], str]:
        assert all((h.passage.doc, h.passage.version) == (h.doc, h.version) for h in hits)
        return [(h.doc, h.version, h.guidance, h.passage.content) for h in hits], repr(hits)

    def call(self, person: str, tool: str, **arguments) -> dict:
        return tool_controller.call(tool_controller.tools(self.gw, person), tool, arguments)

    # ── the checks ──
    def note(self, channel: str, kind: str, ok: bool, message: str) -> None:
        self.done[channel, kind] += 1
        self.failed[channel, kind] += not ok
        self.check(ok, f"{channel} {kind}: {message}")

    def access(self, a: dict) -> None:
        for person, letters in a["table"].items():
            for channel in CHANNELS:
                said = letters if channel in OPENS else a.get("find", a["table"]).get(person, letters)
                allowed = set(said) if isinstance(said, (list, str)) else set()  # "TM" is T and M; a list names longer labels
                answers = []  # every answer of this person on this channel
                for letter, doc in a["docs"].items():
                    self.cell(a, channel, person, doc, letter, letter in allowed, answers)
                for letter, doc in a["docs"].items():
                    if letter not in allowed:
                        self.hidden(channel, person, doc, answers)
                self.rows(channel, person, answers)
            got = self.call(person, "get_document", doc_id="no-such-document")
            self.note("tool_open", "missing", got == {"error": "not_found"}, f"{person}: {got}")

    def cell(self, a: dict, channel: str, person: str, doc: str, letter: str, allowed: bool, answers: list) -> None:
        who, want = f"{person} {doc}", a.get("versions", {}).get(letter)
        first = {}  # a search is asked for each version of the document; the list and the open tool once
        mine = []
        for v in self.versions_of(doc) if channel in SEARCHES else [self.made[doc]]:
            rows, raw = self.ask(channel, person, doc, v)
            self.done[channel, "asked"] += 1
            answers.append((rows, raw))
            mine += [r for r in rows if r[0] == doc]
            first[v] = rows[0][:2] if rows else None
        seen = sorted({r[1] for r in mine})
        self.note(channel, "access", bool(mine) == allowed, f"{who}: {seen}, expected {'some version' if allowed else 'none'}")
        if allowed and want is not None:
            ok = seen == [want] and (channel not in SEARCHES or first.get(want) == (doc, want))  # its own words and direction bring it first
            self.note(channel, "version", ok, f"{who}: {seen}, expected only {want}")
        if allowed and letter in a.get("guidance", {}):
            got = [r[2] for r in mine]
            self.note(channel, "guidance", bool(got) and all(g == a["guidance"][letter] for g in got), f"{who}: {got!r}, expected {a['guidance'][letter]!r}")
        if channel == "hybrid":
            for kind in ("words", "direction"):
                self.one_list(kind, person, doc, allowed, want, answers)
        if self.control:
            self.would_be_found(channel, person, doc)

    def one_list(self, kind: str, person: str, doc: str, allowed: bool, want: int | None, answers: list) -> None:
        """Reciprocal rank fusion gives 1 / 61 for the first place of a list and 1 / (60 + n) for the n-th. By words, the version is first in one
        list and last in the other (the n documents the person is shown); by direction it is first in the one list that holds anything."""
        brought = []
        for v in self.versions_of(doc):
            rows, scores, raw = self.half(kind, person, doc, v)
            self.done["hybrid", "asked"] += 1
            answers.append((rows, raw))
            if not allowed:
                brought += [r[1] for r in rows if r[0] == doc]
                continue
            score = 1 / 61 + (1 / (60 + len({r[0] for r in rows})) if kind == "words" else 0)
            if rows and rows[0][:2] == (doc, v) and scores[0] == pytest.approx(score, rel=1e-9):
                brought.append(v)
        ok = (len(brought) == 1 and want in (None, brought[0])) if allowed else not brought
        self.note("hybrid", kind, ok, f"{person} {doc}: {brought}, expected {'one version' if allowed and want is None else [want] if allowed else 'none'}")

    def hidden(self, channel: str, person: str, doc: str, answers: list) -> None:
        tokens = [scenario.token(doc, v) for v in self.versions_of(doc)]
        shown = sorted({t for t in tokens for _, raw in answers if re.search(rf"\b{t}\b", raw)})
        self.note(channel, "token", not shown, f"{person}: the words of {doc} are shown: {shown}")

    def rows(self, channel: str, person: str, answers: list) -> None:
        wrong, versions = [], {}
        for rows, _ in answers:
            wrong += [("twice", k) for k, n in Counter(r[0] for r in rows).items() if n > 1]
            for doc, version, _, text in rows:
                if doc not in self.made or version not in self.versions_of(doc):
                    wrong.append(("not made", doc, version))
                elif text is None and channel != "tool_list" or text not in (None, scenario.text(doc, version)):
                    wrong.append(("text", doc, version, text))
                if versions.setdefault(doc, version) != version:
                    wrong.append(("versions", doc, versions[doc], version))
        self.note(channel, "row", not wrong, f"{person}: {wrong[:3]}")

    def would_be_found(self, channel: str, person: str, doc: str) -> None:
        """Without the access decision the channel returns each version of the document with its text, a search at the first place."""
        for v in self.versions_of(doc):
            served = {**self.made, doc: v}
            self.world.readable_version = lambda doc_id, user, *, for_search=False: served.get(doc_id)
            try:
                rows, _ = self.ask(channel, person, doc, v)
            finally:
                del self.world.readable_version
            got = [(r[0], r[1], r[3]) for r in (rows[:1] if channel in SEARCHES else rows) if r[0] == doc]
            text = None if channel == "tool_list" else scenario.text(doc, v)
            self.note(channel, "control", got == [(doc, v, text)], f"{person} {doc}: version {v} would not be returned without the check")


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_the_tables_hold_on_every_channel(path):
    sc = load(path)
    runner = Runner(sc)
    result = runner.run()
    assert result.ok, "\n".join(result.failures)
    assert result.steps == len(sc["steps"])
    assert +runner.done == pinned(path.stem)  # nothing the tables ask for was passed over, on any channel


def test_the_pinned_numbers_are_those_of_the_files():
    assert {p.stem for p in FILES} == set(PINNED)
    for path in FILES:
        facts = list(table_cells(load(path)))
        tables = [s["expect_access"] for s in load(path)["steps"] if "expect_access" in s]
        people = sum(len(a["table"]) for a in tables)
        assert PINNED[path.stem] == (len(facts), sum(f.allowed for f in facts), sum(f.allowed and f.stated is not None for f in facts),
                                     sum(f.allowed and f.guided for f in facts), people, sum(f.made for f in facts)), path.stem
        assert not any("find" in a for a in tables), path.stem
    assert [n for n, numbers in PINNED.items() if not any(numbers)] == ["knowledge_asset_votes"]
    tabled = {w for p in FILES for w in load(p)["workflows"] if any(PINNED[p.stem])}
    assert tabled == {p.stem for p in (ROOT / "workflows").glob("*.yml")}


# ── The test must be able to fail ──────────────────────────────────────

class Cell:
    def __init__(self, person, doc, allowed, stated, guided, made):
        self.person, self.doc, self.allowed, self.stated, self.guided, self.made = person, doc, allowed, stated, guided, made


def table_cells(sc: dict):
    """Every cell of a scenario's tables, with how many versions of the document its steps have made; read from the file, not through `Runner`."""
    made = {}
    for step in sc["steps"]:
        if "add_document" in step:
            made[step["add_document"]["id"]] = step["add_document"].get("version", 1)
        elif "upload" in step:
            made[step["upload"]["doc"]] += 1
        elif "act" in step and step["act"]["action"] == "upload":
            made[step["act"]["doc"]] += 1
        elif "expect_access" in step:
            a = step["expect_access"]
            for letter in a["docs"]:
                for person in a["table"]:
                    yield Cell(person, a["docs"][letter], letter in (a["table"][person] or ""), a.get("versions", {}).get(letter),
                               letter in a.get("guidance", {}), made[a["docs"][letter]])


class Broken(enforcement.Enforcement):
    def __init__(self, world, fault: str, leak: tuple = ()) -> None:
        super().__init__(world)
        self.fault, self.leak = fault, leak

    def visible(self, user, *, for_search=True):
        docs = self.world.documents
        right = super().visible(user, for_search=for_search)
        match self.fault:
            case "leak":
                return {d: docs[d].timeline.version for d in docs}
            case "denial":
                return {}
            case "old version":
                return {d: 1 for d in right}
            case "one leak":
                person, doc = self.leak
                return {doc: docs[doc].timeline.version, **right} if user == person and doc in docs else right
        return right

    def guidance(self, doc_id, user=None):
        return "other guidance" if self.fault == "guidance" else super().guidance(doc_id, user)

    def list_visible(self, user, workspace=None):
        return [(d, v, self.state_of(d), self.world.documents[d].workflow, self.guidance(d, user)) for d, v in self.visible(user, for_search=False).items()]

    def open(self, user, doc_id, version=None):
        visible = self.visible(user, for_search=False)
        if doc_id not in visible:
            raise enforcement.NotFound(doc_id)
        return visible[doc_id], self.state_of(doc_id), self.guidance(doc_id, user)


TOOLS = {"tool_list": "list_documents", "tool_open": "get_document", "tool_search": "search"}


def break_channel(runner: Runner, channel: str, fault: str, m, leak: tuple = ()) -> None:
    broken = DocumentService(runner.world, runner.corpus)
    broken.enforcement = Broken(runner.world, fault, leak)
    if channel not in TOOLS:
        name = {"semantic": "similar"}.get(channel, channel)
        runner.gw.__dict__[name] = getattr(broken, name)
        return
    name, sound = TOOLS[channel], tool_controller.tools
    m.setattr(tool_controller, "tools", lambda service, user: {**sound(service, user), name: sound(broken, user)[name]})


def failing(path: Path, install, monkeypatch) -> Counter:
    """What fails with a fault installed, by (channel, kind); every check is still made."""
    with monkeypatch.context() as m:
        runner = Runner(load(path), control=False)
        install(runner, m)
        result = runner.run()
        assert +runner.done == pinned(path.stem, control=False)
        assert bool(+runner.failed) == (not result.ok)
        return +runner.failed


def expected_kinds(path: Path, channel: str, fault: str) -> set:
    """The kinds the fault must fail on a channel, read from the file."""
    kinds = set()
    for c in table_cells(load(path)):
        match fault:
            case "leak":
                if not c.allowed:
                    kinds |= {"access"} | ({"token"} if channel != "tool_list" else set()) | ({"words", "direction"} if channel == "hybrid" else set())
                elif c.stated not in (None, c.made):
                    kinds |= {"version"} | ({"words", "direction"} if channel == "hybrid" else set())
            case "denial":
                if c.allowed:
                    kinds |= {"access"} | ({"version"} if c.stated is not None else set()) | ({"guidance"} if c.guided else set())
                    kinds |= {"words", "direction"} if channel == "hybrid" else set()
            case "old version":
                if c.allowed and c.stated not in (None, 1):
                    kinds |= {"version"} | ({"words", "direction"} if channel == "hybrid" else set())
            case "guidance":
                if c.allowed and c.guided:
                    kinds.add("guidance")
    return {(channel, kind) for kind in kinds}


@pytest.mark.parametrize("fault", ["leak", "denial", "old version", "guidance"])
@pytest.mark.parametrize("channel", CHANNELS)
def test_a_fault_in_one_channel_fails_as_what_it_is_on_that_channel_alone(channel, fault, monkeypatch):
    shown = 0
    for path in FILES:
        failed = failing(path, lambda runner, m: break_channel(runner, channel, fault, m), monkeypatch)
        want = expected_kinds(path, channel, fault)
        assert set(failed) == want, path.stem
        shown += bool(want)
        if fault in ("leak", "denial"):
            assert failed[channel, "access"] == sum(c.allowed == (fault == "denial") for c in table_cells(load(path))), path.stem
    assert shown > 0


@pytest.mark.parametrize("channel", CHANNELS)
def test_one_document_leaked_to_one_person_fails(channel, monkeypatch):
    shown = 0
    for path in FILES:
        refused = Counter((c.person, c.doc) for c in table_cells(load(path)) if not c.allowed)
        for leak in list(refused)[:1]:
            failed = failing(path, lambda runner, m: break_channel(runner, channel, "one leak", m, leak), monkeypatch)
            kinds = {"access"} | ({"token"} if channel != "tool_list" else set()) | ({"words", "direction"} if channel == "hybrid" else set())
            assert set(failed) == {(channel, kind) for kind in kinds}, path.stem
            assert set(failed.values()) == {refused[leak]}, path.stem  # on that person's cells of that document, and no other
            shown += 1
    assert shown == 8


def tampered(channel: str, change):
    """Installs a fault in the rows of one channel's answers."""
    def install(runner, m):
        sound = runner.ask
        runner.ask = lambda c, person, doc, v: (change(sound(c, person, doc, v)[0]), sound(c, person, doc, v)[1]) if c == channel else sound(c, person, doc, v)
    return install


@pytest.mark.parametrize("channel", [c for c in CHANNELS if c != "tool_list"])  # the list returns no text
def test_a_row_with_the_text_of_another_version_fails(channel, monkeypatch):
    install = tampered(channel, lambda rows: [(d, v, g, scenario.text(d, v + 1)) for d, v, g, _ in rows])
    for path in FILES:
        assert set(failing(path, install, monkeypatch)) == ({(channel, "row")} if PINNED[path.stem][1] else set()), path.stem


@pytest.mark.parametrize("channel", CHANNELS)
def test_a_row_returned_twice_fails(channel, monkeypatch):
    install = tampered(channel, lambda rows: rows + rows[-1:])
    for path in FILES:
        assert set(failing(path, install, monkeypatch)) == ({(channel, "row")} if PINNED[path.stem][1] else set()), path.stem


@pytest.mark.parametrize("half", ["search", "similar"])
@pytest.mark.parametrize("fault", ["unfiltered", "dropped"])
def test_hybrid_search_fails_when_one_of_its_lists_is_unfiltered_or_dropped(half, fault, monkeypatch):
    def install(runner, m):
        sound, hybrid, inside = getattr(runner.corpus, half), runner.gw.hybrid, []

        def faulty(query, visible, limit):
            if not inside:
                return sound(query, visible, limit)
            return [] if fault == "dropped" else sound(query, {d: runner.versions_of(d)[-1] for d in runner.made}, limit)

        def call(*args):
            inside.append(1)
            try:
                return hybrid(*args)
            finally:
                inside.pop()

        runner.corpus.__dict__[half], runner.gw.__dict__["hybrid"] = faulty, call

    for path in FILES:
        failed = failing(path, install, monkeypatch)
        cells, allowed = PINNED[path.stem][:2]
        if fault == "dropped":
            kinds = {"words"} if half == "search" else {"words", "direction"}
            assert set(failed) == ({("hybrid", kind) for kind in kinds} if allowed else set()), path.stem
        else:
            assert {c for c, _ in failed} <= {"hybrid"} and failed["hybrid", "access"] == failed["hybrid", "token"] == cells - allowed, path.stem


def test_the_control_fails_on_a_version_that_cannot_be_returned():
    """The first version of the regulation, which no table serves, has no passage: nothing but the control can see it. The list returns no
    passage, so there its row is taken out of the answer."""
    path = ROOT / "scenarios" / "regulation_single.yml"
    runner = Runner(load(path), omit=(("A-text", 1),))
    runner.run()
    assert +runner.done == pinned(path.stem)
    assert +runner.failed == Counter({(c, "control"): 40 for c in CHANNELS if c != "tool_list"})
    runner = Runner(load(path))
    tampered("tool_list", lambda rows: [r for r in rows if r[1] != 1])(runner, None)
    runner.run()
    assert +runner.failed == Counter({("tool_list", "control"): 40})


def test_a_wrong_cell_fails_on_every_channel():
    sc = load(ROOT / "scenarios" / "regulation_single.yml")
    a = next(s["expect_access"] for s in sc["steps"] if "expect_access" in s)
    a["table"]["emp"] = "T"  # an employee of another unit may not see a working draft
    runner = Runner(sc)
    assert not runner.run().ok
    assert all(runner.failed[channel, "access"] == 1 for channel in CHANNELS)


def test_the_searches_answer_as_find_and_the_list_and_open_tools_as_the_letters():
    """No scenario states a `find` of its own, so a table is given one here: the searches, and they alone, are held to it."""
    sc = load(ROOT / "scenarios" / "regulation_single.yml")
    a = next(s["expect_access"] for s in sc["steps"] if "expect_access" in s)
    a["find"] = {person: "" for person in a["table"]}
    runner = Runner(sc)
    assert not runner.run().ok
    assert {c for c, kind in +runner.failed if kind == "access"} == {c for c, _ in +runner.failed} == set(SEARCHES)
