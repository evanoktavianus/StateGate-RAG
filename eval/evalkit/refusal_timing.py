"""How long a refused request takes for a document the person may not open, against one for a document that does not exist.

    python -m evalkit.refusal_timing --world states:<a workflow name>|multistate|large [--level host|http|engine|both|all] [--n 300] [--repeats 7] [--procs] [--keep] [--control same|ghost2|twin] [--people 0] [--seed 0] [--collector-off] [--json out.json]

With `--world states:<workflow>` (each of the eight workflows) the world holds a document in every state that hides something from someone: the decoy, the first
state's documents of 4, 50, 500 and 2000 entries, and one document in each later state, placed by replaying the shortest path of the correctness grid that reaches
the state with the document hidden from someone (a signature step signs that document's own text). A state reached only with the document open to every person
of the cast gets no document (`nothing_hidden`). The person timed may open none of the documents. Each label (`h4` .. `h2000`, then the state's name) is timed
on open, open a version, upload, every action its state offers (upload apart), one it does not offer, and, answered with nothing on both sides, keyword, semantic
and hybrid search (words, or a vector, of the hidden document against words, or a vector, of no document) and the list of the workspace (a world of the decoy and
the hidden document against the decoy alone, in pairs in one process). Its controls: `same` and `ghost2` (identifier routes and searches; `same` also the list, world B against
itself) and `twin` (the document of 4 entries against the decoy, identifier routes only).

For each route the same request is made by a person who may not open the hidden document, once for the hidden document and once for an identifier
that is not a document (or, for a list or a search, once with and once without the hidden document to find), in pairs: `n` pairs per repeat after a
warm-up, `repeats` repeats, at two levels: a call of the host (`Host`) and an HTTP request to the app (an in-process client: no network). The first
document of a world (the decoy) is never the hidden document being timed.

Which side goes first in a pair is drawn (`pair_order`): in exactly `n // 2` pairs the hidden side goes first and in the other `n - n // 2`
the missing side (so for an odd `n` the missing side goes first once more), and the pairs are shuffled by a generator seeded with `pair_seed(--seed,
world, case key, repeat in the process)`; the shuffle is that of the Python version recorded with the result (`order.python`), and each run records a digest
of its order (`order_sha`), so an order made by another version shows as different. An order that repeats with a fixed period can meet something else that recurs with the same period (the
garbage collector after a fixed number of allocations) and put it always on one side. The base seed, the scheme and the switch below are recorded in
the result (`order`); the seed, the number of pairs each side went first and the digest of the order are recorded with each run (`_runs`, kept with `--keep`). `--collector-off`
(a cross-check only, off by default): `gc.collect()` before the timed pairs of each run and the collector disabled while they are timed, restored after.

With `--world multistate` the world is the official-document workflow: the first document (the one an identifier that is not a document is decided on)
is a draft with a short history, and the document timed is a second one, in the state under approval with a long history, so that what a
hidden document costs depends on its state and the two cases do not start from alike documents; the routes are the actions `approve`, `return` and
`submit`, one action neither document's state offers (`act_unoffered`), open and upload, as a person of another organization. Its controls: `same` and `ghost2`.

With `--world large` the document timed has `LARGE_HISTORY` entries (versions uploaded one after the other) and a newest version of `LARGE_CHARS`
characters (the host's limit), against a short first document; the routes are open and act. The level `engine` makes the same request of the
engine alone (`World.readable_version`, `World.act`), with no host between, once: a missing identifier is a dictionary miss, a hidden document
is the whole decision, so the gap is the whole decision time against a dictionary miss. `--level all` is host, http and engine; `engine` gives nothing outside the large world (a warning says so).

The report gives, per case, the median of each side, the gap between them (hidden minus missing), the spread of the gap over the repeats, and a 95 %
interval of the gap: the pairs of each repeat are resampled with replacement (`BOOTSTRAP` times), the gap of each repeat is recomputed, and the repeats
are resampled in turn; the median over the repeats of each resample gives one value of the gap, and the interval is the 2.5th and 97.5th percentile. A gap
differs from zero when its interval does not hold zero; no other test of "within noise" is made. The record of a case also holds `text_reads`: how many
times the host asked the index for a version's passages during the case's requests (a refused request never reads the text, so the size of a
document is not what this measures; the count is 0 in every case). Cases are independent, so they can run on separate machines;
the two sides of one comparison always run together, in one process.

It measures a prototype in one process on one machine; it makes no claim about a deployment.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

from docflow.interface_api_http import WORDS
from docflow.interface_host import NotFoundHere, Refusal

from .http_replay import Harness, bearer
from .run import GHOST, vector_of
from .worlds import load_spec

WORKFLOW = "regulation_single"
WHO = "emp"  # a person of another unit: may not open a draft
LARGE_HISTORY = 650  # entries of the large document (the change study's histories are 614 and longer)
LARGE_CHARS = 200_000  # characters of its newest version: the host's limit for one uploaded version
BUILT = (4, 50, 500, 2000)  # the entries of the first state's documents in the world of every state
REPO_ENV = "STATEGATE_TIMING_REPO"  # memory (the default) or postgres: where the timing worlds keep their documents


def repo_kind() -> str:
    kind = os.environ.get(REPO_ENV, "memory")
    if kind not in ("memory", "postgres"):
        raise SystemExit(f"{REPO_ENV}={kind!r}: memory or postgres")
    return kind


def make_harness(spec):
    """The served world of a timing run: in memory, or, with STATEGATE_TIMING_REPO=postgres, written through to a PostgreSQL repository of its own
    (DATABASE_URL, a new namespace per world) whose index the host searches, as the HTTP replay's `--repo postgres` serves it (`Run._store`)."""
    if repo_kind() == "memory":
        return Harness(spec, spec.machine(), spec.doc_id)
    import secrets
    import tempfile

    from docflow.stores.postgres_repository import PostgresRepository
    from docflow.stores.repository import PassageIn
    from docflow.stores.world_store import WriteThrough

    from .run import text_of

    repo = PostgresRepository(os.environ["DATABASE_URL"], Path(tempfile.mkdtemp()) / "files", namespace="rt" + secrets.token_hex(4))
    store = WriteThrough(repo, lambda doc, v: [PassageIn(0, (0, 0), "", text_of(doc, v), tuple(vector_of(v)))])
    return Harness(spec, spec.machine(), spec.doc_id, store, repo)



def quiet(f):
    """The engine alone: whatever it raises is its refusal; nothing is returned."""
    def call(d):
        try:
            f(d)
        except Exception:  # noqa: BLE001  a refusal is the point
            pass
    return call


def refused(f):
    """A call of the host: the refusal it raises is handed back (any other exception stops the run), None when the call was not refused."""
    def call(d):
        try:
            f(d)
        except Refusal as refusal:
            return refusal
        return None
    return call


def check_replies(call, doc: str, level: str, other: str = GHOST) -> dict:
    """Before a case is timed, both of its requests must be refused as for a document that does not exist: not found, with the fixed word. A side
    that gives anything else (an error of the code, another status, a reply that is not a refusal) is not timed. Returns what each side answered
    (`"404 not_found"`), which the case records."""
    kinds = {}
    for side, target in (("hidden", doc), ("missing", other)):
        got = call(target)
        if level == "host":
            ok = isinstance(got, NotFoundHere)
            seen = repr(got)
            kinds[side] = f"{got.status} {WORDS[got.status]}" if ok else None
        else:
            ok = got is not None and got.status_code == 404 and got.json() == {"error": "not_found"}
            seen = "no reply" if got is None else f"{got.status_code} {got.text[:60]}"
            kinds[side] = f"{got.status_code} {got.json()['error']}" if ok else None
        if not ok:
            raise RuntimeError(f"{level}: the request for {target!r} was not refused as not found: {seen}; nothing is timed")
    return kinds


def process_id() -> str:
    """The process a run was made in, named by its machine too: the repeats of a case may be made on machines of their own, whose process ids can be equal."""
    import socket

    return f"{socket.gethostname()}:{os.getpid()}"


def median_ms(xs: list[int]) -> float:
    return statistics.median(xs) / 1e6


def add_people(h, spec, total: int) -> None:
    """People of the organization and unit of the document's owner, up to `total` people in the world (the people of a workspace are made for each decision)."""
    world = h.world
    org, unit = world.workspaces[spec.workspace].org, world.users[spec.owner].unit
    for i in range(max(0, total - len(world.users))):
        world.add_user(f"bulk{i}", org, unit=unit)


NOT_AN_ACTION = "not_an_action_of_any_workflow"


def unoffered(machine, states) -> str:
    """An action of the workflow that none of the given states offers (the first by name): a request for it is refused by the machine as not accepted, whatever the person may do.
    A workflow whose every action these states offer (card1: mark_finalized and upload) has none: the name `NOT_AN_ACTION`, which no workflow has, goes to the same refusal
    (machine.py: no transition for the action in the state)."""
    offered = {a for s in states for a in machine.states[s]}
    rest = sorted({a for st in machine.states.values() for a in st} - offered)
    return rest[0] if rest else NOT_AN_ACTION


MULTI_WORKFLOW = "card7_official_document"
MULTI_WHO = "z_other_org"  # a person of another organization: may open neither document
MULTI_HISTORY = 30  # uploads of the document timed, before it is submitted


def build_multistate_world(people: int = 0):
    """card7: a draft with a short history first, then the document timed, under approval after `MULTI_HISTORY` uploads."""
    spec = load_spec(MULTI_WORKFLOW)
    h = make_harness(spec)
    ids = iter(["first-draft", "under-approval"])
    h.host.new_id = lambda: next(ids)
    for _ in range(2):
        made = h.create(spec.creator or spec.owner, {k: v[0] for k, v in spec.attrs.items()})
        assert made.status_code == 200, made.text
    for _ in range(MULTI_HISTORY):
        h.host.upload(spec.owner, "under-approval", "evalkit text of a version")
    assert h.post(spec.owner, "/documents/under-approval/actions", {"action": "submit"}).status_code == 200
    states = {d: h.world.state_of(d) for d in ("first-draft", "under-approval")}
    assert states["first-draft"] != states["under-approval"]
    if people:
        add_people(h, spec, people)
    return spec, h, {d: len(h.world.documents[d].timeline.entries) for d in states}, states


def multistate_routes(h: Harness):
    host, who = h.host, MULTI_WHO

    token = bearer(h.token[who])
    act = lambda name: (refused(lambda d: host.act(who, d, name, None)), lambda d: h.post(who, f"/documents/{d}/actions", {"action": name}))  # noqa: E731
    return {
        "act_approve": act("approve"), "act_submit": act("submit"), "act_return": act("return"), "act_unoffered": act(unoffered(h.world.workflows[MULTI_WORKFLOW], [h.world.state_of(d) for d in h.world.documents])),
        "open": (refused(lambda d: host.open(who, d)), lambda d: h.client.get(f"/documents/{d}", headers=token)),
        "upload": (refused(lambda d: host.upload(who, d, "evalkit text of a version")), lambda d: h.post(who, f"/documents/{d}/versions", {"text": "evalkit text of a version"})),
    }


def large_text() -> str:
    """The newest version of the large document: exactly `LARGE_CHARS` characters."""
    text = ("evalkit " + "text of a very large version. " * (LARGE_CHARS // 30 + 1))[:LARGE_CHARS]
    assert len(text) == LARGE_CHARS
    return text


def build_large_world(people: int = 0):
    """The cast, a short document first (the decoy), then one document of `LARGE_HISTORY` entries whose newest version has `LARGE_CHARS` characters."""
    spec = load_spec(WORKFLOW)
    h = make_harness(spec)
    ids = iter(["decoy-short", "large"])
    h.host.new_id = lambda: next(ids)
    for _ in range(2):
        assert h.create(spec.creator, {}).status_code == 200
    while len(h.world.documents["large"].timeline.entries) < LARGE_HISTORY:
        assert h.host.upload(spec.owner, "large", "evalkit text of a version") is not None
    assert h.host.upload(spec.owner, "large", large_text()) is not None
    if people:
        add_people(h, spec, people)
    return spec, h, {d: len(h.world.documents[d].timeline.entries) for d in ("decoy-short", "large")}


def large_routes(h: Harness):
    host, world = h.host, h.world

    token = bearer(h.token[WHO])
    return {
        "open": (refused(lambda d: host.open(WHO, d)), lambda d: h.client.get(f"/documents/{d}", headers=token), quiet(lambda d: world.readable_version(d, WHO))),
        "act": (refused(lambda d: host.act(WHO, d, "submit_for_review", None)), lambda d: h.post(WHO, f"/documents/{d}/actions", {"action": "submit_for_review"}),
                quiet(lambda d: world.act(d, WHO, "submit_for_review", input={}))),
    }


STATES = "states:"  # `--world states:<workflow>`: every state of the workflow in one world
STATE_WORKFLOWS = ("card1_policy_analysis_simple", "card2_policy_analysis_individual", "card5_policy_analysis_sensitive", "card7_official_document", "knowledge_asset",
                   "policy_analysis_other_unit_single", "policy_analysis_team_single", "regulation_single")
SEARCHES = ("keyword", "semantic", "hybrid")
SEARCH_LIMIT = 5
NO_MATCH, NO_MATCH2 = "nosuchwordanywhere", "nosuchwordelsewhere"  # words no document of a timing world holds
DECOY = "decoy-short"
CANDIDATES = ("z_other_org", "z_outsider", "z_same_org_other_unit")  # people of every cast who are in no group of the document: the first that may open none of the world's documents is timed


def no_vector(axis: int) -> list[float]:
    """A vector no version points along: every version's vector lies in the plane of the first two axes (run.vector_of)."""
    from docflow.stores.search_index import DIMS
    return [1.0 if i == axis else 0.0 for i in range(DIMS)]


def doc_name(state: str) -> str:
    """The id of the document placed in `state`: letters and digits only, so the id is one word of its own text (worlds.text_of), found by keyword search."""
    return "state" + "".join(ch for ch in state if ch.isalnum())


def state_plan(workflow: str) -> tuple[str, dict, list[str]]:
    """(first state, {state: (attributes, steps)}, states that hide nothing): for every state after the first, the shortest path of the correctness grid that
    reaches it with the document hidden from someone of the cast (the first such path in the grid's order, among the shortest); a state reached only with
    the document open to every person of the cast hides nothing from anyone and gets no document."""
    from . import paths as paths_mod

    ps = paths_mod.generate(workflow)
    first = ps.spec.machine().initial
    best: dict = {}
    reached: set = set()
    for path in ps.paths:
        for sit, world in paths_mod.situations(ps, path):
            if sit.index == 0 or sit.state == first:
                continue
            reached.add(sit.state)
            if all(world.readable_version(ps.spec.doc_id, u, for_search=False) is not None for u in world.users):
                continue  # open to everyone on this path
            if sit.state not in best or sit.index < best[sit.state][0]:
                best[sit.state] = (sit.index, path.attrs, list(path.steps[:sit.index]))
    plan = {st: (attrs, steps) for st, (_, attrs, steps) in sorted(best.items())}
    return first, plan, sorted(reached - set(best))


def _make(h, name: str, creator: str, attrs: dict) -> None:
    """Creates a document named `name` whose first version's text holds its name (worlds.text_of)."""
    h.doc_id = name
    h.host.new_id = lambda: name
    made = h.create(creator, attrs)
    assert made.status_code == 200, f"{name}: {made.text}"


def _replay(h, workflow: str, name: str, creator: str, attrs: dict, steps) -> None:
    """The steps of a grid path on a document named `name`, through the host over HTTP (Harness.step); a signature is made over this document's own text."""
    from dataclasses import replace

    _make(h, name, creator, attrs)
    for i, step in enumerate(steps, 1):
        if step.input and isinstance(step.input.get("signature"), dict):
            version = h.world.documents[name].timeline.version
            step = replace(step, input={**step.input, "signature": {**step.input["signature"], "digest": h.world.digest(name, version)}})
        got = h.step(step)
        assert got.status_code == 200, f"{workflow} {name}: step {i} ({step.action}) was refused: {got.status_code} {got.text[:200]}"


def _histories(h, workflow: str, spec, names, creator: str, attrs: dict) -> None:
    """The documents of the first state, each with its history length (the owner uploads versions whose text holds the document's name)."""
    from .worlds import text_of

    for name, target in names:
        _make(h, name, creator, attrs)
        while len(h.world.documents[name].timeline.entries) < target:
            try:
                if h.host.upload(spec.owner, name, text_of(name, h.world.documents[name].timeline.version + 1)) is None:
                    break
            except Refusal:
                break
        assert len(h.world.documents[name].timeline.entries) >= target, f"{workflow}: the owner cannot add versions beyond {len(h.world.documents[name].timeline.entries)} entries, the document {name} was to hold {target}"


def state_world(workflow: str, people: int = 0, only: str | None = None, plan=None):
    """The world of a workflow with a document in every state that hides something: the decoy, the first state's documents of each history in `BUILT`, and one document
    for each later state, placed by replaying the shortest grid path to it. `only`: a world of the decoy and the one document of that label (the list's world A), or
    `"decoy"`: the decoy alone (world B). Returns (spec, harness, labels {label: (doc, state)})."""
    spec = load_spec(workflow)
    first, steps_of, _ = plan or state_plan(workflow)
    h = make_harness(spec)
    creator, attrs = spec.creator or spec.owner, {k: v[0] for k, v in spec.attrs.items()}
    labels = {f"h{n}": (f"h{n}", first) for n in BUILT}
    labels.update({st: (doc_name(st), st) for st in steps_of})
    _histories(h, workflow, spec, [(DECOY, 0)], creator, attrs)
    for label, (doc, state) in labels.items():
        if only is not None and only != label:
            continue
        if state == first:
            _histories(h, workflow, spec, [(doc, int(label[1:]))], creator, attrs)
        else:
            path_attrs, steps = steps_of[state]
            _replay(h, workflow, doc, creator, path_attrs, steps)
    if people:
        add_people(h, spec, people)
    return spec, h, labels


def timed_person(h, docs) -> str:
    """The first of `CANDIDATES` who may open none of `docs` and find none of them by search."""
    who = next((p for p in CANDIDATES if p in h.token and all(h.world.readable_version(d, p, for_search=False) is None and h.world.readable_version(d, p, for_search=True) is None
                                                         for d in docs)), None)
    assert who is not None, "no person of the cast who may open none of the documents timed"
    return who


def answered(f):
    """A call that is answered, not refused (a list or a search): the reply is handed back."""
    def call(d):
        return f(d)
    return call


def identifier_routes(h, who: str, actions, nope: str) -> dict:
    """The routes that name a document: open, open a version, upload, each action in `actions` and the action `nope`; (host call, HTTP call)."""
    host, token = h.host, bearer(h.token[who])
    act = lambda name: (refused(lambda d: host.act(who, d, name, None)), lambda d: h.post(who, f"/documents/{d}/actions", {"action": name}))  # noqa: E731
    return {
        "open": (refused(lambda d: host.open(who, d)), lambda d: h.client.get(f"/documents/{d}", headers=token)),
        "open_version": (refused(lambda d: host.open(who, d, "1")), lambda d: h.client.get(f"/documents/{d}/versions/1", headers=token)),
        "upload": (refused(lambda d: host.upload(who, d, "evalkit text of a version")), lambda d: h.post(who, f"/documents/{d}/versions", {"text": "evalkit text of a version"})),
        **{f"act_{a}": act(a) for a in actions}, "act_unoffered": act(nope),
    }


def search_routes(h, who: str, vectors: dict) -> dict:
    """Keyword, semantic and hybrid search; the target of a call is the word asked for, and the vector of a semantic or hybrid search is `vectors[word]`."""
    host, token = h.host, bearer(h.token[who])

    def route(kind):
        body = lambda w: {"query": None if kind == "semantic" else w, "vector": None if kind == "keyword" else vectors[w], "limit": SEARCH_LIMIT}  # noqa: E731
        return (answered(lambda w: host.search(who, kind, body(w)["query"], body(w)["vector"], SEARCH_LIMIT)),
                answered(lambda w: h.client.post(f"/search/{kind}", json=body(w), headers=token)))
    return {kind: route(kind) for kind in SEARCHES}


def list_route(worlds: dict, who: str, workspace: str):
    """The list of the workspace, asked of the world named by the target (`A` holds the hidden document, `B` does not)."""
    return (answered(lambda t: worlds[t].host.list_documents(who, workspace)),
            answered(lambda t: worlds[t].client.get("/documents", params={"workspace": workspace}, headers=bearer(worlds[t].token[who]))))


EMPTY = {"hidden": "200 empty", "missing": "200 empty"}


def check_empty(call, doc: str, level: str, other: str) -> dict:
    """Before (and after) a list or search case is timed, both sides must be answered with nothing: the person may open no document of either side."""
    for target in (doc, other):
        got = call(target)
        if level == "host":
            ok = got in ({"hits": []}, {"documents": []})
        else:
            ok = got.status_code == 200 and got.json() in ({"hits": []}, {"documents": []})
        if not ok:
            raise RuntimeError(f"{level}: the request for {target!r} was not answered with nothing: {got if level == 'host' else got.text[:80]}; nothing is timed")
    return dict(EMPTY)


def state_routes(machine, state: str) -> tuple[list[str], str]:
    """The actions a state offers (upload apart) and one it does not offer."""
    return sorted(a for a in machine.states[state] if a != "upload"), unoffered(machine, [state])


def run_states(workflow: str, levels, n: int, repeats: int, people: int, control: str | None, keep: bool, order: dict | None = None) -> dict:
    """Every state of a workflow that hides something, each request of that state, at the given levels; or one control (`same`, `ghost2`, `twin`)."""
    plan = state_plan(workflow)
    first, _, public = plan
    spec, h, labels = state_world(workflow, people, plan=plan)
    machine = spec.machine()
    who = timed_person(h, list(h.world.documents))
    workspace = spec.workspace
    vectors = {NO_MATCH: no_vector(2), NO_MATCH2: no_vector(3)}
    for doc in h.world.documents:
        vectors[doc] = vector_of(h.world.documents[doc].timeline.version)  # the vector of the document's newest version (http_replay.embed)
    out = {"world": f"{STATES}{workflow}", "people": len(h.world.users), "who": who, "nothing_hidden": public,
           "entries": {d: len(h.world.documents[d].timeline.entries) for d in h.world.documents}, "states": {d: h.world.state_of(d) for d in h.world.documents}}
    corpus, counter = h.host.corpus, [0]
    original = corpus.passages_of

    def counted(*args, **kw):
        counter[0] += 1
        return original(*args, **kw)

    corpus.passages_of = counted
    cases: list = []  # (key, call, doc, other, level, kind of check)

    def add(route, label, calls, doc, other, kind):
        for level in levels:
            cases.append((f"{route}/{level}/{label}", {"host": calls[0], "http": calls[1]}[level], doc, other, level, kind))

    world_b = None
    try:
        if control is None:
            out["labels"] = {label: state for label, (_, state) in labels.items()}
            for label, (doc, state) in labels.items():
                actions, nope = state_routes(machine, state)
                for name, calls in identifier_routes(h, who, actions, nope).items():
                    add(name, label, calls, doc, GHOST, "refused")
                for name, calls in search_routes(h, who, vectors).items():
                    add(name, label, calls, doc, NO_MATCH, "empty")
            out["routes"] = sorted({k.split("/")[0] for k, *_ in cases})
        else:
            out["control"] = control
            actions, nope = state_routes(machine, first)
            ids = identifier_routes(h, who, actions[:1], nope)
            target = {"same": (GHOST, GHOST), "ghost2": (GHOST2, GHOST), "twin": ("h4", DECOY)}[control]
            for name, calls in ids.items():
                add(name, f"ctl_{control}", calls, *target, "refused")
            if control in ("same", "ghost2"):
                words = (NO_MATCH, NO_MATCH) if control == "same" else (NO_MATCH2, NO_MATCH)
                for name, calls in search_routes(h, who, vectors).items():
                    add(name, f"ctl_{control}", calls, *words, "empty")
        for key, call, doc, other, level, kind in cases:
            check = check_replies if kind == "refused" else check_empty
            out[key] = timed_case(call, doc, n, repeats, lambda: counter[0], level, other, keep, check, order=order, key=key)
        # the list: a world of the decoy and the hidden document (A) against the decoy alone (B), one A at a time
        if control is None or control == "same":
            _, world_b, _ = state_world(workflow, people, only="decoy", plan=plan)
            targets = [("ctl_same", world_b)] if control == "same" else [(label, None) for label in labels]
            for label, _ in targets:
                world_a = world_b if control == "same" else state_world(workflow, people, only=label, plan=plan)[1]
                pair = {"A": world_a, "B": world_b}
                calls = list_route(pair, who, workspace)
                for level in levels:
                    call = {"host": calls[0], "http": calls[1]}[level]
                    out[f"list/{level}/{label}"] = timed_case(call, "A", n, repeats, lambda: 0, level, "B", keep, check_empty, order=order, key=f"list/{level}/{label}")
    finally:
        corpus.passages_of = original
    return out


def timed_case(call, doc: str, n: int, repeats: int, reads, level: str, other: str, keep: bool, check, order: dict | None = None, key: str = "") -> dict:
    """`case` with the reply check of the request's kind: refused as not found (`check_replies`) or answered with nothing (`check_empty`)."""
    reply = check(call, doc, level, other)
    before = reads()
    runs = [measure(call, doc, n, other=other, **run_order(order, key, j)) for j in range(repeats)]
    if check(call, doc, level, other) != reply:
        raise RuntimeError(f"{level}: the replies changed while the case was timed; nothing is kept")
    out = summarize(runs, n, reply, reads() - before, [process_id()] * repeats)
    return {**out, "_runs": runs} if keep else out


BOOTSTRAP = 1000


ORDER_SCHEME = "pair_order: n // 2 pairs hidden first, n - n // 2 missing first, shuffled by random.Random(seed)"
ORDER_SEED = "pair_seed: int(sha256('<base seed>|<world>|<case key>|<repeat in the process>').hexdigest()[:16], 16)"
WARM_UP = "the warm-up pairs are untimed and unchanged: the hidden side, then the missing side"


def pair_seed(base: int, world: str, key: str, repeat: int) -> int:
    """The seed of the order of one run of one case: its own for each world, case and repeat, and the same again for the same base seed."""
    return int(hashlib.sha256(f"{base}|{world}|{key}|{repeat}".encode()).hexdigest()[:16], 16)


def pair_order(n: int, seed: int) -> list[bool]:
    """For each of `n` pairs, whether the hidden side goes first: exactly `n // 2` True (for an odd `n` one pair more has the missing side first), shuffled."""
    first = [True] * (n // 2) + [False] * (n - n // 2)
    random.Random(seed).shuffle(first)
    return first


def run_order(order: dict | None, key: str, repeat: int) -> dict:
    """The order arguments of `measure` for one run of the case `key`; `order` is the result's record (`run`): base seed, world, collector switch."""
    order = order or {}
    return {"seed": pair_seed(order.get("base_seed", 0), order.get("world", ""), key, repeat), "collector_off": bool(order.get("collector_off"))}


def measure(call, doc: str, n: int, warm: int = 50, other: str = GHOST, seed: int = 0, collector_off: bool = False) -> dict:
    """`n` pairs, the side that goes first in each drawn by `pair_order(n, seed)` (`doc` is the hidden side, `other` the missing side: the identifier of no document
    unless a control says otherwise); returns the nanoseconds of each side, in pair order, the seed and how many pairs each side went first. `collector_off`:
    `gc.collect()` before the timed pairs and the collector disabled while they run, then restored to what it was, whatever a request raises."""
    for _ in range(warm):
        call(doc)
        call(other)
    first = pair_order(n, seed)
    hidden, missing = [], []
    enabled = gc.isenabled()
    if collector_off:
        gc.collect()
        gc.disable()
    try:
        for hidden_first in first:
            order = (("h", doc), ("m", other)) if hidden_first else (("m", other), ("h", doc))
            for kind, target in order:
                t = time.perf_counter_ns()
                call(target)
                (hidden if kind == "h" else missing).append(time.perf_counter_ns() - t)
    finally:
        if collector_off and enabled:
            gc.enable()
    order_sha = hashlib.sha256("".join("1" if f else "0" for f in first).encode()).hexdigest()[:16]  # the realised order: 1 = hidden first, pair by pair
    return {"hidden": hidden, "missing": missing, "seed": seed, "hidden_first": sum(first), "missing_first": n - sum(first), "order_sha": order_sha}


def interval(runs: list[dict], seed: int = 0) -> list[float]:
    """The 95 % interval (ms) of the gap over the repeats `runs` (each from `measure`): the pairs of each repeat are resampled, then the repeats."""
    rng = random.Random(seed)
    n = len(runs[0]["hidden"])
    values = []
    for _ in range(BOOTSTRAP):
        gaps = []
        for r in (rng.choice(runs) for _ in runs):
            idx = [rng.randrange(n) for _ in range(n)]
            gaps.append(statistics.median(r["hidden"][i] for i in idx) - statistics.median(r["missing"][i] for i in idx))
        values.append(statistics.median(gaps) / 1e6)
    values.sort()
    return [values[int(0.025 * BOOTSTRAP)], values[int(0.975 * BOOTSTRAP) - 1]]


def summarize(runs: list[dict], n: int, reply, reads: int, pids: list[int]) -> dict:
    """The record of a case from its runs (one per repeat): medians, the gap of each run, the interval, and the process each run was made in."""
    gaps = [median_ms(r["hidden"]) - median_ms(r["missing"]) for r in runs]
    return {"n_pairs": n, "repeats": len(runs), "run_ci95_ms": [run_interval(r) for r in runs], "hidden_runs_ms": [median_ms(r["hidden"]) for r in runs], "missing_runs_ms": [median_ms(r["missing"]) for r in runs],
            "hidden_ms": statistics.median(median_ms(r["hidden"]) for r in runs),
            "missing_ms": statistics.median(median_ms(r["missing"]) for r in runs), "gap_ms": statistics.median(gaps),
            "gaps_ms": gaps, "gap_ci95_ms": interval(runs), "gap_spread_ms": max(gaps) - min(gaps), "text_reads": reads, "reply": reply, "pids": pids}


def run_interval(run: dict, seed: int = 0) -> list[float]:
    """The 95 % interval (ms) of the gap of one run (one process under `--procs`): its pairs resampled with replacement."""
    rng = random.Random(seed)
    n = len(run["hidden"])
    values = []
    for _ in range(BOOTSTRAP):
        idx = [rng.randrange(n) for _ in range(n)]
        values.append((statistics.median(run["hidden"][i] for i in idx) - statistics.median(run["missing"][i] for i in idx)) / 1e6)
    values.sort()
    return [values[int(0.025 * BOOTSTRAP)], values[int(0.975 * BOOTSTRAP) - 1]]


def case(call, doc: str, n: int, repeats: int, reads, level: str = "engine", other: str = GHOST, keep: bool = False, order: dict | None = None, key: str = "") -> dict:
    """One case: `repeats` measurements; `reads()` is how many times the index was asked for passages so far (the count must not move). `keep`: the runs
    themselves go into the record (`_runs`), for a parent that puts the runs of several processes together. `order` and `key` give each run its seed
    (`run_order`); called without them, every run j uses `pair_seed(0, "", "", j)`, so every such case has the same order."""
    reply = check_replies(call, doc, level, other) if level != "engine" else None
    before = reads()
    runs = [measure(call, doc, n, other=other, **run_order(order, key, j)) for j in range(repeats)]
    if level != "engine" and check_replies(call, doc, level, other) != reply:
        raise RuntimeError(f"{level}: the replies changed while the case was timed; nothing is kept")
    out = summarize(runs, n, reply, reads() - before, [process_id()] * repeats)
    return {**out, "_runs": runs} if keep else out


CONTROLS = ("same", "ghost2", "twin")
GHOST2 = "no-such-document-" + "x" * 24  # another identifier of no document, of another length


def run(levels, n: int, repeats: int, people: int = 0, world: str = "multistate", control: str | None = None, keep: bool = False, seed: int = 0,
        collector_off: bool = False) -> dict:
    """`control` makes the comparison one that must give no gap: `same` (the same identifier of no document on both sides), `ghost2`
    (two different identifiers of no document), `twin` (the world of every state only: the hidden document of 4 entries against the decoy, both existing and both
    hidden). The cases are then keyed `route/level/ctl_<control>`. `seed`: the base seed of the order of the pairs; `collector_off`: the cross-check switch (`measure`);
    both are recorded in the result (`order`)."""
    order = {"scheme": ORDER_SCHEME, "seed_from": ORDER_SEED, "warm_up": WARM_UP, "world": world, "base_seed": seed, "collector_off": collector_off,
             "python": ".".join(map(str, sys.version_info[:3]))}
    if world.startswith(STATES):
        workflow = world[len(STATES):]
        if workflow not in STATE_WORKFLOWS or "engine" in levels or (control is not None and control not in CONTROLS):
            raise SystemExit(f"{world}: the world of every state is offered for {STATE_WORKFLOWS}, at the host and HTTP levels, with the controls {CONTROLS}")
        return {**run_states(workflow, levels, n, repeats, people, control, keep, order), "order": order}
    if world not in ("multistate", "large"):
        raise SystemExit(f"the world {world!r} is not one of {STATES}<workflow>, multistate, large")
    if control is not None and (control not in CONTROLS or world == "large" or control == "twin" or "engine" in levels):
        raise SystemExit(f"the control {control!r} is not offered for the {world} world at these levels")
    if world == "large":
        spec, h, docs = build_large_world(people)
        out = {"entries": docs, "people": len(h.world.users)}
        table, targets = large_routes(h), [("large", "large", GHOST)]
    elif world == "multistate":
        spec, h, docs, states = build_multistate_world(people)
        out = {"entries": docs, "states": states, "people": len(h.world.users)}
        table, targets = multistate_routes(h), [("under-approval", "under_approval", GHOST)]
    if control is not None:
        targets = [{"same": (GHOST, f"ctl_{control}", GHOST), "ghost2": (GHOST2, f"ctl_{control}", GHOST)}[control]]
        out["control"] = control
    out["world"], out["order"] = world, order  # the keys of the cases are `route/level/label` with the label fixed by the world (`under_approval`; `large`); the entries of each document are in `entries`
    corpus, counter = h.host.corpus, [0]
    original = corpus.passages_of

    def counted(*args, **kw):
        counter[0] += 1
        return original(*args, **kw)

    corpus.passages_of = counted
    try:
        for doc, label, other in targets:
            for name, calls in table.items():
                if "engine" in levels and len(calls) >= 3:
                    out[f"{name}/engine/{label}"] = {**case(calls[-1], doc, n, repeats, lambda: 0, keep=keep, order=order, key=f"{name}/engine/{label}"), "text_reads": None}  # the engine has no index to ask; once
                elif "engine" in levels:
                    print(f"warning: {world} world: no engine level for {name} (the engine alone is timed in the large world only)", file=sys.stderr)
            for name, calls in table.items():
                for level in [l for l in levels if l != "engine"]:
                    call = {"host": calls[0], "http": calls[1]}[level]
                    out[f"{name}/{level}/{label}"] = case(call, doc, n, repeats, lambda: counter[0], level, other, keep, order=order, key=f"{name}/{level}/{label}")
    finally:
        corpus.passages_of = original
    return out


def combine(children: list[dict]) -> dict:
    """The result of one run made of several processes, each of one repeat: the same world, commit and tree in all, and each case's runs together."""
    base = children[0]
    if len({tuple(sorted(k for k, v in c.items() if isinstance(v, dict) and "gap_ms" in v)) for c in children}) != 1:
        raise RuntimeError("the processes did not time the same cases")
    same_order = lambda c: {k: v for k, v in c["order"].items() if k not in ("base_seed", "python")} if isinstance(c.get("order"), dict) else c.get("order")  # noqa: E731  each repeat has its own base seed
    for c in children[1:]:
        for key in (set(base) | set(c)) - {k for k in base if isinstance(base[k], dict) and "gap_ms" in base[k]} - {"order"}:
            if base.get(key) != c.get(key):
                raise RuntimeError(f"the processes differ in `{key}`: {base.get(key)!r} and {c.get(key)!r}")
        if same_order(base) != same_order(c):
            raise RuntimeError(f"the processes differ in `order`: {same_order(base)!r} and {same_order(c)!r}")
    out = {k: v for k, v in base.items() if not (isinstance(v, dict) and "gap_ms" in v)}
    if isinstance(base.get("order"), dict):
        pythons = [c["order"].get("python") for c in children]
        if len({".".join(str(v).split(".")[:2]) for v in pythons}) != 1:
            raise RuntimeError(f"the processes ran on Python versions of more than one major.minor: {pythons}")
        out["order"] = {**same_order(base), "base_seeds": [c["order"].get("base_seed") for c in children], "pythons": pythons, "runs": {}}
    for k, v in base.items():
        if not (isinstance(v, dict) and "gap_ms" in v):
            continue
        parts = [c[k] for c in children]
        if len({json.dumps(p["reply"], sort_keys=True) for p in parts}) != 1:
            raise RuntimeError(f"case {k}: the processes were answered differently: {[p['reply'] for p in parts]}")
        out[k] = {**summarize([p["_runs"][0] for p in parts], v["n_pairs"], v["reply"], sum(p["text_reads"] or 0 for p in parts) if v["text_reads"] is not None else None, [p["pids"][0] for p in parts])}
        if "order" in out:  # the seed and the pairs each side went first, for each repeat of the case
            out["order"]["runs"][k] = [{f: p["_runs"][0].get(f) for f in ("seed", "hidden_first", "missing_first", "order_sha")} for p in parts]
    return out


def run_in_processes(argv: list[str], repeats: int) -> dict:
    """Each repeat in a process of its own (the interval of a run resamples pairs inside one process, so what is fixed for a process cannot show in it)."""
    import tempfile

    base = []
    skip = False
    seed = int(argv[argv.index("--seed") + 1]) if "--seed" in argv else 0
    for a in argv:
        if skip:
            skip = False
        elif a in ("--repeats", "--json", "--seed"):
            skip = True
        elif a not in ("--procs", "--keep"):
            base.append(a)
    children = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(repeats):
            path = Path(tmp) / f"r{i}.json"  # process i gets the base seed + i: each repeat its own order
            done = subprocess.run([sys.executable, "-m", "evalkit.refusal_timing", *base, "--repeats", "1", "--keep", "--seed", str(seed + i), "--json", str(path)], capture_output=True, text=True)
            if done.returncode:
                raise RuntimeError(f"process {i} failed:\n{done.stdout[-500:]}\n{done.stderr[-800:]}")
            children.append(json.loads(path.read_text()))
    return combine(children)


def render(result: dict) -> str:
    lines = [f"world: {result.get('world')}; entries of each document: {result['entries']}; people in the world: {result['people']}", "",
             "| route / level / label | median hidden (ms) | median missing (ms) | gap (ms) | 95 % interval of the gap (ms) | spread of the gap over repeats (ms) | text reads |", "|---|---|---|---|---|---|---|"]
    for k, v in result.items():
        if isinstance(v, dict) and "gap_ms" in v:
            lines.append(f"| {k} | {v['hidden_ms']:.4f} | {v['missing_ms']:.4f} | {v['gap_ms']:+.4f} | [{v['gap_ci95_ms'][0]:+.4f}, {v['gap_ci95_ms'][1]:+.4f}] | {v['gap_spread_ms']:.4f} | {v['text_reads']} |")
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    args = list(argv)
    opt = {"--level": "both", "--n": "300", "--repeats": "7", "--people": "0", "--world": "multistate", "--json": None, "--control": None, "--seed": "0"}
    for k in opt:
        if k in args:
            i = args.index(k)
            opt[k] = args[i + 1]
            del args[i : i + 2]
    procs, keep, collector_off = "--procs" in args, "--keep" in args, "--collector-off" in args
    args = [a for a in args if a not in ("--procs", "--keep", "--collector-off")]
    levels = {"both": ("host", "http"), "all": ("host", "http", "engine")}.get(opt["--level"], (opt["--level"],))
    from .http_replay import tree_state

    before = tree_state()
    if procs:
        result = run_in_processes(argv, int(opt["--repeats"]))
    else:
        result = run(levels, int(opt["--n"]), int(opt["--repeats"]), int(opt["--people"]), opt["--world"], opt["--control"], keep, int(opt["--seed"]), collector_off)
    if tree_state() != before:
        raise SystemExit("the code changed while the run was timing: the numbers belong to no one commit; nothing was written")
    if not keep:
        for v in result.values():
            if isinstance(v, dict):
                v.pop("_runs", None)
    result["people_arg"] = int(opt["--people"])  # what was asked for (0: the world's own cast); `people` is what the world holds
    result["repo"] = repo_kind()  # where the timed worlds kept their documents (STATEGATE_TIMING_REPO)
    result["commit"], result["tree_clean"] = before  # the commit the numbers were made by and whether the code was that commit's (`merge_timing` refuses anything else)
    print(render(result))
    if opt["--json"]:
        Path(opt["--json"]).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
