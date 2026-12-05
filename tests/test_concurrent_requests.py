"""Many requests at once, while people act and a workflow is released: no exception, and every answer is the one a fresh world
gives for the state the request saw.

Readers ask ONLY through the document service (list, get, keyword search) for several people, and go on until every writer has
finished (a writer that cannot get in fails the test: readers must not hold off an action or a release); actors take steps
(submit, approve) on documents of the official-document workflow; one thread releases another version of the simple workflow and
rolls it back, again and again. Every change of the world bumps `world.seq` under the writer lock, and `world.on_change` keeps
the TEXT of every released workflow and every document's history at that number. The service holds the reader lock for the whole
of a request, and notes `world.seq` inside it: one state, one number. Afterwards every answer is compared with the answer of a
world built fresh, single-threaded, from the kept text and histories (the oracle never uses the timelines or machines of the live
world, so a release that did not reach a document is a difference).

STRESS_ROUNDS (default 3) sets how many times the whole run is repeated.
"""

import array
import functools
import time
import os
import random
import threading
from pathlib import Path

from docflow import Machine
from docflow.access_control.enforcement import NotFound
from docflow.document_service.service import DocumentService
from docflow.stores.documents import Document
from docflow.stores.search_index import Corpus
from docflow.stores.state_history import Timeline
from docflow.stores.workflow_releases import sha256_text
from docflow.stores.world import World
from docflow.support.model import Refused
from conftest import WORKFLOWS
from test_workflow_release import go_live

SIMPLE, OFFICIAL = "card1_policy_analysis_simple", "card7_official_document"
TEXT = {n: (WORKFLOWS / f"{n}.yml").read_text(encoding="utf-8") for n in (SIMPLE, OFFICIAL)}
WIDER = TEXT[SIMPLE].replace("      - { who: author, serve: latest, find: latest }", "      - { who: [author, unit], serve: latest, find: latest }")
ROUNDS = int(os.environ.get("STRESS_ROUNDS", "3"))
RECORDED = 300  # the first requests of each reader thread that are checked against a fresh world
USERS = ("a", "b", "c", "d", "e")


def build():
    machines = {SIMPLE: Machine.load(WORKFLOWS / f"{SIMPLE}.yml"), OFFICIAL: Machine.load(WORKFLOWS / f"{OFFICIAL}.yml")}
    world = World(dict(machines))
    world.set_release_rights(release_by="anyone", approve_by="anyone")
    world.add_org("O1")
    for u, unit in (("a", "U1"), ("b", "U1"), ("c", "U2"), ("d", "U1"), ("e", "U2")):
        world.add_user(u, "O1", unit=unit)
    world.add_workspace("W1", "O1", members={u: "viewer" for u in USERS} | {"a": "contributor"})
    corpus = Corpus([], array.array("f"))
    for i in range(6):
        world.add_document(f"s{i}", "W1", "a", SIMPLE)
        corpus.add(f"s{i}", 1, [f"analysis number {i} on fiscal policy"])
        if i % 2:
            world.act(f"s{i}", "a", "mark_finalized")
    for i in range(6):
        world.add_document(f"o{i}", "W1", "a", OFFICIAL, assign={"approvers": ["b", "d"], "signer": ["b"]},
                           attrs={"secrecy": "B" if i % 2 else "R", "recipient_post": "clerk", "recipient_unit": "U2"})
        corpus.add(f"o{i}", 1, [f"official letter {i} on fiscal policy"])
    return world, corpus


def keep(world, kept):
    """The state of the world at this number: the TEXT of every workflow's released version, and every document's history."""
    kept[world.seq] = ({n: info["text"] for n, info in world.released.items()},
                       {d.id: (d.workspace, d.owner, d.workflow, d.timeline.entries, frozenset(d.invited)) for d in world.documents.values()})


@functools.lru_cache(maxsize=None)
def machine_of(text):
    return Machine.from_text(text)


def fresh(world, kept, seq):
    """A world built single-threaded for state `seq`: every document's history under the machine read from the released TEXT."""
    texts, docs = kept[seq]
    machines = {n: machine_of(t) for n, t in texts.items()}
    w = World(dict(machines))
    w.orgs, w.users, w.workspaces, w.digest = set(world.orgs), dict(world.users), dict(world.workspaces), world.digest
    for doc_id, (ws, owner, wf, entries, invited) in docs.items():
        w.documents[doc_id] = Document(doc_id, ws, owner, wf, Timeline(machines[wf], entries), set(invited))
    return w


def ask(service, op):
    """One request, only through the document service (it holds the reader lock for the whole call)."""
    kind, user = op[0], op[1]
    if kind == "list":
        return [(x.id, x.version, x.state, x.guidance) for x in service.list_documents(user)]
    if kind == "get":
        try:
            got = service.get_document(user, op[2])
            return got["version"], got["state"], got["guidance"]
        except NotFound:
            return "not found"
    if kind == "search":
        return [(h.doc, h.version) for h in service.search(user, "fiscal policy", 20)]
    raise ValueError(kind)


def one_round(seed, deadline=90):
    rng = random.Random(seed)
    world, corpus = build()
    service = DocumentService(world, corpus)
    seen_at = threading.local()
    record = service.enforcement.record

    def noting(*args, **kwargs):  # called inside the service's reader lock: the number of the state the answer was made in
        seen_at.seq = world.seq
        return record(*args, **kwargs)

    service.enforcement.record = noting
    kept, seen, errors = {}, [], []
    keep(world, kept)
    world.on_change = lambda w: keep(w, kept)
    stop = threading.Event()
    docs = list(world.documents)

    def reader(n):
        r = random.Random(seed * 100 + n)
        done = 0
        try:
            while not stop.is_set():  # readers go on until every writer has finished: a writer that cannot get in is a failure
                user = r.choice(USERS)
                op = r.choice([("list", user), ("get", user, r.choice(docs)), ("search", user)])
                answer = ask(service, op)
                done += 1
                if done <= RECORDED:  # only the first requests of each reader are kept to be checked
                    seen.append((seen_at.seq, op, answer))
        except Exception as error:  # noqa: BLE001  (any error is a failure of the test)
            errors.append(repr(error))

    def actor(doc_id):
        try:
            for user, action in (("a", "submit"), ("b", "approve"), ("d", "approve"), ("b", "sign")):
                try:
                    world.act(doc_id, user, action, **({"input": {}} if action != "sign" else {}))
                except Refused:
                    pass
        except Exception as error:  # noqa: BLE001
            errors.append(repr(error))

    def releaser():
        try:
            for _ in range(6):
                assert go_live(world, SIMPLE, by="a", text=WIDER)["accepted"]
                assert go_live(world, SIMPLE, by="a", sha=sha256_text(TEXT[SIMPLE]))["accepted"]
        except Exception as error:  # noqa: BLE001
            errors.append(repr(error))

    readers = [threading.Thread(target=reader, args=(n,)) for n in range(6)]
    writers = [threading.Thread(target=actor, args=(f"o{i}",)) for i in range(6)] + [threading.Thread(target=releaser)]
    for t in readers + writers:
        t.start()
    end = time.monotonic() + deadline
    for t in writers:
        t.join(max(0.0, end - time.monotonic()))
    starved = any(t.is_alive() for t in writers)
    stop.set()
    for t in readers:
        t.join(120)
    assert not starved, f"a writer did not finish in {deadline} s while requests kept coming: readers held off an action or a release"
    assert not any(t.is_alive() for t in readers)
    assert errors == [], errors[:3]
    worlds = {}
    wrong = []
    for seq, op, answer in seen:
        if seq not in worlds:
            w = fresh(world, kept, seq)
            worlds[seq] = DocumentService(w, corpus)
        expected = ask(worlds[seq], op)
        if expected != answer:
            wrong.append((seq, op, answer, expected))
    return len(seen), len(kept), wrong


def rss_mb() -> float | None:
    """This process's resident memory now (Linux), in MB."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def test_concurrent_requests_actions_and_releases_give_the_answers_of_their_state():
    total = states = 0
    memory = []
    for r in range(ROUNDS):
        n, k, wrong = one_round(r)
        assert wrong == [], wrong[:3]
        total, states = total + n, states + k
        memory.append(rss_mb())
    assert total > 0 and states > 12 * ROUNDS
    print(f"\nconcurrency: {ROUNDS} rounds, {total} requests checked, {states} states")  # shown with -s
    if memory[0] is not None:
        step = max(1, ROUNDS // 10)
        print("memory after rounds (MB): " + ", ".join(f"{i + 1}: {memory[i]:.0f}" for i in range(0, ROUNDS, step)) + f", last: {memory[-1]:.0f}")
