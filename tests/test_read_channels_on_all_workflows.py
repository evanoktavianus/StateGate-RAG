"""Read channels after a lost access, ranking with hidden documents in the same index, and requests while a release is approved, on all
eight workflows of the study (`evalkit.paths.WORKFLOWS`).

A PostgreSQL variant skips when DATABASE_URL is not set, unless STATEGATE_REQUIRE_POSTGRES is set: then it fails, so a run that asks for
PostgreSQL cannot pass without it."""

from __future__ import annotations

import array
import os
import threading
from collections import Counter

import pytest

from docflow import Machine
from docflow.document_service.service import DocumentService
from docflow.stores.search_index import Corpus
from evalkit import utility
from evalkit.paths import WORKFLOWS
from evalkit.run import READ as GRID_READ, Run
from evalkit.worlds import build_cast, create_document, load_spec
from test_workflow_release import edited

READ = tuple(c for c in GRID_READ if c not in ("get_version", "tool_get_version"))  # every read channel of the grid but the ones that name a version


def postgres_or_skip() -> None:
    if os.environ.get("DATABASE_URL"):
        pytest.importorskip("psycopg")
        return
    if os.environ.get("STATEGATE_REQUIRE_POSTGRES"):
        pytest.fail("STATEGATE_REQUIRE_POSTGRES is set but DATABASE_URL is not: the PostgreSQL variant was asked for and cannot run")
    pytest.skip("DATABASE_URL is not set: the PostgreSQL repository is not tested")


# ── A person who loses access gets nothing from any read channel ──


@pytest.mark.parametrize("repo", ["memory", "postgres"])
@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_a_person_who_loses_access_at_a_transition_gets_nothing_from_any_read_channel(workflow, repo):
    """Access a state change removes is not kept: after each transition, every person the oracle no longer lets read
    the document gets nothing from the list, the open, the three searches and the agent's list, open and search tools (every kind of search)."""
    if repo == "postgres":
        postgres_or_skip()
    run = Run(workflow, repo=repo, http=False).run()
    prev: dict[tuple, dict] = {}
    lost, served = Counter(), []
    for r in run.records:
        if r["channel"] not in READ:
            continue
        key = (r["path"], r["person"], r["channel"], str(r["target"]))
        before = prev.get(key)
        if before is not None and before["want"] and not r["want"]:
            lost[r["channel"]] += 1
            if r["got"]:
                served.append((r["channel"], r["person"], r["path"], r["got"]))
        prev[key] = r
    assert served == [], served[:5]
    if lost["keyword"]:  # where access is lost at all, it is lost on every channel the grid asks
        assert all(lost[c] for c in ("semantic", "hybrid", "tool_list", "tool_search", "tool_search_semantic", "tool_search_hybrid")), dict(lost)


# ── Hidden documents in the same index change no ranking ────────


@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_hidden_documents_in_the_same_index_never_appear_and_change_no_score(workflow):
    """With the documents a person may not read in the same index (a corpus of eight documents of the workflow, carried to
    different states, three passages a version), keyword, semantic and hybrid search return only versions of the oracle's visible set,
    and the scores and order equal those of an index that holds only the visible documents. The query vector is that of a hidden passage,
    which would rank first if access were not applied."""
    world, corpus, oracle, spec = utility.build(workflow, 8)
    gw = DocumentService(world, corpus)
    compared = outranked = 0
    for person in sorted(spec.people):
        visible = {d: od.access(person, find=True) for d, od in oracle.items() if od.access(person, find=True) is not None}
        hidden = sorted(set(oracle) - set(visible))
        if not visible or not hidden:
            continue
        query = utility.vec(hidden[0], oracle[hidden[0]].version)  # the newest version of a hidden document, exactly
        small = Corpus([], array.array("f"))
        for d in sorted(visible):
            for v in sorted({p.version for p in corpus.passages if p.doc == d}):
                ps = [p for p in corpus.passages if p.doc == d and p.version == v]
                small.add(d, v, [p.content for p in ps], [corpus.vector_of(p) for p in ps])
        gw_small = DocumentService(world, small)
        everything = {d: world.documents[d].timeline.version for d in world.documents}
        top = corpus.similar(query, everything, 1)
        outranked += bool(top) and top[0][1].doc in hidden  # unrestricted, a hidden passage ranks first
        for name, ask in (("keyword", lambda g: g.search(person, utility.QUERY, 50)), ("semantic", lambda g: g.similar(person, query, 50)),
                          ("hybrid", lambda g: g.hybrid(person, utility.QUERY, query, 50))):
            got = [(h.doc, h.version, round(h.score, 9)) for h in ask(gw)]
            assert {(d, v) for d, v, _ in got} <= set(visible.items()), (name, person, got)
            assert got == [(h.doc, h.version, round(h.score, 9)) for h in ask(gw_small)], (name, person)
            compared += 1
    assert compared and outranked, (compared, outranked)


# ── Requests while a release is approved see the old rules or the new ones, whole ──


def anyone_reads(raw) -> None:
    """A widening: every state's first access rule gives anyone the latest version."""
    for state in raw["states"].values():
        state["access"] = [{"who": "anyone", "serve": "latest", "find": "latest"}, *(state.get("access") or [])]


SMALLEST = 1280  # the smallest size of the approval-hold measurement


def hold_world(spec, machine, attrs, store=None):
    world = build_cast(spec, machine, store)
    with world.writing():
        for i in range(SMALLEST):
            create_document(world, spec, attrs, f"h{i:05d}")
    return world


@pytest.mark.parametrize("repo", ["world", "postgres"])
@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_requests_during_an_approval_see_the_old_rules_or_the_new_ones_whole(workflow, repo, tmp_path):
    """A release is one step: "every request ... holds the reader lock from start to end, so no request sees two versions". While a
    widening release is approved, readers ask every person's visible set without pause; each answer is the whole answer under the old rules or
    the whole answer under the new ones, and after the approval every answer is the new one: that of a world built under the new rules from
    the start. 1,280 documents (the smallest size of the approval hold); correctness only, no timing."""
    import secrets

    from docflow.stores.repository import PassageIn
    from docflow.stores.world_store import WriteThrough

    spec = load_spec(workflow)
    attrs = {k: v[0] for k, v in spec.attrs.items()}
    text = spec.workflow_path.read_text(encoding="utf-8")
    wider = edited(text, anyone_reads)
    store = repo_ = None
    if repo == "postgres":
        postgres_or_skip()
        from docflow.stores.postgres_repository import PostgresRepository

        repo_ = PostgresRepository(os.environ["DATABASE_URL"], tmp_path / "files", namespace="ah" + secrets.token_hex(4))
        store = WriteThrough(repo_, lambda d, v: [PassageIn(0, (0, 0), "", f"{d} v{v}", None)])
    try:
        world = hold_world(spec, spec.machine(), attrs, store)
        people = sorted(world.users)
        old = {u: (world.visible(u, for_search=True), world.visible(u, for_search=False)) for u in people}
        reference = hold_world(spec, Machine.from_text(wider), attrs)
        new = {u: (reference.visible(u, for_search=True), reference.visible(u, for_search=False)) for u in people}
        assert old != new  # the release widens
        pend = world.release(spec.workflow, by=people[0], text=wider)
        assert pend["status"] == "pending", pend
        stop, seen, wrong = threading.Event(), Counter(), []

        def reader(k):
            i = k
            while not stop.is_set():
                u = people[i % len(people)]
                with world.reading():
                    answer = (world.visible(u, for_search=True), world.visible(u, for_search=False))
                seen["old" if answer == old[u] else "new" if answer == new[u] else "mixed"] += 1
                if answer not in (old[u], new[u]):
                    wrong.append(u)
                i += 1

        threads = [threading.Thread(target=reader, args=(k,)) for k in range(4)]
        for t in threads:
            t.start()
        approver = next(u for u in people if u != people[0])
        world.approve_release(spec.workflow, pend["release_id"], by=approver, text_sha=pend["sha256"])
        for _ in range(6000):  # readers go on after the swap (at most a minute)
            if seen["new"] >= 4:
                break
            threading.Event().wait(0.01)
        stop.set()
        for t in threads:
            t.join(60)
        assert wrong == [] and seen["mixed"] == 0, (seen, wrong[:3])
        assert {u: (world.visible(u, for_search=True), world.visible(u, for_search=False)) for u in people} == new
    finally:
        if repo_ is not None:
            repo_.drop_all()
            repo_.close()
