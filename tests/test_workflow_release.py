"""Releasing a new version of a workflow to documents already under it.

Saving a file only stages it; `World.release` checks it against every live document and swaps it in, in one step, for all of
them; a rollback is releasing an earlier version; the repository keeps every version, the released one and the release log, and
a restart gives the answers the live world gave. See src/docflow/stores/workflow_releases.py.
"""

import array
import secrets
import shutil
import threading
from pathlib import Path

import pytest

from docflow import Machine
from docflow.document_service.service import DocumentService
from docflow.stores.repository import InMemoryRepository, PassageIn
from docflow.stores.search_index import Corpus
from docflow.stores.workflow_files import WorkflowFiles
from docflow.stores.workflow_releases import sha256_text
from docflow.stores.world import World
from docflow.stores.world_store import WriteThrough, load_world
from conftest import WORKFLOWS
from test_repository import DATABASE_URL, h, pg, vec  # noqa: F401  (the repository fixture, on both implementations)

SIMPLE = "card1_policy_analysis_simple"
OFFICIAL = "card7_official_document"
TEXT = {n: (WORKFLOWS / f"{n}.yml").read_text(encoding="utf-8") for n in (SIMPLE, OFFICIAL)}
# the simple workflow, with the unit added to who reads a working document: colleague b gains the latest version
WIDER = TEXT[SIMPLE].replace("      - { who: author, serve: latest, find: latest }", "      - { who: [author, unit], serve: latest, find: latest }")
assert WIDER != TEXT[SIMPLE]


def edited(text, change):
    """The workflow `text` with `change(raw)` applied to its parsed form and written out again: an edit that does not depend on how the
    file happens to be laid out or on a note it may already hold."""
    import yaml

    from docflow.stores.workflow_definitions import _Loader

    raw = yaml.load(text, Loader=_Loader)
    change(raw)
    return yaml.dump(raw, sort_keys=False, allow_unicode=True)


def with_note(state, note):
    """A change giving a state a guidance note."""
    return lambda raw: raw["states"][state].__setitem__("guidance", note)


def go_live(world, name, *, by="a", approver=None, **kw):
    """Releases a version and, if it is kept pending, has a different known person approve it: the version is live afterwards.
    A release step refused because the world changed while it was checked ("retry") is made again, as a caller would."""

    for _ in range(200):
        report = world.release(name, by=by, **kw)
        if report["status"] == "refused" and any("retry" in r for r in report["reasons"]):
            continue
        break
    if report["status"] == "pending":
        who = approver or next(u for u in world.users if u != by)
        done = world.approve_release(name, report["release_id"], by=who, text_sha=report["sha256"])
        return {**report, **done, "accepted": True}
    return report


def provider(doc_id, version):
    return [PassageIn(0, (0, 0), "", f"{doc_id} v{version} text", tuple(vec(0.1)))]


def people(world):
    """a and b in unit U1, c in U2, d an approver; a workspace all four are in. Any known person may release and approve (a world starts
    with nobody holding either right)."""
    world.set_release_rights(release_by="anyone", approve_by="anyone")
    world.add_org("O1")
    for u, unit in (("a", "U1"), ("b", "U1"), ("c", "U2"), ("d", "U1")):
        world.add_user(u, "O1", unit=unit)
    world.add_workspace("W1", "O1", members={"a": "contributor", "b": "viewer", "c": "viewer", "d": "viewer"})


def simple_world(store=None):
    world = World({SIMPLE: Machine.load(WORKFLOWS / f"{SIMPLE}.yml")}, store)
    people(world)
    if store is not None:  # a world written to a repository runs a workflow only after its first release is approved
        from docflow.stores.world_store import release_all_first_versions

        release_all_first_versions(world, by="a", approved_by="b")
    world.add_document("d1", "W1", "a", SIMPLE)
    return world


def answers(world):
    out = {}
    for user in world.users:
        out[("visible", user)] = (world.visible(user, for_search=True), world.visible(user, for_search=False))
        for doc_id in world.documents:
            out[(doc_id, user)] = (world.readable_version(doc_id, user, for_search=False), world.readable_version(doc_id, user, for_search=True),
                                   world.guidance(doc_id, user))
    for doc_id in world.documents:
        out[(doc_id, "state")] = (world.state_of(doc_id), world.guidance(doc_id))
    return out


def copy(tmp_path, name, text=None):
    target = tmp_path / f"{name}.yml"
    target.write_text(text if text is not None else TEXT[name], encoding="utf-8")
    return target


def touch(path):
    import os

    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))


# ── An edit reaches existing documents only through a release ──────────


def test_an_edit_reaches_an_existing_document_only_after_release(tmp_path):
    path = copy(tmp_path, SIMPLE)
    files = WorkflowFiles(tmp_path)
    world = World(workflows=files)
    people(world)
    assert go_live(world, SIMPLE)["accepted"]  # the first release of a file, approved by a second person
    world.add_document("d1", "W1", "a", SIMPLE)
    assert world.readable_version("d1", "b") is None and world.visible("b") == {}
    before = answers(world)
    path.write_text(WIDER, encoding="utf-8")  # saved: staged, not live
    touch(path)
    assert files.staged(SIMPLE) == WIDER and answers(world) == before and world.readable_version("d1", "b") is None
    report = world.release(SIMPLE, by="a")  # it changes who reads: kept pending, nothing live
    assert report["status"] == "pending" and world.readable_version("d1", "b") is None and files.staged(SIMPLE) == WIDER
    world.approve_release(SIMPLE, report["release_id"], by="d", text_sha=report["sha256"])
    assert world.workflow_sha(SIMPLE) == sha256_text(WIDER)
    assert world.readable_version("d1", "b") == 1 and world.visible("b") == {"d1": 1}  # the existing document follows the release
    assert world.documents["d1"].timeline.machine is files[SIMPLE] and files.staged(SIMPLE) is None
    world.add_document("d2", "W1", "a", SIMPLE)  # and a new one gets the released version too
    assert world.readable_version("d2", "b") == 1
    assert [e["status"] for e in world.release_log] == ["pending", "accepted", "pending", "accepted"]  # the first release, then the saved file


def test_the_impact_report_says_who_gains_and_a_dry_run_changes_nothing():
    world = simple_world()
    before = answers(world)
    report = world.release(SIMPLE, by="a", text=WIDER, dry_run=True)
    assert report["dry_run"] and not report["accepted"] and report["reasons"] == []
    assert {(r["doc"], r["person"], r["mode"], r["before"], r["after"]) for r in report["impact"]["gains"]} == {
        ("d1", "b", "open", None, 1), ("d1", "b", "find", None, 1), ("d1", "d", "open", None, 1), ("d1", "d", "find", None, 1)}
    assert report["impact"]["losses"] == [] and report["impact"]["version_changes"] == []
    assert answers(world) == before and world.release_log == []  # a dry run is not an attempt: nothing is logged


def test_visible_gives_the_released_answer_at_the_next_call():
    world = simple_world()
    assert world.visible("b") == {} and world.visible("b", for_search=False) == {}
    assert go_live(world, SIMPLE, by="a", text=WIDER)["accepted"]
    assert world.visible("b") == {"d1": 1} and world.visible("b", for_search=False) == {"d1": 1}


# ── Refusals: the old version stays in force ──────────────────────────


def refused(world, name, text, why):
    before, log = answers(world), len(world.release_log)
    sha = world.workflow_sha(name)
    report = world.release(name, by="a", text=text)
    assert not report["accepted"] and any(why in r for r in report["reasons"]), report["reasons"]
    assert answers(world) == before and world.workflow_sha(name) == sha  # nothing changed
    assert len(world.release_log) == log + 1 and world.release_log[-1]["accepted"] is False and world.release_log[-1]["reasons"] == report["reasons"]


def test_a_version_without_a_state_a_document_is_in_is_refused():
    world = simple_world()
    world.act("d1", "a", "mark_finalized")
    refused(world, SIMPLE, TEXT[SIMPLE].replace("finalized", "done"), "is in state 'finalized', which the new version does not have")


def official_world():
    world = World({OFFICIAL: Machine.load(WORKFLOWS / f"{OFFICIAL}.yml")})
    people(world)
    world.add_document("o1", "W1", "a", OFFICIAL, assign={"approvers": ["b", "d"], "signer": ["b"]}, attrs={"secrecy": "B", "recipient_post": "clerk", "recipient_unit": "U2"})
    return world


def test_a_version_that_no_longer_allows_a_value_a_document_holds_is_refused():
    world = official_world()
    # a valid version (its rules no longer name B either) that a document holding B cannot be read under
    narrower = TEXT[OFFICIAL].replace("values: [SR, R, T, B]", "values: [SR, R, T]").replace("{ secrecy: B }", "{ secrecy: T }")
    refused(world, OFFICIAL, narrower, "holds secrecy = 'B', which the new version does not allow")


def test_a_version_that_changes_an_action_with_parts_half_collected_is_refused():
    world = official_world()
    world.act("o1", "a", "submit")
    world.act("o1", "b", "approve")  # one of two approvers: recorded, the document stays under approval
    assert world.state_of("o1") == "under_approval" and world.documents["o1"].timeline.given("approve") == ["b"]
    def pass_any(raw):
        for actions in raw["states"].values():
            for t in (actions.get("on") or {}).values():
                if isinstance(t, dict) and (t.get("requires") or {}).get("type") == "approval":
                    t["requires"] = {**t["requires"], "pass": "any" if t["requires"].get("pass") != "any" else "all"}

    changed = edited(TEXT[OFFICIAL], pass_any)
    refused(world, OFFICIAL, changed, "has 1 part(s) of 'approve' recorded in 'under_approval'")
    # a version that leaves that action as it is may be released while the approvals are being collected
    other = edited(TEXT[OFFICIAL], with_note("under_approval", "Under approval (a changed note)."))
    assert other != TEXT[OFFICIAL] and go_live(world, OFFICIAL, by="a", text=other)["accepted"]
    world.act("o1", "d", "approve")
    assert world.state_of("o1") == "approved"


def test_a_version_that_is_not_a_valid_workflow_or_an_unknown_hash_is_refused():
    world = simple_world()
    refused(world, SIMPLE, "name: x\nstates: {}\n", "not a valid workflow")
    before = answers(world)
    report = world.release(SIMPLE, by="a", sha="0" * 64)
    assert not report["accepted"] and "no version" in report["reasons"][0] and answers(world) == before


# ── Rollback ──────────────────────────────────────────────────────────


def test_a_rollback_restores_the_earlier_answers_exactly():
    world = simple_world()
    world.add_document("d2", "W1", "a", SIMPLE)
    world.act("d2", "a", "mark_finalized")
    original = answers(world)
    assert world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])  # a Machine read from a file keeps the text it was read from
    assert go_live(world, SIMPLE, by="a", text=WIDER)["accepted"] and answers(world) != original
    report = go_live(world, SIMPLE, by="a", sha=sha256_text(TEXT[SIMPLE]))
    assert report["accepted"] and report["previous_sha256"] == sha256_text(WIDER)
    assert answers(world) == original


# ── One request, one version ──────────────────────────────────────────


def test_a_release_waits_for_a_request_in_progress_and_the_request_sees_one_version():
    world = simple_world()
    service = DocumentService(world, Corpus([], array.array("f")))
    done = threading.Event()

    def release():
        go_live(world, SIMPLE, by="a", text=WIDER)
        done.set()

    with world.reading():  # a request in progress
        t = threading.Thread(target=release)
        t.start()
        assert not done.wait(0.3)  # the release waits for it
        assert world.readable_version("d1", "b") is None and world.visible("b") == {} and world.workflow_sha(SIMPLE) == sha256_text(TEXT[SIMPLE])
    t.join(5)
    assert done.is_set() and world.readable_version("d1", "b") == 1
    assert [x.id for x in service.list_documents("b")] == ["d1"]


def test_a_thread_that_holds_the_reader_lock_may_read_again_while_a_writer_waits():
    """A waiting writer holds off NEW readers; a thread already reading is told apart by its own count (thread-local) and may read
    again, so a request that reads inside a read (the service inside a harness's `reading()`) cannot deadlock behind a release."""
    import time

    world = simple_world()
    service = DocumentService(world, Corpus([], array.array("f")))
    done = threading.Event()
    with world.reading():
        t = threading.Thread(target=lambda: (go_live(world, SIMPLE, by="a", text=WIDER), done.set()))
        t.start()
        for _ in range(200):
            if world._lock._waiting:
                break
            time.sleep(0.01)
        assert world._lock._waiting == 1  # the release is waiting for this request
        with world.reading():  # re-entry
            assert world.readable_version("d1", "b") is None
        assert [x.id for x in service.list_documents("b")] == []  # the service takes the reader lock again: no deadlock
        assert not done.is_set()
    t.join(5)
    assert done.is_set() and [x.id for x in service.list_documents("b")] == ["d1"]


def test_a_change_asked_for_inside_a_request_is_refused_at_once_not_a_deadlock():
    from docflow.stores.workflow_releases import LockUpgrade

    world = simple_world()
    seq = world.seq
    outcome = []

    def request_that_acts():
        with world.reading():
            try:
                world.act("d1", "a", "mark_finalized")
            except LockUpgrade as error:
                outcome.append(error)

    t = threading.Thread(target=request_that_acts)
    t.start()
    t.join(5)
    assert not t.is_alive() and len(outcome) == 1  # refused at once, with a clear error
    assert world.state_of("d1") == "working_document" and world.seq == seq  # nothing changed
    world.act("d1", "a", "mark_finalized")  # and the lock is free afterwards
    assert world.state_of("d1") == "finalized"


# ── What is recorded: hashes with events and decisions, versions, the log ──


def test_events_decisions_and_the_log_carry_the_released_hash(h):
    world = simple_world(WriteThrough(h.repo, provider))
    old, new = sha256_text(TEXT[SIMPLE]), sha256_text(WIDER)
    assert world.workflow_sha(SIMPLE) == old  # the text the Machine was read from
    go_live(world, SIMPLE, by="a", text=WIDER)
    world.act("d1", "a", "mark_finalized")
    unit = "U1"
    shas = [e["workflow_sha"] for e in h.repo.events(unit, "d1")]
    entries = [e["entry"] for e in h.repo.events(unit, "d1")]
    assert entries == [list(e) for e in world.documents["d1"].timeline.entries]
    assert shas == [old] * (len(shas) - 1) + [new]  # the step after the release was taken under the new version
    service = DocumentService(world, Corpus([], array.array("f")))
    service.list_documents("b")
    assert service.log[-1]["workflow_sha256"] == {SIMPLE: new}
    assert [(n, s) for n, s, _ in h.repo.workflow_versions()] == [(SIMPLE, old), (SIMPLE, new)]
    assert h.repo.workflows()[SIMPLE] == (WIDER, new)
    assert [(e["released_by"], e["approved_by"], e["status"]) for e in h.repo.releases()] == [("a", None, "pending"), ("a", "b", "accepted"), ("a", None, "pending"), ("a", "b", "accepted")]
    assert world.store.in_sync(world)


def test_a_restart_after_a_release_and_a_rollback_gives_the_live_answers(h):
    world = simple_world(WriteThrough(h.repo, provider))
    world.add_document("d2", "W1", "a", SIMPLE)
    world.act("d2", "a", "mark_finalized")
    original = answers(world)
    assert set(world.documents) == {"d1", "d2"}
    assert original[("d1", "b")][:2] == (None, None) and original[("visible", "b")] == ({"d2": 1}, {"d2": 1})  # b reads the finalized d2, not the working d1
    go_live(world, SIMPLE, by="a", text=WIDER)
    world.release(SIMPLE, by="a", text="name: x\nstates: {}\n")  # refused, and logged
    live = answers(world)
    assert live != original  # the release reached the documents already there
    assert live[("d1", "b")][:2] == (1, 1) and live[("visible", "b")] == ({"d1": 1, "d2": 1}, {"d1": 1, "d2": 1})
    again = load_world(h.repo)
    again.set_release_rights(release_by="anyone", approve_by="anyone")  # the rights are the host's, not kept in the repository
    assert answers(again) == live and again.workflow_sha(SIMPLE) == sha256_text(WIDER)
    assert [e["status"] for e in again.release_log] == ["pending", "accepted", "pending", "accepted", "refused"]
    again.store = WriteThrough(h.repo, provider)
    assert go_live(again, SIMPLE, by="a", sha=sha256_text(TEXT[SIMPLE]))["accepted"]  # a rollback, from the restarted world
    for after in (answers(again), answers(load_world(h.repo))):  # b may not read d1 again, in the live world and after a restart
        assert after[("d1", "b")][:2] == (None, None) and after[("visible", "b")] == ({"d2": 1}, {"d2": 1})
    assert answers(again) == original and answers(load_world(h.repo)) == original


def test_a_world_loaded_from_the_repository_has_nobody_who_may_release_unless_the_host_names_them(h):
    """The rights to release and to approve are the host's: they are not kept in the repository, so a restart gives exactly the rights the host
    passes (and none when it passes none), whoever held them before."""
    from docflow.stores.workflow_releases import ReleaseRefused

    world = simple_world(WriteThrough(h.repo, provider))
    go_live(world, SIMPLE, by="a", text=WIDER)
    back = sha256_text(TEXT[SIMPLE])

    bare = load_world(h.repo)
    assert any("may not release" in r for r in bare.release(SIMPLE, by="a", sha=back)["reasons"])

    named = load_world(h.repo, release_by=[{"user": "a@example.test"}], approve_by=[{"user": "d@example.test"}])
    assert any("may not release" in r for r in named.release(SIMPLE, by="b", sha=back)["reasons"])  # not one of those named
    pending = named.release(SIMPLE, by="a", sha=back)
    assert pending["status"] == "pending"  # the rules differ from the live ones
    for who in ("a", "b", "c"):  # the releaser and people not named cannot approve
        with pytest.raises(ReleaseRefused):
            named.approve_release(SIMPLE, pending["release_id"], by=who, text_sha=back)
    assert named.approve_release(SIMPLE, pending["release_id"], by="d", text_sha=back)["status"] == "accepted"
    assert named.workflow_sha(SIMPLE) == back


# ── Starting up: a restart never changes the rules in force ───────────


def test_at_the_start_every_file_is_only_staged_and_the_stored_rules_stay_in_force(tmp_path):
    copy(tmp_path, SIMPLE, WIDER)  # the file on disk differs from what the repository holds
    copy(tmp_path, OFFICIAL)  # the repository holds nothing of this one
    repo = InMemoryRepository()
    repo._workflows[SIMPLE] = (TEXT[SIMPLE], sha256_text(TEXT[SIMPLE]))  # a repository from before versions: one row, no log
    files = WorkflowFiles(tmp_path, stored=repo.workflows())
    assert files.released_info(SIMPLE)["text"] == TEXT[SIMPLE] and files.staged(SIMPLE) == WIDER  # staged, not released
    assert OFFICIAL not in files and files.staged(OFFICIAL) == TEXT[OFFICIAL]  # nothing is released at the start, a new file included
    world = World(workflows=files)
    people(world)
    world.add_document("d1", "W1", "a", SIMPLE)
    assert world.readable_version("d1", "b") is None  # the stored rules are in force


def test_an_old_postgres_repository_keeps_its_rules_after_the_migration(pg, tmp_path, monkeypatch):
    import psycopg
    from psycopg import sql

    from docflow.stores import migrate
    from docflow.stores.postgres_repository import PostgresRepository

    ns = "t" + secrets.token_hex(4)
    files = migrate._files
    monkeypatch.setattr(migrate, "_files", lambda prefix: [p for p in files(prefix) if p.name != "global_002_workflow_versions.sql"])
    old = PostgresRepository(DATABASE_URL, tmp_path / "f", namespace=ns)  # one row per workflow
    try:
        with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
            conn.execute(sql.SQL("INSERT INTO {}.workflows (name, yaml, sha256) VALUES (%s, %s, %s)").format(sql.Identifier(ns)),
                         (SIMPLE, TEXT[SIMPLE], sha256_text(TEXT[SIMPLE])))
        monkeypatch.setattr(migrate, "_files", files)
        repo = PostgresRepository(DATABASE_URL, tmp_path / "f", namespace=ns)  # the migration runs
        assert repo.workflows() == {SIMPLE: (TEXT[SIMPLE], sha256_text(TEXT[SIMPLE]))}
        assert repo.workflow_versions() == [(SIMPLE, sha256_text(TEXT[SIMPLE]), TEXT[SIMPLE])]
        assert [(e["workflow"], e["released_by"], e["accepted"]) for e in repo.releases()] == [(SIMPLE, "migration", True)]
        d = tmp_path / "wf"
        d.mkdir()
        copy(d, SIMPLE, WIDER)
        wf = WorkflowFiles(d, stored=repo.workflows())
        assert wf.staged(SIMPLE) == WIDER and wf.released_info(SIMPLE)["text"] == TEXT[SIMPLE]
        repo.close()
    finally:
        old.drop_all()
        old.close()


def test_a_file_that_is_gone_keeps_its_released_version_in_force(tmp_path, caplog):
    import logging

    path = copy(tmp_path, SIMPLE)
    files = WorkflowFiles(tmp_path)
    world = World(workflows=files)
    people(world)
    assert go_live(world, SIMPLE)["accepted"]  # the first release of a file, approved by a second person
    world.add_document("d1", "W1", "a", SIMPLE)
    released = files[SIMPLE]
    path.unlink()
    with caplog.at_level(logging.WARNING):
        assert files[SIMPLE] is released and world.state_of("d1") == "working_document"
    assert files.missing == {SIMPLE} and any("is gone" in r.message for r in caplog.records)


def test_the_release_check_finds_no_difference_on_the_simple_workflow():
    from evalkit import release_check

    r = release_check.check(SIMPLE)
    assert r["situations"] > 0 and r["refused"] == 0 and r["cases"] > 0 and r["disagreements"] == 0 and r["rules_diverged"] == 0, r
