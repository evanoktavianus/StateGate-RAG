"""The preview of an approval is information for the approver and does not hold anything up: the digest of its rows does not depend on their order,
ordinary activity does not stop an approval, and the work of a release does not stop other threads."""

import threading
import time

import pytest

from docflow import Machine
from docflow.stores.workflow_releases import rows_digest
from docflow.stores.world import World
from test_release_rules import SIMPLE, TEXT, WIDER, simple_world


def preview(world, name, release_id, by="c"):
    return world.approve_release(name, release_id, by=by, text_sha=None, dry_run=True)


def test_the_digest_of_the_rows_is_the_same_in_any_order_and_differs_for_other_rows():
    rows = [("gain", f"d{i}", f"u{i % 7}", "open", "x") for i in range(500)]
    assert rows_digest(rows) == rows_digest(list(reversed(rows))) and rows_digest(rows) != rows_digest(rows[:-1])
    swapped = [(k, d, "other" if p == "u3" else p, m, c) for k, d, p, m, c in rows]
    assert rows_digest(swapped) != rows_digest(rows) and rows_digest(swapped).split(":")[0] == rows_digest(rows).split(":")[0]  # same count, other people


def test_new_documents_while_the_approver_reads_the_preview_do_not_stop_the_approval_however_busy_the_workflow_is():
    world = simple_world()
    pend = world.release(SIMPLE, by="a", text=WIDER)
    stop = threading.Event()

    def busy():
        i = 0
        while not stop.is_set():
            world.add_document(f"n{i}", "W1", "a", SIMPLE)
            world.invite(f"n{i}", "c")
            i += 1
            stop.wait(0.05)

    t = threading.Thread(target=busy)
    t.start()
    try:
        shown = preview(world, SIMPLE, pend["release_id"])
        assert shown["would_approve"] and shown["sha256"] == pend["sha256"]
        time.sleep(0.5)  # the approver reads
        outcome = world.approve_release(SIMPLE, pend["release_id"], by="c", text_sha=shown["sha256"])
    finally:
        stop.set()
        t.join(5)
    assert outcome["status"] == "accepted"


def test_invitations_refuse_a_person_the_world_does_not_know():
    from docflow.support.model import Refused

    world = simple_world()
    with pytest.raises(Refused, match="not a known person"):
        world.invite("d1", "nobody")
    assert "nobody" not in world.documents["d1"].invited


def test_other_threads_are_not_held_up_while_a_release_and_its_approval_are_worked_out():
    """A thread that only ticks every millisecond sees no gap longer than a fraction of a second while a release with a very large impact is
    previewed and approved: no step of the work is one long call that holds up every other thread."""
    world = World({SIMPLE: Machine.from_text(TEXT[SIMPLE])})
    world.set_release_rights(release_by="anyone", approve_by="anyone")
    world.add_org("O1")
    for i in range(88):
        world.add_user(f"u{i}", "O1", unit="U1")
    world.add_workspace("W1", "O1", members={f"u{i}": "viewer" for i in range(88)})
    for i in range(1500):
        world.add_document(f"d{i}", "W1", "u0", SIMPLE)
    gaps, stop = [], threading.Event()

    def ticker():
        last = time.perf_counter()
        while not stop.is_set():
            time.sleep(0.001)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    t = threading.Thread(target=ticker)
    t.start()
    time.sleep(0.1)
    started = time.perf_counter()
    try:
        pend = world.release(SIMPLE, by="u0", text=WIDER)
        shown = world.approve_release(SIMPLE, pend["release_id"], by="u1", text_sha=None, dry_run=True)
        assert len(shown["impact"]["gains"]) > 100_000  # the report is large
        world.approve_release(SIMPLE, pend["release_id"], by="u1", text_sha=pend["sha256"])
        took = time.perf_counter() - started
    finally:
        stop.set()
        t.join(5)
    during = gaps[10:]
    print(f"\nrelease, preview and approval of {took:.1f} s: longest gap of a 1 ms ticker {max(during) * 1000:.0f} ms, {len(during)} ticks")
    assert took > 0.3 and max(during) < 0.5, (took, max(during))  # the yield count in test_row_digest.py is the guard; this is a sanity bound on a busy machine
