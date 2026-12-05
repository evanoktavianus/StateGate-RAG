"""Approving a release of a workflow version: the approver approves the rule text that was released.

A widening release (one that gives more people access) is made by one person and approved by another. These tests state what an approval must do while the
world goes on changing: documents are created, people move, rights change, several people approve at once.
"""

import re
import threading
import time
from pathlib import Path

import pytest

from docflow import Machine
from docflow.stores.workflow_releases import ReleaseRefused, sha256_text
from docflow.stores.world import World
from docflow.stores.world_store import approve_pending

WORKFLOWS = Path(__file__).resolve().parent.parent / "workflows"
S = "card1_policy_analysis_simple"
TEXT = (WORKFLOWS / f"{S}.yml").read_text()
WIDER = TEXT.replace("      - { who: author, serve: latest, find: latest }", "      - { who: [author, unit], serve: latest, find: latest }")
assert WIDER != TEXT


def make_world(ndocs=1, nusers=4):
    w = World({S: Machine.from_text(TEXT)})
    w.set_release_rights(release_by="anyone", approve_by="anyone")
    w.add_org("O1")
    for i in range(nusers):
        w.add_user(f"u{i}", "O1", unit="U1")
    w.add_workspace("W1", "O1", members={f"u{i}": ("contributor" if i == 0 else "viewer") for i in range(nusers)})
    for i in range(ndocs):
        w.add_document(f"d{i}", "W1", "u0", S)
    return w


def reads(w):
    """What every person opens of every document now: {(person, document): version or None}."""
    return {(u, d): w.readable_version(d, u) for d in w.documents for u in w.users}


class Pause:
    """Makes one thread wait, the first time it decides what a person may do on a document while the impact of a release is worked out (the
    impact decides every person's actions on every live document; `world` is the world whose release is worked out)."""

    def __init__(self, world, thread):
        from docflow.stores import workflow_releases as WR

        self.entered, self.go, self.thread, self.done, self.module = threading.Event(), threading.Event(), thread, False, WR
        self.inner = WR._may_take
        WR._may_take = self

    def __call__(self, *args, **kwargs):
        if threading.current_thread() is self.thread and not self.done:
            self.done = True
            self.module._may_take = self.inner  # once: the other threads and later tests decide as before
            self.entered.set()
            assert self.go.wait(20)
        return self.inner(*args, **kwargs)


def preview_in_thread(w, release_id, by, out):
    def run():
        out["preview"] = w.approve_release(S, release_id, by=by, text_sha=None, dry_run=True)

    return threading.Thread(target=run)


def approve_in_thread(w, release_id, by, text_sha, out):
    """Previews the release, then approves it with the digest of its text."""

    def run():
        try:
            w.approve_release(S, release_id, by=by, text_sha=None, dry_run=True)
            out["report"] = w.approve_release(S, release_id, by=by, text_sha=text_sha)
        except ReleaseRefused as e:
            out["refused"] = e.report

    return threading.Thread(target=run)


def test_a_document_created_while_the_preview_is_worked_out_does_not_stop_the_approval():
    w = make_world(ndocs=3, nusers=6)
    p = w.release(S, by="u0", text=WIDER)
    assert p["status"] == "pending"
    out = {}
    t = preview_in_thread(w, p["release_id"], "u1", out)
    pause = Pause(w, t)
    t.start()
    assert pause.entered.wait(20)
    w.add_document("created_meanwhile", "W1", "u0", S)  # while the approver's view of the world is being worked out
    pause.go.set()
    t.join(30)
    assert not t.is_alive()
    preview = out["preview"]
    assert preview["would_approve"] is True and preview["sha256"] == p["sha256"]
    before = reads(w)
    accepted = w.approve_release(S, p["release_id"], by="u1", text_sha=p["sha256"])
    assert accepted["status"] == "accepted" and w.workflow_sha(S) == sha256_text(WIDER)
    after = reads(w)
    new = {(d, u) for (u, d), v in after.items() if v is not None and before.get((u, d)) is None}
    assert ("created_meanwhile", "u2") in new


def test_a_person_who_appears_after_the_preview_and_would_gain_access_does_not_stop_the_approval():
    w = make_world(ndocs=3, nusers=6)
    p = w.release(S, by="u0", text=WIDER)
    preview = w.approve_release(S, p["release_id"], by="u1", text_sha=None, dry_run=True)
    assert "late" not in {r["person"] for r in preview["impact"]["gains"]}
    w.add_user("late", "O1", unit="U1")  # a person the preview did not show, who gains access to every document
    accepted = w.approve_release(S, p["release_id"], by="u1", text_sha=p["sha256"])  # the approver approved the text
    assert accepted["status"] == "accepted" and w.workflow_sha(S) == sha256_text(WIDER)
    assert w.readable_version("d0", "late") is not None


def test_a_release_that_widens_access_can_be_approved_while_documents_are_created():
    w = make_world(ndocs=100, nusers=10)
    stop = threading.Event()

    def create():
        i = 0
        while not stop.is_set():
            w.add_document(f"n{i}", "W1", "u0", S)
            i += 1
            stop.wait(0.2)

    t = threading.Thread(target=create)
    t.start()
    try:
        p = w.release(S, by="u0", text=WIDER)
        assert p["status"] == "pending", p["reasons"]
        w.approve_release(S, p["release_id"], by="u1", text_sha=None, dry_run=True)
        time.sleep(0.5)  # the second person reads the report
        accepted = w.approve_release(S, p["release_id"], by="u1", text_sha=p["sha256"])
    finally:
        stop.set()
        t.join()
    assert accepted["status"] == "accepted"
    assert w.workflow_sha(S) == sha256_text(WIDER)


def test_the_approval_does_not_need_a_preview():
    w = make_world()
    p = w.release(S, by="u0", text=WIDER)
    accepted = w.approve_release(S, p["release_id"], by="u1", text_sha=p["sha256"])  # no dry_run call before it
    assert accepted["status"] == "accepted" and accepted["sha256"] == p["sha256"]
    assert accepted["released_by"] == "u0" and accepted["approved_by"] == "u1"
    assert w.workflow_sha(S) == sha256_text(WIDER)


def test_the_approval_with_the_wrong_text_digest_is_refused_and_leaves_it_pending():
    w = make_world()
    p = w.release(S, by="u0", text=WIDER)
    for wrong in (sha256_text(TEXT), "0" * 64, "not-a-digest", ""):
        with pytest.raises(ReleaseRefused) as refused:
            w.approve_release(S, p["release_id"], by="u1", text_sha=wrong)
        assert any("text_sha" in r for r in refused.value.report["reasons"])
    assert w.workflow_sha(S) != sha256_text(WIDER)
    assert [x["n"] for x in w.pending_releases(S)] == [p["release_id"]]  # still pending
    assert w.approve_release(S, p["release_id"], by="u1", text_sha=p["sha256"])["status"] == "accepted"  # the right digest still approves it
    assert w.workflow_sha(S) == sha256_text(WIDER)


def test_the_approval_without_a_digest_is_refused():
    w = make_world()
    p = w.release(S, by="u0", text=WIDER)
    with pytest.raises(TypeError):
        w.approve_release(S, p["release_id"], by="u1")  # the digest is a required argument
    with pytest.raises(ReleaseRefused) as refused:
        w.approve_release(S, p["release_id"], by="u1", text_sha=None)
    assert any("text_sha" in r for r in refused.value.report["reasons"])
    assert w.workflow_sha(S) != sha256_text(WIDER) and [x["n"] for x in w.pending_releases(S)] == [p["release_id"]]


def test_the_preview_shows_the_digest_and_the_impact_and_changes_nothing():
    w = make_world(ndocs=3, nusers=6)
    p = w.release(S, by="u0", text=WIDER)
    log = len(w.release_log)
    preview = w.approve_release(S, p["release_id"], by="u1", text_sha=None, dry_run=True)
    assert preview["status"] == "preview" and preview["would_approve"] is True and preview["reasons"] == []
    assert preview["sha256"] == p["sha256"] == sha256_text(WIDER) and "seen" not in preview
    assert {r["person"] for r in preview["impact"]["gains"]} == {f"u{i}" for i in range(1, 6)}
    assert w.workflow_sha(S) != sha256_text(WIDER) and len(w.release_log) == log  # nothing changed or logged
    assert [x["n"] for x in w.pending_releases(S)] == [p["release_id"]]


def test_the_right_to_release_is_checked_again_at_the_approval():
    w = make_world()
    w.set_release_rights(release_by={"user": "u0@example.test"}, approve_by="anyone")
    p = w.release(S, by="u0", text=WIDER)
    assert p["status"] == "pending"
    w.set_release_rights(release_by={"user": "u3@example.test"}, approve_by="anyone")  # u0 no longer may release
    with pytest.raises(ReleaseRefused):
        w.approve_release(S, p["release_id"], by="u1", text_sha=p["sha256"])
    assert w.workflow_sha(S) != sha256_text(WIDER)


def test_a_release_that_was_approved_is_never_also_logged_as_expired():
    w = make_world(ndocs=20, nusers=6)
    p = w.release(S, by="u0", text=WIDER)
    out = {}
    slow = approve_in_thread(w, p["release_id"], "u2", p["sha256"], out)
    pause = Pause(w, slow)
    slow.start()
    assert pause.entered.wait(20)
    accepted = approve_pending(w, S, p["release_id"], by="u1")  # another person approves while the first is still checking
    assert accepted["status"] == "accepted"
    pause.go.set()
    slow.join(30)
    assert "refused" in out or "report" not in out  # the first approver gets no second approval
    mine = [e for e in w.release_log if e.get("release_id") == p["release_id"]]
    assert [e["status"] for e in mine] == ["accepted"], [e["status"] for e in mine]


# ── who counts as the same person ──
@pytest.mark.parametrize("spelling", ["U0", " u0", "u0​", "Ｕ０", "u0 ‍", " u0"])
def test_the_releaser_cannot_approve_under_another_spelling_of_their_id(spelling):
    w = make_world()
    try:
        w.add_user(spelling, "O1", unit="U1")  # a different person on record whose id reads the same as the releaser's
    except ValueError:  # an id that cannot be registered cannot approve: the rule on ids below is then what protects the release
        assert spelling not in w.users
        return
    p = w.release(S, by="u0", text=WIDER)
    assert p["status"] == "pending"
    preview = w.approve_release(S, p["release_id"], by=spelling, text_sha=None, dry_run=True)
    assert preview["would_approve"] is False
    with pytest.raises(ReleaseRefused) as refused:
        w.approve_release(S, p["release_id"], by=spelling, text_sha=p["sha256"])
    assert any("different person" in r for r in refused.value.report["reasons"])
    assert w.workflow_sha(S) != sha256_text(WIDER) and [x["n"] for x in w.pending_releases(S)] == [p["release_id"]]  # still pending


@pytest.mark.parametrize("spelling", ["U0", " u0", "u0​", "Ｕ０", "nobody"])
def test_a_person_who_is_not_known_cannot_approve(spelling):
    w = make_world()
    p = w.release(S, by="u0", text=WIDER)
    with pytest.raises(ReleaseRefused):
        w.approve_release(S, p["release_id"], by=spelling, text_sha=p["sha256"])
    assert w.workflow_sha(S) != sha256_text(WIDER)


# ── ids that look like another person's ──
@pytest.mark.parametrize("spelling", ["\u0443\u0030", "\uff35\uff10", "u0\u200b", "\u0430dmin"])  # Cyrillic u + 0, fullwidth, with a zero-width space, Cyrillic a + dmin
def test_a_person_cannot_be_registered_under_an_id_that_looks_like_another_ids(spelling):
    w = make_world()
    with pytest.raises(ValueError, match=r"allowed|ascii|letters") as refused:
        w.add_user(spelling, "O1", unit="U1")
    assert spelling not in w.users, refused.value


# ── how long the world is closed to requests while a release or an approval is committed ──
COMMIT_BOUND_SECONDS = 0.250  # a generous margin: the hold is milliseconds, and what the bound guards against is work done in proportion to the documents


def world_with_distinct_histories(ndocs=2000, nusers=88):
    w = make_world(ndocs=ndocs, nusers=nusers)
    for i in range(ndocs):
        w.documents[f"d{i}"].invited.update({f"u{i % nusers}", f"u{(i // nusers) % nusers}"})
    return w


def test_the_writer_lock_is_held_for_a_short_step_when_a_release_and_its_approval_are_committed():
    """The longest hold of the writer lock by the release and by its approval is within the bound in at least one of three tries: a bound on
    a time is of what the code needs, and a machine busy with other work for a moment must not fail it."""
    longest = []
    for _ in range(3):
        w = world_with_distinct_histories()
        lock = w.lock
        held = []
        lock.on_wait = lambda kind, waited, h: held.append((kind, waited, h))
        p = w.release(S, by="u0", text=WIDER)
        assert p["status"] == "pending"
        w.approve_release(S, p["release_id"], by="u1", text_sha=None, dry_run=True)
        w.approve_release(S, p["release_id"], by="u1", text_sha=p["sha256"])
        assert w.workflow_sha(S) == sha256_text(WIDER)
        writes = [h for kind, _, h in held if str(kind).startswith("w")]
        assert writes, "no writer hold was reported"
        longest.append(max(writes))
        if longest[-1] <= COMMIT_BOUND_SECONDS:
            return
    assert False, f"the writer lock was held {', '.join(f'{x * 1000:.0f}' for x in longest)} ms in three tries (bound {COMMIT_BOUND_SECONDS * 1000:.0f} ms)"


def test_an_approval_works_out_no_impact_and_no_digest_of_rows(monkeypatch):
    """The structural guard of the short hold: what the approval does under the writer lock is the checks and the swap, so the impact of the release
    (every document against every person) and the digest of its rows are never worked out by an approval, however many documents there are."""
    from docflow.stores import world as world_module

    w = world_with_distinct_histories(ndocs=300, nusers=20)
    p = w.release(S, by="u0", text=WIDER)
    assert p["status"] == "pending"
    calls = []
    for name in ("impact", "rows_digest", "widening_rows", "widenings"):
        real = getattr(world_module, name)
        monkeypatch.setattr(world_module, name, lambda *a, _n=name, _r=real, **k: (calls.append(_n), _r(*a, **k))[1])
    w.approve_release(S, p["release_id"], by="u1", text_sha=None, dry_run=True)
    assert "impact" in calls and "rows_digest" in calls  # the preview does work them out: the patched names are the ones in use
    calls.clear()
    w.approve_release(S, p["release_id"], by="u1", text_sha=p["sha256"])
    assert w.workflow_sha(S) == sha256_text(WIDER)
    assert calls == [], f"the approval worked out {calls}"


def test_an_approval_that_is_refused_changes_nothing_and_writes_nothing():
    """A refused approval is not a state of the world: `seq` stays, `on_change` is not called, and the release log gets no entry; the release is
    still pending afterwards and the right approval still makes it live."""
    w = make_world()
    p = w.release(S, by="u0", text=WIDER)
    calls = []
    w.on_change = lambda world: calls.append(world.seq)
    seq, log = w.seq, [dict(e) for e in w.release_log]

    def refused(**kw):
        with pytest.raises(ReleaseRefused):
            w.approve_release(S, p["release_id"], **kw)
        assert w.seq == seq and calls == [] and [dict(e) for e in w.release_log] == log, kw

    refused(by="u1", text_sha="0" * 64)  # the wrong digest
    refused(by="u1", text_sha=None)  # no digest
    refused(by="u0", text_sha=p["sha256"])  # the person who made the release
    refused(by="nobody", text_sha=p["sha256"])  # a person the world does not know
    w.set_release_rights(release_by="anyone", approve_by=[{"user": "u3@example.test"}])
    refused(by="u1", text_sha=p["sha256"])  # a person who does not hold the right to approve
    w.set_release_rights(release_by="anyone", approve_by="anyone")
    assert [x["n"] for x in w.pending_releases(S)] == [p["release_id"]]

    assert w.approve_release(S, p["release_id"], by="u1", text_sha=p["sha256"])["status"] == "accepted"
    assert calls == [w.seq] and w.seq == seq + 1  # the approval is one state of the world
    seq, log, calls[:] = w.seq, [dict(e) for e in w.release_log], []
    refused(by="u2", text_sha=p["sha256"])  # a release that has been approved cannot be approved again, and the attempt writes nothing


def test_a_wrong_or_missing_digest_is_refused_before_the_release_is_judged_to_have_expired_and_writes_nothing():
    w = make_world()
    p = w.release(S, by="u0", text=WIDER)
    assert p["status"] == "pending"
    assert w.release(S, by="u0", text=TEXT + "\n# a comment\n")["status"] == "accepted"  # only a comment differs: it goes live and replaces the pending release
    log, seq = [dict(e) for e in w.release_log], w.seq
    for wrong in ("0" * 64, None):
        with pytest.raises(ReleaseRefused) as refused:
            w.approve_release(S, p["release_id"], by="u1", text_sha=wrong)
        assert refused.value.report["status"] == "refused" and any("text_sha" in r for r in refused.value.report["reasons"])
        assert [dict(e) for e in w.release_log] == log and w.seq == seq  # nothing was written: no entry saying it expired
    with pytest.raises(ReleaseRefused, match="another version has been released since"):  # with the right digest it is judged, and logged, as expired
        w.approve_release(S, p["release_id"], by="u1", text_sha=p["sha256"])
    assert w.release_log[-1]["status"] == "expired"
