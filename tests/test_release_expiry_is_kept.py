"""An approval that finds a pending release expired is kept in the repository at once, and a world loaded from the repository then
refuses to approve it, on both stores.

A release expires when the time allowed has passed (`pending_ttl`), when the person who made it may no longer release, or when the checks
made again at the approval fail (`approve_release`). Every attempt is kept in the release log, with a store in the repository too
(src/docflow/stores/workflow_releases.py). The expiry is checked in the repository right after the refused call, with nothing written in
between; and, in a test of its own, a world loaded afterwards must refuse the approval, also when what blocked it is gone by then (the
document the world lacked is held, the document in a state the new version lacks has moved on).
"""

import pytest

from docflow.stores.workflow_releases import ReleaseRefused, sha256_text
from docflow.stores.world_store import WriteThrough, open_world
from test_release_rules import REOPEN, after_the_approval_is_evaluated
from test_release_rules_on_both_stores import (OLD, RIGHTS, SIMPLE, WIDER, WIDER_SHA, again, another_process_adds_a_document, h, loaded,  # noqa: F401
                                               pending_ids, reach, two_documents)
from test_workflow_release import go_live, simple_world, provider

# REOPEN with `finalized` named `done`: a document in `finalized` cannot be read under it
REOPEN_RENAMED = REOPEN.replace("finalized", "done").replace("mark_done", "mark_finalized")
assert REOPEN_RENAMED != REOPEN and "\n  finalized:" not in REOPEN_RENAMED and "\n  done:" in REOPEN_RENAMED


def time_passed(h, again, monkeypatch):  # noqa: F811
    world = two_documents(h)
    n = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    world.pending_ttl = -1  # already past
    return world, n, WIDER_SHA, "time allowed", lambda: None


def releaser_lost_the_right(h, again, monkeypatch):  # noqa: F811
    world = two_documents(h)
    n = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    world.set_release_rights(release_by=[{"user": "b@example.test"}], approve_by="anyone")  # the host's rights: not kept in the repository
    return world, n, WIDER_SHA, "may no longer release", lambda: None


def document_the_world_lacked(h, again, monkeypatch):  # noqa: F811
    """d3 appears in the repository after the approval was evaluated; a world loaded afterwards holds it, so nothing blocks there."""
    world = two_documents(h)
    n = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    after_the_approval_is_evaluated(monkeypatch, world, lambda: another_process_adds_a_document(again))
    return world, n, WIDER_SHA, r"does not hold 1 document\(s\)", lambda: None


def document_that_moved_on(h, again, monkeypatch):  # noqa: F811
    """d1 is marked finalized after the approval was evaluated, a state the pending version lacks; another process then reopens it."""
    world = simple_world(WriteThrough(h.repo, provider))
    assert go_live(world, SIMPLE, text=REOPEN)["accepted"]
    pend = world.release(SIMPLE, by="a", text=REOPEN_RENAMED)
    assert pend["status"] == "pending", pend["reasons"]
    after_the_approval_is_evaluated(monkeypatch, world, lambda: world.act("d1", "a", "mark_finalized"))

    def reopen():
        other = open_world(again(), content=provider, **RIGHTS)
        other.act("d1", "b", "reopen")
        assert other.state_of("d1") == "working_document"

    return world, pend["release_id"], sha256_text(REOPEN_RENAMED), "is in state 'finalized', which the new version does not have", reopen


CASES = [time_passed, releaser_lost_the_right, document_the_world_lacked, document_that_moved_on]


@pytest.mark.parametrize("case", CASES, ids=lambda f: f.__name__)
def test_the_expiry_is_in_the_repository_right_after_the_refused_approval(h, again, monkeypatch, case):  # noqa: F811
    world, n, sha, why, _ = case(h, again, monkeypatch)
    with pytest.raises(ReleaseRefused, match=why) as refused:
        world.approve_release(SIMPLE, n, by="c", text_sha=sha)
    assert refused.value.report["status"] == "expired"
    assert (world.release_log[-1]["status"], world.release_log[-1]["release_id"]) == ("expired", n)
    entries = again().releases()
    assert [(e["status"], e["release_id"], e["approved_by"], e["accepted"]) for e in entries if e.get("release_id") == n] == [("expired", n, "c", False)]
    assert not any(e["accepted"] and e["sha256"] == sha for e in entries)


@pytest.mark.parametrize("case", CASES, ids=lambda f: f.__name__)
def test_a_world_loaded_after_the_expiry_refuses_to_approve_it(h, again, monkeypatch, case):  # noqa: F811
    world, n, sha, why, moved_on = case(h, again, monkeypatch)
    with pytest.raises(ReleaseRefused, match=why):
        world.approve_release(SIMPLE, n, by="c", text_sha=sha)
    moved_on()
    for next_world in (open_world(again(), content=provider, **RIGHTS), loaded(again())):
        assert n not in pending_ids(next_world)
        with pytest.raises(ReleaseRefused, match="no pending release"):
            next_world.approve_release(SIMPLE, n, by="d", text_sha=sha)
        assert next_world.workflow_sha(SIMPLE) != sha
    repo = again()
    assert repo.workflows()[SIMPLE][1] != sha and not any(e["accepted"] and e["sha256"] == sha for e in repo.releases())
