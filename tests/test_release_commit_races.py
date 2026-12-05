"""What changes between the evaluation of a release or an approval (no lock held) and its commit (under the writer lock), and what a preview says."""

import pytest

from docflow.stores.workflow_releases import ReleaseRefused
from docflow.stores.world_store import approve_pending
from test_release_rules import SIMPLE, WIDER, after_the_approval_is_evaluated, simple_world


def a_third_version():
    text = WIDER.replace("serve: latest, find: latest }", "serve: latest, find: latest, guidance: \"other\" }", 1)
    assert text != WIDER
    return text


def test_two_approvals_of_one_release_that_meet_leave_one_accepted_entry_and_no_expired_one(monkeypatch):
    world = simple_world()
    pend = world.release(SIMPLE, by="a", text=WIDER)
    after_the_approval_is_evaluated(monkeypatch, world, lambda: (monkeypatch.undo(), approve_pending(world, SIMPLE, pend["release_id"], by="b")))
    with pytest.raises(ReleaseRefused):
        world.approve_release(SIMPLE, pend["release_id"], by="c", text_sha=pend["sha256"])
    assert [e["status"] for e in world.release_log if e.get("release_id") == pend["release_id"]] == ["accepted"]


def test_a_release_that_was_replaced_by_another_approval_after_it_was_evaluated_does_not_go_live(monkeypatch):
    world = simple_world()
    first = world.release(SIMPLE, by="a", text=WIDER)
    second = world.release(SIMPLE, by="a", text=a_third_version())
    assert first["status"] == second["status"] == "pending"
    after_the_approval_is_evaluated(monkeypatch, world, lambda: (monkeypatch.undo(), approve_pending(world, SIMPLE, second["release_id"], by="b")))
    with pytest.raises(ReleaseRefused):
        world.approve_release(SIMPLE, first["release_id"], by="c", text_sha=first["sha256"])
    assert world.workflow_sha(SIMPLE) == second["sha256"]


def test_a_releaser_whose_right_is_taken_away_after_the_release_was_evaluated_is_refused(monkeypatch):
    world = simple_world()
    evaluate = world._evaluate

    def evaluated(*args, **kwargs):
        out = evaluate(*args, **kwargs)
        if not kwargs.get("approving"):
            world.set_release_rights(release_by=[{"user": "b@example.test"}], approve_by="anyone")
        return out

    monkeypatch.setattr(world, "_evaluate", evaluated)
    assert world.release(SIMPLE, by="a", text=WIDER)["status"] == "refused"


def test_a_preview_of_a_release_by_a_person_who_may_not_release_says_refused():
    world = simple_world()
    world.set_release_rights(release_by=[{"user": "b@example.test"}], approve_by="anyone")
    assert world.release(SIMPLE, by="a", text=WIDER, dry_run=True)["status"] == "refused"


def test_a_grant_to_the_organization_cannot_be_made_because_nobody_could_hold_it():
    world = simple_world()
    with pytest.raises(ValueError, match="organization"):
        world.set_release_rights(release_by="organization", approve_by="organization")
    assert all(world._may(u, "release") is None for u in world.users)  # the rights the world had are still in force (anyone)
