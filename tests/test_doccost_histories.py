"""The history-cost test: the loops of the workflows, lengthening that changes neither state, versions nor access, and the oracle check."""
from pathlib import Path

import pytest

from docflow import Machine
from docflow.stores.world import World
from evalkit.doccost import histories

ROOT = Path(__file__).resolve().parents[1]
WF = "policy_analysis_team_single"


@pytest.mark.parametrize("path", sorted((ROOT / "workflows").glob("*.yml")), ids=lambda p: p.stem)
def test_every_loop_is_simple_and_returns_to_its_state(path):
    m = Machine.load(path)
    for kind in ({}, {"group": "none"}, {"secrecy": "B"}):
        for start, loop in histories.loops(m, kind).items():
            state = start
            for action in loop:
                t = m.states[state][action]
                assert action != "upload" and t.event is None and t.requires is None and not t.assign and not t.choose and t.applies(kind)
                state = t.to
            assert state == start and len(loop) >= 2


def build_world() -> World:
    w = World({WF: Machine.load(ROOT / "workflows" / f"{WF}.yml")})
    w.add_org("O")
    w.add_user("lead", org="O", unit="U1", positions=("leadership",))
    w.add_user("chair", org="O", unit="U1")
    w.add_user("mate", org="O", unit="U1")
    w.add_user("gh", org="O", unit="U1", positions=("group_head",), groups=("g1",))
    w.add_user("filer", org="O", unit="U1", positions=("filing",))
    w.add_user("far", org="O", unit="U2")
    w.add_workspace("W", "O", {"chair": "contributor", "mate": "contributor"})
    new = lambda d, group="g1": w.add_document(d, "W", "chair", WF, creator="lead", assign={"chair": ["chair"], "team": ["mate"]}, attrs={"group": group})
    new("working")
    new("review")
    w.act("review", "chair", "submit_for_review")
    new("submitted")
    w.act("submitted", "chair", "submit_for_review")
    w.act("submitted", "gh", "pass_to_leadership")
    new("handed")
    for who, a in (("chair", "submit_for_review"), ("gh", "pass_to_leadership"), ("chair", "hand_over")):
        w.act("handed", who, a)
    new("nogroup", "none")
    w.act("nogroup", "chair", "submit_without_group")
    new("revised")
    for who, a in (("chair", "submit_for_review"), ("gh", "request_revision"), ("chair", "upload")):
        w.act("revised", who, a)
    return w


def test_lengthening_in_the_present_state_keeps_state_versions_and_access():
    w = build_world()
    before = histories.visible_sets(w)
    old = {d: doc.timeline for d, doc in w.documents.items()}
    done = histories.lengthen(w, 5, "append")
    # 'handed' has no loop; 'working' never reached the group head's review and 'revised' reached it at an older version: a round now
    # would change the version as of entering that state
    assert done["unchanged"] == {f"{WF} / no loop from this state": 1, f"{WF} / a round of the loop changes what decides access": 2}
    assert sum(done["lengthened"].values()) == 3
    for d, doc in w.documents.items():
        t0, t = old[d], doc.timeline
        assert t.state == t0.state and t.version == t0.version and t.assigned() == t0.assigned() and t.choices() == t0.choices()
        assert t.entries[: len(t0.entries)] == t0.entries  # only appended
        assert not any(e[0] == "version" for e in t.entries[len(t0.entries):])  # no upload
        assert len(doc.shas) == len(doc.actors) == len(t.entries)
        if d not in ("handed", "working", "revised"):
            assert len(t.entries) >= 5 * len(t0.entries)
    assert histories.same_access(before, w)["ok"]
    assert done["entries"]["mean"] > done["entries_before"]["mean"] and done["entries"]["documents"] == 6
    assert done["walks"]["nogroup"]["loop"] == ["return", "submit_without_group"]  # its own path, not the group head's


def test_a_round_that_would_change_access_is_undone(monkeypatch):
    w = build_world()
    old = {d: (doc.timeline, list(doc.actors)) for d, doc in w.documents.items()}
    calls = iter(range(10 ** 6))
    monkeypatch.setattr(histories, "access_signature", lambda t: next(calls))  # every round looks as if it changed something
    done = histories.lengthen(w, 5, "append")
    assert not done["lengthened"]
    assert sum(v for k, v in done["unchanged"].items() if k.endswith("changes what decides access")) == 5
    for d, doc in w.documents.items():
        assert doc.timeline is old[d][0] and doc.actors == old[d][1]


def test_the_oracle_takes_the_same_walks_and_agrees():
    w = build_world()
    originals = {d: doc.timeline for d, doc in w.documents.items()}
    done = histories.lengthen(w, 4, "append")
    sample = histories.oracle_sample(done, w, per_group=2)
    assert {w.documents[d].timeline.state for d in sample} == {"group_head_review", "submitted"}
    res = histories.oracle_check(w, done, originals, sample, sorted(w.users))
    assert res["ok"], res
    assert res["answers_compared"] == len(sample) * len(w.users) * 2


def test_the_oracle_check_reports_a_walk_it_refuses():
    w = build_world()
    originals = {d: doc.timeline for d, doc in w.documents.items()}
    done = histories.lengthen(w, 3)
    done["walks"]["review"]["steps"] = [("far", a, i, e) for _, a, i, e in done["walks"]["review"]["steps"]]  # someone the workflow does not let act
    res = histories.oracle_check(w, done, originals, ["review"], sorted(w.users))
    assert not res["ok"] and res["actions_refused_by_oracle"] > 0


def test_walks_rebuilt_from_creation_loop_on_the_way_and_end_as_before():
    w = build_world()
    before = histories.visible_sets(w)
    old = {d: doc.timeline for d, doc in w.documents.items()}
    done = histories.lengthen(w, 6)
    assert done["by_method"] == {"walk": 5, "append": 0}
    # 'working' is still in its first state and never passed the review a loop goes through: no round leaves its access unchanged
    assert done["unchanged"] == {f"{WF} / a round of the loop changes what decides access": 1}
    assert list(done["walk_failures"].values()) == [1]
    for d, doc in w.documents.items():
        t0, t = old[d], doc.timeline
        k = histories.creation_length(t0)
        assert t.entries[:k] == t0.entries[:k] and t.entries[-1] == t0.entries[-1]
        assert t.state == t0.state and t.version == t0.version and t.assigned() == t0.assigned() and t.choices() == t0.choices()
        assert all(t.version_at(s) == t0.version_at(s) for s in w.workflows[WF].states)
        assert [e for e in t.entries if e[0] == "version"] == [e for e in t0.entries if e[0] == "version"]  # the same uploads, no more
        assert len(doc.shas) == len(doc.actors) == len(t.entries)
        if d != "working":
            assert len(t.entries) >= 6 * len(t0.entries)
    assert done["walks"]["revised"]["method"] == "walk"  # looped before its upload, which a loop now would not allow
    # an end state with no loop, lengthened on its way: not in its first state (a round there would give it a version as of entering the
    # review it had not yet reached) but at the review, the earliest looping state where a round leaves access unchanged
    assert done["walks"]["handed"]["state"] == "group_head_review"
    assert histories.same_access(before, w)["ok"]
    res = histories.oracle_check(w, done, old, sorted(done["walks"]), sorted(w.users))
    assert res["ok"], res
    assert res["methods"] == {"walk": 5, "append": 0}


def test_a_walk_that_cannot_be_rebuilt_falls_back_and_is_counted(monkeypatch):
    w = build_world()
    def refuse(*a, **k):
        raise histories._Undo("no action reproduces entry 0 of the stored history")
    monkeypatch.setattr(histories, "_replay_one", refuse)
    done = histories.lengthen(w, 4)
    assert done["by_method"]["walk"] == 0 and done["by_method"]["append"] == 3
    assert sum(done["walk_failures"].values()) == 6
    assert sum(done["unchanged"].values()) == 3


def test_a_pilot_subset_covers_every_looping_workflow():
    w = build_world()
    got = histories.subset(w, 3, first=["handed", "absent"])
    assert "handed" in got and len(got) == 3


def test_a_refusal_in_a_later_round_skips_the_document(monkeypatch):
    from docflow import Refused

    w = build_world()
    real = World.act
    calls = {"n": 0}

    def act(self, doc_id, user, action, **kw):
        if doc_id == "review":
            calls["n"] += 1
            if calls["n"] == 6:  # a later round of the loop
                raise Refused("not_permitted")
        return real(self, doc_id, user, action, **kw)

    monkeypatch.setattr(World, "act", act)
    old = w.documents["review"].timeline
    done = histories.lengthen(w, 5, "append")
    assert "review" not in done["walks"] and w.documents["review"].timeline is old
    assert any("later round" in k for k in done["unchanged"])


def test_a_replayed_action_gets_a_later_signature_only_when_it_reads_one():
    # card7: the author's submit (no requirement) is followed in the stored history by the approval and the signer's evidence entry. The
    # replay of the submit must not carry that later signature: the engine refuses an input an action does not declare
    # (assignment_invalid), which left such documents unlengthened.
    from docflow import Refused
    from docflow.stores.state_history import Timeline

    wf = "card7_official_document"
    w = World({wf: Machine.load(ROOT / "workflows" / f"{wf}.yml")})
    w.add_org("O")
    for u in ("drafter", "ap1", "signer"):
        w.add_user(u, org="O", unit="U1")
    w.add_workspace("W", "O", {"drafter": "contributor"})
    w.add_document("d", "W", "drafter", wf, assign={"approvers": ["ap1"], "signer": ["signer"]},
                   attrs={"secrecy": "B", "recipient_post": "p", "recipient_unit": "U1"})
    doc = w.documents["d"]
    k = histories.creation_length(doc.timeline)
    created = (doc.timeline, list(doc.shas), list(doc.actors))
    w.act("d", "drafter", "submit")
    w.act("d", "ap1", "approve")
    evidence = ("evidence", "sign", "signer", {"ref": "r1", "digest": "0" * 64})
    original = Timeline(doc.timeline.machine, doc.timeline.entries + (evidence,))
    actors = list(doc.actors) + ["signer"]

    submit = w.workflows[wf].states["draft"]["submit"]
    assert "signature" not in histories._inputs(submit, list(original.entries[k:k + 12]))
    approve_sig = w.workflows[wf].states["approved"]["sign"]
    assert histories._inputs(approve_sig, [evidence])["signature"] == {"ref": "r1", "digest": "0" * 64}  # a signing step keeps it

    doc.timeline, doc.shas, doc.actors = created
    with pytest.raises(Refused) as refused:  # what the replay sent before: the later signature on the submit
        w.act("d", "drafter", "submit", input={"signature": {"ref": "r1", "digest": "0" * 64}})
    assert refused.value.reason == "assignment_invalid"
    assert doc.timeline.state == "draft"

    n, step = histories._replay_one(w, "d", original, actors, k)
    assert step[1] == "submit" and step[2] == {}
    assert doc.timeline.state == "under_approval" and tuple(doc.timeline.entries) == tuple(original.entries[:k + n])
