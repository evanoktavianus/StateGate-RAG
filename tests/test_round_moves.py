"""`evalkit.round_moves`: a member leaves the group an approval names during its round, on the fixture, engine against oracle."""

from evalkit import round_moves as rm


def test_the_fixture_is_a_workflow_whose_counted_actions_name_a_group():
    m = rm.spec().machine()
    assert set(m.states) == {"review", "board", "done"}
    assert all("group" in repr(t.by) for s in ("review", "board") for t in m.states[s].values())


def test_every_walk_moves_one_member_out_in_the_middle_of_a_round():
    ws = rm.walks()
    assert len(ws) == 2 * len(rm.COMMITTEE) * len(rm.COMMITTEE)
    for w in ws:
        moves = [s for s in w["steps"] if s[0] == "move"]
        assert len(moves) == 1 and moves[0][1] in rm.COMMITTEE


def test_on_the_clean_engine_every_step_agrees_with_the_oracle():
    r = rm.check()
    assert r["compared"] > 0 and r["disagreements"] == 0, r["first"]


def test_an_engine_that_does_not_see_the_move_is_found(monkeypatch):
    from docflow.stores.world import World

    real = World.add_user

    def keeps_groups(self, id, org=None, groups=(), *args, **kw):  # the move is not taken: the member stays in the group
        if id in self.users and not groups:
            groups = self.users[id].groups
        return real(self, id, org, groups, *args, **kw)

    monkeypatch.setattr(World, "add_user", keeps_groups)
    r = rm.check()
    assert r["disagreements"] > 0
