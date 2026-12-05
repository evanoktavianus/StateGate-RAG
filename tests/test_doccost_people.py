"""The people test: copies of people with their originals' attributes and workspace roles, the namespace of a factor in PostgreSQL, and
the checks (copies as originals, originals unchanged, new people against the oracle and their originals), each shown to catch a fault."""
from dataclasses import replace

from doccost_fixture import tiny, tiny_world  # noqa: F401  (the fixture)
from evalkit.doccost import collection, people, store


def test_copies_have_their_originals_attributes_and_roles():
    w = tiny_world()
    new, wss = people.copy_people(w.users, w.workspaces, 3)
    assert len(new) == 2 * len(w.users)
    assert [u.id for u in new[: len(w.users)]] == [people.copy_id(u, 1) for u in w.users]
    for u in new:
        o, j = people.original_of(u.id)
        assert j in (1, 2) and replace(u, id=o) == w.users[o]
    for wid, ws in wss.items():
        for m, role in w.workspaces[wid].members.items():
            assert ws.members[people.copy_id(m, 1)] == ws.members[people.copy_id(m, 2)] == role
        assert len(ws.members) == 3 * len(w.workspaces[wid].members)
        assert ws.group_roles == w.workspaces[wid].group_roles
    assert people.copy_people(w.users, w.workspaces, 1)[0] == []
    assert all(len(w.workspaces[k].members) == len(v.members) // 3 for k, v in wss.items())  # the inputs are unchanged


def test_original_of_reads_a_copy_id():
    assert people.original_of(people.copy_id("a.b@c", 7)) == ("a.b@c", 7)
    assert people.original_of("someone") == ("someone", 0)


def test_all_checks_pass_on_a_world_with_copies():
    base = tiny_world()
    world = people.world_with_people(tiny_world(), 3)
    res = people.check_people(base, world, sample=10)
    assert res["ok"], res
    assert res["people"] == {"originals": len(base.users), "copies": 2 * len(base.users)}
    assert res["new_people"]["answers_compared"] == 10 * len(world.documents) * 2
    assert res["new_people"]["cells_naming_the_original"] > 0  # the authors' copies are strangers on their originals' documents


def test_a_copy_given_one_extra_role_is_caught():
    world = people.world_with_people(tiny_world(), 2)
    c = people.copy_id(next(iter(tiny_world().users)), 1)
    o = people.original_of(c)[0]
    ws = next(ws for ws in world.workspaces.values() if o not in ws.members)
    ws.members[c] = "viewer"
    res = people.check_copies_as_originals(world)
    assert not res["ok"] and any(m["copy"] == c and m.get("workspace") == ws.id for m in res["first"])


def test_a_copy_given_one_extra_group_is_caught():
    world = people.world_with_people(tiny_world(), 2)
    c = next(u for u in world.users if people.original_of(u)[1])
    world.users[c] = replace(world.users[c], groups=(*world.users[c].groups, "extra"))
    res = people.check_copies_as_originals(world)
    assert not res["ok"] and res["first"][0]["copy"] == c


def test_an_original_whose_answers_change_is_caught():
    base = tiny_world()
    world = people.world_with_people(tiny_world(), 2)
    d, p = next((d, p) for d in world.documents for p in base.users
                if world.readable_version(d, p) is None and not people.named_on(world, d, p))
    world.documents[d].invited.add(p)
    res = people.check_originals(base, world)
    assert not res["ok"] and res["first"][0]["person"] == p


def test_a_copy_that_reads_what_its_original_does_not_is_caught():
    world = people.world_with_people(tiny_world(), 2)
    copies = [u for u in world.users if people.original_of(u)[1]]
    d, c = next((d, c) for d in world.documents for c in copies
                if world.readable_version(d, people.original_of(c)[0]) is None and not people.named_on(world, d, people.original_of(c)[0]))
    world.documents[d].invited.add(c)
    res = people.check_new_people(world, sample=len(copies))
    assert not res["ok"] and res["unlike_original_where_not_named"] >= 1 and res["oracle_mismatches"] == 0


def test_an_engine_answer_the_oracle_does_not_give_is_caught():
    world = people.world_with_people(tiny_world(), 2)
    copies = [u for u in world.users if people.original_of(u)[1]]
    victim, d = copies[0], next(iter(world.documents))
    inner = world.readable_version

    def wrong(doc_id, user, *, for_search=False):
        v = inner(doc_id, user, for_search=for_search)
        return (99 if v is None else None) if (doc_id, user) == (d, victim) else v

    world.readable_version = wrong
    res = people.check_new_people(world, sample=len(copies))
    assert not res["ok"] and res["oracle_mismatches"] == 2


def test_named_on_the_owner_and_not_on_a_stranger():
    world = tiny_world()
    d = next(iter(world.documents))
    assert people.named_on(world, d, world.documents[d].owner)
    assert not people.named_on(world, d, "nobody-at-all")


def test_a_factor_namespace_holds_the_copies_and_shares_the_units(tiny):
    dsn, ns, files = tiny
    dst = ns[:12] + "p3"
    res = people.build_namespace(dsn, ns, dst, files, 3)
    conn = store.connect(dsn)
    try:
        assert res["units_shared"] and res["people_after"] == 3 * res["people_before"]
        base = collection.load(dsn, ns, files).world
        world = collection.load(dsn, dst, files).world
        assert len(world.users) == 3 * len(base.users) and list(world.documents) == list(base.documents)
        assert people.check_people(base, world, sample=5)["ok"]
        assert collection.world_record(world) == collection.world_record(people.world_with_people(collection.load(dsn, ns, files).world, 3))
    finally:
        people.drop(conn, dst, ns)
    assert not store.namespace_schemas(conn, dst)
    assert len(collection.load(dsn, ns, files).world.users) == len(base.users)  # the source and its units are untouched
    assert store.counts(conn, ns)["chunks"] > 0
