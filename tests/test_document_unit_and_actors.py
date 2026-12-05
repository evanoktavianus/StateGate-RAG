"""A document's unit is its author's unit when it was created; who took each step is recorded with the step; the engine and the language
reference agree on `anyone`."""

import pytest

from docflow import Machine
from docflow.stores.repository import InMemoryRepository
from docflow.stores.world import World
from docflow.stores.world_store import WriteThrough, load_world
from docflow.support.model import Refused
from conftest import WORKFLOWS
from test_release_rules import SIMPLE, TEXT, provider, simple_world
from test_workflow_release import people


def test_a_move_of_the_author_to_another_unit_does_not_move_the_document_or_who_is_of_its_unit():
    world = simple_world()  # d1 is a's, a is of U1; b is of U1, c of U2
    world.act("d1", "a", "mark_finalized")
    assert world.readable_version("d1", "b") == 1 and world.readable_version("d1", "c") is None  # `finalized` is for the author's unit
    world.add_user("a", "O1", unit="U2")  # the host moves the author
    assert world.readable_version("d1", "b") == 1 and world.readable_version("d1", "c") is None  # the document is still of U1
    world.add_document("d2", "W1", "a", SIMPLE)
    world.act("d2", "a", "mark_finalized")
    assert world.readable_version("d2", "c") == 1 and world.readable_version("d2", "b") is None  # a new one is of U2


def test_a_document_is_written_to_the_partition_of_its_unit_even_after_its_author_moves():
    repo = InMemoryRepository()
    world = simple_world(WriteThrough(repo, provider))
    world.add_user("a", "O1", unit="U2")
    world.act("d1", "a", "mark_finalized")  # written under U1, where it was created, not under U2
    assert repo.events("U1", "d1") and not repo.events("U2", "d1")
    assert load_world(repo).unit_of(load_world(repo).documents["d1"]) == "U1"


def test_every_step_records_who_took_it_and_the_creation_records_the_creator():
    repo = InMemoryRepository()
    world = simple_world(WriteThrough(repo, provider))
    world.add_document("d2", "W1", "a", SIMPLE, creator="b")  # b creates it for a
    world.act("d2", "a", "mark_finalized")
    assert world.documents["d2"].actors[0] == "b" and world.documents["d2"].actors[-1] == "a"
    assert [e["actor"] for e in repo.events("U1", "d2")][0] == "b"
    assert load_world(repo).documents["d2"].actors == world.documents["d2"].actors


def test_an_outside_event_is_recorded_by_its_name_not_as_a_person():
    from test_repository import Harness
    from test_write_through import regulation_live

    w = regulation_live(Harness(InMemoryRepository(), None, "memory"))
    w.fire_event("S1", "promulgate", "promulgated")
    assert w.documents["S1"].actors[-1] == "event:promulgated"


def test_the_creator_and_the_owner_and_the_invited_must_be_known_people():
    world = simple_world()
    for kwargs in ({"owner": "nobody"}, {"owner": "a", "creator": "nobody"}, {"owner": "a", "invited": ("nobody",)}):
        with pytest.raises(Refused, match="known person"):
            world.add_document("x", "W1", **{"owner": "a", **kwargs}, workflow=SIMPLE)
    assert "x" not in world.documents


def test_anyone_covers_a_person_with_no_role_on_the_document():
    text = TEXT[SIMPLE].replace("      - { who: author, serve: latest, find: latest }", "      - { who: anyone, serve: latest, find: latest }")
    world = World({SIMPLE: Machine.from_text(text)})
    people(world)
    world.add_user("outsider", "O1", unit="U9")  # of the organization, with no role in the workspace
    world.add_document("d1", "W1", "a", SIMPLE)
    assert world.readable_version("d1", "outsider") == 1
    assert "anyone at all" in (WORKFLOWS / "language_reference.txt").read_text()
