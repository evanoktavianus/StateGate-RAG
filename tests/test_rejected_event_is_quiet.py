"""An outside event the document's state does not leave through is rejected and logged, and changes nothing a request can see: the
state number (`seq`) stays and `on_change` is not called. An accepted event is one change of the world: `seq` moves by one. On the
in-memory repository and on PostgreSQL (one connection, and a pool for reads)."""

from docflow import Machine
from docflow.stores.world import World
from docflow.stores.world_store import WriteThrough, load_world, release_all_first_versions
from test_repository import h  # noqa: F401  (the repository fixture, on both implementations)
from test_workflow_release import people, provider

EVENTED = """
name: Waits for an outside event
initial: waiting
default_access: deny
states:
  waiting:
    access:
      - { who: author, serve: latest, find: latest }
    on:
      record: { to: recorded, event: recorded }
  recorded:
    access:
      - { who: author, serve: latest, find: latest }
    on: {}
"""


def world_on(repo):
    world = World({"ev": Machine.from_text(EVENTED)}, WriteThrough(repo, provider))
    people(world)
    release_all_first_versions(world, by="a", approved_by="b")
    world.add_document("d1", "W1", "a", "ev")
    return world


def test_a_rejected_event_moves_no_state_number_and_calls_nothing_but_is_logged(h):  # noqa: F811
    world = world_on(h.repo)
    seen = []
    world.on_change = lambda w: seen.append(w.seq)
    before, logged = world.seq, len(world.log)
    assert world.fire_event("d1", "record", "not_this_event") is None  # the wrong event
    assert world.fire_event("d1", "no_such_action", "recorded") is None  # an action the state does not accept
    assert (world.seq, seen) == (before, [])
    assert [(e["kind"], e["doc"], e["state"], e["event"]) for e in world.log[logged:]] == [
        ("rejected", "d1", "waiting", "not_this_event"), ("rejected", "d1", "waiting", "recorded")]
    assert world.state_of("d1") == "waiting" and load_world(h.repo).state_of("d1") == "waiting"


def test_an_accepted_event_moves_the_state_number_by_one(h):  # noqa: F811
    world = world_on(h.repo)
    seen = []
    world.on_change = lambda w: seen.append(w.seq)
    before = world.seq
    assert world.fire_event("d1", "record", "recorded") is not None
    assert (world.seq, seen) == (before + 1, [before + 1])
    assert world.log[-1]["kind"] == "state_change" and world.log[-1]["to"] == "recorded"
    assert load_world(h.repo).state_of("d1") == "recorded"
    # a rejected event after it still moves nothing
    assert world.fire_event("d1", "record", "recorded") is None
    assert (world.seq, seen) == (before + 1, [before + 1])
