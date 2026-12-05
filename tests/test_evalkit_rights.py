"""Building the PostgreSQL index of a world (evalkit.pgstore.LazyIndex) never changes who may release or approve: the rights are the host's."""

import array

import pytest

from docflow import Machine
from docflow.stores.repository import RepositoryError
from docflow.stores.search_index import Corpus
from docflow.stores.world import World
from conftest import WORKFLOWS

NAME = "knowledge_asset"


def small_world():
    world = World({NAME: Machine.load(WORKFLOWS / f"{NAME}.yml")})
    world.add_org("O1")
    for u in ("a", "b", "c"):
        world.add_user(u, "O1")
    return world


def index_of(world):
    from evalkit import pgstore

    return pgstore.LazyIndex(world, Corpus([], array.array("f")), "rights-test")


def test_building_the_index_leaves_the_rights_the_host_gave_exactly_as_they_were():
    world = small_world()
    world.set_release_rights(release_by=[{"user": "a@example.test"}], approve_by=[{"user": "b@example.test"}])
    before = dict(world._rights)
    index_of(world)  # the first releases are made as the first two people, who hold the rights
    assert world._rights == before


def test_building_the_index_of_a_world_whose_host_named_nobody_does_not_grant_anything():
    world = small_world()
    with pytest.raises(RepositoryError, match="may not release"):
        index_of(world)
    assert world._rights == {"release": (), "approve": ()}
    assert any("may not release" in r for r in world.release(NAME, by="a", sha=world.workflow_sha(NAME))["reasons"])


def test_building_the_index_of_a_world_whose_host_named_other_people_does_not_widen_the_grant():
    world = small_world()
    world.set_release_rights(release_by=[{"user": "c@example.test"}], approve_by=[{"user": "c@example.test"}])
    before = dict(world._rights)
    with pytest.raises(RepositoryError, match="may not release"):  # the first two people, a and b, are not the ones named
        index_of(world)
    assert world._rights == before
