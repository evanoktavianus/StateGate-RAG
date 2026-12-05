"""One world holding all 8 workflows (small worlds of evalkit.utility, joined by `tests/union_worlds.union`)."""

import pytest

from evalkit import paths as paths_mod
from evalkit import utility
from union_worlds import union


@pytest.fixture(scope="module")
def parts():
    return [utility.build(wf, 8)[0] for wf in paths_mod.WORKFLOWS]


def joined(parts):
    return union(parts, [f"{wf}." for wf in paths_mod.WORKFLOWS], apart=True)


@pytest.fixture
def world(parts):
    w = joined(parts)
    w._parts = parts
    return w


def test_the_world_holds_all_8_workflows(world):
    assert {d.workflow for d in world.documents.values()} == set(paths_mod.WORKFLOWS)


# ── History length ─────────────────────────────────────────────────────


# ── People ─────────────────────────────────────────────────────────────


