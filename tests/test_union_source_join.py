"""The digest join of the union snapshots: every cell that loads the x1 snapshot reports the same allocation, world and database digests, and
`check_join` refuses records that do not belong together. Written against the interface (scaling.union_source) and its fake."""
import dataclasses

import pytest

import union_fixture  # noqa: F401
from evalkit.scaling import union_source as US
from scaleload_support import PairsFake


@pytest.fixture(scope="module")
def x1_records():
    """Five cells each open the x1 snapshot on their own."""
    return [PairsFake(size=1).digest_record() for _ in range(5)]


def test_every_cell_that_loads_the_x1_snapshot_reports_the_same_digests(x1_records):
    first = x1_records[0]
    assert first.size == 1 and first.allocation_digest is None  # x1 opens no pool: no allocation
    assert first.world_digest and first.db_digest and first.pairs_digest
    for r in x1_records[1:]:
        assert (r.size, r.allocation_digest, r.world_digest, r.db_digest, r.pairs_digest) == \
               (first.size, first.allocation_digest, first.world_digest, first.db_digest, first.pairs_digest)


def test_x2_records_name_an_allocation_and_a_world_that_x1_does_not_have():
    """(The fixture pool's chunks file is gzipped with the time in its header, so two fixture pools of one size have two allocation digests; a real pool is one
    set of files. The record of ONE snapshot is stable, and x2 differs from x1.)"""
    a, x1 = PairsFake(size=2), PairsFake(size=1).digest_record()
    r = a.digest_record()
    assert r.allocation_digest and r.allocation_digest == a.digest_record().allocation_digest == a.built.allocation_digest
    assert r.world_digest != x1.world_digest and x1.allocation_digest is None


def test_check_join_accepts_the_records_of_the_cells_and_returns_the_common_one(x1_records):
    got = US.check_join(*x1_records)
    assert got["size"] == 1 and got["world_digest"] == x1_records[0].world_digest and got["db_digest"] == x1_records[0].db_digest
    assert got["allocation_digest"] == x1_records[0].allocation_digest
    assert US.check_join(*[r.as_dict() for r in x1_records])["world_digest"] == got["world_digest"]  # the form written in a result file
    assert US.check_join(x1_records[0], x1_records[1].as_dict())["db_digest"] == got["db_digest"]    # and both forms together


@pytest.mark.parametrize("field", ["size", "allocation_digest", "world_digest", "db_digest"])
def test_check_join_refuses_a_record_that_differs_in_any_one_of_the_four_digests(x1_records, field):
    one = x1_records[0]
    changed = {"size": 2, "allocation_digest": "a" * 64}.get(field, "f" * 64)
    other = dataclasses.replace(x1_records[1], **{field: changed})
    with pytest.raises(US.SnapshotError):
        US.check_join(one, other)
    with pytest.raises(US.SnapshotError):  # the odd one out is found wherever it stands in the list
        US.check_join(one, one, one, other)


@pytest.mark.parametrize("field", ["pairs_digest", "manifest_sha256"])
def test_the_pairs_and_manifest_digests_are_joined_only_where_both_records_hold_one(x1_records, field):
    one = dataclasses.replace(x1_records[0], **{field: "1" * 64})
    assert US.check_join(one, dataclasses.replace(x1_records[1], **{field: None}))[field] in ("1" * 64, None)  # a record that never asked for it joins
    assert US.check_join(one, dataclasses.replace(x1_records[1], **{field: "1" * 64}))[field] == "1" * 64
    with pytest.raises(US.SnapshotError):
        US.check_join(one, dataclasses.replace(x1_records[1], **{field: "2" * 64}))


def test_check_join_refuses_an_x1_record_joined_to_an_x2_record():
    with pytest.raises(US.SnapshotError):
        US.check_join(PairsFake(size=1).digest_record(), PairsFake(size=2).digest_record())


def test_the_vectors_digest_is_part_of_the_join(x1_records):
    """The vectors digest (digests.vectors_digest of every stored passage) is joined where both records hold one, like the pairs' digest."""
    one = dataclasses.replace(x1_records[0], vectors_digest="1" * 64)
    assert US.check_join(one, dataclasses.replace(x1_records[1], vectors_digest=None))["vectors_digest"] == "1" * 64
    with pytest.raises(US.SnapshotError):
        US.check_join(one, dataclasses.replace(x1_records[1], vectors_digest="2" * 64))
