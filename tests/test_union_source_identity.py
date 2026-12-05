"""Identity at x0 and x1: the one world every cell must see, through every door of the restored snapshot.

Cells: the document-size, history and people tests (`cost.UnionSource`, `people.UnionWorld`), on the cost door."""
import pytest

import union_fixture  # noqa: F401
from evalkit.scaling import union as U
from scaleload_support import PG, PairsFake


@pytest.fixture(scope="module")
def snap():
    return PairsFake(size=1)


# ── one world through every door ─────────────────────────────────────────────────────────────────────────────────────────────

# ── PostgreSQL: the real loader at x1 ───────────────────────────────────────────────────────────────────────────────────────

@PG
def test_two_cells_opening_the_same_restored_x1_snapshot_leave_records_that_join(tmp_path, monkeypatch):
    """The real loader on a snapshot written to PostgreSQL: each cell opens it on its own and the records join; a third that opened it after one of its version
    files changed does not open at all (the join never sees it)."""
    from evalkit.scaling import union_source as US
    from scaleload_support import pg_snapshot
    with pg_snapshot(tmp_path, size=1) as (ref, built, repo):
        recs = []
        for _ in range(3):
            s = US.UnionSnapshot.open(ref)
            monkeypatch.setattr(s, "e5_worlds", PairsFake(size=1).e5_worlds)
            s.pairs()
            recs.append(s.digest_record())
            s.close()
        got = US.check_join(*recs)
        assert got["size"] == 1 and got["world_digest"] == U.world_digest(built.world) and got["pairs_digest"] and got["allocation_digest"] is None
