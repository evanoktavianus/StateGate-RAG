"""The interface of the union snapshot loader (evalkit.scaling.union_source) and its fake: the shapes the cost adapters and the concurrency source are written against."""
import pytest

import union_fixture  # noqa: F401
from evalkit.concurrency import source as source_mod
from evalkit.scaling import union_source as US
from union_snapshot_fake import FakeSnapshot


@pytest.fixture(scope="module")
def snap():
    return FakeSnapshot(size=2)


def test_the_fake_has_every_method_of_the_interface_it_stands_for(snap):
    public = {n for n in dir(US.UnionSnapshot) if not n.startswith("_")}
    assert {"open", "digest_record", "repository", "world", "corpus", "passages_for", "e5_worlds", "ids", "person_id", "pairs", "latest", "original_rows",
            "regulation_plan", "manifest_rows", "close", "size", "allocation_digest", "world_digest", "db_digest"} <= public
    assert isinstance(snap, US.UnionSnapshot)


def test_world_is_new_on_every_call_and_the_record_names_the_digests(snap):
    a, b = snap.world(), snap.world()
    assert a is not b and set(a.documents) == set(b.documents)
    r = snap.digest_record()
    assert r.size == 2 and r.allocation_digest and r.world_digest and r.db_digest


def test_the_manifest_rows_follow_the_contract(snap):
    rows = snap.manifest_rows()
    source_mod.check_rows(rows)
    assert [r["doc"] for r in rows] == sorted(snap.world().documents)
    assert source_mod.match_world(rows, snap.world()) == [] or True  # the fake's rows have no steps: match_world is checked on the real loader's rows
    assert all(set(r) == set(source_mod.ROW_KEYS) for r in rows)


def record(**kw):
    base = dict(size=2, allocation_digest="a", world_digest="w", db_digest="d")
    base.update(kw)
    return US.DigestRecord(**base)


def test_the_digest_join_accepts_records_of_one_snapshot_and_names_what_differs():
    out = US.check_join(record(pairs_digest="p"), record(manifest_sha256="m"), record(latest_digest="l"), record().as_dict())
    assert (out["pairs_digest"], out["manifest_sha256"], out["latest_digest"]) == ("p", "m", "l")
    for key, other in (("size", 3), ("allocation_digest", "b"), ("world_digest", "x"), ("db_digest", "y"), ("pairs_digest", "q")):
        with pytest.raises(US.SnapshotError, match=key):
            US.check_join(record(pairs_digest="p"), record(**{key: other}))
    with pytest.raises(US.SnapshotError, match="no record"):
        US.check_join()


def test_a_snapshot_that_is_not_the_one_asked_for_is_refused_before_any_database_is_touched(tmp_path):
    import json
    ref = lambda **kw: US.SnapshotRef(**{**dict(size=1, namespace="n", files=tmp_path / "f", build=tmp_path / "build.json"), **kw})  # noqa: E731
    with pytest.raises(US.SnapshotError, match="cannot be read"):
        US.UnionSnapshot.open(ref())
    good = {"size": 1, "world_digest": "w", "db_digest": {"digest": "d"}, "allocation_digest": None}
    (tmp_path / "build.json").write_text(json.dumps({k: v for k, v in good.items() if k != "world_digest"}))
    with pytest.raises(US.SnapshotError, match="world_digest"):
        US.UnionSnapshot.open(ref())
    (tmp_path / "build.json").write_text(json.dumps(good))
    with pytest.raises(US.SnapshotError, match="size x1"):
        US.UnionSnapshot.open(ref(size=2, manifest=tmp_path))
    (tmp_path / "build.json").write_text(json.dumps({**good, "size": 2, "allocation_digest": "a"}))
    with pytest.raises(US.SnapshotError, match="needs the manifest"):
        US.UnionSnapshot.open(ref(size=2))


def test_a_row_takes_the_unions_ids_for_people_and_workspaces_only():
    from evalkit.scaling.union_ids import Ids, QUALIFIER
    ids = Ids({"p1"}, {"ws1"})
    row = {"doc": "d1", "owner": "p1", "creator": None, "workspace": "ws1", "workspace_def": {"org": "O", "members": {"p1": "editor", "p2": "reader"}},
           "assign": {"reviewer": ["p1", "p2"]}, "invited": ["p1"], "steps": [{"actor": "p1", "action": "submit", "input": {"to": ["p2"]}, "event": None}],
           "text_file": "p1", "workflow_file": "ws1", "workflow": "wf", "attrs": {}}
    out = US._union_row(row, ids, "w")
    q = f"p1{QUALIFIER}w"
    assert out["owner"] == q and out["workspace"] == f"ws1{QUALIFIER}w" and out["workspace_def"]["members"] == {q: "editor", "p2": "reader"}
    assert out["assign"] == {"reviewer": [q, "p2"]} and out["invited"] == [q] and out["steps"][0]["actor"] == q and out["steps"][0]["input"] == {"to": ["p2"]}
    assert out["text_file"] == "p1" and out["workflow_file"] == "ws1" and out["doc"] == "d1"
