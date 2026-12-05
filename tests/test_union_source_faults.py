"""Planted faults the union loader must refuse, on a real snapshot of the union fixture written to PostgreSQL (the build's record, the version files, the
oracle's manifest and the pool, as `union build` makes them): a wrong snapshot digest, a missing document, a changed manifest row, and a pair whose person
is not in the union. A clean snapshot opens first, so each refusal is the fault's and not the setup's."""
import gzip
import json

import pytest

import union_fixture as F
from evalkit.scaling import union as U, union_source as US
from scaleload_support import PG, PairsFake, edit_build, pg_snapshot

REFUSED = (US.SnapshotError, U.UnionError)
pytestmark = [PG]


@pytest.fixture
def snap(tmp_path):
    with pg_snapshot(tmp_path, size=2) as (ref, built, repo):
        yield ref, built, repo


def test_a_clean_snapshot_opens_and_gives_the_digests_of_its_build(snap):
    ref, built, _ = snap
    s = US.UnionSnapshot.open(ref)
    try:
        assert s.size == 2 and s.world_digest == U.world_digest(built.world) and s.allocation_digest == built.allocation_digest
        assert set(s.world().documents) == set(built.world.documents)
    finally:
        s.close()


@pytest.mark.parametrize("what", ["database", "world", "allocation"])
def test_a_wrong_snapshot_digest_is_refused(snap, what):
    ref, _, _ = snap
    if what == "database":
        edit_build(ref, lambda r: r["db_digest"].__setitem__("digest", "0" * 64))
    elif what == "world":
        edit_build(ref, lambda r: r.__setitem__("world_digest", "0" * 64))
    else:
        edit_build(ref, lambda r: r.__setitem__("allocation_digest", "0" * 64))
    with pytest.raises(REFUSED):
        US.UnionSnapshot.open(ref).world()


def test_a_snapshot_whose_version_file_changed_is_refused(snap):
    ref, _, _ = snap
    f = next(p for p in sorted(ref.files.rglob("*")) if p.is_file())
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(REFUSED):
        US.UnionSnapshot.open(ref)


@pytest.mark.parametrize("where", ["database", "manifest"])
def test_a_document_that_is_missing_is_refused(snap, where):
    ref, built, repo = snap
    sib = next(d for d, t in built.template.items() if t != d)
    if where == "database":
        conn = repo._conn
        for (s,) in conn.execute("SELECT nspname FROM pg_namespace WHERE starts_with(nspname, %s) ORDER BY 1", (ref.namespace + "_u_",)).fetchall():
            if conn.execute(f'SELECT 1 FROM "{s}".documents WHERE doc_id = %s', (sib,)).fetchone():
                conn.execute("SET session_replication_role = replica")  # the history and chunk tables refuse changes (append-only triggers)
                for t in ("chunk_terms", "chunk_words", "chunks", "versions", "history"):
                    conn.execute(f'DELETE FROM "{s}".{t} WHERE {"subject_id" if t == "history" else "doc_id"} = %s', (sib,))
                conn.execute(f'DELETE FROM "{s}".documents WHERE doc_id = %s', (sib,))
                conn.execute(f'DELETE FROM "{ref.namespace}".document_units WHERE doc_id = %s', (sib,))
        conn.execute("SET session_replication_role = origin")
        conn.commit()
        with pytest.raises(REFUSED):
            US.UnionSnapshot.open(ref).world()
    else:  # the manifest names one document fewer than the world holds: its rows and its sha256 no longer match the world and the build
        m = json.loads((ref.manifest / U.MANIFEST).read_text())
        m["documents"] = [r for r in m["documents"] if r["doc"] != sib]
        (ref.manifest / U.MANIFEST).write_text(json.dumps(m, indent=1) + "\n")
        with pytest.raises(REFUSED):
            US.UnionSnapshot.open(ref)


@pytest.mark.parametrize("change", ["row", "text_file"])
def test_a_changed_manifest_row_or_text_file_is_refused(snap, change):
    ref, _, _ = snap
    if change == "row":
        m = json.loads((ref.manifest / U.MANIFEST).read_text())
        m["documents"][0]["j"] += 1
        (ref.manifest / U.MANIFEST).write_text(json.dumps(m, indent=1) + "\n")
    else:
        f = ref.manifest / U.CHUNKS
        lines = gzip.decompress(f.read_bytes()).decode().splitlines()
        f.write_bytes(gzip.compress(("\n".join(lines[1:]) + "\n").encode()))
    with pytest.raises(REFUSED):  # the build record names the manifest's sha256; a manifest that is not that one is not the build's
        US.UnionSnapshot.open(ref)


def test_a_pair_whose_person_is_not_in_the_union_is_refused(snap, monkeypatch):
    ref, _, _ = snap
    s = US.UnionSnapshot.open(ref)
    clean = PairsFake(size=2)
    monkeypatch.setattr(s, "e5_worlds", clean.e5_worlds)
    assert len(s.pairs().pairs) >= 12  # the clean pairs load: two per world
    bad = PairsFake(size=2, planted_asker="nobody.at.all")
    s2 = US.UnionSnapshot.open(ref)
    monkeypatch.setattr(s2, "e5_worlds", bad.e5_worlds)
    with pytest.raises(REFUSED):
        s2.pairs()


def test_the_pairs_of_the_union_name_their_askers_by_union_ids(snap, monkeypatch):
    ref, _, _ = snap
    s = US.UnionSnapshot.open(ref)
    monkeypatch.setattr(s, "e5_worlds", PairsFake(size=2).e5_worlds)
    users = set(s.world().users)
    p = s.pairs()
    assert all(u in users for _, u in p.pairs) and len(p.pairs) == len(p.world) == len(p.groups) and p.digest
