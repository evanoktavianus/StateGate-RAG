"""A fake snapshot for tests of everything that reads `scaling.union_source`: the union fixture's small worlds built in memory (`union.build`) behind the
`UnionSnapshot` interface, with no PostgreSQL and no pool on disk beyond the fixture's. It gives the same shapes as the real loader (module docstring of
evalkit.scaling.union_source), so a source written against it runs on the real one.

    snap = FakeSnapshot(size=2)            # size 1: no generated document; size >= 2: the fixture pool's siblings
    snap.world()                           # a new copy of the union world, every call
    snap.corpus(), snap.passages_for(d, v), snap.ids(), snap.person_id(world, pid), snap.digest_record()
    snap.manifest_rows()                   # the contract rows: ROW_KEYS, one per document, union ids; check_rows and match_world accept them
"""
import copy
import hashlib
import json
import tempfile
from pathlib import Path

import union_fixture as F
from evalkit.concurrency import source as source_mod
from evalkit.scaling import union as U
from evalkit.scaling import union_source as US


class FakeSnapshot(US.UnionSnapshot):
    def __init__(self, size: int = 2, workdir: Path | None = None):
        self.ws = F.worlds()
        self._dir = Path(workdir or tempfile.mkdtemp(prefix="fake_snapshot_"))
        pool = F.pool_for(self._dir / "pool", self.ws, size) if size > 1 else None
        self._pool = pool
        self.built = U.build(self.ws, size, pool, meta=F.meta(self.ws))
        self.ref = US.SnapshotRef(size, "fake", self._dir / "files", self._dir / "build.json", None, self._dir / "pool" if pool else None)

    # identity
    size = property(lambda self: self.built.size)
    allocation_digest = property(lambda self: self.built.allocation_digest)
    world_digest = property(lambda self: U.world_digest(self.built.world))
    db_digest = property(lambda self: hashlib.sha256(b"fake db " + str(self.built.size).encode()).hexdigest())

    def digest_record(self) -> US.DigestRecord:
        return US.DigestRecord(self.size, self.allocation_digest, self.world_digest, self.db_digest)

    # data
    def world(self):
        """A new union world: built again from the fixture worlds (the engine's locks cannot be copied)."""
        return U.build(self.ws, self.built.size, self._pool, meta=F.meta(self.ws)).world

    def corpus(self):
        raise NotImplementedError("the fake corpus is made by the loader's own grown_corpus once it exists")

    def passages_for(self, doc_id, version):
        return self.built.passages_for(doc_id, version)

    def ids(self):
        return self.built.ids

    def manifest_rows(self) -> list[dict]:
        """Rows of the contract for the fixture world: one per document, the steps empty (the fixture worlds are scenario runs, not placements); enough to
        check the row shape, not to replay."""
        rows = []
        for doc_id, d in sorted(self.built.world.documents.items()):
            ws = self.built.world.workspaces[d.workspace]
            rows.append({"doc": doc_id, "workflow": d.workflow, "workflow_file": f"workflows/{d.workflow}.yml", "workspace": d.workspace,
                         "workspace_def": {"org": ws.org, "members": dict(ws.members), "group_roles": dict(ws.group_roles)}, "owner": d.owner,
                         "creator": None, "assign": {}, "attrs": {}, "invited": sorted(d.invited), "steps": [], "text_file": "documents/chunks.jsonl.gz"})
        source_mod.check_rows(rows)
        return rows
