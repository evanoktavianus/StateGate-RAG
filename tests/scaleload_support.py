"""Shared pieces of the scale-loader tests: a fake snapshot that also holds
question pairs, a real snapshot written to PostgreSQL from the union fixture (build record, manifest, pool), and the filter that removes timings from results."""
import contextlib
import json
import os
import secrets
from pathlib import Path

import numpy as np
import pytest

import union_fixture as F
from evalkit.scaling import growth, union as U, union_source as US
from union_snapshot_fake import FakeSnapshot


PG = pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="DATABASE_URL is not set: no PostgreSQL")

class PairsFake(FakeSnapshot):
    """The fake snapshot with the question pairs and the latest namespace the real loader gives (pairs of the fixture worlds, two per world)."""

    def __init__(self, size: int = 1, workdir=None, planted_asker: str | None = None):
        super().__init__(size, workdir)
        self.planted_asker = planted_asker
        self._pairs = None

    def e5_worlds(self) -> dict:
        ws = self.ws
        for i, w in enumerate(ws.values()):
            users = sorted(w.world.users)
            docs = sorted(w.base)
            w.pairs = [({"id": f"{w.name}-q{j}", "text": f"question {j} of {w.name}", "doc": docs[j % len(docs)]}, users[(j + 1) % len(users)]) for j in range(2)]
            rng = np.random.default_rng(11 + i)
            vecs = {q["id"]: rng.standard_normal(growth.DIMS).astype(np.float32) for q, _ in w.pairs}
            w.pairs_total, w.pair_offset = len(w.pairs), 0
            w.question_vector = lambda q, vecs=vecs: vecs.get(q["id"], np.ones(growth.DIMS, dtype=np.float32))
            if self.planted_asker and i == 0:
                w.pairs.append(({"id": f"{w.name}-qx", "text": "asked by a stranger", "doc": docs[0]}, self.planted_asker))
        return ws

    def pairs(self) -> US.UnionPairs:
        from evalkit.scaling import digests
        if self._pairs is None:
            ids, pairs, world = self.ids(), [], []
            users = self.world().users
            for name, w in self.e5_worlds().items():
                for q, who in w.pairs:
                    u = ids.person(name, who)
                    if u not in users:
                        raise US.SnapshotError(f"{name}: the asker {who} of {q['id']} is not a person of the union")
                    pairs.append((q, u))
                    world.append(name)
            rng = np.random.default_rng(7)
            vec = {q["id"]: rng.standard_normal(growth.DIMS).astype(np.float32) for q, _ in pairs}
            doc = {q["id"]: q["doc"] for q, _ in pairs}
            self._pairs = US.UnionPairs(pairs, world, [q["id"] for q, _ in pairs], digests.pairs_digest(world, [(q["id"], u) for q, u in pairs]),
                                        lambda q: doc[q["id"]], lambda q: vec[q["id"]])
        return self._pairs

    def digest_record(self) -> US.DigestRecord:
        r = super().digest_record()
        r.pairs_digest = self.pairs().digest
        return r


# ── a real snapshot of the fixture in PostgreSQL ────────────────────────────────────────────────────────────────────────────────

def cells_of(b) -> tuple[dict, dict]:
    cells = {d: {"doc": d, "workflow": doc.workflow, "state": doc.timeline.state, "versions": doc.timeline.version, "path": f"{doc.workflow}#000", "steps": 1}
             for d, doc in b.world.documents.items() if b.template[d] == d and doc.workflow != "regulation_single"}
    regs = {d: d.split("-", 1)[1] for d, doc in b.world.documents.items() if b.template[d] == d and doc.workflow == "regulation_single"}
    return cells, regs


@contextlib.contextmanager
def pg_snapshot(tmp: Path, size: int = 2):
    """The fixture written to a new PostgreSQL namespace as `union build` does (build record, manifest, pool). Yields (SnapshotRef, built, repo); drops the namespace."""
    from docflow.stores.postgres_repository import PostgresRepository
    ws = F.worlds()
    pool = F.pool_for(tmp / "pool", ws, size) if size > 1 else None
    b = U.build(ws, size, pool, meta=F.meta(ws))
    ns = "un" + secrets.token_hex(4)
    files = tmp / "files"
    files.mkdir()
    repo = PostgresRepository(os.environ["DATABASE_URL"], files, namespace=ns)
    try:
        U.write(b, repo, batch=4)
        back = U.check_loaded(b, repo)
        manifest = U.write_manifest(b, tmp / "manifest", *cells_of(b)) if size > 1 else None
        rec = {"size": size, "namespace": ns, "allocation_digest": b.allocation_digest, "world_digest": back["world_digest"],
               "db_digest": U.db_digest(repo._conn, ns, files), "manifest": manifest}
        (tmp / "build.json").write_text(json.dumps(rec))
        ref = US.SnapshotRef(size, ns, files, tmp / "build.json", tmp / "manifest" if manifest else None, tmp / "pool" if pool else None)
        yield ref, b, repo
    finally:
        repo.drop_all()
        repo.close()


def edit_build(ref: US.SnapshotRef, fn) -> None:
    rec = json.loads(ref.build.read_text())
    fn(rec)
    ref.build.write_text(json.dumps(rec))


# ── comparing two results ───────────────────────────────────────────────────────────────────────────────────────────────────────

VOLATILE = ("seconds", "_s", "_ms", "_kb", "timestamp", "started", "finished", "machine", "vmhwm", "elapsed", "provenance", "commit")


def strip_volatile(x):
    """A result without what differs from one run to the next (timings, machine, memory, time stamps, the commit), everything else and its ORDER kept."""
    if isinstance(x, dict):
        return {k: strip_volatile(v) for k, v in x.items() if not any(k == t or k.endswith(t) or k.startswith(t) for t in VOLATILE)}
    if isinstance(x, (list, tuple)):
        return [strip_volatile(v) for v in x]
    return x
