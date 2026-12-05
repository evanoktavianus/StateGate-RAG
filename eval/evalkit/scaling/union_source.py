"""The loader of the restored union snapshots: ONE reader of the generated repository (`scaling.union`), for every test that runs on it.

A snapshot is what `python -m evalkit.scaling.union build` made, restored on the machine: the PostgreSQL namespace `ref.namespace` with its
version files `ref.files`, `ref.build` (the build's json: size, allocation digest, world digest, database digest) and, from size 2, the oracle's
manifest of the generated documents `ref.manifest` (union.write_manifest). `UnionSnapshot.open` stops unless the restored namespace is the build's
(union's `verify`: database digest and world digest); that is the digest join, and every result written on a snapshot carries
`digest_record()` so that results of several cells are combined only when `check_join` accepts their records.

What the loader gives (each is built on first use and kept):

    world()           a NEW engine World loaded from the repository (`union.loaded`), release rights as in the build: a run changes its world, so each run asks again
    corpus()          the in-memory corpus of the grown repository (every original passage first, unchanged; every generated document's versions 1 .. v from the
                      pool), the one `e5_scale.load_union` gives for E5; the pool is read from `ref.pool`
    passages_for()    the passages of a stored (document, version) with their vectors, as the Writer takes them (`repository.PassageIn`), from `corpus()`
    ids()             the union's ids of each world's people and workspaces (`union_ids.Ids`), rebuilt from the E5 source worlds with `union_ids.conflicts`
    pairs()           the (question, asker) pairs of every world's committed sample, the askers under their union ids (`ids().person`), the question's
                      document and vector, the pairs' digest (`digests.pairs_digest`)
    latest()          the "latest" namespace (only the current version of each document), made at load time from the loaded world,
                      deterministically, once per run: `(namespace, db digest)`; the full namespace is the restored snapshot itself
    manifest_rows()   one oracle row per document of `world()` (the contract below)

Manifest-row contract (what `concurrency.snapshot_source` reads): a list of dicts with exactly the keys of `concurrency.source.ROW_KEYS`
(doc, workflow, workflow_file, workspace, workspace_def, owner, creator, assign, attrs, invited, steps, text_file), one for every document of
`world()` and no other, in document-id order, `source.check_rows` accepting them and `source.match_world(rows, world())` returning []. The persons and
workspaces named in a row are the UNION ids (`ids()`), as `world()` holds them. A document placed from the E5 placement (`original_rows()`) has the row
the E5 source makes (`E5Source._make_rows`) with its ids mapped to the union's; a generated document has its template's row with `doc` the
generated id and `text_file` the snapshot's own chunks file (`ref.manifest / union.CHUNKS`, an absolute path: `DATA / absolute` is that path), so that a
signature step is bound to the digest of the generated document's own text; a regulation document (workflow regulation_single, no placement cell) has
the row the regulation plan gives (`regulation_plan()`: the plan and documents `docflow.support.regulations.load` reads). Every row's steps are the ones
that bring the document to the state and version `world()` holds it in.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from evalkit.concurrency.source import check_rows
from evalkit.scaling import union as U
from evalkit.scaling.union_ids import Ids, conflicts


class SnapshotError(Exception):
    """A snapshot that is not the build's, or records that do not belong together."""


@dataclass(frozen=True)
class SnapshotRef:
    """Where one size's snapshot is. `manifest` is None at size 1 (no generated document); `pool` is the generated pool (growth.Pool's folder), None at size 1."""
    size: int
    namespace: str
    files: Path
    build: Path
    manifest: Path | None = None
    pool: Path | None = None
    latest_files: Path | None = None  # the version files of the latest namespace of a combined snapshot; default `<files>_latest`


@dataclass
class UnionPairs:
    """The pairs of every world's committed sample, as the union reads them."""
    pairs: list  # [(question dict, asker's union id)], in WORLDS order and each world's sample order
    world: list  # the E5 world of each pair
    groups: list  # the question id of each pair (bootstrap resamples questions)
    digest: str  # digests.pairs_digest of the pairs
    doc_of: object  # question -> the id of the document it asks about
    vector_of: object  # question -> its vector (numpy float32)


@dataclass
class DigestRecord:
    """What every result written on a snapshot carries, for the digest join."""
    size: int
    allocation_digest: str | None
    world_digest: str
    db_digest: str
    pairs_digest: str | None = None
    manifest_sha256: str | None = None
    latest_digest: str | None = None
    vectors_digest: str | None = None  # digests.vectors_digest of every stored passage of the grown repository (the stored vectors)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class UnionSnapshot:
    """One restored snapshot (see the module docstring). `open` is the way in."""

    ref: SnapshotRef

    def __init__(self, ref: SnapshotRef, build: dict, manifest: dict | None, manifest_sha256: str | None) -> None:
        self.ref, self._build, self._manifest, self._manifest_sha256 = ref, build, manifest, manifest_sha256
        self._repos: list = []
        self._e5: dict | None = None
        self._ids = None
        self._rows: list[dict] | None = None
        self._grown = self._pairs = self._latest = None

    @classmethod
    def open(cls, ref: SnapshotRef, *, verify: bool = True) -> "UnionSnapshot":
        """Opens the namespace and, with `verify`, stops (SnapshotError) unless its database digest and the digest of the world loaded from it are the build's."""
        try:
            build = json.loads(Path(ref.build).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise SnapshotError(f"{ref.build}: the build record cannot be read: {e}") from e
        for key in ("size", "world_digest", "db_digest", "allocation_digest"):
            if key not in build:
                raise SnapshotError(f"{ref.build}: the build record has no {key!r}")
        if build["size"] != ref.size:
            raise SnapshotError(f"{ref.build}: the build is of size x{build['size']}, the snapshot asked for is x{ref.size}")
        manifest, manifest_sha = None, None
        if ref.size > 1:
            if ref.manifest is None:
                raise SnapshotError(f"size x{ref.size} needs the manifest of its generated documents (SnapshotRef.manifest)")
            try:
                manifest, _ = U.read_manifest(ref.manifest)
            except (OSError, ValueError, U.UnionError) as e:
                raise SnapshotError(f"{ref.manifest}: {e}") from e
            if manifest.get("allocation_digest") != build["allocation_digest"] or manifest.get("size") != ref.size:
                raise SnapshotError(f"{ref.manifest}: the manifest is of another allocation or size than the build ({manifest.get('allocation_digest')} / {build['allocation_digest']})")
            manifest_sha = hashlib.sha256((Path(ref.manifest) / U.MANIFEST).read_bytes()).hexdigest()
            named = (build.get("manifest") or {}).get("manifest_sha256")
            if named is None:
                raise SnapshotError(f"{ref.build}: the build record does not name the sha256 of its manifest")
            if manifest_sha != named:
                raise SnapshotError(f"{ref.manifest}: the manifest has sha256 {manifest_sha}, the build record names {named}: a manifest that is not the build's")
        self = cls(ref, build, manifest, manifest_sha)
        if verify:
            self._verify()
        return self

    def _verify(self) -> None:
        """The restored namespace is the build's: the digest of every table and version file (db_digest) and the digest of the world loaded from it."""
        repo = self.repository()
        got = U.db_digest(repo._conn, self.ref.namespace, Path(self.ref.files))
        want = self._build["db_digest"]
        if got["digest"] != want["digest"]:
            bad = sorted(k for k in set(got["tables"]) | set(want["tables"]) if got["tables"].get(k) != want["tables"].get(k))
            raise SnapshotError(f"{self.ref.namespace}: the restored namespace is not the build's: tables {bad[:5]}, files {got.get('files')} / {want.get('files')}")
        digest = U.world_digest(U.loaded(repo))
        if digest != self._build["world_digest"]:
            raise SnapshotError(f"{self.ref.namespace}: the world loaded from the restored namespace has digest {digest}, the build's {self._build['world_digest']}")

    # identity ------------------------------------------------------------------------------------------------------------------
    @property
    def size(self) -> int:
        return self.ref.size

    @property
    def allocation_digest(self) -> str | None:
        return self._build["allocation_digest"]

    @property
    def world_digest(self) -> str:
        return self._build["world_digest"]

    @property
    def db_digest(self) -> str:
        return self._build["db_digest"]["digest"]

    def digest_record(self) -> DigestRecord:
        """The digests of this snapshot as the cells record them; the pairs', manifest's and latest namespace's fill in once they have been asked for."""
        return DigestRecord(self.size, self.allocation_digest, self.world_digest, self.db_digest, getattr(self, "_pairs_digest", None), self._manifest_sha256,
                            getattr(self, "_latest_digest", None), getattr(self, "_vectors_digest", None))

    # data ------------------------------------------------------------------------------------------------------------------------
    def repository(self):
        """The PostgreSQL repository of the full namespace (every stored version), a new handle on every call; `close()` closes the ones made here."""
        repo = U._repo(self.ref.namespace, self.ref.files)
        self._repos.append(repo)
        return repo

    def world(self):
        """A NEW engine World loaded from the repository (`union.loaded`), release rights as in the build."""
        return U.loaded(self.repository())

    def corpus(self):
        """The grown repository as E5 reads it (`e5_scale.Grown`: the working-document corpus, the regulation corpus, the siblings, the allocation digest) from the
        pool `ref.pool`; stops (SnapshotError) unless its allocation digest is the build's (the digest join)."""
        if self._grown is None:
            from evalkit import retrieval_utility as RU
            from evalkit.scaling import union_corpus as UC
            self.e5_worlds()
            g = UC.corpus(self.size, RU.G, self.ref.pool)
            if g.digest != self.allocation_digest:
                raise SnapshotError(f"the pool gives allocation digest {g.digest}, the build's is {self.allocation_digest}")
            self._grown = g
        return self._grown

    def vectors_digest(self) -> str:
        """`digests.vectors_digest` of every passage of the grown repository, the working-document corpus then the regulation corpus (as the filtered-search study
        records it per size); in `digest_record()` once asked for."""
        if getattr(self, "_vectors_digest", None) is None:
            import numpy as np
            from docflow.stores.search_index import DIMS
            from evalkit.scaling import digests
            g = self.corpus()
            rows, vecs = [], []
            for c in (g.syn_corpus, g.reg_corpus):
                rows += [(p.doc, p.version) for p in c.passages]
                vecs.append(np.asarray(c._embeddings, dtype=np.float32).reshape(-1, DIMS))
            self._vectors_digest = digests.vectors_digest(rows, np.concatenate(vecs))
        return self._vectors_digest

    def passages_for(self, doc_id: str, version: int):
        from evalkit.scaling import union_corpus as UC
        return UC.passages_for(self.corpus(), doc_id, version)

    def e5_worlds(self) -> dict:
        """The E5 source worlds {name: strong_filter.world_of(name)} the ids and pairs are rebuilt from (built once; about 90 s)."""
        if self._e5 is None:
            self._e5 = U.sources()
        return self._e5

    def ids(self):
        """The union's ids of each world's people and workspaces, rebuilt from the E5 sources by the rule the build used (`union_ids.conflicts`)."""
        if self._ids is None:
            self._ids = Ids(*conflicts(self.e5_worlds()))
        return self._ids

    def person_id(self, world: str, pid: str) -> str:
        return self.ids().person(world, pid)

    def pairs(self) -> UnionPairs:
        """Every world's committed sample as (question, union asker id) pairs (`union_corpus.pairs`); their digest goes into `digest_record()`."""
        if self._pairs is None:
            from evalkit.scaling import union_corpus as UC
            worlds, ids = self.e5_worlds(), self.ids()
            people = {ids.person(n, pid) for n, w in worlds.items() for pid in w.world.users}  # who the union holds, known before its world is loaded
            self._pairs = UC.pairs(worlds, ids)
            nobody = sorted({u for _, u in self._pairs.pairs if u not in people})
            if nobody:
                self._pairs = None
                raise SnapshotError(f"{len(nobody)} askers of the pairs are not people of the union, e.g. {nobody[:3]}")
            self._pairs_digest = self._pairs.digest
        return self._pairs

    @property
    def latest_files(self) -> Path:
        """The folder of the latest namespace's version files."""
        return Path(self.ref.latest_files) if self.ref.latest_files else Path(str(self.ref.files) + "_latest")

    def latest(self, conn=None) -> tuple[str, str]:
        """The latest namespace and its content digest: (namespace, digest). A combined snapshot already holds `<full>_latest`: it is checked against the digest the
        build record names (`latest.content_digest`), never rebuilt. Otherwise (tests, a full-only snapshot) it is derived here from the full namespace by SQL
        (`union_latest.derive_latest`), once per snapshot object."""
        if self._latest is None:
            import os
            import psycopg
            from evalkit.scaling import union_corpus as UC, union_latest
            ns = UC.latest_namespace(self.ref.namespace)
            url = os.environ["DATABASE_URL"]
            with psycopg.connect(url, autocommit=True) as c:
                held = c.execute("SELECT 1 FROM pg_namespace WHERE nspname = %s", (ns,)).fetchone()
                digest = UC.db_content_digest(c, ns, self.latest_files)["digest"] if held else None
            named = (self._build.get("latest") or {}).get("content_digest")
            if digest is None:
                _, d = union_latest.derive_latest(url, self.ref.namespace, self.ref.files, self.latest_files)
                digest = d["digest"]
            elif named is not None and digest != named:
                raise SnapshotError(f"the latest namespace {ns} has content digest {digest}, the build record names {named}")
            self._latest, self._latest_digest = (ns, digest), digest
        return self._latest

    def regulation_plan(self):
        """(the plan, the documents) of the regulation world, as the E5 setup holds them (`docflow.support.regulations.load`)."""
        self.e5_worlds()
        from evalkit import retrieval_utility as RU
        return RU.G["reg_plan"], RU.G["reg_docs"]

    def original_rows(self) -> list[dict]:
        """The oracle rows of the placed E5 documents of the seven working-document workflows (`E5Source._make_rows`), people and workspaces under the union's ids
        (checked on the x1 snapshot: 980 rows, each document's owner and workspace equal the world's). The regulation documents are `regulation_rows`."""
        self.e5_worlds()
        from evalkit import retrieval_utility as RU
        from evalkit.concurrency.source import E5Source
        rows = E5Source(None, None, None)._make_rows(RU.G["built"])
        ids = self.ids()
        # the placement also holds 120 documents of the regulation workflow, which the union does not: its regulation world is the regulation plan's 300 texts
        return [_union_row(r, ids, r["workflow"]) for r in rows if r["workflow"] != "regulation_single"]

    def generated_rows(self) -> list[dict]:
        """The oracle rows of the generated documents: the row of the template with `doc` the generated id and `text_file` the snapshot's own chunks file.
        A generated document whose template has no placement row (a regulation) is left to `regulation_rows`."""
        if self.size == 1:
            return []
        by_doc = {r["doc"]: r for r in self.original_rows()}
        chunks = str((Path(self.ref.manifest) / self._manifest["chunks"]["file"]).resolve())
        out = []
        for m in self._manifest["documents"]:
            t = by_doc.get(m["template"])
            if t is None:
                continue
            out.append({**copy.deepcopy(t), "doc": m["doc"], "text_file": chunks})
        return out

    def regulation_rows(self) -> list[dict]:
        """The oracle rows of the regulation documents (originals and generated), from `regulation_plan()` (`concurrency.snapshot_source.regulation_rows`)."""
        from evalkit.concurrency import snapshot_source
        return snapshot_source.regulation_rows(self)

    def manifest_rows(self) -> list[dict]:
        """The contract rows (module docstring): originals, generated and regulation rows, in document-id order."""
        if self._rows is None:
            rows = sorted(self.original_rows() + self.generated_rows() + self.regulation_rows(), key=lambda r: r["doc"])
            check_rows(rows)
            self._rows = rows
        return self._rows

    def close(self) -> None:
        for r in self._repos:
            try:
                r.close()
            except Exception:  # a handle already closed
                pass
        self._repos = []


def _union_row(row: dict, ids, world: str) -> dict:
    """A manifest row with every person and workspace id of `world` replaced by the union's: every string and key of the row that is such an id."""
    def one(x):
        if isinstance(x, str):
            return ids.person(world, x) if x in ids.people else ids.workspace(world, x) if x in ids.spaces else x
        if isinstance(x, dict):
            return {one(k): one(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [one(v) for v in x]
        return x
    out = one(row)
    out["text_file"] = row["text_file"]
    out["workflow_file"] = row["workflow_file"]
    return out


def check_join(*records: "DigestRecord | dict") -> dict:
    """The digest join: stops (SnapshotError) unless every record names the same size, allocation digest, world digest and database digest, and the same
    pairs digest, manifest sha256 and latest-namespace digest wherever the records that hold one agree. Returns the common record."""
    recs = [r.as_dict() if isinstance(r, DigestRecord) else dict(r) for r in records]
    if not recs:
        raise SnapshotError("the digest join has no record")
    for key in ("size", "allocation_digest", "world_digest", "db_digest"):
        vals = {r.get(key) for r in recs}
        if len(vals) > 1:
            raise SnapshotError(f"the records do not belong together: {key} is {sorted(map(str, vals))}")
    out = dict(recs[0])
    for key in ("pairs_digest", "manifest_sha256", "latest_digest", "vectors_digest"):
        vals = {r[key] for r in recs if r.get(key) is not None}
        if len(vals) > 1:
            raise SnapshotError(f"the records do not belong together: {key} is {sorted(vals)}")
        out[key] = next(iter(vals), None)
    return out

