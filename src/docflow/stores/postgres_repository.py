"""The repository on PostgreSQL with pgvector, and files on disk.

    <root>/<unit>/<document>/<version>/original.<suffix>     the original file of every version
    <namespace>                  schema: people, units, workspaces, workflow definitions, the map from a document to its unit
    <namespace>_u_<unit>_<hash>  one schema per unit: its documents, versions, passages with vectors, and history

Needs the optional `psycopg` (version 3) driver; the engine and the in-memory repository do not. With `pool_size` it also needs `psycopg_pool`: reads then use a
pool of connections and several threads read at the same time (each statement at READ COMMITTED); writes keep one connection and its lock. A pooled read
sees what has been committed: the engine keeps requests out while it writes (the world's writer lock), so a request never reads half of a change.

How it keeps its promises:
  * a unit named in a call is looked up among the registered units, and only the schema name stored for it is used, quoted;
    nothing a caller types is ever part of an SQL name or a path;
  * the file of a version is written first; then its row, its passages and their vectors are written in one transaction, and the
    file is removed if the transaction does not commit (a file left by a run that died before it committed has no row, nothing refers
    to it, and the next write of that version replaces it); a version whose row exists always has its file;
  * the sha256 of a version is stored with it and checked on every read;
  * history, versions and passages cannot be updated, deleted or truncated (a trigger refuses, for every role);
  * no table holds where a document stands: that is read off the history.
"""

from __future__ import annotations

import hashlib
from collections import Counter
import json
import math
import re
import threading
from contextlib import contextmanager
from pathlib import Path

try:
    import psycopg
    from psycopg import errors, sql
except ImportError as error:  # the in-memory repository works without it
    raise ImportError("docflow.stores.postgres_repository needs the optional 'psycopg' driver (version 3)") from error

from . import migrate
from .people_roles_units import User, Workspace
from .repository import (DIMS, BadRecord, ContentIntegrityError, DocumentRecord, HistoryConflict, NoSuchRecord, PassageIn,
                         Repository, UnitIndex, UnknownUnit, VersionExists, VersionRecord, check_version, folder_name, relative_path,
                         sha256_hex)
from .search_index import B, K1, Corpus, Passage, bm25_idf, words as _words

NAMESPACE = re.compile(r"^[a-z][a-z0-9_]{0,19}$")


def _counted(breadcrumb: str, content: str) -> tuple[int, str]:
    """(number of words, JSON of word -> count) of a passage, split exactly as `Corpus` splits it for keyword search."""
    counts: dict[str, int] = {}
    for w in _words(breadcrumb + " " + content):
        counts[w] = counts.get(w, 0) + 1
    return sum(counts.values()), json.dumps(counts, ensure_ascii=False)


def vector_literal(vector) -> str:
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"



PREPARED_BELOW = 1000  # visible versions under which a statement may be prepared (psycopg's own rule); at or above, it is planned each time


def _prepare(n: int):
    """Whether a statement that takes a visible list of `n` versions may be prepared. A prepared statement can get a generic plan
    that ignores the list's length; that is harmless for short lists and costly for long ones, so long lists are planned each time."""
    return None if n < PREPARED_BELOW else False


SCORING_PREPARED_UP_TO = 312  # visible versions up to which keyword scoring may be prepared; above, it is planned each time


def _prepare_scoring(n: int):
    """Whether keyword scoring for a visible list of `n` versions may be prepared. The scoring statement joins the visible list twice
    (to keep the visible rows, then to give each its document's place); a kept plan is made without the list's length and loops over
    the list for the second join, a cost that grows with the list times the scored rows, so longer lists are planned each time."""
    return _prepare(n) if n <= SCORING_PREPARED_UP_TO else False

class PostgresRepository(Repository):
    def __init__(self, dsn: str, root: str | Path, namespace: str = "docflow", pool_size: int | None = None, pool_timeout: float = 30.0) -> None:
        """`pool_size`: connections for reads (None: reads use the one connection, as always). A read that finds every pooled connection busy waits up to
        `pool_timeout` seconds, then raises `psycopg_pool.PoolTimeout`."""
        if not NAMESPACE.match(namespace):
            raise ValueError("the namespace is a lower-case word of up to 20 letters, digits and underscores")
        self.ns, self.root = namespace, Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.fold_visible_filter = False  # see _PostgresIndex._filter: set only by the filter-cost measurement
        self._tx_depth, self._tx_files, self._tx_owner = 0, [], None
        self._conn = psycopg.connect(dsn, autocommit=True)
        self._pool = None
        self._schemas: dict[str, tuple[str, str]] = {}  # unit -> (schema name, folder name), as read from the units table
        try:
            migrate.apply_global(self._conn, self.ns)
            if pool_size:  # reads use a pool of this many connections; writes keep the one connection and its lock
                from psycopg_pool import ConnectionPool
                self._pool = ConnectionPool(dsn, min_size=pool_size, max_size=pool_size, timeout=pool_timeout, kwargs={"autocommit": True}, open=True)
                self._pool.wait()
            self._load_units()
        except BaseException:
            self.close()
            raise

    def __repr__(self) -> str:
        return f"PostgresRepository(namespace={self.ns!r}, root={str(self.root)!r})"

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
        self._conn.close()

    @contextmanager
    def _read(self):
        """The connection a read uses. Without a pool: the one connection, under its lock, as every call always did. With a pool: a connection of the pool, so reads of
        several threads run at the same time, each statement at READ COMMITTED. A thread inside `transaction()` reads on the writer connection, to see what it has written
        and not yet committed."""
        if self._pool is None or (self._tx_depth and self._tx_owner == threading.get_ident()):
            with self._lock:
                yield self._conn
        else:
            with self._pool.connection() as conn:
                yield conn

    # ── transactions ───────────────────────────────────────────────────

    @contextmanager
    def transaction(self):
        """Everything written inside is committed together or rolled back together, and the files of a version written inside a
        transaction that does not commit are removed. Writes use one connection, under a lock: writes of several threads wait for each other (so do reads, unless
        the repository has a pool: see `_read`). The thread that has a transaction open reads on that connection, so it sees what it has written."""
        with self._lock:
            outer = self._tx_depth == 0
            if outer:
                self._tx_files, self._tx_owner = [], threading.get_ident()
                known = set(self._schemas)
            self._tx_depth += 1
            try:
                with self._conn.transaction():
                    yield
            except BaseException:
                if outer:
                    for path in self._tx_files:
                        path.unlink(missing_ok=True)
                    for unit in [u for u in self._schemas if u not in known]:  # a unit registered inside the transaction is gone with it
                        schema = self._schemas.pop(unit)[0]
                        self.__dict__.get("_chunk_words", {}).pop(schema, None)
                raise
            finally:
                self._tx_depth -= 1
                if outer:
                    self._tx_files, self._tx_owner = [], None

    # ── helpers ────────────────────────────────────────────────────────

    def _t(self, table: str) -> sql.Composed:
        return sql.SQL("{}.{}").format(sql.Identifier(self.ns), sql.Identifier(table))

    def _x(self, unit: str, table: str) -> sql.Composed:
        return sql.SQL("{}.{}").format(sql.Identifier(self._unit(unit)[0]), sql.Identifier(table))

    def _unit(self, unit) -> tuple[str, str]:
        """The schema and folder of a registered unit. Anything else is refused before an SQL name is built."""
        if not isinstance(unit, str):
            raise UnknownUnit("that unit is not registered")
        if unit not in self._schemas:
            self._load_units()  # never from inside a `_read`: with a pool that would take a second connection
            if unit not in self._schemas:
                raise UnknownUnit("that unit is not registered")
        return self._schemas[unit]

    def _load_units(self) -> None:
        """Reads every registered unit's schema and folder, so that a later `_unit` or `_x` is a lookup in memory (made when the repository opens, and again for a unit
        another process registered since)."""
        with self._read() as conn:
            rows = conn.execute(sql.SQL("SELECT unit_id, schema_name, dir_name FROM {}").format(self._t("units"))).fetchall()
        for unit, schema, folder in rows:
            self._schemas[unit] = (schema, folder)

    # ── orgs, units, people ────────────────────────────────────────────

    def put_org(self, org):
        with self._lock:
            self._conn.execute(sql.SQL("INSERT INTO {} (org_id) VALUES (%s) ON CONFLICT DO NOTHING").format(self._t("orgs")), (org,))

    def orgs(self):
        with self._read() as conn:
            return [r[0] for r in conn.execute(sql.SQL("SELECT org_id FROM {} ORDER BY ordinal").format(self._t("orgs")))]

    def put_unit(self, unit, org=None):
        if not isinstance(unit, str) or not unit or len(unit) > 64 or any(ord(c) < 32 for c in unit):
            raise BadRecord("a unit id is 1 to 64 printable characters")
        schema = f"{self.ns}_u_{re.sub(r'[^a-z0-9]', '', unit.lower())[:16]}_{hashlib.sha256(unit.encode()).hexdigest()[:8]}"
        with self._lock, self._conn.transaction():
            self._conn.execute(sql.SQL("INSERT INTO {} (unit_id, schema_name, dir_name, org) VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING").format(self._t("units")),
                               (unit, schema, folder_name(unit), org))
            self._conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
            migrate.apply_unit(self._conn, self.ns, schema)

    def units(self):
        with self._read() as conn:
            return [r[0] for r in conn.execute(sql.SQL("SELECT unit_id FROM {} ORDER BY ordinal").format(self._t("units")))]

    def put_person(self, user):
        if user.unit is not None:
            self._unit(user.unit)
        with self._lock:
            self._conn.execute(sql.SQL(
                "INSERT INTO {} (user_id, org, unit, groups, org_admin, positions, attrs) VALUES (%s, %s, %s, %s::jsonb, %s, %s::jsonb, %s::jsonb) "
                "ON CONFLICT (user_id) DO UPDATE SET org = EXCLUDED.org, unit = EXCLUDED.unit, groups = EXCLUDED.groups, "
                "org_admin = EXCLUDED.org_admin, positions = EXCLUDED.positions, attrs = EXCLUDED.attrs").format(self._t("people")),
                (user.id, user.org, user.unit, json.dumps(list(user.groups)), user.org_admin, json.dumps(list(user.positions)), json.dumps(user.attrs)))

    def people(self):
        with self._read() as conn:
            rows = conn.execute(sql.SQL("SELECT user_id, org, unit, groups, org_admin, positions, attrs FROM {} ORDER BY ordinal").format(self._t("people"))).fetchall()
        return [User(r[0], r[1], tuple(r[3]), r[4], r[2], tuple(r[5]), dict(r[6])) for r in rows]

    def put_workspace(self, workspace):
        with self._lock:
            self._conn.execute(sql.SQL(
                "INSERT INTO {} (ws_id, org, members, group_roles) VALUES (%s, %s, %s::jsonb, %s::jsonb) "
                "ON CONFLICT (ws_id) DO UPDATE SET org = EXCLUDED.org, members = EXCLUDED.members, group_roles = EXCLUDED.group_roles").format(self._t("workspaces")),
                (workspace.id, workspace.org, json.dumps(workspace.members), json.dumps(workspace.group_roles)))

    def workspaces(self):
        with self._read() as conn:
            rows = conn.execute(sql.SQL("SELECT ws_id, org, members, group_roles FROM {} ORDER BY ws_id").format(self._t("workspaces"))).fetchall()
        return [Workspace(r[0], r[1], dict(r[2]), dict(r[3])) for r in rows]

    # ── workflow definitions ───────────────────────────────────────────

    def put_workflow(self, name, text):
        with self._lock, self._conn.transaction():
            sha = self.put_workflow_version(name, text)
            self.release_workflow(name, sha)
        return sha

    def workflows(self):
        """The released version of each workflow (the `workflows` table is the pointer)."""
        with self._read() as conn:
            return {r[0]: (r[1], r[2]) for r in conn.execute(sql.SQL("SELECT name, yaml, sha256 FROM {}").format(self._t("workflows")))}

    def put_workflow_version(self, name, text):
        sha = sha256_hex(text.encode("utf-8"))
        with self._lock:
            self._conn.execute(sql.SQL("INSERT INTO {} (name, sha256, yaml) VALUES (%s, %s, %s) ON CONFLICT (name, sha256) DO NOTHING")
                               .format(self._t("workflow_versions")), (name, sha, text))
        return sha

    def workflow_versions(self):
        with self._read() as conn:
            return [(r[0], r[1], r[2]) for r in conn.execute(
                sql.SQL("SELECT name, sha256, yaml FROM {} ORDER BY seq").format(self._t("workflow_versions")))]

    def release_workflow(self, name, sha256):
        with self._lock:
            row = self._conn.execute(sql.SQL("SELECT yaml FROM {} WHERE name = %s AND sha256 = %s").format(self._t("workflow_versions")),
                                     (name, sha256)).fetchone()
            if row is None:
                raise NoSuchRecord(f"no version {sha256} of workflow {name} is kept")
            self._conn.execute(sql.SQL(
                "INSERT INTO {} (name, yaml, sha256) VALUES (%s, %s, %s) ON CONFLICT (name) DO UPDATE SET yaml = EXCLUDED.yaml, sha256 = EXCLUDED.sha256, loaded_at = now()")
                .format(self._t("workflows")), (name, row[0], sha256))

    def append_release(self, entry):
        try:
            with self._lock:
                self._conn.execute(sql.SQL("INSERT INTO {} (entry) VALUES (%s::jsonb)").format(self._t("workflow_releases")), (json.dumps(entry),))
        except errors.UniqueViolation:
            raise HistoryConflict(f"release-log entry {entry.get('n')} is already there") from None

    def releases(self):
        with self._read() as conn:
            return [r[0] for r in conn.execute(sql.SQL("SELECT entry FROM {} ORDER BY seq").format(self._t("workflow_releases")))]

    # ── documents ───────────────────────────────────────────

    def put_document(self, record):
        self._unit(record.unit)
        with self._lock, self._conn.transaction():
            known = self._conn.execute(sql.SQL("SELECT unit FROM {} WHERE doc_id = %s").format(self._t("document_units")), (record.doc_id,)).fetchone()
            if known is not None and known[0] != record.unit:
                raise BadRecord("a document stays in its unit")
            if known is None:
                self._conn.execute(sql.SQL("INSERT INTO {} (doc_id, unit) VALUES (%s, %s)").format(self._t("document_units")), (record.doc_id, record.unit))
            self._conn.execute(sql.SQL(
                "INSERT INTO {} (doc_id, workflow, owner, workspace, invited) VALUES (%s, %s, %s, %s, %s::jsonb) "
                "ON CONFLICT (doc_id) DO UPDATE SET workflow = EXCLUDED.workflow, owner = EXCLUDED.owner, workspace = EXCLUDED.workspace, "
                "invited = EXCLUDED.invited").format(self._x(record.unit, "documents")),
                (record.doc_id, record.workflow, record.owner, record.workspace, json.dumps(list(record.invited))))

    def documents(self):
        with self._read() as conn:
            order = conn.execute(sql.SQL("SELECT doc_id, unit FROM {} ORDER BY ordinal").format(self._t("document_units"))).fetchall()
        tables = {unit: self._x(unit, "documents") for unit in {u for _, u in order}}  # resolved before the next read: a lookup that misses must not need a second connection
        by_unit: dict[str, dict[str, tuple]] = {}
        with self._read() as conn:
            for unit, table in tables.items():
                rows = conn.execute(sql.SQL("SELECT doc_id, workflow, owner, workspace, invited FROM {}").format(table)).fetchall()
                by_unit[unit] = {r[0]: r for r in rows}
        out = []
        for doc_id, unit in order:
            r = by_unit[unit].get(doc_id)
            if r is not None:
                out.append(DocumentRecord(r[0], unit, r[1], r[2], r[3], tuple(r[4])))
        return out

    def unit_of_document(self, doc_id):
        with self._read() as conn:
            row = conn.execute(sql.SQL("SELECT unit FROM {} WHERE doc_id = %s").format(self._t("document_units")), (doc_id,)).fetchone()
        if row is None:
            raise NoSuchRecord("no such document")
        return row[0]

    def _has_chunk_words(self, unit) -> bool:
        """Whether the unit's schema has the word counts (`unit_002_chunk_words.sql`); a schema made before it has not, until `put_unit` runs again."""
        schema = self._unit(unit)[0]
        known = self.__dict__.setdefault("_chunk_words", {})
        if not known.get(schema):
            with self._read() as conn:
                known[schema] = conn.execute("SELECT to_regclass(%s) IS NOT NULL AND to_regclass(%s) IS NOT NULL",
                                             (f'"{schema}".chunk_words', f'"{schema}".chunk_terms')).fetchone()[0]
        return known[schema]

    def _index_terms(self, unit, docs, versions, seqs=None, conn=None) -> None:
        """Adds the inverted-index rows (`chunk_terms`) of counted passages, derived from `chunk_words` in SQL: of whole versions,
        or, with `seqs`, of the passages (doc, version, seq) named."""
        terms, words, chunks = self._x(unit, "chunk_terms"), self._x(unit, "chunk_words"), self._x(unit, "chunks")
        if seqs is None:
            which, args = "(w.doc_id, w.version) IN (SELECT * FROM unnest(%s::text[], %s::int[]))", (docs, versions)
        else:
            which, args = "(w.doc_id, w.version, w.seq) IN (SELECT * FROM unnest(%s::text[], %s::int[], %s::int[]))", (docs, versions, seqs)
        (conn or self._conn).execute(sql.SQL("INSERT INTO {} (doc_id, version, term, row_no, tf, n_words) SELECT w.doc_id, w.version, e.key, c.row_no, e.value::int, w.n_words "
                                   "FROM {} w JOIN {} c USING (doc_id, version, seq), jsonb_each_text(w.words) e WHERE " + which + " ON CONFLICT DO NOTHING")
                           .format(terms, words, chunks), args)

    def units_of_documents(self, doc_ids):
        """One query for all of them (a search asks for every visible document)."""
        doc_ids = list(doc_ids)
        with self._read() as conn:
            rows = conn.execute(sql.SQL("SELECT doc_id, unit FROM {} WHERE doc_id = ANY(%s)").format(self._t("document_units")), (doc_ids,)).fetchall()
        found = dict(rows)
        if len(found) != len(set(doc_ids)):
            raise NoSuchRecord("no such document")
        return {d: found[d] for d in doc_ids}

    # ── versions: the file, the row, the passages, the vectors ─────────

    def ingest_version(self, unit, doc_id, version, content, passages, *, suffix=".txt"):
        _, unit_dir = self._unit(unit)
        check_version(version, suffix, passages, content)
        content = bytes(content)
        rel = relative_path(unit, doc_id, version, suffix)
        assert rel.startswith(unit_dir + "/")
        path = (self.root / rel)
        if self.root.resolve() not in path.resolve().parents:
            raise BadRecord("the file would fall outside the root")
        record = VersionRecord(doc_id, version, sha256_hex(content), len(content), rel)
        with self._lock:
            known = self._conn.execute(sql.SQL("SELECT 1 FROM {} WHERE doc_id = %s").format(self._x(unit, "documents")), (doc_id,)).fetchone()
            if known is None:
                raise NoSuchRecord("no such document in that unit")
            path.parent.mkdir(parents=True, exist_ok=True)
            if self._conn.execute(sql.SQL("SELECT 1 FROM {} WHERE doc_id = %s AND version = %s").format(self._x(unit, "versions")), (doc_id, version)).fetchone():
                raise VersionExists("that version is already stored")
            path.unlink(missing_ok=True)  # a file with no row is left over from a run that died before it committed: nothing refers to it
            with open(path, "xb") as f:
                f.write(content)
            if self._tx_depth:
                self._tx_files.append(path)
            try:
                with self._conn.transaction():
                    self._conn.execute(sql.SQL("INSERT INTO {} (doc_id, version, sha256, size, rel_path) VALUES (%s, %s, %s, %s, %s)")
                                       .format(self._x(unit, "versions")), (doc_id, version, record.sha256, record.size, rel))
                    with self._conn.cursor() as cur:
                        cur.executemany(
                            sql.SQL("INSERT INTO {} (doc_id, version, seq, pages, breadcrumb, content, embedding) VALUES (%s, %s, %s, %s::jsonb, %s, %s, %s::vector)")
                            .format(self._x(unit, "chunks")),
                            [(doc_id, version, p.seq, json.dumps(list(p.pages)), p.breadcrumb, p.content, None if p.vector is None else vector_literal(p.vector))
                             for p in passages])
                        if self._has_chunk_words(unit):
                            cur.executemany(sql.SQL("INSERT INTO {} (doc_id, version, seq, n_words, words) VALUES (%s, %s, %s, %s, %s::jsonb)")
                                            .format(self._x(unit, "chunk_words")),
                                            [(doc_id, version, p.seq, *_counted(p.breadcrumb, p.content)) for p in passages])
                            self._index_terms(unit, [doc_id], [version])
            except errors.UniqueViolation as e:
                path.unlink(missing_ok=True)
                raise (VersionExists("that version is already stored") if (e.diag.constraint_name or "").startswith("versions") else BadRecord("two passages have the same number")) from None
            except errors.DataException:
                path.unlink(missing_ok=True)
                raise BadRecord("a passage vector has the wrong size") from None
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        return record

    def versions(self, unit, doc_id):
        table = self._x(unit, "versions")
        with self._read() as conn:
            rows = conn.execute(sql.SQL("SELECT doc_id, version, sha256, size, rel_path FROM {} WHERE doc_id = %s ORDER BY version")
                                .format(table), (doc_id,)).fetchall()
        return [VersionRecord(*r) for r in rows]

    def read_version(self, unit, doc_id, version):
        table = self._x(unit, "versions")
        with self._read() as conn:
            row = conn.execute(sql.SQL("SELECT sha256, rel_path FROM {} WHERE doc_id = %s AND version = %s").format(table), (doc_id, version)).fetchone()
        if row is None:
            raise NoSuchRecord("no such version")
        try:
            data = (self.root / row[1]).read_bytes()
        except OSError:
            raise ContentIntegrityError(f"{doc_id} version {version}: the stored file is missing") from None
        if sha256_hex(data) != row[0]:
            raise ContentIntegrityError(f"{doc_id} version {version}: the stored content does not match its hash")
        return data

    # ── history ────────────────────────────────────────────────────────

    def append_event(self, unit, subject_id, seq, event):
        table = self._x(unit, "history")
        try:
            with self._lock:
                cur = self._conn.execute(
                    sql.SQL("INSERT INTO {t} (subject_id, seq, event) SELECT %s, %s, %s::jsonb "
                            "WHERE %s = (SELECT coalesce(max(seq) + 1, 0) FROM {t} WHERE subject_id = %s)").format(t=table),
                    (subject_id, seq, json.dumps(event), seq, subject_id))
                inserted = cur.rowcount
        except (errors.UniqueViolation, errors.CheckViolation):
            raise HistoryConflict(f"event {seq} is not the next one") from None
        if inserted != 1:
            raise HistoryConflict(f"event {seq} is not the next one")

    def events(self, unit, subject_id):
        table = self._x(unit, "history")
        with self._read() as conn:
            return [r[0] for r in conn.execute(sql.SQL("SELECT event FROM {} WHERE subject_id = %s ORDER BY seq").format(table), (subject_id,))]

    def index(self, unit):
        self._unit(unit)
        return _PostgresIndex(self, unit)

    # ── for tests: remove everything this installation made ────────────

    def drop_all(self) -> None:
        """Drops the namespace and every unit schema under it. Used by the tests on a namespace of their own."""
        with self._lock:
            names = [r[0] for r in self._conn.execute("SELECT nspname FROM pg_namespace WHERE nspname = %s OR starts_with(nspname, %s)", (self.ns, self.ns + "_u_"))]
            for name in names:
                self._conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(name)))


def _passage(r) -> Passage:
    return Passage(r[0], r[1], r[2], tuple(r[3]), r[4], r[5], r[6])


class _PostgresIndex(UnitIndex):
    def __init__(self, repo: PostgresRepository, unit: str) -> None:
        self.repo, self.unit = repo, unit
        self.t = {name: repo._x(unit, name) for name in ("chunks", "chunk_words", "chunk_terms")}  # looked up here, never while a read holds a connection

    def _visible(self, visible: dict[str, int]) -> tuple[list[str], list[int]]:
        """The visible list as the statements take it. With `fold_visible_filter` set no list is sent: the statements search the
        unit whole (the filter-cost measurement), so a person's visible list is refused then rather than searched past."""
        if self.repo.fold_visible_filter:
            if visible:
                raise ValueError("the visible-list filter is folded away: a person's visible list is not searched (a measurement)")
            return [], []
        return list(visible), [visible[d] for d in visible]

    COLUMNS = "doc_id, version, seq, pages, breadcrumb, content, row_no"

    def passages_of(self, doc, version):
        with self.repo._read() as conn:
            rows = conn.execute(sql.SQL("SELECT " + self.COLUMNS + " FROM {} WHERE doc_id = %s AND version = %s ORDER BY seq")
                                           .format(self.t["chunks"]), (doc, version)).fetchall()
        return [_passage(r) for r in rows]

    VISIBLE = "(SELECT * FROM unnest(%s::text[], %s::int[]) AS v(doc_id, version))"
    # Statements that take the visible list filter with IN (a semi-join) rather than a join, so PostgreSQL does not sort every
    # matching word row; they are prepared only for short lists (`_prepare`), since a generic plan cannot know the list's length.

    def search(self, query, visible, limit=5):
        """BM25 is computed here, over the passages of the visible versions and no others: the database ranks nothing, because
        its own text ranking would take its statistics from the whole index, and a hidden document could move a score.

        The same scores and the same order as `Corpus.search` over the visible passages, read from the word counts kept per
        passage (`chunk_words`, see `keyword_counts`). Ties keep the order of `visible`, then of the passages."""
        if not visible:
            return []
        terms = list(dict.fromkeys(_words(query)))
        if not terms:
            return []
        n, total, df = self.keyword_stats(terms, visible)
        place = {doc: i for i, doc in enumerate(visible)}
        top = self.keyword_top(terms, visible, bm25_idf(n, df), total / max(n, 1), limit, place)
        found = self.passages_by_key([key for _, _, key in top])
        return [(s, found[key]) for s, _, key in top]

    def keyword_counts(self, terms, visible):
        """(passages, total words, [(doc, row_no, words, count of each term)]) over the visible versions. Read from the kept word
        counts; passages stored before the counts existed are counted once, at their first search. A unit schema without the
        table (made before it, `put_unit` not run since) is counted by reading every visible passage, as before."""
        if not visible:
            return 0, 0, []
        docs, versions = self._visible(visible)
        chunks = self.t["chunks"]
        if not self.repo._has_chunk_words(self.unit):
            with self.repo._read() as conn:
                rows = conn.execute(sql.SQL("SELECT doc_id, row_no, breadcrumb, content FROM {} WHERE (doc_id, version) IN (SELECT * FROM unnest(%s::text[], %s::int[]))")
                                               .format(chunks), (docs, versions)).fetchall()
            n = total = 0
            hits = []
            for doc, row_no, crumb, content in rows:
                tf = Counter(_words(crumb + " " + content))
                n, total = n + 1, total + sum(tf.values())
                if any(t in tf for t in terms):
                    hits.append((doc, row_no, sum(tf.values()), [tf.get(t, 0) for t in terms]))
            return n, total, hits
        index = self.t["chunk_terms"]
        with self.repo._read() as conn:
            n, total = self._counted_visible(conn, docs, versions)
            rows = conn.execute(sql.SQL("SELECT t.doc_id, t.row_no, t.n_words, t.term, t.tf FROM {} t JOIN " + self.VISIBLE + " USING (doc_id, version) WHERE t.term = ANY(%s::text[])")
                                .format(index), (docs, versions, terms)).fetchall()
        place = {t: j for j, t in enumerate(terms)}
        found: dict = {}
        for doc, row_no, length, term, tf in rows:
            entry = found.setdefault(row_no, (doc, row_no, length, [0] * len(terms)))
            entry[3][place[term]] = tf
        return int(n), int(total), list(found.values())

    def _filter(self, clause: str) -> str:
        """The visible-list condition of a search statement. With the repository's `fold_visible_filter` set, the same statement is
        sent with the condition written as (TRUE OR condition), which PostgreSQL folds away; the join on (document, version) of keyword
        scoring is the filter's other part (`_versions_of`). The cost of the filter itself is the difference between the two, measured
        on tables that hold only visible rows (evalkit.scaling.timing --filter-cost)."""
        return f"(TRUE OR {clause})" if self.repo.fold_visible_filter else clause

    def _versions_of(self, rows: str, listed: str) -> str:
        """The join that keeps, of the scored rows, those of the listed versions, and gives each its document's place (the tie order).
        It is part of the visible-list filter: with `fold_visible_filter` set there is no join, every row is kept, and ties are
        ordered by row alone."""
        if self.repo.fold_visible_filter:
            return f"{rows} CROSS JOIN (SELECT 0 AS place) {listed}"
        return f"{rows} JOIN {listed} USING (doc_id, version)"

    def _counted_visible(self, conn, docs, versions) -> tuple[int, int]:
        """(passages, total words) of the visible versions, from the kept word counts; passages stored before the counts existed are
        counted here, once, and put in the inverted index. Called inside `_read`, and the rows it adds are written on the connection of that read: they are derived from the stored
        passages and written with ON CONFLICT DO NOTHING, so two readers that fill the same rows at once agree (with a pool this is not under the writer lock)."""
        chunks, counted = self.t["chunks"], self.t["chunk_words"]
        count = sql.SQL("SELECT count(*), count(w.doc_id), coalesce(sum(w.n_words), 0) FROM {} c LEFT JOIN {} w USING (doc_id, version, seq) "
                        "WHERE " + self._filter("(c.doc_id, c.version) IN " + self.VISIBLE)).format(chunks, counted)
        n, have, total = conn.execute(count, (docs, versions), prepare=_prepare(len(docs))).fetchone()
        if have < n:
            missing = conn.execute(sql.SQL("SELECT c.doc_id, c.version, c.seq, c.breadcrumb, c.content FROM {} c JOIN " + self.VISIBLE + " USING (doc_id, version) "
                                           "LEFT JOIN {} w USING (doc_id, version, seq) WHERE w.doc_id IS NULL").format(chunks, counted), (docs, versions)).fetchall()
            with conn.transaction(), conn.cursor() as cur:
                cur.executemany(sql.SQL("INSERT INTO {} (doc_id, version, seq, n_words, words) VALUES (%s, %s, %s, %s, %s::jsonb) ON CONFLICT DO NOTHING").format(counted),
                                [(d, v, s, *_counted(crumb, content)) for d, v, s, crumb, content in missing])
                self.repo._index_terms(self.unit, [m[0] for m in missing], [m[1] for m in missing], [m[2] for m in missing], conn=conn)
            n, have, total = conn.execute(count, (docs, versions), prepare=_prepare(len(docs))).fetchone()
        return int(n), int(total)

    def keyword_stats(self, terms, visible):
        """BM25's statistics over the visible versions, counted in the database: (passages, total words, passages holding each term)."""
        if not visible and not self.repo.fold_visible_filter:
            return 0, 0, [0] * len(terms)
        if not self.repo._has_chunk_words(self.unit):
            return super().keyword_stats(terms, visible)
        docs, versions = self._visible(visible)
        with self.repo._read() as conn:
            n, total = self._counted_visible(conn, docs, versions)
            held = dict(conn.execute(sql.SQL("SELECT t.term, count(*) FROM {} t WHERE " + self._filter("(t.doc_id, t.version) IN " + self.VISIBLE) +
                                             " AND t.term = ANY(%s::text[]) GROUP BY t.term").format(self.t["chunk_terms"]),
                                     (docs, versions, terms), prepare=_prepare(len(docs))).fetchall())
        return n, total, [int(held.get(t, 0)) for t in terms]

    def keyword_top(self, terms, visible, idf, avg, limit, place):
        """This unit's best `limit` passages, scored in the database: only they are sent back. The score is `bm25_score` written in
        SQL with the same operations in the same order (float8, the term weights and average length passed in), so every score is
        the same float as in Python, and ties are broken the same way (place of the document, then row)."""
        if (not visible and not self.repo.fold_visible_filter) or limit <= 0:
            return []
        if not self.repo._has_chunk_words(self.unit):
            return super().keyword_top(terms, visible, idf, avg, limit, place)
        docs, versions = self._visible(visible)
        p: dict = {"docs": docs, "versions": versions, "places": [place[d] for d in docs], "terms": terms, "avg": float(avg), "limit": limit}
        tf_cols, parts = [], []
        for j, t in enumerate(terms):
            p[f"t{j}"], p[f"i{j}"] = t, float(idf[j])
            tf_cols.append(f", coalesce(max(t.tf) FILTER (WHERE t.term = %(t{j})s), 0) AS f{j}")
            parts.append(f" + CASE WHEN f{j} > 0 THEN ((%(i{j})s::float8 * f{j}) * {K1 + 1!r}::float8) / "
                         f"(f{j} + {K1!r}::float8 * ({1 - B!r}::float8 + ({B!r}::float8 * len) / %(avg)s::float8)) ELSE 0::float8 END")
        query = sql.SQL("WITH v AS (SELECT * FROM unnest(%(docs)s::text[], %(versions)s::int[], %(places)s::int[]) AS v(doc_id, version, place)), "
                        "h AS (SELECT t.row_no, t.doc_id, t.version, max(t.n_words) AS len" + "".join(tf_cols) + " FROM {} t "
                        "WHERE " + self._filter("(t.doc_id, t.version) IN (SELECT doc_id, version FROM v)") + " AND t.term = ANY(%(terms)s::text[]) GROUP BY t.row_no, t.doc_id, t.version) "
                        "SELECT score, place, row_no FROM (SELECT v.place, h.row_no, 0::float8" + "".join(parts) + " AS score FROM " + self._versions_of("h", "v") + ") s "
                        "WHERE score > 0 ORDER BY score DESC, place, row_no LIMIT %(limit)s").format(self.t["chunk_terms"])
        with self.repo._read() as conn:
            rows = conn.execute(query, p, prepare=_prepare_scoring(len(docs))).fetchall()
        return [(float(s), int(pl), int(r)) for s, pl, r in rows]

    def passages_by_key(self, keys):
        if not keys:
            return {}
        with self.repo._read() as conn:
            rows = conn.execute(sql.SQL("SELECT " + self.COLUMNS + " FROM {} WHERE row_no = ANY(%s)").format(self.t["chunks"]), (list(keys),)).fetchall()
        return {r[6]: _passage(r) for r in rows}

    def _search_every_passage(self, query, visible, limit):
        """The search before the word counts: every visible passage is read and split into words at each query."""
        docs, versions = self._visible(visible)
        with self.repo._read() as conn:
            rows = conn.execute(
                sql.SQL("SELECT " + self.COLUMNS + " FROM {} WHERE (doc_id, version) IN (SELECT * FROM unnest(%s::text[], %s::int[])) ORDER BY row_no")
                .format(self.t["chunks"]), (docs, versions)).fetchall()
        return Corpus([_passage(r) for r in rows]).search(query, visible, limit)

    def similar(self, vector, visible, limit=5):
        """The visible versions are part of the query, so the nearest passages are chosen among them; never the nearest first, filtered after."""
        if not visible and not self.repo.fold_visible_filter:
            return []
        if len(vector) != DIMS:
            raise BadRecord("the query vector has the wrong size")
        docs, versions = self._visible(visible)
        q = vector_literal(vector)
        with self.repo._read() as conn:
            rows = conn.execute(
                sql.SQL("SELECT " + self.COLUMNS + ", 1 - (embedding <=> %s::vector) AS similarity FROM {} "
                        "WHERE " + self._filter("(doc_id, version) IN (SELECT * FROM unnest(%s::text[], %s::int[]))") + " AND embedding IS NOT NULL "
                        "ORDER BY embedding <=> %s::vector, row_no LIMIT %s").format(self.t["chunks"]),
                (q, docs, versions, q, limit), prepare=_prepare(len(docs))).fetchall()
        return [(float(r[7]), _passage(r)) for r in rows]
