"""The "latest" namespace of a union snapshot, derived once from the restored full namespace by SQL (no engine world, no Writer): the same repository with only
the current version of each document (`union_corpus.keep_current`'s result), as `<full namespace>_latest`, in the same database, so that one snapshot of the cluster holds
both namespaces and a shard restores once.

The derived namespace is made by the repository's own migrations (`PostgresRepository` and `put_unit` create the tables, indexes and append-only triggers), then its
rows are copied from the full namespace with the triggers bypassed (`session_replication_role = replica`): every row of the global tables, of each unit's `documents`
and `history`, and, of `versions`, `chunks`, `chunk_words` and `chunk_terms`, only the rows of each document's highest stored version (the world's current one: the
union writes versions 1 .. current). The version files of those versions are copied under the new root. The result is checked by `union_corpus.db_content_digest`
(rows without their wall-clock columns, and the sha256 of the version files), the digest a Writer-built latest namespace gives for the same world.

    derive_latest(url, full_ns, full_files, latest_files) -> (latest namespace, content digest dict)
"""
from __future__ import annotations

import shutil
from pathlib import Path

import psycopg
from psycopg import sql

from evalkit.scaling.union_corpus import db_content_digest, drop_namespace, latest_namespace

GLOBAL_COPIED = ("orgs", "people", "workspaces", "workflows", "workflow_versions", "workflow_releases", "document_units")  # `units` and `schema_migrations` are made by the repository
UNIT_ALL = ("documents", "history")
UNIT_CURRENT = ("versions", "chunks", "chunk_words", "chunk_terms")  # the tables that hold rows per version


def _columns(conn, schema: str, table: str) -> list[str]:
    return [c for (c,) in conn.execute("SELECT column_name FROM information_schema.columns WHERE table_schema = %s AND table_name = %s AND is_generated = 'NEVER' "
                                       "ORDER BY ordinal_position", (schema, table)).fetchall()]


def _copy(conn, src: str, dst: str, table: str, where: str = "") -> int:
    cols = sql.SQL(", ").join(sql.Identifier(c) for c in _columns(conn, src, table))
    q = sql.SQL("INSERT INTO {d}.{t} ({c}) OVERRIDING SYSTEM VALUE SELECT {c} FROM {s}.{t} x").format(d=sql.Identifier(dst), t=sql.Identifier(table), c=cols, s=sql.Identifier(src))
    if where:
        q = q + sql.SQL(" " + where)
    return conn.execute(q).rowcount


def derive_latest(url: str, full_ns: str, full_files, latest_files) -> tuple[str, dict]:
    """The latest namespace of `full_ns` (its files under `full_files`), written under `latest_files`; an existing one is dropped first. Returns (namespace,
    `db_content_digest` of it with its version files)."""
    from docflow.stores.postgres_repository import PostgresRepository
    ns, full_files, latest_files = latest_namespace(full_ns), Path(full_files), Path(latest_files)
    shutil.rmtree(latest_files, ignore_errors=True)
    with psycopg.connect(url, autocommit=True) as c:
        drop_namespace(c, ns)
    repo = PostgresRepository(url, latest_files, namespace=ns)
    try:
        conn = repo._conn
        units = conn.execute(sql.SQL("SELECT unit_id, schema_name, org FROM {}.units ORDER BY ordinal").format(sql.Identifier(full_ns))).fetchall()
        for unit, _, org in units:  # the unit schemas, made as the repository makes them, in the full namespace's order
            repo.put_unit(unit, org)
        new = dict(conn.execute(sql.SQL("SELECT unit_id, schema_name FROM {}.units").format(sql.Identifier(ns))).fetchall())
        with conn.transaction():
            conn.execute("SET LOCAL session_replication_role = replica")  # the search tables refuse inserts of old rows: append-only triggers, foreign keys
            for t in GLOBAL_COPIED:
                _copy(conn, full_ns, ns, t)
            for unit, old, _ in units:
                dst = new[unit]
                for t in UNIT_ALL:
                    _copy(conn, old, dst, t)
                cur = sql.SQL("WHERE (x.doc_id, x.version) IN (SELECT doc_id, max(version) FROM {}.versions GROUP BY doc_id)").format(sql.Identifier(old)).as_string(conn)
                for t in UNIT_CURRENT:
                    _copy(conn, old, dst, t, cur)
        files = 0
        for unit, _, _ in units:
            for rel, in conn.execute(sql.SQL("SELECT rel_path FROM {}.versions").format(sql.Identifier(new[unit]))).fetchall():
                (latest_files / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(full_files / rel, latest_files / rel)
                files += 1
        for unit, _, _ in units:
            for t in UNIT_CURRENT:
                conn.execute(sql.SQL("VACUUM ANALYZE {}.{}").format(sql.Identifier(new[unit]), sql.Identifier(t)))
        return ns, db_content_digest(conn, ns, latest_files)
    finally:
        repo.close()


class CombinedError(Exception):
    """The combined snapshot's full namespace is not the full-only snapshot's, or its latest namespace is not what the record names."""


def combined_record(url: str, full_build: dict, latest_files) -> dict:
    """The build record of a combined snapshot (full + latest in one cluster): the full-only build's record with `latest` added (namespace, files folder,
    content digest of the derived namespace and its version files) and `full_equals_full_only`: the full namespace's database digest (`union.db_digest`, rows and
    version files) is, after the derive, still the full-only snapshot's. Stops (CombinedError) when it is not, or when the derived namespace does not hold exactly
    the current version of each document."""
    from evalkit.scaling import union
    full_ns, full_files = full_build["namespace"], Path(full_build["files"])
    ns, digest = derive_latest(url, full_ns, full_files, latest_files)
    with psycopg.connect(url, autocommit=True) as c:
        now = union.db_digest(c, full_ns, full_files)
        held: dict = {}
        for (s,) in c.execute("SELECT nspname FROM pg_namespace WHERE starts_with(nspname, %s)", (ns + "_u_",)).fetchall():
            for d, vs in c.execute(sql.SQL("SELECT doc_id, array_agg(DISTINCT version) FROM {}.chunks GROUP BY doc_id").format(sql.Identifier(s))).fetchall():
                held[d] = vs
        want = {}
        for (s,) in c.execute("SELECT nspname FROM pg_namespace WHERE starts_with(nspname, %s)", (full_ns + "_u_",)).fetchall():
            for d, v in c.execute(sql.SQL("SELECT doc_id, max(version) FROM {}.versions GROUP BY doc_id").format(sql.Identifier(s))).fetchall():
                want[d] = [v]
    if now["digest"] != full_build["db_digest"]["digest"]:
        raise CombinedError(f"the full namespace {full_ns} is not the full-only snapshot's after the derive: {now['digest']} against {full_build['db_digest']['digest']}")
    bad = sorted(d for d in set(held) | set(want) if held.get(d) != want.get(d))
    if bad:
        raise CombinedError(f"the latest namespace does not hold exactly the current version of each document, e.g. {bad[:3]}")
    return {**full_build, "latest": {"namespace": ns, "files": str(Path(latest_files)), "content_digest": digest["digest"], "tables": len(digest["tables"]),
                                     "table_rows": {t: v[0] for t, v in digest["tables"].items()},
                                     "documents": len(want), "version_files": (digest.get("files") or {}).get("count")},
            "full_equals_full_only": True, "full_only_db_digest": full_build["db_digest"]["digest"]}


def verify_combined(url: str, rec: dict) -> dict:
    """A restored combined snapshot is the build's: the full namespace (`union verify`: database digest and loaded world) and the latest namespace (content digest
    of its rows and version files) equal the record's. Stops (CombinedError) otherwise."""
    from evalkit.scaling import union
    full_ns = rec["namespace"]
    with psycopg.connect(url, autocommit=True) as c:
        got = db_content_digest(c, rec["latest"]["namespace"], Path(rec["latest"]["files"]))["digest"]
    if got != rec["latest"]["content_digest"]:
        raise CombinedError(f"the restored latest namespace has content digest {got}, the record names {rec['latest']['content_digest']}")
    with psycopg.connect(url, autocommit=True) as c:
        digest = union.db_digest(c, full_ns, Path(rec["files"]))["digest"]
    if digest != rec["full_only_db_digest"]:
        raise CombinedError(f"the restored full namespace has database digest {digest}, the full-only snapshot's is {rec['full_only_db_digest']}")
    return {"verified": True, "size": rec["size"], "full_db_digest": digest, "latest_content_digest": got}


class QuickVerifyError(Exception):
    """A restored machine is not the build's by the quick check: stop it."""


def quick_verify(url: str, build: dict, files, *, combined: dict | None = None, min_free_gb: float = 5.0) -> dict:
    """The check every machine runs after a restore once the first restore of its size has had the deep one (`union verify`, the digests of every row and file):
    (1) the free space under `files` is at least `min_free_gb` GB; (2) every table of the full namespace holds the row count `build["db_digest"]["tables"]` records;
    (3) the loader's own world digest (`union.world_digest(union.loaded(repo))`) is `build["world_digest"]`; (4) for a combined snapshot (`combined`: its record), the
    latest namespace holds `latest.documents` documents with exactly one version each, and, where the record has `latest.table_rows`, those row counts. Any mismatch
    stops (QuickVerifyError) before the machine is used. Returns what was checked."""
    import shutil
    from evalkit.scaling import union
    free = shutil.disk_usage(Path(files)).free / 1e9
    if free < min_free_gb:
        raise QuickVerifyError(f"{files}: {free:.1f} GB free, at least {min_free_gb} GB are needed")
    out = {"free_gb": round(free, 1)}
    with psycopg.connect(url, autocommit=True) as c:
        bad = []
        for t, (rows, _) in build["db_digest"]["tables"].items():
            s, name = t.split(".", 1)
            n = c.execute(sql.SQL("SELECT count(*) FROM {}.{}").format(sql.Identifier(s), sql.Identifier(name))).fetchone()[0]
            if n != rows:
                bad.append((t, rows, n))
        if bad:
            raise QuickVerifyError(f"{len(bad)} tables hold other row counts than the build's, e.g. {bad[:3]} (table, build, restored)")
        out["tables_checked"] = len(build["db_digest"]["tables"])
        if combined is not None:
            lat = combined["latest"]
            held, versions = 0, 0
            for (sch,) in c.execute("SELECT nspname FROM pg_namespace WHERE starts_with(nspname, %s)", (lat["namespace"] + "_u_",)).fetchall():
                held += c.execute(sql.SQL("SELECT count(*) FROM {}.documents").format(sql.Identifier(sch))).fetchone()[0]
                versions += c.execute(sql.SQL("SELECT count(*) FROM {}.versions").format(sql.Identifier(sch))).fetchone()[0]
            if held != lat["documents"] or versions != lat["documents"]:
                raise QuickVerifyError(f"the latest namespace holds {held} documents and {versions} versions, the record names {lat['documents']} documents with one version each")
            for t, rows in (lat.get("table_rows") or {}).items():
                s, name = t.split(".", 1)
                n = c.execute(sql.SQL("SELECT count(*) FROM {}.{}").format(sql.Identifier(s), sql.Identifier(name))).fetchone()[0]
                if n != rows:
                    raise QuickVerifyError(f"latest table {t} holds {n} rows, the record names {rows}")
            out["latest_documents"] = held
    from docflow.stores.postgres_repository import PostgresRepository
    repo = PostgresRepository(url, Path(files), namespace=build["namespace"])
    try:
        got = union.world_digest(union.loaded(repo))
    finally:
        repo.close()
    if got != build["world_digest"]:
        raise QuickVerifyError(f"the world loaded from the restored namespace has digest {got}, the build's {build['world_digest']}")
    out["world_digest"] = got
    return out


def main(argv: list[str]) -> int:
    import argparse
    import json
    import os
    ap = argparse.ArgumentParser(prog="python -m evalkit.scaling.union_latest")
    ap.add_argument("--build", help="the full-only snapshot's build.json (restored)")
    ap.add_argument("--latest-files")
    ap.add_argument("--out", help="the combined snapshot's build record")
    ap.add_argument("--verify", help="a restored combined snapshot's build_combined.json: check both namespaces against it (the deep check)")
    ap.add_argument("--quick-verify", help="a restored combined snapshot's build_combined.json: the quick check (free space, row counts, the loader's world digest)")
    a = ap.parse_args(argv)
    if a.quick_verify:
        rec = json.loads(Path(a.quick_verify).read_text())
        try:
            print(json.dumps({"quick_verified": True, **quick_verify(os.environ["DATABASE_URL"], rec, rec["files"], combined=rec)}))
        except QuickVerifyError as e:
            print(f"QUICK VERIFY STOP: {e}")
            return 3
        return 0
    if a.verify:
        print(json.dumps(verify_combined(os.environ["DATABASE_URL"], json.loads(Path(a.verify).read_text()))))
        return 0
    if not (a.build and a.latest_files and a.out):
        ap.error("--build, --latest-files and --out are needed (or --verify)")
    rec = combined_record(os.environ["DATABASE_URL"], json.loads(Path(a.build).read_text()), a.latest_files)
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("size", "latest", "full_equals_full_only")}))
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main(sys.argv[1:]))
