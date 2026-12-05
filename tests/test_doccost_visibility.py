"""The visibility map: a timed run takes its collection and every reference with all pages all-visible (an index-only scan that reaches
a page that is not reads the table too), a collection is brought there by `maintain`, and the references of a block are vacuumed again
once every build of the block has ended. Needs PostgreSQL (DATABASE_URL) and no other session on its database."""
import argparse
import json

import psycopg
import pytest

from doccost_fixture import QUERIES, query_vector, tiny  # noqa: F401  (the fixture)
from evalkit.doccost import collection, httpclient, pairs, reference, store


def _snapshot(dsn):
    """A session holding a snapshot, as a build still copying does."""
    c = psycopg.connect(dsn)
    c.execute("BEGIN ISOLATION LEVEL REPEATABLE READ")
    c.execute("SELECT 1").fetchone()
    return c


def _dirty(conn, ns):
    """Rows written to a table in every unit schema of the namespace (the engine's own tables are append-only) that the vacuum below
    cannot mark all-visible while a snapshot is held."""
    for schema in store.unit_schemas(conn, ns).values():
        conn.execute(f"CREATE TABLE {store.q(schema)}.doccost_rows AS SELECT g FROM generate_series(1, 2000) g")


def _args(dsn, ns, files, tmp_path, port, *extra):
    loaded = collection.load(dsn, ns, files)
    loaded.repo.close()
    world = loaded.world
    target = next(iter(world.documents))
    may = sorted(p for p in world.users if world.readable_version(target, p, for_search=False) is not None)
    row = lambda q, p: {"question": q, "asker": p, "target": target, "open_doc": target, "hidden_doc": None, "visible_documents": 0, "workflow": "w"}
    pf = tmp_path / "pairs.json"
    pf.write_text(json.dumps({"pairs": [row("qa", may[0]), row("qb", may[-1])]}))
    ap = argparse.ArgumentParser()
    httpclient.add_arguments(ap)
    return ap.parse_args(["--dsn", dsn, "--namespace", ns, "--files", str(files), "--pairs", str(pf), "--size", "tiny", "--repetitions", "1",
                          "--channels", "keyword,vector,hybrid", "--port", str(port), "--run-dir", str(tmp_path / "run"), "--ref-root", str(tmp_path / "ref"),
                          "--ref-prefix", "dcv" + ns[3:9], "--ref-workers", "2", "--out", str(tmp_path / "v.json"), *extra])


def _questions(monkeypatch):
    monkeypatch.setattr(pairs, "question_set", lambda: {"qa": {"text": QUERIES[0]}, "qb": {"text": QUERIES[1]}})
    monkeypatch.setattr(pairs, "vectors", lambda ids: {q: query_vector(i) for i, q in enumerate(ids)})


def test_maintain_marks_every_page_all_visible_and_refuses_while_another_session_is_open(tiny):
    dsn, ns, _ = tiny
    conn = store.connect(dsn)
    assert store.visibility(conn, store.namespace_schemas(conn, ns))["all_visible"]  # the fixture's collection, vacuumed
    held = _snapshot(dsn)
    _dirty(conn, ns)
    store.analyze(conn, store.namespace_schemas(conn, ns))
    seen = store.visibility(conn, store.namespace_schemas(conn, ns))
    assert not seen["all_visible"] and seen["all_visible_pages"] < seen["pages"] and any(t.endswith(".doccost_rows") for t in seen["not_all_visible"])
    with pytest.raises(RuntimeError, match="other session"):
        store.maintain(conn, [ns])
    held.close()
    res = store.maintain(conn, [ns])
    assert res["other_sessions"] == 0 and not res["before"]["all_visible"] and res["after"]["all_visible"]
    assert res["after"]["all_visible_pages"] == res["after"]["pages"] > 0
    conn.close()


def test_a_run_refuses_a_collection_that_is_not_all_visible_and_records_it_when_asked(tiny, tmp_path, monkeypatch):
    dsn, ns, files = tiny
    _questions(monkeypatch)
    conn = store.connect(dsn)
    held = _snapshot(dsn)
    _dirty(conn, ns)
    store.analyze(conn, store.namespace_schemas(conn, ns))
    held.close()
    port = 20100 + (hash(ns) % 200) * 4
    with pytest.raises(SystemExit, match="not all-visible"):
        httpclient.http_run(_args(dsn, ns, files, tmp_path, port))
    res = httpclient.http_run(_args(dsn, ns, files, tmp_path, port, "--collection-visibility", "record", "--channels", "keyword"))
    assert res["settings"]["collection_visibility"] == "record" and res["collection_visibility"]["all_visible"] is False
    store.maintain(conn, [ns])
    conn.close()


def test_the_references_are_vacuumed_once_every_build_of_the_block_has_ended(tiny, tmp_path, monkeypatch):
    """Each build here runs beside a session holding a snapshot, as a build does beside another build of its block that is still copying:
    the build's own vacuum leaves its pages not all-visible; the vacuum after the block, with every build session closed, marks them."""
    dsn, ns, files = tiny
    _questions(monkeypatch)
    real = reference.build
    inside = []

    def beside_a_snapshot(conn, dsn_, src, ref_ns, visible, root):
        held = _snapshot(dsn_)
        try:
            out = real(conn, dsn_, src, ref_ns, visible, root)
            inside.append(store.visibility(conn, store.namespace_schemas(conn, ref_ns))["all_visible"])
            return out
        finally:
            held.close()

    monkeypatch.setattr(reference, "build", beside_a_snapshot)
    port = 20500 + (hash(ns) % 200) * 4
    res = httpclient.http_run(_args(dsn, ns, files, tmp_path, port))
    assert res["failures"] == [], res["failures"][:3]
    assert inside and not any(inside)  # left not all-visible by the vacuum inside each build
    assert res["references"] and all(r["visibility"]["all_visible"] and r["vacuum_after_block_seconds"] >= 0 for r in res["references"])
    assert all(b["references_all_visible"] for b in res["blocks"] if b.get("build_sessions"))
    assert res["collection_visibility"]["all_visible"] and res["settings"]["collection_visibility"] == "require"


def test_a_block_whose_references_stay_not_all_visible_is_not_timed(tiny, tmp_path, monkeypatch):
    dsn, ns, files = tiny
    _questions(monkeypatch)
    real = httpclient.build_references
    held = []

    def with_a_session_left_open(*args, **kw):
        held.append(_snapshot(dsn))  # opened before the builds and kept past the vacuum after the block
        return real(*args, **kw)

    monkeypatch.setattr(httpclient, "build_references", with_a_session_left_open)
    port = 20900 + (hash(ns) % 200) * 4
    try:
        res = httpclient.http_run(_args(dsn, ns, files, tmp_path, port))
    finally:
        for c in held:
            c.close()
    assert any("not all-visible" in f.get("error", "") for f in res["failures"]), res["failures"][:2]
    assert res["summary"].get("keyword", {}).get("requests", 0) == 0
