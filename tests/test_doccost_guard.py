"""The autovacuum guard and the after-build check of the doc-cost harness (evalkit.doccost.store): a VACUUM between two readings is seen,
and a freshly inserted table is refused until it is vacuumed."""
import os
import uuid

import pytest

from evalkit.doccost import store


def test_vacuum_changes_lists_only_tables_whose_counts_differ():
    before = {"s.a": [0, 0, 1, 0, None, None, "t1", None], "s.b": [0, 0, 0, 0, None, None, None, None]}
    after = {"s.a": [0, 0, 1, 0, None, None, "t1", None], "s.b": [1, 0, 1, 0, "t2", None, "t2", None], "s.c": [0] * 8}
    changed = store.vacuum_changes(before, after)
    assert [c["table"] for c in changed] == ["s.b"] and changed[0]["after"]["vacuum_count"] == 1


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="needs a PostgreSQL (DATABASE_URL)")
def test_a_vacuum_is_seen_and_a_fresh_table_is_refused_until_vacuumed():
    dsn, s = os.environ["DATABASE_URL"], "tguard" + uuid.uuid4().hex[:6]
    conn = store.connect(dsn)
    try:
        conn.execute(f"CREATE SCHEMA {s}")
        conn.execute(f"CREATE TABLE {s}.t (id int primary key, x text)")
        conn.execute(f"INSERT INTO {s}.t SELECT g, repeat('x', 200) FROM generate_series(1, 5000) g")
        conn.execute(f"ANALYZE {s}.t")  # relpages known, nothing marked all-visible yet
        with pytest.raises(SystemExit):
            store.after_build(dsn, [s], "a fresh table")
        before = store.vacuum_counts(conn, [s])
        conn.execute(f"VACUUM (ANALYZE) {s}.t")
        import time
        time.sleep(1)  # the statistics collector's counts reach pg_stat_all_tables
        changed = store.vacuum_changes(before, store.vacuum_counts(conn, [s]))
        assert [c["table"] for c in changed] == [f"{s}.t"]
        ok = store.after_build(dsn, [s], "the vacuumed table")
        assert ok["all_visible"] and ok["checkpoint"]
    finally:
        conn.execute(f"DROP SCHEMA IF EXISTS {s} CASCADE")
        conn.close()


def test_wait_idle_returns_at_once_when_the_threshold_is_above_any_load():
    from evalkit.doccost import record
    got = record.wait_idle(10_000.0, max_wait=5)
    assert got["reached"] and got["waited_seconds"] < 1
    got = record.wait_idle(-1.0, max_wait=0.5, every=0.1)
    assert not got["reached"] and got["waited_seconds"] >= 0.5


def test_machine_record_names_no_machine_and_carries_the_cpu_reference():
    from evalkit.doccost import record
    m = record.machine()
    assert "host" not in m and set((m.get("provider_metadata") or {})) <= {"region", "availability-zone"}
    ref = m["cpu_reference"]
    assert ref["loop_additions"] == 20_000_000 and ref["best_of"] == 3 and ref["seconds"] > 0
    assert record.machine()["cpu_reference"] is ref  # measured once per process


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="needs a PostgreSQL (DATABASE_URL)")
def test_all_schemas_and_running_vacuums_are_read():
    dsn, s = os.environ["DATABASE_URL"], "tguard" + uuid.uuid4().hex[:6]
    conn = store.connect(dsn)
    try:
        conn.execute(f"CREATE SCHEMA {s}")
        assert s in store.all_schemas(conn) and not any(x.startswith("pg_") for x in store.all_schemas(conn))
        running = store.vacuums_running(conn)  # nothing of ours is vacuuming; the reading of both views must work
        assert isinstance(running, list) and all(r["kind"] in ("vacuum", "analyze") for r in running)
        assert set(store.SEARCHED_TABLES) == {"chunks", "chunk_words", "chunk_terms"}
    finally:
        conn.execute(f"DROP SCHEMA IF EXISTS {s} CASCADE")
        conn.close()


def test_the_run_label_of_the_machine_is_never_the_host_name_by_default():
    import argparse
    from evalkit.doccost import httpclient
    ap = argparse.ArgumentParser()
    httpclient.add_arguments(ap)
    a = ap.parse_args(["--dsn", "x", "--namespace", "n", "--files", "f", "--size", "s", "--pairs", "p", "--run-dir", "r", "--out", "o"])
    assert a.machine is None
