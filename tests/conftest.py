from pathlib import Path

import pytest

from docflow import Context, Machine, Person

WORKFLOWS = Path(__file__).parent.parent / "workflows"  # the workflows of the paper
FIXTURES = Path(__file__).parent / "fixtures"  # small workflows only the unit tests use (`policy_analysis`, `report`)


def load(name: str) -> Machine:
    path = WORKFLOWS / f"{name}.yml"
    return Machine.load(path if path.exists() else FIXTURES / f"{name}.yml")


def person(id: str, role: str | None = "viewer", **kw) -> Person:
    return Person(id=id, email=f"{id}@acme.test", role=role, **kw)


@pytest.fixture
def people():
    return {
        "ann": person("ann", "contributor"),  # the author
        "bob": person("bob", "editor"),
        "cat": person("cat", "editor"),
        "dan": person("dan", "viewer"),
    }


@pytest.fixture
def ctx(people):
    """Builds a Context for `who` acting; `members` is everyone."""

    def make(who: str, **kw) -> Context:
        return Context(actor=people[who], author_id="ann", members=tuple(people.values()), **kw)

    return make


@pytest.fixture(autouse=True)
def machine_has_room(monkeypatch):
    """The readings of free memory and free disk (`runcheck.mem_available_gib` without a file, `runcheck.disk_free_gib`) are large in every test, so no test depends on the machine it runs on;
    a reading of a given meminfo file is the real one. A test of a stop or a gate patches the reading low itself."""
    try:
        from evalkit.e6 import runcheck
    except ImportError:                                   # a test run without the evaluation package on the path
        return
    real = runcheck.mem_available_gib
    monkeypatch.setattr(runcheck, "mem_available_gib", lambda meminfo=None, unknown=None: real(meminfo, unknown) if meminfo is not None else 1000.0)
    monkeypatch.setattr(runcheck, "disk_free_gib", lambda path: 1000.0)


# The studies settle the database before every timing (`common.settle`: VACUUM, which marks pages all-visible only if no other session holds an older snapshot): a second pytest
# process using the same database at that moment makes the settle stop, by design. The tests of these files therefore take one advisory lock of the database while they
# run, so that two processes on one database wait for each other instead of failing.
SETTLING_FILES = frozenset(['test_release_integrity.py', 'test_release_rules.py', 'test_scaling_hnsw.py', 'test_scaling_sql.py', 'test_strong_filter.py', 'test_union.py', 'test_union_corpus.py', 'test_union_quick_verify.py', 'test_union_source_interface.py', 'test_union_source_join.py'])


@pytest.fixture(autouse=True)
def one_settling_test_per_database(request):
    import os
    if not os.environ.get("DATABASE_URL") or request.node.path.name not in SETTLING_FILES:
        yield
        return
    try:
        import psycopg
    except ImportError:
        yield
        return
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as lock:
        # a waiting `pg_advisory_lock` statement holds a snapshot while it waits, and that snapshot stops the other process's VACUUM from
        # marking pages all-visible; so wait by polling the non-blocking form, which holds no snapshot between the polls
        import time
        while not lock.execute("SELECT pg_try_advisory_lock(71828182)").fetchone()[0]:
            time.sleep(1)
        try:
            yield
        finally:
            lock.execute("SELECT pg_advisory_unlock(71828182)")


# A counted run of the suite sets STATEGATE_REQUIRE_POSTGRES=1: then a test that skips because PostgreSQL is not there (no DATABASE_URL, no pgvector, no
# psycopg) is reported as failed, not skipped, so a run that was meant to cover PostgreSQL cannot pass without it. Without the variable such a test skips.
POSTGRES_SKIP_WORDS = ("DATABASE_URL", "PostgreSQL", "postgres", "pgvector", "psycopg")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    import os

    outcome = yield
    report = outcome.get_result()
    if not report.skipped or not os.environ.get("STATEGATE_REQUIRE_POSTGRES"):
        return
    reason = report.longrepr[2] if isinstance(report.longrepr, tuple) and len(report.longrepr) == 3 else str(report.longrepr)
    if any(w.lower() in str(reason).lower() for w in POSTGRES_SKIP_WORDS):
        report.outcome = "failed"
        report.longrepr = f"STATEGATE_REQUIRE_POSTGRES is set, and this test was skipped for want of PostgreSQL: {reason}"
