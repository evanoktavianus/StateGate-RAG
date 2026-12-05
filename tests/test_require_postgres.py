"""With STATEGATE_REQUIRE_POSTGRES=1 (what a counted suite run sets), a test skipped for want of PostgreSQL fails; any other skip stays a skip; without
the variable nothing changes. Run on an inner pytest session that loads this suite's own conftest."""

from pathlib import Path

pytest_plugins = ("pytester",)

INNER = '''
import pytest

def test_skips_for_want_of_a_database():
    pytest.skip("DATABASE_URL is not set: the PostgreSQL repository is not tested")

@pytest.mark.skipif(True, reason="DATABASE_URL is not set: no PostgreSQL index")
def test_marked_for_want_of_a_database():
    pass

def test_skips_without_psycopg():
    pytest.importorskip("a_module_that_is_not_there_psycopg_stand_in")

def test_skips_for_another_reason():
    pytest.skip("this checks the database itself")
'''


def run_inner(pytester, monkeypatch, required: bool):
    pytester.makeconftest((Path(__file__).parent / "conftest.py").read_text(encoding="utf-8"))
    pytester.makepyfile(INNER)
    if required:
        monkeypatch.setenv("STATEGATE_REQUIRE_POSTGRES", "1")
    else:
        monkeypatch.delenv("STATEGATE_REQUIRE_POSTGRES", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    return pytester.runpytest("-p", "no:cacheprovider", "-rA")


def test_a_postgres_skip_fails_when_postgres_is_required(pytester, monkeypatch):
    result = run_inner(pytester, monkeypatch, True)
    outcomes = result.parseoutcomes()
    assert outcomes.get("skipped") == 1, result.stdout.str()  # "this checks the database itself": not for want of PostgreSQL
    assert outcomes.get("failed", 0) + outcomes.get("errors", 0) + outcomes.get("error", 0) == 3, result.stdout.str()
    assert result.ret != 0
    result.stdout.fnmatch_lines(["*STATEGATE_REQUIRE_POSTGRES is set*"])


def test_without_the_variable_every_skip_stays_a_skip(pytester, monkeypatch):
    result = run_inner(pytester, monkeypatch, False)
    assert result.parseoutcomes().get("skipped") == 4 and result.ret == 0, result.stdout.str()
