"""The quick check after a restore (evalkit.scaling.union_latest.quick_verify): free space, row counts against the build record, the loader's own world digest;
a missing table row stops the machine."""
import json
import os
import secrets

import pytest

import union_fixture as F
from evalkit.scaling import union as U
from evalkit.scaling import union_latest as L

FREE = 0.001  # the tests are about the other checks: a test machine's temp disk need not hold 5 GB
pg = pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="DATABASE_URL is not set")


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    if not os.environ.get("DATABASE_URL"):
        pytest.skip("DATABASE_URL is not set")
    from docflow.stores.postgres_repository import PostgresRepository
    ws = F.worlds()
    built = U.build(ws, 1, None, meta=F.meta(ws))
    ns = "qv" + secrets.token_hex(3)
    files = tmp_path_factory.mktemp("files")
    repo = PostgresRepository(os.environ["DATABASE_URL"], files, namespace=ns)
    try:
        U.write(built, repo, batch=4)
        build = {"namespace": ns, "files": str(files), "size": 1, "world_digest": U.check_loaded(built, repo)["world_digest"],
                 "db_digest": U.db_digest(repo._conn, ns, files)}
        yield repo, build, files
    finally:
        repo.drop_all()
        repo.close()


@pg
def test_a_restored_namespace_that_is_the_build_passes(written):
    repo, build, files = written
    out = L.quick_verify(os.environ["DATABASE_URL"], build, files, min_free_gb=FREE)
    assert out["world_digest"] == build["world_digest"] and out["tables_checked"] == len(build["db_digest"]["tables"])


@pg
def test_planted_a_missing_table_row_stops_the_machine(written):
    """The restored table holds one row fewer than the build's record names (the record's count is raised by one): the machine stops, and the unchanged record passes."""
    import copy
    repo, build, files = written
    table = next(t for t, (n, _) in build["db_digest"]["tables"].items() if t.endswith(".documents") and n > 0)
    short = copy.deepcopy(build)
    short["db_digest"]["tables"][table][0] += 1
    with pytest.raises(L.QuickVerifyError, match="row counts"):
        L.quick_verify(os.environ["DATABASE_URL"], short, files, min_free_gb=FREE)
    assert L.quick_verify(os.environ["DATABASE_URL"], build, files, min_free_gb=FREE)["tables_checked"]


@pg
def test_a_world_that_is_not_the_builds_stops_even_when_the_counts_agree(written):
    repo, build, files = written
    with pytest.raises(L.QuickVerifyError, match="world loaded"):
        L.quick_verify(os.environ["DATABASE_URL"], {**build, "world_digest": "0" * 64}, files, min_free_gb=FREE)


@pg
def test_too_little_free_space_stops_the_machine(written):
    repo, build, files = written
    with pytest.raises(L.QuickVerifyError, match="GB free"):
        L.quick_verify(os.environ["DATABASE_URL"], build, files, min_free_gb=10 ** 9)


@pg
def test_a_latest_namespace_with_other_documents_than_the_record_stops(written):
    repo, build, files = written
    fake = {"latest": {"namespace": "no_such_latest", "documents": 5}}
    with pytest.raises(L.QuickVerifyError, match="latest namespace holds"):
        L.quick_verify(os.environ["DATABASE_URL"], build, files, combined=fake, min_free_gb=FREE)


def test_low_free_space_makes_the_quick_check_command_stop_with_status_3_which_the_restore_script_turns_into_exit_4(tmp_path, monkeypatch, capsys):
    """The free-space check comes first and needs no database: the command (`union_latest --quick-verify`) prints the stop and returns 3 when the disk has less than
    asked (here: more than any disk), and `scripts/union_combined.sh restore` ends with `|| exit 4` on that status."""
    import pathlib
    rec = tmp_path / "build_combined.json"
    rec.write_text(json.dumps({"namespace": "n", "files": str(tmp_path), "size": 1, "world_digest": "w", "db_digest": {"tables": {}}, "latest": {"namespace": "n_latest", "documents": 1}}))
    real = L.quick_verify
    monkeypatch.setattr(L, "quick_verify", lambda url, build, files, **kw: real(url, build, files, **{**kw, "min_free_gb": 10 ** 9}))
    monkeypatch.setenv("DATABASE_URL", "dbname=none")
    assert L.main(["--quick-verify", str(rec)]) == 3
    out = capsys.readouterr().out
    assert "QUICK VERIFY STOP" in out and "GB free" in out
    script = (pathlib.Path(__file__).resolve().parents[1] / "scripts" / "union_combined.sh").read_text()
    assert '--quick-verify "$snap/build_combined.json" || exit 4' in script and "FULL_VERIFY" in script
