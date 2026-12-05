"""scripts/pg_snapshot.sh with stand-ins for stopping and starting the cluster: a data directory saved as one archive with its
sha256, restored in place of another, and an archive whose sha256 is not the one given refused before the data directory is touched."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (shutil.which("zstd") and shutil.which("sha256sum")), reason="needs zstd and sha256sum")


def _sh(tmp_path, *argv):
    log = tmp_path / "cluster.log"
    env = {**os.environ, "PGDATA": str(tmp_path / "pg" / "main"), "PG_STOP": f"sh -c 'echo stop >> {log}'",
           "PG_START": f"sh -c 'echo start >> {log}'", "PG_READY": "true"}
    return subprocess.run(["bash", str(ROOT / "scripts" / "pg_snapshot.sh"), *argv], env=env, capture_output=True, text=True)


def test_a_data_directory_is_saved_and_restored_whole(tmp_path):
    data = tmp_path / "pg" / "main"
    (data / "base").mkdir(parents=True)
    (data / "base" / "16384").write_bytes(b"index pages" * 1000)
    (data / "PG_VERSION").write_text("18\n")
    done = _sh(tmp_path, "save", str(tmp_path / "snap"))
    assert done.returncode == 0, done.stderr
    sha = (tmp_path / "snap" / "snapshot.sha256").read_text().split()[0]
    assert (tmp_path / "cluster.log").read_text().split() == ["stop", "start"]
    (data / "base" / "16384").write_bytes(b"another graph")  # the cluster changed after the save
    (data / "extra").write_text("x")
    done = _sh(tmp_path, "restore", str(tmp_path / "snap" / "snapshot.tar.zst"), sha)
    assert done.returncode == 0, done.stderr
    assert (data / "base" / "16384").read_bytes() == b"index pages" * 1000 and not (data / "extra").exists()
    assert (tmp_path / "cluster.log").read_text().split() == ["stop", "start", "stop", "start"]


def test_an_archive_of_another_sha256_is_refused_before_anything_is_stopped(tmp_path):
    data = tmp_path / "pg" / "main"
    data.mkdir(parents=True)
    (data / "PG_VERSION").write_text("18\n")
    assert _sh(tmp_path, "save", str(tmp_path / "snap")).returncode == 0
    (data / "PG_VERSION").write_text("kept\n")
    done = _sh(tmp_path, "restore", str(tmp_path / "snap" / "snapshot.tar.zst"), "0" * 64)
    assert done.returncode == 1 and "not restored" in done.stderr
    assert (data / "PG_VERSION").read_text() == "kept\n" and (tmp_path / "cluster.log").read_text().split() == ["stop", "start"]
