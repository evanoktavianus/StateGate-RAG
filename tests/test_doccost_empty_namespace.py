"""A test server started on a namespace that holds no documents stops at once with a message that names the namespace (it needs a collection:
a restored snapshot, `synth`, or the union build), instead of failing later on the statistics of an empty collection. Needs PostgreSQL (DATABASE_URL)."""

import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATABASE_URL = os.environ.get("DATABASE_URL")


@pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL is not set: the document-cost server needs PostgreSQL")
def test_a_server_on_a_namespace_without_documents_refuses_with_its_name(tmp_path):
    ns = "dcempty" + uuid.uuid4().hex[:8]
    env = {**os.environ, "PYTHONPATH": "src:eval"}
    done = subprocess.run([sys.executable, "-m", "evalkit.doccost", "serve", "--dsn", DATABASE_URL, "--namespace", ns, "--files", str(tmp_path / "files"),
                           "--port", "0", "--run-dir", str(tmp_path / "run")], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    try:
        assert done.returncode != 0
        assert f"the namespace {ns} holds no documents" in done.stdout + done.stderr, (done.stdout + done.stderr)[-1500:]
        assert "StatisticsError" not in done.stderr
    finally:
        import psycopg
        from psycopg import sql
        with psycopg.connect(DATABASE_URL, autocommit=True) as c:
            for (s,) in c.execute("SELECT nspname FROM pg_namespace WHERE nspname = %s OR starts_with(nspname, %s)", (ns, ns + "_u_")).fetchall():
                c.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(s)))
