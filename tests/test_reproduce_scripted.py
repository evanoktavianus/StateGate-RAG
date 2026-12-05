"""`python -m evalkit.reproduce --only e6,e7 --scripted`, the README's run with a fake model (no key, no cost), runs to the end: the agent runs keep their answers,
and the tools return nothing the oracle does not let the asker read under filtering (exit status 0)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from evalkit import reproduce as R

ROOT = Path(__file__).resolve().parents[1]


def test_the_scripted_e6_and_e7_samples_run_to_the_end(tmp_path):
    if missing := R.preflight({"e6", "e7"}, scripted=True):   # what `reproduce` itself refuses to start without
        pytest.skip("the data is not set up: " + "; ".join(missing))
    env = {k: v for k, v in os.environ.items() if k not in ("OPENROUTER_API_KEY", "DATABASE_URL")} | {"PYTHONPATH": "src:eval"}
    done = subprocess.run([sys.executable, "-m", "evalkit.reproduce", "--only", "e6,e7", "--scripted", "--out", str(tmp_path / "out")],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    results = json.loads((tmp_path / "out" / "comparison.json").read_text())
    assert results["e6"]["compared"] > 0 and results["e6"]["differences"] == 0
    assert results["e7"]["compared"] > 0 and results["e7"]["differences"] == 0
