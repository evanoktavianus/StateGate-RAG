"""The E7 run goes through the runner of E6, so a record of E7 has to carry every field that runner reads (the providers, the config sha, the call counts)."""
import gzip
import json
from pathlib import Path

import pytest

from evalkit.e7 import run as E7RUN


def test_a_scripted_e7_run_finishes_and_its_records_carry_what_the_runner_reads(tmp_path):
    out = tmp_path / "e7"
    with pytest.raises(SystemExit) as stop:
        E7RUN.main(["--out", str(out), "--scripted", "--limit", "3", "--workers", "1", "--threads", "8", "--start", "3", "--max", "3"])
    assert stop.value.code == 0
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines() if l.strip()]
    assert len(rows) == 3
    for r in rows:
        assert r["providers"] == ["scripted"] and "config_sha" in r and isinstance(r["call_counts"], dict)
        assert r["stop_reason"] and "returned" in r and "tool_calls" in r
