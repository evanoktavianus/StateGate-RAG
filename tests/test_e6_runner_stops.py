"""The runner stops when free memory or free disk is low, and the one reading of memory and disk (GiB) that the runner uses.
No call to the model service; the readings are patched."""

import pytest

from evalkit.e6 import runcheck, runner

REAL_MEM, REAL_DISK = runcheck.mem_available_gib, runcheck.disk_free_gib       # taken at import: the autouse fixture of conftest.py replaces the module attributes while a test runs


def runner_of(tmp_path):
    cfg = {"out": str(tmp_path), "scripted": True, "workers": 1, "threads": 1, "cap": 10, "start": 1, "max": 1, "models": ["m"], "latency": 0.0, "fail_rate": 0.0, "ramp_seconds": 1000,
           "monitor_seconds": 0.05, "config_sha": "abc"}
    runner.CONFIG_SHA = "abc"
    return runner.Runner([], tmp_path, cfg, lambda: {})


def test_the_runner_stops_with_the_cause_memory_when_less_than_2_gib_is_available(tmp_path, monkeypatch):
    r = runner_of(tmp_path)
    r.check(1000.0, 0.0)
    assert r.stop is None                                                      # the conftest readings are large: no stop
    monkeypatch.setattr(runcheck, "mem_available_gib", lambda *a, **k: 1.9)
    r.check(1000.0, 0.0)
    assert r.stop["cause"] == "memory" and "1.9 GiB available" in r.stop["detail"]


def test_the_runner_stops_with_the_cause_disk_when_less_than_2_gib_is_free(tmp_path, monkeypatch):
    r = runner_of(tmp_path)
    monkeypatch.setattr(runcheck, "disk_free_gib", lambda path: 1.5)
    r.check(1000.0, 0.0)
    assert r.stop["cause"] == "disk" and "1.5 GiB free" in r.stop["detail"]


def test_the_runner_does_not_stop_at_exactly_the_minimum(tmp_path, monkeypatch):
    r = runner_of(tmp_path)
    monkeypatch.setattr(runcheck, "mem_available_gib", lambda *a, **k: runner.MIN_FREE_GIB)
    monkeypatch.setattr(runcheck, "disk_free_gib", lambda path: runner.MIN_FREE_GIB)
    r.check(1000.0, 0.0)
    assert r.stop is None and runner.MIN_FREE_GIB == 2.0


def test_memory_is_read_in_gib_from_the_kb_of_meminfo(tmp_path):
    f = tmp_path / "meminfo"
    f.write_text("MemTotal: 16000000 kB\nMemAvailable:   3145728 kB\n")
    assert REAL_MEM(f) == 3.0                                                  # 3 * 1024**2 kB
    assert REAL_MEM(tmp_path / "absent", unknown=99.0) == 99.0
    f.write_text("MemTotal: 1 kB\n")
    assert REAL_MEM(f, unknown=99.0) == 99.0
    with pytest.raises(RuntimeError):
        REAL_MEM(f)
    with pytest.raises(OSError):
        REAL_MEM(tmp_path / "absent")


def test_disk_is_read_in_gib_from_the_bytes_of_disk_usage(tmp_path, monkeypatch):
    class Usage:
        free = 3 * 1024 ** 3
    monkeypatch.setattr("shutil.disk_usage", lambda path: Usage)
    assert REAL_DISK(tmp_path) == 3.0


