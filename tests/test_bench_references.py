"""The in-memory search bench compares StateGate with references over every unit that holds a document the asker may read, times
every search after a warm-up as the median of 3 (evalkit.bench, part "search"), holds the numerical libraries to one thread and
runs only on an idle machine, recording the conditions of the run."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as N

import pytest

import evalkit.bench as B
from evalkit.bench import Scope, check_references, unit_scopes, unit_table
from evalkit.scaling import common

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "eval" / "evalkit" / "bench.py"


def test_the_references_hold_every_document_of_the_asker_s_units_and_are_counted_per_unit():
    world = N(documents={"a": N(unit="U1", timeline=N(version=2)), "b": N(unit="U2", timeline=N(version=1)),
                         "c": N(unit="U1", timeline=N(version=1))}, unit_of=lambda doc: doc.unit)
    passages = [N(doc="a", version=1), N(doc="a", version=2), N(doc="a", version=2), N(doc="b", version=1), N(doc="c", version=1),
                N(doc="z", version=1)]
    by_version = {}
    for i, p in enumerate(passages):
        by_version.setdefault((p.doc, p.version), []).append(i)
    corpus = N(passages=passages, by_version=by_version)
    current, every = unit_scopes(world, corpus, ["U1"])
    assert current == {"a": 2, "c": 1}                       # every document of the unit, at its current version; none outside the world
    assert sorted(every.items()) == [("a", 1), ("a", 2), ("c", 1)]
    assert unit_scopes(world, corpus, ["U1", "U2"])[0] == {"a": 2, "b": 1, "c": 1}  # every named unit, not only the first
    table = unit_table(world, corpus)
    assert table == {"U1": {"current": 3, "every": 4}, "U2": {"current": 1, "every": 1}}  # counted from the passages, one pass


def test_a_reference_that_leaves_out_a_visible_document_or_holds_other_passages_stops_the_run():
    world = N(documents={"a": N(unit="U1", timeline=N(version=1)), "b": N(unit="U2", timeline=N(version=1))}, unit_of=lambda doc: doc.unit)
    passages = [N(doc="a", version=1), N(doc="b", version=1)]
    corpus = N(passages=passages, by_version={("a", 1): [0], ("b", 1): [1]}, candidates=lambda scope: [i for k in scope.items() for i in {("a", 1): [0], ("b", 1): [1]}.get(k, [])])
    table = unit_table(world, corpus)
    good_current, good_every = unit_scopes(world, corpus, ["U1", "U2"])
    assert check_references({"a": 1, "b": 1}, good_current, good_every, corpus, table, ["U1", "U2"], "t") == {"current": 2, "every": 2}
    with pytest.raises(SystemExit):  # a visible document left out
        check_references({"a": 1, "b": 1}, {"a": 1}, Scope([("a", 1)]), corpus, table, ["U1"], "t")
    with pytest.raises(SystemExit):  # the reference holds a unit's passages the table does not give it
        check_references({"a": 1}, good_current, good_every, corpus, table, ["U1"], "t")


def test_every_search_of_the_bench_is_timed_after_a_warm_up_as_a_median():
    text = BENCH.read_text()
    part = text[text.index("def part_search"):text.index("def part_change")]
    assert "timed(lambda: call(scope))" in part and "rotated(" in part
    assert part.count("time.perf_counter()") == 2  # only the visible set's single cold call is timed by hand


def test_a_visible_version_left_out_of_the_every_version_reference_stops_the_run():
    # the asker may read version 1 of "a"; the document is in both references, but the every-version one holds only version 2
    world = N(documents={"a": N(unit="U1", timeline=N(version=2))}, unit_of=lambda doc: doc.unit)
    passages = [N(doc="a", version=1), N(doc="a", version=2)]
    by_version = {("a", 1): [0], ("a", 2): [1]}
    corpus = N(passages=passages, by_version=by_version, candidates=lambda scope: [i for k in scope.items() for i in by_version.get(k, [])])
    table = unit_table(world, corpus)
    current, every = unit_scopes(world, corpus, ["U1"])
    assert check_references({"a": 1}, current, every, corpus, table, ["U1"], "t") == {"current": 1, "every": 2}
    table_one = {"U1": {"current": 1, "every": 1}}  # counts that match the short reference, so only the version check can stop it
    with pytest.raises(SystemExit, match="every-version reference leaves out 1"):
        check_references({"a": 1}, current, Scope([("a", 2)]), corpus, table_one, ["U1"], "t")


def test_a_bench_whose_numpy_loaded_before_the_thread_settings_stops(monkeypatch):
    monkeypatch.setattr(B, "NUMPY_BEFORE_PIN", True)
    monkeypatch.setattr(B, "THREADS_BEFORE", {k: None for k in B.THREADS})
    with pytest.raises(SystemExit, match="numpy was loaded before"):
        B.threads_pinned()
    monkeypatch.setattr(B, "THREADS_BEFORE", dict(B.THREADS))  # started with them set: numpy saw them
    assert B.threads_pinned() == B.THREADS


def test_the_bench_waits_for_an_idle_machine_and_otherwise_stops():
    naps = []
    loads = iter([(3.0, 2, 1), (2.0, 2, 1), (0.5, 1, 1)])
    got = B.wait_until_idle(1.0, 600, False, load=lambda: next(loads), sleep=naps.append)
    assert got["ran_busy"] is False and got["waited_s"] == 30 and naps == [15, 15] and got["load_average_at_check"] == [0.5, 1, 1]
    with pytest.raises(SystemExit, match="not idle"):
        B.wait_until_idle(1.0, 30, False, load=lambda: (4.0, 4, 4), sleep=lambda s: None)
    assert B.wait_until_idle(1.0, 0, True, load=lambda: (4.0, 4, 4), sleep=lambda s: None)["ran_busy"] is True


def test_the_bench_run_file_records_the_threads_the_load_and_the_conditions(monkeypatch, tmp_path):
    monkeypatch.setattr(B, "NUMPY_BEFORE_PIN", False)
    monkeypatch.setattr(os, "getloadavg", lambda: (6.0, 5.0, 4.0))
    out = tmp_path / "bench.json"
    with pytest.raises(SystemExit, match="not idle"):  # main checks the load before any part runs
        B.main(["--only", "none", "--wait-load", "0", "--out", str(out)])
    assert not out.exists()
    assert B.main(["--only", "none", "--wait-load", "0", "--busy-ok", "yes", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["threads"] == B.THREADS and res["idle_check"]["ran_busy"] is True and res["idle_check"]["load_limit"] == B.LOAD_LIMIT
    for when in ("conditions_at_start", "conditions_at_end"):
        c = res[when]
        assert c["threads"] == {k: "1" for k in common.THREAD_SETTINGS} and c["load_average"] == [6.0, 5.0, 4.0]
        assert "disk_free_gb" in c and "cpu" in c


def test_every_scaling_run_file_records_the_conditions_at_the_start_and_at_its_last_write(monkeypatch, tmp_path):
    monkeypatch.setattr(os, "getloadavg", lambda: (0.25, 0.5, 0.75))
    m = common.machine()
    assert m["conditions_at_start"]["load_average"] == [0.25, 0.5, 0.75] and set(m["conditions_at_start"]["threads"]) == set(common.THREAD_SETTINGS)
    monkeypatch.setattr(os, "getloadavg", lambda: (2.0, 1.0, 0.5))
    common.write(tmp_path / "r.json", {"machine": m, "sizes": []})
    saved = json.loads((tmp_path / "r.json").read_text())["machine"]
    assert saved["conditions_at_last_write"]["load_average"] == [2.0, 1.0, 0.5] and "disk_free_gb" in saved["conditions_at_last_write"]


def test_the_bench_run_file_records_its_commit_and_data(tmp_path, monkeypatch):
    """bench.json holds the commit record and the data_sha of the shared functions, as every scaling run file does."""
    import inspect
    import json as _json
    from evalkit import bench
    monkeypatch.setattr(bench, "commit_record", lambda: {"commit": "c" * 40, "dirty": False, "tree_id": "t" * 64})
    monkeypatch.setattr(bench, "data_sha", lambda: "d" * 64)
    monkeypatch.setattr(bench, "threads_pinned", lambda: dict(bench.THREADS))  # the thread guard has its own tests; numpy may be loaded here
    out = tmp_path / "bench.json"
    assert bench.main(["--only", "none", "--busy-ok", "yes", "--wait-load", "0", "--out", str(out)]) == 0
    res = _json.loads(out.read_text())
    assert res["provenance"] == {"commit": "c" * 40, "dirty": False, "tree_id": "t" * 64} and res["data_sha"] == "d" * 64
    src = inspect.getsource(bench)
    assert "from evalkit.commit_record import commit_record" in src and "from evalkit.datasha import data_sha" in src


def test_the_bench_holds_the_numerical_libraries_to_one_thread_before_numpy_loads():
    env = {k: v for k, v in os.environ.items() if k not in B.THREADS}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT / "eval")])
    code = ("import os, evalkit.bench as b, json; print(json.dumps([b.NUMPY_BEFORE_PIN, {k: os.environ.get(k) for k in b.THREADS}, "
            "b.threads_pinned()]))")
    before, now, pinned = json.loads(subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True,
                                                    check=True).stdout.splitlines()[-1])
    assert before is False and now == pinned == {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
