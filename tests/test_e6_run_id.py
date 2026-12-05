"""The run id: the runner clears every marker of an earlier run before the world is loaded and writes RUN_ID.json; its markers and the no-state marker carry the id."""

import hashlib
import json

import pytest

from evalkit import retrieval_utility as U
from evalkit.e6 import nostate as N
from evalkit.e6 import runner as R
from test_e6_nostate import fake_world, plan_entry, write_inputs
from test_e6_runner_markers import Scripted, rec

PILOT = ("DONE.json", "STOP.json", "NOSTATE_DONE.json", "RUN_ID.json")


def pilot_markers(out):
    out.mkdir(parents=True, exist_ok=True)
    for n in PILOT:
        (out / n).write_text(json.dumps({"run_id": "pilot"}))


def test_begin_run_removes_every_marker_of_the_pilot_and_writes_the_run_id(tmp_path):
    pilot_markers(tmp_path)
    import datetime
    t = datetime.datetime(2026, 11, 22, 10, 0, tzinfo=datetime.timezone.utc)
    run = R.begin_run(tmp_path, "ab" * 32, now=t, pid=4242)
    assert sorted(p.name for p in tmp_path.glob("*.json")) == ["RUN_ID.json"]
    assert json.loads((tmp_path / "RUN_ID.json").read_text()) == run
    assert run["plan_sha"] == "ab" * 32 and run["started"] == t.isoformat()
    assert run["run_id"] == hashlib.sha256(("ab" * 32 + t.isoformat() + "4242").encode()).hexdigest()
    other = R.begin_run(tmp_path, "ab" * 32, now=t, pid=4243)
    assert other["run_id"] != run["run_id"]


def test_main_clears_the_pilots_markers_before_the_world_load_and_before_the_first_record(tmp_path, monkeypatch):
    out = tmp_path / "out"
    pilot_markers(out)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([{"key": "a", "model": "m"}]))
    seen = {}
    monkeypatch.setattr(U, "setup", lambda: seen.setdefault("setup", sorted(p.name for p in out.glob("*.json"))))
    Scripted.log, Scripted.script, Scripted.count = [], [(["a"], True, None)], 0
    monkeypatch.setattr(R, "Runner", Scripted)
    with pytest.raises(SystemExit) as e:
        R.main(["--plan", str(plan), "--out", str(out), "--scripted", "--keep-answers", "--workers", "1", "--threads", "1", "--start", "1", "--max", "1"])
    assert e.value.code == 0
    assert seen["setup"] == ["RUN_ID.json"]                                                     # only the new run id exists while the worlds load
    assert [x for x in Scripted.log if x[0] == "record"][0][2] == []                            # and no marker when the first record is written
    run = json.loads((out / "RUN_ID.json").read_text())
    done = json.loads((out / "DONE.json").read_text())
    assert run["plan_sha"] == hashlib.sha256(plan.read_bytes()).hexdigest() and done["run_id"] == run["run_id"]
    assert not (out / "NOSTATE_DONE.json").exists()


def test_the_stop_marker_carries_the_run_id(tmp_path, monkeypatch):
    Scripted.log, Scripted.script, Scripted.count = [], [(["a"], True, {"cause": "memory"})], 0
    monkeypatch.setattr(R, "Runner", Scripted)
    R.run_with_second_pass([{"key": "a"}], {"out": str(tmp_path), "config": {"x": 1}, "config_sha": "c" * 64, "keep_answers": True}, None)
    assert json.loads((tmp_path / "STOP.json").read_text())["run_id"] == json.loads((tmp_path / "RUN_ID.json").read_text())["run_id"]


def test_write_marker_refuses_without_a_run_id(tmp_path):
    (tmp_path / "results.jsonl").write_text("")
    with pytest.raises(RuntimeError):
        R.write_marker(tmp_path, {"stop": None}, tmp_path / "results.jsonl")
    assert not (tmp_path / "DONE.json").exists()


@pytest.fixture(autouse=True)
def no_real_start(monkeypatch):
    monkeypatch.setattr(U, "setup", lambda: None)


def test_nostate_refuses_without_run_id_and_changes_nothing(tmp_path, monkeypatch, capsys):
    argv, out = write_inputs(tmp_path, ["q1|reader|m|0"], [plan_entry("q1")])
    (out.parent / "RUN_ID.json").unlink()
    (out.parent / N.MARKER).write_text('{"run_id": "pilot"}')
    assert N.main(argv) == 2
    text = capsys.readouterr().out
    assert "RUN_ID.json" in text and "refused" in text and not out.exists()
    assert json.loads((out.parent / N.MARKER).read_text()) == {"run_id": "pilot"}          # a refusal writes and deletes nothing


def test_nostate_stamps_its_marker_with_the_run_id_and_deletes_the_old_marker_first(tmp_path, monkeypatch):
    argv, out = write_inputs(tmp_path, ["q1|reader|m|0"], [plan_entry("q1")])
    fake_world(monkeypatch, tmp_path)
    (out.parent / N.MARKER).write_text('{"run_id": "pilot"}')
    seen = {}
    real = R.execute
    monkeypatch.setattr(R, "execute", lambda *a: seen.setdefault("marker", (out.parent / N.MARKER).exists()) is None or real(*a))
    assert N.main(argv) == 0 and seen["marker"] is False
    assert json.loads((out.parent / N.MARKER).read_text())["run_id"] == json.loads((out.parent / "RUN_ID.json").read_text())["run_id"] != "pilot"


def test_nostate_out_must_be_the_runners_folder(tmp_path, monkeypatch, capsys):
    argv, out = write_inputs(tmp_path, ["q1|reader|m|0"], [plan_entry("q1")])
    fake_world(monkeypatch, tmp_path)
    i = argv.index("--out")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for bad in (elsewhere / "nostate_results.jsonl", out.parent / "other.jsonl", out.parent / "results.jsonl"):
        assert N.main(argv[:i + 1] + [str(bad)] + argv[i + 2:]) == 2 and "refused" in capsys.readouterr().out
        assert not bad.exists() or bad.name == "results.jsonl"
    assert not list(elsewhere.iterdir())
    assert N.main(argv[:i + 1] + [str(out.parent)] + argv[i + 2:]) == 0 and out.exists()   # the folder itself is accepted
