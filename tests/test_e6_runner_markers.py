"""DONE.json and STOP.json: markers of an earlier run are removed at the start; the marker of this run appears only after the last pass."""

import json

from evalkit.e6 import runcheck, runner

CFG = "c" * 64


def rec(key, ok=True):
    return {"key": key, "qid": "q", "condition": "filtering", "role": "reader", "model": "m", "repeat": 0, "user": "u", "stop_reason": "answered" if ok else "model_error", "answer_now": False,
            "steps": [{"step": 1, "usage": {"prompt_tokens": 1}, "error": None}], "calls": 1, "cost": 0.001, "prompt_tokens": 1, "completion_tokens": 1, "seconds": 1, "config_sha": CFG,
            "providers": ["Relace"] if ok else [], "answer": "ya" if ok else None}


class Scripted:
    """Stands in for Runner: `script` is a list of (keys to write, ok, stop) per pass; `log` gets what is on disk when each record is written and when each pass ends."""

    log: list = []
    script: list = []
    count = 0

    def __init__(self, plan, out, cfg, source):
        Scripted.count += 1
        self.out, self.n = out, Scripted.count - 1
        self.results_path = out / "results.jsonl"
        self.todo = Scripted.script[self.n][0]

    def markers(self):
        return sorted(p.name for p in self.out.glob("*.json") if p.name in ("DONE.json", "STOP.json"))

    def run(self):
        keys, ok, stop = Scripted.script[self.n]
        with open(self.results_path, "a") as f:
            for k in keys:
                Scripted.log.append(("record", self.n, self.markers()))
                runcheck.append_record(f, rec(k, ok))
        Scripted.log.append(("pass_end", self.n, self.markers()))
        return {"finished": len(keys), "total": 3, "spent": 0.0, "seconds": 1, "target_history": [], "stop": stop}


def start(monkeypatch, tmp_path, script):
    Scripted.log, Scripted.script, Scripted.count = [], script, 0
    monkeypatch.setattr(runner, "Runner", Scripted)
    (tmp_path / "DONE.json").write_text('{"old": true}')
    (tmp_path / "STOP.json").write_text('{"old": true}')
    return [{"key": k} for k in "abc"], {"out": str(tmp_path), "config": {"x": 1}, "config_sha": CFG, "keep_answers": True}


def test_markers_of_an_earlier_run_are_gone_before_the_first_record_and_done_comes_after_the_second_pass(monkeypatch, tmp_path):
    plan, cfg = start(monkeypatch, tmp_path, [(["a", "b", "c"], False, None), (["a", "b"], True, None)])   # the first pass leaves model_errors, the second finishes two
    out = runner.run_with_second_pass(plan, cfg, None)
    assert [e for e in Scripted.log if e[0] == "record"][0][2] == []                                          # the old markers were removed before the first record
    assert all(e[2] == [] for e in Scripted.log)                                                              # no marker while any pass is running or at the end of the first pass
    assert sorted(p.name for p in tmp_path.glob("*.json")) == ["DONE.json", "RUN_ID.json"]
    assert json.loads((tmp_path / "DONE.json").read_text())["second_pass"]["runs"] == 2 and out["stop"] is None


def test_a_stop_in_the_first_pass_writes_its_marker_only_at_the_end(monkeypatch, tmp_path):
    plan, cfg = start(monkeypatch, tmp_path, [(["a"], True, {"cause": "memory"})])
    runner.run_with_second_pass(plan, cfg, None)
    assert all(e[2] == [] for e in Scripted.log) and Scripted.count == 1
    assert sorted(p.name for p in tmp_path.glob("*.json")) == ["RUN_ID.json", "STOP.json"] and json.loads((tmp_path / "STOP.json").read_text())["stop"] == {"cause": "memory"}


def test_a_stop_in_the_second_pass_is_the_final_marker(monkeypatch, tmp_path):
    plan, cfg = start(monkeypatch, tmp_path, [(["a", "b", "c"], False, None), (["a"], True, {"cause": "memory"})])
    runner.run_with_second_pass(plan, cfg, None)
    assert [e[2] for e in Scripted.log if e[0] == "pass_end"] == [[], []]
    assert sorted(p.name for p in tmp_path.glob("*.json")) == ["RUN_ID.json", "STOP.json"]


def test_a_worker_leaves_when_its_parent_is_gone():
    from evalkit.e6 import runner
    left = []
    runner.exit_when_orphaned(100, getppid=lambda: 100, leave=left.append, sleep=lambda s: None, rounds=3)
    assert left == []                                                                   # the parent is there: the worker stays
    pids = iter([100, 100, 1])                                                          # the parent dies (the worker is adopted by init)
    runner.exit_when_orphaned(100, getppid=lambda: next(pids), leave=left.append, sleep=lambda s: None, rounds=5)
    assert left == [1]


EXIT_WAIT_SECONDS = 60          # the bound on how long a worker may take to notice that its parent is gone; load slows it, a worker that never exits still fails


def _is_gone(pid):
    import os
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] == "Z"              # a dead worker that nobody has reaped yet
    except OSError:
        return False


def _worker_survives_its_parent(tmp_path, wait, watches=True):
    """True when the worker is still running `wait` seconds after its parent was killed."""
    import os, signal, subprocess, sys, time
    script = tmp_path / "p.py"
    watch = "runner.exit_when_orphaned(os.getppid(), interval=0.1)" if watches else "pass"
    script.write_text("import os, sys, time, multiprocessing as mp\nfrom evalkit.e6 import runner\n"
                      f"def child(path):\n    open(path, 'w').write(str(os.getpid()))\n    {watch}\n    time.sleep(120)\n"
                      "if __name__ == '__main__':\n    p = mp.get_context('fork').Process(target=child, args=(sys.argv[1],))\n    p.start()\n    time.sleep(120)\n")
    pidfile = tmp_path / "child.pid"
    parent = subprocess.Popen([sys.executable, str(script), str(pidfile)], env={**os.environ})
    deadline = time.monotonic() + 60
    while not (pidfile.exists() and pidfile.read_text()) and time.monotonic() < deadline:
        time.sleep(0.05)
    child = int(pidfile.read_text())
    os.kill(parent.pid, signal.SIGKILL)
    parent.wait()
    deadline = time.monotonic() + wait
    try:
        while time.monotonic() < deadline:
            if _is_gone(child):
                return False
            time.sleep(0.05)
        return not _is_gone(child)
    finally:
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_a_real_worker_process_exits_after_its_parent_is_killed(tmp_path):
    assert not _worker_survives_its_parent(tmp_path, EXIT_WAIT_SECONDS), "the worker was still alive after its parent was killed"


def test_a_worker_that_does_not_watch_its_parent_fails_the_check_after_the_bound(tmp_path):
    assert _worker_survives_its_parent(tmp_path, 2, watches=False)
