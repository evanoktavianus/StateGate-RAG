"""The overhead bench on a chosen store (evalkit.bench --repo memory|postgres): the grid runs on that store, the run file records it, and each
side (check on, check off) counts the list requests that returned an empty list."""
import os

import pytest

import evalkit.bench as B

CARD1 = "card1_policy_analysis_simple"


def test_the_empty_lists_are_counted_over_the_list_requests_only():
    recs = [{"channel": "list", "got": []}, {"channel": "list", "got": [("d", 1)]}, {"channel": "tool_list", "got": []},
            {"channel": "get", "got": []}, {"channel": "keyword", "got": []}]
    assert B.empty_lists(recs) == {"list_requests": 3, "empty": 2}


def test_a_store_that_is_not_known_or_postgres_without_a_database_stops_the_bench(monkeypatch):
    monkeypatch.setattr(B, "NUMPY_BEFORE_PIN", False)
    with pytest.raises(SystemExit, match="memory or postgres"):
        B.main(["--repo", "sqlite"])
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(SystemExit, match="needs DATABASE_URL"):
        B.main(["--repo", "postgres"])


def _overhead(monkeypatch, repo):
    stores = []
    real, real_paired = B.Run, B.PairedRun

    def run(*a, **k):
        r = real(*a, **k)
        stores.append(r.repo_kind)
        return r

    def paired(*a, **k):
        r = real_paired(*a, **k)
        stores.append(r.repo_kind)
        return r

    monkeypatch.setattr(B, "WORKFLOWS", [CARD1])
    monkeypatch.setattr(B, "Run", run)
    monkeypatch.setattr(B, "PairedRun", paired)
    return B.part_overhead(1, repo), set(stores)


def test_the_overhead_in_memory_counts_the_empty_lists_on_each_side(monkeypatch):
    res, stores = _overhead(monkeypatch, "memory")
    assert stores == {"memory"}
    on, off = res["empty_lists"]["with_check"], res["empty_lists"]["check_off"]
    assert on["list_requests"] == off["list_requests"] > 0
    assert on["empty"] > 0 and off["empty"] == 0  # a refused person gets an empty list; with the check off everyone gets every document


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="DATABASE_URL is not set")
def test_the_overhead_on_postgres_runs_every_pass_on_postgres_with_the_same_empty_lists_as_in_memory(monkeypatch):
    pytest.importorskip("psycopg")
    memory, _ = _overhead(monkeypatch, "memory")
    pg, stores = _overhead(monkeypatch, "postgres")
    assert stores == {"postgres"}
    assert pg["empty_lists"] == memory["empty_lists"] and pg["read_requests"] == memory["read_requests"]


def _req(i, channel, got, ms):
    return {"workflow": "w", "path": 1, "index": i, "class": "c", "person": "p", "channel": channel, "target": "d", "got": got, "ms": ms}


def test_the_cost_of_the_check_is_the_decision_step_and_on_minus_off_over_same_answers_only():
    on = [_req(0, "get", [("d", 1)], 0), _req(1, "get", [], 0), _req(2, "keyword", [], 0), _req(3, "keyword", [], 0)]
    off = [_req(0, "get", [("d", 1)], 0), _req(1, "get", [("d", 1)], 0), _req(2, "keyword", [("d", 1)], 0), _req(3, "keyword", [], 0)]
    t_on, t_off, decision = [150.0, 100.0, 120.0, 90.0], [100.0, 600.0, 900.0, 80.0], [40.0, 30.0, 20.0, 10.0]
    got = B.paired_overhead(on, off, t_on, t_off, decision)
    assert got["get"]["same_answer_requests"] == 1 and got["get"]["extra_over_same_answers_us"]["median"] == 50.0  # request 1 differs: its -500 is left out
    assert got["keyword"]["extra_over_same_answers_us"]["median"] == 10.0 and got["keyword"]["share_answers_differ"] == 0.5
    assert got["all"]["requests"] == 4 and got["all"]["same_answer_requests"] == 2 and got["all"]["share_answers_differ"] == 0.5
    assert got["all"]["share_empty"] == {"with_check": 0.75, "check_off": 0.25}
    assert got["get"]["decision_step_us"]["median"] == 35.0 and got["all"]["decision_step_us"]["n"] == 4


def test_two_sides_that_did_not_ask_the_same_requests_are_not_paired():
    on, off = [_req(0, "get", [], 0)], [_req(1, "get", [], 0)]
    with pytest.raises(SystemExit, match="not ask the same requests"):
        B.paired_overhead(on, off, [1.0], [1.0], [1.0])


def test_the_overhead_gives_both_costs_per_channel_and_the_decision_step_is_timed_inside_the_engine(monkeypatch):
    res, _ = _overhead(monkeypatch, "memory")
    by = res["by_channel"]
    assert {"all", "list", "get", "get_version", "keyword", "semantic", "hybrid"} <= set(by)
    assert by["all"]["requests"] == res["read_requests"] and 0 < by["all"]["same_answer_requests"] < by["all"]["requests"]
    assert by["all"]["decision_step_us"]["median"] > 0 and by["list"]["share_empty"]["check_off"] == 0


def _visible_paths(call) -> dict:
    """During `call`: the calls of `World.visible`, and the calls of the method `World.readable_version` made from inside `visible` (the path
    `visible` takes when the decision it recorded has been replaced: document by document through the method), watched from outside."""
    import sys
    counts = {"visible": 0, "method_from_visible": 0}

    def watch(frame, event, arg):
        if event != "call" or not frame.f_code.co_filename.endswith("stores/world.py"):
            return
        if frame.f_code.co_name == "visible":
            counts["visible"] += 1
        elif frame.f_code.co_name == "readable_version":
            f, up = frame.f_back, 0
            while f is not None and up < 3:
                if f.f_code.co_name == "visible" and f.f_code.co_filename.endswith("stores/world.py"):
                    counts["method_from_visible"] += 1
                    break
                f, up = f.f_back, up + 1

    sys.setprofile(watch)
    try:
        call()
    finally:
        sys.setprofile(None)
    return counts


def test_the_timed_pass_takes_the_same_decision_path_as_an_untimed_pass(monkeypatch):
    """The decision step is timed on the path a request takes. Replacing `World.readable_version` without telling `World.visible` makes it ask document
    by document through the method: then the step is the cost of another path."""
    monkeypatch.setattr(B, "WORKFLOWS", [CARD1])
    untimed = _visible_paths(lambda: B.one_mode_pass(True, "memory"))
    timed = _visible_paths(lambda: B.decision_pass("memory"))
    assert untimed["visible"] > 0 and timed["visible"] == untimed["visible"]
    assert untimed["method_from_visible"] == timed["method_from_visible"] == 0


def test_the_timed_pass_gives_the_same_answers_and_leaves_the_engine_as_it_was(monkeypatch):
    import docflow.stores.world as world_mod
    from docflow.stores.world import World
    monkeypatch.setattr(B, "WORKFLOWS", [CARD1])
    method, recorded = World.readable_version, world_mod._READABLE_VERSION
    plain = [r for r in B.one_mode_pass(True, "memory") if r["channel"] in B.READ]
    timed = B.decision_pass("memory")
    assert [(r["channel"], r["got"]) for r in timed] == [(r["channel"], r["got"]) for r in plain]
    assert all("decision_us" in r for r in timed)
    assert World.readable_version is method and world_mod._READABLE_VERSION is recorded


def test_the_decision_time_of_a_request_leaves_out_the_checks_the_grid_makes_after_it(monkeypatch):
    """After a request's record the grid asks the service again (what a refusal looks like, `gsig` in `Run._reads`) before the next record. Those calls are not
    the next request. A decision that sleeps only while such a check runs shows whether the next request's decision time takes it in."""
    import sys
    import time as _time
    from docflow.stores.world import World
    monkeypatch.setattr(B, "WORKFLOWS", [CARD1])
    real = World.readable_version

    def slow(self, *a, **k):
        f = sys._getframe(1)
        while f is not None:
            if f.f_code.co_name == "gsig":
                _time.sleep(0.02)
                break
            f = f.f_back
        return real(self, *a, **k)

    monkeypatch.setattr(World, "readable_version", slow)
    recs = B.decision_pass("memory")
    assert recs and max(r["decision_us"] for r in recs) < 20000


def test_both_sides_of_the_overhead_are_read_from_one_world_and_one_repository(monkeypatch):
    """Two runs that each write their own PostgreSQL namespace do not read equal tables (the same statements took about 50 microseconds longer on one side; the gap was
    2 microseconds when both sides read one namespace). The overhead is measured with both sides in one run: no run with the check switched off of its own is made."""
    monkeypatch.setattr(B, "WORKFLOWS", [CARD1])
    made = []
    real = B.Run.__init__

    def init(self, workflow, *a, **k):
        made.append((type(self).__name__, k.get("baseline", False)))
        real(self, workflow, *a, **k)

    monkeypatch.setattr(B.Run, "__init__", init)
    B.paired_pass(True, "memory")
    assert made == [("PairedRun", False)]  # one run for both sides; a baseline run of its own (the old design) would be a second one
    made.clear()
    B.part_overhead(1, "memory")
    assert all(kind == "PairedRun" or kind == "Run" and not baseline for kind, baseline in made), made  # decision_pass uses a plain run with the check on


def test_the_two_sides_of_a_paired_pass_ask_the_same_requests_and_the_check_off_side_serves_everything():
    """Records are tagged by side; the sides pair request by request; the check-off side answers as the harness baseline does (the newest version to everyone)."""
    import evalkit.bench as bm
    old_w = bm.WORKFLOWS
    try:
        bm.WORKFLOWS = [CARD1]
        on, off = bm.paired_pass(True, "memory")
        on2, off2 = bm.paired_pass(False, "memory")  # the other side first: the same records
    finally:
        bm.WORKFLOWS = old_w
    key = lambda r: (r["workflow"], r["path"], r["index"], r["class"], r["person"], r["channel"], r["target"])
    assert [key(r) for r in on] == [key(r) for r in off] == [key(r) for r in on2] == [key(r) for r in off2]
    assert [r["got"] for r in on] == [r["got"] for r in on2] and [r["got"] for r in off] == [r["got"] for r in off2]
    lists = lambda recs: [r for r in recs if r["channel"] == "list"]
    assert any(not r["got"] for r in lists(on)) and all(r["got"] for r in lists(off))  # a refused person gets an empty list with the check, a full one without


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="DATABASE_URL is not set")
def test_a_paired_pass_on_postgres_writes_one_namespace_per_path_for_both_sides(monkeypatch):
    pytest.importorskip("psycopg")
    from docflow.stores import postgres_repository as pr
    monkeypatch.setattr(B, "WORKFLOWS", [CARD1])
    names = []
    real = pr.PostgresRepository.__init__

    def init(self, dsn, root, namespace="docflow", *a, **k):
        names.append(namespace)
        real(self, dsn, root, namespace, *a, **k)

    monkeypatch.setattr(pr.PostgresRepository, "__init__", init)
    B.one_mode_pass(True, "postgres")
    single = len(names)
    names.clear()
    B.paired_pass(True, "postgres")
    assert len(names) == single  # the old design wrote twice as many (one per side)
