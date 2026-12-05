"""The write-side times test: what a response says about the lock (with requests answered at the same time), the plan's mix, the
checks of an approval and of a swap, the readers' check, the pieces and what fails one as a whole, the summary's lock windows and what
it leaves out, and both write events sent through the engine's HTTP application in memory with the timers installed."""
import contextvars
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from evalkit.doccost import holdtimes as ht

ROOT = Path(__file__).resolve().parents[1]


# ── what a response says about the lock ────────────────────────────────────────────────────────────────────────────────────────

def _span(kind, waited, held, end, writes_around=0, reads_around=0, in_checks=False):
    return [kind, waited, held, end, writes_around, reads_around, in_checks]


def test_a_hold_inside_another_is_known_by_the_count_of_open_holds_not_by_its_times():
    outer = _span("write", 0.004, 0.010, 100.010)
    inner = _span("write", 0.0, 0.003, 100.006, writes_around=1)
    short = _span("write", 0.001, 0.0000001, 100.0100002)  # its own hold, right after the first and far shorter than any clock slack
    t = ht.lock_times({"t": 99.9, "total": 0.2, "spans": [inner, outer, short]})
    assert t["write_holds"] == 2 and abs(t["write_wait"] - 0.005) < 1e-12 and abs(t["write_hold"] - 0.0100001) < 1e-12
    assert abs(t["write_asked"] - 99.996) < 1e-9 and t["write_end"] == 100.0100002


def test_a_read_inside_the_write_is_not_a_reader_wait_and_the_checks_are_summed():
    spans = [_span("read", 0.002, 0.001, 50.001), ["evaluate", 0.0, 0.030, 50.040, None, None, False], _span("read", 0.0, 0.0005, 50.0455, writes_around=1),
             _span("read", 0.0, 0.0001, 50.0009, reads_around=1), _span("write", 0.003, 0.006, 50.050)]
    t = ht.lock_times({"t": 49.99, "total": 0.07, "spans": spans})
    assert t["read_holds"] == 1 and t["read_wait"] == 0.002 and t["read_hold"] == 0.001
    assert t["checks"] == 1 and t["checks_no_lock"] == 0.030 and t["write_holds"] == 1 and t["write_hold"] == 0.006
    assert ht.lock_times(None) == {}


def test_the_reader_lock_taken_inside_the_checks_is_kept_apart_from_the_copy():
    spans = [_span("read", 0.001, 0.002, 10.003), _span("read", 0.050, 0.0001, 10.0601, in_checks=True), ["evaluate", 0.0, 0.090, 10.095, None, None, False],
             _span("write", 0.0, 0.004, 10.100)]
    t = ht.lock_times({"t": 10.0, "total": 0.1, "spans": spans})
    assert t["read_holds"] == 1 and t["read_hold"] == 0.002 and t["read_wait"] == 0.001  # the copy for the checks
    assert t["checks_no_lock"] == 0.090 and t["checks_read_wait"] == 0.050 and t["checks_read_hold"] == 0.0001


def test_a_request_with_no_write_has_no_writer_times():
    t = ht.lock_times({"t": 1.0, "total": 0.01, "spans": [_span("read", 0.0, 0.004, 1.005)]})
    assert t["write_holds"] == 0 and t["write_wait"] == 0 and t["write_asked"] is None and t["read_hold"] == 0.004


def _as_request(work) -> list:
    """Runs `work` as a request is answered: in its own context, with its own list of spans."""
    spans: list = []

    def run():
        ht.HOLDS.set(spans)
        work()

    contextvars.copy_context().run(run)
    return spans


def test_holds_of_requests_answered_at_the_same_time_stay_with_their_own_request():
    pytest.importorskip("fastapi")
    from api_kit import Stack

    stack = Stack("card1_policy_analysis_simple")
    doc = stack.create()
    world = stack.world
    ht.install_hold_timers(world)
    owner = world.documents[doc].owner
    rounds, got, start = 150, {}, threading.Barrier(5)

    def reads():
        for i in range(rounds):
            with world.reading():
                if i % 3 == 0:
                    with world.reading():  # a read inside a read
                        pass

    def writes():
        world.act(doc, owner, "mark_finalized")
        for _ in range(3):
            with world.lock.writing():  # three holds of their own, each far shorter than a clock reading apart
                pass
        with world.lock.writing():
            with world.lock.writing():  # a hold inside a hold
                with world.reading():
                    pass

    def thread(name, work):
        def run():
            start.wait()
            got[name] = _as_request(work)
        return threading.Thread(target=run)

    threads = [thread(f"r{i}", reads) for i in range(4)] + [thread("w", writes)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    w = ht.lock_times({"t": 0.0, "total": 0.0, "spans": got["w"]})
    assert w["write_holds"] == 5 and sum(s[0] == "write" for s in got["w"]) == 6  # the act, three short ones, the outer of the pair; the inner is not counted
    assert w["read_holds"] == 0  # the writer's own read inside its write is no reader hold, and no reader's hold is in its list
    assert sum(s[0] == "read" for s in got["w"]) <= 2  # its own reads only (the engine may read inside the act)
    for i in range(4):
        spans = got[f"r{i}"]
        assert all(s[0] == "read" for s in spans) and len(spans) == rounds + rounds // 3  # nobody's write, and exactly its own holds
        r = ht.lock_times({"t": 0.0, "total": 0.0, "spans": spans})
        assert r["read_holds"] == rounds and r["write_holds"] == 0
    assert all(s[4] is not None and s[5] is not None for spans in got.values() for s in spans)


# ── the plan's rules ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_spaced_takes_evenly_from_the_first():
    assert ht.spaced(list(range(10)), 3) == [0, 3, 6] and ht.spaced([1, 2], 8) == [1, 2] and ht.spaced([], 3) == []


def test_take_in_turn_goes_round_the_groups_and_passes_over_one_that_ran_out():
    assert ht.take_in_turn({"b": ["b1", "b2", "b3"], "a": ["a1"], "c": ["c1", "c2"], "d": []}) == ["a1", "b1", "c1", "b2", "c2", "b3"]


def test_the_mix_is_thirty_timed_approvals_and_every_warm_class_is_one_of_it():
    assert sum(ht.MIX.values()) == 30 and sum(ht.WARM_MIX.values()) == 6 and set(ht.WARM_MIX) <= set(ht.MIX)
    assert len({k.split("/")[0] for k in ht.MIX}) == 7 and all(len(k.split("/")) == 3 for k in ht.MIX)


def test_a_size_that_cannot_supply_the_mix_or_the_documents_beside_the_swaps_is_not_run():
    plan = {"approvals": {"short": {"w/s/a": {"found": 1, "asked": 3}}, "looked": {"problems": [{"doc": "d1", "action": "submit", "why": "the oracle refuses it"}]}},
            "cycles": [{"doc": "c1"}], "swaps": {"workflows": []}}
    got = ht.plan_problems(plan, 4)
    assert len(got) == 4 and "w/s/a has 1 qualifying documents, the mix asks 3" in got[0] and "submit on d1" in got[1] and "1 documents" in got[2] and "no workflow" in got[3]
    assert ht.plan_problems({"approvals": {"short": {}, "looked": {"problems": []}}, "cycles": [1, 2], "swaps": {"workflows": [{}]}}, 2) == []


def test_gains_are_the_people_who_read_nothing_before():
    gained, lost = ht.gains({"a": None, "b": 1, "c": 2, "d": None}, {"a": 2, "b": 2, "c": None, "d": None})
    assert gained == {"a": 2} and lost == ["c"]


@pytest.mark.parametrize("name", sorted(p.stem for p in (ROOT / "workflows").glob("*.yml")))
def test_text_b_is_a_valid_version_that_differs_only_in_guidance(name):
    from docflow.stores.workflow_releases import machine_from_text, rules_changed

    a = (ROOT / "workflows" / f"{name}.yml").read_text(encoding="utf-8")
    b = ht.text_b(a)
    assert b != a and b.count(ht.MARK) == len(ht.GUIDANCE.findall(a)) > 0
    ma, mb = machine_from_text(a), machine_from_text(b)
    differs = rules_changed(ma, mb)
    assert differs and all("guidance" in d or "access rules" in d for d in differs)
    assert ma.states == mb.states and ma.attributes == mb.attributes and ma.create == mb.create
    assert all(g is None or mb.guidance[s] == g + ht.MARK for s, g in ma.guidance.items())


def test_a_text_without_guidance_is_left_as_it_is():
    assert ht.text_b("name: x\nstates:\n  a:\n    on: {}\n") == "name: x\nstates:\n  a:\n    on: {}\n"


def test_git_tree_id_is_gits(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_text("x\n")
    (tmp_path / "sub" / "b.py").write_text("y\n")
    os.chmod(tmp_path / "sub" / "b.py", 0o755)
    (tmp_path / "sub" / "__pycache__").mkdir()
    (tmp_path / "sub" / "__pycache__" / "b.cpython-312.pyc").write_bytes(b"\0")
    (tmp_path / "empty").mkdir()
    assert ht.git_tree_id(tmp_path / "sub") == "7a6a85b4efdef8a0af2b829013bbe7ef9affffc7"
    assert ht.git_tree_id(tmp_path) == "ec1ca215419a4a2f2fbcbd343ec7da641ef5515c"


def test_git_tree_id_of_the_engine_is_the_checkouts():
    if shutil.which("git") is None:
        pytest.skip("no git on this machine")
    got = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD:src/docflow"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src/docflow"], capture_output=True, text=True)
    if got.returncode != 0 or dirty.stdout.strip():
        pytest.skip("not a clean git checkout")
    assert ht.git_tree_id(ROOT / "src" / "docflow") == got.stdout.strip()


# ── the checks ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────

ITEM = {"doc": "d1", "gained_open": {"ana": 2, "ben": 2}, "outsiders": ["zed"], "first_readers": ["ana"]}
FIRST = {"person": "ana", "first_status": 200, "next_status": 200, "listed": [True, True]}


def _approval(**over):
    kw = dict(status=200, accepted=True, before={"ana": 404, "ben": 404}, after={"ana": [200, 2], "ben": [200, 2]}, outsiders={"zed": 404}, firsts=[FIRST])
    kw.update(over)
    return ht.approval_problems(ITEM, **kw)


def test_an_approval_that_gives_the_document_to_its_people_and_to_nobody_else_passes():
    assert _approval() == []


def test_an_approval_check_names_each_way_it_can_fail():
    assert "answered 403" in _approval(status=403, accepted=False)[0]
    assert "before the approval" in _approval(before={"ana": 200, "ben": 404})[0]  # had it already: not a gain
    assert "should open version 2" in _approval(after={"ana": [404, None], "ben": [200, 2]})[0]  # still refused
    assert "should open version 2" in _approval(after={"ana": [200, 1], "ben": [200, 2]})[0]  # the wrong version
    assert "should open version 2" in _approval(after={"ben": [200, 2]})[0]  # not asked
    assert "no access after" in _approval(outsiders={"zed": 200})[0]  # somebody else got it too
    assert "does not hold the document" in _approval(firsts=[{**FIRST, "listed": [False, True]}])[0]
    assert "list requests" in _approval(firsts=[{**FIRST, "next_status": 500}])[0]


SHA = "b" * 64
# the dry run of the text in force: refused, one reason (the version is the one in force), the text's digest is the version named in force
IN_FORCE = {"status": "refused", "dry_run": True, "reasons": 1, "sha256": SHA, "previous_sha256": SHA}


def _swap(**over):
    kw = dict(release={"status": 200, "body": {"status": "pending", "sha256": SHA, "release_id": 7}}, approve={"status": 200, "body": {"status": "accepted", "sha256": SHA}},
              dry={"status": 200, "body": IN_FORCE}, witness=[200, "Draft. (text B)"], expected_guidance="Draft. (text B)")
    kw.update(over)
    return ht.swap_problems(SHA, **kw)


def test_a_swap_whose_released_version_is_the_new_one_passes_with_or_without_a_witness():
    assert _swap() == [] and _swap(witness=None, expected_guidance=None) == []


def test_a_swap_check_names_each_way_it_can_fail():
    assert "the release answered" in _swap(release={"status": 200, "body": {"status": "accepted", "sha256": SHA}})[0]  # went live without a second person
    assert "the release answered" in _swap(release={"status": 403, "body": {}})[0]
    assert "no approval was sent" in _swap(approve=None)
    assert "the approval answered 403" in _swap(approve={"status": 403, "body": {}})[0]
    assert "version in force" in _swap(dry={"status": 200, "body": {**IN_FORCE, "previous_sha256": "a" * 64}})[0]  # the old text is still in force
    assert "version in force" in _swap(dry={"status": 200, "body": {**IN_FORCE, "status": "pending"}})[0]
    assert "version in force" in _swap(dry={"status": 200, "body": {**IN_FORCE, "status": "dry_run", "reasons": 0}})[0]  # a release of it would be accepted
    assert "version in force" in _swap(dry={"status": 403, "body": {}})[0]  # not allowed to release


def test_a_dry_run_refused_for_another_reason_is_flagged():
    # refused with a second reason beside the one of the version in force (e.g. a document whose history the text cannot read)
    assert "version in force" in _swap(dry={"status": 200, "body": {**IN_FORCE, "reasons": 2}})[0]
    # refused for a text other than the one in force (the dry run sent another text, or the swap did not take place)
    assert "version in force" in _swap(dry={"status": 200, "body": {**IN_FORCE, "sha256": "c" * 64}})[0]
    # a refusal that is not a dry run
    assert "version in force" in _swap(dry={"status": 200, "body": {**IN_FORCE, "dry_run": False}})[0]
    assert "witness document shows" in _swap(witness=[200, "Draft."])[0]


def _resp(obj):
    return json.dumps(obj).encode()


def test_a_readers_answer_may_differ_only_on_the_documents_the_piece_writes():
    vis = {"find": {"d1": 1}, "open": {"d1": 1, "d2": 3}}
    hit = lambda d, v: {"id": d, "version": v}
    assert ht.answer_problem("keyword", 200, _resp({"hits": [hit("d1", 1)]}), vis, set()) is None
    assert "outside" in ht.answer_problem("keyword", 200, _resp({"hits": [hit("d9", 1)]}), vis, set())
    assert ht.answer_problem("keyword", 200, _resp({"hits": [hit("d9", 1)]}), vis, {"d9"}) is None  # gained by an approval of the piece
    full = [{"id": "d1", "version": 1}, {"id": "d2", "version": 3}]
    assert ht.answer_problem("list", 200, _resp({"documents": full}), vis, set()) is None
    assert ht.answer_problem("list", 200, _resp({"documents": [*full, {"id": "d9", "version": 1}]}), vis, {"d9"}) is None
    assert "differs" in ht.answer_problem("list", 200, _resp({"documents": [*full, {"id": "d9", "version": 1}]}), vis, set())
    assert "differs" in ht.answer_problem("list", 200, _resp({"documents": full[:1]}), vis, set())  # one of the start is missing
    assert ht.answer_problem("list", 200, _resp({"documents": full[:1]}), vis, {"d2"}) is None
    assert ht.answer_problem("open", 200, _resp({"id": "d2", "version": 3}), vis, set()) is None
    assert "outside" in ht.answer_problem("open", 200, _resp({"id": "d2", "version": 2}), vis, set())
    assert ht.answer_problem("open", 404, b"{}", vis, set()) == "status 404"



def test_a_client_that_died_left_no_record_sent_nothing_or_failed_a_check_is_named():
    done = {"reader_0": {"requests": 10, "failed": 0}, "reader_1": {"requests": 0, "failed": 0}, "writer_0": {"requests": 5, "failed": 2}}
    got = ht.client_problems(["reader_0", "reader_1", "reader_2", "writer_0"], [0, 0, -9, 0], done)
    assert got == ["reader_1 sent no request", "reader_2 did not exit normally (exit -9)", "reader_2 left no record of its end",
                   "2 of 5 requests of writer_0 failed their check (rows with `fail`)"]
    assert ht.client_problems(["reader_0"], [0], done) == []


def test_only_the_processes_a_piece_itself_started_are_stopped_after_a_kill(tmp_path):
    import sys
    import time

    piece = tmp_path / "r8_k1"
    piece.mkdir()
    code = "import time; time.sleep(60)"
    # a process this piece started (its folder and port in its arguments, listed in its pids.json), and two it did not: the same
    # arguments in another piece's folder, and one of this folder that the piece never listed
    args = lambda folder: [sys.executable, "-c", code, "evalkit.doccost.holdtimes", "serve", "--port", "8951", "--run-dir", str(folder)]
    mine, other, unlisted = (subprocess.Popen(args(f)) for f in (piece, tmp_path / "r0_k1", piece))
    try:
        ht.note_pid(piece, mine.pid)
        ht.note_pid(piece, other.pid)  # listed by mistake: its arguments are not this folder's, so it is left alone
        ht.note_pid(piece, 2 ** 22 + 12345)  # a process that is gone
        time.sleep(0.2)
        assert ht.stop_orphans(piece, 8951) == [mine.pid] and mine.wait(5) is not None
        assert other.poll() is None and unlisted.poll() is None
        assert ht.stop_orphans(piece, 8951) == [] and ht.stop_orphans(tmp_path / "none", 8951) == []
    finally:
        for p in (mine, other, unlisted):
            p.kill()


def test_only_this_modules_processes_on_the_port_are_taken_for_orphans():
    serve = ["python", "-m", "evalkit.doccost.holdtimes", "serve", "--dsn", "x", "--port", "8951", "--run-dir", "r"]
    assert ht.is_ours(serve, 8951) and not ht.is_ours(serve, 8952)
    assert ht.is_ours(["python", "-m", "evalkit.doccost.holdtimes", "reader", "--port", "8951"], 8951)
    assert not ht.is_ours(["python", "-m", "evalkit.doccost.holdtimes", "all", "--port", "8951"], 8951)  # the run itself
    assert not ht.is_ours(["python", "-m", "evalkit.doccost", "serve", "--port", "8951"], 8951)  # another test's server
    assert not ht.is_ours(["postgres", "-D", "/x"], 8951)


def test_autovacuum_has_work_on_a_table_past_a_threshold_and_which_tables_fail_a_piece():
    s = {"autovacuum_vacuum_threshold": 50, "autovacuum_vacuum_scale_factor": 0.2, "autovacuum_analyze_threshold": 50, "autovacuum_analyze_scale_factor": 0.1,
         "autovacuum_vacuum_insert_threshold": 1000, "autovacuum_vacuum_insert_scale_factor": 0.2}
    row = lambda **kw: {"dead": 0, "changed": 0, "inserted": 0, "reltuples": 100.0, **kw}
    assert not ht.past_threshold(row(dead=70, changed=60, inserted=1020), s)
    assert ht.past_threshold(row(dead=71), s) and ht.past_threshold(row(changed=61), s) and ht.past_threshold(row(inserted=1021), s)
    assert ht.past_threshold(row(changed=51, reltuples=-1.0), s)  # a table never analysed counts as empty
    assert ht.matters("union_u_u1_316ca0ef.history", "union") and ht.matters("union_u_u1_316ca0ef.chunks", "union") and ht.matters("union.workflow_releases", "union")
    assert not ht.matters("union.people", "union") and not ht.matters("union.workspaces", "union")


# ── pieces ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_pieces_go_repeat_by_repeat_and_a_complete_one_is_known(tmp_path):
    todo = ht.pieces_of([8, 0], 2)
    assert todo == [(8, 1), (0, 1), (8, 2), (0, 2)]
    d = tmp_path / ht.piece_name(*todo[0])
    assert d.name == "r8_k1" and not ht.is_complete(d)
    d.mkdir()
    (d / "piece.json").write_text(json.dumps({"complete": False}))
    assert not ht.is_complete(d)
    (d / "piece.json").write_text(json.dumps({"complete": True, "ok": False}))
    assert ht.is_complete(d)  # complete with failed checks: kept as it is, not run again


def test_every_workflow_gets_both_texts_before_timing_and_the_timed_swaps_end_at_text_a():
    wfs = [{"name": "w1"}, {"name": "w2"}, {"name": "w3"}]
    assert ht.first_swaps(wfs) == [(0, "B"), (0, "A"), (1, "B"), (1, "A"), (2, "B"), (2, "A")]
    timed = ht.swap_order(wfs, 4)
    assert timed[:6] == [(0, "B"), (1, "B"), (2, "B"), (0, "A"), (1, "A"), (2, "A")] and len(timed) == 12
    assert {i: t for i, t in timed} == {0: "A", 1: "A", 2: "A"} and ht.swap_order([], 4) == [] and ht.first_swaps([]) == []


# ── the summary ────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_reads_are_placed_beside_the_writes_they_overlap():
    windows = [(20.0, 20.5), (10.0, 10.2)]
    reads = [{"t0": 9.0, "t1": 9.9}, {"t0": 9.9, "t1": 10.1}, {"t0": 10.1, "t1": 10.15}, {"t0": 10.19, "t1": 20.1}, {"t0": 20.6, "t1": 21.0}]
    got = ht.beside(reads, windows)
    assert got[1] == reads[1:4] and got[0] == [reads[3]]
    starts, ends = ht.merged([(1.0, 2.0), (1.5, 3.0), (5.0, 6.0)])
    assert (starts, ends) == ([1.0, 5.0], [3.0, 6.0])
    assert ht.overlapping(starts, ends, 3.1, 4.9) == [] and ht.overlapping(starts, ends, 2.9, 5.5) == [0, 1]


def test_a_figure_is_in_milliseconds_and_says_how_many_events_it_rests_on():
    f = ht.figure([0.001, 0.003, None, 0.002], ["a", "b", "c", "a"])
    assert f["events"] == 3 and f["groups_resampled"] == 2 and abs(f["median"] - 2.0) < 1e-9 and len(f["median_ci95"]) == 2
    assert ht.figure([None], ["a"]) == {"events": 0}



def _approval_row(doc, t0, timed=True, hold=0.002, problems=()):
    """An approval whose request runs from t0 to t0 + 10 ms and whose writer lock is asked for at t0 + 5 ms and let go at t0 + 8 ms."""
    return {"kind": "approval", "doc": doc, "workflow": "w", "state": "s", "action": "a", "timed": timed, "t0": t0, "t1": t0 + 0.01, "client": 0.01, "status": 200,
            "write_holds": 1, "write_wait": 0.001, "write_hold": hold, "write_asked": t0 + 0.005, "write_end": t0 + 0.008, "server_total": 0.008, "gained": 3,
            "problems": list(problems), "firsts": [{"person": "p", "first": 0.005, "next": 0.004, "first_status": 200, "next_status": 200, "listed": [True, True]}]}


def _piece(name, readers, repeat, writes, reads=(), writer=(), whole=()):
    return {"piece": {"piece_name": name, "parts": ["approvals", "swaps"], "readers": readers, "repeat": repeat, "failed_as_a_whole": list(whole)},
            "writes": list(writes), "reads": list(reads), "writer": list(writer)}


ASKED = "reads_that_asked_for_the_lock_in_the_writer_lock_window"
OVERLAP = "reads_sent_or_being_answered_in_the_writer_lock_window"


def _read(entry, t0, wait, asked_after=0.0005):
    """A read sent at t0 and answered 2 ms later, that asked for the reader lock `asked_after` seconds after it was sent."""
    return {"entry": entry, "ch": "list", "t0": t0, "t1": t0 + 0.002, "e": 0.002, "lock_asked": t0 + asked_after, "lock_wait": wait}


def test_reader_waits_are_of_the_reads_that_asked_for_the_lock_inside_the_writers_lock_window():
    reads = [_read(1, 10.0005, 0.0),   # beside the request, answered before the writer asked: in no window
             _read(1, 10.004, 0.0),    # asked at 10.0045, held the reader lock when the writer asked at 10.005: the writer waited for it, it waited for nobody
             _read(2, 10.007, 0.001),  # asked at 10.0075, while the writer held the lock: made to wait
             _read(2, 10.0085, 0.0),   # asked after the lock was let go, still beside the request
             _read(3, 15.0, 0.0), _read(3, 20.006, 0.002), _read(4, 4.999, 0.4)]
    piece = _piece("r8_k1", 8, 1, [_approval_row("d0", 5.0, timed=False, hold=0.5), _approval_row("d1", 10.0), _approval_row("d2", 20.0, hold=0.004)], reads)
    s = ht.summarise_cell("approvals", [piece], minimum=1)
    assert s["timed_events"] == 2 and s["untimed_first_events"] == 1 and s["approvals_by_class"] == {"w/s/a": 2}
    assert s["approval_writer_lock_hold_ms"]["events"] == 2 and abs(s["approval_writer_lock_hold_ms"]["median"] - 3.0) < 1e-9  # the untimed 500 ms hold is not in it
    assert s["first_minus_next_ms"]["events"] == 2 and abs(s["first_minus_next_ms"]["median"] - 1.0) < 1e-9
    asked = s["reads"]["approval"][ASKED]
    assert asked["writes"] == 2 and asked["requests_in_the_window"] == {"total": 2, "median_per_write": 1.0, "max_per_write": 1, "writes_with_none": 0}
    assert asked["lock_wait_ms"]["events"] == 2 and abs(asked["lock_wait_ms"]["median"] - 1.5) < 1e-9 and abs(asked["lock_wait_ms"]["max"] - 2.0) < 1e-9
    assert "p95" in asked["lock_wait_ms"] and asked["longest_lock_wait_per_write_ms"]["events"] == 2 and asked["lock_waits_above_1ms"] == 1
    overlap = s["reads"]["approval"][OVERLAP]  # also the read that held the lock before the writer asked: diluted, and labelled so
    assert overlap["requests_in_the_window"]["total"] == 3 and "not the wait the write caused" in overlap["what"]
    pooled = s["reads"]["approval"]["reads_overlapping_the_whole_request"]
    assert pooled["reader_lock_wait_ms"]["events"] == 5 and "not the wait the write caused" in pooled["what"]
    other = s["reads"]["reads_beside_no_write"]  # the read beside the untimed approval is in neither
    assert other["read_request_ms"]["requests"] == 1 and other["reader_lock_wait_ms"]["max"] == 0.0
    assert s["per_repeat_medians_ms"] == [{"repeat": 1, "events": 2, "request": 10.0, "writer_lock_wait": 1.0, "writer_lock_hold": 3.0}]


def test_a_read_of_one_piece_is_never_placed_in_a_lock_window_of_another():
    a = _piece("r8_k1", 8, 1, [_approval_row("d1", 10.0)], [])
    b = _piece("r8_k2", 8, 2, [_approval_row("d1", 500.0)], [_read(1, 10.006, 0.001)])  # the same clock values as the first piece's window, in another piece
    s = ht.summarise_cell("approvals", [a, b], minimum=1)
    assert s["reads"]["approval"][ASKED]["requests_in_the_window"]["total"] == 0 and s["reads"]["approval"][OVERLAP]["requests_in_the_window"]["total"] == 0


def test_events_that_failed_their_checks_and_pieces_that_failed_as_a_whole_are_counted_and_left_out():
    good = _piece("r0_k1", 0, 1, [_approval_row("d1", 10.0), _approval_row("d2", 20.0, hold=0.9, problems=["ana should open version 2 after the approval"])])
    bad = _piece("r0_k2", 0, 2, [_approval_row("d1", 10.0, hold=0.7), _approval_row("d2", 20.0, hold=0.7)], whole=["the copy's state digest is not the plan's"])
    s = ht.summarise_cell("approvals", [good, bad], minimum=1)
    assert s["timed_events"] == 1 and abs(s["approval_writer_lock_hold_ms"]["max"] - 2.0) < 1e-9
    assert s["events_left_out"] == {"failed_their_own_checks": 1, "in_pieces_that_failed_as_a_whole": 2, "pieces_that_failed_as_a_whole": ["r0_k2"]}
    assert [r["repeat"] for r in s["per_repeat_medians_ms"]] == [1]


def test_a_cell_with_too_few_valid_events_gives_no_figure():
    piece = _piece("r8_k1", 8, 1, [_approval_row("d1", 10.0), _approval_row("d2", 20.0)], [_read(2, 10.007, 0.001)])
    s = ht.summarise_cell("approvals", [piece])  # the minimum of the module: 20
    assert s["timed_events"] == 2 and s["minimum_events"] == 20 and "fewer than the 20" in s["too_few"]
    assert s["approval_writer_lock_hold_ms"] == {"events": 2, "too_few": True} and s["first_read_after_ms"] == {"events": 2, "too_few": True}
    assert s["reads"]["approval"][ASKED]["lock_wait_ms"] == {"events": 1, "too_few": True} and s["per_repeat_medians_ms"] == "left out: too few events"
    assert "\"median\":" not in json.dumps(s) and "median_ci95" not in json.dumps(s) and "p95" not in json.dumps(s)
    assert "too_few" not in ht.summarise_cell("approvals", [piece], minimum=2)


def _swap_row(workflow, t0, timed=True):
    part = lambda t, hold, checks: {"t0": t, "t1": t + 0.05, "client": 0.05, "status": 200, "read_hold": 0.001, "checks_no_lock": checks, "write_wait": 0.002, "write_hold": hold,
                                    "write_asked": t + 0.04, "write_end": t + 0.048}
    return {"kind": "swap", "workflow": workflow, "documents": 40, "timed": timed, "to": "B", "release": part(t0, 0.0005, 0.03), "approve": part(t0 + 0.06, 0.004, 0.01),
            "t0": t0, "t1": t0 + 0.11, "problems": []}


def test_the_swaps_summary_gives_the_swap_hold_the_checks_without_the_lock_and_the_waits_in_the_lock_window():
    act = lambda t0, asked, wait: {"doc": "c1", "t0": t0, "t1": t0 + 0.01, "client": 0.01, "write_asked": asked, "write_wait": wait, "write_hold": 0.001}
    reads = [_read(1, 10.07, 0.0),                       # beside the approve request, before its lock window [10.100, 10.108]
             _read(1, 10.101, 0.006, asked_after=0.001),  # asked at 10.102, in the window
             _read(1, 30.0, 0.0)]
    piece = _piece("r8_k1", 8, 1, [_approval_row("d9", 0.5), _swap_row("w1", 1.0, timed=False), _swap_row("w1", 10.0), _swap_row("w2", 20.0)], reads,
                   [act(10.099, 10.101, 0.005),  # asked for the writer lock while the swap held it
                    act(10.065, 10.066, 0.0)])   # beside the approve request, long before its lock
    s = ht.summarise_cell("swaps", [piece], minimum=1)
    assert s["timed_events"] == 2 and abs(s["swap_writer_lock_hold_ms"]["median"] - 4.0) < 1e-9 and abs(s["release_checks_no_lock_ms"]["median"] - 30.0) < 1e-9
    assert abs(s["approve_checks_no_lock_ms"]["median"] - 10.0) < 1e-9 and s["by_workflow"]["w2"]["documents"] == 40 and s["by_workflow"]["w1"]["swaps"] == 1
    assert s["untimed_first_events"] == 1  # the approval of the same piece is not a swap
    approve = s["reads"]["approve"]
    assert approve[ASKED]["lock_wait_ms"]["events"] == 1 and abs(approve[ASKED]["lock_wait_ms"]["max"] - 6.0) < 1e-9
    assert approve["reads_overlapping_the_whole_request"]["reader_lock_wait_ms"]["events"] == 2 and s["reads"]["release"][ASKED]["lock_wait_ms"] == {"events": 0}
    acts = s["document_actions"]["approve"]["document_actions_that_asked_for_the_writer_lock_in_the_swaps_lock_window"]
    assert acts["requests_in_the_window"]["total"] == 1 and abs(acts["lock_wait_ms"]["median"] - 5.0) < 1e-9
    assert s["document_actions"]["all_actions_sent_beside"]["actions"] == 2


def test_the_swaps_of_a_piece_whose_approvals_failed_a_check_are_left_out_and_its_good_approvals_are_kept():
    piece = _piece("r0_k1", 0, 1, [_approval_row("d1", 10.0), _approval_row("d2", 12.0, problems=["zed has no access after the approval and was answered 200"]),
                                   _swap_row("w1", 20.0), _swap_row("w2", 30.0)])
    piece["piece"]["swaps_left_out_because"] = ["an approval of this piece failed its checks"]
    swaps = ht.summarise_cell("swaps", [piece], minimum=1)
    assert swaps["timed_events"] == 0 and swaps["events_left_out"]["in_pieces_that_failed_as_a_whole"] == 2
    approvals = ht.summarise_cell("approvals", [piece], minimum=1)
    assert approvals["timed_events"] == 1 and approvals["events_left_out"]["failed_their_own_checks"] == 1


def test_the_writes_beside_the_swaps_are_few_the_same_at_every_size_and_checked_against_the_analyse_threshold():
    assert ht.actions_beside(8, 10, 4) == 20 and ht.actions_beside(8, 2, 4) == 4 and ht.actions_beside(0, 10, 4) == 0
    unit_of = {"d1": "u1", "d2": "u1", "d3": "u2", "c1": "u1", "c2": "u3"}
    planned = ht.planned_history_rows(unit_of, ["d1", "d2", "d3"], ["c1", "c2"], 5)
    assert planned == {"u1": 2 + 3, "u2": 1, "u3": 2}
    s = {"autovacuum_analyze_threshold": 50.0, "autovacuum_analyze_scale_factor": 0.1, "autovacuum_vacuum_insert_threshold": 1000.0, "autovacuum_vacuum_insert_scale_factor": 0.2}
    room = ht.history_room({"u1": 51, "u2": 50, "u3": 200}, {"u1": ["s1.history", -1.0], "u2": ["s2.history", 0.0], "u3": ["s3.history", 2000.0]}, s)
    assert [(r["table"], r["threshold"], r["within"]) for r in room] == [("s1.history", 50.0, False), ("s2.history", 50.0, True), ("s3.history", 250.0, True)]
    plan = {"approvals": {"short": {}, "looked": {"problems": []}}, "cycles": [1], "swaps": {"workflows": [{}]}, "history_room": room}
    assert ht.plan_problems(plan, 1) == ["a piece would insert 51 rows into s1.history, past the 50 changed rows at which autovacuum analyses or vacuums it"]


def test_rows_written_between_two_readings_leave_out_the_tables_with_none():
    before = {"u.documents": [10, 2, 0], "u.history": [5, 0, 0]}
    after = {"u.documents": [10, 5, 0], "u.history": [5, 0, 0], "u.new": [1, 0, 0]}
    assert ht.tuple_changes(before, after) == {"u.documents": [0, 3, 0], "u.new": [1, 0, 0]}



# ── both write events through the engine's HTTP application, in memory ─────────────────────────────────────────────────────────

CARD1 = "card1_policy_analysis_simple"
CLASS = f"{CARD1}/working_document/mark_finalized"


class _Conn:
    """The client's connection over an in-process test client."""

    def __init__(self, client) -> None:
        self.client = client

    def call(self, method, path, token, body=None):
        r = self.client.request(method, path, json=body, headers={"Authorization": f"Bearer {token}"})
        return SimpleNamespace(status=r.status_code, headers={k.lower(): v for k, v in r.headers.items()}, body=r.content, seconds=r.elapsed.total_seconds())

    def close(self) -> None:
        pass


@pytest.fixture
def served():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from api_kit import Stack
    from evalkit.worlds import load_spec
    from fastapi.testclient import TestClient

    releasers = sorted(load_spec(CARD1).people)[:2]
    stack = Stack(CARD1, releasers=set(releasers))
    docs = sorted(stack.create() for _ in range(3))
    ht.install_hold_timers(stack.world)
    conn = _Conn(TestClient(ht.HoldHeaders(stack.client.app), raise_server_exceptions=False))
    return SimpleNamespace(stack=stack, world=stack.world, docs=docs, doc=docs[0], conn=conn, tokens=stack.token, releasers=releasers, name=CARD1)


def test_the_approvals_of_a_mix_are_the_first_qualifying_documents_of_each_class_and_a_shortfall_is_named(served):
    s = served
    plan = ht.plan_approvals(s.world, {CLASS: 2}, {CLASS: 1})
    assert [i["doc"] for i in plan["timed"]] == s.docs[:2] and [i["doc"] for i in plan["warm"]] == s.docs[2:] and plan["short"] == {}
    assert plan["approvals_by_class"] == {CLASS: 2} and plan["warm_by_class"] == {CLASS: 1} and plan["looked"]["classes"][CLASS]["qualified"] == 3
    short = ht.plan_approvals(s.world, {CLASS: 3, f"{CARD1}/finalized/reopen": 1}, {CLASS: 1})
    assert short["short"] == {CLASS: {"found": 3, "asked": 4}, f"{CARD1}/finalized/reopen": {"found": 0, "asked": 1}}
    assert len(short["timed"]) == 3 and short["warm"] == []


def test_an_approval_through_the_api_is_timed_and_checked(served):
    s = served
    item = ht.plan_approvals(s.world, {CLASS: 1}, {})["timed"][0]
    assert item["doc"] == s.doc and item["by"] == s.world.documents[s.doc].owner and item["gained_open"] and item["by"] not in item["gained_open"] and item["outsiders"]
    row, problems = ht.approval_event(s.conn, s.tokens, item, 0.0)
    assert problems == [] and row["accepted"] and row["status"] == 200
    assert row["write_holds"] == 1 and row["write_hold"] > 0 and row["write_wait"] >= 0 and row["server_total"] >= row["write_hold"]
    assert row["t0"] <= row["write_asked"] <= row["write_end"] <= row["t1"]  # the lock window is on the client's clock and inside the request
    assert row["checked"] == {"refused_before": len(item["gained_open"]), "open_after": len(item["gained_open"]), "outsiders": len(item["outsiders"])}
    assert row["firsts"] and all(f["first"] > 0 and f["next"] > 0 and f["listed"] == [True, True] for f in row["firsts"])
    assert s.world.documents[s.doc].timeline.state == item["to"]


def test_an_approval_that_does_not_give_what_the_plan_expects_fails_its_checks(served):
    s = served
    item = dict(ht.plan_approvals(s.world, {CLASS: 1}, {})["timed"][0])
    stranger = item["outsiders"][0]
    item["gained_open"] = {**item["gained_open"], stranger: 1}  # the plan expects a person to gain who does not
    _, problems = ht.approval_event(s.conn, s.tokens, item, 0.0)
    assert any(stranger in p and "should open" in p for p in problems)


def test_a_swap_through_the_api_is_timed_and_checked_and_goes_back(served):
    s = served
    plan = ht.plan_swaps(s.world)
    wf = next(w for w in plan["workflows"] if w["name"] == s.name)
    assert wf["documents"] == 3 and wf["witness"]["doc"] == s.doc and wf["witness"]["guidance"]["B"] == wf["witness"]["guidance"]["A"] + ht.MARK
    row, problems = ht.swap_event(s.conn, s.tokens, s.releasers, wf, "B")
    assert problems == [] and s.world.workflow_sha(s.name) == wf["shas"]["B"] and row["witness_checked"]
    rel, app = row["release"], row["approve"]
    assert rel["checks"] == 1 and rel["checks_no_lock"] > 0 and rel["read_holds"] >= 1 and rel["write_holds"] == 1  # the copy, the checks, the note in the log
    assert app["checks"] == 1 and app["write_holds"] == 1 and app["write_hold"] > 0 and row["t0"] == rel["t0"] and row["t1"] == app["t1"]
    assert app["t0"] <= app["write_asked"] <= app["write_end"] <= app["t1"]
    row, problems = ht.swap_event(s.conn, s.tokens, s.releasers, wf, "A")
    assert problems == [] and s.world.workflow_sha(s.name) == wf["shas"]["A"]


def test_a_swap_that_is_not_made_fails_its_checks(served):
    s = served
    wf = next(w for w in ht.plan_swaps(s.world)["workflows"] if w["name"] == s.name)
    row, problems = ht.swap_event(s.conn, s.tokens, [s.releasers[0], s.releasers[0]], wf, "B")  # the same person may not approve their own release
    assert any("the approval answered 403" in p for p in problems) and any("version in force" in p for p in problems) and any("witness" in p for p in problems)
    assert s.world.workflow_sha(s.name) == wf["shas"]["A"]


def test_a_document_two_actions_move_away_and_back_is_found():
    pytest.importorskip("fastapi")
    from api_kit import Stack

    stack = Stack("card2_policy_analysis_individual")
    doc = stack.create()
    cycles = ht.find_cycles(stack.world, 2)
    assert [c["doc"] for c in cycles] == [doc] and len(cycles[0]["steps"]) == 2
    world, state = stack.world, stack.world.documents[doc].timeline.state
    for _ in range(2):
        for person, action in cycles[0]["steps"]:
            world.act(doc, person, action)
        assert world.documents[doc].timeline.state == state
    assert ht.find_cycles(stack.world, 2, skip={doc}) == []


# ── a whole piece, the engine in memory in place of the server process and PostgreSQL ──────────────────────────────────────────

QUIET = [0, 0, 0, 0, None, None, None, None]
ANALYSED = [0, 0, 0, 1, None, None, None, "2026-01-01 00:00:00+00"]


class _Proc:
    def __init__(self, code) -> None:
        self.code, self.returncode = code, None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = self.code
        return self.code

    def kill(self) -> None:
        self.returncode = -9


class _Env:
    """A piece's surroundings with the engine in memory: the same application, lock hook and checks, no process and no database."""

    def __init__(self, s, piece_dir, digest="d" * 64, exit_code=0, record_end=True, vacuum=None, autovacuum_done=True, workers_at_end=()) -> None:
        self.s, self.piece_dir, self.digest, self.exit_code, self.record_end = s, piece_dir, digest, exit_code, record_end
        self.autovacuum_done, self.workers_at_end = autovacuum_done, list(workers_at_end)
        self.vacuum = vacuum or [{"union_u_x.history": QUIET}] * 3
        self.readings = 0
        self.started = []

    def clean(self):
        return {"processes_stopped": [], "copy_dropped_if_left": "none"}

    def copy(self):
        return 0.0

    def read_items(self):
        return []

    def start_state(self, askers):
        return {"digest": self.digest, "visible": {}}

    def postgres(self):
        return {"postgres": {"settings": {"autovacuum": "on"}}, "visibility": {}, "autovacuum_switched_off_on_the_copy": []}

    def reading(self):
        self.readings += 1
        return {"vacuum": self.vacuum[self.readings - 1], "rows": {"union_u_x.history": [self.readings, 0, 0]}, "checkpoints": {"timed": 0, "requested": self.readings, "done": 0},
                "workers": self.workers_at_end if self.readings == 3 else []}

    def wait_autovacuum(self):
        return {"nothing_left": self.autovacuum_done, "tables_still_past_threshold": [] if self.autovacuum_done else ["union_u_x.documents"]}

    def start_server(self):
        self.started.append("server")
        return {"tokens": self.s.tokens}

    def conn(self):
        return self.s.conn

    def start_clients(self, kind, n):
        control = self.piece_dir / "control"
        for i in range(n):
            (control / f"ready_{kind}_{i}").write_text("{}")
            if self.record_end:
                (control / f"done_{kind}_{i}").write_text(json.dumps({"requests": 7, "failed": 0}))
        return [_Proc(self.exit_code) for _ in range(n)]

    def stop_server(self):
        pass

    def end_state(self, docs, workflows):
        w = self.s.world
        return {"digest": "e" * 64, "states": {d: w.documents[d].timeline.state for d in docs}, "shas": {n: w.workflow_sha(n) for n in workflows}, "pending": len(w.pending_releases())}

    def kill(self):
        pass

    def drop(self):
        pass


def _piece_setup(s, tmp_path, warm=1):
    ap = ht.plan_approvals(s.world, {CLASS: 2}, {CLASS: warm})
    plan = {"size": "x1", "state_digest": "d" * 64, "collection": {"documents": 3, "people": 2}, "releasers": s.releasers, "cycles": [], "cycle_docs_asked": 0,
            "approvals": ap, "swaps": ht.plan_swaps(s.world, skip_docs={i["doc"] for i in ap["timed"] + ap["warm"]}), "problems": [], "pairs": {"file": "p", "sha256": "0", "entries": [0, 120]}}
    a = SimpleNamespace(parts="approvals,swaps", swaps=2, size="x1", machine="test", database="db", namespace="union", idle_load=0.0, idle_wait_max=0.0, settle=0,
                        warmup_rounds=1, limit=5, gap=0.0, lead=0.0, tail=0.0, beside_writers=0, request_timeout=5.0, keep_copies=False, port=1,
                        swaps_per_action=4, autovacuum_wait_max=180.0, min_approvals=1, min_swaps=1)
    return a, plan


def test_a_piece_sends_the_first_writes_untimed_then_the_mix_and_the_swaps_and_checks_what_is_left(served, tmp_path):
    a, plan = _piece_setup(served, tmp_path)
    res = ht.run_piece(a, plan, 1, 1, tmp_path / "r1_k1", env=_Env(served, tmp_path / "r1_k1"))
    assert res["complete"] and res["ok"] and res["failures"] == [] and res["failed_as_a_whole"] == []
    assert res["first_writes"]["approvals"] == 1 and res["first_writes"]["swaps"] == 2 and res["timed_events"] == {"approvals": 2, "swaps": 2}
    assert res["approvals_by_class"] == {CLASS: 2} and res["reload"]["documents_checked"] == 3 and res["reload"]["workflows_checked"] == 1
    assert res["clients"] == {"reader_0": {"requests": 7, "failed": 0}} and res["client_exit_codes"] == [0]
    assert res["checkpoints"]["started_during_the_timed_writes"] == {"timed": 0, "requested": 1, "done": 0} and res["rows_written"]["during_the_timed_writes"] == {"union_u_x.history": [1, 0, 0]}
    rows = [json.loads(line) for line in (tmp_path / "r1_k1" / "writes.jsonl").read_text().splitlines()]
    assert [(r["kind"], r["timed"]) for r in rows] == [("approval", False), ("swap", False), ("swap", False), ("approval", True), ("approval", True), ("swap", True), ("swap", True)]
    assert [r["to"] for r in rows if r["kind"] == "swap"] == ["B", "A", "B", "A"] and served.world.workflow_sha(CARD1) == plan["swaps"]["workflows"][0]["shas"]["A"]


def test_a_copy_with_another_digest_fails_the_piece_as_a_whole_and_nothing_is_sent(served, tmp_path):
    a, plan = _piece_setup(served, tmp_path)
    env = _Env(served, tmp_path / "r0_k1", digest="f" * 64)
    res = ht.run_piece(a, plan, 0, 1, tmp_path / "r0_k1", env=env)
    assert res["complete"] and not res["ok"] and "state digest" in res["failed_as_a_whole"][0] and env.started == []
    assert not (tmp_path / "r0_k1" / "writes.jsonl").exists() and all(served.world.documents[d].timeline.state == "working_document" for d in served.docs)


def test_a_plan_with_no_untimed_first_approval_fails_the_piece_as_a_whole_and_nothing_is_sent(served, tmp_path):
    a, plan = _piece_setup(served, tmp_path, warm=0)
    env = _Env(served, tmp_path / "r0_k1")
    res = ht.run_piece(a, plan, 0, 1, tmp_path / "r0_k1", env=env)
    assert not res["ok"] and "no untimed first approval" in res["failed_as_a_whole"][0] and env.started == []
    plan["swaps"] = {"workflows": [], "not_swapped": {}}
    res = ht.run_piece(a, plan, 0, 1, tmp_path / "r0_k2", env=_Env(served, tmp_path / "r0_k2"))
    assert any("no workflow can be swapped" in w for w in res["failed_as_a_whole"])


@pytest.mark.parametrize("exit_code, record_end, what", [(1, True, "did not exit normally"), (0, False, "left no record of its end")])
def test_a_client_that_died_fails_the_piece_as_a_whole(served, tmp_path, exit_code, record_end, what):
    a, plan = _piece_setup(served, tmp_path)
    res = ht.run_piece(a, plan, 1, 1, tmp_path / "r1_k1", env=_Env(served, tmp_path / "r1_k1", exit_code=exit_code, record_end=record_end))
    assert res["complete"] and not res["ok"] and any(what in w for w in res["failed_as_a_whole"]) and res["timed_events"] == {"approvals": 2, "swaps": 2}


def test_autovacuum_not_done_when_the_wait_ends_or_still_at_work_at_the_end_fails_the_piece_as_a_whole(served, tmp_path):
    a, plan = _piece_setup(served, tmp_path)
    res = ht.run_piece(a, plan, 0, 1, tmp_path / "r0_k1", env=_Env(served, tmp_path / "r0_k1", autovacuum_done=False))
    assert not res["ok"] and "autovacuum still had work" in res["failed_as_a_whole"][0]


def test_an_autovacuum_worker_on_a_table_the_requests_use_at_the_end_fails_the_piece(served, tmp_path):
    a, plan = _piece_setup(served, tmp_path)
    busy = ["autovacuum: VACUUM ANALYZE union_u_x.history", "autovacuum: ANALYZE union.people"]
    res = ht.run_piece(a, plan, 0, 1, tmp_path / "r0_k1", env=_Env(served, tmp_path / "r0_k1", workers_at_end=busy))
    assert not res["ok"] and res["failed_as_a_whole"] == [f"an autovacuum worker was still at work on a table the timed requests use when the piece ended: {busy[:1]}"]
    assert res["autovacuum_guard"]["workers_at_the_end"] == busy


def test_the_state_the_approvals_left_is_checked_before_the_swaps_and_a_failed_approval_leaves_the_swaps_out(served, tmp_path):
    a, plan = _piece_setup(served, tmp_path)
    ok = ht.run_piece(a, plan, 0, 1, tmp_path / "r0_k1", env=_Env(served, tmp_path / "r0_k1"))
    assert ok["state_after_approvals"]["documents"] == 3 and ok["state_after_approvals"]["digest"] == ok["state_after_approvals"]["expected_digest"]
    assert ok["swaps_left_out_because"] == []


def test_a_state_after_the_approvals_that_is_not_the_expected_one_fails_the_piece(served, tmp_path):
    a, plan = _piece_setup(served, tmp_path)
    plan["approvals"]["timed"][0] = {**plan["approvals"]["timed"][0], "to": "handed_over"}  # the plan expects a state the approval does not lead to
    res = ht.run_piece(a, plan, 0, 1, tmp_path / "r0_k1", env=_Env(served, tmp_path / "r0_k1"))
    assert any("after the approvals 1 documents are not shown in the expected state" in w for w in res["failed_as_a_whole"])
    assert res["state_after_approvals"]["digest"] != res["state_after_approvals"]["expected_digest"]


def test_an_approval_that_failed_its_checks_leaves_the_swaps_of_its_piece_out(served, tmp_path):
    a, plan = _piece_setup(served, tmp_path)
    item = plan["approvals"]["timed"][0]
    plan["approvals"]["timed"][0] = {**item, "outsiders": [next(iter(item["gained_open"]))]}  # a person who gains is checked as one who must be refused
    res = ht.run_piece(a, plan, 0, 1, tmp_path / "r0_k1", env=_Env(served, tmp_path / "r0_k1"))
    assert not res["ok"] and res["failed_as_a_whole"] == [] and len(res["swaps_left_out_because"]) == 1 and res["timed_events"] == {"approvals": 2, "swaps": 2}


def test_an_analyse_of_a_table_the_requests_use_during_the_timed_writes_fails_the_piece_and_of_another_table_is_recorded(served, tmp_path):
    a, plan = _piece_setup(served, tmp_path)
    vacuum = [{"union_u_x.history": QUIET, "union.people": QUIET}, {"union_u_x.history": QUIET, "union.people": QUIET}, {"union_u_x.history": QUIET, "union.people": ANALYSED}]
    res = ht.run_piece(a, plan, 0, 1, tmp_path / "r0_k1", env=_Env(served, tmp_path / "r0_k1", vacuum=vacuum))
    assert res["ok"] and [c["table"] for c in res["autovacuum_guard"]["during_the_timed_writes"]] == ["union.people"]
    assert res["autovacuum_guard"]["during_the_timed_writes_on_tables_the_requests_use"] == []


def test_an_analyse_of_a_history_table_during_the_timed_writes_fails_the_piece_and_the_summary_leaves_its_events_out(served, tmp_path):
    a, plan = _piece_setup(served, tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "plan.json").write_text(json.dumps(plan))
    vacuum = [{"union_u_x.history": QUIET}, {"union_u_x.history": QUIET}, {"union_u_x.history": ANALYSED}]
    res = ht.run_piece(a, plan, 0, 1, out / "r0_k1", env=_Env(served, out / "r0_k1", vacuum=vacuum))
    assert not res["ok"] and "vacuumed or analysed during the timed writes" in res["failed_as_a_whole"][0]
    s = ht.summary(out, [(0, 1)])
    assert not s["ok"] and list(s["pieces_failed_as_a_whole"]) == ["r0_k1"] and s["autovacuum"]["pieces_failed_because_it_was_a_table_the_requests_use"] == ["r0_k1"]
    cell = s["cells"]["approvals, 0 readers"]
    assert cell["timed_events"] == 0 and cell["events_left_out"]["in_pieces_that_failed_as_a_whole"] == 2 and cell["approval_writer_lock_hold_ms"]["events"] == 0 and "too_few" in cell
    assert s["cells"]["swaps, 0 readers"]["events_left_out"]["in_pieces_that_failed_as_a_whole"] == 2


# ── the entry point: the pieces not yet complete, the time budget, the exit status ─────────────────────────────────────────────

def _entry(tmp_path, monkeypatch, seconds_per_piece=0.0, failing=(), problems=(), whole_failing=()):
    pairs = tmp_path / "pairs.json"
    pairs.write_text("{}")
    ran = []
    plan = {"size": "x1", "state_digest": "d" * 64, "collection": {"documents": 3, "people": 2}, "releasers": ["a", "b"], "cycles": [], "problems": list(problems),
            "approvals": {"mix": {}, "warm_mix": {}, "approvals_by_class": {}, "warm_by_class": {}}, "swaps": {"workflows": [], "not_swapped": {}}, "seconds": 0.0,
            "pairs": {"file": str(pairs), "sha256": ht.pairs_mod.sha256_of(pairs), "entries": [0, 120]}}
    clock = {"now": 0.0}

    def run_piece(a, plan, readers, k, piece_dir, attempt=1):
        ran.append(piece_dir.name)
        clock["now"] += seconds_per_piece
        piece_dir.mkdir(parents=True, exist_ok=True)
        bad = [{"what": "a check failed"}] if piece_dir.name in failing else []
        whole = ["the piece failed as a whole"] if (piece_dir.name, attempt) in whole_failing else []
        res = {"parts": ["approvals", "swaps"], "readers": readers, "repeat": k, "complete": True, "ok": not bad and not whole, "failures": bad + [{"what": w} for w in whole],
               "failed_as_a_whole": whole, "attempt": attempt, "seconds": seconds_per_piece, "state_digest_start": "d" * 64, "settings": {"min_approvals": 0, "min_swaps": 0}}
        (piece_dir / "piece.json").write_text(json.dumps(res))
        (piece_dir / "writes.jsonl").write_text("")
        return res

    monkeypatch.setattr(ht, "make_plan", lambda a: plan)
    monkeypatch.setattr(ht, "run_piece", run_piece)
    monkeypatch.setattr(ht.time, "monotonic", lambda: clock["now"])
    a = SimpleNamespace(out_dir=str(tmp_path / "out"), pairs=str(pairs), readers="8,0", repeats=2, budget_seconds=100.0, swaps=10, swaps_per_action=4)
    return a, ran


def test_the_entry_point_runs_every_piece_once_and_then_only_the_summary(tmp_path, monkeypatch):
    a, ran = _entry(tmp_path, monkeypatch)
    assert ht.run_all(a) == 0 and ran == ["r8_k1", "r0_k1", "r8_k2", "r0_k2"]
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert s["ok"] and s["pieces_missing_or_incomplete"] == [] and s["state_digest"]["every_piece_started_from_it"] and len(s["cells"]) == 4
    assert ht.run_all(a) == 0 and len(ran) == 4  # nothing is run again
    (tmp_path / "out" / "r8_k2" / "piece.json").write_text(json.dumps({"complete": False, "failures": [{"what": "the piece stopped"}]}))
    assert ht.run_all(a) == 0 and ran[4:] == ["r8_k2"]  # only the piece that was not complete


def test_the_entry_point_stops_before_a_piece_that_would_pass_the_budget_and_goes_on_when_called_again(tmp_path, monkeypatch):
    a, ran = _entry(tmp_path, monkeypatch, seconds_per_piece=40.0)
    assert ht.run_all(a) == ht.BUDGET_EXIT and ran == ["r8_k1", "r0_k1"]  # a third piece of 40 s (taken as 48) would end after 100 s
    assert not (tmp_path / "out" / "summary.json").exists()
    assert ht.run_all(a) == 0 and ran[2:] == ["r8_k2", "r0_k2"]


def test_a_failed_check_in_any_piece_fails_the_run(tmp_path, monkeypatch):
    a, ran = _entry(tmp_path, monkeypatch, failing={"r0_k2"})
    assert ht.run_all(a) == 1 and len(ran) == 4
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert not s["ok"] and s["failures"] == [{"piece": "r0_k2", "what": "a check failed"}]


def test_a_piece_that_failed_as_a_whole_is_run_once_more_and_then_reported_as_it_ended(tmp_path, monkeypatch):
    a, ran = _entry(tmp_path, monkeypatch, whole_failing={("r8_k1", 1), ("r0_k2", 1), ("r0_k2", 2)})
    assert ht.run_all(a) == 1 and ran == ["r8_k1", "r8_k1", "r0_k1", "r8_k2", "r0_k2", "r0_k2"]  # each failed piece twice, never a third time
    out = tmp_path / "out"
    assert json.loads((out / "r8_k1" / "piece.json").read_text())["attempt"] == 2 and json.loads((out / "r8_k1_first_attempt" / "piece.json").read_text())["failed_as_a_whole"]
    s = json.loads((out / "summary.json").read_text())
    assert list(s["pieces_failed_as_a_whole"]) == ["r0_k2"] and s["pieces"] == ["r8_k1", "r0_k1", "r8_k2", "r0_k2"]
    assert ht.run_all(a) == 1 and len(ran) == 6  # a piece that ended failed is not run again by a later call


def test_a_size_whose_plan_cannot_supply_the_mix_runs_no_piece(tmp_path, monkeypatch):
    a, ran = _entry(tmp_path, monkeypatch, problems=["the class w/s/a has 1 qualifying documents, the mix asks 3"])
    assert ht.run_all(a) == 1 and ran == []


def test_a_plan_made_with_another_pairs_file_is_refused(tmp_path, monkeypatch):
    a, ran = _entry(tmp_path, monkeypatch)
    assert ht.run_all(a) == 0
    Path(a.pairs).write_text('{"pairs": []}')
    with pytest.raises(SystemExit):
        ht.run_all(a)
