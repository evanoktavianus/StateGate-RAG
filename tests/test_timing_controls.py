"""What the controls compare, the order of a pair, the statistics of a case and the putting together of processes are pinned here."""

import json
import statistics
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from evalkit import refusal_timing as rt  # noqa: E402
from evalkit.run import GHOST  # noqa: E402


@pytest.fixture
def recorded(monkeypatch):
    """The two identifiers each case is timed with and checked with, in the order the cases are made."""
    seen = {"measure": [], "check": []}
    measure, check = rt.measure, rt.check_replies

    def m(call, doc, n, warm=50, other=GHOST, **order):
        seen["measure"].append((doc, other))
        return measure(call, doc, n, warm, other, **order)

    def c(call, doc, level, other=GHOST):
        seen["check"].append((doc, other))
        return check(call, doc, level, other)

    monkeypatch.setattr(rt, "measure", m)
    monkeypatch.setattr(rt, "check_replies", c)
    return seen


@pytest.mark.parametrize("world,control,pair", [("multistate", "same", (GHOST, GHOST)), ("multistate", "ghost2", (rt.GHOST2, GHOST))])
def test_each_control_compares_what_it_says_and_nothing_else(recorded, world, control, pair):
    rt.run(("host", "http"), 3, 1, 0, world, control)
    assert recorded["measure"] and set(recorded["measure"]) == {pair} == set(recorded["check"])


def test_the_two_identifiers_of_no_document_differ_in_length_and_the_twin_documents_are_alike():
    assert rt.GHOST2 != GHOST and len(rt.GHOST2) != len(GHOST) and rt.GHOST2 not in ("h4", rt.DECOY)
    spec, h, labels = rt.state_world("regulation_single", 0)
    n = {d: len(h.world.documents[d].timeline.entries) for d in h.world.documents}
    assert n["h4"] == n[rt.DECOY] and next(iter(h.world.documents)) == rt.DECOY
    assert h.world.state_of("h4") == h.world.state_of(rt.DECOY)


def test_without_a_control_the_hidden_document_is_against_the_identifier_of_no_document(recorded):
    rt.run(("host",), 3, 1, 0, "multistate")
    assert set(recorded["measure"]) == {("under-approval", GHOST)}


def test_the_warm_up_and_the_pairs_use_the_two_identifiers_given_and_half_the_pairs_go_each_way():
    seen = []
    rt.measure(lambda target: seen.append(target), "a", 4, warm=3, other="b", seed=7)
    pairs = [tuple(seen[i : i + 2]) for i in range(6, len(seen), 2)]
    assert seen[:6] == ["a", "b"] * 3 and sorted(pairs) == [("a", "b"), ("a", "b"), ("b", "a"), ("b", "a")]
    assert [p == ("a", "b") for p in pairs] == rt.pair_order(4, 7)


def test_a_first_request_that_is_slower_does_not_show_as_a_gap(monkeypatch):
    """On a clock the test owns (no wall time, so a loaded machine cannot change it): the first request of a pair costs 0.9 ms more than the second."""
    now = [0]
    calls = []
    monkeypatch.setattr(time, "perf_counter_ns", lambda: now[0])

    def call(target):
        n = len(calls)
        calls.append(target)
        now[0] += 1_000_000 if n % 2 == 0 else 100_000

    run = rt.measure(call, "a", 40, warm=2, other="b")
    gap = (statistics.median(run["hidden"]) - statistics.median(run["missing"])) / 1e6
    assert gap == 0  # with the order never changing the gap would be the 0.9 ms of the position


def runs_of(*pairs):
    return [{"hidden": list(h), "missing": list(m)} for h, m in pairs]


def test_the_statistics_of_a_case_are_those_of_its_runs():
    runs = runs_of(([1_000_000, 1_100_000, 5_000_000], [900_000, 950_000, 970_000]), ([2_000_000, 2_100_000, 2_200_000], [1_000_000, 1_000_000, 1_000_000]),
                   ([1_200_000, 1_300_000, 9_000_000], [1_000_000, 1_100_000, 1_200_000]))
    got = rt.summarize(runs, 3, {"hidden": "404 not_found", "missing": "404 not_found"}, 0, [1, 2, 3])
    gaps = [(1_100_000 - 950_000) / 1e6, (2_100_000 - 1_000_000) / 1e6, (1_300_000 - 1_100_000) / 1e6]
    assert got["gaps_ms"] == pytest.approx(gaps) and got["gap_ms"] == pytest.approx(statistics.median(gaps)) and got["gap_spread_ms"] == pytest.approx(max(gaps) - min(gaps))
    assert got["hidden_ms"] == pytest.approx(statistics.median([1.1, 2.1, 1.3])) and got["hidden_ms"] != pytest.approx(statistics.mean([1.1, 2.1, 1.3]))  # median of the runs' medians
    assert got["missing_ms"] == pytest.approx(statistics.median([0.95, 1.0, 1.1]))
    low, high = got["gap_ci95_ms"]
    assert low < got["gap_ms"] < high and high - low > 0.05  # runs that vary give an interval, not a point
    assert got["pids"] == [1, 2, 3] and got["repeats"] == 3 and got["n_pairs"] == 3


def test_runs_that_agree_give_a_narrow_interval_and_no_spread():
    same = runs_of(([1_100_000] * 5, [1_000_000] * 5), ([1_100_000] * 5, [1_000_000] * 5))
    got = rt.summarize(same, 5, None, 0, [1, 2])
    assert got["gap_spread_ms"] == 0 and got["gap_ci95_ms"] == pytest.approx([0.1, 0.1])


def child(gap_ns: int, pid: int, **kw):
    base = {"world": "multistate", "people": 17, "entries": {"h4": 4}, "commit": "a" * 40, "tree_clean": True, "people_arg": 0}
    case = {"n_pairs": 3, "repeats": 1, "hidden_ms": 0, "missing_ms": 0, "gap_ms": 0, "gaps_ms": [0], "gap_ci95_ms": [0, 0], "gap_spread_ms": 0, "text_reads": 0,
            "reply": {"hidden": "404 not_found", "missing": "404 not_found"}, "pids": [pid], "_runs": [{"hidden": [1_000_000 + gap_ns] * 3, "missing": [1_000_000] * 3}]}
    return {**base, "open/host/h4": case, **kw}


def test_the_processes_are_put_together_in_order_each_with_its_own_runs_and_pid():
    got = rt.combine([child(100_000, 11), child(300_000, 22), child(200_000, 33)])
    case = got["open/host/h4"]
    assert case["gaps_ms"] == pytest.approx([0.1, 0.3, 0.2]) and case["pids"] == [11, 22, 33] and case["repeats"] == 3 and "_runs" not in case
    assert got["commit"] == "a" * 40 and got["people"] == 17


@pytest.mark.parametrize("change", [{"people": 18}, {"entries": {"h4": 5}}, {"world": "large"}, {"commit": "b" * 40}, {"tree_clean": False}, {"people_arg": 3016}])
def test_a_process_that_differs_in_what_it_timed_is_refused(change):
    with pytest.raises(RuntimeError, match="differ"):
        rt.combine([child(100_000, 11), child(100_000, 22, **change)])


def test_a_process_answered_differently_or_with_other_cases_is_refused():
    odd = child(100_000, 22)
    odd["open/host/h4"]["reply"] = {"hidden": "404 not_found", "missing": "403 forbidden"}
    with pytest.raises(RuntimeError, match="answered differently"):
        rt.combine([child(100_000, 11), odd])
    more = child(100_000, 22)
    more["open/host/h50"] = more["open/host/h4"]
    with pytest.raises(RuntimeError, match="same cases"):
        rt.combine([child(100_000, 11), more])


def test_the_replies_are_checked_again_after_the_last_run():
    from docflow.interface_host import Forbidden, NotFoundHere

    calls = []

    def call(target):
        calls.append(target)
        return NotFoundHere() if len(calls) < 40 else Forbidden()  # changes after the first check and the warm-up

    with pytest.raises(RuntimeError, match="changed while the case was timed|not refused as not found"):
        rt.case(call, "doc", 5, 1, lambda: 0, "host")
    stay = lambda target: NotFoundHere()  # noqa: E731
    assert rt.case(stay, "doc", 5, 1, lambda: 0, "host")["reply"] == {"hidden": "404 not_found", "missing": "404 not_found"}


def test_the_interval_is_made_over_the_processes_so_offsets_between_them_widen_it():
    """Seven runs (processes) with the same pairs inside each and only an offset between them: the interval of the gap must be wider than for seven alike ones,
    because the processes are the outer unit that is resampled."""
    inside = [1_000_000 + 10_000 * (i % 7) for i in range(40)]
    miss = [900_000 + 10_000 * (i % 5) for i in range(40)]
    alike = [{"hidden": list(inside), "missing": list(miss)} for _ in range(7)]
    shifted = [{"hidden": [x + off for x in inside], "missing": list(miss)} for off in (0, 200_000, -150_000, 350_000, 50_000, -250_000, 120_000)]
    wa = rt.interval(alike)[1] - rt.interval(alike)[0]
    ws = rt.interval(shifted)[1] - rt.interval(shifted)[0]
    assert wa > 0.005  # alike processes still give an interval, from the pairs inside them (a point if the pairs were not resampled)
    assert ws > wa + 0.1 and ws > 0.1  # ms: the offsets are a few tenths of a ms
    low, high = rt.interval(shifted)
    gaps = [(statistics.median(r["hidden"]) - statistics.median(r["missing"])) / 1e6 for r in shifted]
    assert min(gaps) <= low or low <= statistics.median(gaps) <= high


def test_a_case_keeps_the_median_of_each_run_and_the_gap_of_each_run_is_their_difference():
    runs = runs_of(([1_000_000, 1_200_000, 9_000_000], [900_000, 950_000, 970_000]), ([2_000_000, 2_100_000, 2_200_000], [1_000_000, 1_000_000, 1_000_000]))
    got = rt.summarize(runs, 3, None, 0, [1, 2])
    assert got["hidden_runs_ms"] == pytest.approx([1.2, 2.1]) and got["missing_runs_ms"] == pytest.approx([0.95, 1.0])
    assert got["gaps_ms"] == pytest.approx([h - m for h, m in zip(got["hidden_runs_ms"], got["missing_runs_ms"])])


def test_a_child_that_lacks_a_case_the_others_have_is_refused_with_the_cause():
    lacking = child(100_000, 22)
    del lacking["open/host/h4"]
    with pytest.raises(RuntimeError, match="same cases"):
        rt.combine([child(100_000, 11), lacking])


def test_each_run_has_its_own_interval_made_of_its_own_pairs():
    wide = {"hidden": [1_000_000 + 400_000 * (i % 2) for i in range(60)], "missing": [900_000 + 5_000 * (i % 3) for i in range(60)]}
    tight = {"hidden": [1_100_000 + 1_000 * (i % 2) for i in range(60)], "missing": [1_000_000 + 1_000 * (i % 3) for i in range(60)]}
    got = rt.summarize([wide, tight], 60, None, 0, [1, 2])
    (lw, hw), (lt, ht) = got["run_ci95_ms"]
    assert lw <= got["gaps_ms"][0] <= hw and lt <= got["gaps_ms"][1] <= ht and hw - lw > ht - lt
    assert got["run_ci95_ms"][0] == rt.run_interval(wide) and len(got["run_ci95_ms"]) == 2
