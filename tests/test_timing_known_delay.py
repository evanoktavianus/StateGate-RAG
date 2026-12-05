"""The timing code reports the gap it is given: a request that takes a known time longer on the hidden side gives a gap equal to that time, and no delay gives no gap."""

import time

import pytest

from evalkit import refusal_timing as rt
from evalkit.run import GHOST


@pytest.fixture(autouse=True)
def own_clock(monkeypatch):
    """The timer the timing code reads is the test's own: a request takes exactly the time it is given, whatever else the machine is doing."""
    monkeypatch.setattr(time, "perf_counter_ns", lambda: CLOCK[0])
    CLOCK[0] = 0


CLOCK = [0]


def spin(ns: int) -> None:
    CLOCK[0] += ns


def delayed(delay_ms: float, base_ms: float = 1.0):
    """A request that takes `base_ms`, and `delay_ms` more when it names the hidden document (anything but the identifier of no document)."""
    def call(target: str) -> None:
        spin(int((base_ms + (0 if target == GHOST else delay_ms)) * 1e6))
    return call


def test_the_same_with_the_real_clock_on_a_busy_wait_holds_within_a_loose_bound(monkeypatch):
    monkeypatch.undo()  # the real timer
    def real(target: str) -> None:
        end = time.perf_counter_ns() + int((1.0 + (0 if target == GHOST else 3.0)) * 1e6)
        while time.perf_counter_ns() < end:
            pass

    result = rt.case(real, "hidden-doc", 40, 3, lambda: 0)
    assert 1.5 < result["gap_ms"] < 4.5  # a smoke test of the real timer; the exact checks are on the test's own clock


@pytest.mark.parametrize("delay_ms", [0.3, 3.0])
def test_the_gap_is_the_delay_that_was_put_in_and_its_interval_holds_it_and_excludes_zero(delay_ms):
    result = rt.case(delayed(delay_ms), "hidden-doc", 60, 3, lambda: 0)
    low, high = result["gap_ci95_ms"]
    assert result["gap_ms"] == pytest.approx(delay_ms, abs=1e-9) and all(g == pytest.approx(delay_ms, abs=1e-9) for g in result["gaps_ms"])
    assert 0 < low and low - 1e-9 <= result["gap_ms"] <= high + 1e-9
    assert low == pytest.approx(delay_ms, abs=1e-9) and high == pytest.approx(delay_ms, abs=1e-9)  # every pair has the same delay: the interval is that point
    assert result["hidden_ms"] == pytest.approx(result["missing_ms"] + delay_ms, abs=1e-9) and result["missing_ms"] == pytest.approx(1.0, abs=1e-9)


def test_no_delay_gives_a_gap_of_zero_whose_interval_holds_zero():
    result = rt.case(delayed(0.0), "hidden-doc", 60, 3, lambda: 0)
    low, high = result["gap_ci95_ms"]
    assert result["gap_ms"] == 0 and low == 0 and high == 0


def test_the_gap_has_the_sign_of_the_side_that_is_slower():
    def slow_missing(target: str) -> None:
        spin(int((1.0 + (0.5 if target == GHOST else 0)) * 1e6))

    assert rt.case(slow_missing, "hidden-doc", 60, 3, lambda: 0)["gap_ms"] == pytest.approx(-0.5, abs=1e-9)


class Reply:
    def __init__(self, status: int, body: dict):
        self.status_code, self._body, self.text = status, body, str(body)

    def json(self):
        return self._body


def test_a_side_that_is_not_refused_as_not_found_stops_the_run_before_anything_is_timed():
    from docflow.interface_host import Forbidden, NotFoundHere

    gone = lambda target: NotFoundHere()  # noqa: E731
    assert rt.case(gone, "doc", 3, 1, lambda: 0, "host")["n_pairs"] == 3
    for bad in (None, Forbidden(), ValueError("x")):
        with pytest.raises(RuntimeError, match="not refused as not found"):
            rt.case(lambda target, b=bad: NotFoundHere() if target == GHOST else b, "doc", 3, 1, lambda: 0, "host")
        with pytest.raises(RuntimeError, match="not refused as not found"):
            rt.case(lambda target, b=bad: NotFoundHere() if target != GHOST else b, "doc", 3, 1, lambda: 0, "host")
    ok = lambda target: Reply(404, {"error": "not_found"})  # noqa: E731
    assert rt.case(ok, "doc", 3, 1, lambda: 0, "http")["n_pairs"] == 3
    for bad in (Reply(500, {"error": "boom"}), Reply(404, {"error": "forbidden"}), Reply(200, {}), None):
        for side in (GHOST, "doc"):
            with pytest.raises(RuntimeError, match="not refused as not found"):
                rt.case(lambda target, b=bad, sd=side: b if target == sd else Reply(404, {"error": "not_found"}), "doc", 3, 1, lambda: 0, "http")


def test_an_error_of_the_code_on_one_side_is_not_swallowed():
    def boom(target: str):
        if target == GHOST:
            raise TypeError("a bug")
        return None

    assert rt.refused(boom)("doc") is None  # not refused: the check refuses to time it
    with pytest.raises(TypeError):
        rt.refused(boom)(GHOST)
