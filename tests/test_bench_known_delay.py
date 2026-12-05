"""The bench's "access control adds" figure reports the cost it is given. With the test's own clock (time stands still unless a call moves it),
every call of the document service takes a fixed time on both sides, and a fixed delay more is put into its keyword search on the side with the check on only: the bench's overhead part must report
that delay, to the microsecond, as the extra time of the check on every channel that runs a keyword search, and nothing on any other channel.
In memory, on the simple workflow (the grid of the other workflows is the same code)."""

import time

import pytest

from docflow.document_service.service import DocumentService
from evalkit import bench

DELAY_US = 250
BASE_US = 100  # every call of the document service takes this, on both sides, so that no side takes no time at all
KEYWORD_CHANNELS = {"keyword", "tool_search"}  # the channels whose request is a keyword search (`run.Run._reads`: the direct search and the agent's search tool)
CLOCK = [0.0]


def clock_and_costs(monkeypatch, delay_us: int) -> None:
    """The test's own clock; every call of the document service a request makes takes BASE_US; the keyword search takes `delay_us` more when the check is on
    (`PairedRun._bind`: the check off puts `unrestricted` in the place of the world's own `readable_version`)."""
    monkeypatch.setattr(bench, "WORKFLOWS", ["card1_policy_analysis_simple"])
    monkeypatch.setattr(time, "perf_counter", lambda: CLOCK[0])
    CLOCK[0] = 0.0
    for name in ("list_documents", "get_document", "search", "similar", "hybrid"):
        real = getattr(DocumentService, name)

        def call(self, *a, _real=real, _name=name, **k):
            CLOCK[0] += BASE_US / 1e6
            if _name == "search" and "readable_version" not in self.world.__dict__:
                CLOCK[0] += delay_us / 1e6
            return _real(self, *a, **k)

        monkeypatch.setattr(DocumentService, name, call)


@pytest.fixture
def own_clock_and_delay(monkeypatch):
    clock_and_costs(monkeypatch, DELAY_US)


@pytest.mark.parametrize("seed", [None, "known-delay"], ids=["one side after the other", "both sides at once, seeded order"])
def test_a_known_delay_of_the_check_is_reported_as_what_access_control_adds(own_clock_and_delay, seed):
    out = bench.part_overhead(2, "memory", seed=seed)
    by = out["by_channel"]
    assert KEYWORD_CHANNELS <= set(by)
    for channel, v in by.items():
        if channel == "all" or v["same_answer_requests"] == 0:
            continue
        extra = v["extra_over_same_answers_us"]
        want = DELAY_US if channel in KEYWORD_CHANNELS else 0
        assert extra["median"] == want and extra["max"] == want, (channel, extra)
        assert v["decision_step_us"]["max"] == 0, channel  # the decision step itself took no time on this clock


def test_no_delay_reports_nothing(monkeypatch):
    clock_and_costs(monkeypatch, 0)
    out = bench.part_overhead(2, "memory", seed="known-delay")
    assert all(v["extra_over_same_answers_us"].get("max", 0) == 0 for v in out["by_channel"].values())
