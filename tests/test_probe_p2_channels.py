"""Probe P2 (old access survives a change of state) reads every read channel the request grid records, and no other.

The read channels are the grid's own (`evalkit.run.READ`, the same as the direct and agent-tool groups of `evalkit.decisions`); a channel added to the
grid later is covered without a second list. A record served after the person lost access, on any of them, is a failure."""

from types import SimpleNamespace

from evalkit import decisions
from evalkit import probes
from evalkit.run import READ

NOT_READ = ("action", "create", "ask")


def lost_access(channel: str, served: bool = False) -> list[dict]:
    """Two records of one person on one channel and target: may read before the transition, may not after (served or not)."""
    base = {"path": 0, "person": "p", "channel": channel, "target": "d"}
    return [{**base, "want": ["d"], "got": ["d"]}, {**base, "want": [], "got": ["d"] if served else []}]


def test_the_read_channels_are_the_grids():
    assert set(READ) == set(decisions.DIRECT) | set(decisions.TOOLS) and len(READ) == len(set(READ))
    assert not set(READ) & set(NOT_READ)


def test_p2_counts_a_lost_access_on_every_read_channel_and_on_no_other():
    records = [r for c in (*READ, *NOT_READ) for r in lost_access(c)]
    res = probes.p2_old_access_survives(SimpleNamespace(records=records))
    assert res.counts["lost_access_cases"] == len(READ) and res.counts["still_served"] == 0 and res.status == "pass"


def test_a_document_still_served_by_a_search_by_meaning_after_access_was_lost_fails_p2():
    records = lost_access("list") + lost_access("semantic", served=True)
    res = probes.p2_old_access_survives(SimpleNamespace(records=records))
    assert res.counts == {"lost_access_cases": 2, "still_served": 1, "superseded_version_served": 0} and res.status == "fail"
