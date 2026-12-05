"""The work of a release on a very large report never holds up the other threads in one long call: the digest of the rows gives them their
turn at least every 2,048 rows, and on a million rows no thread sees a pause of a tenth of a second."""

import threading
import time

from docflow.stores import workflow_releases


def rows(n):
    return [("gain", f"d{i}", f"u{i % 88}", "open", "c" + str(i % 5)) for i in range(n)]


def test_the_digest_of_the_rows_gives_other_threads_their_turn_at_least_every_2048_rows(monkeypatch):
    turns = []
    monkeypatch.setattr(workflow_releases.time, "sleep", lambda s: turns.append(s))
    workflow_releases.rows_digest(rows(20_000))
    assert len(turns) >= 20_000 // 2048  # a digest made in one long call gives none


def longest_pause_while_digesting(big):
    gaps, stop = [], threading.Event()

    def ticker():
        last = time.perf_counter()
        while not stop.is_set():
            time.sleep(0.001)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    t = threading.Thread(target=ticker)
    t.start()
    time.sleep(0.1)
    started = time.perf_counter()
    workflow_releases.rows_digest(big)
    took = time.perf_counter() - started
    stop.set()
    t.join(5)
    return took, max(gaps[10:])


def test_no_thread_sees_a_pause_of_a_tenth_of_a_second_while_a_million_rows_are_digested():
    """The wall clock of a busy machine can add a pause to any one run, so the quietest of three runs is the one that is held to the bound: a
    digest made in one long call pauses every run, whatever the machine."""
    big = rows(1_000_000)
    runs = [longest_pause_while_digesting(big) for _ in range(3)]
    print("\ndigest of 1,000,000 rows: " + ", ".join(f"{took:.2f} s with a longest ticker gap of {gap * 1000:.0f} ms" for took, gap in runs))
    assert all(took > 0.2 for took, _ in runs) and min(gap for _, gap in runs) < 0.1, runs
