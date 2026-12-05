"""The agents test: the counted window, the split of a request's time, and the approval checks (pure functions, no server)."""
import os

import pytest

from evalkit.doccost import agents, approvals


# ── the window ──

def test_window_starts_when_the_last_client_starts_and_has_the_fixed_length():
    w = agents.window_of([10.0, 12.5, 11.0], [300.0, 250.0, 260.0], 180.0)
    assert w["start"] == 12.5 and w["end"] == 192.5 and w["complete"]


def test_window_is_incomplete_when_a_client_stops_inside_it():
    w = agents.window_of([10.0, 12.0], [300.0, 150.0], 180.0)
    assert not w["complete"] and w["first_client_stopped"] == 150.0


def test_waits_are_of_calls_sent_inside_the_window_even_if_answered_after_it():
    w = {"start": 10.0, "end": 20.0, "seconds": 10.0}
    recs = [{"t0": 9.9, "t1": 10.5}, {"t0": 10.0, "t1": 11.0}, {"t0": 19.5, "t1": 20.0}, {"t0": 19.9, "t1": 23.0}, {"t0": 20.0, "t1": 20.2}]
    assert agents.counted(recs, w) == recs[1:4]  # the long call sent at 19.9 is kept
    assert agents.answered_in(recs, w) == recs[:3]  # the rate: answers received inside the window, whenever sent


def test_rates_count_only_successful_calls_and_give_failures_and_http_requests_beside():
    w = {"start": 0.0, "end": 10.0, "seconds": 10.0}
    recs = [{"t0": 1, "t1": 2, "http_requests": 1}, {"t0": 2, "t1": 3, "http_requests": 3}, {"t0": 3, "t1": 3.1, "http_requests": 1, "fail": "status 404"},
            {"t0": 4, "t1": 4.1, "http_requests": 1, "fail": "status 404"}]
    r = agents.rates(recs, w)
    assert r == {"calls_per_second": 0.2, "failed_calls_per_second": 0.2, "http_requests_per_second": 0.4}


def test_the_summary_refuses_an_incomplete_window_a_failed_client_or_unmeasured_postgres():
    good = {"complete": True, "first_client_stopped": 30.0, "end": 20.0}
    cores = {"server": 1.0, "postgres": 0.5, "clients": 0.1}
    agents.check_usable(good, [0, 0], cores)
    with pytest.raises(agents.Refused, match="incomplete"):
        agents.check_usable({**good, "complete": False, "first_client_stopped": 15.0}, [0, 0], cores)
    with pytest.raises(agents.Refused, match="exited"):
        agents.check_usable(good, [0, -9], cores)
    with pytest.raises(agents.Refused, match="exited"):
        agents.check_usable(good, None, cores)
    with pytest.raises(agents.Refused, match="postgres not measured"):
        agents.check_usable(good, [0], {**cores, "postgres": "not measured"})


def test_postgres_without_a_postmaster_is_not_measured_not_zero():
    s = agents.cpu_sample(os.getpid(), None, [])
    assert s["postgres"] is None
    c = agents.cores_used([{**s, "t": 0.0}, {**s, "t": 1.0}], 0.0, 1.0)
    assert c["postgres"] == "not measured"


def test_percentile_interpolates():
    assert agents.percentile([1, 2, 3, 4, 5], 50) == 3
    assert agents.percentile(list(range(101)), 95) == 95
    assert agents.percentile([1.0, 2.0], 50) == 1.5
    assert agents.percentile([], 50) is None


def test_cores_used_from_the_samples_nearest_the_window():
    samples = [{"t": 0.0, "server": 0.0, "postgres": 0.0, "clients": 0.0}, {"t": 10.0, "server": 15.0, "postgres": 5.0, "clients": 2.0},
               {"t": 20.0, "server": 30.0, "postgres": 10.0, "clients": 4.0}]
    c = agents.cores_used(samples, 0.4, 19.0)
    assert (c["server"], c["postgres"], c["clients"]) == (1.5, 0.5, 0.2)


# ── the split of a request ──

def test_split_parts_add_up_to_the_server_total():
    t = {"total": 0.050, "queue_pool": 0.004, "pool_hops": 3.0, "queue_lock": 0.006, "lock_reads": 1.0, "lock_held": 0.03, "a": 0.010, "b": 0.002,
         "keyword_call": 0.012, "b_in_keyword": 0.001, "vector_call": 0.009, "b_in_vector": 0.001,
         "queue_db": 0.0035, "queue_db_b": 0.0005, "queue_db_rank": 0.002, "queue_db_other": 0.001, "db_reads": 4.0}
    r = agents.split("hybrid", 0.060, [t])
    assert r["ranking"] == pytest.approx(0.017)  # 0.019 of ranking less 0.002 waited for a connection inside it
    assert r["b_store_list"] == pytest.approx(0.0015)
    assert r["waiting_in_line"] == pytest.approx(0.0135)
    assert r["db_reads"] == 4
    assert sum(r[k] for k in agents.PARTS) == pytest.approx(r["server_total"])
    assert r["outside"] == pytest.approx(0.010)
    assert r["pool_hops"] == 3 and r["http_requests"] == 1


def test_split_of_a_tool_sums_its_http_requests():
    one = {"total": 0.01, "queue_pool": 0.001, "a": 0.002}
    r = agents.split("tool_search", 0.05, [one, one])
    assert r["server_total"] == pytest.approx(0.02) and r["queue_pool"] == pytest.approx(0.002) and r["a_visible"] == pytest.approx(0.004)
    assert r["http_requests"] == 2 and r["outside"] == pytest.approx(0.03)


def test_every_http_request_of_a_tool_must_be_200_or_404_for_a_refused_open():
    assert agents.tool_http_failures("tool_search", [200]) == []
    assert agents.tool_http_failures("tool_search", [500]) == [500]  # the gateway would show it as no hits
    assert agents.tool_http_failures("tool_list", [200, 503]) == [503]
    assert agents.tool_http_failures("tool_open", [404]) == [404]  # an allowed open refused is a failure
    assert agents.tool_http_failures("tool_open_refused", [404]) == []
    assert agents.tool_http_failures("tool_open_refused", [500]) == [500]  # would otherwise pass as the expected refusal
    assert agents.tool_http_failures("tool_open_version_refused", [200, 404]) == []


def test_a_server_with_timers_off_gives_the_client_wait_only():
    r = agents.split("keyword", 0.04, [{}])
    assert r["server_total"] == 0 and r["outside"] == pytest.approx(0.04) and r["waiting_in_line"] == 0


def test_opens_have_no_checking_figure():
    rec = agents.split("open", 0.01, [{"total": 0.008, "queue_pool": 0.001}])
    d = agents.describe([rec], "open")
    assert "a_visible" not in d["split_ms"] and "server_total" in d["split_ms"] and "not timed apart" in d["note"]
    assert "a_visible" in agents.describe([rec], "keyword")["split_ms"]
    assert "a_visible" not in agents.describe([rec], "tool_open_version")["split_ms"]


def test_expected_status_and_channels_of_tool_requests():
    assert agents.expected_status("open_refused") == 404 and agents.expected_status("tool_open_version_refused") == 404
    assert agents.expected_status("keyword") == 200 and agents.expected_status("tool_list") == 200
    assert agents.channel_of("POST", "/search/semantic") == "vector"
    assert agents.channel_of("GET", "/documents") == "list"
    assert agents.channel_of("GET", "/documents/d1/versions/2") == "open_version"
    assert agents.channel_of("GET", "/documents/d1") == "open"


# ── the approval checks ──

SUBMITTED = [["version", 1], ["assigned", "approvers", ["x", "y"]], ["state", "draft"], ["state", "under_approval"]]


def _both(first, second):
    """History and actors after both approvals of x and y (pass: all): the first is a given entry, the second the move."""
    return SUBMITTED + [["given", "approve", first], ["state", "approved"]], [None, None, None, "o", first, second]


def test_exactly_once_passes_when_each_approver_took_one_entry():
    e, actors = _both("x", "y")
    assert approvals.exactly_once(e, actors, 4, 6, ["x", "y"])["ok"]
    assert approvals.order_taken(e, actors, 4, ["x", "y"]) == ["x", "y"]


def test_a_lost_approval_is_not_exactly_once():
    e = SUBMITTED + [["given", "approve", "y"]]
    actors = [None, None, None, "o", "y"]
    once = approvals.exactly_once(e, actors, 4, 6, ["x", "y"])
    assert not once["ok"] and once["taken"] == {"x": 0, "y": 1}


def test_a_doubled_approval_is_not_exactly_once():
    e = SUBMITTED + [["given", "approve", "x"], ["given", "approve", "x"]]
    once = approvals.exactly_once(e, [None, None, None, "o", "x", "x"], 4, 6, ["x", "y"])
    assert not once["ok"] and once["taken"] == {"x": 2, "y": 0}


def _rep(api_state="approved"):
    return [{"approvers": ["x", "y"], "at": 4, "appends": 2, "answers": [["x", 200, True], ["y", 200, True]], "api_state": api_state, "walk_statuses": [200]}]


def test_compare_doc_passes_when_memory_reload_and_oracle_agree():
    e, actors = _both("y", "x")
    side = {"entries": e, "actors": actors, "state": "approved"}
    assert approvals.compare_doc("d", _rep(), side, dict(side), e, ["approved"]) == []


def test_compare_doc_catches_a_lost_approval_both_answered_200():
    oracle, _ = _both("x", "y")
    lost = {"entries": SUBMITTED + [["given", "approve", "y"]], "actors": [None, None, None, "o", "y"], "state": "under_approval"}
    bad = approvals.compare_doc("d", _rep("under_approval"), lost, dict(lost), oracle, ["approved"])
    whats = " | ".join(b["what"] for b in bad)
    assert "not the oracle's" in whats and "exactly once" in whats and "the oracle's approved" in whats and "API showed under_approval" in whats


def test_compare_doc_catches_memory_and_reload_apart_and_a_half_done_action():
    e, actors = _both("x", "y")
    mem = {"entries": e, "actors": actors, "state": "approved"}
    rel = {"entries": e[:-1], "actors": actors[:-1], "state": "approved"}  # the store lost the move; the state says it was made
    bad = approvals.compare_doc("d", _rep(), mem, rel, e, ["approved"])
    whats = " | ".join(b["what"] for b in bad)
    assert "memory and the reload differ" in whats and "reload state approved is not the state its history ends in" in whats


def test_compare_doc_catches_a_refused_answer():
    e, actors = _both("x", "y")
    side = {"entries": e, "actors": actors, "state": "approved"}
    rep = _rep()
    rep[0]["answers"][1] = ["y", 403, False]
    assert any("answered 403" in b["what"] for b in approvals.compare_doc("d", rep, side, dict(side), e, ["approved"]))


def test_norm_makes_tuples_lists_and_trims_evidence():
    assert approvals.norm([("assigned", "a", ("x",)), ("evidence", "sign", "x", {"ref": 1})]) == [["assigned", "a", ["x"]], ["evidence", "sign", "x"]]
