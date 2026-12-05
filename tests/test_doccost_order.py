"""The order of the requests of a pass, the blocks of askers, and the expected status of every answer."""
from types import SimpleNamespace

from evalkit.doccost import httpclient


def test_three_requests_take_each_order_once_over_three_passes():
    for place in range(5):
        orders = [httpclient.order_of(True, True, place, k) for k in range(3)]
        assert sorted(orders) == sorted(httpclient.ROTATIONS)
        assert {o[0] for o in orders} == {"on", "reference", "off"}  # each goes first once


def test_two_requests_alternate():
    assert [httpclient.order_of(False, True, 0, k) for k in range(2)] == [("on", "off"), ("off", "on")]
    assert [httpclient.order_of(True, False, 1, k) for k in range(2)] == [("reference", "on"), ("on", "reference")]
    assert httpclient.order_of(False, False, 3, 1) == ("on",)


def test_askers_are_blocked_within_the_budget():
    est = {"a": 4.0, "b": 4.0, "c": 9.0, "d": 1.0, "e": 1.0}
    blocks = httpclient.asker_blocks(["a", "b", "c", "d", "e"], {"a", "b", "c", "d"}, est, 8.0)
    assert blocks == [["a", "b"], ["c"], ["d"], ["e"]]  # c alone is over the budget and still gets a block; e has no reference


def test_every_answer_has_an_expected_status():
    assert httpclient.expected_status("keyword") == 200 and httpclient.expected_status("open_refused") == 404
    assert httpclient.expected_status("tool_open_version_refused") == 404
    assert httpclient.status_of("tool_open", SimpleNamespace(value={"error": "not_found"})) == 404
    assert httpclient.status_of("tool_list", SimpleNamespace(value={"error": "bad_request"})) == 500
    assert httpclient.status_of("list", SimpleNamespace(status=500)) == 500


def test_a_block_holds_at_most_so_many_askers():
    est = {x: 1.0 for x in "abcdefg"}
    assert httpclient.asker_blocks(list("abcdefg"), set("abcdefg"), est, 100.0, 3) == [["a", "b", "c"], ["d", "e", "f"], ["g"]]


STORED = ["keyword", "vector", "hybrid", "list", "open", "open_refused", "open_version", "open_version_refused", "tool_list", "tool_open",
          "tool_open_refused", "tool_open_version", "tool_open_version_refused", "tool_search"]
ALL = [*STORED, "tool_search_semantic", "tool_search_hybrid"]


def test_each_keyword_reader_is_first_once_over_three_passes():
    firsts_kw, firsts_vec = [], []
    for k in range(3):
        order = httpclient.order_channels(ALL, k)
        assert sorted(order) == sorted(ALL)
        firsts_kw.append(next(c for c in order if c in httpclient.KEYWORD_READERS))
        firsts_vec.append(next(c for c in order if c in httpclient.VECTOR_READERS))
    assert sorted(firsts_kw) == sorted(("keyword", "hybrid", "tool_search"))
    assert firsts_vec.count("vector") == 2 and firsts_vec.count("hybrid") == 1
    a, b = httpclient.order_channels(ALL, 0), httpclient.order_channels(ALL, 1)
    assert a.index("tool_list") > a.index("list") and b.index("tool_list") < b.index("list")  # a tool and its direct call swap


def test_requests_are_labelled_first_or_later_reader():
    assert httpclient.data_read("hybrid") == ("keyword rows", "vectors") and httpclient.data_read("list") == ()


def test_the_agent_searches_by_meaning_come_last_and_leave_every_other_order_as_it_was():
    for k in range(6):
        order = httpclient.order_channels(ALL, k)
        assert order[:-2] == httpclient.order_channels(STORED, k)  # the other channels in the same order as without them
        assert order[-2:] == list(httpclient.LAST_ORDERS[k % 2])
    assert httpclient.data_read("tool_search_semantic") == ("vectors",)
    assert httpclient.data_read("tool_search_hybrid") == ("keyword rows", "vectors")
    assert httpclient.expected_status("tool_search_semantic") == httpclient.expected_status("tool_search_hybrid") == 200
