"""E6 helpers of the guidance analysis on a small made-up input: exact McNemar, Holm, the provider check, and the kind of a stored guidance text."""

import pytest

from evalkit.e6 import guidance as G
from evalkit.e6 import guidance_analysis as A

REP = "This regulation has been repealed. Do not present as current."


def run(cond, qid, role="reader", stop="answered", answer="a", doc="reg-1"):
    hit = {"id": doc, "version": 1, "state": "repealed", "guidance": REP if cond != "filtering" else None, "text": "t"}
    return {"key": f"{qid}|{role}|{cond}", "qid": qid, "role": role, "model": "m", "user": "u", "condition": cond, "stop_reason": stop, "answer": answer if stop in G.ANSWERED else None,
            "workflow": "regulation_single", "regulation": True, "steps": [{"tool_results": [{"name": "search", "arguments": {}, "result": {"hits": [hit]}}]}]}


def test_mcnemar_exact_and_holm():
    assert A.mcnemar_exact(5, 0) == pytest.approx(0.0625) and A.mcnemar_exact(0, 0) == 1.0 and A.mcnemar_exact(3, 3) == 1.0
    assert A.mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    adj = A.holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06]) and all(a >= p for a, p in zip(adj, [0.01, 0.04, 0.03]))


def call(key, provider="Relace", outcome="ok"):
    return {"key": key, "step": 1, "model": "m", "provider": provider if outcome == "ok" else None, "outcome": outcome}


def test_the_provider_check_fails_on_a_provider_outside_the_list_a_call_without_one_or_a_run_without_calls():
    runs = [run("filtering", "q1"), run("filtering_guidance", "q1")]
    keys = [r["key"] for r in runs]
    ok = A.check_providers(runs, [], [call(k) for k in keys] + [call(keys[0], outcome="failed")])
    assert ok["filtering / m"] == {"Relace": 1} and ok["failed_calls"] == 1                # a refused call never reached a provider: counted, not judged
    with pytest.raises(ValueError, match="served by"):
        A.check_providers(runs, [], [call(keys[0]), call(keys[0], "Other"), call(keys[1])], {"m": ["Relace"]})
    assert A.check_providers(runs, [], [call(keys[0]), call(keys[0], "Other"), call(keys[1])])["filtering / m"] == {"Relace": 1, "Other": 1}      # without a list a second provider is reported, not refused
    with pytest.raises(ValueError, match="name no provider"):
        A.check_providers(runs, [], [call(keys[0]), call(keys[1], provider="")])
    with pytest.raises(ValueError, match="no call"):
        A.check_providers(runs, [], [call(keys[0])])


def test_a_guidance_text_of_the_stored_runs_is_classed_with_the_slot_of_its_state():
    old = "This regulation has been amended; the rest is unchanged. Present both."
    new = "This regulation has been amended. The text shown is the text as enacted; the amendment is its own document. Say that it has been amended; do not present the text as the current rule."
    assert G.kind_of("regulation_single", "amended", old) == "amended" == G.kind_of("regulation_single", "amended", new)
    assert G.kind_of("regulation_single", "repealed", old) is None
