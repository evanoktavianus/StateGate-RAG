"""The workflow test: generated workflow files that differ in one thing (rules per state, number of states), the test people and the
rule each fits, the checks (oracle on the same file, expected guidance over HTTP), each shown to catch a planted fault."""
import json
from types import SimpleNamespace

import pytest

from doccost_fixture import tiny  # noqa: F401  (the fixture)
from evalkit.doccost import collection, workflows as wf

DOCS = [f"d{i:03d}" for i in range(12)]


def _machine(text):
    from docflow import Machine

    return Machine.from_text(text)


@pytest.mark.parametrize("part,n", [("rules", 1), ("rules", 3), ("rules", 100), ("states", 1), ("states", 30)])
def test_the_generated_file_has_the_rules_and_states_asked_for(part, n):
    m = _machine(wf.generate(part, n, rules_per_state=10))
    states = wf.states_of(part, n)
    r = wf.rules_of(part, n, 10)
    assert sorted(m.access) == sorted(["draft", *states])
    for s in states:
        rules = m.access_rules(s)
        assert len(rules) == r
        assert [x.guidance for x in rules] == [wf.guidance_text(s, k) for k in range(1, r + 1)]
        assert all(x.who[0].kind == "same" and x.who[0].pairs == ((f"r{k}", (wf.TAG,)),) for k, x in enumerate(rules, 1))
    assert len(m.actions("draft")) == len(states)


def test_parts_differ_in_one_thing_only():
    a, b = wf.generate("rules", 10), wf.generate("rules", 30)
    assert _machine(a).access_rules("review")[:10] == _machine(b).access_rules("review")[:10]
    s3, s10 = _machine(wf.generate("states", 3)), _machine(wf.generate("states", 10))
    assert s3.access_rules("s1") == s10.access_rules("s1") and len(s10.access_rules("s10")) == 10


def test_the_test_people_fit_the_rules_they_are_meant_to():
    assert {p: wf.fits(p, 100) for p in wf.PEOPLE} == {"wf-first": (1,), "wf-middle": (50,), "wf-last": (100,), "wf-both": (1, 100), "wf-none": ()}
    assert {p: wf.expected_rule(p, 100) for p in wf.PEOPLE} == {"wf-first": 1, "wf-middle": 50, "wf-last": 100, "wf-both": 1, "wf-none": None}
    assert {p: wf.expected_rule(p, 1) for p in wf.PEOPLE} == {"wf-first": 1, "wf-middle": 1, "wf-last": 1, "wf-both": 1, "wf-none": None}


def test_every_rule_is_read_on_every_document_for_a_person_no_rule_fits():
    """No rule is left out when the rules are reduced for a person (`plan_for`): each is a term read on the document."""
    from docflow.access_control.access_policy_engine import access

    world = wf.test_world(wf.generate("rules", 100), "rules", 100, DOCS)
    rules = world.workflows[wf.NAME].access_rules("review")
    for p in wf.PEOPLE:
        plan = access.plan_for(rules, world.person(p, wf.WS))
        assert len(plan) == 100 and all(cover is not True for _, cover, _ in plan)


@pytest.mark.parametrize("part,n", [("rules", 1), ("rules", 10), ("rules", 30), ("states", 3), ("states", 10)])
def test_the_checks_pass_on_the_generated_world(tmp_path, part, n):
    text = wf.generate(part, n)
    path = tmp_path / "wftest.yml"
    path.write_text(text)
    world = wf.test_world(text, part, n, DOCS)
    assert len({len(d.timeline.entries) for d in world.documents.values()}) == 1  # equal histories
    res = wf.check_workflow(world, path, part, n)
    assert res["ok"], res["first"]
    assert res["per_person"]["wf-none"] == {"documents_found": 0, "documents_opened": 0}
    assert res["per_person"]["wf-last"] == {"documents_found": len(DOCS), "documents_opened": len(DOCS)}
    if part == "states":
        assert {d.timeline.state for d in world.documents.values()} == set(wf.states_of(part, n))


def _swapped(r):
    order = list(range(1, r + 1))
    order[0], order[-1] = order[-1], order[0]
    return order


def test_a_workflow_with_its_rule_order_swapped_is_caught(tmp_path):
    text = wf.generate("rules", 10, order=_swapped(10))
    path = tmp_path / "wftest.yml"
    path.write_text(text)
    res = wf.check_workflow(wf.test_world(text, "rules", 10, DOCS), path, "rules", 10)
    assert not res["ok"] and res["oracle_mismatches"] == 0 and res["unexpected_answers"] == len(DOCS)  # wf-both: rule 10 decides


def test_an_engine_on_another_file_than_the_oracles_is_caught(tmp_path):
    path = tmp_path / "wftest.yml"
    path.write_text(wf.generate("rules", 10))
    world = wf.test_world(wf.generate("rules", 10, order=_swapped(10)), "rules", 10, DOCS)
    res = wf.check_workflow(world, path, "rules", 10)
    assert not res["ok"] and res["oracle_mismatches"] == len(DOCS)


def test_the_http_answer_check_names_a_wrong_guidance():
    check = wf.answer_check("rules", 10)
    hit = lambda g: {"id": "wf-d1", "version": 1, "state": "review", "guidance": g, "score": 1.0, "passage": {"seq": 0, "pages": [1, 1], "text": "t"}}
    ok = SimpleNamespace(status=200, body=json.dumps({"hits": [hit(wf.guidance_text("review", 10))]}).encode())
    assert check("wf-last", "keyword", ok) is None
    assert "rule 1" in check("wf-both", "keyword", ok)
    opened = SimpleNamespace(status=200, body=json.dumps({"id": "wf-d1", "version": 1, "state": "review", "guidance": wf.guidance_text("review", 5), "passages": []}).encode())
    assert check("wf-middle", "open", opened) is None and check("wf-first", "open", opened)
    assert check("wf-none", "open", SimpleNamespace(status=404, body=b'{"error":"not_found"}')) is None


def test_the_pairs_ask_every_entry_of_every_test_person():
    x1 = {"pairs": [{"question": "q1", "asker": "a", "target": "d1", "open_doc": "d1"}, {"question": "q2", "asker": "b", "target": "d2", "open_doc": None}]}
    out = wf.pairs_for(x1, 2)["pairs"]
    assert [p["asker"] for p in out] == list(wf.PEOPLE) * 2
    assert all(p["open_doc"] == "wf-d1" for p in out[:4]) and out[4]["open_doc"] is None and out[4]["hidden_doc"] == "wf-d1"
    assert out[5]["open_doc"] == "wf-d2"


def test_a_test_collection_in_postgres_carries_the_x1_passages(tiny, tmp_path):
    from evalkit.doccost import store

    dsn, ns, files = tiny
    dst = ns[:12] + "w"
    try:
        res = wf.build_namespace(dsn, ns, dst, files, "rules", 3, tmp_path / "wfdir")
        assert res["passages_complete"] and res["passages"] > 0 and len(res["history_entries_per_document"]) == 1
        world = collection.load(dsn, dst, files).world
        src = collection.load(dsn, ns, files).world
        assert sorted(world.documents) == sorted(wf.PREFIX + d for d in src.documents)
        assert wf.check_workflow(world, tmp_path / "wfdir" / "wftest.yml", "rules", 3)["ok"]
        from docflow.document_service.retrieve import PartitionedIndex

        index = PartitionedIndex(store.open_repository(dsn, dst, files))
        d = next(iter(src.documents))
        mine = [p.content for p in index.passages_of(wf.PREFIX + d, 1)]
        theirs = [p.content for p in PartitionedIndex(store.open_repository(dsn, ns, files)).passages_of(d, src.documents[d].timeline.version)]
        assert mine == theirs and mine
        hits = index.search(theirs[0].split()[0], {wf.PREFIX + x: 1 for x in src.documents}, 5)
        assert hits
    finally:
        store.drop_namespace(store.connect(dsn), dst)


def test_person_rules_are_settled_once_and_only_the_fitting_one_is_read_per_document():
    """`person` rules: the plan for a person keeps only the rule(s) that cover them, settled for every document of the state."""
    from docflow.access_control.access_policy_engine import access

    world = wf.test_world(wf.generate("rules", 100, kind="person"), "rules", 100, DOCS, kind="person")
    rules = world.workflows[wf.NAME].access_rules("review")
    assert all(r.who[0].kind == "position" for r in rules)
    kept = {p: access.plan_for(rules, world.person(p, wf.WS)) for p in wf.PEOPLE}
    assert {p: [r.guidance for _, _, r in plan] for p, plan in kept.items()} == {
        "wf-first": [wf.guidance_text("review", 1)], "wf-middle": [wf.guidance_text("review", 50)], "wf-last": [wf.guidance_text("review", 100)],
        "wf-both": [wf.guidance_text("review", 1), wf.guidance_text("review", 100)], "wf-none": []}
    assert all(cover is True for plan in kept.values() for _, cover, _ in plan)


@pytest.mark.parametrize("n", [1, 10, 100])
def test_the_checks_pass_on_person_rules(tmp_path, n):
    text = wf.generate("rules", n, kind="person")
    path = tmp_path / "wftest.yml"
    path.write_text(text)
    res = wf.check_workflow(wf.test_world(text, "rules", n, DOCS, kind="person"), path, "rules", n)
    assert res["ok"], res["first"]
    assert res["per_person"]["wf-none"]["documents_found"] == 0 and res["per_person"]["wf-first"]["documents_found"] == len(DOCS)


def test_person_rules_with_their_order_swapped_are_caught(tmp_path):
    text = wf.generate("rules", 10, order=_swapped(10), kind="person")
    path = tmp_path / "wftest.yml"
    path.write_text(wf.generate("rules", 10, kind="person"))
    res = wf.check_workflow(wf.test_world(text, "rules", 10, DOCS, kind="person"), path, "rules", 10)
    assert not res["ok"] and res["oracle_mismatches"] == len(DOCS) and res["unexpected_answers"] == len(DOCS)


@pytest.mark.parametrize("n", [1, 10, 100])
def test_inlined_rules_are_read_on_every_document_and_the_checks_pass(tmp_path, n):
    from docflow.access_control.access_policy_engine import access

    text = wf.generate("rules", n, kind="document-inlined")
    path = tmp_path / "wftest.yml"
    path.write_text(text)
    world = wf.test_world(text, "rules", n, DOCS, kind="document-inlined")
    rules = world.workflows[wf.NAME].access_rules("review")
    assert [r.who[0].kind for r in rules] == ["assigned"] * n and [r.who[0].values for r in rules] == [(f"s{k}",) for k in range(1, n + 1)]
    for p in wf.PEOPLE:
        plan = access.plan_for(rules, world.person(p, wf.WS))
        assert len(plan) == n and all(cover is not True for _, cover, _ in plan)  # nothing settled at planning: every rule read per document
    assert set(world.documents[wf.PREFIX + DOCS[0]].timeline.assigned().get("s1")) == ({"wf-first", "wf-both"} if n > 1 else {"wf-first", "wf-middle", "wf-last", "wf-both"})
    res = wf.check_workflow(world, path, "rules", n)
    assert res["ok"], res["first"]


def test_inlined_rules_with_their_order_swapped_are_caught(tmp_path):
    path = tmp_path / "wftest.yml"
    path.write_text(wf.generate("rules", 10, kind="document-inlined"))
    world = wf.test_world(wf.generate("rules", 10, order=_swapped(10), kind="document-inlined"), "rules", 10, DOCS, kind="document-inlined")
    res = wf.check_workflow(world, path, "rules", 10)
    assert not res["ok"] and res["oracle_mismatches"] == len(DOCS)


@pytest.mark.parametrize("kind", wf.KINDS)
def test_a_plan_that_drops_the_last_rule_is_caught(tmp_path, monkeypatch, kind):
    """The timed path (World.visible with its plan) is checked against the oracle, not only the per-document decision."""
    from docflow.access_control.access_policy_engine import access

    text = wf.generate("rules", 10, kind=kind)
    path = tmp_path / "wftest.yml"
    path.write_text(text)
    world = wf.test_world(text, "rules", 10, DOCS, kind=kind)
    assert wf.check_workflow(world, path, "rules", 10)["ok"]
    inner = access.plan_for
    monkeypatch.setattr(access, "plan_for", lambda rules, person: inner(rules[:-1], person))
    res = wf.check_workflow(world, path, "rules", 10)
    assert not res["ok"] and res["visible_set_mismatches"] == 2 and res["oracle_mismatches"] == 0  # wf-last, finding and opening
    assert {m["person"] for m in res["first"] if "visible" in m} == {"wf-last"}


def test_the_http_answer_check_names_a_document_a_person_may_not_read():
    check = wf.answer_check("rules", 10)
    doc = lambda v, g: {"id": "wf-d1", "version": v, "state": "review", "guidance": g}
    listed = lambda *docs: SimpleNamespace(status=200, body=json.dumps({"documents": list(docs)}).encode())
    assert check("wf-none", "list", listed()) is None
    assert "no rule fits" in check("wf-none", "tool_list", listed(doc(1, None)))
    assert check("wf-first", "tool_list", listed(doc(1, wf.guidance_text("review", 1)))) is None
    assert "version 1" in check("wf-first", "list", listed(doc(2, wf.guidance_text("review", 1))))
    other = SimpleNamespace(status=200, body=json.dumps({"hits": [{"id": "doc-1", "version": 1, "state": "review", "guidance": wf.guidance_text("review", 1)}]}).encode())
    assert check("wf-first", "tool_search", other)
    assert check("wf-first", "tool_open", SimpleNamespace(status=200, body=b'{"error": "not_found"}')) is None


def test_the_reference_is_marked_not_run_instead_of_passed_with_nothing_checked():
    res = {"settings": {"reference": "none"}, "size_checks": {"reference_equals_normal": {"checked": 0, "failed": 0, "ok": True}, "note": "x"}}
    out = wf.mark_reference_not_run(res)
    assert out["size_checks"]["reference_equals_normal"] == {"run": False, "note": "reference: not run in this test, by design"}
    assert out["settings"]["reference"] == wf.REFERENCE_NOT_RUN
