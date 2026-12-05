"""The request timed by stage: it returns exactly what the untimed request returns, and its stages add up."""
import json

import pytest

from doccost_fixture import QUERIES, query_vector, tiny  # noqa: F401  (the fixture)
from evalkit.doccost import collection, pairs, run, stages


def test_the_staged_request_returns_the_plain_requests_hits(tiny):
    dsn, ns, files = tiny
    loaded = collection.load(dsn, ns, files)
    world = loaded.world
    plain, staged = stages.Plain(world, loaded.repo), stages.Staged(world, loaded.repo)
    for person in sorted(world.users)[::7]:
        for i, query in enumerate(QUERIES):
            for mode in stages.MODES:
                req = {"query": query, "vector": query_vector(i)}
                ph, pe = plain.run(mode, person, req, 5)
                sh, st = staged.run(mode, person, req, 5)
                assert stages.hit_rows(ph) == stages.hit_rows(sh)
                assert st["visible_docs"] == len(world.visible(person, for_search=True))
                for k in ("a_visible", "b_store_list", "c_keyword", "d_vector", "e_request"):
                    assert st[k] >= 0, k
                assert st["a_visible"] + st["b_store_list"] + st["c_keyword"] + st["d_vector"] <= st["e_request"]
                if mode == "keyword":
                    assert st["d_vector"] == 0
                if mode == "vector":
                    assert st["c_keyword"] == 0
                if st["visible_docs"] and mode != "keyword":
                    assert st["d_vector"] > 0


def test_a_world_with_its_decision_replaced_is_not_timed(tiny):
    dsn, ns, files = tiny
    world = collection.load(dsn, ns, files).world
    stages.check_stock_world(world)
    world.readable_version = lambda *a, **k: None
    with pytest.raises(SystemExit):
        stages.check_stock_world(world)


def test_list_and_open_are_timed_without_changing_their_answers(tiny):
    dsn, ns, files = tiny
    world = collection.load(dsn, ns, files).world
    loaded = collection.load(dsn, ns, files)
    plain, staged = stages.Plain(loaded.world, loaded.repo), stages.Staged(loaded.world, loaded.repo)
    w = loaded.world
    for person in sorted(w.users)[::9]:
        opens = w.visible(person, for_search=False)
        hidden = next((d for d in w.documents if d not in opens), None)
        first = next(iter(opens), None)
        req = {"open_doc": first, "hidden_doc": hidden, "open_version": opens.get(first), "refused_version_doc": hidden,
               "refused_version": w.documents[hidden].timeline.version if hidden else None, "query": "pajak", "vector": query_vector(0)}
        for ch in ("list", "open", "open_refused", "open_version", "open_version_refused", *stages.TOOLS):
            if not stages.available(ch, req) or first is None:
                continue
            pa, _ = plain.run(ch, person, req, 5)
            sa, st = staged.run(ch, person, req, 5)
            assert stages.answer_rows(ch, pa) == stages.answer_rows(ch, sa)
            if ch == "list":
                assert st["visible_docs"] == len(opens) == len(pa) and st["a_visible"] + st["per_document"] == st["e_request"]
                assert "visible" not in w.__dict__  # the timer is gone after the call
            elif ch in ("open", "open_version"):
                assert pa["id"] == req["open_doc"] and pa["version"] == opens[req["open_doc"]] and st["decision"] > 0
            elif ch in ("open_refused", "open_version_refused"):
                assert pa == "not found"
            elif ch in ("tool_open_refused", "tool_open_version_refused"):
                assert pa == {"error": "not_found"}
            elif ch in ("tool_open", "tool_open_version"):
                assert pa["id"] == req["open_doc"]


def test_the_pair_list_holds_every_workflow_and_third_in_every_prefix(tiny):
    dsn, ns, files = tiny
    world = collection.load(dsn, ns, files).world
    docs = list(world.documents)
    qs = {f"q{i}": {"id": f"q{i}", "doc": d, "text": "pajak", "workflow": "wa" if i % 2 else "wb"} for i, d in enumerate(docs)}
    qs["qx"] = {"id": "qx", "doc": "absent", "text": "x", "workflow": "wa"}
    ids = [*qs, "qmissing"]
    have = set(qs) - {"q3"}
    res = pairs.select(world, qs, ids, have, seed=5)
    reasons = {s["question"]: s["reason"] for s in res["skipped"]}
    assert reasons == {"qx": "its target document is not in this collection", "q3": "no stored vector", "qmissing": "not in the question set"}
    assert pairs.select(world, qs, ids, have, seed=5) == res  # fixed by the seed
    cells = {(p["workflow"], p["third"]) for p in res["pairs"]}
    assert {w for w, _ in cells} == {"wa", "wb"} and len({t for _, t in cells}) >= 2
    first = res["pairs"][:len(cells)]
    assert {(p["workflow"], p["third"]) for p in first} == cells  # the first round holds every (workflow, third) there is
    for p in res["pairs"]:
        assert world.readable_version(p["open_doc"], p["asker"], for_search=False) is not None
        assert p["hidden_doc"] is None or world.readable_version(p["hidden_doc"], p["asker"], for_search=False) is None
    assert len({(p["question"], p["asker"]) for p in res["pairs"]}) == len(res["pairs"])


def test_one_small_run_end_to_end(tiny, tmp_path, monkeypatch):
    dsn, ns, files = tiny
    world = collection.load(dsn, ns, files).world
    target = next(iter(world.documents))
    may = sorted(p for p in world.users if world.readable_version(target, p, for_search=False) is not None)
    hidden = {p: next((d for d in world.documents if world.readable_version(d, p, for_search=False) is None), None) for p in may}
    row = lambda q, p: {"question": q, "asker": p, "target": target, "open_doc": target, "hidden_doc": hidden[p], "visible_documents": 0, "workflow": "w"}
    pf = tmp_path / "pairs.json"
    pf.write_text(json.dumps({"pairs": [row("qa", may[0]), row("qb", may[-1]), row("qc", may[-1]), row("qd", may[0])]}))
    monkeypatch.setattr(pairs, "question_set", lambda: {"qa": {"text": QUERIES[0]}, "qb": {"text": QUERIES[1]}, "qc": {"text": QUERIES[2]}, "qd": {"text": QUERIES[3]}})
    monkeypatch.setattr(pairs, "vectors", lambda ids: {q: query_vector(i) for i, q in enumerate(ids) if q != "qc"})
    res = run.run(dsn, ns, str(files), str(pf), "tiny", repetitions=2, warmup=1, start=0, end=3, ref_root=str(tmp_path / "ref"), ref_prefix="dcr" + ns[3:9])
    assert res["failures"] == []
    assert res["block"] == {"start": 0, "end": 3, "list_length": 4, "rule": res["block"]["rule"]}
    assert res["pairs"]["timed"] == 2 and res["pairs"]["skipped"][0]["question"] == "qc"
    assert set(res["summary"]) == {*stages.CHANNELS, "first_calls"}
    assert res["summary"]["first_calls"]["requests"] == 2 and res["summary"]["first_calls"]["visible_find"]["n"] == 2
    assert res["provenance"]["engine"]["sha256"] and "commit" in res["provenance"]["engine"]
    for ch in stages.CHANNELS:
        m = res["summary"][ch]
        assert m["requests"] == 4 and m["staged_equals_plain"] == 4
        assert m["e_request"]["requests"] == 4 and m["e_request"]["n"] == 2 and m["e_request"]["precision"]["pairs"] == 2
    for ch in stages.TOOLS:
        assert res["summary"][ch]["tool_minus_direct"]["requests"] == 4
    for ch in stages.SEARCHES:
        m = res["summary"][ch]
        assert m["reference_equals_normal"] == 4 and "access_adds" in m and "instrumentation" in m
        assert "half_width_pct_of_normal_request" in m["access_adds"]["precision"]
    assert "decision" in res["summary"]["open"] and "per_document" in res["summary"]["list"] and "reference_request" not in res["summary"]["list"]
    assert "d_vector" not in res["summary"]["keyword"] and "c_keyword" not in res["summary"]["vector"]
    for key in ("provenance", "postgres", "collection", "load_average_before_timing", "peak_memory_kb", "started", "finished", "references", "description", "expectation"):
        assert key in res, key
    assert all(r["complete"] for r in res["references"])
    assert {row["store_statements"] for row in res["per_pair"]} == {"may be prepared"}


def test_the_commands_time_every_channel_by_default(capsys):
    from evalkit.doccost import __main__ as cli

    with pytest.raises(SystemExit):
        cli.main(["run", "--help"])
    assert ",".join(stages.CHANNELS) in capsys.readouterr().out.replace("\n", "").replace(" ", "")


def test_the_agent_search_tool_returns_the_direct_search_of_its_kind(tiny):
    dsn, ns, files = tiny
    loaded = collection.load(dsn, ns, files)
    world = loaded.world
    plain = stages.Plain(world, loaded.repo)
    pairs_of_kind = {"tool_search": "keyword", "tool_search_semantic": "vector", "tool_search_hybrid": "hybrid"}
    assert {c: stages.TOOLS[c] for c in pairs_of_kind} == pairs_of_kind
    for person in sorted(world.users)[::7]:
        for i, query in enumerate(QUERIES):
            req = {"query": query, "vector": query_vector(i)}
            for tool, direct in pairs_of_kind.items():
                got, _ = plain.run(tool, person, req, 5)
                want, _ = plain.run(direct, person, req, 5)
                assert "error" not in got, (tool, got)
                assert [(h["id"], h["version"], h["passage"]["seq"], h["score"]) for h in got["hits"]] == \
                       [(h.doc, h.version, h.passage.seq, h.score) for h in want], tool
