"""The HTTP test: requests to the engine's web interface on loopback servers, the server's stages in Server-Timing, the reference over
HTTP, and the checks of what a response may hold."""
import argparse
import json
from types import SimpleNamespace

import pytest

from doccost_fixture import QUERIES, query_vector, tiny  # noqa: F401  (the fixture)
from evalkit.doccost import collection, httpclient, pairs, stages


def test_the_stages_are_read_from_the_server_timing_names():
    on = SimpleNamespace(seconds=0.050)
    t = {"a": 0.010, "b": 0.002, "b_in_keyword": 0.001, "b_in_vector": 0.001, "keyword_call": 0.015, "vector_call": 0.012, "total": 0.045}
    r = httpclient.stage_record("hybrid", on, t)
    assert abs(r["c_keyword"] - 0.014) < 1e-12 and abs(r["d_vector"] - 0.011) < 1e-12
    assert abs(r["rest"] - (0.045 - 0.010 - 0.015 - 0.012)) < 1e-12 and abs(r["transport"] - 0.005) < 1e-12


def test_server_timing_is_read_in_seconds():
    t = httpclient.server_timing("a;dur=1.5000, b;dur=0.2500, total;dur=10.0")
    assert t == {"a": 0.0015, "b": 0.00025, "total": 0.01}
    assert httpclient.server_timing(None) == {}


def test_a_refusal_must_look_like_a_missing_document():
    a = SimpleNamespace(status=404, body=b'{"error":"not_found"}', headers={"content-type": "application/json", "content-length": "21", "date": "x"})
    b = SimpleNamespace(status=404, body=b'{"error":"not_found"}', headers={"content-type": "application/json", "content-length": "21", "date": "y"})
    assert httpclient.same_refusal(a, b)
    assert not httpclient.same_refusal(a, SimpleNamespace(status=403, body=b'{"error":"forbidden"}', headers=b.headers))


def test_an_answer_outside_the_visible_set_is_named():
    vis = {"find": {"d1": 2}, "open": {"d1": 2, "d2": 1}}
    hit = lambda d, v: {"id": d, "version": v, "score": 1.0, "state": "s", "guidance": None, "passage": {"seq": 0, "pages": [1, 1], "text": "t"}}
    ok = SimpleNamespace(status=200, body=json.dumps({"hits": [hit("d1", 2)]}).encode())
    leak = SimpleNamespace(status=200, body=json.dumps({"hits": [hit("d1", 1)]}).encode())
    assert httpclient.check_visible("keyword", ok, vis, {}) is None
    assert "outside" in httpclient.check_visible("keyword", leak, vis, {})
    lst = SimpleNamespace(status=200, body=json.dumps({"documents": [{"id": "d1", "version": 2}]}).encode())
    assert httpclient.check_visible("list", lst, vis, {})  # d2 is missing from the list


def test_an_idle_connection_stays_open(tiny, tmp_path):
    """The client keeps one connection per server and leaves it idle while a reference is built: the server must not close it."""
    import time

    dsn, ns, files = tiny
    run = tmp_path / "run"
    port = 18200 + (hash(ns) % 500) * 4
    proc, info = httpclient.start_server(["--role", "normal", "--timers", "off", "--dsn", dsn, "--namespace", ns, "--files", str(files)], run, port, tmp_path / "s.log")
    try:
        c = httpclient.Conn(port)
        who = sorted(info["tokens"])[0]
        assert c.call("GET", "/documents", info["tokens"][who]).status == 200
        time.sleep(7)  # beyond the 5 s a server keeps an idle connection by default
        assert c.call("GET", "/documents", info["tokens"][who]).status == 200
        c.close()
    finally:
        httpclient.stop_server(proc)


def test_one_small_run_over_http(tiny, tmp_path, monkeypatch):
    dsn, ns, files = tiny
    world = collection.load(dsn, ns, files).world
    target = next(iter(world.documents))
    may = sorted(p for p in world.users if world.readable_version(target, p, for_search=False) is not None)
    hidden = {p: next((d for d in world.documents if world.readable_version(d, p, for_search=False) is None), None) for p in may}
    row = lambda q, p: {"question": q, "asker": p, "target": target, "open_doc": target, "hidden_doc": hidden[p], "visible_documents": 0, "workflow": "w"}
    pf = tmp_path / "pairs.json"
    pf.write_text(json.dumps({"pairs": [row("qa", may[0]), row("qb", may[-1])]}))
    monkeypatch.setattr(pairs, "question_set", lambda: {"qa": {"text": QUERIES[0]}, "qb": {"text": QUERIES[1]}})
    monkeypatch.setattr(pairs, "vectors", lambda ids: {q: query_vector(i) for i, q in enumerate(ids)})
    ap = argparse.ArgumentParser()
    httpclient.add_arguments(ap)
    port = 18700 + (hash(ns) % 500) * 4
    a = ap.parse_args(["--dsn", dsn, "--namespace", ns, "--files", str(files), "--pairs", str(pf), "--size", "tiny", "--repetitions", "2",
                       "--port", str(port), "--run-dir", str(tmp_path / "run"), "--ref-root", str(tmp_path / "ref"), "--ref-prefix", "dch" + ns[3:9], "--out", str(tmp_path / "x.json")])
    res = httpclient.http_run(a)
    assert res["failures"] == [], res["failures"][:3]
    # the same result made again from the records the run wrote as it went
    from evalkit.doccost import records
    again = httpclient.finish(records.load(tmp_path / "x.json.records.jsonl"))
    assert again["summary"] == res["summary"] and again["size_checks"] == res["size_checks"]
    assert res["pairs"]["timed"] == 2
    for ch in stages.CHANNELS:
        m = res["summary"][ch]
        assert m["requests"] == 4 and m["staged_equals_plain"] == 4, ch
    for ch in stages.SEARCHES:
        m = res["summary"][ch]
        assert m["reference_equals_normal"] == 4
        for k in ("a_visible", "b_store_list", "server_total", "transport", "access_adds", "access_adds_checking", "access_adds_enforcing"):
            assert k in m, (ch, k)
        assert m["a_visible"]["median"] > 0 and m["transport"]["median"] > 0
        ranking = [k for k in ("c_keyword", "d_vector") if k in m]
        assert ranking and all(m[k]["min"] > 0 for k in ranking), ch  # the ranking stages are read from the server's header
        assert m["rest"]["median"] < m["server_total"]["median"] / 2
    assert res["summary"]["list"]["a_visible"]["median"] > 0
    assert all(r.get("refusal_indistinguishable") in (True, None) for r in res["per_pair"])
    assert all(r["complete"] for r in res["references"])
    for row in res["per_pair"]:  # in every pass, the first keyword reader of a question is labelled first; the others later
        for k in range(2):
            kw = [(r["channel_position"], r["first_reader"]) for c in ("keyword", "hybrid", "tool_search") for r in row["channels"][c] if r["pass"] == k]
            assert kw and min(kw)[1] is True
    assert "e_request_first_reader" in res["summary"]["keyword"] or "e_request_later_reader" in res["summary"]["keyword"]
    blocks = res["blocks"]
    assert blocks and all(b["memory_before"]["on"]["rss_kb"] > 0 and b["memory_after"]["on"]["peak_kb"] > 0 for b in blocks)
    assert blocks[0]["blocks_normal_tables"]["hit"] > 0 and blocks[0]["checkpoint_seconds"] >= 0
    sc = res["size_checks"]
    assert sc["answers_within_visible_set"]["checked"] > 0 and sc["answers_within_visible_set"]["failed"] == 0
    assert sc["reference_equals_normal"]["failed"] == 0 and sc["oracle_on_originals"]["checked"] > 0 and sc["oracle_on_originals"]["ok"]
    assert res["memory"]["data fitted in memory"] in ("yes", "no") and res["buffers_timed_part"]["blocks_hit"] > 0
    assert res["collection"]["versions"] > 0 and all(r["visible_passages_here"] > 0 for r in res["per_pair"])
    assert set(res["plans"]) == {"fewest", "most"} and all(st["plan"] for st in res["plans"]["most"]["statements"])
    m = res["summary"]["keyword"]
    assert m["access_adds"]["pairs"] == 2 and m["access_adds"]["askers"] == 2 and m["access_adds"]["requests"] == 4
    for row in res["per_pair"]:  # the passes: one record per timed pass, the reference first in every other one
        reps = row["channels"]["keyword"]
        assert [r["pass"] for r in reps] == [0, 1] and len({r["order"] for r in reps}) == 2  # the order turns from pass to pass
    assert res["servers"]["on"]["opened"].startswith("world_store.open_world")
    assert "both sides" not in res["description"] or "HTTP" in res["description"]


def test_a_run_with_a_reference_for_one_asker_only(tiny, tmp_path, monkeypatch):
    dsn, ns, files = tiny
    world = collection.load(dsn, ns, files).world
    target = next(iter(world.documents))
    may = sorted(p for p in world.users if world.readable_version(target, p, for_search=False) is not None)
    row = lambda q, p: {"question": q, "asker": p, "target": target, "open_doc": target, "hidden_doc": None, "visible_documents": 0, "workflow": "w"}
    pf = tmp_path / "pairs.json"
    pf.write_text(json.dumps({"pairs": [row("qa", may[0]), row("qb", may[-1])]}))
    monkeypatch.setattr(pairs, "question_set", lambda: {"qa": {"text": QUERIES[0]}, "qb": {"text": QUERIES[1]}})
    monkeypatch.setattr(pairs, "vectors", lambda ids: {q: query_vector(i) for i, q in enumerate(ids)})
    ap = argparse.ArgumentParser()
    httpclient.add_arguments(ap)
    port = 19300 + (hash(ns) % 500) * 4
    a = ap.parse_args(["--dsn", dsn, "--namespace", ns, "--files", str(files), "--pairs", str(pf), "--size", "tiny", "--repetitions", "2", "--channels", "keyword,list",
                       "--reference-askers", "1", "--port", str(port), "--run-dir", str(tmp_path / "run"), "--ref-root", str(tmp_path / "ref"),
                       "--ref-prefix", "dcq" + ns[3:9], "--out", str(tmp_path / "y.json")])
    res = httpclient.http_run(a)
    assert res["failures"] == []
    m = res["summary"]["keyword"]
    assert m["e_request"]["pairs"] == 2 and m["access_adds"]["pairs"] == 1 and m["requests_with_reference"] == 2


def test_a_server_that_cannot_start_leaves_a_result_naming_it(tiny, tmp_path, monkeypatch):
    dsn, ns, files = tiny
    world = collection.load(dsn, ns, files).world
    target = next(iter(world.documents))
    may = sorted(p for p in world.users if world.readable_version(target, p, for_search=False) is not None)
    pf = tmp_path / "pairs.json"
    pf.write_text(json.dumps({"pairs": [{"question": "qa", "asker": may[0], "target": target, "open_doc": target, "hidden_doc": None, "visible_documents": 0, "workflow": "w"}]}))
    monkeypatch.setattr(pairs, "question_set", lambda: {"qa": {"text": QUERIES[0]}})
    monkeypatch.setattr(pairs, "vectors", lambda ids: {q: query_vector(i) for i, q in enumerate(ids)})
    real = httpclient.start_server

    def failing(args, *rest, **kw):
        if "reference" in args:
            raise RuntimeError("the server on port 1 stopped before it was ready (see log)")
        return real(args, *rest, **kw)

    monkeypatch.setattr(httpclient, "start_server", failing)
    ap = argparse.ArgumentParser()
    httpclient.add_arguments(ap)
    port = 19700 + (hash(ns) % 300) * 4
    a = ap.parse_args(["--dsn", dsn, "--namespace", ns, "--files", str(files), "--pairs", str(pf), "--size", "tiny", "--repetitions", "1", "--channels", "keyword",
                       "--port", str(port), "--run-dir", str(tmp_path / "run"), "--ref-root", str(tmp_path / "ref"), "--ref-prefix", "dcf" + ns[3:9],
                       "--out", str(tmp_path / "z.json")])
    res = httpclient.http_run(a)
    assert any(f["what"] == "the client stopped" and "stopped before it was ready" in f["error"] for f in res["failures"])
    assert (tmp_path / "z.json.records.jsonl").exists()


def three_askers_run(tiny, tmp_path, monkeypatch, out_name, extra=()):
    dsn, ns, files = tiny
    world = collection.load(dsn, ns, files).world
    target = next(iter(world.documents))
    may = sorted(p for p in world.users if world.readable_version(target, p, for_search=False) is not None)[:3]
    pf = tmp_path / "pairs3.json"
    pf.write_text(json.dumps({"pairs": [{"question": f"q{i}", "asker": p, "target": target, "open_doc": target, "hidden_doc": None,
                                         "visible_documents": 0, "workflow": "w"} for i, p in enumerate(may)]}))
    monkeypatch.setattr(pairs, "question_set", lambda: {f"q{i}": {"text": QUERIES[i]} for i in range(3)})
    monkeypatch.setattr(pairs, "vectors", lambda ids: {q: query_vector(i) for i, q in enumerate(ids)})
    ap = argparse.ArgumentParser()
    httpclient.add_arguments(ap)
    port = 20100 + (hash(ns + out_name) % 300) * 4
    return ap.parse_args(["--dsn", dsn, "--namespace", ns, "--files", str(files), "--pairs", str(pf), "--size", "tiny", "--repetitions", "2",
                          "--channels", "keyword,list", "--ref-block-askers", "1", "--port", str(port), "--run-dir", str(tmp_path / ("run" + out_name)),
                          "--ref-root", str(tmp_path / "ref"), "--ref-prefix", "dcr" + ns[3:7] + out_name[:1], "--heartbeat-seconds", "1",
                          "--out", str(tmp_path / out_name), *extra])


def structure(res):
    return {"pairs": [(r["question"], r["asker"], {c: [(x["pass"], x["block"]) for x in v] for c, v in sorted(r["channels"].items())}) for r in res["per_pair"]],
            "blocks": [b["block"] for b in res["blocks"]], "summary": {c: m["e_request"]["pairs"] for c, m in res["summary"].items() if "e_request" in m},
            "requests": {c: m["requests"] for c, m in res["summary"].items() if "requests" in m}}


def test_a_stopped_run_resumes_from_its_records(tiny, tmp_path, monkeypatch, capsys):
    whole = httpclient.http_run(three_askers_run(tiny, tmp_path, monkeypatch, "whole.json"))
    assert whole["failures"] == [] and [b["block"] for b in whole["blocks"]] == [0, 1, 2]
    assert "HEARTBEAT" in capsys.readouterr().err
    # a run that stops inside block 1, after some of its requests
    real = httpclient.stage_record
    calls = {"n": 0}

    def stopping(*args, **kw):
        calls["n"] += 1
        if calls["n"] == 7:  # block 0 has 2 channels x 2 passes = 4 requests; the 7th is inside block 1
            raise RuntimeError("stopped")
        return real(*args, **kw)

    monkeypatch.setattr(httpclient, "stage_record", stopping)
    a = three_askers_run(tiny, tmp_path, monkeypatch, "part.json")
    part = httpclient.http_run(a)
    assert any(f["what"] == "the client stopped" for f in part["failures"]) and [b["block"] for b in part["blocks"]] == [0]
    monkeypatch.setattr(httpclient, "stage_record", real)
    a.resume = True
    resumed = httpclient.http_run(a)
    assert resumed["resumed"][0]["complete_blocks"] == [0]
    assert structure(resumed) == structure(whole)
    assert not [f for f in resumed["failures"] if f["what"] != "the client stopped"]


def test_the_reference_is_timed_in_its_settled_state(tiny, tmp_path, monkeypatch):
    """Each reference asker has a database session of its own, whose statements are planned afresh on their first runs: the settling
    searches bring every statement the searches run past them before the warm-up; without them they are not."""
    dsn, ns, files = tiny
    world = collection.load(dsn, ns, files).world
    target = next(iter(world.documents))
    may = sorted(p for p in world.users if world.readable_version(target, p, for_search=False) is not None)
    row = lambda q, p: {"question": q, "asker": p, "target": target, "open_doc": target, "hidden_doc": None, "visible_documents": 0, "workflow": "w"}
    pf = tmp_path / "pairs.json"
    pf.write_text(json.dumps({"pairs": [row("qa", may[0]), row("qb", may[-1])]}))
    monkeypatch.setattr(pairs, "question_set", lambda: {"qa": {"text": QUERIES[0]}, "qb": {"text": QUERIES[1]}})
    monkeypatch.setattr(pairs, "vectors", lambda ids: {q: query_vector(i) for i, q in enumerate(ids)})
    ap = argparse.ArgumentParser()
    httpclient.add_arguments(ap)
    out = {}
    for settle, base in ((6, 19500), (0, 19700)):
        port = base + (hash(ns) % 50) * 4
        a = ap.parse_args(["--dsn", dsn, "--namespace", ns, "--files", str(files), "--pairs", str(pf), "--size", "tiny", "--repetitions", "3",
                           "--channels", "keyword,vector,hybrid", "--reference-settle", str(settle), "--port", str(port),
                           "--run-dir", str(tmp_path / f"run{settle}"), "--ref-root", str(tmp_path / f"ref{settle}"),
                           "--ref-prefix", f"dcs{settle}" + ns[3:8], "--out", str(tmp_path / f"s{settle}.json")])
        out[settle] = httpclient.http_run(a)
    res = out[6]
    assert res["failures"] == [], res["failures"][:3]
    assert res["settings"]["reference_settle"] == 6
    for b in res["blocks"]:
        st = b["reference_settle"]
        assert st["settled"] and st["requests"] > 0 and st["plans"]["statements"] > 0 and st["plans"]["fewest_runs"] >= httpclient.SETTLED_RUNS
        assert b["plans_before_timed"]["reference"]["below_settled_runs"] == 0
        assert b["plans_before_timed"]["normal"]["statements"] > 0
    for b, b0 in zip(res["blocks"], out[0]["blocks"]):  # one warm-up pass alone leaves the reference statements in their first plans
        u, s = b0["plans_before_timed"]["reference"], b["plans_before_timed"]["reference"]
        assert u["below_settled_runs"] > 0 or u["statements"] < s["statements"], (u, s)
        assert "reference_settle" in b0 and b0["reference_settle"]["settled"] is None
    for ch in ("keyword", "vector", "hybrid"):  # each side's ranking reported per timed pass
        m = res["summary"][ch]
        assert all(f"{side}_ranking_pass{k}" in m for k in range(3) for side in ("normal", "reference")), ch


def test_a_history_run_over_http_has_no_reference_by_design(tiny, tmp_path, monkeypatch):
    dsn, ns, files = tiny
    world = collection.load(dsn, ns, files).world
    target = next(iter(world.documents))
    may = sorted(p for p in world.users if world.readable_version(target, p, for_search=False) is not None)
    row = lambda q, p: {"question": q, "asker": p, "target": target, "open_doc": target, "hidden_doc": None, "visible_documents": 0, "workflow": "w"}
    pf = tmp_path / "pairs.json"
    pf.write_text(json.dumps({"pairs": [row("qa", may[0]), row("qb", may[-1])]}))
    monkeypatch.setattr(pairs, "question_set", lambda: {"qa": {"text": QUERIES[0]}, "qb": {"text": QUERIES[1]}})
    monkeypatch.setattr(pairs, "vectors", lambda ids: {q: query_vector(i) for i, q in enumerate(ids)})
    ap = argparse.ArgumentParser()
    httpclient.add_arguments(ap)
    port = 19900 + (hash(ns) % 50) * 4
    a = ap.parse_args(["--test", "histories", "--multiplier", "3", "--dsn", dsn, "--namespace", ns, "--files", str(files), "--pairs", str(pf), "--size", "h3",
                       "--repetitions", "1", "--off-side", "no", "--port", str(port), "--run-dir", str(tmp_path / "run"), "--out", str(tmp_path / "h.json")])
    res = httpclient.http_run(a)
    assert res["failures"] == [], res["failures"][:3]
    assert res["settings"]["reference"] == "none"
    assert res["size_checks"]["reference_equals_normal"] == {"not_run": "reference: not run in this test, by design"}
    assert all("reference_request" not in r for row in res["per_pair"] for rs in row["channels"].values() for r in rs)
    assert res["checks"]["same_access"]["ok"]
    h = res["histories"]
    assert h["multiplier"] == 3 and set(h["entries"]) >= {"mean", "median", "min", "max", "p10", "p25", "p75", "p90"}
    assert sum(h["lengthened"].values()) + sum(h["unchanged"].values()) == len(world.documents)


def test_both_servers_settled_with_room_for_every_statement(tiny, tmp_path, monkeypatch):
    """With room for every prepared statement and the normal servers settled too, no statement either side runs in the timed passes
    is still in its first plans."""
    dsn, ns, files = tiny
    world = collection.load(dsn, ns, files).world
    target = next(iter(world.documents))
    may = sorted(p for p in world.users if world.readable_version(target, p, for_search=False) is not None)
    row = lambda q, p: {"question": q, "asker": p, "target": target, "open_doc": target, "hidden_doc": None, "visible_documents": 0, "workflow": "w"}
    pf = tmp_path / "pairs.json"
    pf.write_text(json.dumps({"pairs": [row("qa", may[0]), row("qb", may[-1])]}))
    monkeypatch.setattr(pairs, "question_set", lambda: {"qa": {"text": QUERIES[0]}, "qb": {"text": QUERIES[1]}})
    monkeypatch.setattr(pairs, "vectors", lambda ids: {q: query_vector(i) for i, q in enumerate(ids)})
    ap = argparse.ArgumentParser()
    httpclient.add_arguments(ap)
    port = 20100 + (hash(ns) % 50) * 4
    a = ap.parse_args(["--dsn", dsn, "--namespace", ns, "--files", str(files), "--pairs", str(pf), "--size", "tiny", "--repetitions", "2",
                       "--channels", "keyword,vector,hybrid", "--normal-settle", "6", "--prepared-max", "5000", "--port", str(port),
                       "--run-dir", str(tmp_path / "run"), "--ref-root", str(tmp_path / "ref"), "--ref-prefix", "dcn" + ns[3:9], "--out", str(tmp_path / "n.json")])
    res = httpclient.http_run(a)
    assert res["failures"] == [], res["failures"][:3]
    assert res["settings"]["normal_settle"] == 6 and res["settings"]["prepared_max"] == 5000 and res["servers"]["on"]["prepared_max"] == 5000
    assert res["server_settings"] == {"reference_settle": 6, "normal_settle": 6, "prepared_max": 5000, "note": httpclient.CACHE_NOTE}
    from evalkit.doccost import join
    (tmp_path / "n.json").write_text(json.dumps(res, default=str))
    md = join.markdown(join.join([str(tmp_path / "n.json")]))
    assert "tiny: reference 6, normal 6, statements kept 5000" in md and httpclient.CACHE_NOTE in md
    assert httpclient.server_settings({}) == {"reference_settle": 0, "normal_settle": 0, "prepared_max": "driver default (100)"}
    for b in res["blocks"]:
        assert b["normal_settle"]["settled"] and b["off_settle"]["settled"] and b["reference_settle"]["settled"]
        for side in ("normal", "reference"):
            assert b["plans_before_timed"][side]["below_settled_runs"] == 0, (side, b["plans_before_timed"])
            assert b["plans_after_timed"][side]["below_settled_runs"] == 0, (side, b["plans_after_timed"])


def test_ranked_rows_kept_and_an_existing_namespace_as_the_reference(tiny, tmp_path, monkeypatch):
    """--keep-rows writes each search's ranked rows; --reference-namespace points every reference asker at an existing namespace,
    searched whole: nothing is built, nothing is dropped, and its answers are not held to the normal ones."""
    from evalkit.doccost import store

    dsn, ns, files = tiny
    world = collection.load(dsn, ns, files).world
    target = next(iter(world.documents))
    may = sorted(p for p in world.users if world.readable_version(target, p, for_search=False) is not None)
    row = lambda q, p: {"question": q, "asker": p, "target": target, "open_doc": target, "hidden_doc": None, "visible_documents": 0, "workflow": "w"}
    pf = tmp_path / "pairs.json"
    pf.write_text(json.dumps({"pairs": [row("qa", may[0]), row("qb", may[-1])]}))
    monkeypatch.setattr(pairs, "question_set", lambda: {"qa": {"text": QUERIES[0]}, "qb": {"text": QUERIES[1]}})
    monkeypatch.setattr(pairs, "vectors", lambda ids: {q: query_vector(i) for i, q in enumerate(ids)})
    ap = argparse.ArgumentParser()
    httpclient.add_arguments(ap)
    port = 20300 + (hash(ns) % 50) * 4
    a = ap.parse_args(["--dsn", dsn, "--namespace", ns, "--files", str(files), "--pairs", str(pf), "--size", "tiny", "--repetitions", "1", "--warmup", "0",
                       "--channels", "keyword,vector,hybrid", "--reference-settle", "0", "--off-side", "no", "--limit", "10", "--keep-rows",
                       "--reference-namespace", ns, "--reference-files", str(files), "--port", str(port),
                       "--run-dir", str(tmp_path / "run"), "--ref-root", str(tmp_path / "ref"), "--out", str(tmp_path / "k.json")])
    res = httpclient.http_run(a)
    assert res["failures"] == [], res["failures"][:3]
    assert res["settings"]["keep_rows"] and res["settings"]["reference_namespace"] == ns
    for r in res["per_pair"]:
        assert r["target_find_version"] == world.visible(r["asker"], for_search=True).get(target)
        for ch in ("keyword", "vector", "hybrid"):
            rec = r["channels"][ch][0]
            assert rec["rows"] and rec["reference_rows"] is not None and rec["reference_namespace"] == ns
            assert all(len(x) == 4 for x in rec["rows"]) and "reference_equals_normal" not in rec
            vis = world.visible(r["asker"], for_search=True)
            assert all(vis.get(d) == v for d, v, _, _ in rec["rows"])  # the normal answer holds only what the asker may find
    conn = store.connect(dsn)
    assert store.namespace_schemas(conn, ns)  # the namespace searched as the reference is still there
    conn.close()
    assert res["size_checks"]["reference_equals_normal"] == {"not_run": f"reference: the whole namespace {ns}, not compared with the normal answers"}
