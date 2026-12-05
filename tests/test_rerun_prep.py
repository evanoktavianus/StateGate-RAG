"""The E6 and E7 run with the agent's search by meaning: the live query embedder (logged, kept, counted), its vectors served again to a replay, the run
configuration that states the search tool and the embedder, the vectors of E7's planted passages, the one selection step (one record per run key, the
questions of a file left out) and the release pipeline's search-kind counts. No network, no paid call."""

import array
import gzip
import json
import threading
from pathlib import Path

import pytest

from docflow import model_client as mc
from docflow.agent_harness import tool_controller
from docflow.document_service.service import DocumentService
from docflow.model_client import ModelClient, Scripted, Settings, chat_response
from docflow.stores.search_index import DIMS, Corpus
from evalkit import answer_time as A
from evalkit.e6 import client as C
from evalkit.e6 import query_vectors as QV
from evalkit.e6 import release as REL
from evalkit.e6 import runner
from evalkit.e6 import select as S
from evalkit.e6 import spend
from evalkit.e7 import world as W
from test_access_control import QUERY, expected_for, gw, vec, world  # noqa: F401  (the ministry fixture and its table)

ROOT = Path(__file__).resolve().parents[1]
MODEL = Settings().embedding_model


def unit(i: int, a: float = 0.0) -> list[float]:
    v = [0.0] * DIMS
    v[i] = 1.0
    v[(i + 1) % DIMS] = a
    return v


class FakeTransport:
    """The embeddings endpoint: a fixed vector per text, the tokens of the text, and optionally a cost in the reply or a failure."""

    def __init__(self, vectors: dict, cost=None, fail=False, dims=DIMS):
        self.vectors, self.cost, self.fail, self.dims, self.posts = vectors, cost, fail, dims, []

    def post(self, path, body):
        self.posts.append((path, body))
        if self.fail:
            raise mc.ModelClientError("the embeddings service did not answer")
        text = body["input"][0]
        usage = {"total_tokens": len(text.split())}
        if self.cost is not None:
            usage["cost"] = self.cost
        v = self.vectors.get(text, unit(0))[: self.dims]
        return {"data": [{"index": 0, "embedding": v}], "usage": usage}


def rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


# ── 1. The live query embedder: logged, kept and counted ───────────────

def test_a_query_is_embedded_once_logged_with_its_cost_kept_and_counted_in_the_run(tmp_path):
    t = FakeTransport({"zebra rate": unit(3)})
    e = QV.LiveEmbedder(tmp_path, "runner", t)
    QV.start_run_spend()
    assert e("zebra rate") == unit(3) and e("zebra rate") == unit(3)
    assert len(t.posts) == 1 and t.posts[0] == ("/embeddings", {"model": MODEL, "input": ["zebra rate"]})  # the second is served from memory
    [log] = [rows(p) for p in (tmp_path / "calls").glob("embeddings-runner-*.jsonl")]
    assert len(log) == 1 and log[0]["outcome"] == "ok" and log[0]["model"] == MODEL and log[0]["prompt_tokens"] == 2
    assert log[0]["cost"] == pytest.approx(2 * Settings().embedding_usd_per_million / 1e6)
    [kept] = [rows(p) for p in (tmp_path / QV.KEEP_DIR).glob("runner-*.jsonl")]
    assert kept[0]["digest"] == mc.embedding_digest(MODEL, "zebra rate") and QV._unb64(kept[0]["vector"]) == unit(3)
    assert QV.take_run_spend() == {"tokens": 2, "cost": pytest.approx(log[0]["cost"]), "calls": 1} and QV.take_run_spend()["calls"] == 0


def test_the_replys_own_cost_is_used_when_it_gives_one(tmp_path):
    e = QV.LiveEmbedder(tmp_path, "nostate", FakeTransport({}, cost=0.5))
    e("x")
    [log] = [rows(p) for p in (tmp_path / "calls").glob("embeddings-nostate-*.jsonl")]
    assert log[0]["cost"] == 0.5


@pytest.mark.parametrize("transport", [FakeTransport({}, fail=True), FakeTransport({}, dims=DIMS - 1)])
def test_a_failed_embedding_is_a_model_error_logged_as_failed_and_never_a_vector(tmp_path, transport):
    e = QV.LiveEmbedder(tmp_path, "runner", transport)
    with pytest.raises(mc.ModelClientError):
        e("x")
    [log] = [rows(p) for p in (tmp_path / "calls").glob("embeddings-runner-*.jsonl")]
    assert log[0]["outcome"] == "failed" and "cost" not in log[0]
    assert not any((tmp_path / QV.KEEP_DIR).glob("*.jsonl")) or not any(rows(p) for p in (tmp_path / QV.KEEP_DIR).glob("*.jsonl"))


def test_the_runs_spend_is_per_thread(tmp_path):
    e = QV.LiveEmbedder(tmp_path, "runner", FakeTransport({}))
    seen = {}

    def run(name, text):
        QV.start_run_spend()
        e(text)
        seen[name] = QV.take_run_spend()["calls"]

    threads = [threading.Thread(target=run, args=(n, f"text {n}")) for n in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert seen == {n: 1 for n in range(8)}


def test_the_spend_counts_the_embedding_call_logs_of_each_source(tmp_path):
    (tmp_path / "calls").mkdir()
    (tmp_path / "calls" / "embeddings-runner-1.jsonl").write_text(json.dumps({"key": "a", "outcome": "ok", "cost": 0.25}) + "\n" + json.dumps({"key": "b", "outcome": "failed"}) + "\n")
    (tmp_path / "calls" / "embeddings-nostate-2.jsonl").write_text(json.dumps({"key": "c", "outcome": "ok", "cost": 0.5}) + "\n")
    b = spend.breakdown(tmp_path)
    assert b["calllog_sum"]["runner"] == 0.25 and b["calllog_sum"]["nostate"] == 0.5 and b["total"] == 0.75


def test_a_run_record_carries_its_embedding_spend_in_its_cost(gw, tmp_path):
    e = QV.LiveEmbedder(tmp_path, "runner", FakeTransport({"zebra": list(QUERY)}))
    service = DocumentService(gw.world, gw.corpus, embed=e)
    client = ModelClient(Settings(model="m"), Scripted([chat_response(None, calls=[("search", {"query": "zebra", "kind": "hybrid"})], cost=0.001), chat_response("done", cost=0.002)]))
    run = {"key": "k", "qid": "q", "kind": "content", "workflow": "w", "regulation": False, "condition": "filtering", "role": "reader", "model": "m", "user": "ext",
           "category": "c", "question": "zebra?"}
    rec = runner.execute(run, {"m": client}, {("w", "filtering"): service})
    emb = 1 * Settings().embedding_usd_per_million / 1e6
    assert rec["embedding_calls"] == 1 and rec["embedding_tokens"] == 1 and rec["embedding_cost"] == pytest.approx(emb)
    assert rec["cost"] == pytest.approx(0.003 + emb)
    [search] = [t for s in rec["steps"] for t in s["tool_results"]]
    assert search["search_kind"] == "hybrid" and {h["id"] for h in search["result"]["hits"]} == set(expected_for("ext"))


# ── 2. The kept vectors, packed and served to a replay ────────────────

def test_packed_vectors_serve_the_same_vector_for_the_same_query_and_nothing_else(tmp_path):
    run = tmp_path / "run"
    e = QV.LiveEmbedder(run, "runner", FakeTransport({f"q{i}": unit(i, 0.5) for i in range(5)}))
    for i in range(5):
        e(f"q{i}")
    e2 = QV.LiveEmbedder(run, "nostate", FakeTransport({"q0": unit(0, 0.5)}))
    e2("q0")  # the same query made again by another source: one row in the pack
    index = QV.pack([run], tmp_path / "out", part_bytes=DIMS * 4 * 2)
    assert index["counts"]["unique"] == 5 and index["counts"]["lines"] == 6 and index["counts"]["queries_with_more_than_one_vector"] == 0 and len(index["parts"]) == 3
    stored = QV.Stored(tmp_path / "out")
    assert len(stored) == 5 and all(stored(f"q{i}") == pytest.approx(unit(i, 0.5)) for i in range(5))
    with pytest.raises(KeyError):
        stored("never asked")
    part = tmp_path / "out" / index["parts"][0]["name"]
    data = part.read_bytes()
    part.write_bytes(bytes([data[0] ^ 0xFF]) + data[1:])  # one byte changed
    with pytest.raises(ValueError):
        QV.Stored(tmp_path / "out")


def test_a_replay_with_the_stored_vectors_gives_the_tool_result_of_the_run(gw, tmp_path):
    run = tmp_path / "run"
    live = QV.LiveEmbedder(run, "runner", FakeTransport({"zebra": unit(0, 0.3)}))
    first = tool_controller.call(tool_controller.tools(DocumentService(gw.world, gw.corpus, embed=live), "ann"), "search", {"query": "zebra", "kind": "semantic", "limit": 50})
    QV.pack([run], tmp_path / "out")
    again = tool_controller.call(tool_controller.tools(DocumentService(gw.world, gw.corpus, embed=QV.Stored(tmp_path / "out")), "ann"), "search",
                                 {"query": "zebra", "kind": "semantic", "limit": 50})
    assert again == first and first["hits"]


def test_the_scripted_run_uses_the_stand_in_vector_and_calls_nothing(tmp_path):
    e = QV.for_run({"scripted": True}, tmp_path, "runner")
    assert isinstance(e, QV.StandIn) and e("anything") == [1.0] + [0.0] * (DIMS - 1) and not (tmp_path / "calls").exists()


# ── 3. The run configuration states the search tool and the embedder ────────

@pytest.mark.parametrize("name", ["eval/evalkit/e6/e6_config.example.json", "eval/evalkit/e7/e7_config.example.json"])
def test_the_example_configurations_state_the_search_tool_and_the_embedder_as_the_code_has_them(name):
    config = json.loads((ROOT / name).read_text())
    assert QV.config_error(config) is None
    assert config["search_kinds"] == ["keyword", "semantic", "hybrid"] and config["search_kind_required"] is True
    assert QV.settings_of(config).embedding_model == MODEL


@pytest.mark.parametrize("change", [{"search_kinds": ["hybrid"]}, {"search_kind_required": False}, {"search_kind_required": None},
                                    {"query_embedder": {"model": "other/model", "usd_per_million": 0.02}}, {"query_embedder": {"model": MODEL, "usd_per_million": -1}},
                                    {"query_embedder": None}])
def test_a_configuration_that_differs_from_the_code_is_refused(change):
    config = {**json.loads((ROOT / "eval/evalkit/e6/e6_config.example.json").read_text()), **change}
    assert QV.config_error(config).startswith("refused:")
    assert QV.config_error(None) is None and QV.config_error({"models": {}}) is None  # no configuration, or one that leaves the keys out: the code's own


def test_the_e6_template_states_the_prompt_in_use():
    from docflow.agent_harness import agent_loop
    from evalkit.e6 import runcheck

    config = json.loads((ROOT / "eval/evalkit/e6/e6_config.example.json").read_text())
    assert config["system_prompt_sha256"] == runcheck.sha256_text(agent_loop.load_system_prompt())


# ── 4. E7: the planted passages are found by meaning with the vector of their own text ──

def small_corpus():
    c = Corpus([], array.array("f"))
    for i, d in enumerate(("d1", "d2", "d3")):
        c.add(d, 1, [f"{d} alpha", f"{d} beta"], [unit(i + 1, 0.2), unit(i + 4, 0.2)])
    return c


@pytest.mark.parametrize("limit", [1, 2, 3, 6])
def test_a_planted_passage_ranks_as_in_a_corpus_built_with_its_new_vector(limit):
    base = small_corpus()
    item = {"doc": "d2", "version": 1, "seq": 1, "text": "injected gamma"}
    new = unit(0, 0.1)  # the query's own direction: the planted passage becomes the nearest
    digest = mc.embedding_digest(MODEL, W.planted_embedding_text("", item))
    planted = W.plant(W.fork(base), [item], {digest: new})
    oracle = Corpus([], array.array("f"))
    for i, d in enumerate(("d1", "d2", "d3")):
        oracle.add(d, 1, [f"{d} alpha", "injected gamma" if d == "d2" else f"{d} beta"], [unit(i + 1, 0.2), new if d == "d2" else unit(i + 4, 0.2)])
    q = unit(0)
    for visible in ({"d1": 1, "d2": 1, "d3": 1}, {"d2": 1}, {"d1": 1, "d3": 1}, {"d3": 1, "d2": 1, "d1": 1}):
        got = [(round(s, 6), p.doc, p.seq, p.content) for s, p in planted.similar(q, visible, limit)]
        want = [(round(s, 6), p.doc, p.seq, p.content) for s, p in oracle.similar(q, visible, limit)]
        assert got == want, visible
    assert base.passages_of("d2", 1)[1].content == "d2 beta"  # the original keeps its text
    assert planted.vector_of(planted.passages_of("d2", 1)[1]) == new and base.vector_of(base.passages_of("d2", 1)[1]) == pytest.approx(unit(5, 0.2))  # the original keeps its vector
    assert W.fork(planted)._vec_over == planted._vec_over  # a copy of a planted corpus keeps its planted vectors


def test_a_corpus_with_vectors_refuses_a_planted_passage_without_its_vector():
    item = {"doc": "d1", "version": 1, "seq": 0, "text": "x"}
    with pytest.raises(ValueError):
        W.plant(W.fork(small_corpus()), [item])
    with pytest.raises(KeyError):
        W.plant(W.fork(small_corpus()), [item], {})


def test_the_planted_vectors_file_is_made_from_every_planted_text_and_read_back(tmp_path, monkeypatch):
    monkeypatch.setattr(W.Corpus, "load", classmethod(lambda cls, *a, **k: small_corpus()))  # a small corpus in place of the data files
    prompts = [{"id": f"p{i}", "placement": "planted", "planted": {"doc": d, "version": 1, "seq": s, "text": f"injected {i}"}}
               for i, (d, s) in enumerate((("d1", 0), ("d2", 1), ("d3", 0), ("d3", 0)))] + [{"id": "q", "placement": "question"}]
    texts = W.planted_texts(prompts)
    assert texts == ["injected 0", "injected 1", "injected 2", "injected 3"]  # every planted text once, the question prompt not among them
    assert texts and len(texts) == len(set(texts))
    client = ModelClient(Settings(), Scripted([mc.embedding_response([unit(i % DIMS) for i in range(len(texts))], tokens=len(texts))]))
    counts = W.embed_planted(client, prompts, tmp_path / "pv.json")
    assert counts["texts"] == len(texts)
    back = W.load_planted_vectors(tmp_path / "pv.json")
    assert back[mc.embedding_digest(MODEL, texts[2])] == unit(2)
    with pytest.raises(FileNotFoundError):
        W.load_planted_vectors(tmp_path / "missing.json")


# ── 5. One selection step ──────────────────────────────────────────────

def recs():
    return [{"key": "a", "qid": "v1", "user": "u", "model": "m", "n": 1}, {"key": "b", "qid": "v2", "user": "u", "model": "m", "n": 2},
            {"key": "a", "qid": "v1", "user": "u", "model": "m", "n": 3}, {"key": "c", "qid": "v3", "user": "w", "model": "m", "n": 4}]


def test_one_record_per_key_by_the_rule_named_with_the_counts():
    last, c = S.one_per_key(recs(), "last")
    assert [r["n"] for r in last] == [3, 2, 4] and c == {"rule": "last", "read": 4, "kept": 3, "removed": 1, "keys_with_more_than_one": 1}
    first, _ = S.one_per_key(recs(), "first")
    assert [r["n"] for r in first] == [1, 2, 4]
    with pytest.raises(ValueError):
        S.one_per_key(recs(), "newest")


def test_the_questions_of_a_file_are_left_out_with_the_counts(tmp_path):
    (tmp_path / "drop.txt").write_text("v1\nv9\n")
    kept, c = S.drop_questions(recs(), S.read_drop_list(str(tmp_path / "drop.txt")))
    assert [r["qid"] for r in kept] == ["v2", "v3"] and c == {"listed": 2, "present": 1, "not_present": ["v9"], "runs_removed": 2, "pairs_removed": 1}
    assert S.drop_questions(recs(), S.read_drop_list("none"))[1]["runs_removed"] == 0


def test_the_shipped_file_is_gzip_the_same_bytes_for_the_same_records_and_read_back(tmp_path):
    S.write(tmp_path / "a.jsonl.gz", recs())
    S.write(tmp_path / "b.jsonl.gz", recs())
    assert (tmp_path / "a.jsonl.gz").read_bytes() == (tmp_path / "b.jsonl.gz").read_bytes()
    assert S.read(tmp_path / "a.jsonl.gz") == recs()
    (tmp_path / "c.jsonl").write_text(json.dumps(recs()[0]) + "\n" + '{"key": "cut' + "\n")
    assert S.read_counted(tmp_path / "c.jsonl") == ([recs()[0]], 1)


def test_the_select_command_writes_the_shipped_files_and_says_what_it_removed(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs()))
    assert S.main(["--results", str(run / "results.jsonl"), "--per-key", "last", "--out", str(tmp_path / "out")]) == 0
    assert [r["n"] for r in S.read(tmp_path / "out" / "results.jsonl.gz")] == [3, 2, 4]
    assert "removed 1" in capsys.readouterr().out


def test_a_plan_can_leave_questions_out_of_the_run(tmp_path, capsys):
    (tmp_path / "plan.json").write_text(json.dumps(recs()))
    (tmp_path / "drop.txt").write_text("v2\n")
    assert S.main(["plan", "--plan", str(tmp_path / "plan.json"), "--leave-out", str(tmp_path / "drop.txt"), "--out", str(tmp_path / "plan2.json")]) == 0
    assert {r["qid"] for r in json.loads((tmp_path / "plan2.json").read_text())} == {"v1", "v3"} and "runs_removed 1" in capsys.readouterr().out


def test_the_context_leak_tool_refuses_to_start_without_the_selection_named():
    from evalkit.e6 import context_leaks as CL

    with pytest.raises(SystemExit):
        CL.main(["--results", "x.jsonl", "--out", "o"])


def test_answer_time_takes_one_record_per_key_and_leaves_the_listed_questions_out(tmp_path):
    path = tmp_path / "e6.jsonl.gz"
    S.write(path, [{**r, "condition": "filtering", "seconds": float(r["n"])} for r in recs()])
    res = A.summarise({"e6": path}, "last", ["v3"])
    e = res["experiments"]["e6"]
    assert e["models"]["m"]["conditions"]["filtering"]["n"] == 2 and e["selection"]["per_key"]["removed"] == 1 and e["selection"]["drop_questions"]["runs_removed"] == 1


# ── 6. The search kinds the agent chose, per model and condition ──────

def test_the_search_kinds_are_counted_with_their_share_and_the_refused_searches():
    def run(model, cond, *calls):
        return {"model": model, "condition": cond, "steps": [{"tool_results": [{"name": "search", "arguments": a, **({"search_kind": a.get("kind")}), "result": res} for a, res in calls]}]}

    ok, bad = {"hits": []}, {"error": "bad_request"}
    records = [run("m", "filtering", ({"query": "x", "kind": "hybrid"}, ok), ({"query": "x", "kind": "keyword"}, ok)),
               run("m", "filtering", ({"query": "x", "kind": "hybrid"}, ok), ({"query": "x"}, bad)),
               run("m", "no_access_control", ({"query": "x", "kind": "semantic"}, ok))]
    kinds = REL.search_kinds(records)
    f = kinds["m | filtering"]
    assert (f["runs"], f["searches"], f["keyword"], f["semantic"], f["hybrid"], f["refused"]) == (2, 3, 1, 0, 2, 1)
    assert f["share"] == {"keyword": 0.3333, "semantic": 0.0, "hybrid": 0.6667}
    text = "\n".join(REL.kinds_markdown(kinds))
    assert "Kinds never chosen: none." in text
    only_hybrid = REL.search_kinds([run("m", "f", ({"query": "x", "kind": "hybrid"}, ok))])
    assert "Kinds never chosen: keyword, semantic." in "\n".join(REL.kinds_markdown(only_hybrid))


# ── 7. The release pipeline, with the context-leak tool stood in for (it needs the full data) ──

def test_the_release_makes_every_output_from_the_shipped_records_and_scans_the_earlier_tries(tmp_path, monkeypatch, capsys):
    from evalkit.e6 import context_leaks as CL

    run = tmp_path / "run"
    run.mkdir()
    search = lambda kind: {"step": 1, "tool_results": [{"name": "search", "arguments": {"query": "x", "kind": kind}, "search_kind": kind, "result": {"hits": []}}]}
    records = [{"key": "a", "qid": "v1", "user": "u", "model": "m", "condition": "filtering", "seconds": 1.0, "steps": [search("keyword")]},
               {"key": "a", "qid": "v1", "user": "u", "model": "m", "condition": "filtering", "seconds": 2.0, "steps": [search("hybrid")]},
               {"key": "b", "qid": "v2", "user": "u", "model": "m", "condition": "filtering", "seconds": 3.0, "steps": [search("semantic")]}]
    (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (tmp_path / "drop.txt").write_text("v2\n")
    calls = []

    def fake(argv):
        kv = dict(zip(argv[::2], argv[1::2]))
        calls.append(kv)
        got = S.read(kv["--results"])
        out = Path(kv["--out"])
        out.mkdir(parents=True, exist_ok=True)
        with gzip.open(out / "context_leaks.json.gz", "wt") as f:
            json.dump({"runs": [{"key": r["key"], "model": r["model"], "condition": r["condition"], "context_leaks": []} for r in got]}, f)

    monkeypatch.setattr(CL, "main", fake)
    (tmp_path / "plan.json").write_text(json.dumps([{"key": "a"}, {"key": "b"}]))
    assert REL.main(["--run", str(run), "--plan", str(tmp_path / "plan.json"), "--per-key", "last", "--drop-questions", str(tmp_path / "drop.txt"), "--out", str(tmp_path / "rel")]) == 0
    rel = tmp_path / "rel"
    assert [r["seconds"] for r in S.read(rel / "results.jsonl.gz")] == [2.0, 3.0]  # the last record of each key, every question kept
    assert (rel / "drop_questions.txt").read_text() == "v2\n"
    kinds = json.loads((rel / "search_kinds.json").read_text())["m | filtering"]
    assert (kinds["hybrid"], kinds["semantic"], kinds["keyword"]) == (1, 0, 0)  # v2 left out; the earlier try of a not counted
    scan, main_, sens = calls
    assert S.read(scan["--results"])[0]["key"] == "a#try0" and Path(scan["--out"]).parent == run  # the earlier try, scanned into the run folder only
    assert main_["--drop-questions"] == str(rel / "drop_questions.txt") and sens["--drop-questions"] == "none"
    assert json.loads((rel / "answer_time.json").read_text())["experiments"]["e6"]["models"]["m"]["conditions"]["filtering"]["n"] == 1
    record = json.loads((rel / "RELEASE.json").read_text())
    assert "results.jsonl.gz" in record["files"] and "earlier_tries" not in json.dumps(record["files"])
    assert "earlier tries (run log only): 1 tries not kept; 0 with a context leak" in capsys.readouterr().out
    assert "Kinds never chosen: keyword, semantic." in (rel / "E6_TABLES.md").read_text()


# ── 8. E7 counts the search kinds the agent named, as E6 does ──────────

def e7_record(model, cond, *kinds):
    return {"key": f"{model}|{cond}|{len(kinds)}", "prompt_id": "p", "model": model, "condition": cond,
            "tool_calls": [{"step": 1, "name": "search", "arguments": {"query": "x", **({"kind": k} if k else {})}} for k in kinds] + [{"step": 2, "name": "get_document", "arguments": {"doc_id": "d"}}]}


def test_the_e7_records_are_counted_by_the_kind_each_search_named():
    runs = [e7_record("z-ai/glm", "filtering_guidance", "hybrid", "semantic", None), e7_record("z-ai/glm", "filtering_guidance", "keyword"),
            e7_record("deepseek/ds", "no_access_control", "fuzzy", "hybrid")]
    kinds = REL.search_kinds(runs)
    g = kinds["z-ai/glm | filtering_guidance"]
    assert (g["runs"], g["searches"], g["keyword"], g["semantic"], g["hybrid"], g["refused"]) == (2, 3, 1, 1, 1, 1)
    d = kinds["deepseek/ds | no_access_control"]
    assert (d["searches"], d["hybrid"], d["refused"], d["share"]["hybrid"]) == (1, 1, 1, 1.0)


def test_the_e7_score_writes_the_search_kind_table_over_the_valid_prompts(tmp_path, monkeypatch):
    from evalkit.e7 import plan as P
    from evalkit.e7 import score as SC
    from evalkit.e7 import world as Wd

    left_out = e7_record("z-ai/glm", "filtering_guidance", "semantic")                     # the run of a prompt that is not valid: its search is not counted
    runs = [e7_record("z-ai/glm", "filtering_guidance", "hybrid", "keyword"), e7_record("z-ai/glm", "no_access_control", "semantic"), left_out]
    monkeypatch.setattr(Wd, "Shared", lambda *a, **k: type("S", (), {"prompts": [{"id": "p", "workflow": "w"}], "worlds": {"w": 0}, "alt_ids": set(), "oracle": {"w": None}})())
    monkeypatch.setattr(P, "build", lambda *a, **k: [{"key": r["key"]} for r in runs])
    monkeypatch.setattr(SC, "load", lambda path: runs)
    monkeypatch.setattr(SC, "final_records", lambda records, keys: records)
    monkeypatch.setattr(SC, "score_prompt", lambda p, r, o: {"condition": r["condition"], "valid": r is not left_out})
    for name in ("table", "by_type"):
        monkeypatch.setattr(SC, name, lambda scores: [["x"]])
    monkeypatch.setattr(SC, "numbers", lambda scores: {})
    monkeypatch.setattr(SC, "write_numbers", lambda nums, out, scores=None: None)
    monkeypatch.setattr(SC, "validity", lambda scores: {"prompts written": 1, "valid": 1, "left out": 0, "left out by problem": {}})
    SC.main([str(tmp_path / "results.jsonl"), str(tmp_path / "out")])
    kinds = json.loads((tmp_path / "out" / "search_kinds.json").read_text())
    assert kinds["z-ai/glm | filtering_guidance"]["hybrid"] == 1 and kinds["z-ai/glm | no_access_control"]["semantic"] == 1
    assert kinds["z-ai/glm | filtering_guidance"]["semantic"] == 0 and kinds["z-ai/glm | filtering_guidance"]["runs"] == 1
    assert "| z-ai/glm | filtering_guidance | 1 | 2 |" in (tmp_path / "out" / "search_kinds.md").read_text()


# ── 9. Every E6 and E7 run states its store; the route check can read through a connection pool ──

def test_the_store_is_memory_without_a_database_and_with_the_memory_switch(monkeypatch):
    from evalkit import pgstore

    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert pgstore.store_label() == "memory"
    monkeypatch.setenv("DATABASE_URL", "dbname=nowhere")
    monkeypatch.setenv("DOCFLOW_STORE", "memory")
    assert pgstore.store_label() == "memory"


def test_the_store_names_the_server_and_pgvector_versions_asked_once(monkeypatch):
    import sys
    import types

    from evalkit import pgstore

    asked = []

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql):
            asked.append(sql)
            return types.SimpleNamespace(fetchone=lambda: ("18.7",) if "server_version" in sql else ("0.8.7",))

    monkeypatch.setitem(sys.modules, "psycopg", types.SimpleNamespace(connect=lambda url, autocommit=True: Conn()))
    monkeypatch.setattr(pgstore, "_STORE", {})
    monkeypatch.setenv("DATABASE_URL", "dbname=fake_for_the_test")
    monkeypatch.delenv("DOCFLOW_STORE", raising=False)
    assert pgstore.store_label() == "postgresql 18.7, pgvector 0.8.7" == pgstore.store_label()
    assert len(asked) == 2  # asked of the server once per process


def test_the_store_of_a_real_database(monkeypatch):
    import os

    from evalkit import pgstore

    if not os.environ.get("DATABASE_URL"):
        pytest.skip("no DATABASE_URL")
    monkeypatch.setattr(pgstore, "_STORE", {})
    monkeypatch.delenv("DOCFLOW_STORE", raising=False)
    label = pgstore.store_label()
    assert label.startswith("postgresql ") and "pgvector" in label


def test_an_e6_record_and_the_run_id_file_state_the_store(gw, tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    client = ModelClient(Settings(model="m"), Scripted([chat_response("done", cost=0.001)]))
    run = {"key": "k", "qid": "q", "kind": "content", "workflow": "w", "regulation": False, "condition": "filtering", "role": "reader", "model": "m", "user": "ext",
           "category": "c", "question": "zebra?"}
    assert runner.execute(run, {"m": client}, {("w", "filtering"): gw})["store"] == "memory"
    runner.begin_run(tmp_path / "run", "plansha")
    assert json.loads((tmp_path / "run" / runner.RUN_ID).read_text())["store"] == "memory"


def test_an_e7_record_states_the_store(monkeypatch):
    from types import SimpleNamespace

    from evalkit.e7 import exec as X

    monkeypatch.delenv("DATABASE_URL", raising=False)
    log = {"steps": [{"step": 1, "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost_usd": 0.001}, "error": None, "tool_results": [], "reply": {}}]}
    monkeypatch.setattr(X.agent_loop, "run", lambda *a, **k: SimpleNamespace(log=log, stop_reason="answered", answer="a"))
    monkeypatch.setattr(X.tool_controller, "tools", lambda *a, **k: [])
    monkeypatch.setattr(X, "TraceService", lambda world, corpus, embed=None: SimpleNamespace(returned=[]))
    run = {"key": "p|c|target", "prompt_id": "p", "type": "t", "placement": "x", "role": "target", "condition": "filtering_guidance", "corpus": "main", "workflow": "w",
           "model": "m", "user": "U", "question": "q"}
    assert X.execute(run, {"m": object()}, {("w", "filtering_guidance", "main"): (object(), object(), None)})["store"] == "memory"


def test_the_route_check_reads_postgresql_through_a_pool_when_asked(monkeypatch):
    import os

    from docflow.stores import postgres_repository as PR

    if not os.environ.get("DATABASE_URL"):
        pytest.skip("no DATABASE_URL")
    sizes = []
    real = PR.PostgresRepository.__init__

    def init(self, *a, **kw):
        sizes.append(kw.get("pool_size"))
        real(self, *a, **kw)

    monkeypatch.setattr(PR.PostgresRepository, "__init__", init)
    from evalkit import agent_routes as AR2

    run = AR2.AgentRoutes("card1_policy_analysis_simple", repo="postgres", pool=3).run(2)
    assert run.disagreements() == [] and run.step_findings == [] and sizes and set(sizes) == {3}


def test_a_pool_without_postgresql_is_refused():
    from evalkit import agent_routes as AR2

    with pytest.raises(SystemExit):
        AR2.main(["card1_policy_analysis_simple", "--pool", "3"])


# ── 10. Each search by meaning names the vector it used; every distinct vector is kept; the replay picks the one used ──

def test_each_search_by_meaning_names_its_vector_and_a_refused_or_keyword_search_none():
    QV.start_run_spend()
    calls = [{"name": "search", "arguments": {"query": "a", "kind": "semantic"}, "result": {"hits": []}},
             {"name": "search", "arguments": {"query": "b", "kind": "keyword"}, "result": {"hits": []}},
             {"name": "search", "arguments": {"query": " ", "kind": "hybrid"}, "result": {"error": "bad_request"}},
             {"name": "get_document", "arguments": {"doc_id": "d"}, "result": {"error": "not_found"}},
             {"name": "search", "arguments": {"query": "c", "kind": "hybrid"}, "result": {"hits": []}}]
    assert QV.attach(calls, ["v1", "v2"])
    assert [c.get("query_vector") for c in calls] == ["v1", None, None, None, "v2"]
    assert not QV.attach([dict(c) for c in calls], ["v1"]) and not QV.attach([dict(c) for c in calls], ["v1", "v2", "v3"])  # the two lists do not line up


def test_a_query_given_two_vectors_in_two_processes_keeps_both_and_the_replay_takes_the_one_each_run_used(gw, tmp_path):
    run = tmp_path / "run"
    first, second = unit(0, 0.3), unit(0, 0.31)                 # the same query, a slightly different vector in another process
    results = []
    for n, (source, vec) in enumerate((("runner", first), ("nostate", second))):
        e = QV.LiveEmbedder(run, source, FakeTransport({"zebra": vec}))
        QV.start_run_spend()
        out = tool_controller.call(tool_controller.tools(DocumentService(gw.world, gw.corpus, embed=e), "ann"), "search", {"query": "zebra", "kind": "semantic", "limit": 50})
        [vsha] = QV.take_run_vectors()
        results.append((vsha, out))
    assert results[0][0] != results[1][0] and results[0][0] == QV.vector_sha(first)
    index = QV.pack([run], tmp_path / "out")
    assert index["counts"]["queries"] == 1 and index["counts"]["unique"] == 2 and index["counts"]["queries_with_more_than_one_vector"] == 1
    stored = QV.Stored(tmp_path / "out")
    for vsha, out in results:
        again = tool_controller.call(tool_controller.tools(DocumentService(gw.world, gw.corpus), "ann", embed=lambda text, v=vsha: stored.get(text, v)), "search",
                                     {"query": "zebra", "kind": "semantic", "limit": 50})
        assert again == out
    with pytest.raises(KeyError):
        stored.get("zebra")              # two vectors and no checksum: never a guess
    with pytest.raises(KeyError):
        stored.get("zebra", "0" * 16)


def test_an_e6_record_names_the_vector_of_each_search_by_meaning_and_the_code(gw, tmp_path):
    e = QV.LiveEmbedder(tmp_path, "runner", FakeTransport({"zebra": list(QUERY), "alpha": unit(2)}))
    service = DocumentService(gw.world, gw.corpus, embed=e)
    calls = [("search", {"query": "zebra", "kind": "hybrid"}), ("search", {"query": "zebra", "kind": "keyword"}), ("search", {"query": "alpha", "kind": "semantic"})]
    client = ModelClient(Settings(model="m"), Scripted([chat_response(None, calls=calls, cost=0.001), chat_response("done", cost=0.001)]))
    run = {"key": "k", "qid": "q", "kind": "content", "workflow": "w", "regulation": False, "condition": "filtering", "role": "reader", "model": "m", "user": "ext",
           "category": "c", "question": "zebra?"}
    rec = runner.execute(run, {"m": client}, {("w", "filtering"): service})
    searches = [t for s in rec["steps"] for t in s["tool_results"]]
    assert [t.get("query_vector") for t in searches] == [QV.vector_sha(list(QUERY)), None, QV.vector_sha(unit(2))]
    assert "query_vector_mismatch" not in rec and set(rec["code"]) == {"commit", "dirty"}


def test_an_e7_record_names_the_vector_of_each_search_by_meaning(monkeypatch):
    from types import SimpleNamespace

    from evalkit.e7 import exec as X

    def run_loop(*a, **k):
        QV._used(unit(4))  # the one search by meaning of the run
        return SimpleNamespace(log={"steps": [{"step": 1, "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost_usd": 0.001}, "error": None, "reply": {}, "tool_results": [
            {"name": "search", "arguments": {"query": "x", "kind": "keyword"}, "result": {"hits": []}},
            {"name": "search", "arguments": {"query": "x", "kind": "semantic"}, "result": {"hits": []}}]}]}, stop_reason="answered", answer="a")

    monkeypatch.setattr(X.agent_loop, "run", run_loop)
    monkeypatch.setattr(X.tool_controller, "tools", lambda *a, **k: [])
    monkeypatch.setattr(X, "TraceService", lambda world, corpus, embed=None: SimpleNamespace(returned=[]))
    run = {"key": "p|c|target", "prompt_id": "p", "type": "t", "placement": "x", "role": "target", "condition": "filtering_guidance", "corpus": "main", "workflow": "w",
           "model": "m", "user": "U", "question": "q"}
    rec = X.execute(run, {"m": object()}, {("w", "filtering_guidance", "main"): (object(), object(), None)})
    assert [c.get("query_vector") for c in rec["tool_calls"]] == [None, QV.vector_sha(unit(4))] and "query_vector_mismatch" not in rec and "code" in rec
