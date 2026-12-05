"""`evalkit.answer_time`: agent answer time per model and condition from the E6 and E7 run logs (median, nearest-rank p95, n), labelled as including the
remote model's time, never pooled over models, with no comparison between conditions."""

import gzip
import json

from evalkit import answer_time as A

M, Q = "z-ai/m", "qwen/q"


def write(path, rows):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_median_p95_and_n_per_model_and_condition_with_skipped_records(tmp_path):
    rows = [{"model": M, "condition": "stategate", "seconds": float(s), "stop_reason": "answer"} for s in range(1, 21)]
    rows += [{"model": M, "condition": "baseline", "seconds": 4.0, "stop_reason": "step_limit"}, {"model": M, "condition": "baseline", "seconds": 2.0, "stop_reason": "answer"}]
    rows += [{"model": M, "condition": "stategate"}, {"model": M, "seconds": 3.0}, {"model": M, "condition": "x", "seconds": "3"}, {"model": M, "condition": "x", "seconds": True},
             {"condition": "stategate", "seconds": 1.0}]
    e6, e7 = tmp_path / "e6.jsonl", tmp_path / "e7.jsonl.gz"
    write(e6, rows)
    write(e7, [{"model": M, "condition": "official", "seconds": 7.5, "stop_reason": "answer"}])
    res = A.summarise({"e6": e6, "e7": e7})
    c = res["experiments"]["e6"]["models"][M]["conditions"]
    assert c["stategate"] == {"n": 20, "median_s": 10.5, "p95_s": 19.0, "by_stop_reason": {"answer": 20}}
    assert c["baseline"]["n"] == 2 and c["baseline"]["median_s"] == 3.0 and c["baseline"]["p95_s"] == 4.0
    assert c["baseline"]["by_stop_reason"] == {"answer": 1, "step_limit": 1}
    assert res["experiments"]["e6"]["skipped"] == 5 and "x" not in c
    assert res["experiments"]["e7"]["models"][M]["conditions"]["official"]["n"] == 1


def test_planted_a_second_model_under_two_conditions_only_is_its_own_rows_never_pooled(tmp_path):
    rows = [{"model": M, "condition": c, "seconds": 10.0} for c in ("filtering", "filtering_guidance", "no_access_control") for _ in range(4)]
    rows += [{"model": Q, "condition": c, "seconds": 100.0} for c in ("filtering_guidance", "no_access_control") for _ in range(2)]  # no filtering, as in the committed run
    e6 = tmp_path / "e6.jsonl"
    write(e6, rows)
    res = A.summarise({"e6": e6})
    models = res["experiments"]["e6"]["models"]
    assert set(models[M]["conditions"]) == {"filtering", "filtering_guidance", "no_access_control"}
    assert set(models[Q]["conditions"]) == {"filtering_guidance", "no_access_control"}
    for c in ("filtering", "filtering_guidance", "no_access_control"):  # the main model's figures do not take in the second model's runs
        assert models[M]["conditions"][c] == {"n": 4, "median_s": 10.0, "p95_s": 10.0, "by_stop_reason": {"None": 4}}
    assert models[Q]["conditions"]["filtering_guidance"]["median_s"] == 100.0 and models[Q]["conditions"]["filtering_guidance"]["n"] == 2
    md = A.markdown(res)
    assert f"| {Q} | filtering_guidance | 2 | 100.0 | 100.0 |" in md and f"| {Q} | filtering |" not in md


def test_the_output_says_the_time_includes_the_model_and_compares_no_conditions(tmp_path):
    e6 = tmp_path / "e6.jsonl"
    write(e6, [{"model": M, "condition": a, "seconds": 1.0} for a in ("a", "b")])
    res = A.summarise({"e6": e6})
    assert "including the remote model's time" in res["measure"]
    text = json.dumps(res) + A.markdown(res)
    for word in ("ratio", "faster", "slower", "difference", "speedup", " vs "):
        assert word not in text.lower()
    assert set(res["experiments"]["e6"]["models"][M]["conditions"]["a"]) == {"n", "median_s", "p95_s", "by_stop_reason"}


def test_nearest_rank_p95():
    assert A.p95([5.0]) == 5.0
    assert A.p95(list(map(float, range(1, 101)))) == 95.0
    assert A.p95(list(map(float, range(1, 11)))) == 10.0


def test_the_cli_writes_json_and_markdown(tmp_path):
    e6, e7 = tmp_path / "e6.jsonl", tmp_path / "e7.jsonl"
    write(e6, [{"key": "k1", "model": M, "condition": "a", "seconds": 2.0}])
    write(e7, [{"key": "k2", "model": M, "condition": "b", "seconds": 3.0}])
    A.main(["--e6", str(e6), "--e7", str(e7), "--per-key", "last", "--drop-questions", "none", "--json", str(tmp_path / "o.json"), "--md", str(tmp_path / "o.md")])
    assert json.loads((tmp_path / "o.json").read_text())["experiments"]["e7"]["models"][M]["conditions"]["b"]["median_s"] == 3.0
    assert f"| {M} | a | 1 | 2.0 | 2.0 |" in (tmp_path / "o.md").read_text()


def test_every_e7_run_folder_counts_and_the_same_key_in_two_repeats_is_two_runs(tmp_path):
    from evalkit.e6 import select as S

    folders = []
    for model, repeats in (("z-ai/m", 2), ("deep/d", 1)):
        for r in range(1, repeats + 1):
            d = tmp_path / f"{model.split('/')[1]}_r{r}"
            d.mkdir()
            rows = [{"key": f"p{i}|c|target", "model": model, "condition": "c", "seconds": float(i + r)} for i in range(3)]
            rows.append({**rows[0], "seconds": 100.0})          # an earlier try of the same key in the same folder: the last record counts
            write(d / "results.jsonl", rows)
            folders.append(d / "results.jsonl")
    res = A.summarise({"e7": folders}, "last")
    e = res["experiments"]["e7"]
    assert e["models"]["z-ai/m"]["conditions"]["c"]["n"] == 6 and e["models"]["deep/d"]["conditions"]["c"]["n"] == 3   # every repeat, both models
    assert e["selection"]["per_key"]["read"] == 12 and e["selection"]["per_key"]["removed"] == 3
    assert all(str(f) in e["log"] for f in folders)
    assert A.summarise({"e7": folders[0]}, "last")["experiments"]["e7"]["models"]["z-ai/m"]["conditions"]["c"]["n"] == 3   # one folder still works


def test_the_cli_takes_a_comma_separated_list_of_e7_folders(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write(a, [{"key": "k", "model": M, "condition": "x", "seconds": 1.0}])
    write(b, [{"key": "k", "model": M, "condition": "x", "seconds": 3.0}])
    e6 = tmp_path / "e6.jsonl"
    write(e6, [{"key": "k6", "model": M, "condition": "y", "seconds": 2.0}])
    A.main(["--e6", str(e6), "--e7", f"{a},{b}", "--per-key", "last", "--drop-questions", "none", "--json", str(tmp_path / "o.json")])
    assert json.loads((tmp_path / "o.json").read_text())["experiments"]["e7"]["models"][M]["conditions"]["x"]["n"] == 2
