"""The join of the document-cost and history-cost tests: blocks of a size merged, precision by number of pairs, slopes."""
import json
import random

from evalkit.doccost import join, stats


def fake_run(path, size, docs, start=0, end=10, power_a=1.0, commit="c1", noise=0.1, study="document cost", mean_entries=None):
    rng = random.Random(f"{docs}:{start}")
    per_pair = []
    for i in range(start, end):
        q = f"q{i // 2}"  # two askers per question
        reps = []
        for r in range(5):
            a = (docs / 1000) ** power_a * rng.uniform(1 - noise, 1 + noise)
            e = 5 * (docs / 1000) ** 0.5 * rng.uniform(1 - noise, 1 + noise)
            reps.append({"a_visible": a / 1e3, "b_store_list": 0.0001, "c_keyword": 0.004, "rest": 0.0001, "e_request": e / 1e3,
                         "plain_request": e / 1e3 * rng.uniform(0.99, 1.01), "reference_request": e / 1e3 * 0.8, "staged_equals_plain": True,
                         "reference_equals_normal": True})
        per_pair.append({"question": q, "asker": f"p{i}", "channels": {"keyword": reps}})
    data = {"study": study, "size": size, "collection": {"documents": docs, "passages": docs * 30, "history_entries_total": docs * 7},
            "provenance": {"code": {"commit": commit}, "source_hash": {"sha256": "h" * 64}, "machine": {"cpu": "test"}},
            "settings": {"pairs_file_sha256": "p", "repetitions": 5, "channels": ["keyword"]}, "block": {"start": start, "end": end},
            "failures": [], "per_pair": per_pair, "load_average_before_timing": [0.1, 0.1, 0.1]}
    if study == "history cost":
        data["histories"] = {"entries": {"mean": mean_entries, "total": int(mean_entries * docs)}}
    path.write_text(json.dumps(data))
    return str(path)


def test_three_sizes_give_a_slope_per_stage(tmp_path):
    files = [fake_run(tmp_path / f"{s}.json", s, d) for s, d in (("x10", 12800), ("x1", 1280), ("x100", 128000))]
    j = join.join(files)
    assert [i["size"] for i in j["inputs"]] == ["x1", "x10", "x100"]  # ordered by documents
    assert abs(j["slopes"]["keyword"]["a_visible"]["slope"] - 1.0) < 0.05
    assert abs(j["slopes"]["keyword"]["e_request"]["slope"] - 0.5) < 0.05
    assert j["slopes"]["keyword"]["access_adds"]["slope"] is None  # a difference is not fitted
    assert all(j["same"].values())
    md = join.markdown(j)
    assert "| a_visible |" in md and "x100 median" in md and stats.RULE in md


def test_blocks_of_a_size_are_merged_and_precision_is_given_at_each_boundary(tmp_path):
    a = fake_run(tmp_path / "b1.json", "x1", 1280, 0, 10)
    b = fake_run(tmp_path / "b2.json", "x1", 1280, 10, 200)
    j = join.join([b, a])
    assert j["inputs"][0]["pairs"] == 200 and j["inputs"][0]["problems"] == []
    rows = j["precision_by_pairs"]["x1"]
    assert [r["pairs"] for r in rows] == [10, 200]
    hw = {r["pairs"]: next(m["pct"] for m in r["measures"] if m["measure"] == "a_visible") for r in rows}
    assert hw[200] < hw[10]  # many more pairs, a narrower interval
    gap = fake_run(tmp_path / "b3.json", "x1", 1280, 40, 50)
    assert join.join([a, gap])["inputs"][0]["problems"]  # not contiguous: named


def test_the_precision_check_names_the_worst_measure(tmp_path):
    tight = join.join([fake_run(tmp_path / "t.json", "x1", 1280, 0, 40, noise=0.001)], target_pct=5)
    assert tight["precision_by_pairs"]["x1"][-1]["all_within"]
    loose = join.join([fake_run(tmp_path / "l.json", "x1", 1280, 0, 6, noise=0.8)], target_pct=1)
    r = loose["precision_by_pairs"]["x1"][-1]
    assert not r["all_within"] and r["worst"]["pct"] == max(m["pct"] for m in r["measures"] if m["pct"] is not None)


def test_a_difference_is_judged_against_the_normal_request():
    vals = [0.01, -0.01, 0.02, -0.02, 0.0, 0.01]
    groups = ["a", "a", "b", "b", "c", "c"]
    pairs = ["a1", "a1", "b1", "b1", "c1", "c1"]
    p = stats.precision(vals, groups, pairs, normal_median=10.0)
    assert p["pairs"] == 3 and p["half_width_pct_of_normal_request"] < 1
    ok, pct = stats.within(p, "access_adds", 5)
    assert ok and pct == p["half_width_pct_of_normal_request"]


def test_history_runs_are_placed_by_their_mean_history_length(tmp_path):
    files = [fake_run(tmp_path / f"h{m}.json", f"h{m}", 1280, study="history cost", mean_entries=e) for m, e in ((1, 6.8), (10, 60.2))]
    j = join.join(files)
    assert j["x_axis"] == "mean history entries per document" and j["x"] == [6.8, 60.2]
    assert "a_visible_per_history_entry_us" in j["table"]["keyword"]


def test_one_size_is_reported_without_a_slope(tmp_path):
    j = join.join([fake_run(tmp_path / "x1.json", "x1", 1280)])
    assert j["slopes"]["keyword"]["a_visible"]["slope"] is None
    assert "| a_visible |" in join.markdown(j)


def test_sizes_on_different_commits_name_each_commit_and_engine(tmp_path):
    files = [fake_run(tmp_path / "a.json", "x1", 1280, commit="c1"), fake_run(tmp_path / "b.json", "x10", 12800, commit="c2")]
    for f in files:
        d = json.load(open(f))
        d["provenance"]["engine"] = {"commit": "e1", "sha256": "s" * 64, "files": 3}
        open(f, "w").write(json.dumps(d))
    md = join.markdown(join.join(files))
    assert "Commit per size: x1 c1; x10 c2" in md and "the same engine at every size" in md
