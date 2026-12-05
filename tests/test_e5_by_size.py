"""Retrieval by repository size (evalkit.e5_by_size): the values, the paired differences against each reference, the growth of the
paired difference with its bootstrap over the questions of both sizes, and the refusals of sets that do not belong together."""

import json

import numpy as np
import pytest

from evalkit import e5_by_size as B
from evalkit import e5_stats


def rows(cond, recall, n=20, regulation_every=4, scope=100):
    """One row per question, original form, every mode; `recall(i)` is the hit of question i on the condition's metric."""
    out = []
    m = "doc_recall_readable@10" if cond == "access control" else "doc_recall@10"   # written out, not taken from the module under test
    for i in range(n):
        for mode in B.MODES:
            out.append({"id": f"q{i}", "asker": "same unit", "form": "original", "role": "question", "mode": mode, "regulation": i % regulation_every == 0,
                        m: recall(i), "scope_passages": scope})
    return out


def result(cond, k, recall, digest=None, **kw):
    d = {"condition": {"access control": "access_control", "newest version": "newest_version", "every version": "every_version"}[cond], "size": k, "rows": rows(cond, recall, **kw)}
    if digest:
        d["growth"] = {"digest": digest}
    return d


def size_set(k, ac, newest, every, digest=None):
    return {"access control": result("access control", k, ac, digest, scope=10 * (k + 1)), "newest version": result("newest version", k, newest, digest, scope=50 * (k + 1)),
            "every version": result("every version", k, every, digest, scope=90 * (k + 1))}


def test_values_differences_and_growth_are_what_the_rows_give():
    sizes = {0: size_set(0, lambda i: True, lambda i: True, lambda i: i % 2 == 0),
             2: size_set(2, lambda i: True, lambda i: i % 2 == 0, lambda i: i % 4 == 0, digest="x")}
    table, growth, runs = B.by_size(sizes, reps=200)
    t = {(r["size"], r["group"], r["mode"]): r for r in table}
    r0, r2 = t[(0, "all", "hybrid")], t[(2, "all", "hybrid")]
    assert (r0["access control: value"], r0["newest version: value"], r0["every version: value"]) == (1.0, 1.0, 0.5)
    assert r0["minus newest version (main)"] == 0.0 and r0["minus every version (secondary)"] == 0.5
    assert r2["minus newest version (main)"] == 0.5 and r2["minus every version (secondary)"] == 0.75
    assert r2["access control: median scope passages"] == 30 and r2["every version: median scope passages"] == 270
    g = {(x["size"], x["group"], x["mode"], x["reference"]): x for x in growth}
    gn = g[(2, "all", "hybrid", "newest version")]
    assert gn["role"] == "main" and gn["growth"] == 0.5 and gn["questions_both"] == 20
    assert gn["ci95_cluster_bootstrap"][0] <= 0.5 <= gn["ci95_cluster_bootstrap"][1]
    assert g[(2, "all", "hybrid", "every version")]["growth"] == 0.25
    assert {r["size"] for r in runs} == {0, 2} and runs[1]["growth_digest"] == "x"


def test_the_per_size_difference_uses_the_e5_stats_pairing_and_bootstrap():
    sizes = {0: size_set(0, lambda i: i % 3 != 0, lambda i: i % 5 != 0, lambda i: True)}
    table, _, _ = B.by_size(sizes, reps=300)
    r = next(x for x in table if x["group"] == "all" and x["mode"] == "hybrid")
    ac = [x for x in sizes[0]["access control"]["rows"] if x["mode"] == "hybrid"]
    ref = [x for x in sizes[0]["newest version"]["rows"] if x["mode"] == "hybrid"]
    ids, s, n = e5_stats.per_question(ac, ref, "doc_recall_readable@10", "doc_recall@10")
    assert r["minus newest version (main)"] == round(float(s.sum() / n.sum()), 4)
    assert r["minus newest version: ci95"] == [round(v, 4) for v in e5_stats.cluster_bootstrap(s, n, 300)]


def test_the_growth_bootstrap_draws_the_same_questions_at_both_sizes():
    ids = [f"q{i}" for i in range(30)]
    s0 = np.array([float(i % 2) for i in range(30)])
    n = np.ones(30)
    out = B.joint_bootstrap((ids, s0, n), (ids, s0 + 0.25, n), reps=500)
    assert out["growth"] == 0.25 and out["ci95_cluster_bootstrap"] == [0.25, 0.25]   # drawn together, a constant shift has no spread


def test_planted_a_file_of_another_size_or_condition_or_allocation_is_refused():
    good = size_set(1, lambda i: True, lambda i: True, lambda i: True, digest="a")
    bad = dict(good, **{"newest version": result("newest version", 2, lambda i: True, "a")})
    with pytest.raises(ValueError, match="size"):
        B.by_size({1: bad}, reps=10)
    bad = dict(good, **{"every version": result("newest version", 1, lambda i: True, "a")})
    with pytest.raises(ValueError, match="condition"):
        B.by_size({1: bad}, reps=10)
    bad = dict(good, **{"every version": result("every version", 1, lambda i: True, "b")})
    with pytest.raises(ValueError, match="allocation"):
        B.by_size({1: bad}, reps=10)


def test_the_cli_writes_the_three_files(tmp_path):
    for k, digest in ((0, None), (1, "d")):
        d = tmp_path / f"x{k}"
        d.mkdir()
        for cond, data in size_set(k, lambda i: True, lambda i: i % 2 == 0, lambda i: False, digest).items():
            (d / B.FILES[cond]).write_text(json.dumps(data))
    out = tmp_path / "out"
    assert B.main(["--size", "0", str(tmp_path / "x0"), "--size", "1", str(tmp_path / "x1"), "--out", str(out), "--reps", "50"]) == 0
    j = json.loads((out / "by_size.json").read_text())
    assert j["recall_label"] == "the original answer document among growing distractors" and len(j["table"]) == 2 * 3 * 3
    assert json.loads((out / "growth.json").read_text())["growth"] and (out / "by_size.md").read_text().startswith("# Retrieval by repository size")


def island_rows(share_in_top10, scope_share=0.5):
    """The fields `island_cells` reads, on every row: the generated share of the scope is `scope_share` (0 at x1: nothing generated to see), of the top 10 `share_in_top10`; the real non-gold shares are 0.5 and 0.5."""
    return {"gen_scope_share": scope_share, "nongold_scope_share": 0.5, "gen_top1": share_in_top10, "gen_top5": share_in_top10, "gen_top10": share_in_top10,
            "nongold_top1": 0.5, "nongold_top5": 0.5, "nongold_top10": 0.5, "gen_above_gold": 0}


def test_by_size_runs_the_island_rule_on_every_arm_of_every_size_and_stops_on_a_planted_island(tmp_path):
    """The shards run with the island rule off; the by-size table is where it applies, on the rows of each result file."""
    def write(share_at_x2):
        for k, share in ((1, 0.0), (2, share_at_x2), (3, 0.5)):
            d = tmp_path / f"x{k}"
            d.mkdir(exist_ok=True)
            for cond, data in size_set(k, lambda i: True, lambda i: i % 2 == 0, lambda i: False, "d").items():
                for r in data["rows"]:
                    r.update(island_rows(share, 0.5) if k > 1 else island_rows(0.0, 0.0))   # x1 holds no generated document: scope share 0, so the rule reports n/a there
                (d / B.FILES[cond]).write_text(json.dumps(data))
    args = lambda out: ["--size", "1", str(tmp_path / "x1"), "--size", "2", str(tmp_path / "x2"), "--size", "3", str(tmp_path / "x3"), "--out", str(out), "--reps", "20"]
    write(0.4)
    assert B.main(args(tmp_path / "ok")) == 0                                               # healthy: r(10) = 0.8 / 1 at x2
    isl = json.loads((tmp_path / "ok" / "by_size.json").read_text())["island"]
    assert [r for r in isl if r["size"] == 1] and all(r["r10"] is None for r in isl if r["size"] == 1)   # x1 holds no generated document: r is n/a there, and the rule does not stop
    assert all(r["r10"] is not None for r in isl if r["size"] == 2)
    write(0.02)                                                                              # an island at x2: r(10) = 0.04
    with pytest.raises(SystemExit, match="STOP"):
        B.main(args(tmp_path / "bad"))
    assert (tmp_path / "bad" / "by_size_STOP.json").exists() and not (tmp_path / "bad" / "by_size.json").exists()
