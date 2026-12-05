"""The scorer of the approximate-index arm (evalkit.doccost.ann_score) on tiny hand-made records: the target in the top 5 and the
top 10, the any-version rule, the tie at the 10th exact score, pairs that change against the exact mode, the bands, short result
lists, and the row-for-row check against the API's rows. No database.

    python -m pytest tests/test_doccost_ann_score.py"""
import json

import pytest

from evalkit.doccost import ann_score as sc

RESAMPLES = 200


def top(n=10, target=None, at=None, version=1, prefix="d"):
    """A ranked list of `n` rows [document, version, passage, score] with falling scores; the target document at rank `at` (1-based)."""
    rows = [[f"{prefix}{i}", 1, 0, round(0.9 - i / 100, 4)] for i in range(n)]
    if target is not None and at is not None:
        rows[at - 1][0], rows[at - 1][1] = target, version
    return rows


def moved(rows, document, at):
    """The same rows with the rows of `document` moved to rank `at` (1-based)."""
    rest, mine = [r for r in rows if r[0] != document], [r for r in rows if r[0] == document]
    return rest[:at - 1] + mine + rest[at - 1:]


def line(pair, mode, semantic, hybrid=None, part="main", question=None, asker="U1.a", target="T", share=0.03, **more):
    sem = {"top10": semantic, "length10": len(semantic), "rows50": more.pop("rows50", semantic), "length50": more.pop("length50", len(semantic))}
    if "per_unit" in more:
        sem["per_unit"] = more.pop("per_unit")
    hyb = hybrid if hybrid is not None else semantic
    return {"kind": "pair_mode", "part": part, "size": "x1", "pair": pair, "question": question or f"q{pair}", "asker": asker, "target": target,
            "mode": mode, "setting": {"hnsw.ef_search": "40"}, "visible_share": share, "semantic": sem,
            "hybrid": {"top10": hyb, "length10": len(hyb)}, "times_ms": {"semantic": [10.0, 12.0, 11.0], "hybrid": [20.0, 21.0, 22.0]}, **more}


def write(tmp_path, lines, name="x1.main.rows.jsonl", part="main"):
    p = tmp_path / name
    head = {"kind": "header", "part": part, "size": "x1", "namespace": "union", "k": 10, "hybrid_depth": 50}
    p.write_text("\n".join(json.dumps(x) for x in [head, *lines]) + "\n")
    return p


def cell(res, mode, kind="semantic", band=sc.ALL, part="main", size="x1"):
    return res["sizes"][size]["rows"][f"{part}/union/{mode}"]["kinds"][kind]["bands"][band]


def test_target_in_the_top_five_and_only_in_the_top_ten():
    assert sc.target_found(top(target="T", at=5), "T", 5)
    assert not sc.target_found(top(target="T", at=6), "T", 5)
    assert sc.target_found(top(target="T", at=6), "T", 10)
    assert not sc.target_found(top(), "T", 10)
    assert not sc.target_found(top(3), "T", 5)


def test_any_version_of_the_target_counts():
    assert sc.target_found(top(target="T", at=2, version=7), "T", 5)
    assert sc.target_found([["T", 1, 0, 0.9], ["T", 2, 4, 0.8]], "T", 5)


def test_a_tie_at_the_tenth_exact_score_counts_for_semantic_only():
    exact = top()
    tie = exact[:9] + [["other", 1, 3, exact[9][3]]]
    assert sc.exact_share(exact, tie, ties=True) == {"exact_returned": 10, "returned": 10, "correct": 10, "recall": 1.0}
    assert sc.exact_share(exact, tie, ties=False)["correct"] == 9
    worse = exact[:9] + [["far", 1, 0, 0.1]]
    assert sc.exact_share(exact, worse)["correct"] == 9
    # another version of an exact passage is another passage
    other_version = exact[:9] + [[exact[9][0], 2, 0, 0.2]]
    assert sc.exact_share(exact, other_version)["correct"] == 9
    # fewer exact rows than 10: no tie rule, recall over the exact rows
    few = sc.exact_share(exact[:4], exact[:3] + [["x", 1, 0, exact[3][3]]])
    assert few["correct"] == 3 and few["recall"] == 0.75
    assert sc.exact_share([], exact)["recall"] is None


def test_score_counts_targets_exact_share_short_lists_and_flips(tmp_path):
    lines = [
        # pair 0: exact has the target at rank 3; the approximate mode has the same passages with the target only at rank 8, and in
        # place of the exact 10th passage another one with the same score (a tie)
        line(0, "E", top(target="T", at=3)),
        line(0, "AF", moved(top(target="T", at=3), "T", 8)[:9] + [["tie", 1, 0, top()[9][3]]], exact_share={"semantic": {"correct": 10}, "hybrid": {"correct": 9}}),
        # pair 1: exact has the target at rank 1; the approximate mode returns 4 rows without it
        line(1, "E", top(target="T", at=1)),
        line(1, "AF", top()[1:5], length50=30),
        # pair 2: exact misses the target; the approximate mode finds another version of it at rank 2
        line(2, "E", top()),
        line(2, "AF", top(target="T", at=2, version=9)),
        # pair 3: same list
        line(3, "E", top(target="T", at=7)),
        line(3, "AF", top(target="T", at=7)),
    ]
    res = sc.score([write(tmp_path, lines)], resamples=RESAMPLES)
    e, a = cell(res, "E"), cell(res, "AF")
    assert (e["pairs"], e["questions"]) == (4, 4)
    assert e["target_top5"]["found"] == 2 and e["target_top5"]["share"] == 0.5
    assert e["target_top10"]["found"] == 3 and e["target_top10"]["share"] == 0.75
    assert e["exact_share"]["mean"] == 1.0 and "against_exact" not in e
    assert a["target_top5"]["found"] == 1 and a["target_top10"]["found"] == 3
    lo, hi = a["target_top10"]["ci95"]
    assert 0 <= lo <= 0.75 <= hi <= 1 and a["target_top10"]["margin_by"] in ("questions", "askers")
    # semantic: the tie counts (pair 0: 10 of 10), pair 1: 4 of 10; pair 2: 9; pair 3: 10
    assert a["exact_share"]["correct"] == 10 + 4 + 9 + 10 and a["exact_share"]["mean"] == pytest.approx((1 + 0.4 + 0.9 + 1) / 4)
    assert a["exact_share"]["pairs_differing_from_recorded"] == 0
    # hybrid (same rows here): no tie rule, pair 0 counts 9, as the record says
    h = cell(res, "AF", "hybrid")
    assert h["exact_share"]["correct"] == 9 + 4 + 9 + 10 and h["exact_share"]["pairs_differing_from_recorded"] == 0
    assert a["results"]["pairs_fewer_than_10"] == 1 and a["results"]["share_fewer_than_10"] == 0.25 and a["results"]["mean"] == pytest.approx(8.5)
    d5, d10 = a["against_exact"]["target_top5"], a["against_exact"]["target_top10"]
    assert (d5["found_to_lost"], d5["lost_to_found"], d5["difference"]) == (2, 1, -0.25)
    assert (d10["found_to_lost"], d10["lost_to_found"], d10["difference"]) == (1, 1, 0.0)
    assert d10["found_by_both"] == 2 and d10["found_by_neither"] == 0 and d10["pairs"] == 4
    assert d5["ci95"][0] <= -0.25 <= d5["ci95"][1]
    li = res["sizes"]["x1"]["rows"]["main/union/AF"]["lists"]["semantic_list"]
    assert li["pairs_shorter"] == 4 and li["min"] == 10 and li["depth"] == 50
    t = res["supporting"]["times_ms"]["x1"]["main/union/AF"]["semantic"]
    assert t["median"] == 11.0 and t["pairs"] == 4 and t["requests"] == 12
    md = sc.markdown(res)
    assert "main/union/AF" in md and "## Supporting: times" in md and "found → lost" in md


def test_a_recorded_count_that_differs_is_reported(tmp_path):
    lines = [line(0, "E", top()), line(0, "A", top(), exact_share={"semantic": {"correct": 7}, "hybrid": {"correct": 10}})]
    res = sc.score([write(tmp_path, lines)], resamples=RESAMPLES)
    assert cell(res, "A")["exact_share"]["pairs_differing_from_recorded"] == 1
    assert cell(res, "A", "hybrid")["exact_share"]["pairs_differing_from_recorded"] == 0


def test_asker_bands_and_no_band_without_access_control(tmp_path):
    assert sc.band_labels((0.01, 0.05, 0.2)) == ["under 1%", "1% to 5%", "5% to 20%", "over 20%"]
    assert [sc.band_of(s) for s in (0.0, 0.0099, 0.01, 0.049, 0.05, 0.2, 0.9)] == ["under 1%", "under 1%", "1% to 5%", "1% to 5%", "5% to 20%", "over 20%", "over 20%"]
    assert sc.band_of(0.03, (0.5,)) == "under 50%" and sc.band_of(None) is None
    shares = [0.005, 0.03, 0.03, 0.5]
    main = [line(i, m, top(target="T", at=1 if (m == "E" or i != 1) else 9), share=s, asker=f"U{i}.a") for i, s in enumerate(shares) for m in ("E", "AF")]
    nofilter = [line(i, m, top(target="T", at=2), part="nofilter", asker=None, share=None, question="q0" if i < 2 else "q1") for i in range(4) for m in ("NE", "N40")]
    res = sc.score([write(tmp_path, main), write(tmp_path, nofilter, "x1.nofilter.rows.jsonl", "nofilter")], resamples=RESAMPLES)
    assert cell(res, "AF", band="under 1%")["pairs"] == 1 and cell(res, "AF", band="over 20%")["pairs"] == 1
    mid = cell(res, "AF", band="1% to 5%")
    assert mid["pairs"] == 2 and mid["target_top5"]["share"] == 0.5 and mid["against_exact"]["target_top5"]["found_to_lost"] == 1
    assert cell(res, "AF", band="5% to 20%") == {"pairs": 0, "questions": 0, "askers": 0}
    assert cell(res, "AF")["against_exact"]["target_top5"]["found_to_lost"] == 1
    # no access control: all pairs only, questions counted, intervals by question only
    bands = res["sizes"]["x1"]["rows"]["nofilter/union/N40"]["kinds"]["semantic"]["bands"]
    assert list(bands) == [sc.ALL]
    assert bands[sc.ALL]["pairs"] == 4 and bands[sc.ALL]["questions"] == 2 and bands[sc.ALL]["askers"] is None
    assert list(bands[sc.ALL]["target_top5"]["ci95_by"]) == ["questions"]
    # a row is compared with the exact mode of its own part
    assert res["sizes"]["x1"]["rows"]["nofilter/union/N40"]["exact_mode"] == "NE" and res["problems"] == []
    # the cut points are a parameter
    res2 = sc.score([write(tmp_path, main)], cuts=(0.1,), resamples=RESAMPLES)
    assert cell(res2, "AF", band="under 10%")["pairs"] == 3 and cell(res2, "AF", band="over 10%")["pairs"] == 1


def test_unit_bands_and_rows_delivered(tmp_path):
    units = [{"unit": "U1", "visible_passages": 5, "unit_passages": 1000, "rows10": 3, "rows50": 3, "delivered10": 40, "delivered50": 40, "short10": True, "short50": True, "index_used": True},
             {"unit": "U2", "visible_passages": 600, "unit_passages": 1000, "rows10": 10, "rows50": 40, "delivered10": 40, "delivered50": 40, "short10": False, "short50": True, "index_used": True},
             {"unit": "U3", "visible_passages": 0, "unit_passages": 1000, "rows10": 0, "rows50": 0, "delivered10": None, "delivered50": None, "short10": False, "short50": False, "index_used": False}]
    lines = [line(0, "E", top()), line(0, "AF", top(), per_unit=units, length50=43, plan={"units": 3, "units_index_used": 2, "shapes": ["s"]})]
    res = sc.score([write(tmp_path, lines)], resamples=RESAMPLES)
    row = res["sizes"]["x1"]["rows"]["main/union/AF"]
    by = {b["share_from"]: b for b in row["unit_bands"]}
    assert by[0]["unit_statements"] == 1 and by[0]["short10"] == 1 and by[0]["rows10_mean"] == 3 and by[0]["delivered10_mean"] == 40
    assert by[0.5]["unit_statements"] == 1 and by[0.5]["short10"] == 0 and by[0.5]["short50"] == 1 and by[0.5]["rows50_mean"] == 40
    assert sum(b["unit_statements"] for b in row["unit_bands"]) == 2  # the unit with nothing visible is left out
    assert row["lists"]["semantic_list"]["mean"] == 43 and row["lists"]["semantic_list"]["share_shorter"] == 1.0
    assert row["lists"]["delivered10"] == {"pairs": 1, "mean_per_pair": 80, "unit_statements": 2, "mean_per_unit_statement": 40, "max_per_unit_statement": 40}
    assert row["lists"]["plans"]["unit_plans_with_index"] == 2 and row["lists"]["plans"]["pairs_with_index_in_every_unit"] == 0


def test_a_pair_without_its_exact_line_or_with_another_question_is_a_problem(tmp_path):
    lines = [line(0, "E", top()), line(0, "AF", top()), line(1, "AF", top()), line(2, "E", top(), question="other"), line(2, "AF", top())]
    res = sc.score([write(tmp_path, lines)], resamples=RESAMPLES)
    assert len(res["problems"]) == 2
    a = cell(res, "AF")
    assert a["pairs"] == 2 and a["exact_share"]["pairs"] == 1  # pair 2 left out; pair 1 has no exact share


def quality_file(tmp_path, per_pair, name="quality.records.jsonl", size="x1", limit=10):
    """A records file as the document test's client writes it with --keep-rows."""
    out = [{"kind": "header", "size": size, "settings": {"keep_rows": True, "limit": limit}}]
    for i, (question, asker, channels) in enumerate(per_pair):
        out.append({"kind": "row", "index": i, "row": {"question": question, "asker": asker, "target": "T"}})
        for ch, passes in channels.items():
            for k, rows in enumerate(passes):
                out.append({"kind": "rep", "index": i, "channel": ch, "rec": {"pass": k, "rows": rows, "reference_rows": rows}})
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(x) for x in out) + "\n")
    return p


def test_the_check_passes_on_equal_rows_and_flags_one_swapped_row(tmp_path, capsys):
    sem, hyb = top(), top(prefix="h")
    lines = [line(0, "E", sem, hyb), line(0, "AF", top(prefix="z")), line(1, "E", sem, hyb, asker="U2.b")]
    rec = write(tmp_path, lines)
    # scores differ in their last digits between the two paths: only document, version, passage and order are compared
    api_sem = [[d, v, s, score + 1e-9] for d, v, s, score in sem]
    same = quality_file(tmp_path, [("q0", "U1.a", {"vector": [api_sem, api_sem], "hybrid": [hyb]}), ("q1", "U2.b", {"vector": [api_sem], "hybrid": [hyb]})])
    res = sc.check([rec], [sc.read_quality(same)])
    assert res["ok"] and (res["compared"], res["equal"], res["different"]) == (4, 4, 0)
    assert sc.main(["check", "--records", str(rec), "--quality", str(same)]) == 0
    swapped = list(hyb)
    swapped[3], swapped[4] = swapped[4], swapped[3]
    bad = quality_file(tmp_path, [("q0", "U1.a", {"vector": [api_sem], "hybrid": [hyb, swapped]}), ("q1", "U2.b", {"vector": [api_sem], "hybrid": [hyb]})], "bad.records.jsonl")
    res = sc.check([rec], [sc.read_quality(bad)])
    assert not res["ok"] and (res["equal"], res["different"]) == (3, 1)
    d = res["first_differences"][0]
    assert (d["pair"], d["kind"], d["pass"], d["rank"], d["same_rows_other_order"]) == (0, "hybrid", 1, 4, True)
    assert d["records"] == ["h3", 1, 0] and d["api"] == ["h4", 1, 0]
    assert sc.main(["check", "--records", str(rec), "--quality", f"x1={bad}"]) == 1
    assert "DIFFERENT" in capsys.readouterr().out


def test_the_check_flags_another_version_a_missing_row_and_an_empty_comparison(tmp_path):
    sem = top()
    rec = write(tmp_path, [line(0, "E", sem)])
    other_version = [list(r) for r in sem]
    other_version[0][1] = 2
    q = sc.read_quality(quality_file(tmp_path, [("q0", "U1.a", {"vector": [other_version], "hybrid": [sem[:9]]})]))
    res = sc.check([rec], [q])
    assert res["different"] == 2
    by = {d["kind"]: d for d in res["differences"]}
    assert by["semantic"]["rank"] == 1 and by["hybrid"]["rank"] == 10 and by["hybrid"]["api"] == "9 rows"
    # a client that asked for 5 rows: the first 5 are compared
    five = sc.read_quality(quality_file(tmp_path, [("q0", "U1.a", {"vector": [sem[:5]], "hybrid": [sem[:5]]})], "five.records.jsonl", limit=5))
    assert sc.check([rec], [five])["ok"]
    # nothing in common (another size): not a pass
    other = sc.read_quality(quality_file(tmp_path, [("q0", "U1.a", {"vector": [sem]})], "x3.records.jsonl", size="x3"))
    res = sc.check([rec], [other])
    assert res["compared"] == 0 and not res["ok"]


def test_the_quality_rows_are_also_read_from_a_result_json(tmp_path):
    sem = top()
    p = tmp_path / "quality.json"
    p.write_text(json.dumps({"size": "x1", "settings": {"limit": 10}, "per_pair": [
        {"question": "q0", "asker": "U1.a", "channels": {"vector": [{"rows": sem, "reference_rows": sem[::-1]}], "keyword": [{"rows": sem}]}}]}, indent=1))
    q = sc.read_quality(p)
    assert q["size"] == "x1" and list(q["pairs"]) == [("q0", "U1.a")] and list(q["pairs"][("q0", "U1.a")]) == ["semantic"]
    rec = write(tmp_path, [line(0, "E", sem)])
    assert sc.check([rec], [q])["equal"] == 1
    assert sc.check([rec], [q], side="reference")["different"] == 1


def test_score_writes_json_and_markdown(tmp_path):
    rec = write(tmp_path, [line(0, "E", top(target="T", at=1)), line(0, "A", top(target="T", at=1))])
    out, md = tmp_path / "o" / "s.json", tmp_path / "o" / "s.md"
    assert sc.main(["score", "--records", str(rec), "--out-json", str(out), "--out-md", str(md), "--resamples", "100", "--bands", "0.02,0.5"]) == 0
    res = json.loads(out.read_text())
    assert res["settings"]["asker_bands"] == ["under 2%", "2% to 50%", "over 50%"] and res["settings"]["bootstrap"]["seed"] == 1
    assert res["sizes"]["x1"]["rows"]["main/union/A"]["kinds"]["hybrid"]["bands"]["2% to 50%"]["target_top5"]["share"] == 1.0
    assert md.read_text().startswith("# Approximate-index arm: scores")


def test_collapsed_versions_identical_versions_and_excluded_questions():
    from evalkit.doccost import ann_score as sc
    rows = [["d1", 1, 0, 0.9], ["d1", 2, 0, 0.9], ["d1", 3, 0, 0.9], ["d2", 1, 0, 0.8], ["d3", 1, 0, 0.7], ["t", 1, 0, 0.6]]
    assert not sc.target_found(rows, "t", 5) and sc.target_found_collapsed(rows, "t", 5) and not sc.target_found_collapsed(rows, "t", 3)
    assert sc.identical_versions(rows) and not sc.identical_versions([["a", 1, 0, 0.9], ["a", 2, 0, 0.8]])
