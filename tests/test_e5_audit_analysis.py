"""The audit file analysis (error rate from the random draw, exact interval, agreement), dropping failed questions, and the primary metric of the E5 statistics, on small hand-made data."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from evalkit import audit_sample as A
from evalkit import e5_stats as S


def arow(i, stratum="s1", weight=10.0, label="PASS", label2=None, note=""):
    return {"id": i, "stratum": stratum, "weight": weight, "label": label, "label2": label2, "note": note}


def test_the_error_rate_comes_from_all_rows_of_the_audit_file():
    base = [arow(f"a{i}", "s1", weight=9.0, label="FAIL" if i < 2 else "PASS") for i in range(10)] + [arow(f"b{i}", "s2", weight=1.0, label="FAIL" if i < 5 else "PASS") for i in range(10)]
    r = A.audit_rate(base)
    assert (r["random_n"], r["random_failures"]) == (20, 7) and r["rate"] == pytest.approx(0.35)
    assert r["weighted_rate"] == pytest.approx(0.9 * 0.2 + 0.1 * 0.5)                          # stratum share = weight x n / sum: 90 of 100 and 10 of 100
    assert "extras_not_in_rate" not in r and "extras_failing" not in r and set(r) == {"random_n", "random_failures", "rate", "clopper_pearson_95", "weighted_rate", "weighted_95", "upper_limit_used", "strata"}
    assert A.failed_ids(base) == sorted([f"a{i}" for i in range(2)] + [f"b{i}" for i in range(5)])
    assert A.failed_by_stratum(base) == {"s1": 2, "s2": 5}


def test_the_upper_limit_is_the_larger_of_the_exact_and_the_weighted_upper_limit():
    zero = [arow(f"q{i}", label="PASS") for i in range(10)]
    r = A.audit_rate(zero)
    assert r["weighted_95"] == (0.0, 0.0) and r["upper_limit_used"] == pytest.approx(1 - 0.025 ** 0.1, abs=1e-9)      # no failures: the exact limit is used, not 0


def test_the_clopper_pearson_interval_on_known_cases():
    lo, hi = A.clopper_pearson(1, 10)
    assert (round(lo, 4), round(hi, 4)) == (0.0025, 0.4450)
    assert A.clopper_pearson(0, 10) == (0.0, pytest.approx(1 - 0.025 ** 0.1, abs=1e-9))
    assert A.clopper_pearson(10, 10)[1] == 1.0 and A.clopper_pearson(10, 10)[0] == pytest.approx(0.025 ** 0.1, abs=1e-9)
    lo, hi = A.clopper_pearson(15, 400)
    assert lo < 15 / 400 < hi and hi < 0.0615 and lo > 0.0211          # 2.1% to 6.1%


def test_kappa_pabak_ac1_and_positive_agreement_on_a_hand_computed_example():
    # 10 questions: both FAIL 2, only the first 1, only the second 1, both PASS 6
    a = [True, True, True, False, False, False, False, False, False, False]
    b = [True, True, False, True, False, False, False, False, False, False]
    g = A.agreement_stats(a, b)
    assert g["observed_agreement"] == pytest.approx(0.8)
    assert g["cohen_kappa"] == pytest.approx((0.8 - 0.58) / 0.42)                  # pe = 0.3*0.3 + 0.7*0.7
    assert g["pabak"] == pytest.approx(0.6)
    assert g["gwet_ac1"] == pytest.approx((0.8 - 0.42) / 0.58)                     # pi = 0.3, pe = 2 x 0.3 x 0.7
    assert g["positive_agreement"] == pytest.approx(4 / 6)
    assert g["fail_by_a_also_by_b"] == pytest.approx(2 / 3) and g["fail_by_b_also_by_a"] == pytest.approx(2 / 3)
    assert (g["both_fail"], g["only_first_fails"], g["only_second_fails"]) == (2, 1, 1)
    rows = [arow(f"q{i}", label="FAIL" if x else "PASS", label2="FAIL" if y else "PASS") for i, (x, y) in enumerate(zip(a, b))]
    ag = A.agreement_of_rows(rows, reps=300)
    assert ag["cohen_kappa"] == pytest.approx(g["cohen_kappa"]) and set(ag["ci95_bootstrap"]) == set(A.AGREEMENT_MEASURES)
    lo, hi = ag["ci95_bootstrap"]["pabak"]
    assert lo <= 0.6 <= hi
    assert A.agreement_of_rows([arow("x"), arow("y")]) is None                     # no second labels


def test_agreement_is_undefined_not_wrong_where_nothing_is_failed():
    g = A.agreement_stats([False] * 5, [False] * 5)
    assert g["cohen_kappa"] is None and g["positive_agreement"] is None and g["pabak"] == 1.0


def test_the_audit_file_is_checked_and_read_from_csv_and_json(tmp_path):
    rows = [arow("q1", label="FAIL", label2="PASS", note="reconciled: two answers"), arow("q2"), arow("q3", label="FAIL")]
    p = tmp_path / "audit.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "stratum", "weight", "label", "note", "label2"])
        for r in rows:
            w.writerow([r["id"], r["stratum"], r["weight"], r["label"].lower(), r["note"], r["label2"] or ""])
    got = A.load_audit(p)
    assert [(r["id"], r["label"], r["label2"]) for r in got] == [("q1", "FAIL", "PASS"), ("q2", "PASS", None), ("q3", "FAIL", None)]
    j = tmp_path / "audit.json"
    j.write_text(json.dumps({"rows": [{"id": "q1", "stratum": "s", "weight": 2, "label": "PASS", "note": ""}]}))
    assert A.load_audit(j)[0]["weight"] == 2.0
    bad = tmp_path / "bad.json"
    for rows_, what in (([{"id": "a", "stratum": "s", "weight": 2, "label": "MAYBE", "note": ""}], "PASS or FAIL"),
                        ([{"id": "a", "stratum": "s", "weight": 2, "label": "PASS", "note": ""}] * 2, "twice"),
                        ([{"id": "a", "stratum": "s", "weight": 2, "label": "PASS", "note": ""}, {"id": "b", "stratum": "s", "weight": 3, "label": "PASS", "note": ""}], "weight"),
                        ([{"id": "a", "stratum": "s", "weight": "", "label": "PASS", "note": ""}], "above 0"),
                        ([{"id": "a", "stratum": "s", "in_random_draw": True, "weight": 2, "label": "PASS", "note": ""}], "in_random_draw")):
        bad.write_text(json.dumps(rows_))
        with pytest.raises(ValueError, match=what):
            A.load_audit(bad)


def utility(vals, regulation=False, mode="hybrid", form="original", readable=None):
    """vals: {question: value of doc_recall@10}; readable: {question: value of doc_recall_readable@10} (the same if None)."""
    return {"rows": [{"id": q, "asker": "a", "form": form, "role": "question", "mode": mode, "regulation": regulation, "doc_recall@10": v, "doc_recall_readable@10": (readable or vals)[q], "doc_recall@5": v}
                     for q, v in vals.items()]}


def test_dropping_failed_questions_removes_them_from_every_table():
    f, ref = utility({"q1": 1, "q2": 1, "q3": 0}), utility({"q1": 1, "q2": 0, "q3": 1})
    cells_all, cmp_all = S.cell_tables(f, {"ref": ref}, 100)
    assert {c["unique_questions"] for c in cells_all} == {3}
    f2, ref2 = S.drop_questions(f, {"q2"}), S.drop_questions(ref, {"q2"})
    cells2, cmp2 = S.cell_tables(f2, {"ref": ref2}, 100)
    assert {c["unique_questions"] for c in cells2} == {2} and all("q2" != r["id"] for r in f2["rows"] + ref2["rows"])
    assert next(c for c in cmp_all if c["metric"] == "doc_recall@10")["difference_access_control_minus_reference"] == pytest.approx(0.0)   # (0 + 1 - 1) / 3
    assert next(c for c in cmp2 if c["metric"] == "doc_recall@10")["difference_access_control_minus_reference"] == pytest.approx(-1 / 2)
    assert len(f["rows"]) == 3                                                       # the input is not changed


def test_main_with_drop_failed_writes_the_list_and_prints_the_per_stratum_counts(tmp_path, capsys):
    f, ref = utility({f"q{i}": 1 for i in range(6)}), utility({f"q{i}": 0 for i in range(6)})
    for name, d in (("f.json", f), ("n.json", ref)):
        (tmp_path / name).write_text(json.dumps(d))
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps([{"id": f"q{i}", "stratum": "g/content" if i < 4 else "g/status", "weight": 2.0, "label": "FAIL" if i in (1, 5) else "PASS", "note": ""} for i in range(6)]))
    out = tmp_path / "out"
    assert S.main(["--filtered", str(tmp_path / "f.json"), "--nofilter", str(tmp_path / "n.json"), "--audit-file", str(audit), "--drop-failed", "--out", str(out), "--reps", "50"]) == 0
    text = capsys.readouterr().out
    assert (out / "failed_questions.txt").read_text().split() == ["q1", "q5"]
    assert "Dropped: 2 questions" in text and "g/content 1" in text and "g/status 1" in text and "fixed in advance" in text
    cells = json.loads((out / "e5_cells.json").read_text())
    assert {c["unique_questions"] for c in cells} == {4}
    prim = json.loads((out / "primary_metric.json").read_text())
    assert prim["conditions"][0]["unique_questions"] == 4


def test_the_primary_metric_picks_hybrid_original_and_the_readable_definition_for_access_control():
    def both(mode, form, ac, ref, readable=None):
        return utility(ac, mode=mode, form=form, readable=readable)["rows"], utility(ref, mode=mode, form=form)["rows"]
    fa, fr = [], []
    # the slice itself: access control published 1/1, readable 0/1; reference 1/1 -> readable difference -1
    a, r = both("hybrid", "original", {"q1": 1, "q2": 1}, {"q1": 1, "q2": 1}, readable={"q1": 1, "q2": 0})
    fa += a; fr += r
    for mode, form in (("keyword", "original"), ("hybrid", "paraphrase"), ("semantic", "original")):     # other slices must not leak in
        a, r = both(mode, form, {"q1": 0, "q2": 0}, {"q1": 1, "q2": 1})
        fa += a; fr += r
    p = S.primary_metric({"rows": fa}, {"ref": {"rows": fr}}, 100)
    assert p["slice"] == {"mode": "hybrid", "form": "original"}
    ac = next(c for c in p["conditions"] if c["condition"] == "access control")
    assert (ac["metric"], ac["observations"], ac["value"]) == ("doc_recall_readable@10", 2, 0.5)
    assert next(c for c in p["conditions"] if c["condition"] == "ref")["metric"] == "doc_recall@10"
    assert p["paired"][0]["difference_access_control_minus_reference"] == pytest.approx(-0.5) and p["paired"][0]["observations"] == 2
    assert "includes drafts" in p["definition"] and "whatever its state" in p["definition"]


def test_the_primary_metric_says_what_is_missing():
    only_keyword = utility({"q1": 1}, mode="keyword")
    p = S.primary_metric(only_keyword, {"ref": utility({"q1": 1})}, 10)
    assert p["missing"] == ["access control: no rows with mode 'hybrid' and form 'original'"]
    no_readable = {"rows": [{k: v for k, v in r.items() if k != "doc_recall_readable@10"} for r in utility({"q1": 1})["rows"]]}
    assert "doc_recall_readable@10" in S.primary_metric(no_readable, {"ref": utility({"q1": 1})}, 10)["missing"][0]


def test_the_primary_metric_comes_first_in_the_output_and_the_count_flags_warn(tmp_path, capsys):
    for name in ("f.json", "n.json"):
        (tmp_path / name).write_text(json.dumps(utility({"q1": 1, "q2": 0})))
    base = ["--filtered", str(tmp_path / "f.json"), "--nofilter", str(tmp_path / "n.json"), "--out", str(tmp_path / "o"), "--reps", "50"]
    assert S.main([*base, "--audit-failures", "15", "--audit-n", "200"]) == 0
    text = capsys.readouterr().out
    assert text.index("# Primary metric") < text.index("# Audit and drop") and "not the audit" in text.splitlines()[0]
    with pytest.raises(SystemExit):
        S.main(base)                                                               # no audit given: no silent default
    audit = tmp_path / "a.json"
    audit.write_text(json.dumps([{"id": "q1", "stratum": "s", "weight": 1, "label": "PASS", "note": ""}]))
    with pytest.raises(SystemExit):
        S.main([*base, "--audit-file", str(audit), "--audit-n", "200"])
    with pytest.raises(SystemExit):
        S.main([*base, "--drop-failed", "--audit-failures", "1", "--audit-n", "10"])


def test_the_label_sensitivity_uses_the_upper_limit_of_the_audit_rate_and_reports_the_primary_slice():
    f, ref = utility({f"q{i}": 1 for i in range(20)}), utility({f"q{i}": 0 for i in range(20)})
    out = S.label_sensitivity(f, ref, 0.10, {"source": "t"})
    assert all(c["dropped_questions"] == 2 for c in out["cells"]) and out["primary"]["dropped_questions"] == 2
    assert out["primary"]["gain"] == 1.0
    assert out["primary"]["minus_one_lower_bound"] == pytest.approx((20 - 2 * 1 - 2) / 20)    # each of 2 questions: from +1 to -1
    assert out["audit"]["upper_rate_used"] == 0.10


def test_a_reconciled_row_without_the_word_reconciled_in_its_note_is_rejected(tmp_path):
    p = tmp_path / "a.json"
    row = {"id": "q", "stratum": "s", "weight": 2, "label": "FAIL", "label2": "PASS", "note": "two answers"}
    p.write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="reconciled"):
        A.load_audit(p)
    p.write_text(json.dumps([{**row, "note": "Reconciled: two answers"}]))
    assert A.load_audit(p)[0]["label"] == "FAIL"
    p.write_text(json.dumps([{**row, "label2": "FAIL"}]))                         # no difference, no word needed
    assert A.load_audit(p)[0]["label2"] == "FAIL"


def test_an_audit_file_with_the_in_random_draw_column_is_refused_in_csv_and_json(tmp_path):
    (tmp_path / "a.csv").write_text("id,stratum,in_random_draw,weight,label,note\nq1,s,true,2.0,PASS,\n")
    with pytest.raises(ValueError, match="in_random_draw is not part of the format"):
        A.load_audit(tmp_path / "a.csv")
    (tmp_path / "a.json").write_text(json.dumps([{"id": "q1", "stratum": "s", "in_random_draw": False, "weight": 2, "label": "FAIL", "note": ""}]))
    with pytest.raises(ValueError, match="in_random_draw is not part of the format"):
        A.load_audit(tmp_path / "a.json")


def test_the_report_and_the_commands_name_no_row_outside_the_draw(tmp_path, capsys):
    (tmp_path / "a.csv").write_text("id,stratum,weight,label,note\nq1,s,2.0,FAIL,\nq2,s,2.0,PASS,\n")
    assert A.main(["analyse", "--audit-file", str(tmp_path / "a.csv"), "--reps", "50"]) == 0
    text = capsys.readouterr().out
    assert "# Question audit: 2 rows (2 in the random draw)" in text and "outside" not in text and "extra" not in text.lower() and "FAIL of 2 = 50.00%" in text
    assert A.main(["failed", "--audit-file", str(tmp_path / "a.csv"), "--out", str(tmp_path / "f.txt")]) == 0 and (tmp_path / "f.txt").read_text() == "q1\n"


def test_the_primary_block_states_the_upper_bound_and_prints_the_like_for_like_row_next_to_it(tmp_path, capsys):
    f = utility({"q1": 1, "q2": 1}, readable={"q1": 1, "q2": 0})
    ref = utility({"q1": 1, "q2": 1}, readable={"q1": 1, "q2": 1})
    p = S.primary_metric(f, {"ref": ref}, 50)
    assert "The references are given credit for any version they retrieve, so the measured cost of access control is an upper bound" in p["definition"]
    assert p["paired"][0]["difference_access_control_minus_reference"] == pytest.approx(-0.5)
    assert p["like_for_like_readable"][0]["difference_access_control_minus_reference"] == pytest.approx(-0.5) and "both sides" in p["like_for_like_readable"][0]["metric"]
    g = utility({"q1": 1, "q2": 1}, readable={"q1": 1, "q2": 1})
    h = utility({"q1": 1, "q2": 1}, readable={"q1": 0, "q2": 0})
    assert S.primary_metric(g, {"ref": h}, 50)["like_for_like_readable"][0]["difference_access_control_minus_reference"] == 1.0   # readable on both sides, not the published one
    for name, d in (("f.json", f), ("n.json", ref)):
        (tmp_path / name).write_text(json.dumps(d))
    S.main(["--filtered", str(tmp_path / "f.json"), "--nofilter", str(tmp_path / "n.json"), "--out", str(tmp_path / "o"), "--reps", "20", "--audit-failures", "1", "--audit-n", "10"])
    t = capsys.readouterr().out
    assert t.index("upper bound") < t.index("like for like") < t.index("# Audit and drop")


def _toy_set(tmp_path, monkeypatch, n_per=40):
    qs = []
    for wf in ("knowledge_asset", "regulation_single"):
        for kind in ("content", "version", "status"):
            for i in range(n_per):
                q = {"id": f"{wf[:2]}{kind[:2]}{i:03d}", "workflow": wf, "kind": kind, "text": f"q {wf} {kind} {i}", "answer": "a", "evidence_passage": "p", "paraphrases": ["x"]}
                if kind == "version":
                    q.update(pair={"a": 1, "b": 2}, answer_a="1", answer_b="2", sent_a="s1", sent_b="s2")
                qs.append(q)
    (tmp_path / "questions.json").write_text(json.dumps(qs))
    monkeypatch.setattr(A, "QDIR", tmp_path)
    return qs


def test_a_draw_leaves_out_every_excluded_id(tmp_path, monkeypatch):
    qs = _toy_set(tmp_path, monkeypatch)
    excluded = {q["id"] for q in qs[1::5]} | {q["id"] for q in qs[::6]}
    info = A.build(tmp_path / "out", 60, 3, excluded)
    new = {i for i, v in info["sample_of"].items() if v == "new"}
    assert len(new) == 60 and info["n_on_sheet"] == 60
    assert not new & excluded
    assert info["sampled_in_excluded_ids"] == 0 and info["excluded_ids_in_the_set"] == len(excluded)
    assert info["pool_size"] == len({q["id"] for q in qs} - excluded) == sum(info["stratum_sizes_in_the_pool"].values())
    rows = list(csv.DictReader((tmp_path / "out" / "coding_sheet.csv").open(encoding="utf-8")))
    assert {r["id"] for r in rows} == new
    assert set(rows[0]) == {"id", "question", "paraphrases", "answer", "evidence_passage", *A.ALL_CHECKS, "note"}


def test_the_same_seed_gives_the_same_sample_and_another_seed_another(tmp_path, monkeypatch):
    qs = _toy_set(tmp_path, monkeypatch)
    ex = {q["id"] for q in qs[1::5]}
    a, b, c = (A.build(tmp_path / f"o{i}", 60, s, ex)["ids"] for i, s in enumerate((3, 3, 4)))
    assert a == b and sorted(a) != sorted(c)


def test_a_stratum_that_is_too_small_after_the_exclusions_stops_the_build(tmp_path, monkeypatch):
    qs = _toy_set(tmp_path, monkeypatch, n_per=10)
    with pytest.raises(ValueError):
        A.build(tmp_path / "out", 300, 1, {"x"})


def test_with_excluded_ids_the_strata_follow_the_pool_and_add_up(tmp_path, monkeypatch):
    qs = _toy_set(tmp_path, monkeypatch, n_per=40)
    excluded = {q["id"] for q in qs if q["kind"] == "version" and q["workflow"] == "regulation_single"}
    info = A.build(tmp_path / "out", 100, 2, excluded)
    assert sum(info["strata_new_sample"].values()) == 100 and info["strata_new_sample"]["regulations/version"] == 0
    pool = info["stratum_sizes_in_the_pool"]
    for k, v in info["strata_new_sample"].items():
        assert abs(v - pool.get(k, 0) * 100 / info["pool_size"]) < 1


def test_the_sheet_holds_the_new_sample_only_and_sample_json_has_no_other_sample(tmp_path, monkeypatch):
    qs = _toy_set(tmp_path, monkeypatch)
    info = A.build(tmp_path / "out", 60, 3, {q["id"] for q in qs[1::5]})
    assert set(info["sample_of"].values()) == {"new"} and set(info["sample_of"]) == set(info["ids"]) == set(info["stratum_of"]) and info["n_on_sheet"] == info["n_new"] == 60
    assert set(info) == {"seed", "excluded_ids_given", "pool_size", "sampled_in_excluded_ids", "excluded_ids_in_the_set", "stratum_sizes_in_the_pool", "n_new", "n_on_sheet",
                         "questions_in_set", "strata_new_sample", "stratum_sizes_in_the_set", "ids", "stratum_of", "sample_of"}
    assert info["excluded_ids_given"] == len(qs[1::5]) and info["sampled_in_excluded_ids"] == 0
    sheet = list(csv.DictReader((tmp_path / "out" / "coding_sheet.csv").open(encoding="utf-8")))
    assert [r["id"] for r in sheet] == info["ids"] and not any(r["clear"] or r["answers"] or r["paraphrases_ok"] for r in sheet)
    by_id = {q["id"]: q for q in qs}
    for r in sheet:
        kind = by_id[r["id"]]["kind"]
        assert (r["in_passage"] == "n/a") == (kind == "status") and (r["unique"] == "n/a") == (kind != "content") and (r["no_version_named"] == "n/a") == (kind != "version")
        if kind == "version":
            assert r["answer"].count("version ") == 2 and r["evidence_passage"].count("version ") == 2


def test_an_empty_exclusion_list_is_refused_by_build(tmp_path, monkeypatch):
    _toy_set(tmp_path, monkeypatch)
    for bad in (set(), None):
        with pytest.raises((ValueError, TypeError)):
            A.build(tmp_path / "out", 60, 3, bad)
    assert not (tmp_path / "out" / "sample.json").exists()


def test_the_command_needs_a_readable_exclusion_file_that_is_not_empty(tmp_path, monkeypatch, capsys):
    qs = _toy_set(tmp_path, monkeypatch)
    out = tmp_path / "out"
    assert A.main(["build", "--out", str(out), "--n", "60"]) == 1 and "--exclude-ids" in capsys.readouterr().out and not out.exists()
    assert A.main(["build", "--out", str(out), "--n", "60", "--exclude-ids", str(tmp_path / "none.txt")]) == 1 and "cannot be read" in capsys.readouterr().out
    empty = tmp_path / "empty.txt"
    empty.write_text("\n  \n")
    assert A.main(["build", "--out", str(out), "--n", "60", "--exclude-ids", str(empty)]) == 1 and "holds no id" in capsys.readouterr().out and not out.exists()
    ok = tmp_path / "ids.txt"
    ok.write_text("".join(q["id"] + "\n" for q in qs[1::5]))
    assert A.main(["build", "--out", str(out), "--n", "60", "--exclude-ids", str(ok)]) == 0 and (out / "coding_sheet.csv").exists()


def test_the_default_number_of_questions_is_400(tmp_path, monkeypatch):
    qs = _toy_set(tmp_path, monkeypatch, n_per=200)
    ids = tmp_path / "ids.txt"
    ids.write_text(qs[1]["id"] + "\n")
    assert A.main(["build", "--out", str(tmp_path / "out"), "--exclude-ids", str(ids)]) == 0
    assert json.loads((tmp_path / "out" / "sample.json").read_text())["n_new"] == 400


def _refused(capsys, main, argv, *fragments):
    code = main(argv)
    out = capsys.readouterr().out
    assert code == 1 and out.startswith("refused: ") and out.count("\n") == 1 and "Traceback" not in out
    for fragment in fragments:
        assert fragment in out
    return out


def test_a_bad_audit_file_is_a_one_line_refusal_on_every_command(tmp_path, capsys):
    f = tmp_path / "audit.csv"
    f.write_text("id,stratum,in_random_draw,weight,label,note\nq1,s,true,2.0,PASS,\n")
    msg = "audit.csv: the column in_random_draw is not part of the format: every row is a question of the random draw (remove the column)"
    assert _refused(capsys, A.main, ["analyse", "--audit-file", str(f)], msg) == f"refused: {msg}\n"
    _refused(capsys, A.main, ["failed", "--audit-file", str(f), "--out", str(tmp_path / "o.txt")], msg)
    assert not (tmp_path / "o.txt").exists()
    _refused(capsys, S.main, ["--filtered", "x", "--nofilter", "y", "--audit-file", str(f)], msg)
    for body, fragment in [("id,stratum,weight,label,note\nq1,s,0,PASS,\n", "audit.csv"), ("id,stratum,weight,label,note\nq1,s,2.0,MAYBE,\n", "MAYBE"), ("id,stratum,weight,label,note\n", "audit.csv")]:
        f.write_text(body)
        _refused(capsys, A.main, ["analyse", "--audit-file", str(f)], fragment)
        _refused(capsys, S.main, ["--filtered", "x", "--nofilter", "y", "--audit-file", str(f)], fragment)
    (tmp_path / "bad.json").write_text(json.dumps([{"id": "q1"}]))
    _refused(capsys, A.main, ["analyse", "--audit-file", str(tmp_path / "bad.json")], "bad.json")


def test_the_kappa_command_refuses_a_bad_sheet_in_one_line(tmp_path, capsys):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    head = "id," + ",".join(A.ALL_CHECKS) + "\n"
    a.write_text(head + "q1," + ",".join("1" for _ in A.ALL_CHECKS) + "\n")
    b.write_text(head + "q1," + ",".join("2" for _ in A.ALL_CHECKS) + "\n")
    _refused(capsys, A.main, ["kappa", "--a", str(a), "--b", str(b)], "b.csv")


def test_the_audited_questions_are_the_draw_of_build_from_the_list_of_questions_not_drawn(tmp_path):
    """eval/data/questions/audit_labels.csv holds exactly the 400 questions, each with its stratum, that `build` draws with the shipped list of
    questions not drawn (audit_not_drawn_ids.txt), 400 questions and the seed; 352 of the 362 listed are in the set, so the pool is 714."""
    qd = Path(__file__).resolve().parents[1] / "eval" / "data" / "questions"
    excluded = {l.strip() for l in (qd / "audit_not_drawn_ids.txt").read_text(encoding="utf-8").splitlines() if l.strip()}
    assert len(excluded) == 362
    A.build(tmp_path, 400, 20261121, excluded)
    sample = json.loads((tmp_path / "sample.json").read_text(encoding="utf-8"))
    assert (sample["questions_in_set"], sample["excluded_ids_in_the_set"], sample["pool_size"], sample["n_new"]) == (1066, 352, 714, 400)
    with (qd / "audit_labels.csv").open(encoding="utf-8", newline="") as fh:
        labels = {r["id"]: r["stratum"] for r in csv.DictReader(fh)}
    assert labels == {i: s for i, s in sample["stratum_of"].items() if sample["sample_of"].get(i) == "new"}
