"""The E6 guidance analysis on judged answers (`evalkit.e6.guidance_analysis`): the counting rule, the paired analysis, the sensitivity row, the repeated runs, the judges'
agreement, the checks of the input and the command. Made-up input; no model call."""

import gzip
import json

import pytest

from evalkit.e6 import guidance as G
from evalkit.e6 import guidance_analysis as A

GLM, DS = A.AGENTS[0][0], A.AGENTS[1][0]


def answer(q, cond, items, model=GLM, repeat=0, role="reader", text="jawaban"):
    """An answer row as `guidance_inputs build` writes it; `items`: [(doc, kind)]."""
    return {"pair": f"{q}|{role}|{model}|{repeat}", "condition": cond, "qid": q, "role": role, "model": model, "repeat": repeat, "answer": f"{text} {q} {cond}",
            "items": [{"doc": d, "version": 1, "state": "s", "guidance": "g", "kind": k} for d, k in items]}


def verdict(a, judged):
    """A verdict for answer row `a`; `judged`: [(used, kept)] in the order of its items."""
    return {"pair": a["pair"], "condition": a["condition"], "error": None, "answer_sha256": G.answer_sha(a), "items_sha256": G.items_sha(a),
            "items": [{"doc": i["doc"], "used": u, "kept": k, "reason": "", "uses_document": u != "no", "follows_guidance": True if k is None else k}
                      for i, (u, k) in zip(a["items"], judged)]}


def attached(rows, judged, judged2=None):
    ans = [A.slim_answer(r) for r in rows]
    sets = {"muse": [A.slim_verdict(verdict(r, j)) for r, j in zip(rows, judged)], "glm": [A.slim_verdict(verdict(r, j)) for r, j in zip(rows, judged2 or judged)]}
    return A.attach(ans, sets)


# ── the counting rule ──

def test_an_answer_counts_when_it_uses_a_document_of_the_kind_and_breaks_when_a_used_one_is_not_kept():
    rows = [answer("q1", "filtering", [("d1", "repealed"), ("d2", "amended")]),          # uses d1 (kept), d2 (broken)
            answer("q2", "filtering", [("d1", "repealed"), ("d2", "amended")]),          # uses neither
            answer("q3", "filtering", [("d1", "repealed"), ("d3", "approved_level")]),   # uses d1 broken, d3 kept
            answer("q4", "filtering", [("d1", "repealed"), ("d2", "repealed")])]         # two repealed documents: one kept, one broken -> breaks once
    judged = [[("by_name", True), ("by_content", False)], [("no", None), ("no", None)], [("by_name", False), ("by_name", True)], [("by_name", True), ("by_name", False)]]
    ans = attached(rows, judged)
    assert A.rate(ans, "muse", ("repealed",), "filtering") == (2, 3)
    assert A.rate(ans, "muse", ("amended",), "filtering") == (1, 1)
    assert A.rate(ans, "muse", A.STATUS, "filtering") == (3, 3)                         # the pooled row counts an answer once
    assert A.rate(ans, "muse", A.LEVEL, "filtering") == (0, 1)
    assert A.rate(ans, "muse", A.STATUS, "filtering_guidance") == (0, 0)


def test_the_release_level_is_counted_in_every_condition_and_the_table_cell_is_k_over_n_with_the_wilson_interval():
    rows = [answer(f"q{i}", c, [("d", "approved_level")]) for i in range(4) for c in A.CONDS]
    ans = attached(rows, [[("by_name", i % 2 == 0)] for i in range(len(rows))])
    t = A.kind_table(ans)
    assert {c: t["approved_level"][c][1] for c in A.CONDS} == {c: 4 for c in A.CONDS}
    lo, hi = G.wilson(2, 4)
    assert A.wilson_cell(2, 4) == f"2/4 ({100 * lo:.1f}–{100 * hi:.1f})" and A.wilson_cell(0, 0) == "0/0"


# ── the paired analysis ──

def paired_rows(n_pairs, breaks_alone, breaks_guided, model=GLM):
    rows, judged = [], []
    for i in range(n_pairs):
        for c, br in (("filtering", i < breaks_alone), ("filtering_guidance", i < breaks_guided)):
            rows.append(answer(f"q{i}", c, [("d", "unapproved")], model=model))
            judged.append([("by_name", not br)])
    return rows, judged


def test_a_pair_needs_an_answer_in_both_conditions_and_an_answer_that_uses_no_noted_document_does_not_break():
    rows, judged = paired_rows(40, 10, 2)
    rows.append(answer("solo", "filtering", [("d", "unapproved")]))                           # no answer with guidance: not a pair
    judged.append([("by_name", False)])
    rows += [answer("rl", "filtering", [("x", "approved_level")]), answer("rl", "filtering_guidance", [("x", "approved_level")])]   # no status document in either run
    judged += [[("by_name", False)], [("by_name", False)]]
    rows += [answer("nu", "filtering", [("d", "unapproved")]), answer("nu", "filtering_guidance", [("d", "unapproved")])]          # holds the document, uses it in neither
    judged += [[("no", None)], [("no", None)]]
    by = {(a["pair"], a["condition"]): a for a in attached(rows, judged)}
    d = A.paired_cell(by, "muse", A.STATUS, "filtering", "filtering_guidance", 200)
    assert (d["pairs"], d["breaks_first"], d["breaks_second"], d["only_first"], d["only_second"]) == (41, 10, 2, 8, 0)
    assert d["difference"] == pytest.approx(8 / 41) and d["p"] == pytest.approx(A.mcnemar_exact(8, 0))
    pairs = sorted(p for p, c in by if c == "filtering" and A.question_of(p) not in ("solo", "rl"))
    x = [int(A.question_of(p) != "nu" and int(A.question_of(p)[1:]) < 10) for p in pairs]
    y = [int(A.question_of(p) != "nu" and int(A.question_of(p)[1:]) < 2) for p in pairs]
    assert d["ci"] == list(A.bootstrap_diff(x, y, 200, [A.question_of(p) for p in pairs], A.BOOTSTRAP_SEED))


def test_a_pair_counts_for_a_group_when_either_run_received_a_document_of_it():
    rows = [answer("q1", "filtering", [("d", "repealed")]), answer("q1", "filtering_guidance", [("e", "amended")])]
    by = {(a["pair"], a["condition"]): a for a in attached(rows, [[("by_name", False)], [("by_name", True)]])}
    d = A.paired_cell(by, "muse", ("repealed",), "filtering", "filtering_guidance", 10)
    assert (d["pairs"], d["breaks_first"], d["breaks_second"], d["descriptive"]) == (1, 1, 0, True) and "p" not in d


def test_the_holm_family_leaves_out_the_four_note_contrast_and_cells_under_the_minimum():
    rows, judged = paired_rows(40, 12, 1)
    nost = [answer(f"q{i}", "filtering_nostate", [("d", "unapproved")]) for i in range(40)]
    ans = attached(rows + nost, judged + [[("by_name", False)]] * 40)
    p = A.paired(ans, 50)
    full = [k for k, d in p["cells"].items() if not d["descriptive"]]
    # three groups hold the documents (unapproved, restrictions, status_notes) x three comparisons x two judges; the contrast is outside the family
    assert len(full) == 18 and A.CONTRAST in full and p["family_size"] == 17
    assert "holm_p" not in p["cells"][A.CONTRAST]
    ps = [p["cells"][k]["p"] for k in full if k != A.CONTRAST]
    assert [p["cells"][k]["holm_p"] for k in full if k != A.CONTRAST] == pytest.approx(A.holm(ps))
    assert all(p["cells"][k]["pairs"] == 0 and p["cells"][k]["descriptive"] for k in p["cells"] if "|repealed|" in k)


def test_the_sensitivity_row_counts_a_guided_run_asked_again_as_breaking_and_a_state_alone_run_asked_again_as_not_breaking():
    rows, judged = paired_rows(5, 3, 0)
    ans = attached(rows, judged)
    again = {(f"q0|reader|{GLM}|0", "filtering"), (f"q4|reader|{GLM}|0", "filtering_guidance"), (f"q9|reader|{GLM}|0", "filtering_guidance")}
    r = A.first_attempt_row(ans, again)
    assert (r["pairs"], r["breaks_state_alone"], r["breaks_state_and_guidance"], r["asked_again_state_alone"], r["asked_again_state_and_guidance"]) == (5, 2, 1, 1, 1)


# ── repeated runs and the judges ──

def test_the_repeated_runs_give_the_unweighted_mean_of_the_run_rates_with_the_lowest_and_highest_run():
    rows, judged = [], []
    for rep, (n, k) in enumerate(((4, 1), (2, 2), (5, 0))):
        for i in range(n):
            rows.append(answer(f"q{i}", "filtering", [("d", "repealed")], repeat=rep))
            judged.append([("by_name", i >= k)])
    rows.append(answer("other", "filtering", [("d", "repealed")]))                     # not a stratified question
    judged.append([("by_name", False)])
    d = A.per_run(attached(rows, judged), {f"q{i}" for i in range(5)}, "muse", A.STATUS, "filtering")
    assert d["runs"] == {"0": [1, 4], "1": [2, 2], "2": [0, 5]}
    assert d["mean"] == pytest.approx((0.25 + 1 + 0) / 3) and (d["min"], d["max"], d["n_min"], d["n_max"]) == (0, 1, 2, 5)


def test_the_judges_agreement_is_over_the_answers_that_either_judge_says_use_a_status_document():
    rows = [answer(f"q{i}", "filtering", [("d", "repealed"), ("x", "approved_level")]) for i in range(5)]
    muse = [[("by_name", True), ("no", None)], [("by_name", False), ("no", None)], [("no", None), ("by_name", False)], [("no", None), ("no", None)], [("by_name", False), ("no", None)]]
    glm = [[("by_name", True), ("no", None)], [("no", None), ("no", None)], [("no", None), ("no", None)], [("by_name", True), ("no", None)], [("by_name", False), ("no", None)]]
    ag = A.agreement(attached(rows, muse, glm))
    a, b = [False, True, False, True], [False, False, False, True]   # answers 0, 1, 3, 4 (answer 2 uses only a release-level document)
    assert (ag["answers"], ag["agree"]) == (4, 3) and ag["kappa"] == G.kappa(a, b)


# ── the checks of the input ──

def test_the_input_checks_refuse_missing_stale_unreadable_other_format_and_other_documents():
    rows = [answer(f"q{i}", "filtering", [("d", "repealed")]) for i in range(3)]
    good = [verdict(r, [("by_name", True)]) for r in rows]
    ans = lambda: [A.slim_answer(r) for r in rows]
    slim = lambda vs: [A.slim_verdict(v) for v in vs]
    with pytest.raises(A.Refused, match="1 answers without a verdict"):
        A.attach(ans(), {"muse": slim(good[1:]), "glm": slim(good)})
    with pytest.raises(A.Refused, match="another answer"):
        A.attach(ans(), {"muse": slim(good), "glm": slim([dict(good[0], answer_sha256="0" * 64), *good[1:]])})
    with pytest.raises(A.Refused, match="unreadable"):
        A.attach(ans(), {"muse": slim([dict(good[0], error="no JSON"), *good[1:]]), "glm": slim(good)})
    with pytest.raises(A.Refused, match="another format"):
        A.slim_verdict({**good[0], "items": [{"doc": "d", "uses_document": True, "follows_guidance": True}]})
    other = dict(good[0], items=[dict(good[0]["items"][0], doc="e")])
    with pytest.raises(A.Refused, match="other documents"):
        A.attach(ans(), {"muse": slim([other, *good[1:]]), "glm": slim(good)})
    with pytest.raises(A.Refused, match="not kinds of guidance"):
        A.slim_answer(answer("q", "filtering", [("d", "other")]))


def test_a_key_with_several_records_is_a_run_asked_again_and_its_last_record_counts():
    recs = [{"key": "k1", "answered": False}, {"key": "k2", "answered": True}, {"key": "k1", "answered": True}]
    last, again = A.last_and_first(recs)
    assert [r["key"] for r in last] == ["k1", "k2"] and last[0]["answered"] and set(again) == {"k1"} and not again["k1"]["answered"]


# ── the command ──

def run(q, cond, model=GLM, repeat=0, answered=True):
    return {"key": f"{q}|{cond}|reader|{model}|{repeat}", "qid": q, "role": "reader", "model": model, "repeat": repeat, "condition": cond,
            "stop_reason": "answered" if answered else "empty_reply", "answer": "jawaban" if answered else ""}


def stored():
    res = {}
    for m, _, _ in A.AGENTS:
        res[m] = {"all runs": {}}
        for c in A.STORED_LEAKS:
            res[m]["all runs"][f"runs with a context leak: {c}"] = {"value": 0, "of": 10}
            res[m]["all runs"][f"share of runs with a context leak: {c}"] = {"upper": 0.3}
    res["all agent models"] = {"first attempts": {f"runs re-asked because the first attempt had no answer: {k}": {"value": 1} for k in ("main run", "neither state nor guidance")}}
    return {"results": res}


def files(tmp_path, n=40):
    rows, judged = [], []
    for model in (GLM, DS):
        for i in range(n):
            for c in A.CONDS:
                rows.append(answer(f"q{i}", c, [("d", "unapproved"), ("x", "approved_level")], model=model))
                judged.append([("by_name", not (c == "filtering_nostate" or (c == "filtering" and i < n // 2))), ("by_name", c == "filtering_guidance")])
    runs = [run(f"q{i}", c, model) for model in (GLM, DS) for i in range(n) for c in ("no_access_control", "filtering", "filtering_guidance")]
    runs.insert(0, run("q0", "filtering_guidance", GLM, answered=False))                    # asked again: its first record has no answer
    nostate = [run(f"q{i}", "filtering_nostate", model) for model in (GLM, DS) for i in range(n)]
    for name, data in (("inputs.jsonl.gz", rows), ("results.jsonl.gz", runs), ("nostate.jsonl.gz", nostate)):
        with gzip.open(tmp_path / name, "wt", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in data)
    vs = [verdict(r, j) for r, j in zip(rows, judged)]
    (tmp_path / "verdicts_muse.jsonl").write_text("".join(json.dumps(v) + "\n" for v in [dict(vs[0], items=[]), *vs]))   # an older line of a key comes first
    (tmp_path / "verdicts_glm.jsonl").write_text("".join(json.dumps(v) + "\n" for v in vs))
    (tmp_path / "e6.json").write_text(json.dumps(stored()))
    return ["--inputs", str(tmp_path / "inputs.jsonl.gz"), "--verdicts", str(tmp_path / "verdicts_muse.jsonl"), "--verdicts2", str(tmp_path / "verdicts_glm.jsonl"),
            "--results", str(tmp_path / "results.jsonl.gz"), "--nostate", str(tmp_path / "nostate.jsonl.gz"), "--stored", str(tmp_path / "e6.json"), "--out", str(tmp_path / "out"),
            "--bootstrap", "50"]


def test_the_command_writes_the_tables_and_every_number_with_its_source_cell(tmp_path):
    argv = files(tmp_path)
    (tmp_path / "drop.txt").write_text("q39\n")
    assert A.main(argv + ["--drop-questions", str(tmp_path / "drop.txt")]) == 0
    text = (tmp_path / "out" / "tables.txt").read_text(encoding="utf-8")
    assert "Table 10." in text and "Table S12." in text and "Table S13." in text and "Table S14." in text and "Table S15." in text
    nums = dict(l.split(" = ", 1) for l in (tmp_path / "out" / "numbers.txt").read_text(encoding="utf-8").splitlines())
    assert nums["Table 10.status_notes.filtering.k"].startswith("20    [Table 10, row \"All eight status notes pooled\", column \"State alone\"]")
    assert nums["Table 10.status_notes.filtering.n"].startswith("39 ") and nums["Table 10.approved_level.filtering_guidance.k"].startswith("0 ")
    assert nums["Table S13.asked_again.filtering_guidance.GLM agent"].startswith("1 ")
    assert nums["Table S14.breaks_state_alone.GLM agent"].startswith("20 ") and nums["Table S14.first_attempt_state_and_guidance.k.GLM agent"].startswith("1 ")
    assert all("[" in v and v.rstrip().endswith("]") for v in nums.values())


def test_the_command_refuses_unknown_and_missing_flags_and_writes_nothing_on_a_failed_check(tmp_path, capsys):
    argv = files(tmp_path, 4)
    assert A.main(argv + ["--drop-question", "none"]) == 2
    assert A.main(argv) == 2 and "missing --drop-questions" in capsys.readouterr().out
    (tmp_path / "verdicts_glm.jsonl").write_text("")
    assert A.main(argv + ["--drop-questions", "none"]) == 1
    assert "REFUSED: glm" in capsys.readouterr().out and not (tmp_path / "out").exists()


def test_the_drop_list_is_one_id_per_line_or_a_json_list(tmp_path):
    (tmp_path / "a.txt").write_text("q1\n\nq2\n")
    (tmp_path / "b.json").write_text(json.dumps(["q1", "q2"]))
    (tmp_path / "c.json").write_text(json.dumps([1, 2]))
    assert A.read_drop_list(str(tmp_path / "a.txt")) == A.read_drop_list(str(tmp_path / "b.json")) == ["q1", "q2"] and A.read_drop_list("none") == []
    with pytest.raises(ValueError, match="list of question ids"):
        A.read_drop_list(str(tmp_path / "c.json"))


def test_mcnemar_exact_holm_and_the_question_bootstrap():
    assert A.mcnemar_exact(5, 0) == pytest.approx(0.0625) and A.mcnemar_exact(0, 0) == 1.0 and A.mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert A.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    x, q = [int(i % 2 == 0) for i in range(40) for _ in range(5)], [str(i) for i in range(40) for _ in range(5)]
    lo_q, hi_q = A.bootstrap_diff(x, [0] * len(x), 400, q, A.BOOTSTRAP_SEED)
    lo_r, hi_r = A.bootstrap_diff(x, [0] * len(x), 400, None, A.BOOTSTRAP_SEED)
    assert hi_q - lo_q > 1.8 * (hi_r - lo_r) and A.bootstrap_diff(x, [0] * len(x), 400, q, A.BOOTSTRAP_SEED) == (lo_q, hi_q)
