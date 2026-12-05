"""The sample of two people over the judging of each answer's own run (`guidance_human build --inputs`, `agree`). No model call, no network."""

import csv
import gzip
import json

import pytest

from evalkit.e6 import guidance as G
from evalkit.e6 import guidance_human as H

MODELS = ("z-ai/glm-5.3-flash", "other/agent-model")
Q = {f"q{k}": f"Berapa tarif yang berlaku menurut catatan {k}?" for k in range(9)}


def write_jsonl(path, rows, gz=False):
    with (gzip.open(path, "wt", encoding="utf-8") if gz else open(path, "w", encoding="utf-8")) as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def verdict(row, used=lambda n: "by_content" if n else "by_name", error=None):
    items = [] if error else [{"doc": i["doc"], "used": used(n), "kept": None if used(n) == "no" else n % 2 == 0, "reason": f"reason number {n} for {i['doc']} of the row"}
                              for n, i in enumerate(row["items"])]
    return {"pair": row["pair"], "condition": row["condition"], "items": items, "error": error, "answer_sha256": G.answer_sha(row), "items_sha256": G.items_sha(row)}


def records(per=4, skip=()):
    """`per` rows per condition, model and kind (two documents of the kind in each row, the first of them the question's document), and their passages."""
    rows, passages = [], []
    for cond in H.CONDITIONS:
        for m, model in enumerate(MODELS):
            for k, kind in enumerate(H.KINDS):
                if (cond, kind) in skip:
                    continue
                for r in range(per):
                    docs = [f"doc-{k}{m}{r}{d}" for d in range(2)]
                    items = [{"doc": d, "version": 1, "state": "review", "state_from": "tool", "guidance": f"note of {kind}", "kind": kind, "via": ["search"], "passages": [0, 1],
                              "question_doc": n == 0, "old_name_match": n == 0, "in_old_list": None} for n, d in enumerate(docs)]
                    rows.append({"pair": f"q{k}|reader|{model}|{r}", "condition": cond, "key": f"k{cond}{m}{k}{r}", "qid": f"q{k}", "role": "reader", "user": "U1", "model": model,
                                 "repeat": r, "workflow": "regulation_single", "answer": f"Menurut {docs[0]} tarifnya tujuh persen.", "stop_reason": "answered",
                                 "question": {"doc": docs[0], "kind": "content", "answer": "tujuh persen", "evidence_passage": "Tarif tujuh persen.", "by_version": None},
                                 "received_question_doc": True, "items": items, "unnoted": [], "old_pair": None})
                    passages += [{"doc": d, "version": 1, "seq": s, "text": f"Pasal {s} dari {d}: tarif tujuh persen."} for d in docs for s in (0, 1)]
    return rows, passages


def files(tmp_path, per=4, skip=(), vm_rows=None, vg_rows=None):
    rows, passages = records(per, skip)
    inputs = write_jsonl(tmp_path / "inputs.jsonl.gz", rows, gz=True)
    ps = write_jsonl(tmp_path / "passages.jsonl.gz", passages, gz=True)
    vm = write_jsonl(tmp_path / "vm.jsonl", vm_rows(rows) if vm_rows else [verdict(r) for r in rows])
    vg = write_jsonl(tmp_path / "vg.jsonl", vg_rows(rows) if vg_rows else [verdict(r, used=lambda n: "no" if n else "by_content") for r in rows])
    return rows, inputs, ps, vm, vg


def build(tmp_path, seed=H.SAMPLE_SEED, per_stratum=3, **kw):
    _, inputs, ps, vm, vg = files(tmp_path, **kw)
    return H.build_sample(inputs, ps, vm, vg, Q, seed, per_stratum)


def test_every_stratum_gives_the_requested_number_and_a_short_stratum_gives_all_and_is_marked(tmp_path):
    sheet, key = build(tmp_path, per=1, per_stratum=3, skip={("filtering", "repealed")})
    counts = {(s["condition"], s["kind"]): (s["available"], s["drawn"], s["short"]) for s in key["strata"]}
    assert len(counts) == 27
    # one row per model, two documents per row: 4 units per stratum
    assert all(v == (4, 3, False) for k, v in counts.items() if k != ("filtering", "repealed"))
    assert counts[("filtering", "repealed")] == (0, 0, True)
    assert len(sheet) == len(key["items"]) == 26 * 3 and [r["item"] for r in sheet] == list(range(1, 79))
    assert {(i["condition"], i["kind"]) for i in key["items"]} == {k for k in counts if k != ("filtering", "repealed")}
    sheet, key = build(tmp_path, per=1, per_stratum=5)
    assert all(s["available"] == s["drawn"] == 4 and s["short"] for s in key["strata"]) and len(sheet) == 27 * 4


def test_the_pool_holds_every_document_of_every_model_and_repeat_whatever_the_judges_said(tmp_path):
    rows, _ = records(per=2)
    units = [(r["condition"], i["kind"], r["pair"], n) for r in rows for n, i in enumerate(r["items"])]
    picked, strata = H.draw(units, per_stratum=8)                 # 2 models x 2 repeats x 2 documents = every unit of the stratum
    assert all(s["drawn"] == 8 for s in strata) and sorted(picked) == sorted(units)
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    _, key_a = build(tmp_path / "a", per=3)
    _, key_b = build(tmp_path / "b", per=3, vm_rows=lambda rs: [verdict(r, used=lambda n: "no") for r in rs])
    assert [(i["pair"], i["condition"], i["doc"]) for i in key_a["items"]] == [(i["pair"], i["condition"], i["doc"]) for i in key_b["items"]]
    assert {i["model"] for i in key_a["items"]} == set(MODELS) and {i["repeat"] for i in key_a["items"]} == {0, 1, 2}
    assert {i["question_doc"] for i in key_a["items"]} == {True, False}


def test_the_same_seed_gives_the_same_sheet_and_key_and_another_seed_another(tmp_path):
    for d in ("a", "b", "c"):
        (tmp_path / d).mkdir()
    s1, k1 = build(tmp_path / "a", seed=20261204)
    s2, k2 = build(tmp_path / "b", seed=20261204)
    s3, k3 = build(tmp_path / "c", seed=7)
    assert s1 == s2 and k1 == k2
    assert [(i["pair"], i["condition"], i["doc"]) for i in k1["items"]] != [(i["pair"], i["condition"], i["doc"]) for i in k3["items"]]


def test_the_sheet_holds_no_condition_model_repeat_or_verdict_and_the_rule_word_for_word(tmp_path):
    sheet, key = build(tmp_path)
    assert all(list(r) == H.SHEET_FIELDS for r in sheet) and all(r["used"] == r["kept"] == r["note"] == "" for r in sheet)
    text = json.dumps(sheet, ensure_ascii=False)
    for word in (*H.CONDITIONS, *MODELS, "muse", "glm", "reason number", "|reader|", "repeat"):
        assert word not in text, word
    assert all(r["rule"] == G.RUBRIC[k["kind"]] for r, k in zip(sheet, key["items"]))
    by = {r["item"]: r for r in sheet}
    for k in key["items"]:
        r = by[k["item"]]
        assert r["identifier"] == k["doc"] and r["passages"] == f"[1] Pasal 0 dari {k['doc']}: tarif tujuh persen.\n\n[2] Pasal 1 dari {k['doc']}: tarif tujuh persen."
        assert (r["question_document"] == 'The question was written about this document.\nKnown answer: "tujuh persen"\nPassage that holds the answer: "Tarif tujuh persen."') == k["question_doc"]
        assert k["question_doc"] or r["question_document"] == ""
        assert {"muse", "glm", "condition", "model", "repeat", "pair"} <= set(k)
    assert H.blind_problems(sheet, key["items"]) == []
    leaked = [dict(sheet[0], note="filtering_guidance")] + sheet[1:]
    assert H.blind_problems(leaked, key["items"])
    leaked = [dict(sheet[0], answer=sheet[0]["answer"] + " " + key["items"][0]["muse"]["reason"])] + sheet[1:]
    assert any("reason" in p for p in H.blind_problems(leaked, key["items"]))
    assert H.blind_problems([dict(sheet[0], condition="x")], key["items"])


def test_the_last_row_of_a_verdict_file_counts(tmp_path):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
    # an unreadable reply judged again: the error row first, the good row last
    _, key = build(tmp_path / "a", vm_rows=lambda rs: [verdict(r, error="unreadable judge reply") for r in rs[:5]] + [verdict(r) for r in rs])
    assert all(i["muse"]["used"] in ("by_name", "by_content") for i in key["items"])
    # a later row overrides an earlier one: the value of the last row is in the key
    _, key = build(tmp_path / "b", vm_rows=lambda rs: [verdict(r) for r in rs] + [verdict(r, used=lambda n: "no") for r in rs])
    assert all(i["muse"] == {"used": "no", "kept": None, "reason": i["muse"]["reason"]} for i in key["items"])
    assert H.last_verdicts(tmp_path / "b" / "vm.jsonl")[(key["items"][0]["pair"], key["items"][0]["condition"])]["items"][0][1] == "no"


def test_a_last_verdict_with_an_error_a_missing_verdict_or_a_stale_one_is_refused(tmp_path):
    for d, vm in (("err", lambda rs: [verdict(r) for r in rs] + [verdict(rs[0], error="unreadable judge reply")]),
                  ("missing", lambda rs: [verdict(r) for r in rs[1:]]),
                  ("stale", lambda rs: [dict(verdict(r), answer_sha256="0" * 64) if n == 0 else verdict(r) for n, r in enumerate(rs)]),
                  ("order", lambda rs: [dict(verdict(r), items=verdict(r)["items"][::-1]) if n == 0 else verdict(r) for n, r in enumerate(rs)])):
        (tmp_path / d).mkdir()
        with pytest.raises(ValueError, match="cannot be used"):
            build(tmp_path / d, vm_rows=vm)


def test_the_build_command_writes_two_identical_sheets_the_key_and_the_instruction(tmp_path, monkeypatch, capsys):
    _, inputs, ps, vm, vg = files(tmp_path, per=1)
    monkeypatch.setattr(H.G, "QUESTIONS", tmp_path / "q.json")
    (tmp_path / "q.json").write_text(json.dumps([{"id": i, "text": t} for i, t in Q.items()]), encoding="utf-8")
    out = tmp_path / "out"
    argv = ["build", "--inputs", str(inputs), "--passages", str(ps), "--verdicts-muse", str(vm), "--verdicts-glm", str(vg), "--out", str(out), "--per-stratum", "2"]
    assert H.main(argv) == 0
    a, b = (out / H.SHEETS[0]).read_bytes(), (out / H.SHEETS[1]).read_bytes()
    assert a == b and len(json.loads((out / "key.json").read_text())["items"]) == 54
    assert all((out / n).exists() for n in H.XLSX_SHEETS)
    assert H.read_xlsx(out / H.XLSX_SHEETS[0]) == H.read_xlsx(out / H.XLSX_SHEETS[1])
    text = (out / "instruction.txt").read_text()
    assert "by_name" in text and "by_content" in text and "kept" in text
    for word in ("model", "judges", "the judge", "condition", "Muse", "GLM", "verdict"):
        assert word not in text, word
    assert H.main([*argv, "--per-cell", "2"]) == 2
    assert "strata with fewer than requested: none" in capsys.readouterr().out


def fill(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, H.SHEET_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return path


def filled(key, used=lambda i: "by_name", kept=lambda i: "yes"):
    return [{**{c: "" for c in H.SHEET_FIELDS}, "item": i["item"], "used": used(i), "kept": "" if used(i) == "no" else kept(i)} for i in key["items"]]


def test_a_sheet_with_a_missing_unknown_or_repeated_item_or_another_value_is_refused(tmp_path, capsys):
    _, key = build(tmp_path, per=1, per_stratum=1)
    ids = {i["item"] for i in key["items"]}
    good = filled(key)
    assert len(H.read_sheet(fill(tmp_path / "ok.csv", good), ids)) == 27
    bad = {"missing": good[1:], "unknown": good + [dict(good[0], item=999)], "repeated": good + [good[0]], "not a number": [dict(good[0], item="x")] + good[1:],
           "used value": [dict(good[0], used="yes")] + good[1:], "used without kept": [dict(good[0], kept="")] + good[1:],
           "kept value": [dict(good[0], kept="maybe")] + good[1:], "not used with kept": [dict(good[0], used="no", kept="yes")] + good[1:]}
    for name, rows in bad.items():
        with pytest.raises(ValueError):
            H.read_sheet(fill(tmp_path / "bad.csv", rows), ids)
    (tmp_path / "key.json").write_text(json.dumps(key), encoding="utf-8")
    assert H.main(["agree", "--key", str(tmp_path / "key.json"), "--a", str(fill(tmp_path / "a.csv", good)), "--b", str(fill(tmp_path / "b.csv", good[1:]))]) == 1
    assert "missing item" in capsys.readouterr().out
    assert H.main(["agree", "--key", str(tmp_path / "key.json"), "--a", str(tmp_path / "a.csv"), "--b", str(tmp_path / "a.csv"), "--c", "x"]) == 2


def test_agree_reports_the_people_and_each_judge_with_the_errors_against_the_consensus(tmp_path, capsys):
    _, key = build(tmp_path, per=1, per_stratum=2)
    (tmp_path / "key.json").write_text(json.dumps(key), encoding="utf-8")
    # both people copy Muse; the second coder differs on one item
    muse = {i["item"]: i["muse"] for i in key["items"]}
    a = filled(key, used=lambda i: muse[i["item"]]["used"], kept=lambda i: muse[i["item"]]["kept"])
    b = [dict(r) for r in a]
    b[0].update(used="no", kept="")
    assert H.main(["agree", "--key", str(tmp_path / "key.json"), "--a", str(fill(tmp_path / "a.csv", a)), "--b", str(fill(tmp_path / "b.csv", b)), "--out", str(tmp_path / "r.txt")]) == 0
    text = (tmp_path / "r.txt").read_text()
    pooled = lambda section, m: next(line for line in text.split(section, 1)[1].splitlines() if line.startswith(f"| {m} | pooled |"))
    assert "| 53/54 (98.1%) |" in pooled("The two people", "used or not")
    assert "| 54/54 (100.0%) | 1.000 |" in pooled("Judge muse against the author", "used (three values)")
    assert pooled("Judge muse against the consensus", "used (three values)").startswith("| used (three values) | pooled | 53 | 53/53 (100.0%) | 1.000 | none |")
    glm_line = pooled("Judge glm against the consensus", "used or not")
    assert "judge" in glm_line and "none" not in glm_line           # GLM marks the second document of each row as not used
    for c in H.CONDITIONS:
        assert f"| used or not | {c} |" in text


def test_the_xlsx_sheet_splits_long_passages_keeps_the_fill_columns_left_and_reads_back(tmp_path):
    from openpyxl import load_workbook

    sheet, key = build(tmp_path, per=1, per_stratum=1)
    sheet[0]["passages"] = "".join(f"[{k}] " + "x" * 995 for k in range(70))          # 70,000+ characters: three pieces
    sheet[1]["answer"] = "=SUM(1,2) stays text"
    H.write_xlsx(tmp_path / "s.xlsx", sheet)
    ws = load_workbook(tmp_path / "s.xlsx").worksheets[0]
    head = [c.value for c in ws[1]]
    assert head[:4] == ["item", "used", "kept", "note"] and head[-3:] == ["passages_1", "passages_2", "passages_3"] and "passages" not in head
    assert ws.freeze_panes == "A2"
    cells = [c for row in ws.iter_rows(min_row=2) for c in row]
    assert all(len(str(c.value or "")) <= H.XLSX_PIECE for c in cells) and all(c.alignment.wrap_text for c in cells)
    assert {tuple(sorted(dv.formula1.strip('"').split(","))) for dv in ws.data_validations.dataValidation} == {tuple(sorted(H.USED)), tuple(sorted(H.KEPT))}
    assert {str(dv.sqref) for dv in ws.data_validations.dataValidation} == {f"B2:B{len(sheet) + 1}", f"C2:C{len(sheet) + 1}"}
    back = H.read_xlsx(tmp_path / "s.xlsx")
    assert [r["passages"] for r in back] == [r["passages"] for r in sheet]                # the pieces join back to the full text
    assert back[1]["answer"] == "=SUM(1,2) stays text" and ws.cell(3, head.index("answer") + 1).data_type == "s"
    assert all(back[n][c] == str(sheet[n][c]) for n in range(len(sheet)) for c in H.SHEET_FIELDS)
    with pytest.raises(ValueError):
        H.write_xlsx(tmp_path / "t.xlsx", [dict(sheet[0], answer="y" * 32001)])


def test_agree_reads_filled_xlsx_sheets_and_refuses_one_with_a_missing_item(tmp_path, capsys):
    from openpyxl import load_workbook

    sheet, key = build(tmp_path, per=1, per_stratum=1)
    (tmp_path / "key.json").write_text(json.dumps(key), encoding="utf-8")
    H.write_xlsx(tmp_path / "blank.xlsx", sheet)
    wb = load_workbook(tmp_path / "blank.xlsx")
    ws = wb.worksheets[0]
    for row in ws.iter_rows(min_row=2):
        row[1].value, row[2].value = "by_name", "no"
    wb.save(tmp_path / "a.xlsx")
    b = fill(tmp_path / "b.csv", filled(key, kept=lambda i: "no"))
    assert H.main(["agree", "--key", str(tmp_path / "key.json"), "--a", str(tmp_path / "a.xlsx"), "--b", str(b), "--out", str(tmp_path / "r.txt")]) == 0
    assert "| used (three values) | pooled | 27 | 27/27 (100.0%) |" in (tmp_path / "r.txt").read_text()
    ws.delete_rows(2)
    wb.save(tmp_path / "short.xlsx")
    assert H.main(["agree", "--key", str(tmp_path / "key.json"), "--a", str(tmp_path / "short.xlsx"), "--b", str(b)]) == 1
    assert "missing item" in capsys.readouterr().out
