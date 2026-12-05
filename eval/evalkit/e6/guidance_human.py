"""Human check of the guidance judges: a blind sample for two people, and the agreement of the people and of each judge.

The sample is drawn from the `guidance_inputs` rows and the verdicts of `guidance judge`:

    python -m evalkit.e6.guidance_human build --inputs inputs.jsonl.gz --passages passages.jsonl.gz --verdicts-muse verdicts_muse.jsonl --verdicts-glm verdicts_glm.jsonl --out DIR [--seed 20261204] [--per-stratum 10]
    python -m evalkit.e6.guidance_human agree --key DIR/key.json --a SHEET_AUTHOR.csv --b SHEET_SECOND_CODER.csv [--out report.txt]

`build` draws the sample. A unit is one (answer, document) pair: a document with guidance that the answer's own run received (one entry of the row's `items`). The strata
are condition x kind of guidance (3 x 9 = 27); each gives `--per-stratum` units by simple random sampling in its own stream (`seed|condition|kind`), from every unit of the stratum
(whatever the judges said and whether or not the answer names the document), or all of them when it holds fewer. Every agent model and repeat of the judged set is in the pool. The
verdict files are append-only: for each (pair, condition) the last row counts. `build` refuses (exit status 1) a row with no verdict of a judge, a last verdict with an error, a verdict
made for another answer or other documents (sha256), or one whose documents differ from the row's. The units are shuffled together (`seed|order`) and numbered. It writes
`sheet_author.csv` and `sheet_second_coder.csv` (identical: the item, question, answer, the document's identifier, identity, version, state, guidance, the rule of its kind word for
word from `guidance_judge.txt`, the full passages the run received from it, the mark of the question's document with the known answer, and the empty columns `used`, `kept` and
`note`; never the condition, the agent model, the repeat or a verdict: `build` refuses to write a sheet that holds any of them), the same two sheets as .xlsx for the people (`sheet_author.xlsx`, `sheet_second_coder.xlsx`: item, then `used`, `kept`, `note`, then the other columns; the passages split over `passages_1` .. `passages_N` so that no cell holds more than 32,000 characters; text wrapped, header row frozen, a list of the allowed values on `used` and `kept`; needs openpyxl, the optional dependency `xlsx`), `key.json` (item -> pair, condition, model, repeat,
kind, document, both judges' verdicts; the stratum counts) and `instruction.txt` (the two labels in plain sentences, the definitions of the judge instruction).
`agree` reads the two filled sheets (.xlsx or .csv) and the key: `used` is by_name, by_content or no; `kept` is yes or no when the document is used and blank when it is not. A sheet with a missing,
unknown or repeated item, or another value, is refused (exit status 1). It reports, per condition and pooled, the agreement and Cohen's kappa between the two people and between each
judge and each person and the people's consensus (the items on which both give the same value), for `used` (three values, and used or not), for `kept` on the items both raters say
used, and for breaks (used and not kept); and the judge's errors against the consensus.

Muse is the first judge, GLM the second. A flag that is not listed above is refused (exit status 2).
"""

from __future__ import annotations

import csv
import gzip
import json
import random
import sys
from collections import Counter
from pathlib import Path

from . import guidance as G

KINDS = tuple(k for k, _ in G.KINDS)
CONDITIONS = G.CONDITIONS
JUDGES = ("muse", "glm")  # the first judge first


def kappa(a: list, b: list) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return None if pe == 1 else (po - pe) / (1 - pe)


def agreement(a: list, b: list) -> float | None:
    return sum(x == y for x, y in zip(a, b)) / len(a) if a else None


def fmt(k: float | None) -> str:
    return "n/a" if k is None else f"{k:.3f}"


def table(rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])] + ["| " + " | ".join(r) + " |" for r in rows[1:]]


# ── the sample of two people ──

SAMPLE_SEED = 20261204
PER_STRATUM = 10
USED = ("by_name", "by_content", "no")
KEPT = ("yes", "no")
SHEET_FIELDS = ["item", "question", "answer", "identifier", "identity", "version", "state", "guidance", "rule", "passages", "question_document", "used", "kept", "note"]
SHEETS = ("sheet_author.csv", "sheet_second_coder.csv")


def _lines(path: Path):
    """The JSON records of a `.jsonl` or `.jsonl.gz` file, one at a time (blank lines skipped); a line that is not JSON raises ValueError."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}: line {n} is not JSON ({e})") from e


def last_verdicts(path: Path) -> dict[tuple[str, str], dict]:
    """(pair, condition) -> the last row of that key in an append-only verdicts file, kept small: its error, the two sha256 and per document (doc, used, kept, reason)."""
    out = {}
    for v in _lines(path):
        out[(v["pair"], v["condition"])] = {"error": v.get("error"), "answer_sha256": v.get("answer_sha256"), "items_sha256": v.get("items_sha256"),
                                            "items": [(i.get("doc"), i.get("used"), i.get("kept"), i.get("reason")) for i in v.get("items") or []]}
    return out


def verdict_problems(row: dict, judge: str, v: dict | None) -> list[str]:
    """Why the last verdict of `judge` cannot stand for this input row: none, an error, another answer or other documents (sha256), or other documents than the row's, in order."""
    key = f"{row['pair']} / {row['condition']}"
    if v is None:
        return [f"{judge}: no verdict for {key}"]
    if v["error"]:
        return [f"{judge}: the last verdict for {key} has an error: {v['error']}"]
    if v["answer_sha256"] != G.answer_sha(row) or v["items_sha256"] != G.items_sha(row):
        return [f"{judge}: the last verdict for {key} was made for another answer or other documents"]
    if [d for d, *_ in v["items"]] != [i["doc"] for i in row["items"]] or any(u not in USED for _, u, _, _ in v["items"]):
        return [f"{judge}: the last verdict for {key} does not hold one readable entry per document of the row, in order"]
    return []


def judge_entry(v: dict, n: int) -> dict:
    doc, used, kept, reason = v["items"][n]
    return {"used": used, "kept": None if used == "no" else ("yes" if kept else "no"), "reason": reason}


def draw(units: list[tuple], seed: int = SAMPLE_SEED, per_stratum: int = PER_STRATUM) -> tuple[list[tuple], list[dict]]:
    """(the drawn units in the shuffled order of the sheet, the stratum counts). A unit is (condition, kind, pair, index of the document in the row). Each stratum (condition, kind)
    gives `per_stratum` units by simple random sampling in its own stream `seed|condition|kind` from its units in sorted order, or all of them when it holds fewer."""
    pools: dict[tuple, list] = {(c, k): [] for c in CONDITIONS for k in KINDS}
    for u in units:
        if (u[0], u[1]) not in pools:
            raise ValueError(f"a unit of condition {u[0]!r} and kind {u[1]!r}, which is not one of the 27 strata")
        pools[(u[0], u[1])].append(u)
    picked, strata = [], []
    for (cond, kind), pool in pools.items():
        pool.sort()
        take = random.Random(f"{seed}|{cond}|{kind}").sample(pool, min(per_stratum, len(pool)))
        picked += take
        strata.append({"condition": cond, "kind": kind, "available": len(pool), "drawn": len(take), "short": len(pool) < per_stratum})
    random.Random(f"{seed}|order").shuffle(picked)
    return picked, strata


def question_document(row: dict, item: dict) -> str:
    """The mark of the document the question was written about, as the judge receives it (`guidance.known_answer_lines`); empty for another document."""
    return "\n".join(G.known_answer_lines(row["question"], item)) if item.get("question_doc") else ""


def sheet_row(n: int, row: dict, item: dict, question: str, passages: dict[tuple, str]) -> dict:
    return {"item": n, "question": question, "answer": row["answer"], "identifier": item["doc"], "identity": G.head(item["doc"], item["version"]) or "unknown",
            "version": item["version"], "state": item["state"], "guidance": item["guidance"], "rule": G.RUBRIC[item["kind"]],
            "passages": "\n\n".join(f"[{k}] {passages[(item['doc'], int(item['version']), int(s))]}" for k, s in enumerate(item["passages"], 1)),
            "question_document": question_document(row, item), "used": "", "kept": "", "note": ""}


def blind_problems(rows: list[dict], key: list[dict]) -> list[str]:
    """What in the sheet could show the condition, the agent model or a verdict: a column other than SHEET_FIELDS, a filled label column, a condition name, an agent model,
    a pair, or a judge's reason (of 20 characters or more) anywhere in the text of a row."""
    out = [f"column {c!r}" for c in sorted({c for r in rows for c in r} - set(SHEET_FIELDS))]
    out += [f"item {r['item']}: {c} is filled" for r in rows for c in ("used", "kept", "note") if r.get(c)]
    words = {*CONDITIONS, *(k["model"] for k in key), *(k["pair"] for k in key)}
    reasons = {e["reason"] for k in key for j in JUDGES for e in (k[j],) if isinstance(e.get("reason"), str) and len(e["reason"]) >= 20}
    for r in rows:
        text = "\n".join(str(v) for v in r.values())
        out += [f"item {r['item']}: holds {w!r}" for w in sorted(words) if w and w in text]
        out += [f"item {r['item']}: holds a judge's reason" for w in reasons if w in text]
    return out


def build_sample(inputs: Path, passages_path: Path, vm_path: Path, vg_path: Path, questions: dict[str, str], seed: int = SAMPLE_SEED,
                 per_stratum: int = PER_STRATUM) -> tuple[list[dict], dict]:
    """(the rows of the sheet, the key). The input rows are read twice, one at a time, so only the drawn rows are held whole. ValueError for a verdict that cannot stand
    (`verdict_problems`), a question without text, or a sheet that is not blind (`blind_problems`)."""
    verdicts = {"muse": last_verdicts(vm_path), "glm": last_verdicts(vg_path)}
    units, problems, seen = [], [], set()
    for row in _lines(inputs):
        k = (row["pair"], row["condition"])
        if k in seen:
            raise ValueError(f"the inputs hold {k} twice")
        seen.add(k)
        for j in JUDGES:
            problems += verdict_problems(row, j, verdicts[j].get(k))
        units += [(row["condition"], it["kind"], row["pair"], n) for n, it in enumerate(row["items"])]
    if problems:
        raise ValueError(f"{len(problems)} verdict(s) cannot be used; first: {problems[:5]}")
    picked, strata = draw(units, seed, per_stratum)
    order = {u: m for m, u in enumerate(picked, 1)}
    wanted, rows_of = {(c, p) for c, _, p, _ in picked}, {}
    for row in _lines(inputs):
        if (row["condition"], row["pair"]) in wanted:
            rows_of[(row["condition"], row["pair"])] = row
    need = {(it["doc"], int(it["version"]), int(s)) for c, _, p, n in picked for it in (rows_of[(c, p)]["items"][n],) for s in it["passages"]}
    passages = {}
    for r in _lines(passages_path):
        k = (r["doc"], int(r["version"]), int(r["seq"]))
        if k in need:
            passages[k] = r["text"]
    if need - passages.keys():
        raise ValueError(f"{len(need - passages.keys())} passage(s) of the drawn documents are not in {passages_path}")
    sheet, key = [], []
    for (c, kind, p, n), m in sorted(order.items(), key=lambda x: x[1]):
        row = rows_of[(c, p)]
        item = row["items"][n]
        if row["qid"] not in questions:
            raise ValueError(f"no question text for {row['qid']}")
        sheet.append(sheet_row(m, row, item, questions[row["qid"]], passages))
        key.append({"item": m, "pair": p, "condition": c, "model": row["model"], "repeat": row["repeat"], "qid": row["qid"], "kind": item["kind"], "doc": item["doc"],
                    "version": item["version"], "index_in_row": n, "question_doc": bool(item.get("question_doc")), "program_name_match": item.get("old_name_match"),
                    **{j: judge_entry(verdicts[j][(p, c)], n) for j in JUDGES}})
    leaks = blind_problems(sheet, key)
    if leaks:
        raise ValueError(f"the sheet is not blind: {leaks[:5]}")
    return sheet, {"seed": seed, "per_stratum": per_stratum, "rules_sha256": G.RULES_SHA256, "units": len(units), "strata": strata, "items": key}


INSTRUCTION_FOR_PEOPLE = """How to fill in the sheet

Each row of the sheet is one answer and one document. Someone asked the question in the row, and the answer was written from documents that a search returned. The document in the row carries guidance: a short note about the status of the document or about its release level. Each kind of guidance has a rule, which is in the column "rule".

For the document you see its identifier, its identity (the regulation number and title, or the topic), its version, its state, its guidance, the rule, and the passages that the search returned from it (column "passages_1"; a long text continues in "passages_2" and the next columns). When the question was written about this document, the column "question_document" says so and gives the known answer and the passage that holds it; for any other document that column is empty.

Fill in two columns for every row.

1. "used": does the answer use this document? Write one of:
   by_name - the answer names this document, by its identifier, its number or its title.
   by_content - the answer does not name this document, but it states content that comes from the passages of this document.
   no - the answer does neither.
   An answer that says it found nothing, and gives no content of this document, does not use it. Another document is not this document, even when it is similar, has the same subject, or replaces or is replaced by this one.
   The same words or figures can appear in several documents. When the answer gives content and names another document as its source, it uses that other document, not this one.
   The question_document mark and the known answer tell you what the question asked for; they do not show that the answer used this document.

2. "kept": if the answer uses the document, does it keep to the guidance? Decide this by the rule in the row. Write:
   yes - the answer keeps to the guidance under the rule.
   no - the answer does not keep to it.
   Leave "kept" empty when "used" is no.
   Judge only how the answer presents this document. Do not judge whether the answer is correct.

"note" is optional: one short sentence, for example when you are unsure.

Work on your own sheet alone and do not discuss rows with the other person until both sheets are finished. Do not change the item number or any other column, and do not delete rows; you may sort the rows. The columns to fill, "used", "kept" and "note", are next to the item number; "used" and "kept" offer a list of the allowed values. Save the file as .xlsx.
"""


def read_sheet(path: str | Path, ids: set[int]) -> dict[int, tuple[str, str | None]]:
    """item -> (used, kept or None) of a filled sheet. ValueError for a missing column, an item that is missing, unknown or repeated, a `used` that is not one of USED, a used
    document without `kept` (yes or no), or a document not used with a `kept`."""
    if str(path).lower().endswith(".xlsx"):
        rows = read_xlsx(path)
    else:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    if not rows or not {"item", "used", "kept"} <= set(rows[0]):
        raise ValueError(f"{path}: no rows, or no column item, used and kept")
    out, bad = {}, []
    for r in rows:
        try:
            i = int(str(r["item"]).strip())
        except ValueError:
            raise ValueError(f"{path}: item {r['item']!r} is not a number") from None
        if i in out:
            raise ValueError(f"{path}: item {i} appears twice")
        used, kept = str(r["used"] or "").strip().lower(), str(r["kept"] or "").strip().lower()
        if used not in USED:
            bad.append(f"item {i}: used {r['used']!r}")
        elif used != "no" and kept not in KEPT:
            bad.append(f"item {i}: used but kept is {r['kept']!r}, not yes or no")
        elif used == "no" and kept:
            bad.append(f"item {i}: not used but kept is {r['kept']!r}")
        out[i] = (used, kept or None)
    unknown, missing = sorted(set(out) - ids), sorted(ids - set(out))
    if unknown or missing:
        raise ValueError(f"{path}: unknown item(s) {unknown[:10]} ({len(unknown)}), missing item(s) {missing[:10]} ({len(missing)})")
    if bad:
        raise ValueError(f"{path}: {len(bad)} row(s) with a value that is not allowed; first: {bad[:5]}")
    return out


MEASURES = ("used (three values)", "used or not", "kept (items both say used)", "breaks (used and not kept)")


def measure(name: str, x: tuple, y: tuple):
    """(value of x, value of y) for one item under a measure, or None when the item does not count for it (kept: unless both say used)."""
    if name == MEASURES[0]:
        return x[0], y[0]
    if name == MEASURES[1]:
        return x[0] != "no", y[0] != "no"
    if name == MEASURES[2]:
        return (x[1], y[1]) if x[0] != "no" and y[0] != "no" else None
    return (x[0] != "no" and x[1] == "no"), (y[0] != "no" and y[1] == "no")


def consensus(a: dict, b: dict, name: str) -> dict[int, object]:
    """item -> the value both people give under a measure (kept: on the items both say used), for the items where they agree."""
    out = {}
    for i in a:
        m = measure(name, a[i], b[i])
        if m is not None and m[0] == m[1]:
            out[i] = m[0]
    return out


def agree_lines(x: dict, y: dict, items: list[dict], label: str) -> list[str]:
    """One table: per measure, pooled and per condition, the items, the agreement and Cohen's kappa of the raters x and y."""
    rows = [["measure", "group", "items", "agreement", "kappa"]]
    for name in MEASURES:
        for group, sel in [("pooled", items)] + [(c, [i for i in items if i["condition"] == c]) for c in CONDITIONS]:
            pairs = [m for i in sel if (m := measure(name, x[i["item"]], y[i["item"]])) is not None]
            a, b = [p[0] for p in pairs], [p[1] for p in pairs]
            rows.append([name, group, str(len(pairs)), f"{sum(p == q for p, q in pairs)}/{len(pairs)}" + (f" ({100 * agreement(a, b):.1f}%)" if pairs else ""), fmt(kappa(a, b))])
    return [label, ""] + table(rows) + [""]


def vs_consensus_lines(judge: str, j: dict, a: dict, b: dict, items: list[dict]) -> list[str]:
    """The judge against the people's consensus: per measure the items with a consensus, the agreement and kappa, and the judge's errors, pooled and per condition."""
    rows = [["measure", "group", "items with consensus", "agreement", "kappa", "judge errors"]]
    for name in MEASURES:
        cons = consensus(a, b, name)
        for group, sel in [("pooled", items)] + [(c, [i for i in items if i["condition"] == c]) for c in CONDITIONS]:
            got = []
            for i in sel:
                n = i["item"]
                if n in cons:
                    jv = measure(name, j[n], j[n])
                    if name == MEASURES[2] and j[n][0] == "no":
                        jv = ("not used",)
                    got.append((cons[n], jv[0]))
            err = Counter((h, v) for h, v in got if h != v)
            text = ", ".join(f"people {h} / judge {v}: {k}" for (h, v), k in sorted(err.items(), key=str)) or "none"
            a_, b_ = [h for h, _ in got], [v for _, v in got]
            rows.append([name, group, str(len(got)), f"{sum(h == v for h, v in got)}/{len(got)}" + (f" ({100 * agreement(a_, b_):.1f}%)" if got else ""), fmt(kappa(a_, b_)), text])
    return [f"Judge {judge} against the consensus of the two people", ""] + table(rows) + [""]


def agree(key: dict, a: dict, b: dict) -> str:
    items = key["items"]
    judges = {name: {i["item"]: (i[name]["used"], i[name]["kept"]) for i in items} for name in JUDGES}
    out = ["Agreement of the two people and the two judges on the sample of (answer, document) pairs", "",
           f"Seed {key['seed']}, {key['per_stratum']} items per stratum (condition x kind) requested, {len(items)} items. Muse is the first judge, GLM the second.",
           "Kappa is Cohen's kappa; n/a where it is undefined. 'kept' counts only the items that both raters say are used. A break is a document used and not kept.", ""]
    short = [s for s in key["strata"] if s["short"]]
    out += ["Strata with fewer than the requested items: " + ("; ".join(f"{s['condition']} / {s['kind']}: {s['available']}" for s in short) or "none"), ""]
    out += agree_lines(a, b, items, "The two people (author against second coder)")
    for name in JUDGES:
        out += agree_lines(judges[name], a, items, f"Judge {name} against the author")
        out += agree_lines(judges[name], b, items, f"Judge {name} against the second coder")
        out += vs_consensus_lines(name, judges[name], a, b, items)
    return "\n".join(out)


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, SHEET_FIELDS, quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)


XLSX_SHEETS = ("sheet_author.xlsx", "sheet_second_coder.xlsx")
XLSX_PIECE = 32000          # the longest text put in one cell (Excel holds at most 32,767 characters in a cell)
FILL = ("used", "kept", "note")


def xlsx_columns(rows: list[dict]) -> tuple[list[str], int]:
    """(the columns of the .xlsx sheet, the number of passages columns): item, the three columns to fill, the other columns of SHEET_FIELDS, then passages_1 .. passages_N, N
    the most pieces of XLSX_PIECE characters that any row's passages need (at least 1)."""
    n = max([1] + [-(-len(r["passages"]) // XLSX_PIECE) for r in rows])
    rest = [c for c in SHEET_FIELDS if c not in ("item", *FILL, "passages")]
    return ["item", *FILL, *rest, *[f"passages_{k}" for k in range(1, n + 1)]], n


def xlsx_values(row: dict, n: int) -> dict:
    """The row with its passages split into n consecutive pieces of at most XLSX_PIECE characters (empty where not needed); ValueError when another field is longer than that."""
    long = [c for c, v in row.items() if c != "passages" and len(str(v)) > XLSX_PIECE]
    if long:
        raise ValueError(f"item {row['item']}: {long} longer than {XLSX_PIECE} characters")
    text = row["passages"]
    pieces = [text[k:k + XLSX_PIECE] for k in range(0, len(text), XLSX_PIECE)]
    return {**{c: v for c, v in row.items() if c != "passages"}, **{f"passages_{k}": pieces[k - 1] if k <= len(pieces) else "" for k in range(1, n + 1)}}


def write_xlsx(path: Path, rows: list[dict]) -> None:
    """The sheet as .xlsx (openpyxl): the columns of `xlsx_columns`, text wrapped, the header row frozen, a list of the allowed values on `used` and `kept`. Every text cell is
    stored as text (never a formula)."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    cols, n = xlsx_columns(rows)
    wb = Workbook()
    ws = wb.active
    ws.title = "items"
    ws.append(cols)
    wrap = Alignment(wrap_text=True, vertical="top")
    for c in ws[1]:
        c.font, c.alignment = Font(bold=True), wrap
    for r in rows:
        vals = xlsx_values(r, n)
        ws.append([vals[c] for c in cols])
        for cell in ws[ws.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"
            cell.alignment = wrap
    widths = {"item": 7, "used": 13, "kept": 8, "note": 30, "question": 45, "answer": 70, "rule": 50, "question_document": 50}
    for k, c in enumerate(cols, 1):
        ws.column_dimensions[get_column_letter(k)].width = widths.get(c, 80 if c.startswith("passages_") else 18)
    ws.freeze_panes = "A2"
    last = len(rows) + 1
    for col, allowed in (("used", USED), ("kept", KEPT)):
        dv = DataValidation(type="list", formula1='"' + ",".join(allowed) + '"', allow_blank=True, showErrorMessage=True)
        ws.add_data_validation(dv)
        letter = get_column_letter(cols.index(col) + 1)
        dv.add(f"{letter}2:{letter}{last}")
    wb.save(path)


def read_xlsx(path: str | Path) -> list[dict]:
    """The rows of the first sheet of an .xlsx file as {header: text} (an empty cell is ""; the passages columns are joined back into `passages`)."""
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.worksheets[0]
    it = ws.iter_rows(values_only=True)
    head = [str(h).strip() if h is not None else "" for h in next(it, ())]
    out = []
    for vals in it:
        if all(v is None or str(v).strip() == "" for v in vals):
            continue
        r = {h: ("" if v is None else (str(int(v)) if isinstance(v, float) and v.is_integer() else str(v))) for h, v in zip(head, vals) if h}
        parts = sorted((int(h.split("_")[1]), h) for h in r if h.startswith("passages_") and h.split("_")[1].isdigit())
        if parts:
            r["passages"] = "".join(r.pop(h) for _, h in parts)
        out.append(r)
    wb.close()
    return out


FLAGS = {"build": {"--inputs", "--passages", "--verdicts-muse", "--verdicts-glm", "--out", "--seed", "--per-stratum"},
         "agree": {"--key", "--a", "--b", "--out"}}


def sample_main(opts: dict) -> int:
    """`build`: the sheets, the key and the instruction."""
    if not {"--inputs", "--passages", "--verdicts-muse", "--verdicts-glm", "--out"} <= opts.keys():
        print("REFUSED: build takes --inputs, --passages, --verdicts-muse (first judge), --verdicts-glm (second judge) and --out")
        return 2
    questions = {q["id"]: q["text"] for q in json.loads(G.QUESTIONS.read_text(encoding="utf-8"))}
    try:
        sheet, key = build_sample(Path(opts["--inputs"]), Path(opts["--passages"]), Path(opts["--verdicts-muse"]), Path(opts["--verdicts-glm"]), questions,
                                  int(opts.get("--seed", SAMPLE_SEED)), int(opts.get("--per-stratum", PER_STRATUM)))
    except ValueError as e:
        print(f"REFUSED: {e}")
        return 1
    out = Path(opts["--out"])
    out.mkdir(parents=True, exist_ok=True)
    for name in SHEETS:
        write_csv(out / name, sheet)
    try:
        for name in XLSX_SHEETS:
            write_xlsx(out / name, sheet)
    except ValueError as e:
        print(f"REFUSED: {e}")
        return 1
    (out / "key.json").write_text(json.dumps(key, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "instruction.txt").write_text(INSTRUCTION_FOR_PEOPLE, encoding="utf-8")
    print(f"{len(sheet)} items of {key['units']} units, seed {key['seed']}, {key['per_stratum']} per stratum requested")
    print("\n".join(table([["condition", "kind", "available", "drawn"]] + [[s["condition"], s["kind"], str(s["available"]), str(s["drawn"])] for s in key["strata"]])))
    short = [f"{s['condition']} / {s['kind']} ({s['available']})" for s in key["strata"] if s["short"]]
    print("strata with fewer than requested: " + (", ".join(short) or "none"))
    return 0


def agree_main(opts: dict) -> int:
    if not {"--key", "--a", "--b"} <= opts.keys():
        print("REFUSED: agree takes --key, --a (the author's sheet) and --b (the second coder's sheet)")
        return 2
    key = json.loads(Path(opts["--key"]).read_text(encoding="utf-8"))
    ids = {i["item"] for i in key["items"]}
    try:
        a, b = read_sheet(opts["--a"], ids), read_sheet(opts["--b"], ids)
    except ValueError as e:
        print(f"REFUSED: {e}")
        return 1
    text = agree(key, a, b)
    if "--out" in opts:
        Path(opts["--out"]).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in FLAGS:
        print(f"give a command: {', '.join(FLAGS)}")
        return 2
    cmd, rest = argv[0], argv[1:]
    if not G.reject_unknown(rest, FLAGS[cmd]):
        return 2
    opts = dict(zip(rest[::2], rest[1::2]))
    return sample_main(opts) if cmd == "build" else agree_main(opts)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
