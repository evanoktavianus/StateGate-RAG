"""A double-coded audit of the question set: the sample, the coding sheet and the agreement.

    python -m evalkit.audit_sample build --out DIR --exclude-ids FILE [--n 400] [--seed 20261121]
    python -m evalkit.audit_sample kappa --a CODER_A.csv --b CODER_B.csv [--model MODEL.csv] [--sample sample.json] [--out report.md]
    python -m evalkit.audit_sample analyse --audit-file AUDIT.csv|AUDIT.json [--coders CODERS.csv] [--out report.md] [--reps 2000]
    python -m evalkit.audit_sample failed --audit-file AUDIT.csv|AUDIT.json --out failed_questions.txt

`build` draws `--n` questions (default 400) from the final question set (`eval/data/questions/questions.json`), none of the ids in the exclusion file `--exclude-ids FILE` (one id per line: the questions not to be drawn; the
file is required: a missing, unreadable or empty file is refused with exit status 1). The pool is every question outside that list; the draw is proportional to the strata of the pool, the strata being the question type (content, version, status)
within the document group (working documents, regulations), with the sample size of each stratum rounded so that they add up to `--n`; within a stratum the draw is random with the fixed seed. It writes, to DIR:

  coding_sheet.csv   one row per question of the new sample, in a shuffled order that shows nothing of the stratum: the id, the question, the answer, the passage that is the evidence, and three empty columns to fill with 1 (yes) or 0 (no):
                       clear      the question is clear and in Indonesian
                       answers    the answer answers the question
                       in_passage the answer is in the passage (for a version question, the right figure in each version)
                     plus an empty `note`. A version question shows the answer and the sentence of each of its two versions (the right figure in each version is checked); a status
                     question has no passage, so its `in_passage` is `n/a`.
  sample.json        the seed, the number of excluded ids given and how many are in the set, the pool size and the size of each stratum in the pool, `sampled_in_excluded_ids` (0), the strata of the new sample and their size in the
                     question set, the ids, the stratum of every id and its sample (`new`), kept apart from the sheet, which the coders must not see.

Two coders fill a copy each, independently. The sheet has the three checks above and three more: `unique` (the answer is the only one in that version; content questions), `no_version_named` (the question names no version; version questions) and
`paraphrases_ok` (every paraphrase asks the same thing; shown in the `paraphrases` column); a check that does not apply to the kind of question is `n/a`.
`kappa` reads both sheets and reports, for each of the three checks, the agreement, Cohen's kappa and a 95% bootstrap interval of kappa,
the number of questions failing any check for each coder, the questions the two disagree on, and the failure rate with its Wilson interval when a question counts as failed if
either coder fails it (and if both do), and the failure rate weighted by stratum (each stratum's rate times its share of the question set, with a normal-approximation 95% interval from the stratified variance). Nothing here sends the sheet to anyone.

THE AUDIT FILE (input of `analyse`, `failed` and of `e5_stats --audit-file`): the verdict of the question check, one row per audited question, as CSV (header row) or JSON (a list of
objects, or an object with the list under "rows"). A file with an `in_random_draw` column is refused (every row counts). The columns:

  id               the question id, as in `questions.json`; one row per id
  stratum          the stratum of the question, e.g. "working documents/content" (the key of `stratum_sizes_in_the_set` in sample.json)
  weight           population size of the stratum divided by the number of its questions in the audit (the same number on every row of a stratum; above 0)
  label            the label that counts: PASS or FAIL (the question is sound, or it fails a check). When two labellers disagree, the owner of the check writes the reconciled label here and the note must contain the word "reconciled" (the reader rejects the file otherwise).
  note             free text (why it fails); may be empty
  label2           optional: the second labeller's own PASS or FAIL, empty where there is none; used only for the agreement figures
  (--coders CODERS.csv: the agreement figures come instead from the two coders' own labels, columns id, author, second_coder, PASS or FAIL; the file must hold the ids
   of the audit file, and the audit file's label must be FAIL exactly where either coder's label is FAIL; eval/data/questions/audit_coder_labels.csv is that file)

What is computed from it (all fixed in advance):
  error rate       the failure rate over all rows (every row is a question of the random draw of its stratum): the share of FAIL with its exact Clopper-Pearson 95% interval,
                   and the rate weighted by `weight` (the stratified rate) with a 95% normal interval from the stratified variance (with the finite-population correction 1 - 1/weight).
                   The upper limit used for the label-sensitivity bounds is the larger of the two upper limits.
  agreement        over the rows that have a label2: Cohen's kappa, PABAK (2 x observed agreement - 1), Gwet's AC1 and the positive agreement
                   (2a / (2a + b + c), a = both FAIL, b and c = FAIL by one only: of the FAILs by either labeller, the share on which both agree; the two one-way shares are given too),
                   each with a 95% percentile bootstrap interval over questions (2,000 resamples, seed 1).
  dropped          every question whose `label` is FAIL, in the draw or outside it, is dropped from the E5 tables and, through the list file written by `failed`, from the E6 analysis.
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QDIR = ROOT / "eval" / "data" / "questions"
CHECKS = ("clear", "answers", "in_passage")
EXTRA_CHECKS = ("unique", "no_version_named", "paraphrases_ok")   # unique: the answer is the only one in that version (content); no_version_named: the question names no version (version); paraphrases_ok
ALL_CHECKS = (*CHECKS, *EXTRA_CHECKS)
NOT_APPLICABLE = {"in_passage": {"status"}, "unique": {"status", "version"}, "no_version_named": {"status", "content"}}   # check -> kinds for which the sheet says n/a


def stratum(q: dict) -> tuple[str, str]:
    return ("regulations" if q["workflow"] == "regulation_single" else "working documents", q["kind"])


def pool_sizes(pool: dict, n: int) -> dict:
    """The sample size of every stratum in proportion to the stratum's size in the pool, largest remainder, adding up to n (the strata are the same six)."""
    total = sum(len(v) for v in pool.values())
    if total < n:
        raise ValueError(f"the pool holds {total} questions, {n} wanted")
    raw = {k: len(v) * n / total for k, v in pool.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (raw[k] - out[k], k), reverse=True)[: n - sum(out.values())]:
        out[k] += 1
    return out


def draw(questions: list[dict], excluded: set[str], n: int, seed: int) -> list[dict]:
    """`n` questions outside `excluded`, the size of each stratum in proportion to its size in the pool (`pool_sizes`), random within a stratum with the fixed seed."""
    pool: dict = {}
    for q in questions:
        if q["id"] not in excluded:
            pool.setdefault(stratum(q), []).append(q)
    rng = random.Random(seed)
    picked = []
    for key, size in pool_sizes(pool, n).items():
        have = sorted(pool.get(key, []), key=lambda q: q["id"])
        if len(have) < size:
            raise ValueError(f"stratum {key}: {len(have)} questions outside the excluded ids, {size} wanted")
        picked += rng.sample(have, size)
    return picked


def passage_of(q: dict) -> tuple[str, str]:
    """(answer, evidence) as shown to the coders. A version question shows each version's answer and sentence."""
    if q["kind"] == "version":
        pr = q.get("pair") or {}
        return (f"version {pr.get('a')}: {q.get('answer_a', '')} | version {pr.get('b')}: {q.get('answer_b', '')}",
                f"version {pr.get('a')}: {pr.get('sent_a', '')} | version {pr.get('b')}: {pr.get('sent_b', '')}")
    if q["kind"] == "status":
        return q.get("answer", ""), "n/a"
    return q.get("answer", ""), q.get("evidence_passage") or ""


def build(out: Path, n: int, seed: int, exclude_ids: set[str]) -> dict:
    """The sample and the sheet. `exclude_ids` (required, not empty): ids that are not to be drawn. The sample is drawn from the pool of the other questions, proportionally to its strata, and no sampled id is in
    `exclude_ids`. The sheet holds the new sample only; the size of every stratum in the pool is in sample.json (`stratum_sizes_in_the_pool`)."""
    if not exclude_ids:
        raise ValueError("the exclusion list is empty: give the ids that are not to be drawn")
    questions = json.loads((QDIR / "questions.json").read_text(encoding="utf-8"))
    barred = set(exclude_ids)
    picked = draw(questions, barred, n, seed)
    assert not {q["id"] for q in picked} & barred and len({q["id"] for q in picked}) == len(picked)
    order = random.Random(seed + 1).sample(picked, len(picked))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "coding_sheet.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "paraphrases", "answer", "evidence_passage", *ALL_CHECKS, "note"])
        for q in order:
            answer, evidence = passage_of(q)
            w.writerow([q["id"], q["text"], " | ".join(f"{i + 1}) {t}" for i, t in enumerate(q.get("paraphrases") or [])), answer, evidence,
                        *["n/a" if q["kind"] in NOT_APPLICABLE.get(c, ()) else "" for c in ALL_CHECKS], ""])
    population: dict = {}
    for q in questions:
        population["/".join(stratum(q))] = population.get("/".join(stratum(q)), 0) + 1
    new_ids = {q["id"] for q in picked}
    pool: dict = {}
    for q in questions:
        if q["id"] not in barred:
            pool["/".join(stratum(q))] = pool.get("/".join(stratum(q)), 0) + 1
    info = {"seed": seed, "excluded_ids_given": len(exclude_ids), "pool_size": sum(pool.values()), "sampled_in_excluded_ids": len(new_ids & set(exclude_ids)),
            "excluded_ids_in_the_set": len({q["id"] for q in questions} & set(exclude_ids)), "stratum_sizes_in_the_pool": pool, "n_new": len(picked), "n_on_sheet": len(order), "questions_in_set": len(questions),
            "strata_new_sample": {f"{a}/{b}": sum(1 for q in picked if stratum(q) == (a, b)) for (a, b) in sorted({stratum(q) for q in questions})}, "stratum_sizes_in_the_set": population,
            "ids": [q["id"] for q in order], "stratum_of": {q["id"]: "/".join(stratum(q)) for q in picked}, "sample_of": {q["id"]: "new" for q in picked}}
    (out / "sample.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def read(path: Path) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    for i, r in rows.items():
        for c in ALL_CHECKS:
            if r[c].strip() not in ("0", "1") and not (c in NOT_APPLICABLE and r[c].strip() == "n/a"):
                raise ValueError(f"{path.name}: question {i}, column {c}: '{r[c]}' is not 0 or 1")
    return rows


def kappa(a: list[int], b: list[int]) -> float | None:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def kappa_ci(a: list[int], b: list[int], reps: int = 2000, seed: int = 1) -> tuple[float | None, float | None]:
    rng, n, ks = random.Random(seed), len(a), []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        k = kappa([a[i] for i in idx], [b[i] for i in idx])
        if k is not None:
            ks.append(k)
    ks.sort()
    return (ks[int(0.025 * len(ks))], ks[int(0.975 * len(ks)) - 1]) if ks else (None, None)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return max(0.0, c - h), min(1.0, c + h)


def stratified_rate(failed: set[str], ids: list[str], sample: dict) -> tuple[float, float, float]:
    """The failure rate weighted by stratum: sum over strata of (stratum share of the question set) x (failures / questions coded in the stratum), and a 95% normal interval from the
    stratified variance."""
    pop = sample["stratum_sizes_in_the_set"]
    total = sum(pop.values())
    by = {}
    for i in ids:
        by.setdefault(sample["stratum_of"][i], []).append(i in failed)
    rate = var = 0.0
    for st, xs in by.items():
        w, p, m = pop[st] / total, sum(xs) / len(xs), len(xs)
        rate += w * p
        var += w * w * p * (1 - p) / m
    return rate, rate - 1.959964 * var ** 0.5, rate + 1.959964 * var ** 0.5


def pairwise(raters: dict[str, dict]) -> str:
    """Cohen's kappa between every two raters (the coders and, if given, the model) on every check, over the questions both coded (n/a left out)."""
    names, ids = list(raters), sorted(next(iter(raters.values())))
    out = ["", "# Agreement between raters", "", "| check | " + " | ".join(f"{x} vs {y}" for i, x in enumerate(names) for y in names[i + 1:]) + " |", "|---|" + "---|" * (len(names) * (len(names) - 1) // 2)]
    for c in ALL_CHECKS:
        cells = []
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                use = [q for q in ids if raters[x][q][c].strip() != "n/a" and raters[y][q][c].strip() != "n/a"]
                k = kappa([int(raters[x][q][c]) for q in use], [int(raters[y][q][c]) for q in use]) if use else None
                cells.append(f"{'-' if k is None else format(k, '.3f')} (n={len(use)})")
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def agreement(a: dict, b: dict, sample: dict | None = None) -> str:
    if a.keys() != b.keys():
        raise ValueError("the two sheets do not hold the same questions")
    ids = sorted(a)
    out = [f"# Double-coded audit: {len(ids)} questions", "", "| check | questions coded | agreement | Cohen's kappa | 95% bootstrap interval |", "|---|---|---|---|---|"]
    for c in ALL_CHECKS:
        use = [i for i in ids if a[i][c].strip() != "n/a" and b[i][c].strip() != "n/a"]
        x, y = [int(a[i][c]) for i in use], [int(b[i][c]) for i in use]
        k, (lo, hi) = kappa(x, y), kappa_ci(x, y)
        fmt = lambda v: "-" if v is None else f"{v:.3f}"
        out.append(f"| {c} | {len(use)} | {sum(p == q for p, q in zip(x, y))}/{len(use)} | {fmt(k)} | {fmt(lo)} to {fmt(hi)} |")
    failed = lambda r: any(r[c].strip() == "0" for c in ALL_CHECKS)
    fa, fb = {i for i in ids if failed(a[i])}, {i for i in ids if failed(b[i])}
    out += ["", f"Questions failing any check: coder A {len(fa)}, coder B {len(fb)}; either {len(fa | fb)}; both {len(fa & fb)}.", ""]
    for name, fs in (("either coder fails it", fa | fb), ("both coders fail it", fa & fb)):
        k = len(fs)
        lo, hi = wilson(k, len(ids))
        out.append(f"- failure rate, a question fails if {name}: {k}/{len(ids)} = {100 * k / len(ids):.1f}% (95% Wilson {100 * lo:.1f}% to {100 * hi:.1f}%)")
        if sample:
            r, rl, rh = stratified_rate(fs, ids, sample)
            out.append(f"  weighted by stratum: {100 * r:.1f}% (95% {100 * max(rl, 0):.1f}% to {100 * rh:.1f}%)")
    out += ["", "Questions the coders disagree on (any check): " + (", ".join(i for i in ids if any(a[i][c] != b[i][c] for c in ALL_CHECKS)) or "none")]
    return "\n".join(out)


# ---- the audit file -------------------------------------------------------------------------------------------------------------------------------------------------------------------------

AUDIT_COLUMNS = ("id", "stratum", "weight", "label", "note")
DROP_RULE = "a question whose label is FAIL is dropped from every table"


def _label(v, column: str, qid: str, optional: bool = False) -> str | None:
    t = str(v if v is not None else "").strip().upper()
    if t == "" and optional:
        return None
    if t not in ("PASS", "FAIL"):
        raise ValueError(f"question {qid}, column {column}: '{v}' is not PASS or FAIL")
    return t


def load_audit(path: Path) -> list[dict]:
    """The rows of an audit file (CSV or JSON), checked (see `_load_audit`); every `ValueError` names the file, and a row that lacks a field or is not an object is a `ValueError` too."""
    path = Path(path)
    try:
        return _load_audit(path)
    except ValueError as e:
        raise ValueError(str(e) if str(e).startswith(path.name) else f"{path.name}: {e}") from None
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"{path.name}: a row is malformed ({type(e).__name__}: {e})") from None


def _load_audit(path: Path) -> list[dict]:
    """The rows of an audit file (CSV or JSON), checked: required columns, one row per id, labels PASS/FAIL, a positive weight on every row, the same weight on every row of a stratum; a file with an `in_random_draw` column is refused (every row counts)."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw = raw["rows"] if isinstance(raw, dict) else raw
    else:
        with path.open(newline="", encoding="utf-8") as f:
            raw = list(csv.DictReader(f))
    if not raw:
        raise ValueError(f"{path.name}: no rows")
    missing = [c for c in AUDIT_COLUMNS if c not in raw[0]]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    if "in_random_draw" in raw[0]:
        raise ValueError(f"{path.name}: the column in_random_draw is not part of the format: every row is a question of the random draw (remove the column)")
    rows, seen = [], set()
    for r in raw:
        qid = str(r["id"]).strip()
        if qid in seen:
            raise ValueError(f"{path.name}: question {qid} appears twice")
        seen.add(qid)
        weight = float(r["weight"]) if r["weight"] is not None and str(r["weight"]).strip() != "" else None
        if weight is None or weight <= 0:
            raise ValueError(f"question {qid}: the weight must be a number above 0")
        label, label2 = _label(r["label"], "label", qid), _label(r.get("label2"), "label2", qid, optional=True)
        if label2 is not None and label2 != label and "reconciled" not in str(r.get("note") or "").lower():
            raise ValueError(f"question {qid}: label {label} and label2 {label2} differ, so the note must say it was reconciled (the word 'reconciled')")
        rows.append({"id": qid, "stratum": str(r["stratum"]).strip(), "weight": weight, "label": label,
                     "note": str(r.get("note") or ""), "label2": label2})
    w: dict = {}
    for r in rows:
        w.setdefault(r["stratum"], set()).add(round(r["weight"], 9))
    bad = [s for s, v in w.items() if len(v) > 1]
    if bad:
        raise ValueError(f"the weight is not the same on every row of stratum {bad}")
    return rows


def _log_binom_cdf_tail(k: int, n: int, p: float, upper: bool) -> float:
    """P(X >= k) if `upper`, else P(X <= k), X ~ Binomial(n, p)."""
    if p <= 0.0:
        return 1.0 if (not upper or k <= 0) else 0.0
    if p >= 1.0:
        return 1.0 if (upper or k >= n) else 0.0
    lp, lq = math.log(p), math.log1p(-p)
    rng = range(k, n + 1) if upper else range(0, k + 1)
    return min(1.0, sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq) for i in rng))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """The exact two-sided (1 - alpha) interval of a binomial proportion, k of n, by bisection on the binomial tails."""
    if n <= 0:
        raise ValueError("n must be positive")
    lo = 0.0
    if k > 0:
        a, b = 0.0, 1.0
        for _ in range(200):
            m = (a + b) / 2
            a, b = (a, m) if _log_binom_cdf_tail(k, n, m, True) > alpha / 2 else (m, b)
        lo = (a + b) / 2
    hi = 1.0
    if k < n:
        a, b = 0.0, 1.0
        for _ in range(200):
            m = (a + b) / 2
            a, b = (m, b) if _log_binom_cdf_tail(k, n, m, False) > alpha / 2 else (a, m)
        hi = (a + b) / 2
    return lo, hi


def audit_rate(rows: list[dict]) -> dict:
    """The error rate of the audit, from all its rows (every row is a question of the random draw of its stratum): the share of FAIL with its Clopper-Pearson interval, the rate weighted by
    stratum with a normal interval from the stratified variance (finite-population correction 1 - 1/weight), and the upper limit that the label sensitivity uses (the larger)."""
    k, n = sum(r["label"] == "FAIL" for r in rows), len(rows)
    cp = clopper_pearson(k, n)
    by: dict = {}
    for r in rows:
        by.setdefault(r["stratum"], []).append(r)
    total_w = sum(r["weight"] for r in rows)
    rate = var = 0.0
    strata = {}
    for st, rs in sorted(by.items()):
        nh, fh, wt = len(rs), sum(r["label"] == "FAIL" for r in rs), rs[0]["weight"]
        share, ph = wt * nh / total_w, fh / nh
        rate += share * ph
        var += share * share * ph * (1 - ph) / nh * (1 - 1 / wt if wt > 1 else 0.0)
        strata[st] = {"n": nh, "failures": fh, "weight": wt, "share_of_population": share}
    half = 1.959964 * var ** 0.5
    wlo, whi = max(0.0, rate - half), min(1.0, rate + half)
    return {"random_n": n, "random_failures": k, "rate": k / n, "clopper_pearson_95": cp, "weighted_rate": rate, "weighted_95": (wlo, whi), "upper_limit_used": max(cp[1], whi), "strata": strata}


def failed_ids(rows: list[dict]) -> list[str]:
    """The questions dropped in advance of the analysis: label FAIL."""
    return sorted(r["id"] for r in rows if r["label"] == "FAIL")


def failed_by_stratum(rows: list[dict]) -> dict[str, int]:
    out: dict = {}
    for r in rows:
        out.setdefault(r["stratum"], 0)
        out[r["stratum"]] += r["label"] == "FAIL"
    return dict(sorted(out.items()))


def agreement_stats(a: list[bool], b: list[bool]) -> dict:
    """Binary agreement of two labellers (True = FAIL): observed agreement, Cohen's kappa, PABAK, Gwet's AC1 and the positive (FAIL) agreement; a value is None where it is undefined."""
    n = len(a)
    both = sum(x and y for x, y in zip(a, b))
    only_a, only_b = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe_k = pa * pb + (1 - pa) * (1 - pb)
    pi = (pa + pb) / 2
    pe_g = 2 * pi * (1 - pi)
    return {"n": n, "observed_agreement": po, "cohen_kappa": None if pe_k == 1 else (po - pe_k) / (1 - pe_k), "pabak": 2 * po - 1,
            "gwet_ac1": None if pe_g == 1 else (po - pe_g) / (1 - pe_g),
            "positive_agreement": None if both + only_a + only_b == 0 else 2 * both / (2 * both + only_a + only_b),
            "fail_by_a_also_by_b": None if both + only_a == 0 else both / (both + only_a), "fail_by_b_also_by_a": None if both + only_b == 0 else both / (both + only_b),
            "both_fail": both, "only_first_fails": only_a, "only_second_fails": only_b}


AGREEMENT_MEASURES = ("cohen_kappa", "pabak", "gwet_ac1", "positive_agreement")


def agreement_of_rows(rows: list[dict], reps: int = 2000, seed: int = 1) -> dict | None:
    """The agreement of `label` with `label2` over the rows that have both, with a 95% percentile bootstrap interval over questions; None where no row has a second label."""
    pairs = [(r["label"] == "FAIL", r["label2"] == "FAIL") for r in rows if r["label2"] is not None]
    if not pairs:
        return None
    out = agreement_stats([p[0] for p in pairs], [p[1] for p in pairs])
    rng, draws = random.Random(seed), {m: [] for m in AGREEMENT_MEASURES}
    for _ in range(reps):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        st = agreement_stats([p[0] for p in s], [p[1] for p in s])
        for m in AGREEMENT_MEASURES:
            if st[m] is not None:
                draws[m].append(st[m])
    out["ci95_bootstrap"] = {m: ((sorted(v)[int(0.025 * len(v))], sorted(v)[min(len(v) - 1, int(0.975 * len(v)))]) if v else None) for m, v in draws.items()}
    return out


def read_coders(path: Path, rows: list[dict]) -> list[dict]:
    """The two coders' own labels (CODERS.csv: `id`, `author`, `second_coder`, each PASS or FAIL) as rows for the agreement figures (`label` the author's, `label2` the
    second coder's). Refused (ValueError) unless the file holds exactly the ids of the audit file and the audit file's `label` is FAIL exactly where either coder's is."""
    with open(path, newline="", encoding="utf-8") as f:
        coders = list(csv.DictReader(f))
    if not coders or list(coders[0]) != ["id", "author", "second_coder"]:
        raise ValueError(f"{path}: the columns must be id, author, second_coder")
    if any(r[c] not in ("PASS", "FAIL") for r in coders for c in ("author", "second_coder")):
        raise ValueError(f"{path}: a label that is not PASS or FAIL")
    by_id = {r["id"]: r for r in coders}
    if len(by_id) != len(coders) or set(by_id) != {r["id"] for r in rows}:
        raise ValueError(f"{path}: the ids differ from those of the audit file")
    either = [r["id"] for r in rows if (r["label"] == "FAIL") != ("FAIL" in (by_id[r["id"]]["author"], by_id[r["id"]]["second_coder"]))]
    if either:
        raise ValueError(f"{path}: the audit file's label is not FAIL exactly where either coder's is: {' '.join(either)}")
    return [{"label": by_id[r["id"]]["author"], "label2": by_id[r["id"]]["second_coder"]} for r in rows]


def audit_report(rows: list[dict], reps: int = 2000, coder_rows: list[dict] | None = None) -> str:
    """The audit in words and numbers: error rate, its intervals, the questions dropped per stratum and the agreement of the two labellers (with `coder_rows`, of the two
    coders' own labels: the first labeller is the author, the second the second coder)."""
    r, f = audit_rate(rows), lambda v: f"{100 * v:.2f}%"
    out = [f"# Question audit: {len(rows)} rows ({r['random_n']} in the random draw)", "",
           f"Error rate: {r['random_failures']} FAIL of {r['random_n']} = {f(r['rate'])}; exact Clopper-Pearson 95% {f(r['clopper_pearson_95'][0])} to {f(r['clopper_pearson_95'][1])}.",
           f"Weighted by stratum: {f(r['weighted_rate'])}; 95% {f(r['weighted_95'][0])} to {f(r['weighted_95'][1])}. Upper limit used for the label sensitivity (the larger of the two upper limits): {f(r['upper_limit_used'])}.",
           "", "| stratum | random n | FAIL | weight | share of population |", "|---|---|---|---|---|"]
    out += [f"| {st} | {v['n']} | {v['failures']} | {v['weight']:.3f} | {f(v['share_of_population'])} |" for st, v in r["strata"].items()]
    out += ["", f"Drop rule (fixed in advance): {DROP_RULE}. Dropped: {len(failed_ids(rows))}; per stratum: " + ", ".join(f"{k} {v}" for k, v in failed_by_stratum(rows).items())]
    ag = agreement_of_rows(coder_rows if coder_rows is not None else rows, reps)
    if ag is None:
        out += ["", "No second labels: no agreement figures."]
    else:
        fmt = lambda v: "undefined" if v is None else f"{v:.3f}"
        out += ["", f"Agreement of the two labellers on {ag['n']} questions (FAIL = positive; both FAIL {ag['both_fail']}, only the first {ag['only_first_fails']}, only the second {ag['only_second_fails']}); observed agreement {ag['observed_agreement']:.3f}.", "",
                "| measure | value | 95% bootstrap interval |", "|---|---|---|"]
        for m, name in (("cohen_kappa", "Cohen's kappa"), ("pabak", "PABAK"), ("gwet_ac1", "Gwet's AC1"), ("positive_agreement", "positive agreement")):
            ci = ag["ci95_bootstrap"][m]
            out.append(f"| {name} | {fmt(ag[m])} | {'undefined' if ci is None else fmt(ci[0]) + ' to ' + fmt(ci[1])} |")
        out += ["", f"Of the FAILs by the first labeller, the share FAIL by the second: {fmt(ag['fail_by_a_also_by_b'])}; of the FAILs by the second, the share FAIL by the first: {fmt(ag['fail_by_b_also_by_a'])}."]
    return "\n".join(out)


def main(argv: list[str]) -> int:
    """Runs a command; a problem with the contents of a file the command reads (a `ValueError`) is one line, `refused: ...`, and exit status 1, never a traceback."""
    try:
        return run(argv)
    except ValueError as e:
        print(f"refused: {e}")
        return 1


def run(argv: list[str]) -> int:
    cmd, args = argv[0], dict(zip(argv[1::2], argv[2::2]))
    if cmd == "build":
        if "--exclude-ids" not in args:
            print("REFUSED: build needs --exclude-ids FILE (one id per line: the questions that are not to be drawn)")
            return 1
        try:
            excl = {l.strip() for l in Path(args["--exclude-ids"]).read_text(encoding="utf-8").splitlines() if l.strip()}
        except (OSError, UnicodeDecodeError) as e:
            print(f"REFUSED: the exclusion file {args['--exclude-ids']} cannot be read: {e}")
            return 1
        if not excl:
            print(f"REFUSED: the exclusion file {args['--exclude-ids']} holds no id")
            return 1
        info = build(Path(args["--out"]), int(args.get("--n", 400)), int(args.get("--seed", 20261121)), excl)
        print(f"{info['n_new']} new questions on the sheet, strata {info['strata_new_sample']}; sheet and sample.json in {args['--out']}")
    elif cmd == "kappa":
        a, b = read(Path(args["--a"])), read(Path(args["--b"]))
        text = agreement(a, b, json.loads(Path(args["--sample"]).read_text()) if "--sample" in args else None)
        if "--model" in args:     # the model's verdicts, a sheet with the same columns (0, 1 or n/a); the coders never see them
            m = read(Path(args["--model"]))
            if m.keys() != a.keys():
                raise ValueError("the model sheet does not hold the same questions")
            text += "\n" + pairwise({"coder A": a, "coder B": b, "model": m})
        if "--out" in args:
            Path(args["--out"]).write_text(text + "\n", encoding="utf-8")
        print(text)
    elif cmd == "analyse":
        rows = load_audit(Path(args["--audit-file"]))
        text = audit_report(rows, int(args.get("--reps", 2000)), read_coders(Path(args["--coders"]), rows) if "--coders" in args else None)
        if "--out" in args:
            Path(args["--out"]).write_text(text + "\n", encoding="utf-8")
        print(text)
    elif cmd == "failed":
        ids = failed_ids(load_audit(Path(args["--audit-file"])))
        Path(args["--out"]).write_text("".join(i + "\n" for i in ids), encoding="utf-8")
        print(f"{len(ids)} failed questions written to {args['--out']}")
    else:
        sys.exit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
