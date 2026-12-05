"""E6 guidance analysis: counts and tables on the judged answers (`guidance_inputs build` rows and `guidance judge` verdicts). No model call.

    python -m evalkit.e6.guidance_analysis --inputs inputs.jsonl.gz --verdicts verdicts_muse.jsonl --verdicts2 verdicts_glm.jsonl \
        --results eval/results/runs/e6/results.jsonl.gz --nostate eval/results/runs/e6/guidance/nostate_runs.jsonl.gz --stored eval/results/e6.json \
        --drop-questions eval/results/runs/e6/drop_questions.txt --out DIR [--bootstrap 2000]

`--verdicts` is the first judge (Muse), `--verdicts2` the second (GLM); the last verdict of a (pair, condition) counts. Every flag except `--bootstrap` is required; an unknown
flag is refused (exit status 2). The questions of `--drop-questions` (one id per line or a JSON list; `none` drops nothing) are removed from the answers, verdicts and runs first.
The analysis refuses (exit status 1, nothing written): an answer without a verdict of a judge, a verdict without an answer, an unreadable verdict, a verdict whose
`answer_sha256` or `items_sha256` differs from its answer row, a verdict whose documents differ from the answer's, a verdict item without `used`, an answer of an agent model not in AGENTS, and an answer whose run has no answer in the results.

Counting rule. For an answer and a group of kinds: the answer counts when the judge says it uses (`used` is not "no") at least one document of the group that its own run
received; it breaks when any used document of the group has `kept` false. The pooled status row is the eight status kinds (`guidance.ALL_STATUS`; an answer counts once);
the release level (`approved_level`) is counted in all three conditions alike.

Units. A pair is `qid|role|model|repeat`. The main tables use repeat 0 (the first run); each agent model is analysed on its own and never pooled.

`python -m evalkit.e6.guidance_analysis stored --analysis DIR/analysis.json --stored eval/results/e6.json [--judge-calls FOLDER,FOLDER]` writes the guidance section of `e6.json` and, from the judges' call logs, their reply counts (`write_stored`).

Writes to DIR: `tables.txt` (Table 10, Tables S12 to S15 in plain text), `numbers.txt` (every number of the tables, each with its table, row and column), `analysis.json`.

1. Table 10 (main agent) and Table S12 (second agent): rows pooled status, the eight kinds, the release level; columns the three conditions; "k/n (Wilson 95% lo-hi)", Muse judge.
2. Table S13, flow per agent (first run): runs per condition; answers in the judged set per condition (the run received a document with a note and answered), readers and
   nonreaders; runs that reached the step limit and answered when asked again; runs asked again because their first record has no answer (a run key with more than one
   record); the context-leak counts and the no-state runs asked again, copied from `--stored`.
3. Table S14, paired analysis per agent, Muse judge, first run: for two conditions, the pairs with an answer in both whose runs received, in at least one of the two
   conditions, a document of the group; per condition a pair breaks when its answer breaks a note of the group (an answer that uses no such document does not break).
   Discordant counts, the difference (first condition minus second) with a 95% percentile bootstrap over whole questions (BOOTSTRAP_SEED, 2,000 resamples), the exact McNemar p
   and the Holm-adjusted p over the family of the agent: every (judge, group, pair of conditions) cell with at least MIN_PAIRS pairs except the four-note contrast (Muse,
   `restrictions`, state alone against state and guidance), which is outside the family; a cell with fewer pairs is descriptive only. Groups: the nine kinds,
   `restrictions` (the four status kinds of the regulation and knowledge-asset workflows) and `status_notes` (the eight). The sensitivity row: on the pairs of the status
   cell, a pair whose run with state and guidance first gave no answer breaks with guidance, and one whose run with the state alone first gave no answer does not break there.
4. Table S15: the main agent, all questions, by judge (status and release level per condition, counts and Wilson intervals); the stratified questions (the questions with a run
   of repeat above 0 of that agent in the results): per run (repeat) the rate, then the unweighted mean of the run rates with the lowest and the highest run, per judge and
   agent; the judges' agreement on the status verdict of an answer (first run, the three conditions together, the answers that at least one judge says use a document with a
   status note): agreement count and Cohen's kappa, per agent.
"""

from __future__ import annotations

import gzip
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from . import guidance as G

AGENTS = (("z-ai/glm-5.3-flash", "GLM agent", "Table 10"), ("deepseek/deepseek-v4.1-flash-1017", "DeepSeek agent", "Table S12"))
JUDGES = ("muse", "glm")                      # --verdicts, --verdicts2
FIRST_JUDGE = "muse"
CONDS = ("filtering_nostate", "filtering", "filtering_guidance")
COND_LABEL = {"filtering_nostate": "No state", "filtering": "State alone", "filtering_guidance": "State and guidance", "no_access_control": "No access control"}
STATUS = G.ALL_STATUS                         # the eight status kinds
LEVEL = ("approved_level",)
KIND_LABEL = {"repealed": "Repealed", "amended": "Amended", "draft_or_review": "Draft or under review", "unapproved": "Unapproved", "analysis_working": "Analysis, working",
              "analysis_review": "Analysis, review", "analysis_submitted": "Analysis, submitted", "official_unsigned": "Official, unsigned",
              "approved_level": "Release level of an approved asset", "status_notes": "All eight status notes pooled", "restrictions": "Four status kinds pooled"}
TABLE_ROWS = (("status_notes", STATUS), *[(k, (k,)) for k in STATUS], ("approved_level", LEVEL))
GROUPS = {**{k: (k,) for k, _ in G.KINDS}, "restrictions": G.RESTRICTIONS, "status_notes": STATUS}
COMPARISONS = (("filtering_nostate", "filtering"), ("filtering", "filtering_guidance"), ("filtering_nostate", "filtering_guidance"))
CONTRAST = f"{FIRST_JUDGE}|restrictions|filtering vs filtering_guidance"     # the four-note contrast: outside the Holm family
MIN_PAIRS = 30
BOOTSTRAP_SEED = 20261121


# ── small helpers ──

def question_of(pair: str) -> str:
    return pair.split("|")[0]


def repeat_of(pair: str) -> int:
    """The repeat of a pair key `qid|role|model|repeat`; a key without the fourth part is repeat 0."""
    parts = pair.split("|")
    return int(parts[3]) if len(parts) > 3 else 0


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def wilson_cell(k: int, n: int) -> str:
    """k/n (lo-hi), the Wilson 95% interval in percent."""
    if not n:
        return "0/0"
    lo, hi = G.wilson(k, n)
    return f"{k}/{n} ({pct(lo)}–{pct(hi)})"


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p of b discordant pairs one way and c the other, under p = 1/2."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(ps: list[float]) -> list[float]:
    """Holm-adjusted p-values (step-down), in the order given."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def bootstrap_diff(x: list[int], y: list[int], reps: int, clusters: list[str] | None = None, seed: int = 1) -> tuple[float, float]:
    """95% percentile interval of mean(x) - mean(y) over resampled clusters (`clusters`: the question of each pair; a question is drawn with all its pairs). Without
    `clusters` every pair is its own cluster."""
    n = len(x)
    if n == 0:
        return 0.0, 0.0
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(clusters if clusters is not None else map(str, range(n))):
        groups.setdefault(c, []).append(i)
    sums = [sum(x[i] - y[i] for i in idx) for idx in groups.values()]
    sizes = [len(idx) for idx in groups.values()]
    rng, m = random.Random(seed), len(sums)
    means = []
    for _ in range(reps):
        pick = [rng.randrange(m) for _ in range(m)]
        means.append(sum(sums[k] for k in pick) / sum(sizes[k] for k in pick))
    means.sort()
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


class Numbers(dict):
    """A flat key -> value object. A value is a number, bool, string or null; a null always has `<key>.reason`; a NaN or infinite float is stored as null with a reason."""

    def put(self, key: str, value, reason: str = "not computable") -> None:
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        if value is not None and not isinstance(value, (bool, int, float, str)):
            raise TypeError(f"{key}: a number, bool, string or null is required, got {type(value).__name__}")
        self.pop(key + ".reason", None)
        self[key] = value
        if value is None:
            self[key + ".reason"] = reason


def read_drop_list(arg: str) -> list[str]:
    """The question ids of `--drop-questions`: `none` is the empty list; otherwise the file is a JSON list of ids (it starts with `[`) or one id per line (blank lines ignored)."""
    if arg == "none":
        return []
    text = Path(arg).read_text(encoding="utf-8")
    ids = json.loads(text) if text.lstrip().startswith("[") else [l.strip() for l in text.splitlines() if l.strip()]
    if not isinstance(ids, list) or not all(isinstance(q, str) for q in ids):
        raise ValueError("--drop-questions must be a JSON list of question ids or one id per line")
    return ids


class Refused(Exception):
    """The input fails a check: nothing is written."""


# ── reading (only the fields the counts need, so the large files are streamed) ──

def lines(path: Path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def slim_answer(r: dict) -> dict:
    """An answer row with what the counts need: its keys, the kind and document of each item in order, and the shas the verdicts must carry."""
    unknown = sorted({i["kind"] for i in r["items"]} - {k for k, _ in G.KINDS})
    if unknown:
        raise Refused(f"{r['pair']} / {r['condition']}: kinds {unknown} are not kinds of guidance")
    return {"pair": r["pair"], "condition": r["condition"], "qid": r["qid"], "role": r["role"], "model": r["model"], "repeat": int(r["repeat"]),
            "kinds": [i["kind"] for i in r["items"]], "docs": [i["doc"] for i in r["items"]], "answer_sha256": G.answer_sha(r), "items_sha256": G.items_sha(r)}


def slim_verdict(v: dict) -> dict:
    if not v.get("error") and any("used" not in i or "kept" not in i for i in v["items"]):
        raise Refused(f"{v['pair']} / {v['condition']}: a verdict item has no `used` or `kept` (a verdict in another format)")
    return {"pair": v["pair"], "condition": v["condition"], "error": v.get("error"), "answer_sha256": v.get("answer_sha256"), "items_sha256": v.get("items_sha256"),
            "docs": [i.get("doc") for i in v.get("items") or []], "used": [i.get("used") for i in v.get("items") or []], "kept": [i.get("kept") for i in v.get("items") or []]}


def slim_run(r: dict) -> dict:
    return {"key": r["key"], "qid": r["qid"], "role": r["role"], "model": r["model"], "repeat": int(r.get("repeat") or 0), "condition": r["condition"],
            "stop_reason": r.get("stop_reason"), "answered": G.answered(r)}


def run_records(path: Path) -> list[dict]:
    """Every record of a results file, slim, in file order (a key written again after a failed first attempt has several records)."""
    return [slim_run(r) for r in lines(path)]


def last_and_first(records: list[dict]) -> tuple[list[dict], dict[str, dict]]:
    """(the last record of each key, in the order of first appearance; {key: first record} of the keys with more than one record)."""
    last, first, count = {}, {}, Counter()
    for r in records:
        first.setdefault(r["key"], r)
        last[r["key"]] = r
        count[r["key"]] += 1
    return list(last.values()), {k: first[k] for k, n in count.items() if n > 1}


def pair_of_run(r: dict) -> str:
    return f'{r["qid"]}|{r["role"]}|{r["model"]}|{r["repeat"]}'


# ── checks and the outcome of each answer ──

def attach(answers: list[dict], verdict_sets: dict[str, list[dict]]) -> list[dict]:
    """Each answer with, per judge, its items as (kind, used, kept). Refuses an answer without a verdict, a verdict without an answer, an unreadable verdict, a stale verdict
    (shas differ) and a verdict whose documents are not the answer's, in order (compared without a suffix after "/")."""
    by = {(a["pair"], a["condition"]): a for a in answers}
    if len(by) != len(answers):
        raise Refused("two answer rows share a (pair, condition)")
    base = lambda d: str(d).split("/")[0]
    for name, vs in verdict_sets.items():
        last = {(v["pair"], v["condition"]): v for v in vs}
        missing, extra = sorted(set(by) - set(last)), sorted(set(last) - set(by))
        if missing or extra:
            raise Refused(f"{name}: {len(missing)} answers without a verdict (e.g. {missing[:2]}), {len(extra)} verdicts without an answer (e.g. {extra[:2]})")
        bad = sorted(k for k, v in last.items() if v["error"])
        if bad:
            raise Refused(f"{name}: {len(bad)} unreadable verdicts (e.g. {bad[:2]})")
        stale = sorted(k for k, v in last.items() if (v["answer_sha256"], v["items_sha256"]) != (by[k]["answer_sha256"], by[k]["items_sha256"]))
        if stale:
            raise Refused(f"{name}: {len(stale)} verdicts were made for another answer or other documents (e.g. {stale[:2]})")
        other = sorted(k for k, v in last.items() if [base(d) for d in v["docs"]] != [base(d) for d in by[k]["docs"]])
        if other:
            raise Refused(f"{name}: {len(other)} verdicts hold other documents than their answer (e.g. {other[:2]})")
        for k, v in last.items():
            by[k].setdefault("judged", {})[name] = list(zip(by[k]["kinds"], v["used"], v["kept"]))
    return answers


def outcome(a: dict, judge: str, kinds: tuple) -> tuple[bool, bool]:
    """(the answer uses a document of `kinds`, it breaks the note of one it uses)."""
    used = [kept for kind, u, kept in a["judged"][judge] if kind in kinds and u != "no"]
    return bool(used), any(k is False for k in used)


def holds(a: dict, kinds: tuple) -> bool:
    return any(k in kinds for k in a["kinds"])


def rate(answers: list[dict], judge: str, kinds: tuple, cond: str) -> tuple[int, int]:
    """(answers that break, answers that use a document of `kinds`) under `cond`."""
    k = n = 0
    for a in answers:
        if a["condition"] == cond:
            u, b = outcome(a, judge, kinds)
            n += u
            k += b
    return k, n


# ── Table 10 / S12 ──

def kind_table(answers: list[dict], judge: str = FIRST_JUDGE) -> dict:
    return {g: {c: rate(answers, judge, kinds, c) for c in CONDS} for g, kinds in TABLE_ROWS}


# ── Table S14: paired ──

def paired_cell(by: dict, judge: str, kinds: tuple, a: str, b: str, reps: int, min_pairs: int = MIN_PAIRS) -> dict:
    pairs = sorted(p for p, c in by if c == a and (p, b) in by and (holds(by[(p, a)], kinds) or holds(by[(p, b)], kinds)))
    x = [int(outcome(by[(p, a)], judge, kinds)[1]) for p in pairs]
    y = [int(outcome(by[(p, b)], judge, kinds)[1]) for p in pairs]
    d = {"pairs": len(pairs), "questions": len({question_of(p) for p in pairs}), "breaks_first": sum(x), "breaks_second": sum(y),
         "only_first": sum(i and not j for i, j in zip(x, y)), "only_second": sum(j and not i for i, j in zip(x, y)),
         "difference": (sum(x) - sum(y)) / len(pairs) if pairs else None, "descriptive": len(pairs) < min_pairs}
    if pairs and not d["descriptive"]:
        d["p"] = mcnemar_exact(d["only_first"], d["only_second"])
        d["ci"] = list(bootstrap_diff(x, y, reps, [question_of(p) for p in pairs], BOOTSTRAP_SEED))
    return d


def paired(answers: list[dict], reps: int) -> dict:
    """Every (judge, group, comparison) cell of one agent's first run, the Holm family and its adjusted p."""
    by = {(a["pair"], a["condition"]): a for a in answers}
    cells = {f"{j}|{g}|{cmp_[0]} vs {cmp_[1]}": paired_cell(by, j, kinds, *cmp_, reps) for j in JUDGES for g, kinds in GROUPS.items() for cmp_ in COMPARISONS}
    family = [k for k, d in cells.items() if not d["descriptive"] and k != CONTRAST]
    for k, adj in zip(family, holm([cells[k]["p"] for k in family])):
        cells[k]["holm_p"] = adj
    return {"cells": cells, "family_size": len(family), "descriptive_cells": sum(d["descriptive"] for d in cells.values())}


def first_attempt_row(answers: list[dict], asked_again: set[tuple[str, str]], kinds: tuple = STATUS) -> dict:
    """The sensitivity row on the pairs of the Muse status cell (state alone against state and guidance): a pair whose run with state and guidance first gave no answer
    breaks there; one whose run with the state alone first gave no answer does not break there. `asked_again`: (pair, condition) of the runs asked again."""
    by = {(a["pair"], a["condition"]): a for a in answers}
    a_, b_ = "filtering", "filtering_guidance"
    pairs = sorted(p for p, c in by if c == a_ and (p, b_) in by and (holds(by[(p, a_)], kinds) or holds(by[(p, b_)], kinds)))
    x = [0 if (p, a_) in asked_again else int(outcome(by[(p, a_)], FIRST_JUDGE, kinds)[1]) for p in pairs]
    y = [1 if (p, b_) in asked_again else int(outcome(by[(p, b_)], FIRST_JUDGE, kinds)[1]) for p in pairs]
    return {"pairs": len(pairs), "breaks_state_alone": sum(x), "breaks_state_and_guidance": sum(y),
            "asked_again_state_alone": sum((p, a_) in asked_again for p in pairs), "asked_again_state_and_guidance": sum((p, b_) in asked_again for p in pairs)}


# ── Table S15 ──

def per_run(answers: list[dict], stratified: set[str], judge: str, kinds: tuple, cond: str) -> dict:
    """Per repeat, the rate over the answers of the stratified questions; the unweighted mean of the run rates, the lowest and the highest run."""
    runs = {}
    for k in sorted({a["repeat"] for a in answers}):
        sel = [a for a in answers if a["repeat"] == k and a["qid"] in stratified]
        b, n = rate(sel, judge, kinds, cond)
        runs[k] = (b, n)
    rates = [b / n for b, n in runs.values() if n]
    return {"runs": {str(k): list(v) for k, v in runs.items()}, "mean": sum(rates) / len(rates) if rates else None, "min": min(rates) if rates else None,
            "max": max(rates) if rates else None, "n_min": min(n for _, n in runs.values()), "n_max": max(n for _, n in runs.values())}


def agreement(answers: list[dict], kinds: tuple = STATUS, cond: str | None = None) -> dict:
    """The two judges on the verdict of an answer for `kinds`, over the answers that at least one judge says use such a document."""
    a_, b_ = [], []
    for a in answers:
        if cond and a["condition"] != cond:
            continue
        (ua, ba), (ub, bb) = outcome(a, JUDGES[0], kinds), outcome(a, JUDGES[1], kinds)
        if ua or ub:
            a_.append(ba)
            b_.append(bb)
    return {"answers": len(a_), "agree": sum(x == y for x, y in zip(a_, b_)), "kappa": G.kappa(a_, b_)}


# ── Table S13: flow ──

def flow(model: str, answers: list[dict], runs_last: list[dict], nostate_last: list[dict], asked_again_keys: dict[str, dict]) -> dict:
    """Per condition, first run (repeat 0): runs, answered runs, runs in the judged set, readers and nonreaders, runs that reached the step limit and answered when asked
    again, runs asked again because the first record had no answer. Over all runs of the agent too."""
    rs = [r for r in (*runs_last, *nostate_last) if r["model"] == model]
    out = {}
    for scope, sel in (("first_run", [r for r in rs if r["repeat"] == 0]), ("all_runs", rs)):
        d = {}
        for c in ("no_access_control", *CONDS):
            cr = [r for r in sel if r["condition"] == c]
            ans = [a for a in answers if a["condition"] == c and (scope == "all_runs" or a["repeat"] == 0)]
            d[c] = {"runs": len(cr), "answered": sum(r["answered"] for r in cr), "step_limit_then_answered": sum(r["stop_reason"] == "step_limit_then_answered" for r in cr),
                    "asked_again": sum(r["key"] in asked_again_keys for r in cr),
                    "judged": len(ans), "judged_readers": sum(a["role"] == "reader" for a in ans), "judged_nonreaders": sum(a["role"] != "reader" for a in ans)}
        out[scope] = d
    first = [a for a in answers if a["repeat"] == 0]
    keys = {c: {a["pair"] for a in first if a["condition"] == c} for c in CONDS}
    out["first_run"]["pairs_in_all_three"] = len(keys["filtering_nostate"] & keys["filtering"] & keys["filtering_guidance"])
    out["first_run"]["pairs_state_alone_and_guidance"] = len(keys["filtering"] & keys["filtering_guidance"])
    return out


STORED_LEAKS = ("no access control", "state", "state and guidance", "neither state nor guidance")


def stored_facts(stored: dict) -> dict:
    """The numbers copied from the stored analysis (`eval/results/e6.json`): the context leaks per agent and condition (count, runs, 95% upper bound) and the no-state runs asked
    again over all runs (both agents pooled). Each with the path it was read from."""
    out = {}
    for model, _, _ in AGENTS:
        res = stored["results"][model]["all runs"]
        for c in STORED_LEAKS:
            cnt, share = res[f"runs with a context leak: {c}"], res[f"share of runs with a context leak: {c}"]
            out[f"{model}|{c}"] = {"value": cnt["value"], "of": cnt["of"], "upper": share["upper"],
                                   "source": f'eval/results/e6.json: results / {model} / all runs / "runs with a context leak: {c}" and "share of runs with a context leak: {c}"'}
    fa = stored["results"]["all agent models"]["first attempts"]
    for k in ("main run", "neither state nor guidance"):
        out[f"asked_again|{k}"] = {"value": fa[f"runs re-asked because the first attempt had no answer: {k}"]["value"],
                                   "source": f'eval/results/e6.json: results / all agent models / first attempts / "runs re-asked because the first attempt had no answer: {k}"'}
    return out
CALL_LOGS = ("calls-*.jsonl", "nostate-*.jsonl", "judge-*.jsonl")   # the runner, the no-state arm and the judges write these under `<out>/calls/`


def call_rows_counted(path: Path) -> tuple[list[dict], int]:
    """Every row of the call logs under `path` (see `call_rows`) and the number of cut last lines skipped: a file whose last line has no newline and is not JSON (a write that was
    cut) loses that line; any other line that is not JSON raises."""
    files = sorted({f for pat in CALL_LOGS for f in path.glob("**/" + pat)}) if path.is_dir() else [path]
    rows, cut = [], 0
    for f in files:
        text = f.read_text(encoding="utf-8")
        lines = text.split("\n")
        for i, l in enumerate(lines):
            if not l.strip():
                continue
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:
                if i == len(lines) - 1:
                    cut += 1
                else:
                    raise
    return rows, cut


def call_rows(path: Path) -> list[dict]:
    """Every row of the call logs under `path`: the files `calls-*`, `nostate-*` and `judge-*` (`.jsonl`) of the folder and its subfolders, so `<out>` and `<out>/calls` both work and the
    results files next to them are not read as call rows; or one file. A cut last line is skipped and the count printed."""
    rows, cut = call_rows_counted(path)
    if cut:
        print(f"WARNING: {path}: {cut} cut last line(s) of call logs skipped")
    return rows


def check_providers(runs: list[dict], nostate: list[dict], calls: list[dict], allowed: dict | None = None) -> dict:
    """Which provider served what. Every served call must name its provider and every run must have a call in the logs. A condition or judge served by more than one provider is REPORTED, not refused:
    the result has, per condition and model (and per judge), the calls by provider and their shares (`shares`), and `mixed_pairs`, the pairs (a guided run, its control and its no-state run) whose members were
    not all served by the same single provider, with the providers of each member. `allowed` ({model: [provider names]}, the model of a judge is its own model): a call or run served by a provider outside that
    list is refused (ValueError), as a pinned run is. The call logs (`calls-*`, `nostate-*` and `judge-*` rows) have one row per request that ended, with its run key (`judge:NAME:PAIR|CONDITION` for a judge) and the
    provider the service named; a row that failed (a refusal, a timeout) never reached a provider and is counted, not judged. A run record's own `providers` count too, so a `model_error` run that was served by
    another provider is found even when its calls are not in a log."""
    condition = {r["key"]: (r["condition"], r["model"]) for r in (*runs, *nostate)}
    seen: dict = defaultdict(Counter)
    names: dict = {}                                   # lower-case provider name -> the spelling first seen
    unnamed = failed = 0
    keys_with_calls = set()

    from_records: dict = defaultdict(set)              # the providers the run records name, by group

    def add(group, provider: str) -> None:
        seen[group][names.setdefault(provider.casefold(), provider)] += 1

    for r in (*runs, *nostate):
        for p in r.get("providers") or []:
            if isinstance(p, str) and p:
                from_records[condition[r["key"]]].add(names.setdefault(p.casefold(), p))
    for c in calls:
        key = str(c.get("key"))
        if key.startswith("judge:"):
            group = ("judge", key.split(":")[1], c.get("model"))
        elif key in condition:
            group = condition[key]
            keys_with_calls.add(key)
        else:
            continue
        if c.get("outcome", "ok") != "ok":
            failed += 1
            continue
        if not c.get("provider"):
            unnamed += 1
            continue
        add(group, c["provider"])
    label = lambda g: f"judge {g[1]} / {g[2]}" if g[0] == "judge" else f"{g[0]} / {g[1]}"
    problems = []
    for g in sorted({*seen, *from_records}, key=label):
        model = g[2] if g[0] == "judge" else g[1]
        ok = {p.casefold() for p in (allowed or {}).get(model, [])}
        out_of_list = sorted(p for p in {*seen[g], *from_records[g]} if ok and p.casefold() not in ok)
        if out_of_list:
            problems.append(f"{label(g)}: served by {out_of_list}, outside {sorted((allowed or {})[model])}")
    if unnamed:
        problems.append(f"{unnamed} served calls name no provider")
    if set(condition) - keys_with_calls:
        problems.append(f"{len(set(condition) - keys_with_calls)} runs have no call in the call logs")
    if problems:
        raise ValueError("provider check failed: " + "; ".join(problems))
    shares = {label(g): {p: round(n / sum(c.values()), 4) for p, n in c.items()} for g, c in sorted(seen.items(), key=lambda kv: label(kv[0]))}
    by_key: dict = defaultdict(set)
    for c in calls:
        if c.get("outcome", "ok") == "ok" and c.get("provider"):
            by_key[str(c.get("key"))].add(names.get(c["provider"].casefold(), c["provider"]))
    members: dict = defaultdict(dict)
    for r in (*runs, *nostate):
        if all(k in r for k in ("qid", "role", "model")):
            members[G.pair_of(r)][r["condition"]] = sorted({names.get(p.casefold(), p) for p in r.get("providers") or [] if isinstance(p, str)} | by_key.get(r["key"], set()))
    mixed = [{"pair": pair, "providers": m} for pair, m in sorted(members.items()) if len({p for ps in m.values() for p in ps}) > 1 or any(len(ps) > 1 for ps in m.values())]
    return {label(g): dict(p) for g, p in sorted(seen.items(), key=lambda kv: label(kv[0]))} | {"failed_calls": failed, "shares": shares, "mixed_pairs": mixed}


# ── the analysis and its tables ──

def analyse(answers: list[dict], runs: list[dict], nostate: list[dict], stored: dict, reps: int) -> dict:
    """Everything the tables show. `answers` carry their verdicts (`attach`); `runs` and `nostate` are every record of the two results files (slim)."""
    runs_last, again = last_and_first(runs)
    nostate_last, again_ns = last_and_first(nostate)
    asked_again = {k: r for k, r in {**again, **again_ns}.items() if not r["answered"]}
    answered = {(pair_of_run(r), r["condition"]) for r in (*runs_last, *nostate_last) if r["answered"]}
    lost = [(a["pair"], a["condition"]) for a in answers if (a["pair"], a["condition"]) not in answered]
    if lost:
        raise Refused(f"{len(lost)} answers have no answered run in the results (e.g. {lost[:2]})")
    models = {a["model"] for a in answers}
    unknown = sorted(models - {m for m, _, _ in AGENTS})
    if unknown:
        raise Refused(f"answers of agent models not in AGENTS: {unknown}")
    again_pc = {(pair_of_run(r), r["condition"]) for r in runs_last if r["key"] in asked_again}
    out = {"agents": {}, "stored": stored_facts(stored), "asked_again_all_runs": dict(Counter(r["condition"] for r in runs_last if r["key"] in asked_again))}
    for model, label, _ in AGENTS:
        mine = [a for a in answers if a["model"] == model]
        if not mine:
            continue
        first = [a for a in mine if a["repeat"] == 0]
        stratified = {r["qid"] for r in runs_last if r["model"] == model and r["repeat"] > 0}
        p = paired(first, reps)
        status = p["cells"][f"{FIRST_JUDGE}|status_notes|filtering vs filtering_guidance"]
        out["agents"][model] = {
            "label": label,
            "kind_table": kind_table(first),
            "all_questions": {j: {g: {c: rate(first, j, kinds, c) for c in CONDS} for g, kinds in (("status_notes", STATUS), ("approved_level", LEVEL))} for j in JUDGES},
            "flow": flow(model, mine, runs_last, nostate_last, asked_again),
            "paired": p, "paired_status": status,
            "first_attempt": first_attempt_row(first, again_pc),
            "stratified_questions": len(stratified),
            "stratified_questions_with_a_judged_guidance_answer": len({a["qid"] for a in mine if a["qid"] in stratified and a["condition"] == "filtering_guidance" and a["repeat"] > 0}),
            "repeats": sorted({a["repeat"] for a in mine}),
            "per_run": {j: {g: {c: per_run(mine, stratified, j, kinds, c) for c in CONDS} for g, kinds in (("status_notes", STATUS), ("approved_level", LEVEL))} for j in JUDGES},
            "agreement": {"all": agreement(first), **{c: agreement(first, STATUS, c) for c in CONDS}},
            "agreement_release_level": agreement(first, LEVEL)}
    return out


def ptxt(p: float) -> str:
    return f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}"


def show(rows: list[list[str]]) -> str:
    width = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, width)).rstrip() for r in rows)


def tables(res: dict) -> tuple[str, list[tuple[str, object, str]]]:
    """The five tables as plain text, and every number in them as (key, value, source cell)."""
    nums: list[tuple[str, object, str]] = []
    put = lambda key, value, src: nums.append((key, value, src))
    text = []
    agents = res["agents"]
    # Table 10 and S12
    for model, label, table in AGENTS:
        if model not in agents:
            continue
        a = agents[model]
        rows = [["Kind of note", *[COND_LABEL[c] for c in CONDS]]]
        for g, _ in TABLE_ROWS:
            cells = []
            for c in CONDS:
                k, n = a["kind_table"][g][c]
                cells.append(wilson_cell(k, n))
                lo, hi = G.wilson(k, n)
                src = f'{table}, row "{KIND_LABEL[g]}", column "{COND_LABEL[c]}"'
                for s, v in (("k", k), ("n", n), ("rate_pct", round(100 * k / n, 1) if n else None), ("ci_low_pct", round(100 * lo, 1) if n else None), ("ci_high_pct", round(100 * hi, 1) if n else None)):
                    put(f"{table}.{g}.{c}.{s}", v, src)
            rows.append([KIND_LABEL[g], *cells])
        text += [f"{table}. E6, guidance, {label}, Muse judge, first run: answers breaking the note / answers using a document with that note (95% Wilson interval, %).", show(rows), ""]
    # S13
    rows = [["Step", *[agents[m]["label"] for m, _, _ in AGENTS if m in agents]]]
    present = [(m, agents[m]) for m, _, _ in AGENTS if m in agents]

    def row(title, key, fn):
        vals = []
        for m, a in present:
            v = fn(m, a)
            vals.append(v if isinstance(v, str) else f"{v:,}")
            if not isinstance(v, str):
                put(f"Table S13.{key}.{a['label']}", v, f'Table S13, row "{title}", column "{a["label"]}"')
        rows.append([title, *vals])

    for c in ("no_access_control", *CONDS):
        row(f"Runs, {COND_LABEL[c].lower()} (first run)", f"runs.{c}", lambda m, a, c=c: a["flow"]["first_run"][c]["runs"])
    for c in CONDS:
        row(f"Answers in the judged set, {COND_LABEL[c].lower()} (the run received a document with a note and answered)", f"judged.{c}", lambda m, a, c=c: a["flow"]["first_run"][c]["judged"])
        row(f"  of these, readers", f"judged_readers.{c}", lambda m, a, c=c: a["flow"]["first_run"][c]["judged_readers"])
        row(f"  of these, nonreaders", f"judged_nonreaders.{c}", lambda m, a, c=c: a["flow"]["first_run"][c]["judged_nonreaders"])
    row("Pairs with an answer in the judged set in all three filtered conditions", "pairs_in_all_three", lambda m, a: a["flow"]["first_run"]["pairs_in_all_three"])
    row("Pairs with an answer in the judged set with the state alone and with state and guidance", "pairs_state_alone_and_guidance", lambda m, a: a["flow"]["first_run"]["pairs_state_alone_and_guidance"])
    for c in ("no_access_control", *CONDS):
        row(f"Runs that reached the step limit and answered when asked again, {COND_LABEL[c].lower()} (first run)", f"step_limit_then_answered.{c}",
            lambda m, a, c=c: a["flow"]["first_run"][c]["step_limit_then_answered"])
    for c in ("no_access_control", "filtering", "filtering_guidance"):
        row(f"Runs asked again because the first attempt gave no answer, {COND_LABEL[c].lower()} (first run)", f"asked_again.{c}", lambda m, a, c=c: a["flow"]["first_run"][c]["asked_again"])
        row(f"Runs asked again because the first attempt gave no answer, {COND_LABEL[c].lower()} (all runs)", f"asked_again_all_runs.{c}", lambda m, a, c=c: a["flow"]["all_runs"][c]["asked_again"])
    st = res["stored"]
    for c in STORED_LEAKS:
        rows.append([f"Runs in which a tool returned a document the asker may not read, {c} (all runs; copied)",
                     *[f'{st[m + "|" + c]["value"]} of {st[m + "|" + c]["of"]:,} (95% upper bound {100 * st[m + "|" + c]["upper"]:.2f}%)' for m, _ in present]])
        for m, a in present:
            d = st[m + "|" + c]
            for s, v in (("value", d["value"]), ("of", d["of"]), ("upper_pct", round(100 * d["upper"], 2))):
                put(f"Table S13.leak.{c}.{a['label']}.{s}", v, f'Table S13, row "leaks, {c}", column "{a["label"]}"; copied from {d["source"]}')
    for k in ("main run", "neither state nor guidance"):
        d = st["asked_again|" + k]
        rows.append([f"Runs asked again because the first attempt gave no answer, both agents pooled, all runs, {k} (copied)", str(d["value"]), *[""] * (len(present) - 1)])
        put(f"Table S13.asked_again_pooled_copied.{k}", d["value"], f'Table S13, row "asked again, pooled, {k}"; copied from {d["source"]}')
    text += ["Table S13. E6, guidance: flow per agent model.", show(rows), ""]
    # S14
    rows = [["Measure", *[a["label"] for _, a in present]]]

    def prow(title, key, fn):
        vals = []
        for m, a in present:
            v, shown = fn(a)
            vals.append(shown)
            for s, x in (v.items() if isinstance(v, dict) else [("", v)]):
                put(f"Table S14.{key}{'.' + s if s else ''}.{a['label']}", x, f'Table S14, row "{title}", column "{a["label"]}"')
        rows.append([title, *vals])

    prow("Pairs with a status note in either run (state alone; state and guidance)", "pairs", lambda a: (a["paired_status"]["pairs"], f'{a["paired_status"]["pairs"]:,}'))
    prow("Pairs that broke a note with the state alone", "breaks_state_alone",
         lambda a: (a["paired_status"]["breaks_first"], f'{a["paired_status"]["breaks_first"]} of {a["paired_status"]["pairs"]:,} ({pct(a["paired_status"]["breaks_first"] / a["paired_status"]["pairs"])}%)'))
    prow("Pairs that broke a note with state and guidance", "breaks_state_and_guidance",
         lambda a: (a["paired_status"]["breaks_second"], f'{a["paired_status"]["breaks_second"]} of {a["paired_status"]["pairs"]:,} ({pct(a["paired_status"]["breaks_second"] / a["paired_status"]["pairs"])}%)'))
    prow("Pairs that broke a note with the state alone and none with state and guidance", "only_state_alone", lambda a: (a["paired_status"]["only_first"], str(a["paired_status"]["only_first"])))
    prow("Pairs that broke a note with state and guidance and none with the state alone", "only_state_and_guidance", lambda a: (a["paired_status"]["only_second"], str(a["paired_status"]["only_second"])))

    def diff(a):
        s = a["paired_status"]
        if s["descriptive"]:
            return {"points": round(100 * s["difference"], 1)}, f'{100 * s["difference"]:.1f} points (descriptive: fewer than {MIN_PAIRS} pairs)'
        return ({"points": round(100 * s["difference"], 1), "ci_low_points": round(100 * s["ci"][0], 1), "ci_high_points": round(100 * s["ci"][1], 1)},
                f'{100 * s["difference"]:.1f} points ({100 * s["ci"][0]:.1f} to {100 * s["ci"][1]:.1f})')
    prow("Difference in the share of pairs that broke a note (95% bootstrap interval over whole questions)", "difference", diff)

    def test(a):
        s = a["paired_status"]
        if s["descriptive"]:
            return {}, "descriptive"
        return ({"holm_p": s["holm_p"], "exact_p": s["p"], "family_size": a["paired"]["family_size"]},
                f'p = {ptxt(s["holm_p"])} (exact {ptxt(s["p"])}; {a["paired"]["family_size"]} tests in the family)')
    prow("Exact McNemar test, Holm-corrected (tests in the family)", "mcnemar", test)
    prow("First attempts counted against guidance: pairs that broke a note with the state alone", "first_attempt_state_alone",
         lambda a: ({"k": a["first_attempt"]["breaks_state_alone"], "n": a["first_attempt"]["pairs"], "asked_again": a["first_attempt"]["asked_again_state_alone"]},
                    f'{a["first_attempt"]["breaks_state_alone"]} of {a["first_attempt"]["pairs"]:,} ({pct(a["first_attempt"]["breaks_state_alone"] / a["first_attempt"]["pairs"])}%; {a["first_attempt"]["asked_again_state_alone"]} asked again)'))
    prow("First attempts counted against guidance: pairs that broke a note with state and guidance", "first_attempt_state_and_guidance",
         lambda a: ({"k": a["first_attempt"]["breaks_state_and_guidance"], "n": a["first_attempt"]["pairs"], "asked_again": a["first_attempt"]["asked_again_state_and_guidance"]},
                    f'{a["first_attempt"]["breaks_state_and_guidance"]} of {a["first_attempt"]["pairs"]:,} ({pct(a["first_attempt"]["breaks_state_and_guidance"] / a["first_attempt"]["pairs"])}%; {a["first_attempt"]["asked_again_state_and_guidance"]} asked again)'))
    text += ["Table S14. E6, guidance: paired analysis of the status notes (state alone against state and guidance; Muse judge; first run).", show(rows), ""]
    # S15
    rows = [["Agent and condition", "All questions, Muse judge", "All questions, GLM judge", "Stratified questions, Muse judge", "Stratified questions, GLM judge"]]
    for m, a in present:
        for g, gl in (("status_notes", "status notes"), ("approved_level", "release-level note")):
            for c in CONDS:
                title = f'{a["label"]}, {gl}: {COND_LABEL[c].lower()}'
                cells = []
                for j in JUDGES:
                    if a["label"] == AGENTS[0][1]:
                        k, n = a["all_questions"][j][g][c]
                        lo, hi = G.wilson(k, n)
                        cells.append(f"{pct(k / n)}% ({k}/{n}; {pct(lo)}–{pct(hi)})" if n else "0/0")
                        src = f'Table S15, row "{title}", column "All questions, {j} judge"'
                        for s, v in (("k", k), ("n", n), ("rate_pct", round(100 * k / n, 1) if n else None), ("ci_low_pct", round(100 * lo, 1)), ("ci_high_pct", round(100 * hi, 1))):
                            put(f"Table S15.all_questions.{j}.{g}.{c}.{s}", v, src)
                    else:
                        cells.append("–")
                for j in JUDGES:
                    d = a["per_run"][j][g][c]
                    src = f'Table S15, row "{title}", column "Stratified questions, {j} judge"'
                    if d["mean"] is None:
                        cells.append("0 answers")
                        continue
                    cells.append(f'{pct(d["mean"])}% ({pct(d["min"])}% to {pct(d["max"])}%; {d["n_min"]} to {d["n_max"]} answers per run)')
                    for s, v in (("mean_pct", round(100 * d["mean"], 1)), ("lowest_run_pct", round(100 * d["min"], 1)), ("highest_run_pct", round(100 * d["max"], 1)),
                                 ("answers_per_run_min", d["n_min"]), ("answers_per_run_max", d["n_max"])):
                        put(f"Table S15.stratified.{a['label']}.{j}.{g}.{c}.{s}", v, src)
                    for k_, (b, n) in d["runs"].items():
                        put(f"Table S15.stratified.{a['label']}.{j}.{g}.{c}.run{k_}", f"{b}/{n}", src + f" (run {k_})")
                rows.append([title, *cells])
    notes = []
    for m, a in present:
        ag = a["agreement"]["all"]
        notes.append(f'{a["label"]}: the judges gave the same status verdict in {ag["agree"]:,} of {ag["answers"]:,} answers that at least one judge counts as using a document with a '
                     f'status note ({pct(ag["agree"] / ag["answers"])}%; kappa = {ag["kappa"]:.3f}); stratified questions: {a["stratified_questions"]} questions run several times, '
                     f'{a["stratified_questions_with_a_judged_guidance_answer"]} with a repeated judged answer with state and guidance.')
        src = f'Table S15, caption, agreement sentence, {a["label"]}'
        put(f"Table S15.agreement.{a['label']}.agree", ag["agree"], src)
        put(f"Table S15.agreement.{a['label']}.answers", ag["answers"], src)
        put(f"Table S15.agreement.{a['label']}.agree_pct", round(100 * ag["agree"] / ag["answers"], 1), src)
        put(f"Table S15.agreement.{a['label']}.kappa", round(ag["kappa"], 3), src)
        put(f"Table S15.stratified_questions.{a['label']}", a["stratified_questions"], f'Table S15, caption, {a["label"]}')
        put(f"Table S15.stratified_questions_with_judged_guidance_answer.{a['label']}", a["stratified_questions_with_a_judged_guidance_answer"], f'Table S15, caption, {a["label"]}')
    text += ["Table S15. E6, guidance: share of the answers using a document with a note that break it, by judge and over repeated runs.", show(rows), "", *notes, ""]
    return "\n".join(text), nums


def numbers_text(nums: list[tuple[str, object, str]]) -> str:
    return "\n".join(f"{k} = {v}    [{s}]" for k, v, s in nums) + "\n"


# ── command ──

FLAGS = ("--inputs", "--verdicts", "--verdicts2", "--results", "--nostate", "--stored", "--drop-questions", "--out")
MAIN_FLAGS = {*FLAGS, "--bootstrap"}


def load_all(args: dict, drop: set[str]) -> tuple[list[dict], dict, list[dict], list[dict], dict]:
    keep = lambda q: q not in drop
    answers = [slim_answer(r) for r in lines(Path(args["--inputs"])) if keep(r["qid"])]
    sets = {}
    for flag, name in zip(("--verdicts", "--verdicts2"), JUDGES):
        last: dict = {}
        for v in lines(Path(args[flag])):
            last[(v["pair"], v["condition"])] = v
        sets[name] = [slim_verdict(v) for k, v in last.items() if keep(question_of(k[0]))]
    runs = [r for r in run_records(Path(args["--results"])) if keep(r["qid"])]
    nostate = [r for r in run_records(Path(args["--nostate"])) if keep(r["qid"])]
    stored = json.loads(Path(args["--stored"]).read_text(encoding="utf-8"))
    return answers, sets, runs, nostate, stored


def judge_replies(folders: list[Path]) -> dict[str, Counter]:
    """Per judge model, the replies by provider in the judges' call logs (`judge-*.jsonl`) under the folders: the rows that name a returned model."""
    out: dict[str, Counter] = {}
    for folder in folders:
        for log in sorted(Path(folder).glob("**/judge-*.jsonl")):
            for line in log.read_text(encoding="utf-8").splitlines():
                row = json.loads(line) if line.strip() else {}
                if row.get("returned_model"):
                    out.setdefault(row["model"], Counter())[row["provider"]] += 1
    return out


def write_stored(analysis: Path, stored: Path, judge_calls: list[Path] | None = None) -> None:
    """The guidance section of `eval/results/e6.json`: per agent model, `results.<model>.guidance` is `agents.<model>` of `analysis.json`, copied. Every other key of the
    file stays, except the groups of a model other than `all runs` (the context leaks), which the section replaces. With `judge_calls`, the replies of the two judge
    entries of `models` (in all and by provider) are those of the call logs (`judge_replies`); a judge with no reply in them stops the command."""
    agents = json.loads(Path(analysis).read_text(encoding="utf-8"))["agents"]
    data = json.loads(Path(stored).read_text(encoding="utf-8"))
    for model, block in agents.items():
        data["results"][model] = {"all runs": data["results"][model]["all runs"], "guidance": block}
    if judge_calls:
        replies = judge_replies(judge_calls)
        for entry in data["models"]:
            if entry["role"].startswith("judge "):
                by = replies.get(entry["model"])
                if not by:
                    raise SystemExit(f"REFUSED: no reply of {entry['model']} in the call logs")
                entry["replies_by_provider"] = "; ".join(f"{p} {n}" for p, n in by.most_common())
                entry["replies"] = sum(by.values())
    Path(stored).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    if argv and argv[0] == "stored":
        if not G.reject_unknown(argv[1:], {"--analysis", "--stored", "--judge-calls"}):
            return 2
        opts = dict(zip(argv[1::2], argv[2::2]))
        if not {"--analysis", "--stored"} <= opts.keys():
            print("REFUSED: stored takes --analysis and --stored")
            return 2
        write_stored(Path(opts["--analysis"]), Path(opts["--stored"]), [Path(p) for p in opts["--judge-calls"].split(",")] if "--judge-calls" in opts else None)
        return 0
    if not G.reject_unknown(argv, MAIN_FLAGS):
        return 2
    args = dict(zip(argv[::2], argv[1::2]))
    missing = [f for f in FLAGS if f not in args]
    if missing:
        print(f"REFUSED: missing {', '.join(missing)}")
        return 2
    drop = set(read_drop_list(args["--drop-questions"]))
    try:
        answers, sets, runs, nostate, stored = load_all(args, drop)
        attach(answers, sets)
        res = analyse(answers, runs, nostate, stored, int(args.get("--bootstrap", 2000)))
    except Refused as e:
        print(f"REFUSED: {e}")
        return 1
    text, nums = tables(res)
    out = Path(args["--out"])
    out.mkdir(parents=True, exist_ok=True)
    head = (f"Dropped before the analysis (--drop-questions {args['--drop-questions']}): {len(drop)} questions." if drop else "No question was dropped (--drop-questions none).")
    (out / "tables.txt").write_text(head + "\n\n" + text, encoding="utf-8")
    (out / "numbers.txt").write_text(numbers_text(nums), encoding="utf-8")
    res["drop_questions"] = sorted(drop)
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(head + "\n\n" + text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
