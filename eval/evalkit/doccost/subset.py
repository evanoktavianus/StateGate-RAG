"""The first N pairs of the fixed list against all pairs, from ONE run (same run, same machine): is the median over all pairs inside the
95% interval of the median over the first N?

The fixed list is not mixed alike all the way through (it turns over the workflows and the asker thirds while each still has pairs),
so the report shows the mix of the first N and of all at the top and compares three views, each printed in full:
  (i)   all pairs, unweighted;
  (ii)  each group separately (each asker third; each workflow): like with like;
  (iii) all pairs reweighted to the first N's group shares (by third; by workflow): like with like.
Every row says whether the median over all lies inside the first N's interval. Views (ii) and (iii) decide, because they compare the
same mix; view (i) also moves with the mix. A view that the rows cannot give (no third, one workflow) is printed as not available.

The first N are taken by position in the fixed list (`--pairs`, or the run's own pairs file when its sha256 matches), never by the
order of the run's rows: by pair, the rows whose (question, asker) is among the list's first N entries; by question, the rows whose
question is among the first N distinct questions of the list (a run whose rows are questions times a fixed set of people).

    python -m evalkit.doccost check-subset RUN [--first 120] [--by pair|question] [--pairs LIST] [--group KEY ...] --md OUT.md --json OUT.json

--group names the row fields that make the groups of views (ii) and (iii) (default: third and workflow; asker for a run whose askers
are a fixed set of test people).

RUN is a run's result file or its records (<out>.records.jsonl). The summaries are made exactly as the run's own (`run.summarise`
with the HTTP stages), so the first N's interval is the run's own kind of interval (stats.pair_summary: the widest of askers,
questions, or both resampled)."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from . import httpclient, records, run as run_mod

GROUPS = ("third", "workflow")


def load_run(path: str | Path) -> dict:
    path = Path(path)
    if path.name.endswith(".records.jsonl"):
        return httpclient.finish(records.load(path))
    return json.loads(path.read_text())


def fixed_list(run: dict, pairs_path: str | None) -> tuple[list[dict], str]:
    """The fixed ordered list: `pairs_path`, or the run's own pairs file when it is there with the run's sha256."""
    settings = run.get("settings", {})
    path = Path(pairs_path or settings.get("pairs_file", ""))
    if not path.is_file():
        raise ValueError(f"the fixed list is needed (--pairs): {path} is not there")
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if pairs_path is None and sha != settings.get("pairs_file_sha256"):
        raise ValueError(f"{path} is not the run's pairs file (sha256 {sha[:12]}, the run's {str(settings.get('pairs_file_sha256'))[:12]})")
    return json.loads(data)["pairs"], sha


def first_rows(rows: list[dict], listed: list[dict], first: int, by: str) -> list[dict]:
    """The rows of the first `first` entries (by pair) or of the first `first` questions (by question) of the list, in list order."""
    if by == "pair":
        place = {(p["question"], p["asker"]): i for i, p in enumerate(listed)}
        missing = [(r["question"], r["asker"]) for r in rows if (r["question"], r["asker"]) not in place]
        if missing:
            raise ValueError(f"{len(missing)} rows are not in the fixed list, e.g. {missing[0]}")
        return sorted((r for r in rows if place[(r["question"], r["asker"])] < first), key=lambda r: place[(r["question"], r["asker"])])
    if by == "question":
        order = list(dict.fromkeys(p["question"] for p in listed))
        keep = {q: i for i, q in enumerate(order[:first])}
        return sorted((r for r in rows if r["question"] in keep), key=lambda r: (keep[r["question"]], r["asker"]))
    raise ValueError(by)


def group_of(rows: list[dict], listed: list[dict], key: str, by: str) -> dict | None:
    """Each row's group (third or workflow): from the row, or by question from the list's first entry of that question. None when the
    rows cannot give the view (the key is missing or has a single value)."""
    if all(r.get(key) is not None for r in rows):
        g = {id(r): r[key] for r in rows}
    elif by == "question":
        first_of = {}
        for p in listed:
            first_of.setdefault(p["question"], p.get(key))
        g = {id(r): first_of.get(r["question"]) for r in rows}
        if any(v is None for v in g.values()):
            return None
    else:
        return None
    return g if len(set(g.values())) > 1 else None


def summarise(rows: list[dict], run: dict) -> dict:
    channels = run["settings"]["channels"]
    history = (run.get("histories") or {}).get("entries", {}).get("total") or run["collection"].get("history_entries_total")
    return run_mod.summarise(rows, channels, run["collection"]["documents"], history, httpclient.HTTP_STAGES, instrumented=set(channels))


def weighted_median(values: list[float], weights: list[float]) -> float:
    pairs = sorted(zip(values, weights))
    total, acc = sum(weights), 0.0
    for v, w in pairs:
        acc += w
        if acc >= total / 2:
            return v
    return pairs[-1][0]


def _measures(summary: dict):
    for ch, m in summary.items():
        for k, v in m.items():
            if isinstance(v, dict) and "median" in v and "median_ci95" in v:
                yield ch, k, v


def _row(view, group, ch, k, a, median_all, n_all):
    lo, hi = a["median_ci95"]
    return {"view": view, "group": group, "channel": ch, "measure": k, "unit": a.get("unit", "ms"), "n_first": a["pairs"],
            "median_first": a["median"], "interval_first": [lo, hi], "margin_by": a.get("margin_by"), "n_all": n_all,
            "median_all": median_all, "inside": lo <= median_all <= hi}


def mix(rows: list[dict], groups: dict) -> dict:
    c = Counter(groups[id(r)] for r in rows)
    return {str(k): {"pairs": n, "share": n / len(rows)} for k, n in sorted(c.items(), key=lambda kv: str(kv[0]))}


def check_subset(run: dict, first: int = 120, by: str = "pair", listed: list[dict] | None = None, groups=GROUPS) -> dict:
    rows_all = run["per_pair"]
    sub = first_rows(rows_all, listed, first, by)
    if not sub:
        raise ValueError("no row is among the first entries of the list")
    s_first, s_all = summarise(sub, run), summarise(rows_all, run)
    out_rows, notes, mixes = [], [], {}
    for ch, k, a in _measures(s_first):
        b = s_all.get(ch, {}).get(k)
        if b:
            out_rows.append(_row("(i) all pairs, unweighted", "all", ch, k, a, b["median"], b["pairs"]))
    for key in groups:
        g = group_of(rows_all, listed, key, by)
        if g is None:
            notes.append(f"views per {key} and reweighted by {key}: not available, the rows have no {key} or a single one")
            continue
        mixes[key] = {"first": mix(sub, g), "all": mix(rows_all, g)}
        for value in sorted(set(g.values()), key=str):
            part_first = [r for r in sub if g[id(r)] == value]
            part_all = [r for r in rows_all if g[id(r)] == value]
            if not part_first:
                notes.append(f"view per {key}, {value}: not available, no row of the first {first} in it")
                continue
            pf, pa = summarise(part_first, run), summarise(part_all, run)
            for ch, k, a in _measures(pf):
                b = pa.get(ch, {}).get(k)
                if b:
                    out_rows.append(_row(f"(ii) per {key}", str(value), ch, k, a, b["median"], b["pairs"]))
        # (iii): every pair of all weighted so that each group has its share among the first N
        share_first = Counter(g[id(r)] for r in sub)
        share_all = Counter(g[id(r)] for r in rows_all)
        weight_of = {v: (share_first[v] / len(sub)) / (share_all[v] / len(rows_all)) for v in share_all}
        group_of_pair = {f"{r['question']}|{r['asker']}": g[id(r)] for r in rows_all}
        for ch, k, a in _measures(s_first):
            b = s_all.get(ch, {}).get(k)
            if not b:
                continue
            w = [weight_of[group_of_pair[p]] for p in b["pair_ids"]]
            if sum(w) == 0:
                continue
            out_rows.append(_row(f"(iii) reweighted to the first {first}'s {key} shares", "all", ch, k, a,
                                 weighted_median(b["pair_values"], w), b["pairs"]))
    by_view = {}
    for r in out_rows:
        v = by_view.setdefault(r["view"], {"rows": 0, "inside": 0})
        v["rows"] += 1
        v["inside"] += r["inside"]
    deciding = [v for v in by_view if v.startswith(("(ii)", "(iii)"))]
    return {"first": first, "by": by, "rows_first": len(sub), "rows_all": len(rows_all), "size": run.get("size"),
            "commit": run.get("provenance", {}).get("code", {}).get("commit"), "groups": list(groups), "mix": mixes, "notes": notes,
            "views": by_view, "decide": {"views": deciding, "inside": sum(by_view[v]["inside"] for v in deciding),
                                         "rows": sum(by_view[v]["rows"] for v in deciding),
                                         "why": "views (ii) and (iii) compare the same mix of groups; view (i) also moves with the mix"},
            "rows": out_rows}


def markdown(rep: dict) -> str:
    f = lambda x: f"{x:.3f}" if abs(x) < 10 else f"{x:.1f}"
    unit = "pairs" if rep["by"] == "pair" else "questions"
    lines = [f"# The first {rep['first']} {unit} against all, one run ({rep['size']}, commit {rep['commit']})", "",
             f"Rows: {rep['rows_first']} of the first {rep['first']} {unit}, {rep['rows_all']} in all. Same run, same machine.", ""]
    for key, m in rep["mix"].items():
        lines += [f"Mix by {key}:", "", f"| {key} | first {rep['first']}: pairs | share | all: pairs | share |", "|---|---:|---:|---:|---:|"]
        for v in sorted(set(m["first"]) | set(m["all"]), key=str):
            a, b = m["first"].get(v, {"pairs": 0, "share": 0.0}), m["all"].get(v, {"pairs": 0, "share": 0.0})
            lines.append(f"| {v} | {a['pairs']} | {100 * a['share']:.1f}% | {b['pairs']} | {100 * b['share']:.1f}% |")
        lines.append("")
    for n in rep["notes"]:
        lines.append(f"- {n}")
    d = rep["decide"]
    lines += ["", f"Deciding views: {', '.join(d['views']) or 'none available'}: {d['inside']} of {d['rows']} rows inside ({d['why']}).", ""]
    lines += ["| View | Rows | Inside |", "|---|---:|---:|"] + [f"| {v} | {x['rows']} | {x['inside']} |" for v, x in rep["views"].items()] + [""]
    lines += [f"| View | Group | Channel | Measure | First {rep['first']}: median [95% interval] (pairs) | All: median (pairs) | Inside |",
              "|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        lo, hi = r["interval_first"]
        lines.append(f"| {r['view']} | {r['group']} | {r['channel']} | {r['measure']} | {f(r['median_first'])} [{f(lo)}, {f(hi)}] ({r['n_first']}) | "
                     f"{f(r['median_all'])} ({r['n_all']}) | {'yes' if r['inside'] else 'NO'} |")
    return "\n".join(lines) + "\n"
