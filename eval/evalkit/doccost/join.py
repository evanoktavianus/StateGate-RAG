"""Joins the per-size JSON files into one table (Markdown and JSON): the blocks of one size merged, every measure at every size, the
precision of every measure after each block, and the log-log slope of every measure against the size's x value.

The x value is the number of documents (document test) or the measured mean number of history entries per document over all documents
(history test). Blocks of one size (runs on pairs [start:end) of the same ordered list) are merged in list order; the precision is
reported for the first n pairs at every block boundary n, so one can see at which number of pairs a target is first met. The join
reports; it does not judge: the precision is information, no number of pairs is chosen from it."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import httpclient, run as run_mod, stats

ORDER = ("a_visible", "a_visible_per_document_us", "a_visible_per_history_entry_us", "b_store_list", "c_keyword", "d_vector", "per_document",
         "decision", "visible_find", "visible_open", "rest", "server_total", "transport", "e_request",
         "e_request_first_reader", "e_request_later_reader", "c_keyword_first_reader", "c_keyword_later_reader", "d_vector_first_reader", "d_vector_later_reader",
         "reference_request_first_reader", "reference_request_later_reader", "plain_request", "reference_request", "access_adds", "access_adds_checking", "access_adds_enforcing", "normal_minus_reference_server_totals",
         *(f"{side}_ranking_pass{k}" for k in range(3) for side in ("normal", "reference")), "instrumentation", "tool_minus_direct")
CHANNEL_ORDER = ("first_calls", "keyword", "vector", "hybrid", "list", "open", "open_refused", "open_version", "open_version_refused",
                 "tool_search", "tool_search_semantic", "tool_search_hybrid", "tool_list", "tool_open", "tool_open_refused", "tool_open_version",
                 "tool_open_version_refused")


def x_of(d: dict) -> float:
    if d.get("study") == "history cost":
        h = d.get("histories") or {}
        return h["entries"]["mean"] if "entries" in h else d["collection"]["history_entries_total"] / d["collection"]["documents"]
    return d["collection"]["documents"]


def _fmt(x: float) -> str:
    return f"{x:.3f}" if abs(x) < 10 else f"{x:.1f}"


def merge(blocks: list[dict]) -> dict:
    """One size from its blocks: the blocks in list order, contiguous, of one pairs file; the per-pair rows put together."""
    blocks = sorted(blocks, key=lambda d: d.get("block", {}).get("start", 0))
    problems = []
    for a, b in zip(blocks, blocks[1:]):
        if a["block"]["end"] != b["block"]["start"]:
            problems.append(f"blocks {a['block']['start']}:{a['block']['end']} and {b['block']['start']}:{b['block']['end']} are not contiguous")
    if len({d["settings"]["pairs_file_sha256"] for d in blocks}) > 1:
        problems.append("the blocks read different pairs files")
    if len({x_of(d) for d in blocks}) > 1:
        problems.append("the blocks are of collections of different sizes")
    first = blocks[0]
    per_pair = [row for d in blocks for row in d["per_pair"]]
    boundaries, n = [], 0
    for d in blocks:
        n += len(d["per_pair"])
        boundaries.append(n)
    return {"first": first, "blocks": blocks, "per_pair": per_pair, "boundaries": boundaries, "problems": problems}


def _history_total(d: dict) -> int | None:
    if d.get("study") == "history cost" and "entries" in (d.get("histories") or {}):
        return d["histories"]["entries"]["total"]
    return d["collection"].get("history_entries_total")


def _summarise_kw(d: dict) -> dict:
    """The measures of a run file: those of the HTTP test for a run made over the web interface."""
    if d["settings"].get("interface") == "http":
        from . import httpclient

        return {"stages_map": httpclient.HTTP_STAGES, "instrumented": set(d["settings"]["channels"])}
    return {}


def join(paths: list[str], target_pct: float = 5.0) -> dict:
    loaded = []
    for p in paths:
        data = json.loads(Path(p).read_text())
        data["_file"], data["_sha256"] = p, hashlib.sha256(Path(p).read_bytes()).hexdigest()
        loaded.append(data)
    by_size: dict = {}
    for d in loaded:
        by_size.setdefault(d["size"], []).append(d)
    sizes = sorted((merge(v) for v in by_size.values()), key=lambda m: x_of(m["first"]))
    channels = [c for c in CHANNEL_ORDER if any(c in s["first"]["settings"].get("channels", s["first"]["settings"].get("modes", [])) for s in sizes)]
    names = list(channels)
    for s in sizes:
        f = s["first"]
        kw = _summarise_kw(f)
        s["summary"] = run_mod.summarise(s["per_pair"], names, f["collection"]["documents"], _history_total(f), **kw)
        s["precision_by_pairs"] = []
        for n in s["boundaries"]:
            part = run_mod.summarise(s["per_pair"][:n], names, f["collection"]["documents"], _history_total(f), **kw)
            s["precision_by_pairs"].append({"pairs": n, **check(part, target_pct)})
    inputs = [{"size": s["first"]["size"], "x": x_of(s["first"]), "documents": s["first"]["collection"]["documents"], "passages": s["first"]["collection"]["passages"],
               "files": [{"file": d["_file"], "sha256": d["_sha256"], "block": d.get("block")} for d in s["blocks"]], "pairs": len(s["per_pair"]),
               "commit": s["first"]["provenance"]["code"]["commit"], "source_hash": s["first"]["provenance"]["source_hash"]["sha256"],
               "pairs_file_sha256": s["first"]["settings"]["pairs_file_sha256"], "repetitions": s["first"]["settings"]["repetitions"],
               "failures": sum(len(d["failures"]) for d in s["blocks"]), "problems": s["problems"],
               "load_average_before_timing": [d.get("load_average_before_timing") for d in s["blocks"]],
               "machine": s["first"]["provenance"]["machine"].get("cpu"),
               "engine": s["first"]["provenance"].get("engine"),
               "server_settings": httpclient.server_settings(s["first"]["settings"]) if s["first"]["settings"].get("interface") == "http" else None} for s in sizes]
    same = {k: len({i[k] for i in inputs}) == 1 for k in ("commit", "source_hash", "pairs_file_sha256")}
    xs = [i["x"] for i in inputs]
    if any("first_calls" in s["summary"] for s in sizes):
        channels = ["first_calls", *channels]
    table, slopes, precision, ratios = {}, {}, {}, {}
    for ch in channels:
        table[ch], slopes[ch], precision[ch] = {}, {}, {}
        for stage in ORDER:
            cells = [s["summary"].get(ch, {}).get(stage) for s in sizes]
            if all(c is None for c in cells):
                continue
            table[ch][stage] = [None if c is None else {k: c[k] for k in ("median", "median_ci95", "p95", "n", "askers", "unit", "slowest_5pct_requests", "margin_by")} for c in cells]
            precision[ch][stage] = [None if c is None else c["precision"] for c in cells]
            if stage in stats.DIFFERENCES:
                slopes[ch][stage] = {"slope": None, "why": "a difference, not fitted"}
            elif "_ranking_pass" in stage:
                slopes[ch][stage] = {"slope": None, "why": "one pass, for the drift from pass to pass; not fitted"}
            elif all(c is not None for c in cells) and len(set(xs)) >= 2:
                try:
                    slopes[ch][stage] = stats.loglog_slope(xs, [(c["pair_values"], c["pair_askers"]) for c in cells])
                except ValueError as e:
                    slopes[ch][stage] = {"slope": None, "why": str(e)}
                asker_of = {p: a for c in cells for p, a in zip(c["pair_ids"], c["pair_askers"])}
                vals = [dict(zip(c["pair_ids"], c["pair_values"])) for c in cells]
                ratios.setdefault(ch, {})[stage] = [{"from": inputs[i]["size"], "to": inputs[i + 1]["size"], **stats.paired_ratio(vals[i], vals[i + 1], asker_of)}
                                                   for i in range(len(cells) - 1)]
            else:
                slopes[ch][stage] = {"slope": None, "why": "needs the measure at two or more sizes"}
    flags = []
    for ch, rows in table.items():  # reported, not judged: the visible-set time per document moving between sizes beyond its interval
        cells = rows.get("a_visible_per_document_us")
        for i in range(len(cells or []) - 1):
            x, y = cells[i], cells[i + 1]
            if x and y and (y["median_ci95"][0] > x["median_ci95"][1] or y["median_ci95"][1] < x["median_ci95"][0]):
                flags.append(f"{ch}: the visible-set time per document {'rises' if y['median'] > x['median'] else 'falls'} from {inputs[i]['size']} "
                             f"({x['median']:.2f} us) to {inputs[i + 1]['size']} ({y['median']:.2f} us), beyond both intervals")
    study = sizes[0]["first"].get("study") if sizes else None
    return {"study": study, "x_axis": "mean history entries per document" if study == "history cost" else "documents", "rule": stats.RULE,
            "target_pct": target_pct, "inputs": inputs, "same": same, "x": xs, "table": table, "slopes": slopes, "ratios": ratios, "precision": precision,
            "definitions": stats.DEFINITIONS, "flags": flags,
            "precision_by_pairs": {i["size"]: s["precision_by_pairs"] for i, s in zip(inputs, sizes)},
            "expectation": sizes[0]["first"].get("expectation") if sizes else None}


def check(summary: dict, target_pct: float = 5.0) -> dict:
    """Per measure of a summary, whether its precision is within the target, and the worst measure."""
    rows, worst = [], None
    for ch, m in summary.items():
        for k, v in m.items():
            if not isinstance(v, dict) or "precision" not in v:
                continue
            ok, pct = stats.within(v["precision"], k, target_pct)
            rows.append({"channel": ch, "measure": k, "within": ok, "pct": pct, "half_width": v["precision"]["half_width"], "unit": v["unit"]})
            if worst is None or (pct is None or (worst["pct"] is not None and pct > worst["pct"])):
                worst = rows[-1]
    return {"all_within": all(r["within"] for r in rows), "worst": worst, "measures": rows}


def markdown(j: dict) -> str:
    lines = [f"# {j['study'] or 'cost'}: against the {j['x_axis']}", ""]
    if j.get("expectation"):
        lines += [j["expectation"], ""]
    lines.append("| Size | x | Documents | Pairs | Repetitions | Failures | Commit | Source hash | Problems |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---|---|")
    for i in j["inputs"]:
        lines.append(f"| {i['size']} | {_fmt(i['x'])} | {i['documents']} | {i['pairs']} | {i['repetitions']} | {i['failures']} | {str(i['commit'])[:12]} | "
                     f"{i['source_hash'][:12]} | {'; '.join(i['problems']) or '-'} |")
    lines += ["", "Same across sizes: " + ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in j["same"].items()), ""]
    eng = [(i["size"], str(i["commit"])[:12], i.get("engine") or {}) for i in j["inputs"]]
    if len({c for _, c, _ in eng}) > 1:  # different test-code commits: name each, and whether the engine they ran is the same
        lines += ["Commit per size: " + "; ".join(f"{size} {c}" for size, c, _ in eng) + ". Engine per size (commit, sha256 of the engine's "
                  "files): " + "; ".join(f"{size} {e.get('commit')} {str(e.get('sha256'))[:12]}" for size, _, e in eng) +
                  (": the same engine at every size." if len({(e.get("commit"), e.get("sha256")) for _, _, e in eng}) == 1 else ": NOT the same engine."), ""]
    st = [(i["size"], i.get("server_settings")) for i in j["inputs"] if i.get("server_settings")]
    if st:
        lines += ["Server settings per size (untimed settling searches per channel and pair on the reference and on the normal servers; "
                  "prepared statements each database session keeps): " + "; ".join(f"{size}: reference {v['reference_settle']}, normal "
                  f"{v['normal_settle']}, statements kept {v['prepared_max']}" for size, v in st)]
        if any("note" in v for _, v in st):
            lines += ["", f"Statement cache: {httpclient.CACHE_NOTE}."]
        lines.append("")
    lines += [f"Definitions: {j['definitions']}", ""]
    if j.get("flags"):
        lines += ["## Flags (reported, not judged)", ""] + [f"- {f}" for f in j["flags"]] + [""]
    if j.get("ratios"):
        lines += ["## Growth between sizes (median of per-pair ratios [95% interval, askers resampled])", ""]
        for ch, rows in j["ratios"].items():
            for stage, steps in rows.items():
                cells = "; ".join(f"{r['from']}->{r['to']}: " + (f"{r['ratio']:.2f} [{r['ratio_ci95'][0]:.2f}, {r['ratio_ci95'][1]:.2f}]" if r.get("ratio") else "-") for r in steps)
                lines.append(f"- {ch} {stage}: {cells}")
        lines.append("")
    for ch, rows in j["table"].items():
        lines += [f"## {ch}", "", "Median over pairs [95% interval: the widest of askers, questions, or both resampled] and the 95-of-100 figure (descriptive); ms unless marked us.", ""]
        lines += ["| Measure | " + " | ".join(f"{i['size']} median | {i['size']} p95" for i in j["inputs"]) + " | log-log slope [95%] |",
                  "|---|" + "---:|---:|" * len(j["inputs"]) + "---|"]
        for stage, cells in rows.items():
            parts = []
            for c in cells:
                if c is None:
                    parts += ["-", "-"]
                else:
                    u = " us" if c["unit"] == "us" else ""
                    parts += [f"{_fmt(c['median'])}{u} [{_fmt(c['median_ci95'][0])}, {_fmt(c['median_ci95'][1])}]", f"{_fmt(c['p95'])}{u}"]
            s = j["slopes"][ch].get(stage, {})
            slope = f"{s['slope']:.3f} [{s['slope_ci95'][0]:.3f}, {s['slope_ci95'][1]:.3f}] ({s['sizes']} sizes)" if s.get("slope") is not None else f"- ({s.get('why', '')})"
            lines.append(f"| {stage} | " + " | ".join(parts) + f" | {slope} |")
        lines += ["", "Precision: median over pairs, half-width of its 95% interval (askers and questions resampled) in the unit and in % of the median "
                  "(for a difference: in % of the normal request's median).", "",
                  "| Measure | " + " | ".join(i["size"] for i in j["inputs"]) + " |", "|---|" + "---|" * len(j["inputs"])]
        for stage, cells in j["precision"][ch].items():
            parts = []
            for c in cells:
                if c is None:
                    parts.append("-")
                    continue
                pct = c.get("half_width_pct_of_normal_request") if stage in stats.DIFFERENCES else c.get("half_width_pct_of_median")
                parts.append(f"{_fmt(c['median_over_pairs'])} ± {_fmt(c['half_width'])} ({'-' if pct is None else f'{pct:.1f}%'})")
            lines.append(f"| {stage} | " + " | ".join(parts) + " |")
        lines.append("")
    lines += [f"## Precision by number of pairs (reported against {j['target_pct']}%, nothing decided from it)", "", f"Pairs: {j['rule']}.", ""]
    for size, rows in j["precision_by_pairs"].items():
        for r in rows:
            w = r["worst"]
            if w is None:
                lines.append(f"- {size}: no measure")
                continue
            pct = "-" if w["pct"] is None else f"{w['pct']:.1f}%"
            verdict = "every measure within" if r["all_within"] else "not every measure within"
            lines.append(f"- {size}, first {r['pairs']} pairs: {verdict}; worst {w['channel']} {w['measure']} {pct}")
    return "\n".join(lines) + "\n"
