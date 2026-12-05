"""Every derived E6 output, made from the records that ship, in one pipeline.

    python -m evalkit.e6.release --run RUN_FOLDER --plan PLAN.json --per-key last|first --drop-questions FILE|none --out DIR [--e7 E7_RESULTS[,E7_RESULTS...]] [--config E6_CONFIG]

Steps, in order (each prints what it removed or made):
  1. select          RUN_FOLDER/results.jsonl and nostate_results.jsonl, one record per run key (`--per-key`, `evalkit.e6.select`), written as
                     (the run must be complete, as E7's scoring requires: every key of the plan (`--plan`, the runner's plan) and every no-state run of the pairs of
                     RUN_FOLDER/answers.jsonl.gz has a record, no record has a key outside them, and no kept record ended without an answer (`runcheck.RUN_AGAIN`); otherwise the
                     step stops, exit status 1, naming the keys)
                     (the tries not kept are checked for context leaks for the run log only: RUN_FOLDER/earlier_tries_scan/, printed, never reported)
                     DIR/results.jsonl.gz and DIR/nostate_results.jsonl.gz: the records that ship, every question kept. The list of `--drop-questions` is copied
                     to DIR/drop_questions.txt (`none`: an empty file), so the shipped records and the list give every figure again.
  2. search kinds    DIR/search_kinds.json: per model and condition, the searches of each kind (keyword, semantic, hybrid), their share, and the searches
                     refused for naming no kind or another one; from the shipped records without the dropped questions.
  2b. providers     DIR/providers.json: per model and arm (each E6 condition, the no-state arm, each judge, each E7 run folder), the answered calls served by each
                     provider, their share, and the quantization OpenRouter returned for each model and provider (counted over all its call-log rows, not per arm). With --config (the run's
                     configuration) each arm also gets its pinned provider and the share of its calls served by any other; a share above 10% is flagged.
  3. context leaks   `evalkit.e6.context_leaks` on the shipped records with the list (DIR/context_leaks.json.gz) and with none
                     (DIR/with_dropped_questions/context_leaks.json.gz, the sensitivity figures).
  4. answer time     `evalkit.answer_time` on the shipped records and on every E7 results file of `--e7` (each run folder: both models, every repeat), with the
                     list: DIR/answer_time.json and .md.
  5. query vectors   `evalkit.e6.query_vectors.pack` of RUN_FOLDER: DIR/query_vectors.f32.part-NN and DIR/query_vectors_index.json, for the replay
                     (`evalkit.reproduce --only e6-tools`).
  6. tables          DIR/E6_TABLES.md: the context-leak table with the list and without it, the search kinds, the providers, the answer time.
  7. record          DIR/RELEASE.json: the arguments, the counts of every step, and the sha256 of every file written.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from docflow.agent_harness import tool_controller

from . import query_vectors as QV
from . import select as S


def search_kinds(records: list[dict]) -> dict:
    """Per "model | condition": the searches by kind, their share among the searches that named a kind the tool takes, and the refused ones.
    An E6 record keeps each call with its result (`steps[].tool_results`): a search counts as refused when its result is an error. An E7 record keeps each call
    with its arguments only (`tool_calls`): a search counts as refused when it names no kind the tool takes (the refusal of the argument check)."""
    out: dict = defaultdict(lambda: {**{k: 0 for k in tool_controller.SEARCH_KINDS}, "refused": 0, "runs": 0})
    for r in records:
        row = out[f"{r.get('model')} | {r.get('condition')}"]
        row["runs"] += 1
        calls = [t for s in r.get("steps") or [] for t in s.get("tool_results") or []] + list(r.get("tool_calls") or [])
        for t in calls:
            if t.get("name") != "search":
                continue
            kind = t.get("search_kind") if "search_kind" in t else tool_controller.search_kind(t.get("arguments"))
            if kind in tool_controller.SEARCH_KINDS and "error" not in (t.get("result") or {}):
                row[kind] += 1
            else:
                row["refused"] += 1
    for row in out.values():
        named = sum(row[k] for k in tool_controller.SEARCH_KINDS)
        row["searches"] = named
        row["share"] = {k: (round(row[k] / named, 4) if named else None) for k in tool_controller.SEARCH_KINDS}
    return dict(sorted(out.items()))


def kinds_markdown(kinds: dict) -> list[str]:
    head = "| model | condition | runs | searches | " + " | ".join(f"{k} (share)" for k in tool_controller.SEARCH_KINDS) + " | refused |"
    lines = [head, "|" + "---|" * (5 + len(tool_controller.SEARCH_KINDS))]
    for name, row in kinds.items():
        model, cond = name.split(" | ")
        cells = [f"{row[k]} ({row['share'][k]:.1%})" if row["share"][k] is not None else f"{row[k]} (-)" for k in tool_controller.SEARCH_KINDS]
        lines.append(f"| {model} | {cond} | {row['runs']} | {row['searches']} | " + " | ".join(cells) + f" | {row['refused']} |")
    never = sorted({k for row in kinds.values() for k in tool_controller.SEARCH_KINDS} - {k for row in kinds.values() for k in tool_controller.SEARCH_KINDS if row[k]})
    lines += ["", f"Kinds never chosen: {', '.join(never) if never else 'none'}."]
    return lines


def leak_markdown(path: Path) -> list[str]:
    from .analysis import table
    import gzip

    with gzip.open(path, "rt", encoding="utf-8") as f:
        doc = json.load(f)
    rows = table(doc["runs"])
    lines = ["| model | condition | runs | runs with a context leak | rate | 95% Wilson interval |", "|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    sel = doc.get("selection") or {}
    if sel:
        d = sel.get("drop_questions") or {}
        lines += ["", f"Selection: one record per run key ({sel['per_key']['rule']}; {sel['per_key']['removed']} records removed); questions left out: "
                      f"{d.get('present', 0)} of {d.get('listed', 0)} listed ({d.get('runs_removed', 0)} runs) from `{d.get('file')}`."]
    return lines


def scan_earlier_tries(earlier: list[dict], run: Path) -> None:
    """The tries that the selection does not keep (a run tried again keeps its last record only), checked for context leaks as the kept ones are. For the
    run log only: written to RUN_FOLDER/earlier_tries_scan/ and printed, never into the release folder or a reported figure."""
    if not earlier:
        print("earlier tries: none (every run key has one record)", flush=True)
        return
    from . import context_leaks as CL

    scan = run / "earlier_tries_scan"
    S.write(scan / "earlier_tries.jsonl.gz", earlier)
    CL.main(["--results", str(scan / "earlier_tries.jsonl.gz"), "--drop-questions", "none", "--per-key", "last", "--out", str(scan), "--earlier-tries", "1"])   # tries not kept: any stop
    import gzip

    with gzip.open(scan / "context_leaks.json.gz", "rt", encoding="utf-8") as f:
        runs = json.load(f)["runs"]
    leaking = [r for r in runs if r["context_leaks"] and r["condition"] != "no_access_control"]
    print(f"earlier tries (run log only): {len(runs)} tries not kept; {len(leaking)} with a context leak under a filtering condition"
          + (f", first: {leaking[0]['key']}" if leaking else ""), flush=True)


def call_rows(folder: Path, prefix: str) -> list[dict]:
    """The rows of the call logs `folder/calls/PREFIX*.jsonl` (an unfinished last line is skipped)."""
    return [row for f in sorted((Path(folder) / "calls").glob(f"{prefix}*.jsonl")) for row in call_rows_of(f)]


def call_rows_of(path: Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


LARGE_FALLBACK_SHARE = 0.10   # an arm whose calls were served by a provider other than its pinned one in more than this share is flagged


def provider_shares(arms: list[tuple[str, list[dict]]], judge_calls: list[dict], quant_calls: list[dict], pins: dict | None = None) -> dict:
    """For each model and arm, the answered calls served by each provider and their share. `arms`: (arm, records) where a record's calls per provider are its
    `provider_calls` and the record's own `condition` is added to the arm name; `judge_calls`: judge call-log rows (arm `judge NAME`, from the file name kept in `_judge`);
    `quant_calls`: call-log rows from which the quantization of each (model, provider) is read, as OpenRouter returned it (`null` when it returned none).
    `pins` ({"models": {model: provider}, "judges": {name: provider}}, from the run's configuration): each group also gets its `pinned` provider, its `fallback_share`
    (the share of its calls served by any other provider) and `large_fallback` (that share above `LARGE_FALLBACK_SHARE`); without `pins` these are null."""
    groups: dict = defaultdict(Counter)
    for arm, records in arms:
        for r in records:
            for p, n in (r.get("provider_calls") or {}).items():
                groups[(r.get("model"), f"{arm} {r['condition']}" if r.get("condition") else arm)][p] += n
    for row in judge_calls:
        if row.get("provider"):
            groups[(row.get("model"), f"judge {row['_judge']}")][row["provider"]] += 1
    quant: dict = defaultdict(Counter)
    for row in quant_calls:
        if row.get("provider"):
            quant[(row.get("model"), row["provider"])][row.get("quantization")] += 1
    out = {}
    for (model, arm), c in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        total = sum(c.values())
        pin = None if pins is None else (pins.get("judges", {}).get(arm.split(" ", 1)[1]) if arm.startswith("judge ") else pins.get("models", {}).get(model))
        on_pin = sum(n for p, n in c.items() if pin and p.casefold() == pin.casefold())
        share = round(1 - on_pin / total, 4) if (pin and total) else None
        out[f"{model} / {arm}"] = {"calls": total, "pinned": pin, "fallback_share": share, "large_fallback": None if share is None else share > LARGE_FALLBACK_SHARE,
                                   "by_provider": {p: {"calls": n, "share": round(n / total, 4),
                                                       "quantization": {str(q): k for q, k in sorted(quant[(model, p)].items(), key=lambda x: str(x[0]))}}
                                                   for p, n in sorted(c.items(), key=lambda x: (-x[1], x[0]))}}
    return out


def providers_markdown(shares: dict) -> list[str]:
    lines = ["| model / arm | provider | calls | share | quantization OpenRouter returned (all call-log rows of this model and provider) |", "|---|---|---:|---:|---|"]
    for group, g in shares.items():
        for p, v in g["by_provider"].items():
            q = ", ".join(f"{k}: {n}" for k, n in v["quantization"].items()) or "no call log"
            lines.append(f"| {group} | {p} | {v['calls']} | {v['share']:.4f} | {q} |")
    if shares and all(g.get("pinned") is None for g in shares.values()):
        lines += ["", "Fallback share: not computed (no configuration given)."]
    else:
        large = [f"{group}: {g['fallback_share']:.4f} of {g['calls']} calls served by a provider other than {g['pinned']}" for group, g in shares.items() if g.get("large_fallback")]
        lines += ["", f"Arms whose fallback share is above {LARGE_FALLBACK_SHARE:.0%} of their calls: " + ("; ".join(large) if large else "none") + "."]
    return lines


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv: list[str]) -> int:
    kv = dict(zip(argv[::2], argv[1::2]))
    if not {"--run", "--plan", "--per-key", "--drop-questions", "--out"} <= set(kv):
        print(__doc__)
        return 2
    run, out, rule, drop_arg = Path(kv["--run"]), Path(kv["--out"]), kv["--per-key"], kv["--drop-questions"]
    out.mkdir(parents=True, exist_ok=True)
    counts: dict = {}
    drop = S.read_drop_list(drop_arg)

    plan = json.loads(Path(kv["--plan"]).read_text(encoding="utf-8"))
    planned = {"results": {r["key"] for r in plan}}
    if (run / "answers.jsonl.gz").exists():
        from . import nostate as N
        planned["nostate_results"] = {r["key"] for r in N.runs_of(S.read(run / "answers.jsonl.gz"), plan)}
    earlier: list[dict] = []
    # 1. select
    shipped = {}
    for name in ("results", "nostate_results"):
        src = run / f"{name}.jsonl"
        if not src.exists():
            continue
        records, cut = S.read_counted(src)
        kept, c = S.one_per_key(records, rule)
        try:
            S.require_complete(kept, planned.get(name), f"{src}")
        except S.Incomplete as e:
            print(e)
            return 1
        chosen = {id(r) for r in kept}
        earlier += [{**r, "key": f"{r['key']}#try{n}"} for n, r in enumerate(records) if id(r) not in chosen and "steps" in r and "condition" in r]  # the tries not kept that ran tools, each under a key of its own
        c["cut_lines_skipped"] = cut
        S.say(f"select, {name}: one record per run key", c)
        S.write(out / f"{name}.jsonl.gz", kept)
        shipped[name], counts[f"select_{name}"] = kept, c
    if "results" not in shipped:
        print(f"refused: {run}/results.jsonl is missing")
        return 2
    scan_earlier_tries(earlier, run)
    if drop_arg == "none":
        (out / "drop_questions.txt").write_text("", encoding="utf-8")
    else:
        shutil.copyfile(drop_arg, out / "drop_questions.txt")
    drop_file = str(out / "drop_questions.txt")

    # 2. search kinds
    main_records, c = S.drop_questions(shipped["results"] + shipped.get("nostate_results", []), drop)
    S.say("search kinds: questions left out", c)
    kinds = search_kinds(main_records)
    (out / "search_kinds.json").write_text(json.dumps(kinds, indent=1), encoding="utf-8")
    counts["search_kinds_drop"] = c

    # 2b. providers
    e7_paths = [Path(p) for p in kv["--e7"].split(",")] if "--e7" in kv else []
    arms = [("E6", main_records)]
    for p in e7_paths:
        e7_records, _ = S.read_counted(p)
        e7_kept, _ = S.one_per_key(e7_records, rule)
        try:
            S.require_complete(e7_kept, None, f"{p}")
        except S.Incomplete as e:
            print(e)
            return 1
        arms.append((f"E7 {p.parent.name}", S.drop_questions(e7_kept, drop)[0]))
    judge_calls = [{**row, "_judge": f.name.split("-")[1]} for f in sorted((run / "calls").glob("judge-*.jsonl")) for row in call_rows_of(f)]
    quant_calls = call_rows(run, "calls-") + call_rows(run, "nostate-") + judge_calls + [row for p in e7_paths for row in call_rows(p.parent, "calls-")]
    config = json.loads(Path(kv["--config"]).read_text(encoding="utf-8")) if "--config" in kv else None
    pins = None if config is None else {"models": {m: s.get("provider") for m, s in (config.get("models") or {}).items()},
                                         "judges": {n: s.get("provider") for n, s in (config.get("judges") or {}).items()}}
    shares = provider_shares(arms, judge_calls, quant_calls, pins)
    large = [g for g, v in shares.items() if v.get("large_fallback")]
    if large:
        print(f"WARNING: fallback share above {LARGE_FALLBACK_SHARE:.0%} of the calls in {len(large)} arm(s): " + "; ".join(f"{g} {shares[g]['fallback_share']}" for g in large), flush=True)
    counts["providers_large_fallback"] = large
    (out / "providers.json").write_text(json.dumps(shares, indent=1) + "\n", encoding="utf-8")
    counts["providers_groups"] = len(shares)
    S.say("providers: model and arm groups", {"groups": len(shares)})

    # 3. context leaks, with the list and without
    from . import context_leaks as CL

    nostate = ["--nostate", str(out / "nostate_results.jsonl.gz")] if "nostate_results" in shipped else []
    CL.main(["--results", str(out / "results.jsonl.gz"), *nostate, "--drop-questions", drop_file, "--per-key", rule, "--out", str(out)])
    CL.main(["--results", str(out / "results.jsonl.gz"), *nostate, "--drop-questions", "none", "--per-key", rule, "--out", str(out / "with_dropped_questions")])

    # 4. answer time
    from .. import answer_time as A

    logs = {"e6": out / "results.jsonl.gz", **({"e7": e7_paths} if e7_paths else {})}
    times = A.summarise(logs, rule, drop)
    (out / "answer_time.json").write_text(json.dumps(times, indent=1) + "\n", encoding="utf-8")
    (out / "answer_time.md").write_text(A.markdown(times) + "\n", encoding="utf-8")

    # 5. query vectors
    index = QV.pack([run], out)
    counts["query_vectors"] = index["counts"]
    S.say("query vectors", index["counts"])

    # 6. tables
    lines = ["# E6 tables, made from the shipped records", "", "## Context leaks (questions of drop_questions.txt left out)", "", *leak_markdown(out / "context_leaks.json.gz"),
             "", "## Context leaks with every question (sensitivity)", "", *leak_markdown(out / "with_dropped_questions" / "context_leaks.json.gz"),
             "", "## Search kinds the agent chose (questions of drop_questions.txt left out)", "", *kinds_markdown(kinds),
             "", "## Providers that served the calls, per model and arm (agent and no-state records without the questions of drop_questions.txt; judges: every call of the judge's call log)", "", *providers_markdown(shares),
             "", (out / "answer_time.md").read_text(encoding="utf-8")]
    (out / "E6_TABLES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 7. record
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "RELEASE.json")
    (out / "RELEASE.json").write_text(json.dumps({"argv": argv, "counts": counts, "files": {str(p.relative_to(out)): sha256(p) for p in files}}, indent=1), encoding="utf-8")
    print(f"release written to {out}: {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
