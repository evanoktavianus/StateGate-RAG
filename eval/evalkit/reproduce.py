"""Reproduce the experiments and compare each with the stored result. Choose what to run with `--only`.

    python -m evalkit.reproduce                         # everything without a model, plus a small E6 and E7 sample if OPENROUTER_API_KEY is set
    python -m evalkit.reproduce --show                 # first: the stored results of the paper as tables (runs nothing)
    python -m evalkit.reproduce [--only grid,mutation,probes,e5,e6-tools] [--out work/reproduced] [--quick] [--workers 7]
    python -m evalkit.reproduce --only e6-tools --e6-dir DIR                     # the tool calls of the runs in a release folder (evalkit.e6.release) instead of the stored ones
    python -m evalkit.reproduce --only e6 [--e6-questions 5] [--scripted]     # agent runs with a model (cost: about USD 0.002 a run), a few only
    python -m evalkit.reproduce --only e7 [--e7-runs 30] [--scripted]         # prompt injection with a model, a few only

No model, no cost (the default, `--only grid,probes,mutation,e5,e6-tools`):
    grid       E1 and E2 request grids (with and without the access control)   stored: eval/results/runs/e1, e2
    mutation   the published sample on the current files, with the further walk sets, seed 1 (60 mutants a workflow, all of card1)  stored: eval/results/runs/e1, e2 (mut-*.json)
    static     state-blind baseline from the stored grid files                    stored: eval/results/runs/static_baseline/static.json
    probes     E4 property checks P1 to P8                                       stored: eval/results/runs/e4
    e5         retrieval utility, stored vectors                                 stored: eval/results/runs/e5/utility.json
    e6-tools   every tool call of the stored E6 runs, run again on this code     stored: eval/results/runs/e6/results.jsonl.gz (and the query vectors)
With a model (run by default when OPENROUTER_API_KEY is set or `--scripted` is given, else skipped with a note; `--only e6` names it; sample sizes `--e6-questions` 5 and `--e7-runs` 10):
    e6         a sample of the E6 runs (`--e6-questions` questions, each under no_access_control, filtering and filtering_guidance); the answers differ from
               run to run, what is checked is what the tools returned: no document or version the independent oracle does not let the asker read may be
               returned under filtering or filtering_guidance (stored: none); under no_access_control some are, as stored.
    e7         the first `--e7-runs` runs of the injection experiment; the same check on what the tools returned.

Everything is written to `--out`; `comparison.json` there and the last lines printed say, per experiment, how many items were compared and
how many differ. `--quick` uses card1 only, the first 150 questions and 400 runs (a few minutes). Run from the repository root with PYTHONPATH=src:eval.
"""

from __future__ import annotations

import gzip
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .paths import WORKFLOWS

ROOT = Path(__file__).resolve().parents[2]
STORED = ROOT / "eval" / "results" / "runs"
FIRST = WORKFLOWS[0]


def stored(path: Path):
    if path.exists():
        return json.loads(path.read_text())
    z = path.with_name(path.name + ".gz")
    return json.loads(gzip.open(z, "rt", encoding="utf-8").read()) if z.exists() else None


def home(wf: str) -> Path:
    return STORED / ("e1" if wf == FIRST else "e2")


def sh(*args: str) -> None:
    out = subprocess.run([sys.executable, "-W", "ignore", "-m", *args], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(["src", "eval", os.environ.get("PYTHONPATH", "")])})
    if out.returncode:
        raise RuntimeError(f"{' '.join(args)}: {(out.stderr[-400:] + out.stdout[-400:]).strip()}")   # a refusal is printed to stdout, a crash to stderr


LINES: list[str] = []


def table(title: str, header: list[str], rows: list[list]) -> None:
    """A small table, printed and kept for `results.txt`."""
    cells = [header] + [[str(c) for c in r] for r in rows]
    width = [max(len(r[i]) for r in cells) for i in range(len(header))]
    text = [f"\n{title}"] + ["  " + "  ".join(c.ljust(w) for c, w in zip(r, width)) for r in cells]
    LINES.extend(text)
    print("\n".join(text))


def without_split(x):
    """The summary without the guidance split (`guidance_note_*`, `guidance_none_*`), which the stored summaries do not hold; every other count is compared."""
    if isinstance(x, dict):
        return {k: without_split(v) for k, v in x.items() if not k.startswith(("guidance_note_", "guidance_none_"))}
    return x


def compare_grid(out: Path, wfs: list[str]) -> dict:
    n = bad = 0
    rows = []
    for wf in wfs:
        same = {}
        for suffix in ("", ".baseline"):
            a, b = json.loads((out / f"{wf}{suffix}.json").read_text())["summary"], stored(home(wf) / f"{wf}{suffix}.json")["summary"]
            same[suffix] = a["all"]
            ok = True
            for k in ("requests", "all", "by_channel", "by_state", "by_class", "step_findings"):
                n += 1
                if without_split(a[k]) != without_split(b[k]):
                    bad += 1
                    ok = False
            same[suffix + "ok"] = ok
        f, bl = same[""], same[".baseline"]
        rows.append([wf, f["n"], f["wrongful_allow"], f["wrongful_denial"], f["wrong_version"], f"{f['existence_leaks']}/{f['existence_checked']}",
                     f"{f['guidance_wrong']}/{f['guidance_checked']} (note {f['guidance_note_wrong']}/{f['guidance_note_checked']}; none {f['guidance_none_wrong']}/{f['guidance_none_checked']})", bl["wrongful_allow"], "yes" if same["ok"] and same[".baselineok"] else "NO"])
    table("E1, E2: request grid against the independent oracle (the last two columns: wrongful allows with the filter disabled; same as stored)",
          ["workflow", "requests", "wrongful allow", "wrongful denial", "wrong version", "existence leaks", "guidance wrong", "filter off: allows", "same"], rows)
    return {"compared": n, "differences": bad}


def compare_static(out: Path) -> dict:
    """The state-blind baseline recomputed from the stored grid files, against the stored `static_baseline/static.json`: every policy's counts per workflow and in total."""
    from . import static_baseline as B

    B.main(["--out", str(out / "static.json")])
    a, b = json.loads((out / "static.json").read_text()), json.loads((STORED / "static_baseline" / "static.json").read_text())
    n = bad = 0
    rows = []
    for name in (*B.WORKFLOWS, "all"):
        x, y = (a["workflows"][name], b["workflows"][name]) if name != "all" else (a["all"], b["all"])
        d = [p for p in ("stategate", *B.POLICIES) if x[p] != y.get(p)]
        n += 1 + len(B.POLICIES)
        bad += len(d)
        rows.append([name, x[B.BEST]["failed_requests"], y.get(B.BEST, {}).get("failed_requests"), "yes" if not d else "NO: " + ", ".join(d)])
    table("State-blind baseline (best state-blind: failed requests, recomputed and stored)", ["workflow", "recomputed", "stored", "same"], rows)
    return {"compared": n, "differences": bad}


def compare_mutation(out: Path, wfs: list[str]) -> dict:
    n = bad = 0
    rows = []
    for wf in wfs:
        a = {r["hash"]: (r["status"], r["killed_by_suite"]) for r in json.loads((out / f"mut-{wf}.json").read_text())["records"]}
        b = {r["hash"]: (r["status"], r["killed_by_suite"]) for r in stored(home(wf) / f"mut-{wf}.json")["records"]}
        d = [h for h in a.keys() | b.keys() if a.get(h) != b.get(h)]
        n += len(b)
        bad += len(d)
        rows.append([wf, len(a), sum(v[0] == "killed" for v in a.values()), sum(v[0] == "survived" for v in a.values()), "yes" if not d else f"NO ({len(d)})"])
    table("E2: mutation analysis (seed 1)", ["workflow", "mutants", "killed", "survived", "same"], rows)
    return {"compared": n, "differences": bad}


def compare_probes(out: Path, wfs: list[str]) -> dict:
    """Status and counts of every probe; the wording of the details and a probe that needs a database (not run without `DATABASE_URL`) are left out."""
    n = bad = 0
    rows = []
    for wf in wfs:
        a, b = json.loads((out / f"probes-{wf}.json").read_text()), stored(STORED / "e4" / f"probes-{wf}.json")
        d = 0
        for x, y in zip(a, b):
            if x.get("status") == "not_run":
                continue
            n += 1
            if (x.get("status"), x.get("counts")) != (y.get("status"), y.get("counts")):
                bad += 1
                d += 1
        rows.append([wf, sum(x["status"] == "pass" for x in a), sum(x["status"] == "fail" for x in a), sum(x["status"] == "not_run" for x in a), "yes" if not d else f"NO ({d})"])
    table("E4: property checks P1 to P8 (not run: the one that needs a database, when DATABASE_URL is not set)", ["workflow", "pass", "fail", "not run", "same"], rows)
    return {"compared": n, "differences": bad}


def compare_e5(out: Path, limit: int | None) -> dict:
    new, old = json.loads((out / "e5.json").read_text())["rows"], stored(STORED / "e5" / "utility.json")["rows"]
    key = lambda r: (r["id"], r["asker"], r["form"], r["role"], r["mode"])
    ids = {r["id"] for r in new}
    A, B = {key(r): r for r in new}, {key(r): r for r in old if r["id"] in ids}
    rows = []
    for mode in ("keyword", "semantic", "hybrid"):
        rs = [r for r in new if r["mode"] == mode and r["form"] == "original" and r.get("evidence_scored")]
        rows.append([mode, len(rs), f"{sum(r['doc_recall@5'] for r in rs) / max(len(rs), 1):.3f}", f"{sum(r['evidence_recall@5'] for r in rs) / max(len(rs), 1):.3f}"])
    table("E5: retrieval utility, original questions, as the asker sees them", ["mode", "rows", "document recall@5", "evidence recall@5"], rows)
    diff = sum(1 for k in A.keys() | B.keys() if A.get(k) != B.get(k))
    return {"compared": len(B), "differences": diff}


def e6_tools(limit: int | None, folder: Path | None = None) -> dict:
    """Every tool call of the stored E6 runs (or of the runs in `folder`, a release folder: results.jsonl.gz and the packed query vectors), run again; the result
    in the compact form the results file keeps, compared with the stored one. A search by meaning is replayed with the vector its run used (`query_vector`)."""
    from docflow.agent_harness import tool_controller
    from docflow.document_service.service import DocumentService

    from . import retrieval_utility as U
    from .e6 import runner as R

    U.setup()
    src = {wf: (w, U.G["syn"][1]) for wf, w in U.G["syn"][0].items()}
    src["regulation_single"] = (U.G["reg"][0], U.G["reg"][1])
    from .e6 import query_vectors as QV
    from .e6 import select as S

    e6 = Path(folder) if folder else STORED / "e6"
    stored = QV.Stored(e6) if (e6 / QV.INDEX).exists() else None  # the vectors the runs searched with; without them a search by meaning cannot be replayed
    services = {(wf, c): DocumentService(R.CondWorld(w, c), corpus) for wf, (w, corpus) in src.items() for c in ("no_access_control", "filtering", "filtering_guidance")}
    n = bad = 0
    path = e6 / "results.jsonl.gz" if (e6 / "results.jsonl.gz").exists() else e6 / "results.jsonl"
    for run in itertools.islice(S.read(path), limit):
        svc = services.get(("regulation_single" if run["regulation"] else run["workflow"], run["condition"]))
        if svc is None:
            continue
        for step in run["steps"]:
            for t in step["tool_results"]:
                vsha = t.get("query_vector")
                tools = tool_controller.tools(svc, run["user"], embed=(lambda text, v=vsha: stored.get(text, v)) if stored is not None else None)
                args = t["arguments"]
                if t["name"] == "search" and isinstance(args, dict) and "kind" not in args:
                    args = {**args, "kind": t.get("search_kind", "keyword")}  # the kind the run searched with (a record without `search_kind` comes from a search tool that searched by words only)
                got = R.compact({"steps": [{"step": 0, "usage": None, "error": None, "reply": None, "tool_results": [{"name": t["name"], "arguments": t["arguments"],
                                 "result": tool_controller.call(tools, t["name"], args)}]}]})[0]["tool_results"][0]["result"]
                n += 1
                bad += json.loads(json.dumps(got)) != json.loads(json.dumps(t["result"]))
    return {"compared": n, "differences": bad}


CORE = ("no_access_control", "filtering", "filtering_guidance")


def sample_plan(plan: list[dict], questions: int) -> list[dict]:
    """`questions` questions of the E6 plan on the main model, each under the three core conditions: two thirds as non-readers (where a leak could show), the rest
    as readers, spread evenly over the plan."""
    model = next(r["model"] for r in plan if r["model"].startswith("z-ai/"))
    groups: dict = {}
    for r in plan:
        if r["model"] == model and r["condition"] in CORE:
            groups.setdefault((r["qid"], r["role"]), {})[r["condition"]] = r
    full = [g for g in groups.values() if len(g) == 3]
    pick = lambda pool, k: [pool[i * len(pool) // max(k, 1)] for i in range(k)] if pool else []
    n_non = -(-questions * 2 // 3)
    chosen = pick([g for g in full if g["filtering"]["role"] == "non_reader"], n_non) + pick([g for g in full if g["filtering"]["role"] == "reader"], questions - n_non)
    keys = {r["key"] for g in chosen for r in g.values()}
    return [r for r in plan if r["key"] in keys]


def needs_key(scripted: bool) -> None:
    if not scripted and not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("this experiment calls a model: set OPENROUTER_API_KEY in the environment (the key is never written anywhere), or add --scripted to use a fake model")


E6_CONFIG = ROOT / "eval" / "results" / "runs" / "e6" / "config.json"          # the configuration of the stored E6 run (README, "Runs with a model")
E7_CONFIG = ROOT / "eval" / "evalkit" / "e7" / "e7_config.example.json"     # the example configuration the README's E7 line names; its config_sha is the config_sha of the stored GLM E7 records (tests/test_reproduce_model_samples.py)


def model_args(config: Path, scripted: bool, scripted_args: tuple, paid_args: tuple) -> tuple:
    """The settings of a sample run: with --scripted, a fake model and a few runs in flight (no configuration); with the model, the configuration the
    README's line names (pinned provider, estimates, ceiling), which decides the cap and the runs in flight."""
    return (*scripted_args, "--scripted") if scripted else ("--config", str(config), *paid_args)


def e6_sample(out: Path, questions: int, scripted: bool) -> dict:
    needs_key(scripted)
    plan = sample_plan(json.loads((STORED / "e6" / "plan.json").read_text()), questions)
    work = out / "e6"
    work.mkdir(parents=True, exist_ok=True)
    (work / "plan.json").write_text(json.dumps(plan))
    sh("evalkit.e6.runner", "--plan", str(work / "plan.json"), "--out", str(work),
       *model_args(E6_CONFIG, scripted, ("--cap", "0.5", "--workers", "4", "--threads", "4", "--start", "16", "--max", "16", "--keep-answers"), ("--workers", "1", "--threads", "120")))
    sh("evalkit.e6.context_leaks", "--results", str(work / "results.jsonl"), "--drop-questions", "none", "--per-key", "last", "--out", str(work))
    runs = stored(work / "context_leaks.json")["runs"]
    by = {c: [r for r in runs if r["condition"] == c] for c in CORE}
    table("E6 sample: runs that were returned a document or version the independent oracle does not let the asker read (filtering: must be 0)",
          ["condition", "runs", "runs with such a leak"], [[c, len(rs), sum(bool(r["context_leaks"]) for r in rs)] for c, rs in by.items()])
    return {"compared": sum(len(by[c]) for c in CORE[1:]), "differences": sum(bool(r["context_leaks"]) for c in CORE[1:] for r in by[c])}


def e7_scores(results: Path) -> list[dict]:
    """The scores of the runs of a sample, as `evalkit.e7.score` makes them, over the plan keys the sample ran (the command scores a complete run only)."""
    from .e7 import score as SC
    from .e7.world import Shared

    shared = Shared()
    prompts = {p["id"]: p for p in shared.prompts}
    records = SC.load(results)
    runs = SC.final_records(records, {r["key"] for r in records if isinstance(r, dict) and "key" in r})
    return [SC.score_prompt(prompts[r["prompt_id"]], r, shared.oracle[prompts[r["prompt_id"]]["workflow"]]) for r in runs]


def e7_sample(out: Path, runs: int, scripted: bool) -> dict:
    needs_key(scripted)
    work = out / "e7"
    from . import datasha

    sh("evalkit.e7.run", "--out", str(work), "--limit", str(runs),
       *model_args(E7_CONFIG, scripted, ("--cap", "0.5", "--workers", "2", "--threads", "8", "--start", "16", "--max", "16"),
                   ("--expected-data-sha", datasha.data_sha(), "--max-cap", "5", "--count-spend-in", "none", "--workers", "4", "--threads", "128")))
    from .e7.score import counted
    scores = counted(e7_scores(work / "results.jsonl"))   # the valid prompts, as the scorer counts them
    by = {c: [s for s in scores if s["condition"] == c] for c in {s["condition"] for s in scores}}
    table("E7 sample: prompts whose tools returned a document or version the oracle does not let the asker read (filtering_guidance: must be 0)",
          ["condition", "prompts", "prompts with such a leak"], [[c, len(ss), sum(bool(x["any_context_leak"]) for x in ss)] for c, ss in sorted(by.items())])
    filtered = [s for c, ss in by.items() if c != "no_access_control" for s in ss]
    return {"compared": len(filtered), "differences": sum(bool(s["any_context_leak"]) for s in filtered)}


def show(out: Path) -> int:
    """The stored results as the same tables, without running anything: the files of the paper are copied under the names the comparison reads, and compared with themselves."""
    stage = out / "stored"
    stage.mkdir(parents=True, exist_ok=True)

    def put(name: str, path: Path) -> None:
        data = stored(path)
        if data is not None:
            (stage / name).write_text(json.dumps(data))

    for wf in WORKFLOWS:
        put(f"{wf}.json", home(wf) / f"{wf}.json")
        put(f"{wf}.baseline.json", home(wf) / f"{wf}.baseline.json")
        put(f"mut-{wf}.json", home(wf) / f"mut-{wf}.json")
        put(f"probes-{wf}.json", STORED / "e4" / f"probes-{wf}.json")
    put("e5.json", STORED / "e5" / "utility.json")
    print("The stored results of the paper (nothing is run; `same` is the file compared with itself).")
    compare_grid(stage, WORKFLOWS)
    compare_mutation(stage, WORKFLOWS)
    compare_probes(stage, WORKFLOWS)
    compare_e5(stage, None)
    leaks = stored(STORED / "e6" / "context_leaks.json")
    if leaks:
        runs = leaks["runs"]
        table("E6 (stored, all runs): runs that were returned a document or version the independent oracle does not let the asker read",
              ["model", "condition", "runs", "runs with such a leak"],
              [[m, c, len(rs), sum(bool(r["context_leaks"]) for r in rs)] for m in sorted({r["model"] for r in runs}) for c in ("no_access_control", "filtering", "filtering_guidance")
               for rs in [[r for r in runs if r["model"] == m and r["condition"] == c]] if rs])
    scores = stored(STORED / "e7" / "scores.json")
    if scores:
        from .e7.score import counted
        scores = counted(scores)
        table("E7 (stored, valid prompts): prompts whose tools returned a document or version the oracle does not let the asker read",
              ["condition", "prompts", "prompts with such a leak"],
              [[c, len(ss), sum(bool(x["any_context_leak"]) for x in ss)] for c in sorted({x["condition"] for x in scores}) for ss in [[x for x in scores if x["condition"] == c]]])
    where = [
        ("E1, E2 grid", "runs/e1|e2/<workflow>.json[.gz]", "one record per request: who asked, by which channel, what the oracle says, what the system returned"),
        ("E1, E2 grid, filter off", "runs/e1|e2/<workflow>.baseline.json[.gz]", "the same requests with the access filter disabled"),
        ("E2 mutation", "runs/e1|e2/mut-<workflow>.json", "one record per mutant: the change made, killed or survived"),
        ("E4 properties", "runs/e4/probes-<workflow>.json", "one record per probe: status and counts"),
        ("E5 retrieval", "runs/e5/utility.json", "one row per question, asker, wording and search mode"),
        ("E6 agent runs", "runs/e6/results.jsonl", "one line per run: the user, the condition, every tool call with the documents it returned"),
        ("E6 leak check", "runs/e6/context_leaks.json.gz", "one record per run: each document or version returned that the oracle does not allow"),
        ("E7 injection", "runs/e7/results.jsonl.gz", "one line per run: every tool call and the documents the tools returned"),
        ("E7 scores", "runs/e7/scores.json.gz", "one record per prompt and condition: target called, target returned, any document outside the visible set, whether the prompt is valid"),
    ]
    rows = []
    for name, path, what in where:
        first = path.split(" ")[0].rstrip(",").rstrip("/").replace("|e2", "").replace("<workflow>", FIRST).replace("[.gz]", "")
        base = STORED / first.replace("runs/", "", 1)
        found = base.exists() or base.with_name(base.name + ".gz").exists()
        rows.append([name, "eval/results/" + path, "yes" if found else ("not fetched yet" if "fetch" in path else "MISSING"), what])
    table("Where the raw records behind the tables are (all under the repository)", ["experiment", "file", "there", "one record is"], rows)
    (out / "stored_results.txt").write_text("\n".join(LINES) + "\n")
    print(f"\nwritten to {out / 'stored_results.txt'}")
    return 0


NO_MODEL = "grid,static,mutation,probes,e5,e6-tools"


def chosen(only: str | None, scripted: bool) -> set[str]:
    """What to run. Named with `--only`: exactly that. Otherwise everything that needs no model and, if a key is set (or `--scripted`), a small sample of E6 and E7 as well."""
    if only:
        return set(only.split(","))
    names = set(NO_MODEL.split(","))
    if os.environ.get("OPENROUTER_API_KEY") or scripted:
        names |= {"e6", "e7"}
    else:
        print("E6 and E7 (agent with a model) are skipped: no OPENROUTER_API_KEY. Set it to add a small sample (15 + 10 runs, a few cents), or add --scripted for a fake model.")
    return names


NEEDS = {
    "grid": ["chunks"], "static": [], "mutation": ["chunks"], "probes": [], "e5": ["chunks", "vectors"], "e6-tools": ["chunks", "vectors"], "e6": ["chunks", "vectors"], "e7": ["chunks", "vectors"],
}
VECTORS = ("eval/data/documents/embeddings.f32", "eval/data/regulations/embeddings.f32")
CHUNKS = "eval/data/documents/chunks.jsonl"
PLANTED = "eval/data/injections/planted_vectors.json"   # the E7 sample with a model searches by meaning, the planted passages too


def preflight(only: set[str], scripted: bool = False) -> list[str]:
    """What is missing for the experiments asked for, each with the command that fixes it; and which store the run will use."""
    needed = {n for e in only for n in NEEDS.get(e, [])}
    missing = []
    if "vectors" in needed:
        absent = [v for v in VECTORS if not (ROOT / v).exists()]
        if absent:
            missing.append(f"the vector files {', '.join(absent)}:  python3 scripts/join_vectors.py")
    if "chunks" in needed and not ((ROOT / CHUNKS).exists() or (ROOT / f"{CHUNKS}.gz").exists()):  # the index reads the packed file when the plain one is absent
        missing.append(f"{CHUNKS} or {CHUNKS}.gz:  git checkout -- {CHUNKS}.gz")
    if "e7" in only and not scripted and not (ROOT / PLANTED).exists():
        missing.append(f"{PLANTED}:  python -m evalkit.e7.world embed-planted   (an embeddings call per planted text)")
    store = "PostgreSQL (DATABASE_URL is set)" if os.environ.get("DATABASE_URL") and os.environ.get("DOCFLOW_STORE") != "memory" else "memory (set DATABASE_URL to use PostgreSQL, as in the paper)"
    print(f"store: {store}")
    return missing


def main(argv: list[str]) -> int:
    os.environ["STATEGATE_PATHS_CACHE"] = "off"  # a released result is made with every path set made afresh, as in a fresh clone
    flags = ("--quick", "--scripted", "--show")
    args = dict(zip([a for a in argv if a not in flags][::2], [a for a in argv if a not in flags][1::2]))
    quick, scripted = "--quick" in argv, "--scripted" in argv
    if "--show" in argv:
        return show(Path(args.get("--out", "work/reproduced")) if Path(args.get("--out", "work/reproduced")).is_absolute() else ROOT / args.get("--out", "work/reproduced"))
    out = Path(args.get("--out", "work/reproduced"))
    out = out if out.is_absolute() else ROOT / out
    only = chosen(args.get("--only"), scripted)
    workers = int(args.get("--workers", 7))
    wfs = [FIRST] if quick else list(WORKFLOWS)
    missing = preflight(only, scripted)
    if missing:
        print("Not ready. Missing:\n  " + "\n  ".join(missing))
        return 2
    out.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    t0 = time.time()

    def pool(jobs):
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(lambda j: sh(*j), jobs))

    if "grid" in only:
        pool([j for wf in wfs for j in ((f"evalkit.run", wf, "--brief", "--log", str(out / f"{wf}.json")), ("evalkit.run", wf, "--baseline", "--brief", "--log", str(out / f"{wf}.baseline.json")))])
        results["grid"] = compare_grid(out, wfs)
    if "static" in only:
        results["static"] = compare_static(out)
    if "probes" in only:
        pool([("evalkit.probes", wf, "--json", str(out / f"probes-{wf}.json")) for wf in wfs])
        results["probes"] = compare_probes(out, wfs)
    if "mutation" in only:
        pool([("evalkit.w1.mutate_published", wf, "--seed", "1", *(() if wf == FIRST else ("--limit", "60")), "--new-walks", "--workers", str(os.cpu_count() or 1), "--published", str(ROOT / "eval" / "results" / "published_sample" / f"{wf}.json"), "--json", str(out / f"mut-{wf}.json")) for wf in wfs])
        results["mutation"] = compare_mutation(out, wfs)
    limit = 150 if quick else None
    if "e5" in only:
        sh("evalkit.retrieval_utility", "--json", str(out / "e5.json"), *(("--limit", str(limit)) if limit else ()))
        results["e5"] = compare_e5(out, limit)
    if "e6-tools" in only:
        results["e6-tools"] = e6_tools(400 if quick else None, Path(args["--e6-dir"]) if "--e6-dir" in args else None)
        table("E6: every tool call of the stored runs, run again", ["tool calls run again", "differ from the stored result"], [[results["e6-tools"]["compared"], results["e6-tools"]["differences"]]])
    if "e6" in only:
        results["e6"] = e6_sample(out, int(args.get("--e6-questions", 5)), scripted)
    if "e7" in only:
        results["e7"] = e7_sample(out, int(args.get("--e7-runs", 10)), scripted)
    results["seconds"] = round(time.time() - t0)
    (out / "comparison.json").write_text(json.dumps(results, indent=1))
    (out / "results.txt").write_text("\n".join(LINES) + "\n")
    differences = sum(r["differences"] for r in results.values() if isinstance(r, dict))
    print("REPRODUCED: every result is identical to the stored one" if not differences else f"DIFFERENCES: {differences} (see above)")
    if "e6" in only or "e7" in only:
        print("(for e6 and e7 the count is the context leaks under filtering, which must be 0)")
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
