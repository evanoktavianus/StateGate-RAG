"""E6, the arm without the state: `filtering_nostate` is `filtering` with the document's state hidden too (state null, guidance null); the documents, versions and system prompt are the same.

    python -m evalkit.e6.nostate --plan PLAN.json --answers answers.jsonl.gz --out RUN_FOLDER/nostate_results.jsonl (or RUN_FOLDER) [--workers 300] [--cap 5] [--limit N] [--only-keys FILE] [--provider NAME] [--answer-now] [--config FILE]

It re-asks, under `filtering_nostate`, the questions of the pairs that `evalkit.e6.guidance select` chose (same question, reader and model as the `filtering` and `filtering_guidance` runs), all at the
same time in one process (the model service does not limit concurrency), and writes one record per run with the agent's answer, so the result file goes to `guidance judge` like the others. The tool
descriptions are plain (no mention of a state). A restart skips the runs whose last record is finished and valid. `cap_usd` (with `--cap` and no configuration file, the cap) is the cost target: when the total spend of the folder reaches it, or the spend projected from the runs still to do at the mean cost so far would, the arm prints a warning (once), writes `TARGET_PASSED.json` and goes on; only a spend that cannot be counted stops it (cause `cost_missing`); `cap_slices.nostate` is an estimate: when the arm's spend passes it a warning is printed (once) and the arm goes on.

`--plan` is the plan the runner was given (required). For a plan whose entries carry a stage it is the stage's plan, `--answers` are the answers `guidance select` made from the results file (every stage's pairs may be in it), and the folder's `RUN_ID.json` must name the same stage (exit 2 otherwise);
answers of questions that are not in a stage plan are left out, the pairs of its questions are checked as below. Every stage writes into the same `nostate_results.jsonl`; finished records of earlier stages are not run again and their spend counts. A record carries the `stage` of its plan entry.
`--count-spend-in DIR[,DIR...]` counts the spend of those other run folders (the pilot's) too, as in `evalkit.e6.runner`.
 The runs are the plan's `filtering` entries of the pairs in the answers (matched by `guidance.pair_of`, the repeat included); the tool refuses to start (exit status 2, a message) when that gives no run or fewer runs than the pairs asked for.
`--out` must be `nostate_results.jsonl` in the runner's output folder (or that folder itself), the one that holds the runner's `RUN_ID.json`; the tool refuses to start (exit status 2) otherwise. Its `NOSTATE_DONE.json` carries the `run_id` of that file. The calls go to the runner's output folder: the calls go to `calls/nostate-<pid>.jsonl` there, beside the runner's own `calls/calls-<pid>.jsonl`, so that one `--calls <folder>/calls` covers every run. When it starts, before any other work, the tool deletes
`NOSTATE_DONE.json` beside `--out`; when it ends it writes that file with the runs planned, the runs finished (valid, finished records of those runs, earlier ones included; a record that ended without an answer, `model_error`, `empty_reply` or `step_limit_then_empty` (`runcheck.RUN_AGAIN`), is not finished), whether it stopped early, how many runs are unfinished and which pairs (`unfinished`, `unfinished_pairs`), and the `cap_usd` and `concurrency` used (`cap_usd_seen`, `concurrency_seen`: every distinct value in the records). A run that ended without an answer (`runcheck.RUN_AGAIN`) is run again once after the first pass; a pair still without a finished run ends the tool with exit status 1. `--config FILE` is the same configuration file as the runner's (see `evalkit.e6.runner`) and replaces `--cap`, `--provider` and `--answer-now`.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from docflow.document_service.service import DocumentService

from .. import pgstore
from . import client as C
from . import guidance as G
from . import query_vectors as QV
from . import runcheck
from . import runner as R
from . import spend

CONDITION = "filtering_nostate"
ROOT = Path(__file__).resolve().parents[3]
MARKER = "NOSTATE_DONE.json"
RESULTS_NAME = "nostate_results.jsonl"


def runs_of(answers: list[dict], plan: list[dict]) -> list[dict]:
    """The `filtering` plan entries of the sampled pairs, as runs under `filtering_nostate`."""
    wanted = {a["pair"] for a in answers}
    out = []
    for r in plan:
        if r["condition"] == "filtering" and G.pair_of(r) in wanted:
            out.append({**r, "condition": CONDITION, "key": r["key"].replace("|filtering|", f"|{CONDITION}|")})
    return out


def refusal(runs: list[dict], answers: list[dict]) -> str | None:
    """Why the arm must not start: no run, or fewer runs than the pairs asked for (a pair whose `filtering` run is not in the plan would be left without a no-state run)."""
    pairs = {a["pair"] for a in answers}
    if not runs:
        return f"refused: the plan gives 0 no-state runs for {len(pairs)} pair(s); a plan without the repeat field matches no pair"
    have = {G.pair_of(r) for r in runs}
    if len(have) < len(pairs):
        left = sorted(pairs - have)
        return f"refused: the plan gives runs for {len(have)} of the {len(pairs)} pair(s) asked for; no filtering run for {left[:5]}"
    return None


def main(argv: list[str]) -> int:
    clash = R.conflicts(argv)
    if clash:
        print(clash)
        return 2
    if "--plan" not in argv:
        print("refused: --plan PATH (the plan the runner was given) is required")
        return 2
    kv = dict(zip([a for a in argv if a != "--answer-now"][::2], [a for a in argv if a != "--answer-now"][1::2]))
    out_path, workers, cap = Path(kv["--out"]), int(kv.get("--workers", 300)), float(kv.get("--cap", 5))
    if out_path.is_dir():
        out_path = out_path / RESULTS_NAME
    if out_path.name != RESULTS_NAME:
        print(f"refused: --out must be {RESULTS_NAME} in the runner's output folder (the folder of results.jsonl), not {out_path}: its spend would escape the shared total")
        return 2
    run = R.read_run_id(out_path.parent)
    if run is None:
        print(f"refused: {out_path.parent / R.RUN_ID} is missing or not a run id: --out must be in the runner's output folder, and the runner must have started")
        return 2
    print(f"run id: {run['run_id']}", flush=True)   # the run this arm belongs to, the runner's
    try:
        spend.count_spend_in([d for d in kv.get("--count-spend-in", "").split(",") if d])
    except spend.SpendError as e:
        print(f"refused: {e}")
        return 2
    cfg = {"scripted": False, "provider": kv.get("--provider"), "cap": cap, "answer_now": "--answer-now" in argv, "keep_answers": True}
    if "--config" in kv:
        try:
            cfg = R.apply_config(cfg, kv["--config"])
        except ValueError as e:
            print(f"refused: {e}")
            return 2
        if QV.config_error(cfg.get("config")):
            print(QV.config_error(cfg.get("config")))
            return 2
        cap = cfg["cap"]
    marker = out_path.parent / MARKER
    marker.unlink(missing_ok=True)
    answers = G.load(Path(kv["--answers"]))
    plan = json.loads(Path(kv["--plan"]).read_text(encoding="utf-8"))
    try:
        stage = R.plan_stage(plan)
    except ValueError as e:
        print(f"refused: {e}")
        return 2
    if stage is not None:
        if run.get("stage") != stage:
            print(f"refused: the plan is stage {stage} and {out_path.parent / R.RUN_ID} names stage {run.get('stage')}: run the stage's runner first, in this folder")
            return 2
        mine = {r["qid"] for r in plan}
        answers = [a for a in answers if a["pair"].split("|")[0] in mine]      # the answers of the other stages' questions
    runs = runs_of(answers, plan)
    why = refusal(runs, answers)
    if why:
        print(why, flush=True)
        return 2
    if "--only-keys" in kv:   # a JSON list of run keys: only those runs
        wanted = set(json.loads(Path(kv["--only-keys"]).read_text()))
        runs = [r for r in runs if r["key"] in wanted]
    if int(kv.get("--limit", 0)):
        runs = runs[: int(kv["--limit"])]
    done, notes = runcheck.finished_keys(out_path, cfg.get("config_sha", ""), answers_kept=True)
    for n in notes[:10]:
        print("  " + n, flush=True)
    todo = [r for r in runs if r["key"] not in done]
    print(f"{len(runs)} runs planned, {len(done)} done, {len(todo)} to do, {workers} at once", flush=True)
    limits = {"cap_usd": cap, "concurrency": {**R.limits_of({**cfg, "cap": cap})["concurrency"], "workers": workers}}

    from .. import retrieval_utility as U
    U.setup()
    source = {wf: (w, U.G["syn"][1]) for wf, w in U.G["syn"][0].items()}
    source["regulation_single"] = (U.G["reg"][0], U.G["reg"][1])
    embed = QV.for_run(cfg, out_path.parent, "nostate")  # the query embedder of the agent's search by meaning (evalkit.e6.query_vectors)
    services = {(wf, CONDITION): DocumentService(R.CondWorld(world, CONDITION), pgstore.wrap(world, corpus, wf), embed=embed) for wf, (world, corpus) in source.items()}
    calllog = C.CallLog(out_path.parent / "calls" / f"nostate-{os.getpid()}.jsonl")
    clients = R.build_clients(cfg, sorted({r["model"] for r in todo}), calllog, pool=workers)
    R.KEEP_ANSWERS = True
    R.ANSWER_NOW = cfg["answer_now"]  # the same "answer now" step as the other conditions
    R.STEP_LIMIT = int(cfg.get("step_limit", R.STEP_LIMIT))
    R.CONFIG_SHA = cfg.get("config_sha", "")
    out_dir = out_path.parent

    def finish(planned: list[dict], stopped: bool) -> int:
        """Writes the marker from the file on disk: only finished valid runs count as finished; the pairs without one are listed. Exit status 1 for a stop or an unfinished pair."""
        keys, _ = runcheck.finished_keys(out_path, cfg.get("config_sha", ""), answers_kept=True)
        left = [r for r in planned if r["key"] not in keys]
        records, _ = runcheck.read_results(out_path)
        marker.write_text(json.dumps({"run_id": run["run_id"], **({"stage": stage} if stage is not None else {}), "planned": len(planned), "finished": len(planned) - len(left), "stopped": stopped, "unfinished": len(left), "unfinished_pairs": sorted({G.pair_of(r) for r in left}),
                                      **limits, **runcheck.limits_seen(records)}, indent=1), encoding="utf-8")
        if left:
            print(f"{len(left)} run(s) unfinished: {sorted({G.pair_of(r) for r in left})[:10]}", flush=True)
        return 1 if stopped or left else 0

    estimate = (cfg.get("cap_slices") or {}).get("nostate")   # the arm's estimate of its spend; None without a configuration file
    warned = []

    def spend_total() -> float:
        return spend.total_spent(out_dir, nostate_name=out_path.name)

    paid, finished, counted = [0.0], [0], [0]

    def cap_stop() -> dict | None:
        """The stop for a spend that cannot be counted, else None; a spend (or a projected spend) at the target only warns and is written to `TARGET_PASSED.json`."""
        extra = (len(todo) - finished[0]) * paid[0] / counted[0] if counted[0] else 0.0
        return spend.check_cap(out_dir, cap, nostate_name=out_path.name, extra_usd=max(0.0, extra), who="nostate")

    def warn_estimate() -> None:
        try:
            over = estimate is not None and not warned and spend.breakdown(out_dir, nostate_name=out_path.name)["nostate"] > estimate
        except spend.SpendError:      # the stop rules report a spend that cannot be counted
            return
        if over:
            warned.append(1)
            print(f"WARNING: the no-state arm has spent more than its estimate of {estimate:g} USD (an estimate, not a limit: it goes on; the cost target is {cap})", flush=True)

    try:
        spend_total()
    except spend.SpendError as e:
        print(f"refused: the spend cannot be counted: {e}", flush=True)
        return 2
    stopped = cap_stop()
    if stopped:
        print("STOP", stopped["cause"], stopped["detail"], flush=True)
        return finish(runs, True)
    stops = R.stops_for(cfg, spend_total, cap)
    lock, stop = threading.Lock(), threading.Event()

    def reserve(run: dict) -> bool:
        """True while the arm has not stopped, decided under the lock that also guards a finished record and the stop flag; stops the arm when the spend cannot be counted (the cost target only warns)."""
        with lock:
            if stop.is_set():
                return False
            hit = cap_stop()
            if hit:
                print("STOP", hit["cause"], hit["detail"], flush=True)
                stop.set()
                return False
            return True

    def one(run: dict) -> None:
        if not reserve(run):
            return
        C.CTX.plain = True  # thread-local: the tool descriptions do not speak of a state
        try:
            rec = R.execute(run, clients, services)
            rec.update(cap_usd=limits["cap_usd"], concurrency=limits["concurrency"], **({"stage": run["stage"]} if run.get("stage") is not None else {}))
        except BaseException as e:  # a failed run is reported and left for a restart
            print("FAILED", run["key"], repr(e)[:200], flush=True)
            return
        rec.pop("events", None), rec.pop("finished", None)
        with lock:
            with open(out_path, "a", encoding="utf-8") as f:
                runcheck.append_record(f, rec)
            finished[0] += 1
            hit = stops.add(rec) or cap_stop()          # a record without a usable cost is a `cost_missing` stop and adds nothing to the mean
            if spend.usable_cost(rec.get("cost")):
                paid[0] += rec["cost"]
                counted[0] += 1
            for w in stops.take_warnings():
                print(w, flush=True)
            warn_estimate()
            if hit:
                print("STOP", hit["cause"], hit["detail"], flush=True)
                stop.set()
            if finished[0] % 25 == 0:
                print(f"finished {finished[0]}/{len(todo)} spent USD {stops.spent:.3f}", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))
    if not stop.is_set():  # second pass: the pairs left without a finished record (a run that ended without an answer, runcheck.RUN_AGAIN, or failed)
        again = [r for r in todo if r["key"] not in runcheck.finished_keys(out_path, cfg.get("config_sha", ""), answers_kept=True)[0]]
        if again:
            print(f"second pass: {len(again)} run(s) have no finished record", flush=True)
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(one, again))
    print(f"done: {finished[0]} runs, USD {stops.spent:.3f}" + (" (stopped)" if stop.is_set() else ""))
    return finish(runs, stop.is_set())


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
