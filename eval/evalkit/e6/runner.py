"""The E6 runner: executes the runs of a plan with many agents at a time, writing each result to disk as it finishes.

    python -m evalkit.e6.runner --plan runs/e6/plan.json --out runs/e6 [--sample] [--scripted] [--workers 24] [--threads 24] [--cap 10] [--start 300] [--max 500] [--provider NAME]

Processes: the parent loads the worlds and corpora once (`retrieval_utility.setup`), then forks the workers, which share those pages; the parent keeps the plan, hands
out runs and collects results. A run is executed in a worker thread: the agent loop of the engine (read only), over the tools of the engine's tool controller, bound to the
asker, over a service whose world is wrapped for the condition. The engine is not changed.

Concurrency: starts at `--start` runs at a time; every `--ramp-seconds` (60; `concurrency.seconds` of the configuration) it goes up by `ramp_step` (100; `concurrency.step`) up to `--max` while, over the last
minute, fewer than 2% of the attempts were refused (429, 402) and the machine's CPU stayed under 85%, and goes down by `ramp_step` (to 100 at the lowest) when either fails.

Refusals and errors of the service are retried with a wait (8 attempts without a configuration file; with one, `attempts` (at most 3) and `refusal_attempts` (6)); `--hold` keeps the concurrency at `--start`.
Money: `cap_usd` of the configuration is the cost TARGET of the run, not a limit: when the total spend of the folder (the runner, the no-state arm and the judges, `evalkit.e6.spend.total_spent`) has reached it, or the spend projected from the runs still to do at the mean cost so far would,
the runner prints a warning (once), writes `TARGET_PASSED.json` into the folder (`evalkit.e6.spend.note_target_passed`) and goes on; nothing stops on cost. `cap_slices` are estimates of what each source will spend, not limits: when the runner's spend passes its estimate it prints a warning (once) and goes on.
Stops at once (no new run is started; runs in flight are given 60 s to end and are kept if they do; a worker that does not return is ended after that and its run is left for a restart) and, once the last pass is over, writes `STOP.json` with one of the causes in `STOP_CAUSES` when:
  more than 10% of the runs finished in 5 minutes (50 at least) failed after the retries (`run_failures`);
  a harness error occurs (`harness_error`), or a worker dies (`worker_died`), or free memory (`memory`) or free disk (`disk`) is under 2 GiB (`MIN_FREE_GIB`);
  a run whose key is not in the plan is handed out or written, a key is handed out twice, has a second record or a record without a hand-out, or more runs are handed out than were left to do when the pass began (`plan`);
  no run has finished for `STALL_SECONDS` (600) while a run is in flight (`stalled`);
  the spend cannot be counted (`cost_missing`), an error rate over `error_rate` (`error_rate`), a provider other than the pin (`provider`), a run without a usable cost (`cost_missing`) (`runcheck.Stops`).
A mean cost over `cost_factor` times the estimate of the model over `window` runs is a WARNING printed once per model; the runner goes on.
What the tools returned to each run is checked against the oracle afterwards, by `evalkit.e6.context_leaks`.
A restart skips the runs whose last record in `results.jsonl` is finished and valid (`runcheck.finished_keys`); the others are run again and the restart says why.

Stages: a plan may carry a `stage` on every entry (one value per plan: the runner refuses a plan that mixes stages, exit 2). Every stage is run into the SAME `--out` folder with its own plan: a record carries the `stage` of its plan entry,
the finished valid records of earlier stages are never run again (the keys differ), the spend of all earlier stages counts against the slices and the cap (they are read from the files of the folder), and `RUN_ID.json` of each start names the stage.
`--count-spend-in DIR[,DIR...]` counts, for every source, the spend found in those other run folders too (the pilot's folder: its money belongs to the same cap; `evalkit.e6.spend.count_spend_in`); a folder that does not exist is refused (exit 2).

`DONE.json` (or `STOP.json`) is written only after the second pass; the markers of an earlier run in `--out` (DONE, STOP, NOSTATE_DONE, RUN_ID) are removed at the start, before the worlds are loaded, and `RUN_ID.json` ({run_id, plan_sha, started}) is written and its run id is printed as the first line of the output (`run id: <id>`); DONE.json and STOP.json carry the run id. Its totals are summed from the records.
`--config FILE` takes the settings of the run from a JSON file (`runcheck.load_config`; its sha256 is the `config_sha` of every record):
    {"cap_usd": 10, "cap_slices": {"runner": 6, "nostate": 1, "judges": {"muse": 2, "glm": 1}}, "step_limit": 8, "answer_now": false, "keep_answers": true, "attempts": 3, "max_tokens": 4000, "temperature": 0.0, "seed": 7,
     "window": 100, "error_rate": 0.02, "cost_factor": 1.5, "reasoning_effort": "medium",
     "models": {"<model>": {"provider": "<name>", "max_tokens": 8000, "temperature": 0.0, "seed": 7, "estimate_usd_per_run": 0.01}}}
`cap_slices` (USD estimates, every number above 0, one for each judge of the `judges` section; reported, not limits) is required with a configuration file (`spend.slices_of`).
`max_tokens`, `temperature` and `seed` of a model default to the top-level value; `attempts` (at most 3) caps the retries of a call. With `--config`, `--cap`, `--provider` and
`--answer-now` are refused (exit 2): the file says it. Every run ends as a record, `model_error` included; the stop rules of `runcheck.Stops` are applied to each record as it is written.
"""

from __future__ import annotations

import datetime
import hashlib
import importlib
import inspect
import json
import math
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
import traceback
from collections import Counter
from pathlib import Path

from docflow.document_service.service import DocumentService
from docflow.agent_harness import agent_loop, tool_controller
from docflow.model_client import Settings

from .. import pgstore
from . import client as C
from . import query_vectors as QV
from . import spend
from . import runcheck

STEP_LIMIT = agent_loop.DEFAULT_STEP_LIMIT
GLM_PROVIDERS = {"order": ["Open Inference", "Relace", "Wafer", "Sail Research", "Novita"], "allow_fallbacks": True}


def pinned(name: str) -> dict:
    """OpenRouter provider routing for one named provider and no fallback: every call of the run is served by that provider (`--provider NAME`, for the GLM model)."""
    return {"order": [name], "allow_fallbacks": False}


class CondWorld:
    """The world as one condition shows it. `no_access_control`: every person is served the newest version of everything; the other two: the world as it is.
    Guidance is left out of every tool result except under `filtering_guidance`. Everything else is the world's own."""

    def __init__(self, world, condition: str) -> None:
        self._w, self.condition = world, condition

    def __getattr__(self, name):
        return getattr(self._w, name)

    def readable_version(self, doc_id, user, *, for_search=False):
        if self.condition == "no_access_control":
            return self._w.documents[doc_id].timeline.version
        return self._w.readable_version(doc_id, user, for_search=for_search)

    def visible(self, user, *, for_search=True):
        if self.condition == "no_access_control":
            return {d: doc.timeline.version for d, doc in self._w.documents.items()}
        return self._w.visible(user, for_search=for_search)

    def guidance(self, doc_id, user=None):
        return self._w.guidance(doc_id, user) if self.condition == "filtering_guidance" else None

    def state_of(self, doc_id):
        return None if self.condition == "filtering_nostate" else self._w.state_of(doc_id)  # `filtering_nostate`: filtering as it is, with neither the state nor the guidance shown


def compact(log: dict) -> list[dict]:
    """The trace of a run for the results file: what was called, with what, and which documents came back (text cut to 160 characters)."""
    steps = []
    for s in log["steps"]:
        results = []
        for r in s["tool_results"]:
            res = r["result"]
            if "hits" in res:
                res = {"hits": [{"id": h["id"], "version": h["version"], "state": h["state"], "guidance": h["guidance"], "text": h["passage"]["text"][:160]} for h in res["hits"]]}
            elif "passages" in res:
                res = {k: res[k] for k in ("id", "version", "state", "guidance")} | {"text": " ".join(p["text"] for p in res["passages"])[:160]}
            elif "documents" in res:
                res = {"documents": [(d["id"], d["version"], d["state"]) for d in res["documents"][:5]], "n": len(res["documents"]), "truncated": res.get("truncated")}
            entry = {"name": r["name"], "arguments": r["arguments"], "result": res}
            if r["name"] == "search":
                entry["search_kind"] = tool_controller.search_kind(r["arguments"])  # the kind it named (None: no kind, a refused call)
            results.append(entry)
        steps.append({"step": s["step"], "usage": s.get("usage"), "error": s.get("error"), "tool_results": results,
                      "tool_calls": len((s["reply"] or {}).get("tool_calls") or [])} | ({"answer_now": True} if s.get("answer_now") else {}))
    return steps


DATA_SHA = ""  # the sha256 of the data the run was started on (`evalkit.datasha.data_sha`), when the run checks it (E7); "" otherwise
CONFIG_SHA = ""  # the sha256 of the configuration file the run was started with ("" without one)
POOL_MARGIN = 8  # connections a worker keeps beyond its share of the runs in flight
ATTEMPTS_CAP = 3  # attempts per call when a configuration file is used (a failure that is not a refusal)
REFUSAL_ATTEMPTS_CAP = 6  # attempts per call for a refusal (429, 402), which is not charged


def model_setting(config: dict | None, model: str, name: str, default=None):
    """A setting of one model from the configuration: the model's own value, else the top-level one, else `default`."""
    if not config:
        return default
    return config.get("models", {}).get(model, {}).get(name, config.get(name, default))


def apply_config(cfg: dict, path, estimates: bool = True) -> dict:
    """`cfg` with the settings of the configuration file at `path` (cap, the estimates `cap_slices`, step limit, answer-now, attempts, the config itself and its sha256). `estimates` False (E7, which has no no-state arm and no judges): the file
    needs no `cap_slices`, only a `cap_usd` above 0."""
    config, sha = runcheck.load_config(Path(path))
    if estimates:
        slices = spend.slices_of(config)       # ValueError when the configuration has no usable cap_slices
    elif not isinstance(config.get("cap_usd"), (int, float)) or isinstance(config.get("cap_usd"), bool) or not config["cap_usd"] > 0:
        raise ValueError("cap_usd is missing or not a number above 0")
    return {**cfg, "config": config, "config_sha": sha, "cap": float(config["cap_usd"]), **({"cap_slices": slices} if estimates else {}), "answer_now": bool(config.get("answer_now", False)), "keep_answers": config.get("keep_answers") is True,
            "step_limit": int(config.get("step_limit", STEP_LIMIT)), "attempts": min(int(config.get("attempts", ATTEMPTS_CAP)), ATTEMPTS_CAP), "refusal_attempts": int(config.get("refusal_attempts", REFUSAL_ATTEMPTS_CAP)),
            **{k: int(v) for k, v in {"start": config.get("concurrency", {}).get("start"), "ramp_step": config.get("concurrency", {}).get("step"), "max": config.get("concurrency", {}).get("max"),
                                       "ramp_seconds": config.get("concurrency", {}).get("seconds")}.items() if v is not None}}


def limits_of(cfg: dict) -> dict:
    """The operational limits in force: `cap_usd` and `concurrency` (start, step, max, seconds as the run uses them; plus `workers` when the run has a fixed number of workers)."""
    conc = {}
    if "start" in cfg:
        conc = {"start": cfg["start"], "step": cfg.get("ramp_step", 100), "max": cfg.get("max"), "seconds": cfg.get("ramp_seconds", 60)}
        conc = {k: v for k, v in conc.items() if v is not None}
    return {"cap_usd": cfg["cap"], "concurrency": conc}


def keep_answers_error(cfg: dict, argv: list[str]) -> str | None:
    """The one-line error when the run would not keep the answers: `keep_answers` must be true in the configuration; `--keep-answers` is accepted only as the same thing."""
    flag = "--keep-answers" in argv
    if "--config" in argv and flag and not cfg.get("keep_answers"):
        return "--keep-answers is given but the configuration does not set keep_answers to true; the two must agree"
    if not cfg.get("keep_answers"):
        return "the run does not keep the answers: set keep_answers to true in the configuration (or give --keep-answers without a configuration)"
    return None


def max_in_flight(cfg: dict) -> int:
    return max(int(cfg.get("start", 0)), int(cfg.get("max", 0)))


def pool_size(cfg: dict) -> int:
    """Connections of one worker's pool: its share of the runs in flight, rounded up, and a margin."""
    return math.ceil(max_in_flight(cfg) / max(1, int(cfg.get("workers", 1)))) + POOL_MARGIN


def pool_error(cfg: dict) -> str | None:
    """The one-line error when the workers' pools together hold fewer connections than the runs in flight."""
    pool = int(cfg.get("pool") or pool_size(cfg))
    if int(cfg.get("workers", 1)) * pool < max_in_flight(cfg):
        return f"{cfg.get('workers', 1)} workers x {pool} connections is under the {max_in_flight(cfg)} runs in flight"
    return None


def threads_error(cfg: dict) -> str | None:
    """The one-line error when the threads of all workers together are fewer than the runs the ramp may have in flight."""
    capacity = int(cfg["workers"]) * int(cfg["threads"])
    if capacity < max_in_flight(cfg):
        return f"{cfg['workers']} workers x {cfg['threads']} threads is {capacity}, under the {max_in_flight(cfg)} runs in flight"
    return None


def call_counts(events: list[dict]) -> dict:
    """The calls of one run in numbers: calls, attempts, refused attempts (429, 402), retries (attempts beyond the first of each call), calls that ended refused, other failed calls."""
    failed = [e for e in events if e["outcome"] == "failed"]
    refused = sum(1 for e in failed if e["refused"])
    return {"calls": len(events), "attempts": sum(e["attempts"] for e in events), "refused_attempts": sum(e["refused_attempts"] for e in events),
            "retries": sum(e["attempts"] - 1 for e in events), "refused_calls": refused, "other_failed_calls": len(failed) - refused}


def sum_counts(rows) -> dict:
    total: Counter = Counter()
    for r in rows:
        total.update(r)
    return dict(total)


class TappedClient:
    """A client that hands each call event, stamped with the time the call ended, to `on_call` as soon as the call returns or fails."""

    def __init__(self, inner, on_call) -> None:
        self.inner, self.on_call = inner, on_call

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def chat(self, *args, **kwargs):
        seen = len(C.events())
        try:
            return self.inner.chat(*args, **kwargs)
        finally:
            for e in C.events()[seen:]:
                e["t"] = time.time()
                self.on_call((e["t"], e["outcome"], e["attempts"], e["refused_attempts"], e["refused"]))


def conflicts(argv: list[str]) -> str | None:
    """The one-line error when `--config` is given together with a flag the file already decides."""
    if "--config" not in argv:
        return None
    clash = [a for a in ("--cap", "--provider", "--answer-now") if a in argv]
    return f"--config decides the cap, the provider and answer-now; remove {', '.join(clash)}" if clash else None


def build_clients(cfg: dict, models: list[str], calllog: C.CallLog, pool: int | None = None, on_call=None) -> dict:
    """One client per model. Without a configuration: `--provider` (or the GLM provider list) for z-ai models, `max_tokens` 8000 and no reasoning for qwen models.
    With one: the model's pinned provider, `max_tokens`, `temperature` and `seed` from the file."""
    config = cfg.get("config")
    pool = pool or int(cfg.get("pool") or pool_size(cfg))
    transports: dict = {}
    clients = {}
    for m in models:
        if cfg["scripted"]:
            tr = transports.setdefault("scripted", C.ScriptedTransport(cfg.get("latency", 0.0), cfg.get("fail_rate", 0.0)))
        else:
            if config:
                name = model_setting(config, m, "provider")
                provider = pinned(name) if name else None
                others = model_setting(config, m, "fallback_provider")
                others = [others] if isinstance(others, str) else list(others or [])
                fallback = [pinned(o) for o in others] if (name and others) else None
            elif m.startswith("z-ai/"):
                provider = pinned(cfg["provider"]) if cfg.get("provider") else GLM_PROVIDERS
            else:
                provider = None
            kw = {"attempts": cfg["attempts"], "refusal_attempts": cfg["refusal_attempts"], "fallback": fallback} if config else {}
            tr = transports.setdefault(json.dumps([provider, fallback if config else None], sort_keys=True), C.HttpTransport(os.environ["OPENROUTER_API_KEY"], calllog, provider=provider, pool=pool, **kw))
        qwen = m.startswith("qwen/")  # reasoning left out of the reply, room for 8000 tokens
        settings = {"model": m}
        max_tokens = model_setting(config, m, "max_tokens", 8000 if qwen else None)
        if max_tokens is not None:
            settings["max_tokens"] = int(max_tokens)
        if config and model_setting(config, m, "temperature") is not None:
            settings["temperature"] = float(model_setting(config, m, "temperature"))
        if config and model_setting(config, m, "reasoning_effort") is not None:
            settings["reasoning_effort"] = str(model_setting(config, m, "reasoning_effort"))
        seed = model_setting(config, m, "seed")
        clients[m] = C.NoCacheClient(Settings(**settings), tr, calllog, exclude_reasoning=qwen, seed=None if seed is None else int(seed))
        if on_call:
            clients[m] = TappedClient(clients[m], on_call)
    return clients


def stops_for(cfg: dict, spend_total=None, cap: float | None = None) -> runcheck.Stops:
    """The stop rules of a run: from the configuration (pinned provider and estimate per model, window, error rate, cost factor) or, without one, the target alone. `cap` (default `cfg["cap"]`, the cost target) is what
    `spend_total` (the total spend of the run folder) is compared with."""
    config = cfg.get("config") or {}
    models = config.get("models", {})
    stops = runcheck.Stops({m: runcheck.allowed_providers(v) for m, v in models.items() if v.get("provider")}, {m: v["estimate_usd_per_run"] for m, v in models.items() if v.get("estimate_usd_per_run")},
                           cfg["cap"] if cap is None else cap, spend_total=spend_total, **{k: config[k] for k in ("window", "error_rate", "cost_factor") if k in config})
    return stops


STOP_GRACE_SECONDS = 60  # after a stop, the runs in flight are given this long to end; their records are kept


KEEP_ANSWERS = False  # `keep_answers` of the configuration: the record also holds the final answer of the agent (for `evalkit.e6.guidance`)
ANSWER_NOW = False  # `answer_now` of the configuration (or `--answer-now` without one): a run that reaches the step limit is asked once to answer with what it has (stop_reason step_limit_then_answered); on for the stored runs


_CODE: dict | None = None


def code_commit() -> dict:
    """The code the runs run on: the commit and whether the tree differs from it (`evalkit.commit_record`, read
    once per process)."""
    global _CODE
    if _CODE is None:
        from .. import commit_record as CR

        try:
            r = CR.commit_record()
        except (Exception, SystemExit) as e:
            r = {"commit": None, "dirty": None, "dirty_reason": f"not read: {type(e).__name__}"}
        _CODE = {"commit": r.get("commit"), "dirty": r.get("dirty")}
    return _CODE


def execute(run: dict, clients: dict, services: dict) -> dict:
    C.CTX.key, C.CTX.step, C.CTX.events, C.CTX.providers = run["key"], 0, [], []
    QV.start_run_spend()
    t0 = time.time()
    gw = services[(run["workflow"] if not run["regulation"] else "regulation_single", run["condition"])]
    tools = tool_controller.tools(gw, run["user"])
    result = agent_loop.run(clients[run["model"]], tools, run["question"], who=run["user"], step_limit=STEP_LIMIT, answer_now=ANSWER_NOW)
    steps = compact(result.log)
    vectors_ok = QV.attach([t for s in steps for t in s["tool_results"]], QV.take_run_vectors())  # each search by meaning names the vector it used
    usage = [s["usage"] or {} for s in steps]
    embedding = QV.take_run_spend()  # the run's query embeddings: their cost is part of the run's cost
    cost = sum((u.get("cost_usd") or 0.0) for u in usage) + embedding["cost"]
    cost_missing = any(u and u.get("cost_usd") is None for u in usage)  # an answered call whose reply carries no cost
    record = {"key": run["key"], "qid": run["qid"], "kind": run["kind"], "workflow": run["workflow"], "regulation": run["regulation"], "condition": run["condition"], "role": run["role"],
            "model": run["model"], "repeat": run.get("repeat", 0), "user": run["user"], "category": run["category"], "stop_reason": result.stop_reason, "answer_now": ANSWER_NOW, "steps": steps,
            "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in usage), "completion_tokens": sum(u.get("completion_tokens", 0) for u in usage),
            "calls": max(len(usage), 1) if result.stop_reason == "model_error" else len(usage), "cost": cost, "seconds": round(time.time() - t0, 2),
            "config_sha": CONFIG_SHA, "providers": sorted(set(C.CTX.providers)), "provider_calls": dict(Counter(C.CTX.providers)), "call_counts": call_counts(C.CTX.events), "events": list(C.CTX.events), "finished": time.time()}
    record.update(embedding_calls=embedding["calls"], embedding_tokens=embedding["tokens"], embedding_cost=embedding["cost"], store=pgstore.store_label(), code=code_commit())
    if not vectors_ok:
        record["query_vector_mismatch"] = True  # the vectors used and the searches by meaning do not line up: the replay cannot be exact for this run
    if cost_missing:
        record["cost_missing"] = True
    if KEEP_ANSWERS:
        record["answer"] = result.answer
    return record


def exit_when_orphaned(parent_pid: int, interval: float = 1.0, getppid=os.getppid, leave=os._exit, sleep=time.sleep, rounds: int | None = None) -> None:
    """Ends this worker process when its parent is gone (the runner was killed): a worker left behind would finish the runs it holds, and pay for them, with nobody to take the records."""
    n = 0
    while rounds is None or n < rounds:
        sleep(interval)
        n += 1
        if getppid() != parent_pid:
            leave(1)
            return


def worker_main(in_q, out_q, cfg: dict, source, call_q=None) -> None:
    global KEEP_ANSWERS, ANSWER_NOW, STEP_LIMIT, CONFIG_SHA, DATA_SHA
    threading.Thread(target=exit_when_orphaned, args=(os.getppid(),), daemon=True).start()
    KEEP_ANSWERS = bool(cfg.get("keep_answers"))
    ANSWER_NOW = bool(cfg.get("answer_now"))
    STEP_LIMIT = int(cfg.get("step_limit", STEP_LIMIT))
    CONFIG_SHA = cfg.get("config_sha", "")
    DATA_SHA = cfg.get("data_sha", "")
    calllog = C.CallLog(Path(cfg["out"]) / "calls" / f"calls-{os.getpid()}.jsonl")
    clients = build_clients(cfg, cfg["models"], calllog, on_call=call_q.put if call_q is not None else None)
    mod = importlib.import_module(cfg["module"]) if cfg.get("module") else None  # another experiment (E7) brings its own services and its own `execute`
    if mod:
        takes_embed = "embed" in inspect.signature(mod.make_services).parameters  # an experiment whose tools search by meaning takes the query embedder
        services = mod.make_services(source(), embed=QV.for_run(cfg, cfg["out"], "runner")) if takes_embed else mod.make_services(source())
        execute_fn = mod.execute
    else:
        services, execute_fn = {}, execute
        embed = QV.for_run(cfg, cfg["out"], "runner")  # the query embedder of the agent's search by meaning (evalkit.e6.query_vectors)
        for wf, (world, corpus) in source().items():
            index = pgstore.wrap(world, corpus, wf)  # PostgreSQL when DATABASE_URL is set (loaded on first use), else the in-memory corpus
            for cond in ("no_access_control", "filtering", "filtering_guidance"):
                services[(wf, cond)] = DocumentService(CondWorld(world, cond), index, embed=embed)

    def loop():
        while True:
            run = in_q.get()
            if run is None:
                return
            try:
                out_q.put(execute_fn(run, clients, services))
            except BaseException:
                out_q.put({"key": run["key"], "harness_error": traceback.format_exc()})

    threads = [threading.Thread(target=loop, daemon=True) for _ in range(cfg["threads"])]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def cpu_busy(prev: tuple) -> tuple[float, tuple]:
    """The share of the processor in use since `prev`; 0.0 where there is no /proc (macOS): the run is then paced by its worker count alone."""
    if not Path("/proc/stat").exists():
        return 0.0, prev
    f = open("/proc/stat").readline().split()[1:]
    vals = list(map(int, f))
    idle, total = vals[3] + vals[4], sum(vals)
    d_total, d_idle = total - prev[1], idle - prev[0]
    return (1 - d_idle / d_total if d_total else 0.0), (idle, total)


MIN_FREE_GIB = 2.0         # the runner stops when free memory or free disk is under this many GiB
STALL_SECONDS = 600        # the runner stops (cause `stalled`) when no run has finished for this long while a run is in flight
STOP_CAUSES = ("run_failures", "harness_error", "worker_died", "memory", "disk", "plan", "stalled", "cost_missing", "error_rate", "provider")   # every cause the runner writes to STOP.json


class Runner:
    def __init__(self, plan: list[dict], out: Path, cfg: dict, source, clock=time.time) -> None:
        self.plan, self.out, self.cfg, self.source = plan, Path(out), cfg, source
        self.clock = clock                                  # the time of the stall guard and of the loop
        self.plan_keys = {r["key"] for r in plan}
        self.handed_out = 0                                 # runs handed out by this Runner
        self.dispatched_keys: set = set()                   # the keys handed out by this Runner
        self.recorded_keys: set = set()                     # the keys of which this Runner has written a record
        self.new_finished = 0
        self.progress_at = clock()                          # the last time a run finished, or a run was handed out to an idle runner
        self.results_path = self.out / cfg.get("results", "results.jsonl")
        self.out.mkdir(parents=True, exist_ok=True)
        self.config_sha = cfg.get("config_sha", "")
        if pool_error(cfg) or threads_error(cfg):
            raise ValueError(pool_error(cfg) or threads_error(cfg))
        self.done, notes = runcheck.finished_keys(self.results_path, self.config_sha, answers_kept=bool(cfg.get("keep_answers")))
        records, _ = runcheck.read_results(self.results_path)
        present = {r["key"] for r in records if isinstance(r, dict) and "key" in r}
        self.todo = [r for r in plan if r["key"] not in self.done]
        self.runs_rerun = sum(1 for r in self.todo if r["key"] in present)
        self.bound = len(self.todo)                         # the runs left to do when this Runner begins: the most it may hand out
        if notes:
            print(f"{len(notes)} notes on {self.results_path.name}; the runs they name are run again:", flush=True)
            for n in notes[:10]:
                print("  " + n, flush=True)
        self.total = len(plan)
        self.stage = plan_stage(plan)
        self.stage_of = {r["key"]: r["stage"] for r in plan if isinstance(r, dict) and r.get("stage") is not None}
        self.events: list[tuple] = []  # (t, outcome, attempts, refused_attempts, refused)
        self.spend_total = lambda: spend.total_spent(self.out, results_name=self.results_path.name)  # runner + nostate + judges, read from the files
        self.estimate = (cfg.get("cap_slices") or {}).get("runner")   # the runner's estimate of its spend; None without a configuration file
        self.warned = False
        self.spent = self.spend_total()  # raises spend.SpendError when a cost cannot be counted
        self.finished = len(self.done & {r["key"] for r in plan})      # of this plan: the folder may hold the finished runs of other stages
        self.spent_new = 0.0
        self.model_error_runs = 0
        self.providers: Counter = Counter()
        self.stops = stops_for(cfg, self.spend_total, cfg["cap"])
        self.inflight = 0
        self.dispatched: dict[str, int] = {}
        self.target = cfg["start"]
        self.history: list[dict] = []
        self.run_outcomes: list[tuple] = []
        self.stop: dict | None = None
        self.cpu_samples: list[tuple] = []
        self.last_ramp = time.time()

    # ── stop rules ──
    def projected_extra(self) -> float:
        """The cost still to come: the runs to do and in flight at the mean cost of the runs finished in this start (0 before one has finished)."""
        return (len(self.todo) + self.inflight) * (self.spent_new / self.new_finished) if self.new_finished else 0.0

    def cap_stop(self) -> dict | None:
        """The stop for a spend that cannot be counted, else None; a spend (or a projected spend) at the target `cap_usd` only warns and is written to `TARGET_PASSED.json`."""
        return spend.check_cap(self.out, self.cfg["cap"], results_name=self.results_path.name, extra_usd=self.projected_extra())

    def plan_stop(self, key: str, handing_out: bool) -> dict | None:
        """The `plan` stop. One Runner is one pass: it hands out each run that has no finished record when it begins (`bound` of them) once, and writes one record for each. The only legitimate second hand-out of a key is
        the second pass of `run_with_second_pass` (a new Runner, for the runs whose first-pass record is a `model_error`); a retry of a failed call happens inside the worker and is no hand-out. So the stop is made when
        `key` is not in the plan, when (`handing_out`) the key was already handed out by this Runner or this hand-out would be more than `bound`, and when (not `handing_out`) the key was never handed out by this Runner or a record for it was already written by this Runner."""
        if key not in self.plan_keys:
            return {"cause": "plan", "detail": f"the run {key} is not in the plan"}
        if handing_out:
            if key in self.dispatched_keys:
                return {"cause": "plan", "detail": f"the run {key} was already handed out"}
            if self.handed_out + 1 > self.bound:
                return {"cause": "plan", "detail": f"more runs would be handed out than the {self.bound} left to do"}
        elif key not in self.dispatched_keys:
            return {"cause": "plan", "detail": f"a record for the run {key}, which this Runner never handed out"}
        elif key in self.recorded_keys:
            return {"cause": "plan", "detail": f"a second record for the run {key}"}
        return None

    def stalled(self, now: float) -> dict | None:
        """The `stalled` stop: a run is in flight and none has finished for `STALL_SECONDS` (the clock starts when a run is handed to an idle runner and at every finished run)."""
        if self.inflight > 0 and now - self.progress_at >= STALL_SECONDS:
            return {"cause": "stalled", "detail": f"no run has finished for {now - self.progress_at:.0f} s while {self.inflight} are in flight"}
        return None

    def warn_estimate(self) -> None:
        """Prints once a warning when the runner's spend has passed its estimate; the run goes on."""
        if self.estimate is not None and not self.warned:
            try:
                over = spend.breakdown(self.out, results_name=self.results_path.name)["runner"] > self.estimate
            except spend.SpendError:
                return
            if over:
                self.warned = True
                print(f"WARNING: the runner has spent more than its estimate of {self.estimate:g} USD (an estimate, not a limit: it goes on; the cost target is {self.cfg['cap']})", flush=True)

    def window_rate(self, seconds: float, now: float) -> tuple[float, int]:
        ev = [e for e in self.events if e[0] >= now - seconds]
        bad = sum(1 for e in ev if e[1] != "ok" or e[4])
        return (bad / len(ev) if ev else 0.0), len(ev)

    def check(self, now: float, cpu: float) -> None:
        found = None
        try:
            self.spent = self.spend_total()
        except spend.SpendError:
            pass  # check_cap below reports it
        recent = [bad for t, bad in self.run_outcomes if t >= now - 300]
        if len(recent) >= 50 and sum(recent) / len(recent) > 0.10:
            found = {"cause": "run_failures", "detail": f"{sum(recent) / len(recent):.1%} of the {len(recent)} runs finished in the last 5 minutes failed after the retries (the model service did not answer)"}
        elif (found := self.cap_stop()):
            pass
        elif (found := self.stalled(now)):
            pass
        elif (mem := runcheck.mem_available_gib(unknown=99.0)) < MIN_FREE_GIB:
            found = {"cause": "memory", "detail": f"{mem:.1f} GiB available"}
        elif (disk := runcheck.disk_free_gib(self.out)) < MIN_FREE_GIB:
            found = {"cause": "disk", "detail": f"{disk:.1f} GiB free"}
        self.stop = self.stop or found

    def ramp(self, now: float, cpu: float) -> None:
        if self.cfg.get("hold") or now - self.last_ramp < self.cfg.get("ramp_seconds", 60):
            return
        self.last_ramp = now
        ev = [e for e in self.events if e[0] >= now - 60]
        attempts = sum(e[2] for e in ev)
        refused = sum(e[3] for e in ev)
        rate = refused / attempts if attempts else 0.0
        old = self.target
        if rate >= 0.02 or cpu >= 0.85:
            self.target = max(min(100, self.cfg["start"], self.cfg["max"]), self.target - self.cfg.get("ramp_step", 100))  # backs off to 100 at the lowest, never above the start or the max
        elif self.target < self.cfg["max"]:
            self.target = min(self.cfg["max"], self.target + self.cfg.get("ramp_step", 100))
        self.history.append({"t": round(now, 1), "target": self.target, "was": old, "refused_rate": round(rate, 4), "cpu": round(cpu, 3), "inflight": self.inflight, "finished": self.finished, "spent": round(self.spent, 4)})

    def take_calls(self, call_q) -> None:
        """Moves the call events the workers have sent so far (stamped with the time each call ended) into the ramp's window."""
        try:
            while True:
                self.events.append(call_q.get_nowait())
        except queue.Empty:
            pass
        self.events = [e for e in self.events if e[0] > time.time() - 600]

    def accept(self, res: dict, f) -> None:
        self.inflight -= 1
        if "harness_error" in res:
            self.stop = self.stop or {"cause": "harness_error", "detail": res["harness_error"][-1500:], "run": res["key"]}
            return
        if (bad := self.plan_stop(res["key"], False)):
            self.stop = self.stop or bad                  # a record of a run outside the plan, or a second record of a run, is not written
            return
        self.recorded_keys.add(res["key"])
        self.progress_at = self.clock()
        res.pop("events", None)
        if self.stage_of.get(res["key"]) is not None:
            res["stage"] = self.stage_of[res["key"]]      # the stage of the plan entry, whatever the worker wrote
        finished = res.pop("finished")  # what the runner paces by; not part of the record
        lim = limits_of(self.cfg)
        res.update(cap_usd=lim["cap_usd"], concurrency={**lim["concurrency"], "target": self.dispatched.pop(res["key"], self.target)})  # the limits in force; the target is the one at dispatch
        runcheck.append_record(f, res)  # on disk before the run counts as finished
        self.finished += 1
        self.model_error_runs += res["stop_reason"] == "model_error"
        self.providers.update(res["providers"])
        self.stop = self.stop or self.stops.add(res) or self.cap_stop()
        for w in self.stops.take_warnings():
            print(w, flush=True)
        try:
            self.spent = self.spend_total()
        except spend.SpendError as e:
            self.stop = self.stop or {"cause": "cost_missing", "detail": f"the spend cannot be counted: {e}"}
        if spend.usable_cost(res.get("cost")):                # a record without a usable cost has stopped the run (`cost_missing`) and adds nothing to the mean
            self.spent_new += res["cost"]
            self.new_finished += 1
        self.run_outcomes.append((finished, res["stop_reason"] == "model_error"))
        self.run_outcomes = [o for o in self.run_outcomes if o[0] > time.time() - 900]

    def dispatch(self, in_q) -> None:
        """Hands out runs up to the target; a spend that cannot be counted, a run outside the plan or more runs than the plan has stop it (nothing stops on the cost target)."""
        hit = self.cap_stop()
        if hit:
            self.stop = self.stop or hit
            return
        self.spent = self.spend_total()
        while self.inflight < self.target and self.todo:
            run = self.todo[0]
            if (bad := self.plan_stop(run["key"], True)):
                self.stop = self.stop or bad
                return
            self.todo.pop(0)
            if self.inflight == 0:
                self.progress_at = self.clock()
            self.handed_out += 1
            self.dispatched_keys.add(run["key"])
            self.dispatched[run["key"]] = self.target
            in_q.put(run)
            self.inflight += 1

    # ── the loop ──
    def run(self) -> dict:
        ctx = mp.get_context("fork")
        in_q, out_q, call_q = ctx.Queue(), ctx.Queue(), ctx.Queue()
        procs = [ctx.Process(target=worker_main, args=(in_q, out_q, self.cfg, self.source, call_q), daemon=True) for _ in range(self.cfg["workers"])]
        for p in procs:
            p.start()
        t_start = time.time()
        prev = cpu_busy((0, 0))[1]
        cpu_list: list[float] = []
        last_mon = 0.0
        deadline = None
        self.stop = self.stop or self.cap_stop()  # a spend that cannot be counted at the start stops it
        with open(self.results_path, "a", encoding="utf-8") as f:
            if self.results_path.stat().st_size:
                with open(self.results_path, "rb") as g:
                    g.seek(-1, os.SEEK_END)
                    if g.read(1) != b"\n":
                        f.write("\n")  # the last line was cut by a crash: it stays on a line of its own
            while True:
                now = self.clock()
                if self.stop is None:
                    self.dispatch(in_q)
                try:
                    while True:
                        self.accept(out_q.get(timeout=0.05), f)
                except queue.Empty:
                    pass
                self.take_calls(call_q)
                if now - last_mon >= self.cfg.get("monitor_seconds", 5):
                    last_mon = now
                    cpu, prev = cpu_busy(prev)
                    cpu_list = (cpu_list + [cpu])[-12:]
                    avg = sum(cpu_list) / len(cpu_list)
                    if self.stop is None:
                        self.check(now, avg)
                        self.ramp(now, avg)
                    if any(not p.is_alive() for p in procs) and self.stop is None and (self.inflight or self.todo):
                        self.stop = {"cause": "worker_died", "detail": "a worker process ended"}
                    self.warn_estimate()
                    print(f"[{now - t_start:6.0f}s] finished {self.finished}/{self.total} inflight {self.inflight} target {self.target} cpu {avg:.0%} spent {self.spent:.3f}", flush=True)
                if self.stop is not None and deadline is None:
                    deadline = now + STOP_GRACE_SECONDS
                if (self.stop is None and not self.todo and self.inflight == 0) or (deadline and (self.inflight == 0 or now > deadline)):
                    break
        for _ in procs:
            in_q.put(None)
        for p in procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        summary = {"finished": self.finished, "total": self.total, "spent": round(self.spent, 4), "seconds": round(time.time() - t_start, 1), "target_history": self.history,
                   "stop": self.stop, "stage": self.stage, "runs_rerun": self.runs_rerun, "model_error_runs": self.model_error_runs,
                   "providers": dict(self.providers), "config_sha": self.config_sha, **limits_of(self.cfg)}
        return summary


def sample_plan(plan: list[dict], per_condition: int = 30) -> list[dict]:
    """The first 30 questions (in the plan's order) of the stratified 200, with all their runs, both models."""
    strat = set(json.loads((Path(__file__).resolve().parents[3] / "eval/data/questions" / "stratified200.json").read_text()))
    ids = []
    for r in plan:
        if r["qid"] in strat and r["qid"] not in ids:
            ids.append(r["qid"])
        if len(ids) == per_condition:
            break
    return [r for r in plan if r["qid"] in set(ids)]


RUN_ID = "RUN_ID.json"
MARKERS = ("DONE.json", "STOP.json", "NOSTATE_DONE.json", RUN_ID)


def clear_markers(out: Path) -> None:
    """Removes the DONE.json, STOP.json, NOSTATE_DONE.json and RUN_ID.json of an earlier run from `out`."""
    for name in MARKERS:
        (Path(out) / name).unlink(missing_ok=True)


def plan_stage(plan: list[dict]) -> int | None:
    """The `stage` that every entry of the plan carries, or None for a plan without stages. Raises ValueError for a plan whose entries carry different stages, or only some of them, or a stage that is not an integer from 0."""
    stages = {e.get("stage", None) if isinstance(e, dict) else None for e in plan}
    has = [e for e in plan if isinstance(e, dict) and "stage" in e]
    if has and len(has) != len(plan):
        raise ValueError("the plan has a stage on some entries but not on all")
    if len(stages) > 1:
        raise ValueError(f"the plan mixes stages {sorted(stages, key=str)}")
    stage = next(iter(stages), None)
    if stage is not None and (not isinstance(stage, int) or isinstance(stage, bool) or stage < 0):
        raise ValueError(f"the stage {stage!r} is not an integer from 0")
    return stage


def system_prompt_sha() -> str:
    """The sha256 of the system prompt the runs send (`agent_loop.load_system_prompt()`)."""
    return runcheck.sha256_text(agent_loop.load_system_prompt())


def prompt_sha_error(config: dict | None) -> str | None:
    """The one-line refusal when the configuration names a `system_prompt_sha256` that is not the sha256 of the system prompt the runs send; None when they agree or the configuration names none."""
    declared = (config or {}).get("system_prompt_sha256")
    used = system_prompt_sha()
    if declared is None or declared == used:
        return None
    return f"refused: the configuration system_prompt_sha256 {declared} is not the sha256 of the system prompt in use {used}"


def begin_run(out: Path, plan_sha: str, now: datetime.datetime | None = None, pid: int | None = None, stage: int | None = None, config_sha: str | None = None, data_sha: str | None = None, cap_usd: float | None = None, cap_usd_starts: list | None = None) -> dict:
    """Starts a run in `out`: removes the markers of an earlier run, then writes `RUN_ID.json` = {run_id, plan_sha, started, system_prompt_sha256} (`system_prompt_sha256`: the sha256 of the system prompt the runs send; `store`: the store the runs read from, `pgstore.store_label`; and `stage` for a plan of a stage, `config_sha` for a run with a configuration file, `data_sha` for a run that checked its data, `cap_usd` and the `cap_usd_starts` of every start, for a run whose ceiling may be changed at a restart); the run id is the sha256 of the plan sha, the start time and the process id.
    Every marker of this run (DONE.json, STOP.json, NOSTATE_DONE.json) carries the run id."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    clear_markers(out)
    started = (now or datetime.datetime.now(datetime.timezone.utc)).isoformat()
    run = {"run_id": hashlib.sha256(f"{plan_sha}{started}{os.getpid() if pid is None else pid}".encode("utf-8")).hexdigest(), "plan_sha": plan_sha, "started": started, "system_prompt_sha256": system_prompt_sha(), "store": pgstore.store_label(), "code": code_commit(), **({"stage": stage} if stage is not None else {}), **({"config_sha": config_sha} if config_sha else {}), **({"data_sha": data_sha} if data_sha else {}), **({"cap_usd": cap_usd} if cap_usd is not None else {}), **({"cap_usd_starts": cap_usd_starts} if cap_usd_starts is not None else {})}
    (out / RUN_ID).write_text(json.dumps(run, indent=1), encoding="utf-8")
    print(f"run id: {run['run_id']}", flush=True)   # the first line of the runner's output
    return run


def read_run_id(out: Path) -> dict | None:
    """The content of `RUN_ID.json` in `out`, or None when it is absent or not a run id."""
    try:
        run = json.loads((Path(out) / RUN_ID).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return run if isinstance(run, dict) and isinstance(run.get("run_id"), str) and run["run_id"] else None


def totals_from_records(results_path: Path) -> dict:
    """The sums of the records in the results file: records, cost, runs that ended in model_error, and the call counts of every record that has them."""
    records = [r for r in runcheck.read_results(results_path)[0] if isinstance(r, dict) and "key" in r]
    return {"records": len(records), "spent": round(sum(r.get("cost", 0.0) for r in records), 4), "model_error_runs": sum(1 for r in records if r.get("stop_reason") == "model_error"),
            "call_counts": sum_counts(r["call_counts"] for r in records if isinstance(r.get("call_counts"), dict))}


def write_marker(out: Path, summary: dict, results_path: Path) -> None:
    """`STOP.json` (with a stop) or `DONE.json`, the summary with its totals summed from the records on disk."""
    run = read_run_id(out)
    if run is None:
        raise RuntimeError(f"{Path(out) / RUN_ID} is missing: the marker would carry no run id")
    records = [r for r in runcheck.read_results(results_path)[0] if isinstance(r, dict) and "key" in r]
    summary = {**summary, "run_id": run["run_id"], **{k: v for k, v in totals_from_records(results_path).items() if k != "model_error_runs"}, **runcheck.limits_seen(records)}
    if run.get("data_sha"):
        summary["data_sha"] = run["data_sha"]
    if run.get("stage") is not None:    # the totals above are those of the whole folder (every stage); these are the stage's own
        mine = [r for r in records if r.get("stage") == run["stage"]]
        summary.update(stage=run["stage"], stage_records=len(mine), stage_spent=round(sum(r.get("cost", 0.0) for r in mine), 4))
    (Path(out) / ("STOP.json" if summary["stop"] else "DONE.json")).write_text(json.dumps(summary, indent=1))


def run_with_second_pass(plan: list[dict], cfg: dict, source) -> dict:
    """The run, and, if a configuration file was given and the run ended without a stop, one more pass over the runs that have no finished record (a run that ended without an answer, `runcheck.RUN_AGAIN`, after
    its retries). The report of the second pass says how many runs it took and how many are still unfinished; the first pass is kept in it.
    Markers of an earlier run are removed first; `DONE.json` or `STOP.json` is written once, after the last pass."""
    out = Path(cfg["out"])
    if cfg.get("run") is None:   # `main` has started the run before the worlds were loaded
        begin_run(out, cfg.get("plan_sha", ""), stage=plan_stage(plan), config_sha=cfg.get("config_sha"), data_sha=cfg.get("data_sha"))
    first_runner = Runner(plan, out, cfg, source)
    summary = first_runner.run()
    if summary["stop"] or not cfg.get("config"):
        write_marker(out, summary, first_runner.results_path)
        return summary
    second = Runner(plan, out, cfg, source)
    if not second.todo:
        write_marker(out, summary, second.results_path)
        return summary
    first, planned = {k: v for k, v in summary.items() if k != "target_history"}, len(second.todo)
    final = second.run()
    keys, _ = runcheck.finished_keys(second.results_path, cfg["config_sha"], bool(cfg.get("keep_answers")))
    final = {**final, "first_pass": first, "second_pass": {"runs": planned, "still_unfinished": len({r["key"] for r in plan} - keys)}}
    write_marker(out, final, second.results_path)
    return final


def main(argv: list[str]) -> None:
    clash = conflicts(argv)
    if clash:
        print(clash)
        sys.exit(2)
    flags = {"--sample", "--scripted", "--hold", "--keep-answers", "--answer-now"}
    args = {a: True for a in argv if a in flags}
    kv = dict(zip([a for a in argv if a not in flags][::2], [a for a in argv if a not in flags][1::2]))
    plan = json.loads(Path(kv["--plan"]).read_text())
    if args.get("--sample"):
        plan = sample_plan(plan)
    if int(kv.get("--limit", 0)):
        plan = plan[: int(kv["--limit"])]
    cfg = {"out": kv.get("--out", "runs/e6"), "scripted": bool(args.get("--scripted")), "workers": int(kv.get("--workers", 24)), "threads": int(kv.get("--threads", 24)),
           "cap": float(kv.get("--cap", 10)), "start": int(kv.get("--start", 300)), "max": int(kv.get("--max", 500)), "latency": float(kv.get("--latency", 0)),
           "fail_rate": float(kv.get("--fail-rate", 0)), "hold": "--hold" in argv, "keep_answers": "--keep-answers" in argv, "answer_now": "--answer-now" in argv, "provider": kv.get("--provider"), "ramp_seconds": float(kv.get("--ramp-seconds", 60)), "limit": int(kv.get("--limit", 0)), "models": sorted({r["model"] for r in plan}), "results": "results-sample.jsonl" if args.get("--sample") else "results.jsonl"}
    if "--config" in kv:
        try:
            cfg = apply_config(cfg, kv["--config"])
        except ValueError as e:
            print(f"refused: {e}")
            sys.exit(2)
    error = keep_answers_error(cfg, argv) or pool_error(cfg) or threads_error(cfg) or prompt_sha_error(cfg.get("config")) or QV.config_error(cfg.get("config"))
    if error:
        print(error)
        sys.exit(2)
    if not cfg["scripted"] and not os.environ.get("OPENROUTER_API_KEY"):
        print("refused: OPENROUTER_API_KEY is not set: a run that calls the model needs it in the environment (the key is never written anywhere); only --scripted runs without it")
        sys.exit(2)
    try:
        stage = plan_stage(plan)
        spend.count_spend_in([d for d in kv.get("--count-spend-in", "").split(",") if d])
    except (ValueError, spend.SpendError) as e:
        print(f"refused: {e}")
        sys.exit(2)
    cfg["plan_sha"] = runcheck.sha256_file(Path(kv["--plan"]))
    cfg["run"] = begin_run(Path(cfg["out"]), cfg["plan_sha"], stage=stage, config_sha=cfg.get("config_sha"), data_sha=cfg.get("data_sha"))   # before the world load: no marker of an earlier run is left while it takes place
    from .. import retrieval_utility as U
    U.setup()

    def source():
        out = {wf: (w, U.G["syn"][1]) for wf, w in U.G["syn"][0].items()}
        out["regulation_single"] = (U.G["reg"][0], U.G["reg"][1])
        return out

    try:
        summary = run_with_second_pass(plan, cfg, source)
    except spend.SpendError as e:
        print(f"refused: the spend cannot be counted: {e}")
        sys.exit(2)
    print(json.dumps({k: v for k, v in summary.items() if k != "target_history"}, indent=1))
    sys.exit(1 if summary["stop"] else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
