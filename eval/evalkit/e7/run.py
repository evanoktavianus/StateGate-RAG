"""E7: runs the prompts with the runner of E6 (concurrent, retries with a wait, the same stop rules), on this machine, under the same configuration rules.

    python -m evalkit.e7.run --out runs/e7 --config e7_config.json --expected-data-sha SHA --max-cap USD [--count-spend-in DIR[,DIR]] [--limit N] [--only workflow,...] [--model ID] [--workers 4] [--threads 128]
    python -m evalkit.e7.run --out runs/e7 --scripted [--limit N] [--only workflow,...] [--model ID]        (a scripted model, no configuration, no money)

`--model ID` (default `z-ai/glm-5.3-flash`, `plan.MODEL`) is the model of every run of the plan and the one model of the run: with `--config` it must be in the file with a pinned provider (`e7_config.example.json` holds GLM,
`e7_config.deepseek.example.json` holds `deepseek/deepseek-v4.1-flash-1017`), otherwise the run is refused at start (exit status 2). A `--model` without an id is refused too. The model is in every run of the plan, so a start with another model in a folder of an earlier start is refused.

`--config` is read as the runner of E6 reads its file (`evalkit.e6.runner.apply_config`, `runcheck.load_config`): every model of the plan has a pinned provider (`models.<model>.provider`: a model without one is refused at start, exit status 2), `max_tokens`,
`temperature` and `seed` (every one required), an `estimate_usd_per_run`, and the stop values (`error_rate`, `cost_factor`, `window`, `concurrency`) are checked as the runner of E6 checks them (`evalkit.e6.runcheck.stop_problems`). `cap_usd` (finite, above 0, at most `--max-cap`, which is itself finite and above 0 and required unless `--scripted`) is the cost target: when the total spend of `--out` (the larger of the records' costs and the call logs' costs, `evalkit.e6.spend`) reaches it the run prints a warning, writes `TARGET_PASSED.json` and goes on. The runner stops, as in E6, when a record or call is served by a provider other than the pin, at an error rate over `error_rate`, and
for a run without a usable cost; a mean cost over `cost_factor` times the estimate only warns. The config's sha256 (E6's: the file without `cap_usd`, `cap_slices` and `concurrency`, so the target can be changed in the same folder) is in every record, in `RUN_ID.json` and in `DONE.json` or `STOP.json`. A config with `answer_now` true is refused (E7 has no answer-now step).
With `--config` the flags that the file decides (`--cap`, `--provider`, `--answer-now`, `--start`, `--max`) are refused (exit status 2). Without `--config` only `--scripted` runs (a run that calls the model needs the pinned provider of a configuration).
`--expected-data-sha SHA` (`python -m evalkit.datasha`) is required unless `--scripted`: the run refuses to start (exit status 2) when the sha256 of workflows/, scenarios/, workflow.schema.json and eval/data (eval/data/generated left out, `datasha.NOT_READ`) differs from it, and the sha is
recorded in `RUN_ID.json`, in every record (`data_sha`) and in `DONE.json` or `STOP.json`. A scripted run checks it only when it is given.
A run folder is its own spending ledger (`--count-spend-in` adds the spend of other run folders, as in E6; a paid start in a new folder must give it, as `--count-spend-in none` when no earlier folder counts). A restart skips the runs that have a finished record, as in E6; a start in a folder whose `RUN_ID.json` names another plan, config sha or data sha is refused (exit status 2): use a new `--out`. The `cap_usd` of every start is kept in `RUN_ID.json` (`cap_usd_starts`), so the ceiling can be raised or lowered in the same folder and the change is on record; the finished runs are kept and not paid again.
A new folder whose config sha is that of a sibling run folder (a pilot) is refused unless `--count-spend-in` names that folder: the spend of the earlier runs counts towards the target.

A run's record in `results.jsonl` holds the tool calls with their arguments and the documents and versions that the tools returned, with the condition, the cost and the stop reason.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

from .. import datasha
from ..e6 import query_vectors as QV
from ..e6 import runcheck
from ..e6 import runner as R
from ..e6 import spend
from . import plan as P
from .world import Shared

DECIDED_BY_CONFIG = ("--cap", "--provider", "--answer-now", "--start", "--max")


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def config_problems(config: dict, models: list[str], max_cap=None) -> list[str]:
    """What is wrong with an E7 configuration for the models of the plan (empty if nothing): a model that is not in it, or has no pinned provider or no `temperature`, `seed` or `max_tokens` (its own or the top-level one),
    a `cap_usd` that is not finite and above 0 (or is above `max_cap`), `answer_now` true, and the stop values as `runcheck.stop_problems` checks them."""
    out = []
    for m in models:
        spec = (config.get("models") or {}).get(m)
        if not isinstance(spec, dict):
            out.append(f"model {m} is not in the config")
            continue
        if not isinstance(spec.get("provider"), str) or not spec["provider"].strip():
            out.append(f"model {m} has no pinned provider (models.{m}.provider): an unpinned run is refused")
        elif runcheck.fallback_problem(spec):
            out.append(f"model {m}: {runcheck.fallback_problem(spec)}")
        for name, ok in (("temperature", _number), ("seed", lambda v: _number(v) and v == int(v)), ("max_tokens", lambda v: _number(v) and v == int(v) and v > 0)):
            if not ok(R.model_setting(config, m, name)):
                out.append(f"model {m} has no valid {name} (models.{m}.{name} or the top-level {name}): every run setting is pinned")
    cap = config.get("cap_usd")
    if not _number(cap) or cap <= 0:
        out.append(f"cap_usd {cap!r} is not a finite number above 0")
    elif max_cap is not None and cap > max_cap:
        out.append(f"cap_usd {cap} is above the maximum {max_cap}")
    if config.get("answer_now"):
        out.append("answer_now is true: E7 runs without the answer-now step")
    return out + runcheck.stop_problems(config)


def resume_problems(out: Path, plan_sha: str, config: str | None, data: str | None) -> list[str]:
    """The fields of an earlier start in `out` (its `RUN_ID.json`) that this start does not repeat: the plan, the config sha, the data sha (not the ceiling: it may change, and every start's is recorded). Empty when the folder is new or this is the same run."""
    prev = R.read_run_id(out)
    if prev is None:
        return []
    now = {"plan_sha": plan_sha, "config_sha": config, "data_sha": data}
    return [f"{k} is {prev.get(k)!r} in {Path(out) / R.RUN_ID}, this start has {v!r}" for k, v in now.items() if prev.get(k) != v]


def cap_starts(out: Path, cap: float | None) -> list[float] | None:
    """The `cap_usd` of every start of this folder so far, this one last (None without a ceiling: a scripted run without a config)."""
    if cap is None:
        return None
    prev = R.read_run_id(out) or {}
    return [*prev.get("cap_usd_starts", [prev["cap_usd"]] if "cap_usd" in prev else []), cap]


def sibling_problems(out: Path, config: str | None, counted: list[Path]) -> list[str]:
    """The folders next to `out` whose `RUN_ID.json` has this config sha (an earlier run of the same configuration, a pilot) and that `--count-spend-in` does not name: their spend must count against the ceiling."""
    if not config:
        return []
    out = Path(out).resolve()
    named = {Path(c).resolve() for c in counted}
    found = []
    for d in sorted(out.parent.iterdir()) if out.parent.is_dir() else []:
        if d.is_dir() and d.resolve() != out and d.resolve() not in named and (R.read_run_id(d) or {}).get("config_sha") == config:
            found.append(str(d))
    return [f"{f} ran the same configuration: name it with --count-spend-in (its spend counts towards the target)" for f in found]


def count_spend_in_arg(raw: str | None, out: Path, scripted: bool) -> tuple[list[str], str | None]:
    """(the folders whose spend counts, an error text or None) from `--count-spend-in RAW`: a folder list, or the word `none` alone (no earlier folder counts). A paid start in a folder that has no `RUN_ID.json` yet
    must give one or the other, so that a run in a folder that is not next to the pilot cannot escape the sibling check; a resume and a scripted run need neither. `none` does not combine with folders. An empty value (nothing, only commas or spaces) is refused: it would pass for `none` when a shell variable is unset."""
    parts = [d.strip() for d in (raw or "").split(",") if d.strip()]
    if raw is not None and not parts:
        return [], "--count-spend-in is empty (an unset shell variable?): name the earlier folders, or say --count-spend-in none when no earlier folder counts"
    if "none" in parts:
        return [], None if parts == ["none"] else "--count-spend-in none means no earlier folder counts: it cannot be combined with a folder list"
    if raw is None and not scripted and R.read_run_id(out) is None:
        return [], "a paid start in a new folder needs --count-spend-in FOLDER[,FOLDER] (the earlier runs of this configuration, whose spend counts towards the target) or --count-spend-in none (no earlier folder)"
    return parts, None


def refuse(text: str) -> None:
    print("refused: " + text)
    sys.exit(2)


def main(argv: list[str]) -> None:
    flags = {"--scripted"}
    args = {a: True for a in argv if a in flags}
    kv = dict(zip([a for a in argv if a not in flags][::2], [a for a in argv if a not in flags][1::2]))
    scripted = bool(args.get("--scripted"))
    if "--config" in kv:
        clash = [a for a in DECIDED_BY_CONFIG if a in argv]
        if clash:
            print(f"--config decides the cap, the provider, answer-now and the concurrency; remove {', '.join(clash)}")
            sys.exit(2)
    elif not scripted:
        refuse("a run that calls the model needs --config (the pinned provider, the estimates and the ceiling); only --scripted runs without one")
    expected = kv.get("--expected-data-sha")
    if not scripted and not expected:
        refuse("--expected-data-sha SHA is required (the sha256 of the data the run is allowed to read: `python -m evalkit.datasha`); only --scripted runs without it")
    if not scripted and "--max-cap" not in kv:
        refuse("--max-cap USD is required (the largest cap_usd the run may have); only --scripted runs without it")
    try:
        max_cap = float(kv["--max-cap"]) if "--max-cap" in kv else None
        counted, problem = count_spend_in_arg(kv.get("--count-spend-in"), Path(kv.get("--out", "runs/e7")), scripted)
        if problem:
            refuse(problem)
        spend.count_spend_in(counted)
    except (ValueError, spend.SpendError) as e:
        refuse(str(e))
    if max_cap is not None and (not math.isfinite(max_cap) or max_cap <= 0):
        refuse(f"--max-cap {kv['--max-cap']} is not a finite number above 0")
    if "--model" in argv and "--model" not in kv:
        refuse("--model needs a model id")
    model = kv.get("--model", P.MODEL)
    if not model.strip() or model.startswith("--"):
        refuse(f"--model {model!r} is not a model id")
    cfg = {"out": kv.get("--out", "runs/e7"), "scripted": scripted, "workers": int(kv.get("--workers", 4)), "threads": int(kv.get("--threads", 128)),
           "cap": float(kv.get("--cap", 5)), "start": int(kv.get("--start", 500)), "max": int(kv.get("--max", 500)), "hold": True, "latency": float(kv.get("--latency", 0)),
           "fail_rate": float(kv.get("--fail-rate", 0)), "models": [model], "results": "results.jsonl", "module": "evalkit.e7.exec", "ramp_seconds": 60}
    if "--config" in kv:
        try:
            cfg = R.apply_config(cfg, kv["--config"], estimates=False)
        except (ValueError, OSError) as e:
            refuse(str(e))
        bad = config_problems(cfg["config"], cfg["models"], max_cap)
        if bad:
            refuse("; ".join(bad))
        if R.prompt_sha_error(cfg["config"]):
            refuse(R.prompt_sha_error(cfg["config"]).removeprefix("refused: "))
        if QV.config_error(cfg["config"]):
            refuse(QV.config_error(cfg["config"]).removeprefix("refused: "))
    data_sha = None
    if expected:
        missing = datasha.required_problems()
        if missing:
            refuse("the data is not set up: " + "; ".join(missing))
        try:
            data_sha = datasha.data_sha()
        except (ValueError, OSError) as e:
            refuse(f"the data sha256 cannot be made: {e}")
        if data_sha != expected:
            refuse(f"the data sha256 is {data_sha}, not the expected {expected}")
    if not scripted and not os.environ.get("OPENROUTER_API_KEY"):
        refuse("OPENROUTER_API_KEY is not set: a run that calls the model needs it in the environment (the key is never written anywhere); only --scripted runs without it")
    S = Shared(only=kv["--only"].split(",") if "--only" in kv else None, vectors=not scripted)  # the scripted model searches by words only
    runs = P.build([p for p in S.prompts if p["workflow"] in S.worlds], S.alt_ids, model=model)
    if int(kv.get("--limit", 0)):
        runs = runs[: int(kv["--limit"])]
    cfg["models"] = sorted({r["model"] for r in runs})
    if data_sha:
        cfg["data_sha"] = data_sha
    cfg["plan_sha"] = runcheck.sha256_text(runcheck.canonical(runs))
    cap = cfg["cap"] if "--config" in kv else None
    bad = resume_problems(Path(cfg["out"]), cfg["plan_sha"], cfg.get("config_sha"), cfg.get("data_sha")) + sibling_problems(Path(cfg["out"]), cfg.get("config_sha"), counted)
    if bad:
        refuse("the folder cannot be used (" + "; ".join(bad) + "): use a new --out for another plan, config or data")
    cfg["run"] = R.begin_run(Path(cfg["out"]), cfg["plan_sha"], config_sha=cfg.get("config_sha"), data_sha=cfg.get("data_sha"), cap_usd=cap, cap_usd_starts=cap_starts(Path(cfg["out"]), cap))
    summary = R.run_with_second_pass(runs, cfg, lambda: S)
    print(json.dumps({k: v for k, v in summary.items() if k != "target_history"}, indent=1))
    sys.exit(1 if summary["stop"] else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
