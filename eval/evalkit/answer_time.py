"""Agent answer time per condition, read from the run logs of E6 and E7.

Each run record of the E6 runner (`e6/runner.py`) and of the E7 runs (`e7/exec.py`) holds `seconds`, the wall time of the whole agent run (from
the start of the run to its answer), and `condition` and `model`. That time INCLUDES the remote model's time (every model call goes over the network to the
provider), so it is the time a person waits, not the cost of access control. For each experiment, each agent model and each of its conditions the output gives the number
of runs, the median and the 95th percentile (nearest rank: the ceil(0.95 n)-th smallest), and the runs counted by how they stopped. Each
(model, condition) is reported on its own: models are never pooled (a model may have run only some conditions), and the output holds no difference or ratio
between conditions.

A record without a number in `seconds`, a `condition` or a `model` is not counted; how many there were is given (`skipped`).

    python -m evalkit.answer_time [--e6 eval/results/runs/e6/results.jsonl.gz] [--e7 FILE[,FILE...]] --per-key last|first --drop-questions FILE|none [--json OUT.json] [--md OUT.md]

The records of each log are first reduced to one per run key (`--per-key`, `evalkit.e6.select`); the questions of `--drop-questions` are left out of E6 (E7 has prompts,
not questions). Each step prints what it removed, and the output keeps the counts under `selection`.
"""

from __future__ import annotations

import gzip
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGS = {"e6": ROOT / "eval/results/runs/e6/results.jsonl.gz", "e7": ROOT / "eval/results/runs/e7/results.jsonl.gz"}
LABEL = "agent answer time (wall time of the whole run, including the remote model's time), seconds"


def records(path: Path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def p95(values: list[float]) -> float:
    """Nearest rank: the ceil(0.95 n)-th smallest value."""
    s = sorted(values)
    return s[max(math.ceil(0.95 * len(s)), 1) - 1]


def per_model_condition(rows) -> dict:
    times: dict[tuple, list[float]] = {}
    stops: dict[tuple, dict[str, int]] = {}
    skipped = 0
    for r in rows:
        sec, cond, model = r.get("seconds"), r.get("condition"), r.get("model")
        if not isinstance(sec, (int, float)) or isinstance(sec, bool) or not isinstance(cond, str) or not cond or not isinstance(model, str) or not model:
            skipped += 1
            continue
        times.setdefault((model, cond), []).append(float(sec))
        stop = str(r.get("stop_reason"))
        s = stops.setdefault((model, cond), {})
        s[stop] = s.get(stop, 0) + 1
    models: dict[str, dict] = {}
    for (model, cond), v in sorted(times.items()):
        models.setdefault(model, {"conditions": {}})["conditions"][cond] = {"n": len(v), "median_s": round(statistics.median(v), 3), "p95_s": round(p95(v), 3),
                                                                             "by_stop_reason": dict(sorted(stops[model, cond].items()))}
    return {"models": models, "skipped": skipped}


def summarise(logs: dict, per_key: str | None = None, drop: list[str] | None = None) -> dict:
    """Per experiment: the records of its log, or of each of its logs (a list: E7's run folders, every model and every repeat), one per run key of each log
    with `per_key` (None: as they are), without the E6 questions of `drop`. With `per_key`, a kept record that ended without an answer (`runcheck.RUN_AGAIN`) stops it (`select.Incomplete`). The run keys of two logs are never merged: a repeat is its own folder with the same keys."""
    from .e6 import select as S

    out = {"measure": LABEL, "percentile": "p95 by nearest rank (the ceil(0.95 n)-th smallest)", "experiments": {}}
    for name, path in logs.items():
        paths = [Path(p) for p in path] if isinstance(path, (list, tuple)) else [Path(path)]
        rows, selection = [], {}
        for p in paths:
            mine = list(records(p))
            if per_key is not None:
                mine, c = S.one_per_key(mine, per_key)
                S.require_complete(mine, None, f"answer time, {name} ({p.parent.name}/{p.name})")
                S.say(f"answer time, {name} ({p.parent.name}/{p.name}): one record per run key", c)
                prev = selection.get("per_key")
                selection["per_key"] = c if prev is None else {**prev, **{k: prev[k] + c[k] for k in ("read", "kept", "removed", "keys_with_more_than_one")}}
            rows += mine
        path = ", ".join(str(p) for p in paths)
        if drop is not None and name == "e6":
            rows, selection["drop_questions"] = S.drop_questions(rows, drop)
            S.say(f"answer time, {name}: questions left out", selection["drop_questions"])
        out["experiments"][name] = {"log": str(path), **per_model_condition(rows), **({"selection": selection} if selection else {})}
    return out


def markdown(res: dict) -> str:
    lines = [f"# Agent answer time per condition", "", f"Measure: {res['measure']}. {res['percentile']}. Each model and condition is reported on its own; models are not pooled.", ""]
    for name, e in res["experiments"].items():
        lines += [f"## {name.upper()} (`{e['log']}`)", "", "| model | condition | n | median (s) | p95 (s) |", "|---|---|---|---|---|"]
        lines += [f"| {m} | {c} | {v['n']} | {v['median_s']} | {v['p95_s']} |" for m, mv in e["models"].items() for c, v in mv["conditions"].items()]
        lines += ["", f"Records without seconds, condition or model, not counted: {e['skipped']}.", ""]
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    def opt(flag, default=None):
        return argv[argv.index(flag) + 1] if flag in argv else default

    if opt("--per-key") is None or opt("--drop-questions") is None:
        sys.exit("usage: python -m evalkit.answer_time [--e6 FILE] [--e7 FILE] --per-key last|first --drop-questions FILE|none [--json OUT.json] [--md OUT.md]")
    from .e6 import select as S

    logs = {k: [Path(p) for p in opt(f"--{k}", str(v)).split(",")] for k, v in LOGS.items()}   # a comma-separated list: every run folder of the experiment
    res = summarise(logs, opt("--per-key"), S.read_drop_list(opt("--drop-questions")))
    if opt("--json"):
        Path(opt("--json")).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    text = markdown(res)
    if opt("--md"):
        Path(opt("--md")).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
