"""Checks that make an E6 run safe to run once: the configuration and its hash, the validity of a run record, the reading of a results file for a restart, and the stop rules.

A run is configured by one JSON file (`e6_config.json`): the models, the provider each is pinned to, temperature, seed, `max_tokens`, the step limit, the answer-now step, the sha256
of the system prompt, of the answer-now message and of every guidance text of the workflow files, the digest of the judge's rules, and the price per run the stop rules compare with.
The sha256 of the canonical JSON of that file, without its operational limits (`cap_usd`, `cap_slices` and `concurrency`, see `SHA_EXCLUDED`), is the `config_sha` that every run record carries; so a run stopped at its
cap or at the slice of its cap is resumed with a higher `cap_usd` or slice and the finished runs are kept. Every record names the `cap_usd` and `concurrency` it was written under (optional fields, checked when present). The `judges` section is inside the sha.

A record may carry `stage` (an integer from 0: 0 the pilot, 1 and up the later stages of a plan whose entries carry a stage), copied from its plan entry; it is checked when present.
A record is valid if it has every field with the right type, names the configuration it was run under, and, if the run ended in an answer, holds that answer. A run that ended in
`model_error`, `empty_reply` and `step_limit_then_empty` (a run that ended without an answer: a provider error, an empty reply or the output limit) are complete records, counted and reported, but not finished runs: a restart runs them again (`RUN_AGAIN`), and the last record of a key counts.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections import deque
from pathlib import Path

STOP_REASONS = ("answered", "step_limit", "step_limit_then_answered", "step_limit_then_empty", "empty_reply", "model_error")
RUN_AGAIN = ("model_error", "empty_reply", "step_limit_then_empty")   # a run that ended without an answer: not finished, a restart runs it again (the last record of a key counts)
ANSWERED = ("answered", "step_limit_then_answered")
FIELDS = {"key": str, "qid": str, "condition": str, "role": str, "model": str, "user": str, "repeat": int, "stop_reason": str, "answer_now": bool, "steps": list, "calls": int, "cost": (int, float),
          "prompt_tokens": int, "completion_tokens": int, "seconds": (int, float), "config_sha": str, "providers": list}

OPTIONAL_FIELDS = {"cap_usd": (int, float), "concurrency": dict}   # the operational limits in force when the record was written; not in the config sha
SHA_EXCLUDED = ("cap_usd", "cap_slices", "concurrency")                          # the keys of the configuration that the config sha leaves out


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def config_sha(config: dict) -> str:
    """The sha256 of the configuration without the keys in `SHA_EXCLUDED`."""
    return sha256_text(canonical({k: v for k, v in config.items() if k not in SHA_EXCLUDED}))


def load_config(path: Path) -> tuple[dict, str]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    return config, config_sha(config)


def mem_available_gib(meminfo=None, unknown=None) -> float:
    """MemAvailable of `meminfo` (default /proc/meminfo) in GiB (kB / 1024**2): the one reading of free memory, used by the runner's stop. When it cannot be read,
    raises RuntimeError, or returns `unknown` if that is given."""
    try:
        for line in Path(meminfo or "/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
        raise RuntimeError("MemAvailable not found in /proc/meminfo")
    except (OSError, RuntimeError, ValueError, IndexError):
        if unknown is not None:
            return unknown
        raise


def disk_free_gib(path) -> float:
    """Free disk space at `path` in GiB (bytes / 1024**3): the one reading of free disk, used by the runner's stop."""
    return shutil.disk_usage(path).free / 1024 ** 3


def model_label(model: str) -> str:
    """The label of a model in run keys, numbers and the analysis: the part of the name after the last `/`, every run of characters other than letters and digits replaced by `_`."""
    return re.sub(r"[^A-Za-z0-9]+", "_", model.split("/")[-1]).strip("_")


def label_collisions(models) -> list[str]:
    """The models of `models` that share a label (`model_label`, compared in lower case because the plan numbers write the label in lower case): their run keys, pairs and keys of numbers would collide. One message per clashing pair."""
    seen: dict[str, str] = {}
    out = []
    for m in dict.fromkeys(models):
        label = model_label(m)
        if seen.setdefault(label.lower(), m) != m:
            out.append(f"{seen[label.lower()]} and {m} share the label {label!r}")
    return out


def config_repeats(config: dict, path="the configuration") -> dict[str, int]:
    """{model: repeats} from the `models` of a configuration: the one source of the number of repeats of every model (`models.<model>.repeats`, an integer of at least 0: the runs of each request of the stratified questions beyond the first), read by
    the plan builder. Raises `ValueError` naming each model without one, and the file, when any is missing, not an integer or negative: there is no default."""
    models = config.get("models") or {}
    if not models:
        raise ValueError(f"{path}: no models")
    bad = [m for m, spec in sorted(models.items()) if not isinstance(spec, dict) or not isinstance(spec.get("repeats"), int) or isinstance(spec.get("repeats"), bool) or spec["repeats"] < 0]
    if bad:
        raise ValueError(f"{path}: model(s) {', '.join(bad)} have no integer `repeats` of at least 0 in `models` (every model needs one: the repeats are set only there)")
    return {m: spec["repeats"] for m, spec in models.items()}


def problems(record: dict, config: str | None = None, answers_kept: bool = True) -> list[str]:
    """What is wrong with one run record (empty if nothing)."""
    out = []
    for name, kind in FIELDS.items():
        if name not in record:
            out.append(f"missing field {name}")
        elif not isinstance(record[name], kind) or (kind is int and isinstance(record[name], bool)):
            out.append(f"field {name} has the wrong type")
    for name, kind in OPTIONAL_FIELDS.items():
        if name in record:
            v = record[name]
            if not isinstance(v, kind) or isinstance(v, bool) or (kind is dict and not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v.values())) \
                    or (kind != dict and not v > 0):
                out.append(f"field {name} has the wrong type")
    if "stage" in record and (not isinstance(record["stage"], int) or isinstance(record["stage"], bool) or record["stage"] < 0):
        out.append("field stage has the wrong type")
    if out:
        return out
    if record["stop_reason"] not in STOP_REASONS:
        out.append(f"unknown stop_reason {record['stop_reason']!r}")
    if config is not None and record["config_sha"] != config:
        out.append("run under another configuration")
    cost = record["cost"]
    if record.get("cost_missing") or cost != cost or cost in (float("inf"), float("-inf")) or cost < 0:
        out.append("cost missing, not a number or negative")
    if record["calls"] < 1 or record["calls"] != len([s for s in record["steps"] if s.get("usage") or s.get("error")]) and record["stop_reason"] != "model_error":
        out.append("calls or cost do not match the steps")
    if record["stop_reason"] in ANSWERED and answers_kept and not (isinstance(record.get("answer"), str) and record["answer"].strip()):
        out.append("the run ended in an answer and holds none")
    if record["stop_reason"] == "step_limit_then_answered" and not record["answer_now"]:
        out.append("answered after answer-now, which the run says was off")
    if record["stop_reason"] != "model_error" and not record["providers"]:
        out.append("no provider recorded for a run that reached the model")
    return out


def is_finished(record: dict, config: str | None = None, answers_kept: bool = True) -> bool:
    return not problems(record, config, answers_kept) and record["stop_reason"] not in RUN_AGAIN


def read_results(path: Path) -> tuple[list[dict], list[str]]:
    """The records of a results file, and what was wrong reading it. An incomplete last line (a crash while writing) is dropped and reported; any other line that is not JSON is reported."""
    records, notes = [], []
    if not Path(path).exists():
        return records, notes
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    complete = lines[:-1] if lines and lines[-1] != "" else lines            # a last line without its newline was not finished
    if lines and lines[-1] != "":
        notes.append("the last line has no newline and is ignored")
    for n, line in enumerate(complete, 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            notes.append(f"line {n} is not JSON")
    return records, notes


def limits_seen(records: list[dict]) -> dict:
    """The distinct `cap_usd` values and the distinct configured `concurrency` settings (without the per-run `target`) of the records, in the order first seen."""
    caps, conc = [], []
    for r in records:
        if not isinstance(r, dict):
            continue
        if isinstance(r.get("cap_usd"), (int, float)) and r["cap_usd"] not in caps:
            caps.append(r["cap_usd"])
        c = r.get("concurrency")
        if isinstance(c, dict):
            c = {k: v for k, v in c.items() if k != "target"}
            if c not in conc:
                conc.append(c)
    return {"cap_usd_seen": caps, "concurrency_seen": conc}


def finished_keys(path: Path, config: str | None = None, answers_kept: bool = True) -> tuple[set[str], list[str]]:
    """The keys a restart skips: the last record of a key counts, and only if it is finished and valid. Returns them and the problems found."""
    records, notes = read_results(path)
    last: dict = {}
    for r in records:
        if isinstance(r, dict) and "key" in r:
            last[r["key"]] = r
    keys = set()
    for k, r in last.items():
        p = problems(r, config, answers_kept)
        if p:
            notes.append(f"{k}: {'; '.join(p)}")
        elif r["stop_reason"] in RUN_AGAIN:
            notes.append(f"{k}: ended in {r['stop_reason']} and is run again")
        else:
            keys.add(k)
    return keys, notes


def append_record(f, record: dict) -> None:
    """One record, one line, on disk before the run counts as done."""
    f.write(json.dumps(record, ensure_ascii=False) + "\n")
    f.flush()
    os.fsync(f.fileno())


def fallback_names(spec) -> list[str]:
    """The fallback providers of a configured model or judge, in the order they are asked: `fallback_provider` is one name or an ordered list of names; [] when it has none."""
    v = spec.get("fallback_provider") if isinstance(spec, dict) else None
    if not v:
        return []
    return [v] if isinstance(v, str) else list(v)


def fallback_problem(spec) -> str | None:
    """What is wrong with the `fallback_provider` of a model or judge (None if nothing): it must be one name or a non-empty list of distinct names, none of them empty and none
    the pinned provider (compared without regard to case)."""
    if not isinstance(spec, dict) or "fallback_provider" not in spec:
        return None
    v = spec["fallback_provider"]
    names = [v] if isinstance(v, str) else v if isinstance(v, list) else None
    if not names or any(not isinstance(n, str) or not n.strip() for n in names):
        return "fallback_provider must be a name or a non-empty list of names"
    folded = [n.casefold() for n in names]
    if len(set(folded)) != len(folded):
        return "fallback_provider names a provider twice"
    if str(spec.get("provider")).casefold() in folded:
        return "fallback_provider must be a name different from the provider"
    return None


def allowed_providers(spec) -> list[str]:
    """The providers a configured model or judge may be served by: its pinned `provider` first, then its fallback providers in order (`fallback_names`). A bare name (a string) is one provider.
    A name may be an endpoint tag of OpenRouter (`wafer/us`: one endpoint of the provider Wafer): the reply names the provider, so the part before the slash is allowed too
    (compared without regard to case, as every provider name is)."""
    if isinstance(spec, str):
        names = [spec] if spec else []
    elif isinstance(spec, (list, tuple)):
        names = [p for p in spec if p]
    else:
        names = ([spec["provider"]] if spec.get("provider") else []) + fallback_names(spec)
    out = []
    for n in names:
        out += [n] + ([n.split("/", 1)[0]] if "/" in n else [])
    return list(dict.fromkeys(out))


class Stops:
    """The stop rules, fed one finished run at a time.

    error window   more than `error_rate` (2%) of the last `window` (100) finished runs ended in model_error
    provider       a run was served by a provider other than the pinned one (names compared without regard to case; a model_error run is checked for the calls it had), or a run that reached the model by none (`pinned` is the provider's name for that model's runs, by model)
    cost_missing   a record has no usable cost (`cost_missing` set, or missing, None, NaN, negative): the run is invalid and the stop is immediate
    cost           the mean cost of the last `window` runs is over `cost_factor` (1.5) times the estimate for its model: a WARNING, not a stop (`take_warnings` gives it once per model; the run goes on)
    target         the total spend is at or above the cost target `cap` (`>=`, as in `spend.check_cap`): a WARNING (once), not a stop; with `spend_total` (a callable returning the spend of the whole run folder, see `evalkit.e6.spend`) that total is read after every record, and a total that cannot be read stops the run (cause `cost_missing`)
    """

    def __init__(self, pinned: dict[str, str | list[str]], estimate: dict[str, float], cap: float, window: int = 100, error_rate: float = 0.02, cost_factor: float = 1.5, spent_base: float = 0.0, spend_total=None) -> None:
        self.pinned, self.estimate, self.cap, self.window, self.error_rate, self.cost_factor = pinned, estimate, cap, window, error_rate, cost_factor
        self.recent: deque = deque(maxlen=window)
        self.costs: dict[str, deque] = {}
        self.warnings: list[str] = []
        self.warned: set[str] = set()
        self.spend_total = spend_total
        self.spent = spent_base
        if spend_total is not None:
            try:
                self.spent = spend_total()
            except ValueError:
                self.spent = float("nan")  # the first record's check reports it

    def take_warnings(self) -> list[str]:
        """The warnings made since the last call (each model's cost warning comes once)."""
        out, self.warnings = self.warnings, []
        return out

    def add(self, record: dict) -> dict | None:
        """The stop (cause and detail) this run causes, or None."""
        cost = record.get("cost")
        if record.get("cost_missing") or not isinstance(cost, (int, float)) or isinstance(cost, bool) or cost != cost or cost < 0:
            return {"cause": "cost_missing", "detail": f"{record.get('key')} has no usable cost ({cost!r}): the spend cannot be counted"}
        if self.spend_total is None:
            self.spent += cost
        else:
            try:
                self.spent = self.spend_total()
            except ValueError as e:
                return {"cause": "cost_missing", "detail": f"the spend cannot be counted: {e}"}
        self.recent.append(record["stop_reason"] == "model_error")
        c = self.costs.setdefault(record["model"], deque(maxlen=self.window))
        c.append(record["cost"])
        want = allowed_providers(self.pinned.get(record["model"]) or "")
        if want:
            others = [p for p in record["providers"] if str(p).lower() not in {w.lower() for w in want}]
            if others or (not record["providers"] and record["stop_reason"] != "model_error"):
                return {"cause": "provider", "detail": f"{record['key']} was served by {record['providers'] or 'no provider'}, the pinned provider is {' or '.join(want)}"}
        if len(self.recent) >= self.window and sum(self.recent) / len(self.recent) > self.error_rate:
            return {"cause": "error_rate", "detail": f"{sum(self.recent)} of the last {len(self.recent)} runs ended in model_error"}
        est = self.estimate.get(record["model"])
        if est and len(c) >= self.window and sum(c) / len(c) > self.cost_factor * est:
            if record["model"] not in self.warned:
                self.warned.add(record["model"])
                self.warnings.append(f"WARNING: the mean cost of the last {len(c)} runs of {record['model']} is {sum(c) / len(c):.5f} USD, the estimate is {est} and {self.cost_factor} times it is {self.cost_factor * est:.5f} (an estimate, not a limit: the run goes on)")
        if self.spent >= self.cap and "target" not in self.warned:
            self.warned.add("target")
            self.warnings.append(f"WARNING: spent {self.spent:.4f} USD, the cost target (cap_usd) is {self.cap:g}; the run goes on")
        return None


MAX_CONCURRENCY = 1000


def stop_problems(config: dict) -> list[str]:
    """Stop values of the configuration that would switch a stop rule off or make it loose: error_rate in (0, 0.05], cost_factor in (1, 3], window at least 50, an estimate_usd_per_run above 0 for every model,
    concurrency max at most 1000."""
    def number(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v
    out = []
    v = config.get("error_rate")
    if not number(v) or not 0 < v <= 0.05:
        out.append(f"error_rate {v!r} is not in (0, 0.05]")
    v = config.get("cost_factor")
    if not number(v) or not 1 < v <= 3:
        out.append(f"cost_factor {v!r} is not in (1, 3]")
    v = config.get("window")
    if not number(v) or v < 50:
        out.append(f"window {v!r} is not at least 50")
    for model, spec in sorted((config.get("models") or {}).items()):
        v = spec.get("estimate_usd_per_run") if isinstance(spec, dict) else None
        if not number(v) or v <= 0:
            out.append(f"model {model}: estimate_usd_per_run {v!r} is not above 0")
    conc = config.get("concurrency")
    v = conc.get("max") if isinstance(conc, dict) else None
    if not number(v) or not 1 <= v <= MAX_CONCURRENCY:
        out.append(f"concurrency max {v!r} is not in 1..{MAX_CONCURRENCY}")
    return out
