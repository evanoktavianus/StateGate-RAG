"""The one spending total of an E6 run folder.

Files in the folder `out_dir` carry money:
  results*.jsonl         the runner's records (`results.jsonl`, and `results-sample.jsonl` of a pilot): every record counts, a rerun of a key is another paid attempt
  nostate_results*.jsonl the nostate condition's records (every record counts: a rerun of a key is another paid attempt)
  judge_spend.jsonl      the judge ledger, one line per paid judge call (every line counts)
  calls/calls-*.jsonl    the call logs of the runner, calls/nostate-*.jsonl those of the nostate condition, calls/judge-NAME-<pid>.jsonl those of judge NAME: one row per call, with its cost
  calls/embeddings-SOURCE-<pid>.jsonl   the query embeddings of the runner's (SOURCE runner) and the nostate condition's (nostate) runs: one row per call, with its cost
A call that is paid but has no record or ledger line (a run killed in flight or dropped at the stop deadline, a harness error, an exception of nostate, a judge killed between its reply and its ledger write,
a record line cut) is in the call logs only. The spend of the runner, of nostate and of each judge is therefore the larger of the sum of its records' (or ledger lines') costs and the sum of the costs
of the rows of its call logs whose outcome is not `failed` (a `failed` call is not paid; `ok`, `cutoff` and `empty` calls are); such a row without a usable cost raises `SpendError`.
A call-log line that is not JSON (a write cut short) is not counted.

`total_spent` is the runner's spend, nostate's spend and the judges' sum, the total that is reported. `cap_usd` of the configuration is the cost TARGET of the run: when `total_spent` (or the spend projected from the runs still to do and the calls in flight) passes it,
`check_cap` and `check_slice` print a warning once per process and write `TARGET_PASSED.json` into the run folder (`note_target_passed`); the source goes on, and nothing stops a source on money. Only a spend that cannot be counted stops a source (cause `cost_missing`).
`cap_slices` of the configuration are ESTIMATES of what each source will spend (`slices_of`): `spent_by` gives the spend of each source (`runner`, `nostate`, `judge:NAME`), `estimate_warnings` says which
source has passed its estimate, and the runner, nostate, the judges and the stage report print that as a warning; the source goes on.
A record with `cost_missing`, or a cost that is missing, not a number, not finite or negative, makes the total unknowable and raises `SpendError`; so does a ledger line that is not JSON.
In a results file a line that is not JSON (a write cut short) is not counted. In the ledger a complete line that is not JSON raises.
A last line without its newline is in neither kind of file counted or an error: it is not finished yet, and the next read takes it once its newline is there. A ledger line is written with one
`os.write` on an append-mode descriptor, so a reader sees either none of it or all of it; a line that stays cut (the process was killed in the write) is joined by the next line into one
line that is not JSON, which raises.
Files are read incrementally: only the bytes added since the previous call are parsed.
`count_spend_in(folders)` makes every function that reads a folder's spend add, source by source, the spend of those other run folders (a pilot's folder): the pilot's money counts against the slices and the cap of the run.
"""
from __future__ import annotations

import datetime
import json
import math
import os
import threading
import time
from pathlib import Path

RESULTS = "results.jsonl"
NOSTATE = "nostate_results.jsonl"
LEDGER = "judge_spend.jsonl"
CALLS_DIR = "calls"
HEAD = 256  # bytes of a file's start that identify it between two reads

_lock = threading.Lock()
_state: dict[str, dict] = {}


class SpendError(ValueError):
    """The spend cannot be counted."""


def usable_cost(cost) -> bool:
    return isinstance(cost, (int, float)) and not isinstance(cost, bool) and math.isfinite(cost) and cost >= 0


def _cost(rec: dict, where: str) -> float:
    if rec.get("cost_missing") or not usable_cost(rec.get("cost")):
        raise SpendError(f"{where}: no usable cost (cost={rec.get('cost')!r}, cost_missing={rec.get('cost_missing')!r}); the spend cannot be counted")
    return float(rec["cost"])


def _judge_of(path: Path) -> str:
    """The judge name of a call log `judge-NAME-<pid>.jsonl`."""
    return path.stem[len("judge-"):].rsplit("-", 1)[0]


def _files(out: Path, pattern: str, extra: str) -> list[Path]:
    names = {p.name for p in out.glob(pattern)} | {extra}
    return [out / n for n in sorted(names)]


def _read(path: Path, ledger: bool, calllog: bool = False) -> dict:
    """The parsed content of one file: {"costs": {position: cost}} (every record) or, for the ledger, {"lines": [(judge, cost)]}."""
    sp = str(path)
    with _lock:
        if not path.exists():
            _state.pop(sp, None)
            return {"costs": {}, "lines": []}
        with open(path, "rb") as f:
            st = os.fstat(f.fileno())
            old = _state.get(sp)
            head = f.read(len(old["head"])) if old else b""
            if not old or old["ino"] != st.st_ino or st.st_size < old["offset"] or head != old["head"]:
                old = {"ino": st.st_ino, "head": b"", "offset": 0, "costs": {}, "lines": []}
            f.seek(old["offset"])
            data = f.read()
            if not old["head"]:
                f.seek(0)
                old["head"] = f.read(HEAD)
        end = data.rfind(b"\n") + 1
        costs, lines, pos = {}, [], old["offset"]
        for raw in data[:end].split(b"\n")[:-1]:
            start, pos = pos, pos + len(raw) + 1
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                if ledger:
                    raise SpendError(f"{path.name}: the line at byte {start} is not JSON; the spend cannot be counted") from None
                continue  # a record cut by a crash (the runner leaves it on a line of its own): its run is run again and is not counted
            if not isinstance(rec, dict):
                raise SpendError(f"{path.name}: the line at byte {start} is not a record; the spend cannot be counted")
            where = f"{path.name} byte {start}"
            if ledger:
                lines.append((str(rec.get("judge")), _cost(rec, where)))
            elif calllog:
                if rec.get("outcome") != "failed":   # a failed call is not paid
                    costs[("line", start)] = _cost(rec, where)
            else:
                costs[("line", start)] = _cost(rec, where)
        old["costs"] = {**old["costs"], **costs}
        old["lines"] = old["lines"] + lines
        old["offset"] += end
        _state[sp] = old
        return old


_extra: list[Path] = []


def count_spend_in(folders) -> list[Path]:
    """Makes `breakdown` (and so `spent_by`, `total_spent`, `check_cap`, `check_slice`) count, for every source, the spend found in the run folders `folders` as well as that of the folder asked for: the folder
    of a pilot, whose money belongs to the same cap. A folder that does not exist raises `SpendError` (a mistyped name would count nothing). An empty list counts none. Returns the folders now counted."""
    found = []
    for f in folders or ():
        p = Path(f).resolve()
        if not p.is_dir():
            raise SpendError(f"--count-spend-in {f}: no such folder; its spend cannot be counted")
        if p not in found:
            found.append(p)
    _extra[:] = found
    return list(found)


def counted_folders() -> list[Path]:
    """The folders whose spend is counted besides the one asked for (see `count_spend_in`)."""
    return list(_extra)


def breakdown(out_dir, results_name: str = RESULTS, nostate_name: str = NOSTATE) -> dict:
    """The spend of the folder `out_dir` and of every folder of `count_spend_in`, source by source (each folder as `folder_breakdown` gives it, the sums added); the extra folders are read with the
    default file names."""
    parts = folder_breakdown(out_dir, results_name, nostate_name)
    for extra in _extra:
        if extra == Path(out_dir).resolve():
            continue
        other = folder_breakdown(extra)
        for key in ("runner", "nostate"):
            parts[key] += other[key]
            parts["record_sum"][key] += other["record_sum"][key]
            parts["calllog_sum"][key] += other["calllog_sum"][key]
        for name, v in other["judges"].items():
            parts["judges"][name] = parts["judges"].get(name, 0.0) + v
        for kind in ("record_sum", "calllog_sum"):
            for name, v in other[kind]["judges"].items():
                parts[kind]["judges"][name] = parts[kind]["judges"].get(name, 0.0) + v
        parts["total"] = math.fsum([parts["runner"], parts["nostate"], *parts["judges"].values()])
    return parts


def folder_breakdown(out_dir, results_name: str = RESULTS, nostate_name: str = NOSTATE) -> dict:
    """The spend by source of one folder: runner, nostate, judges (by judge name) and the total of the three. Each is the larger of the sum of its records (judges: ledger lines) and the sum of its call logs;
    both sums are reported: `record_sum` (runner, nostate, judges) and `calllog_sum` (runner, nostate, judges). `results_name` and `nostate_name` are counted besides every `results*.jsonl` and `nostate_results*.jsonl` of the folder."""
    out = Path(out_dir)
    calls = out / CALLS_DIR
    record_sum = {"runner": math.fsum(c for f in _files(out, "results*.jsonl", results_name) for c in _read(f, False)["costs"].values()),
                  "nostate": math.fsum(c for f in _files(out, "nostate_results*.jsonl", nostate_name) for c in _read(f, False)["costs"].values())}
    calllog_sum = {}
    for source, prefix in (("runner", "calls-"), ("nostate", "nostate-")):
        files = sorted([*calls.glob(prefix + "*.jsonl"), *calls.glob(f"embeddings-{source}-*.jsonl")]) if calls.is_dir() else []  # with the query embeddings of its runs (evalkit.e6.query_vectors)
        calllog_sum[source] = math.fsum(c for f in files for c in _read(f, False, calllog=True)["costs"].values())
    runner, nostate = max(record_sum["runner"], calllog_sum["runner"]), max(record_sum["nostate"], calllog_sum["nostate"])
    ledger: dict[str, list] = {}
    for name, cost in _read(out / LEDGER, True)["lines"]:
        ledger.setdefault(name, []).append(cost)
    logged: dict[str, list] = {}
    for f in sorted(calls.glob("judge-*.jsonl")) if calls.is_dir() else []:
        logged.setdefault(_judge_of(f), []).extend(_read(f, False, calllog=True)["costs"].values())
    ledger_sum, logged_sum = {n: math.fsum(v) for n, v in ledger.items()}, {n: math.fsum(v) for n, v in logged.items()}
    by_judge = {n: max(ledger_sum.get(n, 0.0), logged_sum.get(n, 0.0)) for n in sorted({*ledger_sum, *logged_sum})}
    record_sum["judges"], calllog_sum["judges"] = ledger_sum, logged_sum
    return {"runner": runner, "nostate": nostate, "record_sum": record_sum, "calllog_sum": calllog_sum, "judges": by_judge, "total": math.fsum([runner, nostate, *by_judge.values()])}


def spent_by(out_dir, results_name: str = RESULTS, nostate_name: str = NOSTATE) -> dict[str, float]:
    """The spend of each source: `runner`, `nostate` and `judge:NAME` for every judge with a ledger line or a call log (each the larger of its records and its call logs, see `breakdown`)."""
    parts = breakdown(out_dir, results_name, nostate_name)
    return {"runner": parts["runner"], "nostate": parts["nostate"], **{f"judge:{n}": v for n, v in parts["judges"].items()}}


def slice_problems(config: dict) -> list[str]:
    """What is wrong with the `cap_slices` of a configuration (empty if nothing): `{"runner": x, "nostate": y, "judges": {NAME: z}}` in USD, every number above 0, a slice for every judge of the `judges`
    section, and `cap_usd` a number above 0. The slices are estimates: their sum is not limited (`slice_warnings` says when it is above 90% of the target `cap_usd`)."""
    def number(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0
    slices = config.get("cap_slices")
    if not isinstance(slices, dict):
        return ["cap_slices is missing or not an object"]
    out = []
    for name in ("runner", "nostate"):
        if not number(slices.get(name)):
            out.append(f"cap_slices.{name} is missing or not a number above 0")
    judge_slices = slices.get("judges")
    if not isinstance(judge_slices, dict):
        out.append("cap_slices.judges is missing or not an object")
        judge_slices = {}
    judges = config.get("judges")
    for name in sorted(judges) if isinstance(judges, dict) else []:
        if not number(judge_slices.get(name)):
            out.append(f"cap_slices.judges.{name} is missing or not a number above 0")
    for name in sorted(set(judge_slices) - set(judges if isinstance(judges, dict) else ())):
        out.append(f"cap_slices.judges.{name} is for a judge that is not in the judges section")
    cap = config.get("cap_usd")
    if not out:
        if not number(cap):
            out.append("cap_usd is missing or not a number above 0")
    return out


TARGET_SHARE = 0.9        # the estimates add up to more than this share of the target: a warning


def slice_warnings(config: dict) -> list[str]:
    """Warnings (not failures) about the estimates of a configuration whose `cap_slices` are usable: their sum is above 90% of the target `cap_usd` (little headroom)."""
    if slice_problems(config):
        return []
    s = config["cap_slices"]
    total = math.fsum([s["runner"], s["nostate"], *s["judges"].values()])
    cap = config["cap_usd"]
    return [f"little headroom: the estimates add up to {total:g} USD of a target of {cap:g}"] if total > cap * TARGET_SHARE + 1e-9 else []


def slices_of(config: dict) -> dict:
    """The validated `cap_slices` of a configuration: {"runner": float, "nostate": float, "judges": {NAME: float}}. Raises `ValueError` with every problem when they are missing or wrong."""
    bad = slice_problems(config)
    if bad:
        raise ValueError("the configuration's cap_slices are not usable: " + "; ".join(bad))
    s = config["cap_slices"]
    return {"runner": float(s["runner"]), "nostate": float(s["nostate"]), "judges": {n: float(v) for n, v in s["judges"].items()}}


def total_spent(out_dir, results_name: str = RESULTS, nostate_name: str = NOSTATE) -> float:
    """The spend of the folder: the runner's, nostate's and the judges', in USD."""
    return breakdown(out_dir, results_name, nostate_name)["total"]


def record_judge_call(out_dir, judge: str, cost, key=None) -> None:
    """Appends one paid judge call to the ledger, on disk before it returns. A cost that is missing, not a number, not finite or negative raises `SpendError` and writes nothing."""
    if not usable_cost(cost):
        raise SpendError(f"judge {judge!r} call {key!r}: no usable cost ({cost!r}); the spend cannot be counted")
    line = json.dumps({"judge": judge, "cost": float(cost), "key": key, "t": time.time()}, ensure_ascii=False) + "\n"
    path = Path(out_dir) / LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    data = line.encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        if os.write(fd, data) != len(data):  # one write per line: a short write would let a reader see a cut line
            raise SpendError(f"judge {judge!r} call {key!r}: the ledger line was not written whole; the spend cannot be counted")
        os.fsync(fd)
    finally:
        os.close(fd)


TARGET_MARKER = "TARGET_PASSED.json"
_WARNED: set = set()


def note_target_passed(out_dir, kind: str, who: str, target: float, spent: float, projected: float) -> None:
    """Records that the target has been passed, `kind` being `spent` (the spend has reached it) or `projected` (the spend plus what the runs still to do and the calls in flight are expected to cost would). The first time per process and kind it prints a warning;
    the first time per kind in the folder it adds {time, source, target, spent, projected} under that kind to `TARGET_PASSED.json`. Nothing stops."""
    if (str(out_dir), kind) not in _WARNED:
        _WARNED.add((str(out_dir), kind))
        what = f"the spend, {spent:.4f} USD, has passed" if kind == "spent" else f"the spend is projected to reach {projected:.4f} USD, passing"
        print(f"WARNING: {what} the cost target of {target:g} USD (cap_usd; {who}); the run goes on; recorded in {TARGET_MARKER}", flush=True)
    path = Path(out_dir) / TARGET_MARKER
    try:
        have = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except ValueError:
        have = {}
    if kind in have:
        return
    have[kind] = {"time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "source": who, "target": target, "spent": round(spent, 6), "projected": round(projected, 6)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(have, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def target_marker(out_dir) -> dict | None:
    """The content of `TARGET_PASSED.json` of the folder, or None when the target has not been passed."""
    try:
        return json.loads((Path(out_dir) / TARGET_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def check_cap(out_dir, cap: float, results_name: str = RESULTS, nostate_name: str = NOSTATE, extra_usd: float = 0.0, who: str = "runner") -> dict | None:
    """The stop {"cause": "cost_missing", "detail": ...} when the spend cannot be counted; else None. "Passes the target" means the spend is at or above it (`>=`: a spend equal to the target leaves no headroom); the same comparison is made for the projection. When the total spend is at or above the target `cap` (`cap_usd`), or the total plus `extra_usd` (the projected cost of what is still to do) would be, the warning and
    `TARGET_PASSED.json` are made (`note_target_passed`) and the source goes on."""
    try:
        parts = breakdown(out_dir, results_name, nostate_name)
    except SpendError as e:
        return {"cause": "cost_missing", "detail": f"the spend cannot be counted: {e}"}
    if parts["total"] >= cap:
        note_target_passed(out_dir, "spent", who, cap, parts["total"], parts["total"] + extra_usd)
    elif parts["total"] + extra_usd >= cap:
        note_target_passed(out_dir, "projected", who, cap, parts["total"], parts["total"] + extra_usd)
    return None


def check_slice(out_dir, source: str, slice_usd: float, extra_usd: float = 0.0, cap: float | None = None, results_name: str = RESULTS, nostate_name: str = NOSTATE) -> dict | None:
    """`check_cap` for the source `source` (`slice_usd`, its estimate, is accepted and stops nothing): the stop {"cause": "cost_missing", ...} only when the spend cannot be counted; a total, or a total plus `extra_usd` (the estimates of the calls in flight),
    that passes the target `cap` makes the warning and the marker and the source goes on."""
    if cap is None:
        try:
            breakdown(out_dir, results_name, nostate_name)
        except SpendError as e:
            return {"cause": "cost_missing", "detail": f"the spend cannot be counted: {e}"}
        return None
    return check_cap(out_dir, cap, results_name, nostate_name, extra_usd, who=source)


def own_spend(parts: dict, source: str) -> float:
    return {"runner": parts["runner"], "nostate": parts["nostate"], **{f"judge:{n}": v for n, v in parts["judges"].items()}}.get(source, 0.0)


def estimate_warning(out_dir, source: str, estimate_usd: float) -> str | None:
    """A warning text when the spend of `source` (`runner`, `nostate`, `judge:NAME`) has passed its estimate `estimate_usd`; None otherwise or when the spend cannot be counted."""
    try:
        own = own_spend(breakdown(out_dir), source)
    except SpendError:
        return None
    if own > estimate_usd:
        return f"WARNING: {source} has spent {own:.4f} USD, above its estimate of {estimate_usd:g} USD (an estimate, not a limit: it goes on)"
    return None


def estimate_warnings(out_dir, config: dict) -> list[str]:
    """The warnings of every source of the configuration's `cap_slices` that has passed its estimate."""
    sl = slices_of(config)
    sources = {"runner": sl["runner"], "nostate": sl["nostate"], **{f"judge:{n}": v for n, v in sl["judges"].items()}}
    return [w for src, est in sources.items() if (w := estimate_warning(out_dir, src, est))]
