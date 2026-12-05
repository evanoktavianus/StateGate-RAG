"""E5 by size in slices of the question list, with the fast search of `evalkit.e5_fast`, and the join of the slices into the file `retrieval_utility` writes.

This module wraps `retrieval_utility.py`, `e5_scale.py` and `search_index.py` in the process it starts.

    python -m evalkit.e5_runner run --slice R/N [--first L] [--fast yes|no] -- <retrieval_utility arguments, with --json SLICE.json>
    python -m evalkit.e5_runner join --out FILE.json SLICE.json [SLICE.json ...]

run     runs `retrieval_utility.main` on the questions R, R+N, R+2N, ... of the question list (the slice R of N; `--first L`: of its first L questions only, for a test), with the
        fast search installed unless `--fast no`. The result file gets a `slice` record: R, N, the list of all question ids in the order of the unsliced run, the questions of this
        slice, and the fast flag. Inside a slice the island rule is not applied (a slice of a few questions says nothing about r(10)); the join applies it to all rows.
join    puts the slices of one run into one file: the rows in the order of the unsliced run (questions in the list's order, a question's rows as the slice made them), every
        other number recomputed from the rows by `retrieval_utility.numbers`, and the island rule (`e5_scale.island_check`) on all rows. It refuses slices that are not of one run
        (condition, size, alignment, growth digest, question list, fast flag, N), a slice twice, a slice missing, or rows that name a question the slice did not run. The checks the
        slices made on their own askers are kept per slice (`slice_checks`), and `oracle_check` is the sum of their counts (a result outside the oracle's sets in any slice stops the join).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from . import e5_scale, retrieval_utility as RU


class JoinError(Exception):
    pass


def _run(argv: list[str]) -> None:
    head, tail = argv[: argv.index("--")], argv[argv.index("--") + 1:]
    opts = dict(zip(head[::2], head[1::2]))
    r, n = (int(x) for x in opts["--slice"].split("/"))
    if not 0 <= r < n:
        raise SystemExit(f"--slice R/N with 0 <= R < N, got {opts['--slice']}")
    first = int(opts["--first"]) if "--first" in opts else None
    fast = opts.get("--fast", "yes") == "yes"
    out_path = Path(tail[tail.index("--json") + 1])
    from . import e5_fast
    if fast:
        e5_fast.install()
    setup, record = RU.setup, {}

    def sliced_setup(*a, **k):
        setup(*a, **k)
        if fast:
            for corpus in (RU.G["syn"][1], RU.G["reg"][1]):
                e5_fast.prepare(corpus)       # the postings once, before any worker forks
        allq = RU.G["questions"]
        full = allq[:first] if first else allq
        record.update({"all_ids": [q["id"] for q in full], "ids": [q["id"] for q in full[r::n]]})
        RU.G["questions"] = full[r::n]

    RU.setup = sliced_setup
    e5_scale.island_check = lambda cells, label: cells  # a slice is too small for the island rule: the join applies it to every row
    RU.main(tail)
    res = json.loads(out_path.read_text())
    res["slice"] = {"r": r, "n": n, "first": first, "fast": fast, **record}
    out_path.write_text(json.dumps(res))


def _key(res: dict) -> tuple:
    s = res["slice"]
    return (res.get("condition"), res.get("size"), res.get("alignment") and json.dumps(res["alignment"], sort_keys=True), (res.get("growth") or {}).get("digest"),
            json.dumps(s["all_ids"]), s["fast"], s["n"], s["first"])


def join(paths: list[str], out: str) -> dict:
    parts = [json.loads(Path(p).read_text()) for p in paths]
    if not parts:
        raise JoinError("no slice given")
    for p, d in zip(paths, parts):
        if "slice" not in d:
            raise JoinError(f"{p} is not a slice (no slice record)")
    keys = {_key(d) for d in parts}
    if len(keys) != 1:
        raise JoinError("the slices are not of one run: condition, size, alignment, growth digest, question list, search or slice count differ")
    n = parts[0]["slice"]["n"]
    have = sorted(d["slice"]["r"] for d in parts)
    if have != list(range(n)):
        raise JoinError(f"slices {have} given, {list(range(n))} needed: a slice is missing or given twice")
    parts.sort(key=lambda d: d["slice"]["r"])
    order = {qid: i for i, qid in enumerate(parts[0]["slice"]["all_ids"])}
    ran = {qid for d in parts for qid in d["slice"]["ids"]}
    if ran != set(order):
        raise JoinError(f"the slices ran {len(ran)} of the {len(order)} questions of the list")
    by_q: dict = {}
    for d in parts:
        own = set(d["slice"]["ids"])
        for row in d["rows"]:
            if row["id"] not in own:
                raise JoinError(f"a row of question {row['id']} is in a slice that did not run it")
            by_q.setdefault(row["id"], []).append(row)
    rows = [row for qid in sorted(by_q, key=order.__getitem__) for row in by_q[qid]]
    first = parts[0]
    res = {k: first[k] for k in ("condition", "size", "alignment") if k in first}
    res.update({"rows": rows, "questions": sum(d["questions"] for d in parts), "status_not_scored": sum(d["status_not_scored"] for d in parts),
                "seconds": round(sum(d["seconds"] for d in parts), 1)})
    if "growth" in first:
        res["growth"] = first["growth"]
    if first.get("growth") is not None or "island" in first:
        label = f"{res['condition']} x{res['size']} (all slices)"
        res["island"] = e5_scale.island_check(e5_scale.island_cells(rows), label)
    checks = [d.get("oracle_check") for d in parts]
    if any(checks):
        res["oracle_check"] = {"results_checked": sum(c["results_checked"] for c in checks), "results_outside": sum(c["results_outside"] for c in checks),
                               "askers": sum(c["askers"] for c in checks), "askers_engine_equals_oracle": sum(c["askers_engine_equals_oracle"] for c in checks), "per_slice": True}
        if res["oracle_check"]["results_outside"]:
            raise JoinError(f"{res['oracle_check']['results_outside']} results outside the oracle's sets in the slices")
    shares = [d.get("visible_share") for d in parts]
    if any(shares):
        res["visible_share"] = {"max_gap_points": max((s.get("max_gap_points") or 0) for s in shares if s), "per_slice": True}
    subs = [d.get("substitution") for d in parts]
    if any(subs):
        res["substitution"] = {**{k: v for k, v in subs[0].items() if not isinstance(v, (int, float))},
                               **{k: sum(s[k] for s in subs) for k, v in subs[0].items() if isinstance(v, (int, float))}, "per_slice": True}
    res["slice_checks"] = [{"slice": d["slice"]["r"], "questions": d["questions"], "seconds": d["seconds"], "visible_share": d.get("visible_share"), "oracle_check": d.get("oracle_check"),
                            "substitution": d.get("substitution")} for d in parts]
    res["slices"] = {"n": n, "first": first["slice"]["first"], "fast": first["slice"]["fast"], "files": [Path(p).name for p in paths]}
    res["numbers"] = RU.numbers(res, res["condition"])
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res))
    RU.write_numbers(res["numbers"], path.with_suffix(""), into=res)
    return res


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in ("run", "join"):
        raise SystemExit(__doc__)
    if argv[0] == "run":
        _run(argv[1:])
        return
    rest = argv[1:]
    if "--out" not in rest:
        raise SystemExit("join needs --out FILE.json")
    out = rest[rest.index("--out") + 1]
    paths = [x for i, x in enumerate(rest) if x != "--out" and (i == 0 or rest[i - 1] != "--out")]
    try:
        join(paths, out)
    except JoinError as e:
        raise SystemExit(f"e5_runner join: {e}")
    print(f"joined {len(paths)} slices into {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
