"""The raw per-request records of a timed run, written to disk as the run goes, before any statistics.

A run file `<out>.records.jsonl` holds one JSON object per line, flushed as it is written:

    {"kind": "header", ...}             what is known before the timed part (settings, collection, servers, memory)
    {"kind": "row", "index": i, ...}    a pair (question, asker, visible documents and passages, ...), without its requests
    {"kind": "rep", "index": i, "channel": c, "rec": {...}}   one timed request of pair i (each stage, pass, side order, checks)
    {"kind": "block_start", "block": b, "attempt": A}           a block of askers begun by attempt A (each run or resume is an attempt)
    {"kind": "block", "block": b, "attempt": A, "complete": true, ...}   the block's record, with `complete` once its passes are done
    {"kind": "failure", "block": b, "attempt": A, ...}           a failure, written when it happens
    {"kind": "resume", ...}             a resumed run: which blocks it found complete
    {"kind": "tail", ...}               what is known after the timed part (failures, references, plans, timings of the run)

A request record ("rep") carries its block and attempt; requests and failures of a block that an attempt did not complete are left
out when the run is put back together (the block is redone by the resumed run).

`load` puts a run back together from whatever was written; `summarise --records FILE` makes the run's JSON from it, so a run that stops
in its statistics, or before its end, loses nothing that was timed."""
from __future__ import annotations

import json
import os
from pathlib import Path


class Records:
    def __init__(self, path: str | Path, append: bool = False) -> None:
        """A new records file (an earlier one at the path is kept beside it, renamed), or with `append` the same file continued (a resume)."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and not append:
            self.path.rename(self.path.with_name(self.path.name + f".{int(self.path.stat().st_mtime)}"))
        self.f = open(self.path, "a", encoding="utf-8")

    def write(self, kind: str, **obj) -> None:
        self.f.write(json.dumps({"kind": kind, **obj}, default=str) + "\n")
        self.f.flush()

    def sync(self) -> None:
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self) -> None:
        self.sync()
        self.f.close()


def load(path: str | Path) -> dict:
    """{"header", "rows" (each with its "channels" of timed requests), "tail" (the last; None if no attempt ended), "blocks" (the complete
    block records, by block), "failures" (those of complete blocks and those outside any block), "resumes"}. Requests and failures of a
    block that an attempt began and did not complete are left out."""
    lines = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                lines.append(json.loads(line))
            except ValueError:  # a last line cut off by a stop
                continue
    complete = {(r.get("attempt"), r["block"]) for r in lines if r["kind"] == "block" and r.get("complete")}
    done = lambda r: r.get("block") is None or (r.get("attempt"), r.get("block")) in complete or r.get("attempt") is None
    header, tail, rows, blocks, failures, resumes = {}, None, {}, {}, [], []
    for r in lines:
        kind = r.pop("kind")
        if kind == "header":
            header = r
        elif kind == "row":
            old = rows.get(r["index"])
            rows[r["index"]] = {**r["row"], "channels": old["channels"] if old else {}}
        elif kind == "rep":
            rec = r["rec"]
            if done(rec):
                rows[r["index"]]["channels"].setdefault(r["channel"], []).append(rec)
        elif kind == "block":
            if r.get("complete"):
                blocks[r["block"]] = r
        elif kind == "failure":
            if done(r):
                failures.append(r)
        elif kind == "resume":
            resumes.append(r)
        elif kind == "tail":
            tail = r
    return {"header": header, "rows": [rows[i] for i in sorted(rows)], "tail": tail, "blocks": [blocks[b] for b in sorted(blocks)],
            "failures": failures, "resumes": resumes}
