"""Checks of runs made as parts on several machines: one clean tree of one commit, one machine type and one data for every part, and a
joining tool that runs in that tree. `evalkit.scaling.strong_filter` reads `check_machines`, `require_own_tree` and `stop` when it
joins its parts.
"""
from __future__ import annotations

import sys
from pathlib import Path

MACHINE_SAME = ("cpus", "cpu", "memory_gb", "packages", "pgvector", "postgres_settings")  # one machine type


def stop(msg: str):
    sys.exit(f"the parts cannot be joined: {msg}")


def from_environment(record: dict) -> bool:
    """Whether a commit record was taken from STATEGATE_COMMIT_RECORD rather than found in the tree (evalkit.commit_record)."""
    return "environment" in (record.get("source") or "")


def check_machines(files: list[Path], runs: list[dict]) -> tuple[str, str]:
    """One tree and one machine type for every part; returns the commit and the tree_id."""
    provs = []
    for f, d in zip(files, runs):
        p = d.get("machine", {}).get("provenance") or {}
        if from_environment(p):
            stop(f"{f.name} took its commit record from the environment, not from its tree: {p.get('source')!r}")
        if not p.get("commit") or p.get("dirty") is not False:
            stop(f"{f.name} was not made in a tree known to be its commit's: {p.get('commit')!r}, {p.get('dirty_reason')!r}")
        if p.get("patch") or p.get("patched_files"):
            stop(f"{f.name} was made in a patched tree: {p.get('patch')!r}, {p.get('patched_files')!r}")
        provs.append(p)
    for key in ("commit", "tree_id"):
        vals = [p.get(key) for p in provs]
        if None in vals or any(v != vals[0] for v in vals):
            stop(f"the parts come from different trees ({key}): {sorted(map(str, set(vals)))}")
    shas = [d["machine"].get("data_sha") for d in runs]
    if None in shas or any(x != shas[0] for x in shas):  # tree_id leaves eval/data out: the data the runs read, checked apart
        stop(f"the parts read different data (data_sha): {sorted(map(str, set(shas)))}")
    for key in MACHINE_SAME:
        vals = [d["machine"].get(key) for d in runs]
        if any(v != vals[0] for v in vals):
            stop(f"the parts were run on different machine types ({key})")
    threads = [d["machine"].get("conditions_at_start", {}).get("threads") for d in runs]
    if any(t != threads[0] for t in threads):
        stop(f"the parts were run with different thread settings: {threads[0]} and {next(t for t in threads if t != threads[0])}")
    return provs[0]["commit"], provs[0]["tree_id"]


def require_own_tree(res: dict) -> None:
    """Stops unless the joining tool ran in a clean tree of the commit that made the parts."""
    tool, commit = res["joined"]["tool"], res["joined"]["commit"]
    if from_environment(tool):
        stop(f"the joining tool took its commit record from the environment, not from its tree: {tool.get('source')!r}")
    if tool.get("dirty") is not False or tool.get("patch") or tool.get("patched_files"):
        stop(f"the joining tool does not run in a clean tree of a commit: {tool.get('commit')!r}, {tool.get('dirty_reason')!r}")
    if tool.get("commit") != commit:
        stop(f"the joining tool runs at commit {tool.get('commit')}, the parts were made at {commit}")
    if tool.get("tree_id") != res["joined"]["tree_id"]:
        stop(f"the joining tool runs in another tree ({tool.get('tree_id')}) than the parts ({res['joined']['tree_id']})")
