"""Where a final run came from: the code it ran, the machine, the time. Printed and stored in `summary.json` by `evalkit.coverage.final`.

  git          HEAD, the branch, the worktree path, and every file under src/, workflows/ and eval/evalkit that `git status` shows as changed (dirty).
               A tree copied to a server has no .git: `git_info.json` at the tree root (made by `scripts` on the machine that has the repository, see
               `write_git_info`) is read instead and said to be a copy.
  code         sha256 over src/ and workflows/: for each file, in sorted path order, the relative path, a NUL, the bytes, a NUL. Computed on the tree that runs.
  machine      hostname, CPU model, logical CPUs, memory, Python, OS.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HASHED = ("src", "workflows", "eval/evalkit", "scenarios")  # the engine, the workflow files, the oracle and the grid (with the world files) and the scenarios the worlds reuse
DIRTY_IN = ("src", "workflows", "eval/evalkit", "tests")


def code_hash(root: Path = ROOT) -> dict:
    h, n = hashlib.sha256(), 0
    for top in HASHED:
        for p in sorted(q for q in (root / top).rglob("*") if q.is_file() and "__pycache__" not in q.parts and q.suffix != ".pyc"):
            h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
            n += 1
    return {"sha256": h.hexdigest(), "files": n, "over": list(HASHED)}


def _git(*args: str, root: Path = ROOT) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def git_info(root: Path = ROOT) -> dict:
    head = _git("rev-parse", "HEAD", root=root)
    if head is not None:
        status = _git("status", "--porcelain", "-uall", "--", *DIRTY_IN, root=root) or ""
        return {"source": "git", "head": head.strip(), "branch": (_git("rev-parse", "--abbrev-ref", "HEAD", root=root) or "").strip(), "worktree": str(root),
                "dirty_files": sorted(line[3:] for line in status.splitlines()), "clean": not status.strip()}
    copied = root / "git_info.json"
    if copied.exists():
        return {**json.loads(copied.read_text()), "source": "git_info.json (a copy: this tree has no .git)", "worktree_here": str(root)}
    if (root / "COMMIT").exists():  # a tree unpacked from `scripts/make_archive.sh`: its COMMIT file names the commit and lists every file, and `commit_record` says whether the tree is that commit's
        from .. import commit_record

        rec = commit_record.commit_record(root)
        if rec.get("commit"):
            return {"source": "COMMIT file (an archive of the commit: this tree has no .git)", "head": rec["commit"], "branch": "(archive)", "worktree_here": str(root),
                    "dirty_files": [] if rec.get("dirty") is False else None, "clean": rec.get("dirty") is False}
    return {"source": "unavailable: no .git and no git_info.json", "worktree_here": str(root)}


def write_git_info(root: Path, dest: Path) -> None:
    """Run where the repository is: writes the git facts of `root` for a copy of the tree to carry."""
    dest.write_text(json.dumps({k: v for k, v in git_info(root).items() if k != "source"}, indent=1))


def machine() -> dict:
    cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")), None) if Path("/proc/cpuinfo").exists() else None
    mem = next((int(l.split()[1]) // 1024 for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal")), None) if Path("/proc/meminfo").exists() else None
    return {"hostname": platform.node(), "cpu": cpu or platform.processor(), "logical_cpus": os.cpu_count(), "memory_mb": mem, "python": platform.python_version(), "os": platform.platform()}


def collect() -> dict:
    import datetime

    return {"started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "git": git_info(), "code": code_hash(), "machine": machine()}


def describe(p: dict) -> str:
    g, c, m = p["git"], p["code"], p["machine"]
    dirty = g.get("dirty_files")
    w = p.get("walks")
    walks = f"; {w['walks']} walks in {w['sets']} sets, sha256 {w['sha256'][:16]}…" if w else ""
    return (f"provenance: HEAD {g.get('head', '?')[:12]} on {g.get('branch', '?')} ({g.get('worktree', g.get('worktree_here', '?'))}); "
            f"{'clean' if g.get('clean') else f'{len(dirty)} dirty files' if dirty is not None else 'dirtiness unknown'} [{g['source']}]; "
            f"sha256 of src+workflows {c['sha256'][:16]}… ({c['files']} files); {m['hostname']}, {m['cpu']}, {m['logical_cpus']} logical CPUs, {m['memory_mb']} MB, Python {m['python']}{walks}")
