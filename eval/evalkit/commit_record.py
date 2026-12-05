"""Which commit a measurement was made by, and whether the tree it ran in is that commit.

A tool that writes a result records `commit_record()`: the `commit`, where it came from (`source`), `dirty` (False: the tree is the commit's; True: it is not;
None: not known), `dirty_reason`, and `tree_id`, a hash of the listing of every file of the tree (see `listing`). The tree is the commit's when:

* it is a git checkout (git's top level is the tree's own root; a tree unpacked inside another repository does not take that repository's commit) and
  `git status --porcelain` with every untracked file shown is empty, or
* it is a tree unpacked from an archive made by `scripts/make_archive.sh`: a file `COMMIT` at its top names the commit and lists the git blob hash of every
  file of the commit (but `eval/data`, `notes` and `old`); the listing found on disk must equal it exactly, so an edited, added or missing file makes it
  dirty. A `COMMIT` file in a git checkout is a change (it is untracked there), and the manifest is not trusted over git.

A record passed in the environment (STATEGATE_COMMIT_RECORD; the control of the stall trace uses it for a copy it has patched) is accepted only if its `tree_id`
equals the tree's own `listing` hash leaving out the files it names in `patched_files`, and each of those files has the hash the record gives in `patched_hashes`;
any other record is refused. A tree with a symbolic link is dirty, and so is one whose `.vendor` holds a package named like one of the tree's own (it would be imported
instead). `require_clean` stops a tool before its run unless the tree is known to be the commit's, or the
tool was given --allow-dirty (the record then says what it was).

    python -m evalkit.commit_record record                       the record of the tree around this file, as JSON
    python -m evalkit.commit_record parent-record [--copy DIR] FILE ...   the record to pass to a patched copy (DIR) of this tree that differs in these files only"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKIP_DIRS = {".git", ".venv", ".vendor", "__pycache__", ".pytest_cache", "node_modules", "work"}
SKIP_TOP = {("eval", "data")}  # eval/data is not part of the archive (the public clone has it)
SKIP_FILES = {"COMMIT", ".DS_Store"}


def blob_hash(path: Path) -> str:
    """The hash git gives the content of a file (a blob)."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _walk(root: Path):
    """(path, full path, is a symbolic link) of every file or folder link of the tree that the listing covers."""
    for base, dirs, files in os.walk(root):
        rel = Path(base).relative_to(root)
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info") and (rel.parts + (d,)) not in SKIP_TOP)
        for d in dirs:
            if (Path(base) / d).is_symlink():
                yield (rel / d).as_posix(), Path(base) / d, True
        for name in sorted(files):
            if name in SKIP_FILES or name.startswith("._") or name.endswith(".pyc"):
                continue
            yield (rel / name).as_posix(), Path(base) / name, (Path(base) / name).is_symlink()


def symlinks(root: Path = ROOT) -> list[str]:
    """Every symbolic link in the tree (a link can lead a tool to a file that is not the commit's)."""
    return sorted(path for path, _, link in _walk(root) if link)


def shadows(root: Path = ROOT) -> list[str]:
    """Names in `.vendor` that are also a package or module of the tree's own `src` or `eval`: they would be imported instead of the tree's."""
    vendor = Path(root) / ".vendor"
    if not vendor.is_dir():
        return []
    own = {p.name.removesuffix(".py") for folder in ("src", "eval") if (Path(root) / folder).is_dir() for p in (Path(root) / folder).iterdir()}
    return sorted(p.name for p in vendor.iterdir() if p.name.removesuffix(".py") in own)


def listing(root: Path = ROOT, leave_out=()) -> list[str]:
    """`<blob hash>  <path>` for every file of the tree, sorted by path: the files git tracks in the archive of a commit (not `eval/data`, `notes`, `old`)."""
    left = set(leave_out)
    out = [f"{blob_hash(full)}  {path}" for path, full, link in _walk(root) if not link and path not in left]
    return sorted(out, key=lambda line: line.split("  ", 1)[1])


def tree_id(root: Path = ROOT, leave_out=()) -> str:
    return hashlib.sha256("\n".join(listing(root, leave_out)).encode()).hexdigest()


def _git(root: Path, *args: str) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=120)
    except Exception:
        return None
    return done.stdout if done.returncode == 0 else None


def commit_record(root: Path = ROOT) -> dict:
    root = Path(root)
    found = listing(root)
    tid = hashlib.sha256("\n".join(found).encode()).hexdigest()
    given = os.environ.get("STATEGATE_COMMIT_RECORD")
    if given:
        record = json.loads(given)
        patched = record.get("patched_files", [])
        hashes = record.get("patched_hashes", {})
        if sorted(hashes) != sorted(patched) or any((root / f).is_symlink() or not (root / f).is_file() or blob_hash(root / f) != hashes[f] for f in patched):
            raise SystemExit("the commit record in STATEGATE_COMMIT_RECORD does not give the expected hash of each patched file, or a patched file is not that")
        if record.get("tree_id") != tree_id(root, patched):
            raise SystemExit("the commit record in STATEGATE_COMMIT_RECORD is not that of this tree: unset it (a copy that was patched passes the record of its parent)")
        record = {**record, "source": (record.get("source") or "") + " (record passed in the environment, matched against the tree)", "tree_id": tid}
        if os.environ.get("STATEGATE_PATCH"):
            record["patch"] = os.environ["STATEGATE_PATCH"]
    else:
        record = {"commit": None, "source": None, "dirty": None, "dirty_reason": "no git checkout and no COMMIT file", "tree_id": tid}
        top = _git(root, "rev-parse", "--show-toplevel")
        own_checkout = top is not None and Path(top.strip()).resolve() == root.resolve()
        if own_checkout:
            head = (_git(root, "rev-parse", "HEAD") or "").strip() or None
            status = _git(root, "-c", "status.showUntrackedFiles=all", "status", "--porcelain")
            changes = None if status is None else status.strip()
            record = {"commit": head, "source": "git", "dirty": None if changes is None or head is None else bool(changes), "tree_id": tid,
                      "dirty_reason": "git status shows changes (a COMMIT file in a checkout is one)" if (changes or (root / "COMMIT").exists()) else None}
            if (root / "COMMIT").exists():
                record["dirty"] = True
        elif (root / "COMMIT").exists():
            words = (root / "COMMIT").read_text().split("\n", 1)
            sealed = [line for line in (words[1].split("\n") if len(words) > 1 else []) if line.strip()]
            commit = words[0].strip() or None
            same = sealed == found
            record = {"commit": commit, "source": "COMMIT file", "dirty": None if commit is None else (not same), "tree_id": tid,
                      "dirty_reason": None if same and commit else "the files found differ from the COMMIT listing" if commit else "empty COMMIT file"}
        if os.environ.get("STATEGATE_PATCH"):
            record["patch"] = os.environ["STATEGATE_PATCH"]
    links, vendored = symlinks(root), shadows(root)
    if links:
        record = {**record, "dirty": True, "dirty_reason": "the tree holds a symbolic link: " + ", ".join(links[:3])}
    elif vendored:
        record = {**record, "dirty": True, "dirty_reason": ".vendor holds a package that shadows one of the tree's own: " + ", ".join(vendored)}
    return record


def require_clean(record: dict, allow_dirty: bool = False) -> None:
    """Stops a tool before its run when its tree is not known to be the commit's (a long run on a changed tree would measure something else)."""
    if record.get("dirty") is not False and not allow_dirty:
        why = "has changes" if record.get("dirty") else "is not known to be a commit's"
        raise SystemExit(f"the tree {why} ({record.get('dirty_reason')}): commit first, or give --allow-dirty to record it as dirty")


def parent_record(patched: list[str], root: Path = ROOT, copy: Path | None = None) -> dict:
    """The record of this (verified) tree, for a copy that differs in `patched` only: it has the tree id without those files and the hash that each
    of them has in the copy (when the copy is given), which the copy's own check then requires."""
    record = commit_record(root)
    require_clean(record)
    source = Path(copy) if copy else Path(root)
    if copy and tree_id(source, patched) != tree_id(root, patched):
        raise SystemExit("the copy differs from the tree in files other than the patched ones")
    return {**record, "tree_id": tree_id(root, patched), "patched_files": patched, "patched_hashes": {f: blob_hash(source / f) for f in patched}}


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "record"
    if command == "record":
        print(json.dumps(commit_record(), indent=1))
    elif command == "parent-record":
        args = sys.argv[2:]
        copy = None
        if args[:1] == ["--copy"]:
            copy, args = Path(args[1]), args[2:]
        print(json.dumps(parent_record(args, copy=copy)))
    else:
        raise SystemExit(__doc__)
