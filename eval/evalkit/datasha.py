"""The sha256 of the data a run reads: every file on disk under the data paths except the derived files and `NOT_READ`. Standard library only; it imports nothing of the experiments (no `evalkit.e6`).

    from evalkit.datasha import data_sha
    python -m evalkit.datasha          prints the sha256 of the data of this tree
    data_sha(root=ROOT, paths=DATA_PATHS, required=False) -> str

Public names:
    ROOT                the repository root (two folders above this file)
    DATA_PATHS          ("workflows", "scenarios", "workflow.schema.json", "eval/data"): what a run reads besides the code, relative to the root
    NOT_READ            ("eval/data/generated",): left out of the sha: the generated documents of the larger collections and their vectors once downloaded, read by
                        the scaling studies only, not by the runs that record the sha
    blob_id(path)       the git blob id of a file's bytes (what `git hash-object` prints), made without git
    DERIVED             {relative path: (how, source, needed)}: the files that setup makes from committed ones and that are not committed themselves. `how` is "gunzip" (`source` is the packed file) or "join"
                        (`source` is the prefix of the parts, `NAME.part-01`, ...). `needed` is True when a run reads the derived file (the unpacked corpus chunks and the two joined vector files are read by
                        `Corpus.load`; the unpacked chunks of the same-topic memos are not: the loader falls back to the packed file)
    DerivedFileError    a derived file differs from its source, or a needed one is missing (see `required_problems`)
    derived_problems(root=ROOT)   what differs: each derived file that exists, compared with the committed file(s) it is made from; empty when all agree
    required_problems(root=ROOT)  what is missing: each NEEDED derived file that does not exist although its source does (the setup was not finished); empty when the run has what it reads
    data_sha(root=ROOT, paths=DATA_PATHS, required=False)
        the sha256 over every file on disk under `paths` (links followed), in the order of its path, each as its relative path and its git blob id, the files of `DERIVED` and the `.joining` file a join
        writes before it renames it left out, so the unpack state does not change the sha. A file that a README step adds under `paths` is in it: `eval/data/injections/planted_vectors.json`, made by
        `python -m evalkit.e7.world embed-planted` and read by the E7 run with a model, gives a different sha from the tree without it. A derived file that exists and differs from its source raises `DerivedFileError` (the run reads the unpacked file, not the packed one). With `required` True a needed derived
        file that is missing although its source exists raises too: the check that callers which will run on the data (E7) add; the default False keeps the sha defined for the packed state.
"""

from __future__ import annotations

import gzip
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATHS = ("workflows", "scenarios", "workflow.schema.json", "eval/data")
NOT_READ = ("eval/data/generated",)

DERIVED = {
    "eval/data/documents/chunks.jsonl": ("gunzip", "eval/data/documents/chunks.jsonl.gz", True),
    "eval/data/same_topic_memos/chunks.jsonl": ("gunzip", "eval/data/same_topic_memos/chunks.jsonl.gz", False),
    "eval/data/documents/embeddings.f32": ("join", "eval/data/documents/embeddings.f32.part-", True),
    "eval/data/regulations/embeddings.f32": ("join", "eval/data/regulations/embeddings.f32.part-", True),
}


class DerivedFileError(ValueError):
    """A derived file differs from the committed files it is made from, or a derived file that a run needs is missing."""


def blob_id(path) -> str:
    """The git blob id of a file's bytes (what `git hash-object` prints), computed without git."""
    path = Path(path)
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode("ascii"))
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _same_stream(a, b) -> bool:
    """Whether two readers hold the same bytes (read in blocks, of any block size)."""
    ba, bb = b"", b""
    while True:
        if len(ba) < (1 << 22):
            ba += a.read(1 << 22)
        if len(bb) < (1 << 22):
            bb += b.read(1 << 22)
        n = min(len(ba), len(bb))
        if ba[:n] != bb[:n]:
            return False
        ba, bb = ba[n:], bb[n:]
        if n == 0:
            return not ba and not bb


class _Joined:
    def __init__(self, parts) -> None:
        self.parts, self.fh = list(parts), None

    def read(self, n):
        out = b""
        while len(out) < n:
            if self.fh is None:
                if not self.parts:
                    break
                self.fh = open(self.parts.pop(0), "rb")
            chunk = self.fh.read(n - len(out))
            if not chunk:
                self.fh.close()
                self.fh = None
            out += chunk
        return out


def _parts(root, source: str) -> list[Path]:
    return sorted(Path(root, source).parent.glob(Path(source).name + "*"))


def _source_exists(root, how: str, source: str) -> bool:
    return Path(root, source).exists() if how == "gunzip" else bool(_parts(root, source))


def derived_problems(root=ROOT) -> list[str]:
    """Each file of `DERIVED` that exists under `root` against the committed file(s) it is made from (`gunzip` of the packed file, the parts in the order of their names joined): what differs, naming the file;
    a source that is missing counts as a difference."""
    bad = []
    for rel, (how, source, _) in DERIVED.items():
        f = Path(root) / rel
        if not f.exists():
            continue
        if not _source_exists(root, how, source):
            bad.append(f"{rel} exists but its source {source}{'' if how == 'gunzip' else '*'} is missing")
            continue
        with open(f, "rb") as b:
            if how == "gunzip":
                with gzip.open(Path(root) / source, "rb") as a:
                    same = _same_stream(a, b)
            else:
                same = _same_stream(_Joined(_parts(root, source)), b)
        if not same:
            bad.append(f"{rel} differs from the committed file(s) it is made from ({source}{'' if how == 'gunzip' else '*'})")
    return bad


def required_problems(root=ROOT) -> list[str]:
    """Each NEEDED file of `DERIVED` that is missing under `root` although the committed file(s) it is made from exist: the setup (`scripts/join_vectors.py`, `gunzip -k`) was not finished, and a run would read
    nothing (a corpus without chunks, a search without vectors) or fall back silently."""
    bad = []
    for rel, (how, source, needed) in DERIVED.items():
        if needed and not (Path(root) / rel).exists() and _source_exists(root, how, source):
            bad.append(f"{rel} is missing although {source}{'' if how == 'gunzip' else '*'} exists: finish the setup ({'gunzip -k' if how == 'gunzip' else 'python3 scripts/join_vectors.py'})")
    return bad


def data_sha(root=ROOT, paths=DATA_PATHS, required: bool = False) -> str:
    """The sha256 of the data a run reads, from every file on disk under `paths` except the derived ones (see the module text). Raises `DerivedFileError` for a derived file that differs from its source, and, with `required`, for a needed one
    that is missing; `FileNotFoundError` for a path that is not under `root`."""
    bad = derived_problems(root) + (required_problems(root) if required else [])
    if bad:
        raise DerivedFileError("; ".join(bad))
    derived = {Path(root) / rel for rel in DERIVED} | {Path(root) / f"{rel}.joining" for rel, (how, _, _) in DERIVED.items() if how == "join"}   # a stopped join's file
    h = hashlib.sha256()
    files = []
    for p in paths:
        base = Path(root) / p
        if base.is_file():
            files.append(base)
        elif base.is_dir():
            skip = [Path(root) / s for s in NOT_READ]
            for d, _, names in os.walk(base, followlinks=True):
                if any(Path(d) == s or s in Path(d).parents for s in skip):
                    continue
                files += [Path(d) / n for n in names if Path(d) / n not in derived]
        else:
            raise FileNotFoundError(f"{p} is not under {root}")
    for f in sorted(files, key=lambda f: f.relative_to(root).as_posix()):
        h.update(f"{f.relative_to(root).as_posix()} {blob_id(f)}\n".encode("utf-8"))
    return h.hexdigest()


if __name__ == "__main__":
    print(data_sha())
