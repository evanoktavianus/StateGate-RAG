"""The text every passage of every version must have, read straight from the text files the manifest names, independent of the service's corpus object.

The oracle reads the texts of a version from here (`rig.OracleWorld.from_manifest`: a signature is bound to the digest of the text of the version it signs), so
no fault inside the corpus code can reach what the oracle reads. The files are read with `gzip` and `json` only, a line at a time; nothing is imported from `docflow`.

Each line of a text file holds `doc`, `version`, `seq` and `content`. Only the documents of the manifest are kept. For the documents that `full` names (those of a
workflow with a signature step) the texts themselves are kept too, since a signature binds to the text of a version (`texts`).
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "eval" / "data"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _lines(path: Path):
    with (gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


class SourceText:
    """(document, version) -> {seq: sha256 of the passage text}, from the files; and, for the documents of `full`, the passage texts."""

    def __init__(self, files: list[Path], docs: set[str] | None = None, full: set[str] = frozenset()) -> None:
        self.files = [str(f) for f in files]
        self._v: dict[tuple[str, int], dict[int, str]] = {}
        self._t: dict[tuple[str, int], dict[int, str]] = {}
        for path in files:
            for r in _lines(Path(path)):
                if docs is not None and r["doc"] not in docs:
                    continue
                key = (r["doc"], int(r["version"]))
                self._v.setdefault(key, {})[int(r["seq"])] = sha256(r["content"])
                if r["doc"] in full:
                    self._t.setdefault(key, {})[int(r["seq"])] = r["content"]

    def version(self, doc: str, version: int) -> dict[int, str]:
        return self._v.get((doc, version), {})

    def passages(self, doc: str, version: int) -> tuple[tuple[int, str], ...]:
        """(seq, sha256) of the passages of a version, in the order of their sequence numbers."""
        return tuple(sorted(self.version(doc, version).items()))

    def texts(self, doc: str, version: int) -> list[str] | None:
        """The passage texts of a version in the order of their numbers (None when the files hold none, or the document's texts were not kept)."""
        found = self._t.get((doc, version))
        return [t for _, t in sorted(found.items())] if found else None

    def __len__(self) -> int:
        return sum(len(v) for v in self._v.values())


_cache: dict[tuple, SourceText] = {}


def of_manifest(rows: list[dict], full: set[str] = frozenset()) -> SourceText:
    """The `SourceText` of the documents of a manifest (the files its rows name, relative to `eval/data`), read once per process for the same rows."""
    files = sorted({r["text_file"] for r in rows})
    docs = frozenset(r["doc"] for r in rows)
    key = (tuple(files), docs, frozenset(full))
    if key not in _cache:
        _cache[key] = SourceText([DATA / f for f in files], set(docs), set(full))
    return _cache[key]
