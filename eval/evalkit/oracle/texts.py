"""The texts of the set's document versions, read by the oracle from the data files themselves: `eval/data/documents/chunks.jsonl`
(or `.jsonl.gz`) and `eval/data/same_topic_memos/chunks.jsonl.gz`, one passage per line with its document, version, number (`seq`) and text
(`content`). A version's texts are its passages' texts in the order of their numbers. Nothing is read from the system's index, so a fault
in the index (passages in another order, a passage missing) gives the oracle and the system different texts, and a signature the system
accepts over them is refused by the oracle."""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "eval" / "data"
DIRS = (DATA / "documents", DATA / "same_topic_memos")


def _lines(directory: Path):
    plain, packed = directory / "chunks.jsonl", directory / "chunks.jsonl.gz"
    if plain.exists():
        with plain.open(encoding="utf-8") as f:
            yield from f
    elif packed.exists():
        with gzip.open(packed, "rt", encoding="utf-8") as f:
            yield from f


class FileTexts:
    """`texts(doc, version)`: the list of a version's passage texts in order, or None when the files hold no passage of it."""

    def __init__(self, dirs=DIRS) -> None:
        parts: dict[tuple[str, int], list[tuple[int, str]]] = defaultdict(list)
        for d in dirs:
            for line in _lines(Path(d)):
                if line.strip():
                    r = json.loads(line)
                    parts[(r["doc"], int(r["version"]))].append((int(r["seq"]), r["content"]))
        self._texts = {k: [text for _, text in sorted(v)] for k, v in parts.items()}

    def __call__(self, doc: str, version: int) -> list[str] | None:
        found = self._texts.get((doc, version))
        return list(found) if found else None


_shared: FileTexts | None = None


def file_texts() -> FileTexts:
    """The texts of the data files, read once per process."""
    global _shared
    if _shared is None:
        _shared = FileTexts()
    return _shared
