"""Growth by generated documents, for the index arms study: the world grows with new documents of the same ministry, not with copies.

A size x k of a world holds the world's own documents and, for each of them (its template), siblings 1 .. k-1. A sibling is a generated
document of the pool on the template's topic: it takes from its template the type, workflow, unit, version count and readers (it is
read by whoever may read the template, version by version); its text is its own. Sizes are nested: x k holds the siblings of every
smaller size. This module gives each sibling its template (Sibling.template), versions, readable versions and unit; callers take its
type, workflow and any other template attribute from Sibling.template.

Topics (topic_key, the one definition every caller uses; a key starts with its kind, so keys of different kinds never coincide):
  analysis    ("analysis", lang, domain, object): the object is the title without its frame. The frames are ANALYSIS_FRAMES; they are
              tried longest first (by word count, ties in the listed order), and the first frame f with title.startswith(f + " ")
              leaves the rest of the title as the object; a title that opens with no frame is its own object.
  memo        ("memo", lang, topic): the memo's topic string as it is.
  regulation  ("regulation", lang, domain, object): the frame is "tata cara" for an Indonesian title whose first word is "tata", else
              its first word; for an English title its first two words; the object is the title after the frame and one space.

The pool (the folder named by $STATEGATE_GENERATED_POOL, by default eval/data/generated/; embeddings.f32 is
joined there from the two parts attached to the release by scripts/join_vectors.py; every file named in MANIFEST.json with its sha256, checked on load):
  MANIFEST.json        {"files": {name: sha256}, "model": ..., "embedding_model": "openai/text-embedding-3-small", "dims": 1536,
                       "k_max": K}   (K, an integer >= 2: the largest size x K the pool is generated for; Pool.k_max)
  docs.jsonl           one line per pool document, in pool order: {"id": "g-000001", "type": "policy_memo", "lang": "id",
                       "unit": ..., "versions": v, "domain": ..., "topic": [...], "seed": "tc00-U1"}
                       ("topic" is the document's topic key as a JSON list of strings, as topic_key gives it, of the
                       document's lang; "seed" is the id of the corpus document it was generated from)
  chunks.jsonl.gz      one line per passage, in file order:
                       {"doc": "g-000001", "version": n, "seq": s, "content": "...", "breadcrumb": "..."}
                       (content and breadcrumb are strings; breadcrumb may be "")
  embeddings.f32       one 1,536-float32 vector per line of chunks.jsonl.gz, in the same order (float32, little-endian)
MANIFEST.json must give the world's embedding model (WORLD_EMBEDDING_MODEL) and DIMS exactly. A pool document of v versions holds
versions 1 .. v (each version a revision of the one before); the seqs of one version are 0 .. n-1, and its passages are read in seq
order. Every vector is finite. Units are compared as strings, on both the pool and the template side.

The allocation is one for all worlds together. Its input is every world: {world: {document id: (type, lang, current version, unit,
topic key)}}; a template is a (world, document id) pair, so a document placed in two worlds has two templates with siblings of their
own, and no pool document is given to more than one template in any world. A template's group is its (type, lang, topic key); its
class is its current version v. The allocation is fixed for the pool's largest size x k_max, so that it does not depend on k nor on
which world is asked for. Groups are served in sorted order and, in each group, the classes from the highest v down. In class v
(n_{g,v} templates over all worlds, sorted by (world, document id)), a pool document is eligible if it is of the group, has at least v
versions and is not yet given out; the eligible documents are ordered by (versions descending, pool order). For j = 1 .. k_max - 1
and, within j, for each template in (world, document id) order, sibling j of the template is the first eligible document with the
template's unit whose seed is not the template's document id, or, when none of that unit is left, the first eligible document of any
unit whose seed is not the template's document id; the sibling uses its versions 1 .. v. When a template finds no such document, the
assignment of the group so far is repaired by the shortest augmenting path from that sibling to a free document (breadth first, the
siblings in the order reached, the documents in the eligible order: every sibling on the path takes the next document of the path,
each with at least its class's versions and a seed other than its template's document id; the sibling that reaches a free document
takes the first free valid document of its template's unit if there is one, else the first free valid document). Same unit first
holds for the final assignment: a template takes a document of another unit only when no free valid document of its own unit is
left (a valid document of a template is one of its group with at least its v versions and a seed other than its document id);
this is checked after each group, and a breach stops the allocation with a PoolError. A class with fewer than
(k_max - 1) * n_{g,v} eligible documents is refused; so is a sibling with no augmenting path, for then no assignment of the group
gives every template a document of another seed (Hall's condition fails). The pool therefore needs, for every group and every v, at
least (k_max - 1) times the number of templates of that group with v or more versions, summed over the worlds, and, for every
template, enough documents of another seed. Pool documents and regulations share one pool: a regulation is a pool document of type
"regulation" with a regulation topic key, in the same files and the same allocation. Sibling j of a template is the same at every
size, x k (1 <= k <= k_max) holds siblings 1 .. k-1 of each template, and every larger size holds them.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import zlib
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from docflow.stores.documents import UNSET

POOL_DIR = Path("eval/data/generated")
DIMS = 1536
WORLD_EMBEDDING_MODEL = "openai/text-embedding-3-small"
POOL_FILES = ("docs.jsonl", "chunks.jsonl.gz", "embeddings.f32")
BLOCK = 4096

# The frames of the policy analysis titles: the opening words shared by at least 40 titles of a language in
# eval/data/documents/docs.json (for each such first word, its words up to where those titles part, at most 5).
ANALYSIS_FRAMES: dict[str, tuple[str, ...]] = {
    "id": ("Evaluasi efektivitas", "Kajian dampak fiskal", "Opsi pembiayaan untuk", "Pemanfaatan data dalam",
           "Penguatan tata kelola", "Penyederhanaan prosedur", "Penyelarasan kebijakan", "Perluasan cakupan", "Reformasi"),
    "en": ("Evaluating the effectiveness of", "Financing options for", "Fiscal impact of", "Redesigning", "Simplifying",
           "Strengthening the governance of"),
}
TOPIC_KINDS = ("analysis", "memo", "regulation")
TOPIC_LENGTH = {"analysis": 4, "memo": 3, "regulation": 4}  # the length of a topic key of each kind


def split_title(title: str, lang: str) -> tuple[str | None, str]:
    """(frame, object) of a policy analysis title: frames tried longest first (by word count, ties in ANALYSIS_FRAMES order); the
    first frame f with title.startswith(f + " ") gives (f, the rest); a title that opens with no frame gives (None, title)."""
    if lang not in ANALYSIS_FRAMES:
        raise ValueError(f"no analysis frames for language {lang!r}")
    for f in sorted(ANALYSIS_FRAMES[lang], key=lambda f: -len(f.split())):
        if title.startswith(f + " "):
            return f, title[len(f) + 1:]
    return None, title


def regulation_split(title: str, lang: str) -> tuple[str, str]:
    """(frame, object) of a regulation title: Indonesian "tata cara" when the first word is "tata", else the first word; English the
    first two words; the object is the title after the frame and one space."""
    w = title.split()
    if not w:
        raise ValueError("empty regulation title")
    if lang == "id":
        f = "tata cara" if w[0] == "tata" else w[0]
    elif lang == "en":
        f = " ".join(w[:2])
    else:
        raise ValueError(f"no regulation frame rule for language {lang!r}")
    return f, title[len(f) + 1:]


def topic_key(kind: str, lang: str, title: str, domain: str | None = None) -> tuple[str, ...]:
    """The topic of a document (module docstring): ("analysis", lang, domain, object), ("memo", lang, topic) or ("regulation", lang,
    domain, object). `title` is the analysis or regulation title, or the memo's topic string; analyses and regulations need their
    domain, memos take none. The pool's "topic" field is this key as a JSON list."""
    if kind not in TOPIC_KINDS:
        raise ValueError(f"topic kind {kind!r} is not one of {TOPIC_KINDS}")
    if not isinstance(lang, str) or not isinstance(title, str):
        raise ValueError(f"lang {lang!r} and title {title!r} must be strings")
    if kind == "memo":
        if domain is not None:
            raise ValueError("a memo topic has no domain")
        return ("memo", lang, title)
    if not isinstance(domain, str):
        raise ValueError(f"a {kind} topic needs its domain as a string, got {domain!r}")
    split = split_title if kind == "analysis" else regulation_split
    return (kind, lang, domain, split(title, lang)[1])


def _topic_tuple(topic: object) -> tuple[str, ...] | None:
    """A topic key given as a list or tuple of strings, as a tuple; None if it is not one."""
    if not isinstance(topic, (list, tuple)) or not topic or not all(isinstance(t, str) for t in topic):
        return None
    return tuple(topic)


def _digest(path: Path, h) -> str:
    """The hex digest of a finished sha256 of the file at `path`."""
    return h.hexdigest()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return _digest(path, h)


class _HashingReader(io.RawIOBase):
    """A binary file read once: every byte read through it, and every byte left when finish() is called, goes into its sha256."""

    def __init__(self, raw):
        self._raw = raw
        self._h = hashlib.sha256()

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        n = self._raw.readinto(b)
        if n:
            self._h.update(memoryview(b)[:n])
        return n

    def finish(self, path: Path) -> str:
        for part in iter(lambda: self._raw.read(1 << 20), b""):
            self._h.update(part)
        return _digest(path, self._h)


def _read_checked(path: Path, sha: str, parse, gzipped: bool = False) -> None:
    """Parses the file at `path` line by line (`parse` gets an iterator of text lines) from the one handle whose bytes are hashed,
    then checks the sha256. A file that fails its sha256 is reported as such, even when it also fails to parse."""
    name = path.name
    with open(path, "rb") as raw:
        reader = _HashingReader(raw)
        buffered = io.BufferedReader(reader, 1 << 20)
        source = gzip.GzipFile(fileobj=buffered, mode="rb") if gzipped else buffered
        try:
            parse(io.TextIOWrapper(source, encoding="utf-8", newline="\n"))
        except (PoolError, OSError, EOFError, zlib.error, UnicodeDecodeError) as e:
            got = reader.finish(path)
            if got != sha:
                raise PoolError(f"{name}: sha256 {got} does not match MANIFEST.json {sha}") from e
            if isinstance(e, PoolError):
                raise
            raise PoolError(f"{name} is not {'gzip-compressed ' if gzipped else ''}UTF-8 text: {e}") from e
        got = reader.finish(path)
    if got != sha:
        raise PoolError(f"{name}: sha256 {got} does not match MANIFEST.json {sha}")


class PoolError(Exception):
    """The pool is missing, fails its sha256, is too small for a size, or is not in the stated format."""


@dataclass(frozen=True)
class Sibling:
    id: str          # the sibling's document id in the grown world: "<template id>+<j>"
    template: str    # the world document whose access it takes
    j: int           # 1 .. k-1
    pool_doc: str    # the pool document whose text and vectors it holds
    versions: int    # its template's current version; it uses versions 1 .. versions of the pool document


class Pool:
    """The generated documents (format in the module docstring), read once and checked."""

    def __init__(self, root: Path = POOL_DIR):
        root = Path(root)
        self.root = root
        manifest_path = root / "MANIFEST.json"
        if not manifest_path.is_file():
            raise PoolError(f"no MANIFEST.json in {root}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            files = manifest["files"]
        except (ValueError, KeyError, TypeError) as e:
            raise PoolError(f"MANIFEST.json is not in the stated format: {e}") from e
        if not isinstance(files, dict):
            raise PoolError("MANIFEST.json: 'files' is not an object")
        if manifest.get("dims") != DIMS:
            raise PoolError(f"MANIFEST.json: dims is {manifest.get('dims')!r}, expected {DIMS}")
        if type(manifest.get("dims")) is not int:
            raise PoolError(f"MANIFEST.json: dims {manifest.get('dims')!r} is not an integer")
        if manifest.get("embedding_model") != WORLD_EMBEDDING_MODEL:
            raise PoolError(f"MANIFEST.json: embedding_model is {manifest.get('embedding_model')!r}, "
                            f"expected the world's {WORLD_EMBEDDING_MODEL!r}")
        k_max = manifest.get("k_max")
        if type(k_max) is not int or k_max < 2:
            raise PoolError(f"MANIFEST.json: k_max {k_max!r} is not an integer >= 2 (the largest size the pool is generated for)")
        self.k_max: int = k_max
        for name in POOL_FILES:
            if name not in files:
                raise PoolError(f"MANIFEST.json does not name {name}")
        for name in files:
            if not (root / name).is_file():
                raise PoolError(f"missing pool file {name}")
        for name, sha in files.items():
            if name in POOL_FILES:
                continue
            got = _sha256(root / name)
            if got != sha:
                raise PoolError(f"{name}: sha256 {got} does not match MANIFEST.json {sha}")
        self.manifest = manifest
        self._allocations: dict[tuple, dict[tuple[str, str], tuple[str, ...]]] = {}  # the allocation per set of worlds

        # docs.jsonl and chunks.jsonl.gz are parsed from the same handle that hashes them; embeddings.f32 is hashed through the
        # memory map that then serves its vectors. A file replaced after load does not reach the pool; a file changed in place
        # while the pool is in use is not detected.
        self._versions: dict[str, int] = {}
        self._group: dict[str, tuple[str, str]] = {}
        self._topic: dict[str, tuple[str, ...]] = {}
        self._seed: dict[str, str] = {}
        self._unit: dict[str, str] = {}
        self._order: list[str] = []
        _read_checked(root / "docs.jsonl", files["docs.jsonl"], self._parse_docs)

        self._passages: dict[tuple[str, int], list[tuple[int, int]]] = {}
        self.n_rows = 0
        self._texts: list[tuple[str, str]] = []
        _read_checked(root / "chunks.jsonl.gz", files["chunks.jsonl.gz"], self._parse_chunks, gzipped=True)
        n_rows = self.n_rows
        self._rows: dict[tuple[str, int], list[int]] = {}
        for key, items in self._passages.items():
            seqs = [s for s, _ in items]
            if len(set(seqs)) != len(seqs):
                raise PoolError(f"chunks.jsonl.gz: duplicate seq in {key[0]} version {key[1]}")
            if sorted(seqs) != list(range(len(seqs))):
                raise PoolError(f"chunks.jsonl.gz: the seqs of {key[0]} version {key[1]} are not 0..{len(seqs) - 1}")
            self._rows[key] = [r for _, r in sorted(items)]
        del self._passages
        for doc_id, v in self._versions.items():
            for version in range(1, v + 1):
                if (doc_id, version) not in self._rows:
                    raise PoolError(f"chunks.jsonl.gz: no passages for {doc_id} version {version}")

        emb_path = root / "embeddings.f32"
        raw = np.memmap(emb_path, dtype=np.uint8, mode="r") if emb_path.stat().st_size else np.zeros(0, dtype=np.uint8)
        h = hashlib.sha256()
        for start in range(0, len(raw), 1 << 22):
            h.update(memoryview(raw[start:start + (1 << 22)]))
        got = _digest(emb_path, h)
        if got != files["embeddings.f32"]:
            raise PoolError(f"embeddings.f32: sha256 {got} does not match MANIFEST.json {files['embeddings.f32']}")
        expected = n_rows * DIMS * 4
        size = len(raw)
        if size != expected:
            raise PoolError(f"embeddings.f32 has {size} bytes, expected {expected} ({n_rows} passages x {DIMS} x 4)")
        self._emb = raw.view("<f4").reshape(n_rows, DIMS) if n_rows else np.zeros((0, DIMS), dtype=np.float32)
        for start in range(0, n_rows, BLOCK):
            finite = np.isfinite(self._emb[start:start + BLOCK]).all(axis=1)
            if not finite.all():
                raise PoolError(f"embeddings.f32: row {start + int(np.argmin(finite))} is not finite (NaN or inf)")

    def _parse_docs(self, lines) -> None:
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                doc_id, v, doc_type, lang, unit = d["id"], d["versions"], d["type"], d["lang"], d["unit"]
            except (ValueError, KeyError, TypeError) as e:
                raise PoolError(f"docs.jsonl line {n}: not an object with id, type, lang, unit and versions ({e})") from e
            if not isinstance(doc_id, str) or not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise PoolError(f"docs.jsonl line {n}: bad id or versions")
            if not isinstance(doc_type, str) or not isinstance(lang, str):
                raise PoolError(f"docs.jsonl line {n}: bad type or lang")
            if not isinstance(unit, (str, int)) or isinstance(unit, bool):
                raise PoolError(f"docs.jsonl line {n}: unit {unit!r} is not a string or an integer")
            if "topic" not in d or "seed" not in d:
                raise PoolError(f"docs.jsonl line {n}: no {'topic' if 'topic' not in d else 'seed'} (every pool document carries its "
                                f"topic key as a list and the id of the corpus document it was seeded from)")
            topic, seed = _topic_tuple(d["topic"]), d["seed"]
            if topic is None:
                raise PoolError(f"docs.jsonl line {n}: topic {d['topic']!r} is not a non-empty list of strings (a topic key)")
            if TOPIC_LENGTH.get(topic[0]) != len(topic) or topic[1] != lang:
                raise PoolError(f"docs.jsonl line {n}: topic {list(topic)!r} is not a topic key of a kind in {TOPIC_LENGTH} "
                                f"(kind: length) and of the document's lang {lang!r}")
            if not isinstance(seed, str) or not seed:
                raise PoolError(f"docs.jsonl line {n}: seed {seed!r} is not a corpus document id")
            if doc_id in self._versions:
                raise PoolError(f"docs.jsonl line {n}: duplicate id {doc_id}")
            self._versions[doc_id] = v
            self._group[doc_id] = (doc_type, lang)
            self._topic[doc_id] = topic
            self._seed[doc_id] = seed
            self._unit[doc_id] = str(unit)
            self._order.append(doc_id)

    def _parse_chunks(self, lines) -> None:
        for row, line in enumerate(lines):
            try:
                c = json.loads(line)
                doc_id, version, seq, content, breadcrumb = c["doc"], c["version"], c["seq"], c["content"], c["breadcrumb"]
            except (ValueError, KeyError, TypeError) as e:
                raise PoolError(f"chunks.jsonl.gz line {row + 1}: not an object with doc, version, seq, content and breadcrumb "
                                f"({e})") from e
            if not isinstance(doc_id, str):
                raise PoolError(f"chunks.jsonl.gz line {row + 1}: unknown doc {doc_id!r}")
            if doc_id not in self._versions:
                raise PoolError(f"chunks.jsonl.gz line {row + 1}: unknown doc {doc_id!r}")
            if isinstance(version, bool):
                raise PoolError(f"chunks.jsonl.gz line {row + 1}: version {version!r} is not an integer")
            if not isinstance(version, int) or not 1 <= version <= self._versions[doc_id]:
                raise PoolError(f"chunks.jsonl.gz line {row + 1}: version {version!r} outside 1..{self._versions[doc_id]}")
            if not isinstance(seq, int) or isinstance(seq, bool):
                raise PoolError(f"chunks.jsonl.gz line {row + 1}: seq {seq!r} is not an integer")
            if not isinstance(content, str) or not isinstance(breadcrumb, str):
                raise PoolError(f"chunks.jsonl.gz line {row + 1}: content and breadcrumb must be strings")
            self._passages.setdefault((doc_id, version), []).append((seq, row))
            self._texts.append((breadcrumb, content))
            self.n_rows += 1

    def units(self) -> dict[str, str]:
        """Pool document id -> its unit as a string (str() of the unit in docs.jsonl, the form _unit_key compares), in pool order.
        A new dict on every call."""
        return {doc_id: self._unit[doc_id] for doc_id in self._order}

    def by_class(self) -> dict[int, list[str]]:
        """Version count -> the pool document ids of that class, in pool order."""
        out: dict[int, list[str]] = {}
        for doc_id in self._order:
            out.setdefault(self._versions[doc_id], []).append(doc_id)
        return out

    def rows_of(self, pool_doc: str, version: int) -> list[int]:
        """The passages of one version of a pool document: their line numbers in chunks.jsonl.gz (= rows of embeddings.f32), by seq."""
        try:
            return list(self._rows[(pool_doc, version)])
        except KeyError:
            raise PoolError(f"no passages for {pool_doc!r} version {version!r}") from None

    def vectors(self, rows: list[int]) -> np.ndarray:
        """The vectors of those rows, float32, shape (len(rows), DIMS)."""
        idx = np.asarray(rows, dtype=np.int64).reshape(-1)
        if idx.size and (idx.min() < 0 or idx.max() >= self.n_rows):
            raise PoolError(f"row outside 0..{self.n_rows - 1}")
        return np.array(self._emb[idx], dtype=np.float32).reshape(len(idx), DIMS)

    def texts(self, rows: list[int]) -> list[tuple[str, str]]:
        """(breadcrumb, content) of those rows, in the order asked. The texts are kept from the one parse of chunks.jsonl.gz whose
        bytes were hashed, as one list of tuples: for about 425k passages of about 1,200 characters, about 0.6 GB of memory (one
        byte per character for Latin-1 text, more for wider characters, plus about 150 bytes of object overhead per passage)."""
        idx = [int(r) for r in rows]
        if idx and (min(idx) < 0 or max(idx) >= self.n_rows):
            raise PoolError(f"row outside 0..{self.n_rows - 1}")
        return [self._texts[r] for r in idx]


def _unit_key(doc_id: str, unit: object) -> str:
    """A unit as compared with the pool's units: the string form of a string or integer unit. docflow's UNSET placeholder, None,
    booleans, floats and other values are refused."""
    if unit is UNSET:
        raise ValueError(f"template {doc_id!r}: unit is UNSET (a document with no unit of its own); pass its resolved unit")
    if not isinstance(unit, (str, int)) or isinstance(unit, bool):
        raise ValueError(f"template {doc_id!r}: unit {unit!r} is not a string or an integer")
    return str(unit)


Template = tuple  # (type, lang, current version, unit, topic key)


def _canonical(worlds: dict[str, dict[str, Template]]) -> tuple:
    """The worlds as a sorted tuple of ((world, document id), (type, lang, v, unit as a string, topic key as a tuple)), checked."""
    if not isinstance(worlds, dict) or not worlds:
        raise ValueError("worlds must be a non-empty dict {world: {document id: (type, lang, current version, unit, topic key)}}")
    out = []
    for world, templates in worlds.items():
        if not isinstance(world, str) or not isinstance(templates, dict):
            raise ValueError(f"world {world!r}: expected a string name and a dict of templates")
        for doc_id, t in templates.items():
            if not isinstance(doc_id, str):
                raise ValueError(f"world {world!r}: document id {doc_id!r} is not a string")
            if not isinstance(t, tuple) or len(t) != 5:
                raise ValueError(f"template {doc_id!r} in world {world!r}: expected (type, lang, current version, unit, topic key), "
                                 f"got {t!r}")
            doc_type, lang, v, unit, topic = t
            if not isinstance(doc_type, str) or not isinstance(lang, str):
                raise ValueError(f"template {doc_id!r} in world {world!r}: type {doc_type!r} and lang {lang!r} must be strings")
            unit = _unit_key(doc_id, unit)
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise ValueError(f"template {doc_id!r}: current version {v!r} is not an integer >= 1")
            key = _topic_tuple(topic)
            if key is None:
                raise ValueError(f"template {doc_id!r} in world {world!r}: topic {topic!r} is not a non-empty tuple of strings")
            if TOPIC_LENGTH.get(key[0]) != len(key) or key[1] != lang:
                raise ValueError(f"template {doc_id!r} in world {world!r}: topic {list(key)!r} is not a topic key of a kind in "
                                 f"{TOPIC_LENGTH} (kind: length) and of the template's lang {lang!r}")
            out.append(((world, doc_id), (doc_type, lang, v, unit, key)))
    return tuple(sorted(out))


def _allocation(worlds: dict[str, dict[str, Template]], pool: Pool) -> dict[tuple[str, str], tuple[str, ...]]:
    """(world, template id) -> its pool.k_max - 1 pool documents, sibling j at index j - 1, by the rule of the module docstring,
    over all worlds at once. Computed once per pool and set of worlds."""
    canon = _canonical(worlds)
    cached = pool._allocations.get(canon)
    if cached is not None:
        return cached
    classes: dict[tuple, dict[int, list[tuple[str, str]]]] = {}
    units: dict[tuple[str, str], str] = {}
    for t, (doc_type, lang, v, unit, topic) in canon:
        units[t] = unit
        classes.setdefault((doc_type, lang, topic), {}).setdefault(v, []).append(t)
    order = {doc_id: i for i, doc_id in enumerate(pool._order)}
    pool_by_group: dict[tuple, list[str]] = {}
    for doc_id in pool._order:
        pool_by_group.setdefault((*pool._group[doc_id], pool._topic[doc_id]), []).append(doc_id)
    out: dict[tuple[str, str], tuple[str, ...]] = {}
    slots_per = pool.k_max - 1
    for group in sorted(classes):
        candidates = sorted(pool_by_group.get(group, []), key=lambda d: (-pool._versions[d], order[d]))
        vclass = {t: v for v, ts in classes[group].items() for t in ts}
        assign: dict[tuple[tuple[str, str], int], str] = {}   # (template, j - 1) -> pool document
        owner: dict[str, tuple[tuple[str, str], int]] = {}   # pool document -> (template, j - 1)

        def augment(start, v_low):
            """The shortest augmenting path (breadth first, slots in the order reached, documents in candidate order) from the
            unassigned slot `start` to a free document; applied when found. Returns the free document taken, or None when there is
            no such path (then no assignment covers the slots assigned so far and `start`)."""
            parent = {start: None}
            queue = deque([start])
            unseen = [d for d in candidates if pool._versions[d] >= v_low]
            while queue:
                s = queue.popleft()
                own, vs = s[0][1], vclass[s[0]]
                keep: list[str] = []
                found = None
                for n, d in enumerate(unseen):
                    if pool._versions[d] < vs:
                        keep.extend(unseen[n:])
                        break
                    if pool._seed[d] == own:
                        keep.append(d)
                        continue
                    o = owner.get(d)
                    if o is None:
                        found = next((x for x in unseen[n:] if pool._unit[x] == units[s[0]] and x not in owner
                                      and pool._versions[x] >= vs and pool._seed[x] != own), d)
                        break
                    if o not in parent:
                        parent[o] = s
                        queue.append(o)
                if found is not None:
                    new = found
                    while s is not None:
                        old = assign.get(s)
                        assign[s] = new
                        owner[new] = s
                        s, new = parent[s], old
                    return found
                unseen = keep
            return None

        for v in sorted(classes[group], reverse=True):
            ids = classes[group][v]
            need = slots_per * len(ids)
            eligible = [d for d in candidates if d not in owner and pool._versions[d] >= v]
            if len(eligible) < need:
                raise PoolError(f"group (type={group[0]!r}, lang={group[1]!r}, topic={list(group[2])!r}) over all worlds, class {v}: "
                                f"needs {need} pool documents with at least {v} versions for x{pool.k_max} ({len(ids)} templates), "
                                f"{len(eligible)} available")
            index = {d: i for i, d in enumerate(eligible)}
            seeds = [pool._seed[d] for d in eligible]
            by_unit: dict[str, deque[int]] = {}
            for i, d in enumerate(eligible):
                by_unit.setdefault(pool._unit[d], deque()).append(i)
            used = [False] * len(eligible)
            first_free = 0
            for j in range(slots_per):
                for t in ids:
                    own = t[1]
                    i = None
                    same = by_unit.get(units[t])
                    while same and used[same[0]]:
                        same.popleft()
                    if same:
                        i = next((x for x in same if not used[x] and seeds[x] != own), None)
                    if i is None:
                        while first_free < len(eligible) and used[first_free]:
                            first_free += 1
                        i = next((x for x in range(first_free, len(eligible)) if not used[x] and seeds[x] != own), None)
                    if i is not None:
                        assign[(t, j)] = eligible[i]
                        owner[eligible[i]] = (t, j)
                    else:
                        found = augment((t, j), v)
                        if found is None:
                            raise PoolError(f"group (type={group[0]!r}, lang={group[1]!r}, topic={list(group[2])!r}) over all worlds, "
                                            f"class {v}: no assignment exists: template {own!r} of world {t[0]!r} and the slots "
                                            f"before it cannot all get a pool document whose seed is not their own template "
                                            f"(Hall's condition fails)")
                        i = index[found]
                    used[i] = True
        _unit_check(pool, group, candidates, assign, units, vclass)
        for t in vclass:
            out[t] = tuple(assign[(t, j)] for j in range(slots_per))
    if len(pool._allocations) >= 8:
        pool._allocations.clear()
    pool._allocations[canon] = out
    return out


def _unit_check(pool: Pool, group: tuple, candidates: list[str], assign: dict, units: dict, vclass: dict) -> None:
    """The check of same unit first on one group's final assignment: raises PoolError, naming the group, topic, class, world and
    template, when a sibling holds a document of another unit while an unused valid document of its template's unit is left.
    `candidates` is the group's documents in the eligible order; `assign` maps (template, j - 1) -> document; `units` and `vclass`
    give each template's unit and current version. The allocation never leaves such a sibling: a breach is a fault in it."""
    used = set(assign.values())
    for (t, j) in sorted(assign):
        held = assign[(t, j)]
        if pool._unit[held] == units[t]:
            continue
        spare = next((x for x in candidates if x not in used and pool._unit[x] == units[t] and pool._versions[x] >= vclass[t]
                      and pool._seed[x] != t[1]), None)
        if spare is not None:
            raise PoolError(f"group (type={group[0]!r}, lang={group[1]!r}, topic={list(group[2])!r}) over all worlds, class "
                            f"{vclass[t]}: same unit first is breached: template {t[1]!r} of world {t[0]!r} holds {held!r} "
                            f"(unit {pool._unit[held]!r}) as sibling {j + 1} while {spare!r} of its unit {units[t]!r} is unused")


def _check_k(k: int, pool: Pool) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= pool.k_max:
        raise ValueError(f"k must be an integer in 1..{pool.k_max} (the pool's k_max), got {k!r}")


def _world_siblings(templates: dict[str, Template], world: str, alloc: dict, k: int) -> list[Sibling]:
    out: list[Sibling] = []
    for j in range(1, k):
        for doc_id in sorted(templates):
            sib_id = f"{doc_id}+{j}"
            if sib_id in templates:
                raise ValueError(f"sibling id {sib_id!r} is already a world document id")
            out.append(Sibling(id=sib_id, template=doc_id, j=j, pool_doc=alloc[(world, doc_id)][j - 1],
                               versions=templates[doc_id][2]))
    return out


def siblings(worlds: dict[str, dict[str, Template]], pool: Pool, k: int, world: str) -> list[Sibling]:
    """The siblings of size x k of one world. `worlds` is EVERY world of the study: {world: {document id: (type, lang, current
    version, unit, topic key)}}; the pool documents are allocated once for all of them, for x pool.k_max, as the module docstring
    states, so a world's siblings do not depend on which world is asked for and the result for a smaller k is a prefix of the result
    for a larger one under the same order: j = 1 .. k-1, then template id. Raises PoolError if any class of any group is short (naming
    the group, its topic, the class, the need and the count) or a template is left with no document of another seed; k must be
    1 .. pool.k_max; `world` must be one of `worlds`."""
    _check_k(k, pool)
    if world not in worlds:
        raise ValueError(f"world {world!r} is not one of the worlds given ({sorted(worlds)})")
    alloc = _allocation(worlds, pool)
    return _world_siblings(worlds[world], world, alloc, k)


def siblings_all(worlds: dict[str, dict[str, Template]], pool: Pool, k: int) -> dict[str, list[Sibling]]:
    """{world: siblings(worlds, pool, k, world)} for every world, in sorted world order."""
    _check_k(k, pool)
    alloc = _allocation(worlds, pool)
    return {w: _world_siblings(worlds[w], w, alloc, k) for w in sorted(worlds)}


def allocation_digest(worlds: dict[str, dict[str, Template]], pool: Pool) -> str:
    """The sha256 (hex) of the whole allocation for these worlds and this pool: every (world, template id, the template's current
    version, its unit as a string, j, pool document id) for j = 1 .. pool.k_max - 1, sorted by (world, template id, j), together
    with k_max and the sha256 of every file named in the pool's MANIFEST.json, serialised as canonical JSON. Every study that uses
    this growth records the digest in its results, and results of several studies are combined only when their digests are equal:
    a combination with differing digests is refused."""
    alloc = _allocation(worlds, pool)
    held = dict(_canonical(worlds))
    rows = [[w, d, held[(w, d)][2], held[(w, d)][3], j, docs[j - 1]] for (w, d), docs in sorted(alloc.items())
            for j in range(1, pool.k_max)]
    files = sorted([name, sha] for name, sha in pool.manifest["files"].items())
    payload = json.dumps({"k_max": pool.k_max, "manifest_files": files, "allocation": rows}, ensure_ascii=False,
                         separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def unit_mismatch(sibs: list[Sibling], templates: dict[str, Template], pool: Pool) -> dict:
    """{"siblings": n, "unit_mismatched": m, "share": m / n (0.0 when n is 0)}: m counts the siblings whose pool document's unit
    differs from their template's unit, both compared as strings. `templates` is the world of `sibs`: document id -> (type, lang,
    current version, unit, topic key)."""
    n = len(sibs)
    m = sum(1 for s in sibs if pool._unit[s.pool_doc] != _unit_key(s.template, templates[s.template][3]))
    return {"siblings": n, "unit_mismatched": m, "share": m / n if n else 0.0}


def grown_rows(world_rows: list[tuple[str, int]], world_vectors: np.ndarray, sibs: list[Sibling], pool: Pool
               ) -> tuple[list[tuple[str, int]], np.ndarray]:
    """Every passage of the grown world as (document id, version) with its vector: the world's own rows first, in their order, then
    each sibling's versions 1 .. versions, each version's passages by seq. A sibling's rows carry the sibling id, not the pool id.
    Raises ValueError if a sibling id is already a world document id."""
    world_vectors = np.asarray(world_vectors)
    if world_vectors.shape != (len(world_rows), DIMS):
        raise ValueError(f"world_vectors has shape {world_vectors.shape}, expected ({len(world_rows)}, {DIMS})")
    world_ids = {doc for doc, _ in world_rows}
    rows: list[tuple[str, int]] = list(world_rows)
    pool_rows: list[int] = []
    for s in sibs:
        if s.id in world_ids:
            raise ValueError(f"sibling id {s.id!r} is already a world document id")
        if pool._versions.get(s.pool_doc, 0) < s.versions:
            raise PoolError(f"{s.id}: pool document {s.pool_doc!r} has fewer than {s.versions} versions")
        for version in range(1, s.versions + 1):
            r = pool.rows_of(s.pool_doc, version)
            rows.extend((s.id, version) for _ in r)
            pool_rows.extend(r)
    n_world = len(world_rows)
    vectors = np.empty((n_world + len(pool_rows), DIMS), dtype=np.float32)
    vectors[:n_world] = world_vectors
    for start in range(0, len(pool_rows), BLOCK):
        part = pool_rows[start:start + BLOCK]
        vectors[n_world + start:n_world + start + len(part)] = pool.vectors(part)
    return rows, vectors


def readable_at(visible: dict[str, int], sibs: list[Sibling]) -> dict[str, int]:
    """An asker's readable versions in the grown world: the world's own (document id -> version) and, for each sibling whose template
    is in `visible`, the same version under the sibling id. Siblings of templates the asker may not read are not readable.
    Raises ValueError if a sibling id is already a document id in `visible`. A sibling id that is a world document id the asker
    cannot read is not seen here; grown_rows refuses it, as siblings does for a template id."""
    out = dict(visible)
    for s in sibs:
        if s.id in visible:
            raise ValueError(f"sibling id {s.id!r} is already a world document id")
        if s.template in visible:
            out[s.id] = visible[s.template]
    return out


def unit_of_sibling(sibs: list[Sibling], unit_of: dict[str, object]) -> dict[str, object]:
    """Document id -> unit for the siblings: each sibling's unit is its template's."""
    return {s.id: unit_of[s.template] for s in sibs}


def _unit_rows(m: np.ndarray) -> np.ndarray:
    """Rows scaled to length 1; callers pass only rows of non-zero length."""
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def twin_guard(world_vectors: np.ndarray, gen_vectors: np.ndarray, near: float = 0.95) -> dict:
    """{"identical": number of generated vectors byte-identical to a world vector, "near_share": share of generated vectors whose cosine
    to their nearest world vector is >= near, "near": near}. The study stops when "identical" is not 0.
    Both sides are compared as float32. A NaN or inf on either side, or a zero generated vector, raises ValueError. A zero world vector has
    no cosine: it counts for "identical" (a zero generated vector is refused, so it never matches) and is left out of "near"."""
    world = np.ascontiguousarray(world_vectors, dtype="<f4")
    if world.ndim != 2 or np.ndim(gen_vectors) != 2 or np.shape(gen_vectors)[1] != world.shape[1]:
        raise ValueError(f"world {world.shape} and generated {np.shape(gen_vectors)} must be 2-D with the same width")
    if not np.isfinite(world).all():
        raise ValueError("world vectors hold NaN or inf")
    n_gen = np.shape(gen_vectors)[0]
    world_bytes = {row.tobytes() for row in world}
    world_unit = _unit_rows(world[np.linalg.norm(world, axis=1) > 0].astype(np.float32))
    identical = 0
    near_count = 0
    for start in range(0, n_gen, BLOCK):
        block = np.ascontiguousarray(gen_vectors[start:start + BLOCK], dtype="<f4")
        if not np.isfinite(block).all():
            raise ValueError(f"generated vectors {start}..{start + len(block) - 1} hold NaN or inf")
        if not (np.linalg.norm(block, axis=1) > 0).all():
            raise ValueError(f"generated vectors {start}..{start + len(block) - 1} hold a zero vector")
        identical += sum(row.tobytes() in world_bytes for row in block)
        if len(world_unit):
            best = (_unit_rows(block.astype(np.float32)) @ world_unit.T).max(axis=1)
            near_count += int((best >= near).sum())
    return {"identical": int(identical), "near_share": near_count / n_gen if n_gen else 0.0, "near": near}
