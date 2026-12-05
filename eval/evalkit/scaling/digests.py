"""The digests that tie the scaling studies on generated documents to one set of documents, vectors and pairs.

Every study that stores the generated repository records, at the top of its result file:

  allocation_digest       growth.allocation_digest: which pool document serves which sibling, and the pool's files
  pairs_digest            pairs_digest(): the (world, question id, asker) pairs of the committed sample, in WORLDS order, before any
                          part of them is taken
  vectors_digest_by_size  {"<k>": vectors_digest() of every stored passage at size x k}

vectors_digest() does not depend on the order a study stores its passages in: it hashes each passage as (document id, version,
place among that version's passages, its float32 vector) and sorts them by (document id, version, place). Two result files are
taken together only when their allocation and pairs digests are equal and every size both hold has one vectors digest; compare()
names each difference, and

    python -m evalkit.scaling.digests FILE FILE ...

stops on the first file that differs from the first, or that lacks a digest.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

KEYS = ("allocation_digest", "pairs_digest", "vectors_digest_by_size")


def pairs_digest(pair_world: list, pair_ids: list) -> str:
    """The sha256 of the pairs as canonical JSON: [[world, question id, asker], ...] in the order given."""
    if len(pair_world) != len(pair_ids):
        raise ValueError(f"{len(pair_world)} worlds for {len(pair_ids)} pairs")
    payload = json.dumps([[w, str(q), str(u)] for w, (q, u) in zip(pair_world, pair_ids)], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def vectors_digest(rows: list, vectors) -> str:
    """The sha256 of every passage (rows: (document id, version) in the order stored, one per vector): each passage numbered by its
    place among the passages of its (document, version) in that order, then sorted by (document id, version, place), and hashed as
    "doc|version|place|" in UTF-8 followed by its vector as little-endian float32."""
    vectors = np.asarray(vectors, dtype="<f4")
    if len(rows) != len(vectors):
        raise ValueError(f"{len(rows)} rows for {len(vectors)} vectors")
    seen: dict = {}
    keyed = []
    for n, (d, v) in enumerate(rows):
        place = seen.get((d, v), 0)
        seen[(d, v)] = place + 1
        keyed.append((str(d), int(v), place, n))
    keyed.sort()
    h = hashlib.sha256()
    for d, v, place, n in keyed:
        h.update(f"{d}|{v}|{place}|".encode("utf-8"))
        h.update(np.ascontiguousarray(vectors[n]).tobytes())
    return h.hexdigest()


def compare(a: dict, b: dict) -> list[str]:
    """Every difference between the digests of two result files, or what one of them lacks: the allocation and pairs digests, and
    the vectors digest of every size both hold (at least one size must be in both)."""
    out = []
    for key in ("allocation_digest", "pairs_digest"):
        if not a.get(key) or not b.get(key):
            out.append(f"{key} is missing")
        elif a[key] != b[key]:
            out.append(f"{key} differs: {a[key]} and {b[key]}")
    va, vb = a.get("vectors_digest_by_size") or {}, b.get("vectors_digest_by_size") or {}
    both = sorted(set(va) & set(vb), key=int)
    if not both:
        out.append(f"no size holds a vectors digest in both (sizes {sorted(va, key=int)} and {sorted(vb, key=int)})")
    out += [f"the vectors at size x{k} differ: {va[k]} and {vb[k]}" for k in both if va[k] != vb[k]]
    return out


def check(files: list[Path]) -> None:
    """Stops unless every file's digests agree with the first file's (compare)."""
    if len(files) < 2:
        sys.exit("digests: name at least two result files")
    first = json.loads(Path(files[0]).read_text())
    for f in files[1:]:
        bad = compare(first, json.loads(Path(f).read_text()))
        if bad:
            sys.exit(f"digests: {files[0]} and {f}: " + "; ".join(bad))
        print(f"digests: {f} agrees with {files[0]}")


if __name__ == "__main__":
    check([Path(x) for x in sys.argv[1:]])
