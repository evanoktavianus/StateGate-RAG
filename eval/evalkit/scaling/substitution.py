"""The substitution control: the original corpus (arm X) against the same corpus in which every document an asker may not read is
replaced by a generated document of the same kind (arm Y), so that what the asker may read is the same in both and only the passages
they may not read differ. A measure that changes between X and Y is moved by the generated documents themselves, not by what the
asker reads.

The replacement of a world document is its sibling 1 from the one allocation over every world (growth.siblings_all at x2): a
generated document of the template's group (type, language, topic key) and unit (same unit first, as growth allocates), read by
whoever reads the template, with the template's version count and so the same workflow and state. Its passages are the pool
document's versions 1 .. that count, each version's passages in the pool's order.

A document is replaced when the asker may read no version of it; a document of which they read one version keeps every version.
check() stops unless every replacement has its template's version count, no readable document is replaced, and the passages the
asker may read are the same in X and in Y (documents, versions and vectors, as a multiset).

Shared by the filtered-search study (strong_filter) and E5 at every size (e5_scale).
"""
from __future__ import annotations

import numpy as np

from evalkit.scaling import growth


class SubstitutionError(Exception):
    """A substitution that does not keep the asker's readable passages, or a document with no replacement."""


def first_siblings(templates: dict, pool) -> dict:
    """{world document id: its sibling 1} from the one allocation over every world's templates ({world: {document id: template}})."""
    return {s.template: s for xs in growth.siblings_all(templates, pool, 2).values() for s in xs if s.j == 1}


def hidden(documents, readable: dict) -> list:
    """The documents of which the asker may read no version, in the order given."""
    return [d for d in dict.fromkeys(documents) if d not in readable]


def sibling_passages(s, pool) -> list[tuple[str, int, int, int]]:
    """Every passage of a replacement as (sibling id, version, passage number, pool row): versions 1 .. s.versions of its pool
    document, each version's passages in the pool's order (growth.Pool.rows_of)."""
    return [(s.id, v, seq, r) for v in range(1, s.versions + 1) for seq, r in enumerate(pool.rows_of(s.pool_doc, v))]


def substituted(rows: list, vectors, readable: dict, first: dict, pool) -> tuple[list, np.ndarray, list]:
    """Arm Y's passages for one asker: `rows` ((document id, version) per passage, in order) with their `vectors`, every hidden
    document replaced, where its first passage stood, by every passage of its sibling 1 (`first`); returns the rows, their vectors
    and the siblings used, in order."""
    out_rows, out_vecs, used, done = [], [], [], set()
    vectors = np.asarray(vectors, dtype=np.float32)
    for (d, v), x in zip(rows, vectors):
        if d in readable:
            out_rows.append((d, v))
            out_vecs.append(x)
            continue
        if d in done:
            continue
        done.add(d)
        s = first.get(d)
        if s is None:
            raise SubstitutionError(f"{d} has no sibling 1 to replace it")
        used.append(s)
        ps = sibling_passages(s, pool)
        out_rows += [(sid, ver) for sid, ver, _, _ in ps]
        out_vecs += list(pool.vectors([r for _, _, _, r in ps])) if ps else []
    dims = vectors.shape[1] if vectors.ndim == 2 else 0
    return out_rows, np.asarray(out_vecs, dtype=np.float32).reshape(len(out_rows), dims), used


def readable_passages(rows: list, vectors, readable: dict) -> list:
    """The passages an asker may read, as sorted (document id, version, vector bytes)."""
    return sorted((d, v, np.asarray(x, dtype="<f4").tobytes()) for (d, v), x in zip(rows, vectors) if readable.get(d) == v)


def check(rows: list, vectors, rows_y: list, vectors_y, readable: dict, used: list, versions: dict) -> int:
    """Stops (SubstitutionError) unless every replacement has its template's version count (`versions`: document id -> current
    version), none replaces a document the asker may read, and the asker reads the same passages in X and in Y (a replacement is
    read only through its template, which the asker may not read). Returns the number of readable passages."""
    wrong = [s.id for s in used if s.versions != versions[s.template] or s.template in readable]
    if wrong:
        raise SubstitutionError(f"replacements {wrong[:3]} are not of their template's version count, or replace a readable document")
    x = readable_passages(rows, vectors, readable)
    if x != readable_passages(rows_y, vectors_y, growth.readable_at(readable, used)):
        raise SubstitutionError("the asker does not read the same passages in X and Y")
    return len(x)
