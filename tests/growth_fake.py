"""A small stand-in for evalkit.scaling.growth in the index study's tests: the functions of its interface, written from its docstrings,
over a pool held in memory (one passage per version). `install` puts them in place of the module's own."""
import numpy as np

from evalkit.scaling import growth


class FakePool:
    """`per_class` pool documents of each version class 1 .. `classes` and each unit of `units` (as docs.jsonl writes a unit); each
    version of a pool document holds one passage, whose vector is drawn from a seeded generator (dimension `dims`). `twin_of` maps a
    pool document id to a vector it must hold instead (a planted twin)."""

    def __init__(self, per_class=20, classes=3, dims=4, twin_of=None, units=("U0", "U1")):
        self.docs = {v: [f"g-{v}-{u}-{n:03d}" for u in units for n in range(per_class)] for v in range(1, classes + 1)}
        self.unit = {f"g-{v}-{u}-{n:03d}": u for v in range(1, classes + 1) for u in units for n in range(per_class)}
        self.versions = {d: v for v, ds in self.docs.items() for d in ds}
        self.rows = {}  # (pool doc, version) -> row
        for d in sorted(self.versions):
            for v in range(1, self.versions[d] + 1):
                self.rows[(d, v)] = len(self.rows)
        rng = np.random.default_rng(7)
        self.vecs = rng.standard_normal((len(self.rows), dims)).astype(np.float32)
        for d, x in (twin_of or {}).items():
            for v in range(1, self.versions[d] + 1):
                self.vecs[self.rows[(d, v)]] = x

    def by_class(self):
        return {v: list(ds) for v, ds in self.docs.items()}

    def units(self):
        return dict(self.unit)

    def rows_of(self, pool_doc, version):
        return [self.rows[(pool_doc, version)]]

    def vectors(self, rows):
        return self.vecs[rows]


def siblings(templates, pool, k):
    """Templates (type, lang, version, unit) of class v and unit u take the pool documents of class v and unit u, in order; a unit
    the pool does not hold (compared with ==, as growth compares them) takes those of the pool's first unit."""
    if not 1 <= k <= 60:
        raise ValueError(f"k must be an integer in 1..60, got {k!r}")
    by_class = pool.by_class()
    first = sorted(set(pool.units().values()))[0]
    of_cell = {}
    for d in sorted(templates):
        of_cell.setdefault((templates[d][2], templates[d][3]), []).append(d)
    out = []
    for j in range(1, k):
        for d in sorted(templates):
            v, u = templates[d][2], templates[d][3]
            same = [p for p in by_class.get(v, []) if pool.units()[p] == u]
            docs = same or [p for p in by_class.get(v, []) if pool.units()[p] == first]
            t = of_cell[(v, u)].index(d)
            place = (j - 1) * len(of_cell[(v, u)]) + t
            if place >= len(docs):
                raise growth.PoolError(f"class {v} has too few pool documents for x{k}")
            out.append(growth.Sibling(f"{d}+{j}", d, j, docs[place], v))
    return out


def grown_rows(world_rows, world_vectors, sibs, pool):
    rows, vecs = list(world_rows), [np.asarray(world_vectors, dtype=np.float32)]
    for s in sibs:
        for v in range(1, s.versions + 1):
            r = pool.rows_of(s.pool_doc, v)
            rows += [(s.id, v)] * len(r)
            vecs.append(pool.vectors(r))
    return rows, np.vstack(vecs)


def readable_at(visible, sibs):
    out = dict(visible)
    out.update({s.id: visible[s.template] for s in sibs if s.template in visible})
    return out


def unit_of_sibling(sibs, unit_of):
    return {s.id: unit_of[s.template] for s in sibs}


def unit_mismatch(sibs, templates, pool):
    m = sum(1 for s in sibs if pool.units()[s.pool_doc] != templates[s.template][3])
    return {"siblings": len(sibs), "unit_mismatched": m, "share": m / len(sibs) if sibs else 0.0}


def twin_guard(world_vectors, gen_vectors, near=0.95):
    world = {np.asarray(x, dtype=np.float32).tobytes() for x in world_vectors}
    identical = sum(1 for x in gen_vectors if np.asarray(x, dtype=np.float32).tobytes() in world)
    a = np.asarray(world_vectors, dtype=np.float64)
    b = np.asarray(gen_vectors, dtype=np.float64)
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    near_share = float(np.mean((b @ a.T).max(axis=1) >= near)) if len(b) else 0.0
    return {"identical": identical, "near_share": round(near_share, 4), "near": near}


def install(monkeypatch, pool=None):
    """Puts the fake functions in place of growth's; growth.Pool() returns `pool` (a FakePool by default)."""
    pool = pool or FakePool()
    monkeypatch.setattr(growth, "Pool", lambda *a, **k: pool)
    for name, fn in (("siblings", siblings), ("grown_rows", grown_rows), ("readable_at", readable_at),
                     ("unit_of_sibling", unit_of_sibling), ("twin_guard", twin_guard), ("unit_mismatch", unit_mismatch)):
        monkeypatch.setattr(growth, name, fn)
    return pool
