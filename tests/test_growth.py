import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from docflow.stores.documents import UNSET
from evalkit.scaling import growth
from evalkit.scaling.growth import DIMS, Pool, PoolError, Sibling

K_MAX = 60  # the k_max of the test pools unless a test says otherwise

AN_ID = ("policy_analysis", "id")
MEMO_ID = ("policy_memo", "id")
AN_EN = ("policy_analysis", "en")

# One topic per (type, lang) group in the tests that do not vary topics; the pool documents of a group carry it.
TOPIC = {AN_ID: ("analysis", "id", "dom", "objek"), MEMO_ID: ("memo", "id", "topik memo"), AN_EN: ("analysis", "en", "dom", "object"),
         ("report", "id"): ("analysis", "id", "dom", "laporan")}
SEED = "corpus-seed"  # the seed of the pool documents unless a test says otherwise: no template's id


def _t(group, v, unit, topic=None):
    """A template: (type, lang, current version, unit, topic key); the topic is the group's unless given."""
    return (*group, v, unit, TOPIC[group] if topic is None else topic)


def _sib(templates, pool, k):
    """The siblings of a study with one world."""
    return growth.siblings({"w": templates}, pool, k, "w")


# World templates: id -> (type, lang, current version, unit, topic).
# Group AN_ID: class 3 = [a4], class 2 = [a3], class 1 = [a1, a2]; MEMO_ID: class 2 = [b1]; AN_EN: class 1 = [c1].
# Every pool document and template here has unit "u", so the unit preference does not change the order.
TEMPLATES = {
    "a2": _t(AN_ID, 1, "u"), "a1": _t(AN_ID, 1, "u"), "a3": _t(AN_ID, 2, "u"), "a4": _t(AN_ID, 3, "u"),
    "b1": _t(MEMO_ID, 2, "u"),
    "c1": _t(AN_EN, 1, "u"),
}
M = K_MAX - 1

# Pool documents as (group, versions). AN_ID: 70 of 3 versions, 59 of 2, 120 of 1 (class 3 takes 59 three-version documents,
# class 2 the other 11 three-version and 48 two-version, class 1 the other 11 two-version and 107 one-version).
BIG_POOL = [(AN_ID, 3)] * 70 + [(AN_ID, 2)] * 59 + [(AN_ID, 1)] * 120 + [(MEMO_ID, 2)] * 59 + [(MEMO_ID, 3)] * 5 + [(AN_EN, 1)] * 59
SMALL_POOL = [(AN_ID, 1), (AN_ID, 2), (MEMO_ID, 1), (AN_ID, 3), (AN_EN, 2), (AN_ID, 1)]


def _unit(rng, n):
    v = rng.standard_normal((n, DIMS)).astype(np.float32)
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_pool(root, spec, seed=7, shuffle=True, units=None, k_max=K_MAX, topics=None, seeds=None):
    """A pool in `root`, documents in a seeded shuffled order (units, topics and seeds, when given, are per position after the
    shuffle); within each version the chunks are written in reverse seq order so that sorting by seq matters. A document's topic is
    its group's (TOPIC) and its seed SEED unless given."""
    rng = np.random.default_rng(seed)
    spec = list(spec)
    if shuffle:
        spec = [spec[i] for i in rng.permutation(len(spec))]
    root.mkdir(parents=True, exist_ok=True)
    docs, chunks = [], []
    units = units or ["u"] * len(spec)
    topics = topics or [TOPIC[g] for g, _ in spec]
    seeds = seeds or [SEED] * len(spec)
    for i, (((doc_type, lang), v), unit, topic, doc_seed) in enumerate(zip(spec, units, topics, seeds), 1):
        doc_id = f"g-{i:06d}"
        docs.append({"id": doc_id, "type": doc_type, "lang": lang, "unit": unit, "versions": v, "domain": "dom",
                     "topic": list(topic), "seed": doc_seed})
        for version in range(1, v + 1):
            for s in reversed(range(1 + (i + version) % 3)):
                chunks.append({"doc": doc_id, "version": version, "seq": s, "content": f"{doc_id} v{version} s{s}",
                               "breadcrumb": f"Bab {version} > Pasal {s}" if i % 2 else ""})
    (root / "docs.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs), encoding="utf-8")
    with gzip.open(root / "chunks.jsonl.gz", "wt", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    emb = _unit(rng, len(chunks))
    emb.astype("<f4").tofile(root / "embeddings.f32")
    write_manifest(root, k_max)
    return docs, chunks, emb


def write_manifest(root, k_max=None):
    """MANIFEST.json for the three files; k_max is kept from the existing manifest unless given."""
    if k_max is None:
        k_max = json.loads((root / "MANIFEST.json").read_text())["k_max"]
    files = {name: _sha(root / name) for name in ("docs.jsonl", "chunks.jsonl.gz", "embeddings.f32")}
    (root / "MANIFEST.json").write_text(json.dumps({"files": files, "model": "m", "dims": DIMS, "k_max": k_max,
                                                    "embedding_model": "openai/text-embedding-3-small"}), encoding="utf-8")


@pytest.fixture
def small(tmp_path):
    docs, chunks, emb = write_pool(tmp_path / "pool", SMALL_POOL)
    return Pool(tmp_path / "pool"), docs, chunks, emb


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    root = tmp_path_factory.mktemp("big") / "pool"
    docs, chunks, emb = write_pool(root, BIG_POOL, seed=3)
    return Pool(root), docs, chunks, emb


def _info(docs):
    return {d["id"]: ((d["type"], d["lang"]), d["versions"]) for d in docs}


# ---- Pool ----

def test_pool_loads(small):
    pool, docs, chunks, _ = small
    assert pool.n_rows == len(chunks)
    assert sum(len(v) for v in pool.by_class().values()) == len(docs)


def test_wrong_sha_is_refused(tmp_path):
    root = tmp_path / "pool"
    write_pool(root, SMALL_POOL)
    m = json.loads((root / "MANIFEST.json").read_text())
    m["files"]["chunks.jsonl.gz"] = "0" * 64
    (root / "MANIFEST.json").write_text(json.dumps(m))
    with pytest.raises(PoolError, match="sha256"):
        Pool(root)


@pytest.mark.parametrize("name", ["docs.jsonl", "chunks.jsonl.gz", "embeddings.f32"])
def test_changed_file_is_refused(tmp_path, name):
    root = tmp_path / "pool"
    write_pool(root, SMALL_POOL)
    data = bytearray((root / name).read_bytes())
    data[len(data) // 2] ^= 0x01
    (root / name).write_bytes(bytes(data))
    with pytest.raises(PoolError, match=f"{name}: sha256"):
        Pool(root)


@pytest.mark.parametrize("name", ["docs.jsonl", "chunks.jsonl.gz", "embeddings.f32", "MANIFEST.json"])
def test_missing_file_is_refused(tmp_path, name):
    root = tmp_path / "pool"
    write_pool(root, SMALL_POOL)
    (root / name).unlink()
    with pytest.raises(PoolError):
        Pool(root)


def test_embeddings_length_must_match_chunks(tmp_path):
    root = tmp_path / "pool"
    write_pool(root, SMALL_POOL)
    data = (root / "embeddings.f32").read_bytes()
    (root / "embeddings.f32").write_bytes(data[:-DIMS * 4])
    write_manifest(root)
    with pytest.raises(PoolError, match="bytes"):
        Pool(root)
    (root / "embeddings.f32").write_bytes(data + b"\0" * 4)
    write_manifest(root)
    with pytest.raises(PoolError, match="bytes"):
        Pool(root)


@pytest.mark.parametrize("field", ["type", "lang", "unit", "topic", "seed"])
def test_doc_without_type_lang_unit_topic_or_seed_is_refused(tmp_path, field):
    root = tmp_path / "pool"
    write_pool(root, SMALL_POOL)
    lines = (root / "docs.jsonl").read_text().splitlines()
    d = json.loads(lines[0])
    del d[field]
    lines[0] = json.dumps(d)
    (root / "docs.jsonl").write_text("\n".join(lines) + "\n")
    write_manifest(root)
    with pytest.raises(PoolError, match=field):
        Pool(root)


def test_by_class_in_pool_order(small):
    pool, docs, _, _ = small
    want = {}
    for d in docs:
        want.setdefault(d["versions"], []).append(d["id"])
    assert pool.by_class() == want


def test_rows_of_sorted_by_seq(small):
    pool, docs, chunks, _ = small
    multi = 0
    for d in docs:
        for version in range(1, d["versions"] + 1):
            rows = pool.rows_of(d["id"], version)
            assert rows
            assert all(chunks[r]["doc"] == d["id"] and chunks[r]["version"] == version for r in rows)
            assert [chunks[r]["seq"] for r in rows] == list(range(len(rows)))
            assert len(rows) == sum(1 for c in chunks if c["doc"] == d["id"] and c["version"] == version)
            if len(rows) > 1:
                multi += 1
                assert rows == sorted(rows, reverse=True)  # written in reverse seq order
    assert multi > 0


def test_vectors_shape_and_values(small):
    pool, _, _, emb = small
    rows = [3, 0, 5]
    got = pool.vectors(rows)
    assert got.dtype == np.float32 and got.shape == (3, DIMS)
    assert np.array_equal(got, emb[rows])
    assert pool.vectors([]).shape == (0, DIMS)


# ---- siblings ----

def _expected_lists(docs):
    """The class lists of the module docstring, written out for this pool."""
    ids = lambda g, v: [d["id"] for d in docs if (d["type"], d["lang"]) == g and d["versions"] == v]  # noqa: E731
    an3, an2, an1 = ids(AN_ID, 3), ids(AN_ID, 2), ids(AN_ID, 1)
    return {
        "a4": an3[:M],
        "a3": an3[M:] + an2[:M - len(an3[M:])],
        "a1": (an2[M - len(an3[M:]):] + an1)[:2 * M],
        "b1": ids(MEMO_ID, 3) + ids(MEMO_ID, 2)[:M - 5],
        "c1": ids(AN_EN, 1)[:M],
    }


def test_siblings_place_rule(big):
    pool, docs, _, _ = big
    lists = _expected_lists(docs)
    lists["a2"] = lists["a1"]
    position = {"a1": (0, 2), "a2": (1, 2), "a3": (0, 1), "a4": (0, 1), "b1": (0, 1), "c1": (0, 1)}
    sibs = _sib(TEMPLATES, pool, K_MAX)
    assert len(sibs) == M * len(TEMPLATES)
    assert [(s.j, s.template) for s in sibs] == [(j, t) for j in range(1, K_MAX) for t in sorted(TEMPLATES)]
    for s in sibs:
        t, n = position[s.template]
        assert s.id == f"{s.template}+{s.j}"
        assert s.versions == TEMPLATES[s.template][2]
        assert s.pool_doc == lists[s.template][(s.j - 1) * n + t]
    assert len({s.pool_doc for s in sibs}) == len(sibs)


def test_siblings_keep_type_and_lang(big):
    pool, docs, _, _ = big
    info = _info(docs)
    for s in _sib(TEMPLATES, pool, K_MAX):
        group = TEMPLATES[s.template][:2]
        assert info[s.pool_doc][0] == group
    # an analysis template never gets a memo; an "id" template never gets "en"
    for s in _sib(TEMPLATES, pool, K_MAX):
        if TEMPLATES[s.template][0] == "policy_analysis":
            assert info[s.pool_doc][0][0] != "policy_memo"
        if TEMPLATES[s.template][1] == "id":
            assert info[s.pool_doc][0][1] != "en"


def test_at_least_rule(big):
    pool, docs, chunks, _ = big
    info = _info(docs)
    sibs = _sib(TEMPLATES, pool, K_MAX)
    for s in sibs:
        assert info[s.pool_doc][1] >= s.versions
    longer = [s for s in sibs if TEMPLATES[s.template][2] == 1 and info[s.pool_doc][1] > 1]
    assert len(longer) == 11
    assert any(info[s.pool_doc][1] == 3 for s in sibs if s.template == "b1")
    rows, _ = growth.grown_rows([], np.zeros((0, DIMS), dtype=np.float32), longer, pool)
    assert {v for _, v in rows} == {1}
    assert len(rows) == sum(len(pool.rows_of(s.pool_doc, 1)) for s in longer)


@pytest.mark.parametrize("small_k,large_k", [(1, 2), (2, 10), (10, 30), (30, K_MAX), (2, K_MAX)])
def test_siblings_are_nested(big, small_k, large_k):
    pool, _, _, _ = big
    lo = _sib(TEMPLATES, pool, small_k)
    hi = _sib(TEMPLATES, pool, large_k)
    assert hi[:len(lo)] == lo
    key = {(s.template, s.j): s.pool_doc for s in hi}
    assert all(key[(s.template, s.j)] == s.pool_doc for s in lo)


def test_class_too_small_is_refused(big):
    pool, _, _, _ = big
    more = dict(TEMPLATES, c2=_t(AN_EN, 1, "u"))
    for k in (2, K_MAX):
        with pytest.raises(PoolError) as e:
            _sib(more, pool, k)
        msg = str(e.value)
        assert "'policy_analysis'" in msg and "'en'" in msg and "'object'" in msg and "class 1" in msg
        assert f"needs {2 * M}" in msg and f"{M} available" in msg
    with pytest.raises(PoolError, match=r"type='report'.*class 2: needs 59 .* 0 available"):
        _sib(dict(TEMPLATES, r1=_t(("report", "id"), 2, "u")), pool, 2)


def test_short_class_never_takes_fewer_versions(big):
    pool, _, _, _ = big
    # class 3 of AN_ID now needs 118 three-version documents; the pool has 70, and its two- and one-version documents do not count
    with pytest.raises(PoolError, match=r"lang='id', topic=\['analysis', 'id', 'dom', 'objek'\]\) over all worlds, "
                                        r"class 3: needs 118 .* 70 available"):
        _sib(dict(TEMPLATES, a5=_t(AN_ID, 3, "u")), pool, 2)


def test_k_limits(big):
    pool, _, _, _ = big
    assert _sib(TEMPLATES, pool, 1) == []
    with pytest.raises(ValueError):
        _sib(TEMPLATES, pool, K_MAX + 1)
    with pytest.raises(ValueError):
        _sib(TEMPLATES, pool, 0)


# ---- grown_rows ----

def _world(rng):
    rows = [("a1", 1), ("a1", 1), ("a3", 1), ("a3", 2), ("a4", 3)]
    return rows, _unit(rng, len(rows))


def test_grown_rows(big):
    pool, _, chunks, emb = big
    world_rows, world_vectors = _world(np.random.default_rng(1))
    before = world_vectors.copy()
    sibs = _sib(TEMPLATES, pool, 3)
    rows, vectors = growth.grown_rows(world_rows, world_vectors, sibs, pool)
    n = len(world_rows)
    assert rows[:n] == world_rows
    assert np.array_equal(vectors[:n], before) and np.array_equal(world_vectors, before)
    assert vectors.dtype == np.float32 and vectors.shape == (len(rows), DIMS)
    pos = n
    for s in sibs:
        for version in range(1, s.versions + 1):
            prow = pool.rows_of(s.pool_doc, version)
            assert rows[pos:pos + len(prow)] == [(s.id, version)] * len(prow)
            assert np.array_equal(vectors[pos:pos + len(prow)], emb[prow])
            assert [chunks[r]["seq"] for r in prow] == list(range(len(prow)))
            pos += len(prow)
    assert pos == len(rows)
    assert not any(doc.startswith("g-") for doc, _ in rows)


def test_grown_rows_blocks(big, monkeypatch):
    pool, _, _, _ = big
    world_rows, world_vectors = _world(np.random.default_rng(2))
    sibs = _sib(TEMPLATES, pool, 4)
    whole = growth.grown_rows(world_rows, world_vectors, sibs, pool)
    monkeypatch.setattr(growth, "BLOCK", 2)
    blocked = growth.grown_rows(world_rows, world_vectors, sibs, pool)
    assert whole[0] == blocked[0] and np.array_equal(whole[1], blocked[1])


def test_grown_rows_refuses_short_pool_doc(big):
    pool, _, _, _ = big
    world_rows, world_vectors = _world(np.random.default_rng(3))
    bad = Sibling(id="a4+1", template="a4", j=1, pool_doc=pool.by_class()[1][0], versions=3)
    with pytest.raises(PoolError, match="fewer than 3"):
        growth.grown_rows(world_rows, world_vectors, [bad], pool)


# ---- readable_at / unit_of_sibling ----

def _readable_ok(visible, sibs, got):
    for doc, v in visible.items():
        if got.get(doc) != v:
            return False
    for s in sibs:
        if s.template in visible:
            if got.get(s.id) != visible[s.template]:
                return False
        elif s.id in got:
            return False
    return set(got) == set(visible) | {s.id for s in sibs if s.template in visible}


def test_readable_at(big):
    pool, _, _, _ = big
    sibs = _sib(TEMPLATES, pool, 3)
    visible = {"a1": 1, "a3": 1, "a4": 2}  # a3 and a4 are visible at an older version
    got = growth.readable_at(visible, sibs)
    assert _readable_ok(visible, sibs, got)
    assert got["a3+1"] == 1 and got["a3+2"] == 1 and got["a4+2"] == 2
    for t in ("a2", "b1", "c1"):
        assert f"{t}+1" not in got and f"{t}+2" not in got
    assert {d: got[d] for d in visible} == visible
    assert visible == {"a1": 1, "a3": 1, "a4": 2}


def test_readable_check_catches_a_planted_leak(big):
    pool, _, _, _ = big
    sibs = _sib(TEMPLATES, pool, 3)
    visible = {"a1": 1, "a3": 1}
    good = growth.readable_at(visible, sibs)
    assert _readable_ok(visible, sibs, good)
    assert not _readable_ok(visible, sibs, dict(good, **{"a3+1": 2}))     # wrong version
    assert not _readable_ok(visible, sibs, dict(good, **{"b1+1": 2}))     # template not readable
    assert not _readable_ok(visible, sibs, {d: v for d, v in good.items() if d != "a1+2"})  # sibling missing


def test_unit_of_sibling(big):
    pool, _, _, _ = big
    sibs = _sib(TEMPLATES, pool, 3)
    unit_of = {d: f"unit-{d}" for d in TEMPLATES}
    got = growth.unit_of_sibling(sibs, unit_of)
    assert got == {s.id: unit_of[s.template] for s in sibs}
    assert got["b1+2"] == "unit-b1" and len(got) == len(sibs)


# ---- twin_guard ----

def test_twin_guard_counts_identical(monkeypatch):
    rng = np.random.default_rng(11)
    world = _unit(rng, 50)
    gen = _unit(rng, 30)
    gen[[3, 17, 29]] = world[[0, 10, 49]]
    monkeypatch.setattr(growth, "BLOCK", 7)
    got = growth.twin_guard(world, gen)
    assert got["identical"] == 3
    assert got["near_share"] == pytest.approx(3 / 30)
    assert got["near"] == 0.95


def test_twin_guard_almost_identical_is_not_identical():
    rng = np.random.default_rng(12)
    world = _unit(rng, 10)
    gen = world[:2].copy()
    gen[0, 0] = np.nextafter(gen[0, 0], np.float32(2))
    got = growth.twin_guard(world, gen)
    assert got["identical"] == 1
    assert got["near_share"] == 1.0


def test_twin_guard_near_share_uses_cosine():
    rng = np.random.default_rng(13)
    world = _unit(rng, 20)
    noise = _unit(rng, 6)
    cos = [0.99, 0.97, 0.951, 0.949, 0.9, 0.5]
    gen = np.empty((6, DIMS), dtype=np.float32)
    for i, c in enumerate(cos):
        w = world[i].astype(np.float64)
        n = noise[i] - (noise[i] @ w) * w
        n /= np.linalg.norm(n)
        gen[i] = c * w + np.sqrt(1 - c * c) * n  # cosine c to world[i]
    scaled_world = world * np.float32(7.0)
    scaled_gen = gen * np.array([[0.01], [3], [50], [0.2], [9], [1]], dtype=np.float32)
    halved_gen = gen * np.float32(0.5)  # a dot product would put every one of these below 0.95
    for w, g in ((world, gen), (scaled_world, scaled_gen), (world, halved_gen)):
        got = growth.twin_guard(w, g, near=0.95)
        assert got["identical"] == 0
        assert got["near_share"] == pytest.approx(3 / 6)
    assert growth.twin_guard(world, gen, near=0.9)["near_share"] == pytest.approx(5 / 6)


def test_twin_guard_blocks_agree(monkeypatch):
    rng = np.random.default_rng(14)
    world = _unit(rng, 40)
    gen = np.vstack([_unit(rng, 25), world[5:9] * np.float32(2.0), world[20:22]])
    whole = growth.twin_guard(world, gen)
    monkeypatch.setattr(growth, "BLOCK", 3)
    assert growth.twin_guard(world, gen) == whole
    assert whole["identical"] == 2 and whole["near_share"] == pytest.approx(6 / 31)


def test_twin_guard_empty():
    world = _unit(np.random.default_rng(15), 4)
    got = growth.twin_guard(world, np.zeros((0, DIMS), dtype=np.float32))
    assert got == {"identical": 0, "near_share": 0.0, "near": 0.95}


# ---- unit preference ----

UNITS_OF_TEMPLATES = {"a1": "u1", "a2": "u2", "a3": "u1", "a4": "u3", "b1": "u2", "c1": "u9"}
MIXED_TEMPLATES = {d: (*t[:3], UNITS_OF_TEMPLATES[d], t[4]) for d, t in TEMPLATES.items()}


@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    root = tmp_path_factory.mktemp("mixed") / "pool"
    units = [str(u) for u in np.random.default_rng(5).choice(["u1", "u2", "u3"], size=len(BIG_POOL))]
    docs, _, _ = write_pool(root, BIG_POOL, seed=4, units=units)
    return Pool(root), docs


def _reference(worlds, docs, k_max=K_MAX):
    """The allocation rule of the module docstring, by plain scanning over all worlds: (world, template id) -> its pool documents
    for j = 1 .. k_max - 1."""
    templates = {(w, d): t for w, ts in worlds.items() for d, t in ts.items()}
    group_of = lambda t: (t[0], t[1], tuple(t[4]))  # noqa: E731
    out = {}
    for group in sorted({group_of(t) for t in templates.values()}):
        pool = sorted([d for d in docs if (d["type"], d["lang"], tuple(d["topic"])) == group],
                      key=lambda d: (-d["versions"], docs.index(d)))
        taken = set()
        for v in sorted({t[2] for t in templates.values() if group_of(t) == group}, reverse=True):
            ids = sorted(key for key, t in templates.items() if group_of(t) == group and t[2] == v)
            for key in ids:
                out[key] = []
            for _ in range(1, k_max):
                for key in ids:
                    free = [d for d in pool if d["id"] not in taken and d["versions"] >= v and d["seed"] != key[1]]
                    same = [d for d in free if str(d["unit"]) == str(templates[key][3])]
                    pick = (same or free)[0]["id"]
                    taken.add(pick)
                    out[key].append(pick)
    return out


def test_allocation_matches_the_stated_rule(mixed):
    pool, docs = mixed
    ref = _reference({"w": MIXED_TEMPLATES}, docs)
    sibs = _sib(MIXED_TEMPLATES, pool, K_MAX)
    assert {(s.template, s.j): s.pool_doc for s in sibs} == {(t, j): ref[("w", t)][j - 1] for _, t in ref for j in range(1, K_MAX)}


def test_same_unit_preferred_when_available(mixed):
    pool, docs = mixed
    unit = {d["id"]: d["unit"] for d in docs}
    sibs = _sib(MIXED_TEMPLATES, pool, K_MAX)
    # c1 has unit u9, which no pool document has: every one of its siblings is a fallback
    assert all(unit[s.pool_doc] != "u9" for s in sibs if s.template == "c1")
    # the first sibling of every other template keeps its unit (each group has documents of every unit)
    for t in ("a1", "a2", "a3", "a4", "b1"):
        assert unit[next(s for s in sibs if s.template == t).pool_doc] == UNITS_OF_TEMPLATES[t]
    got = growth.unit_mismatch(sibs, MIXED_TEMPLATES, pool)
    want = sum(unit[s.pool_doc] != UNITS_OF_TEMPLATES[s.template] for s in sibs)
    assert got == {"siblings": len(sibs), "unit_mismatched": want, "share": want / len(sibs)}
    assert got["unit_mismatched"] >= M


def test_unit_preference_by_hand(tmp_path):
    # x (unit A) and y (unit B), class 1: 59 B documents come first in pool order, then 59 A documents
    root = tmp_path / "pool"
    docs, _, _ = write_pool(root, [(AN_ID, 1)] * (2 * M), shuffle=False, units=["B"] * M + ["A"] * M)
    pool = Pool(root)
    templates = {"x": _t(AN_ID, 1, "A"), "y": _t(AN_ID, 1, "B")}
    sibs = _sib(templates, pool, K_MAX)
    ids = [d["id"] for d in docs]
    assert [s.pool_doc for s in sibs if s.template == "x"] == ids[M:]
    assert [s.pool_doc for s in sibs if s.template == "y"] == ids[:M]
    assert growth.unit_mismatch(sibs, templates, pool) == {"siblings": 2 * M, "unit_mismatched": 0, "share": 0.0}


def test_fallback_when_a_unit_runs_out(tmp_path):
    # 100 A documents, then 18 B documents; y (unit B) runs out of B after j = 18 and then takes the first free document
    root = tmp_path / "pool"
    docs, _, _ = write_pool(root, [(AN_ID, 1)] * 118, shuffle=False, units=["A"] * 100 + ["B"] * 18)
    pool = Pool(root)
    ids = [d["id"] for d in docs]
    a, b = ids[:100], ids[100:]
    templates = {"x": _t(AN_ID, 1, "A"), "y": _t(AN_ID, 1, "B")}
    sibs = _sib(templates, pool, K_MAX)
    x = [s.pool_doc for s in sibs if s.template == "x"]
    y = [s.pool_doc for s in sibs if s.template == "y"]
    assert y[:18] == b
    assert x[:19] == a[:19]
    assert y[18:] == a[19::2][:41] and x[19:] == a[20::2][:40]
    assert sorted(x + y) == sorted(ids)
    for k, mismatched in ((19, 0), (20, 1), (K_MAX, 41)):
        got = growth.unit_mismatch(_sib(templates, pool, k), templates, pool)
        assert got == {"siblings": 2 * (k - 1), "unit_mismatched": mismatched, "share": mismatched / (2 * (k - 1))}


@pytest.mark.parametrize("small_k,large_k", [(2, 10), (10, 30), (30, K_MAX)])
def test_unit_allocation_nests(mixed, small_k, large_k):
    pool, _ = mixed
    lo = _sib(MIXED_TEMPLATES, pool, small_k)
    hi = _sib(MIXED_TEMPLATES, pool, large_k)
    assert hi[:len(lo)] == lo


def test_unit_allocation_is_deterministic(mixed):
    pool, _ = mixed
    first = _sib(MIXED_TEMPLATES, pool, K_MAX)
    again = _sib(MIXED_TEMPLATES, pool, K_MAX)
    reordered = _sib(dict(reversed(list(MIXED_TEMPLATES.items()))), pool, K_MAX)
    assert first == again == reordered


def test_unit_mismatch_empty(mixed):
    pool, _ = mixed
    assert growth.unit_mismatch([], MIXED_TEMPLATES, pool) == {"siblings": 0, "unit_mismatched": 0, "share": 0.0}


# ---- refusals on load ----

def _edit_docs(root, change):
    docs = [json.loads(line) for line in (root / "docs.jsonl").read_text().splitlines()]
    docs = change(docs) or docs
    (root / "docs.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
    write_manifest(root)


def _edit_chunks(root, change):
    with gzip.open(root / "chunks.jsonl.gz", "rt", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    chunks = change(chunks) or chunks
    with gzip.open(root / "chunks.jsonl.gz", "wt", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    write_manifest(root)


def _edit_manifest(root, change):
    m = json.loads((root / "MANIFEST.json").read_text())
    change(m)
    (root / "MANIFEST.json").write_text(json.dumps(m))


@pytest.fixture
def pool_dir(tmp_path):
    root = tmp_path / "pool"
    docs, chunks, emb = write_pool(root, SMALL_POOL)
    return root, docs, chunks, emb


@pytest.mark.parametrize("name", ["docs.jsonl", "chunks.jsonl.gz", "embeddings.f32"])
def test_manifest_missing_a_pool_file_is_refused(pool_dir, name):
    root = pool_dir[0]
    _edit_manifest(root, lambda m: m["files"].pop(name))
    with pytest.raises(PoolError, match=f"does not name {name}"):
        Pool(root)


@pytest.mark.parametrize("dims", [1024, "1536", 1536.0, None])
def test_wrong_dims_is_refused(pool_dir, dims):
    root = pool_dir[0]
    _edit_manifest(root, lambda m: m.update(dims=dims))
    with pytest.raises(PoolError, match="dims"):
        Pool(root)


@pytest.mark.parametrize("model", ["openai/text-embedding-ada-002", "openai/text-embedding-3-large", "text-embedding-3-small",
                                   "openai/text-embedding-3-small-v2", None])
def test_other_embedding_model_is_refused(pool_dir, model):
    # same 1,536 dims, other model
    root = pool_dir[0]
    _edit_manifest(root, lambda m: m.update(embedding_model=model))
    with pytest.raises(PoolError, match="embedding_model"):
        Pool(root)


def test_extra_manifest_file_is_checked(pool_dir):
    root = pool_dir[0]
    (root / "notes.txt").write_text("generation notes\n")
    _edit_manifest(root, lambda m: m["files"].update({"notes.txt": "0" * 64}))
    with pytest.raises(PoolError, match="notes.txt: sha256"):
        Pool(root)
    _edit_manifest(root, lambda m: m["files"].update({"notes.txt": _sha(root / "notes.txt")}))
    Pool(root)
    (root / "notes.txt").unlink()
    with pytest.raises(PoolError, match="missing pool file notes.txt"):
        Pool(root)


def test_chunk_version_above_the_doc_is_refused(pool_dir):
    root, docs, _, _ = pool_dir
    versions = {d["id"]: d["versions"] for d in docs}

    def change(chunks):
        chunks[0]["version"] = versions[chunks[0]["doc"]] + 1
    _edit_chunks(root, change)
    with pytest.raises(PoolError, match="line 1: version .* outside 1.."):
        Pool(root)


def test_version_without_passages_is_refused(pool_dir):
    root, docs, _, _ = pool_dir
    doc = next(d for d in docs if d["versions"] >= 2)
    _edit_chunks(root, lambda chunks: [c for c in chunks if not (c["doc"] == doc["id"] and c["version"] == 2)])
    with pytest.raises(PoolError, match=f"no passages for {doc['id']} version 2"):
        Pool(root)


def _multi(chunks):
    """The index of the first chunk of a version with at least two passages."""
    count = {}
    for c in chunks:
        count[(c["doc"], c["version"])] = count.get((c["doc"], c["version"]), 0) + 1
    return next(i for i, c in enumerate(chunks) if count[(c["doc"], c["version"])] >= 2)


def test_duplicate_seq_is_refused(pool_dir):
    root, _, chunks, _ = pool_dir
    i = _multi(chunks)

    def change(cs):
        other = next(c for c in cs if (c["doc"], c["version"]) == (cs[i]["doc"], cs[i]["version"]) and c is not cs[i])
        cs[i]["seq"] = other["seq"]
    _edit_chunks(root, change)
    with pytest.raises(PoolError, match="duplicate seq"):
        Pool(root)


def test_seq_gap_is_refused(pool_dir):
    root, _, chunks, _ = pool_dir
    i = _multi(chunks)

    def change(cs):
        cs[i]["seq"] = 7
    _edit_chunks(root, change)
    with pytest.raises(PoolError, match=r"are not 0\.\."):
        Pool(root)


def test_duplicate_doc_id_is_refused(pool_dir):
    root = pool_dir[0]

    def change(docs):
        docs[1]["id"] = docs[0]["id"]
    _edit_docs(root, change)
    with pytest.raises(PoolError, match="line 2: duplicate id"):
        Pool(root)


@pytest.mark.parametrize("doc", ["g-999999", 5, ["g-000001"]])
def test_unknown_doc_is_refused(pool_dir, doc):
    root = pool_dir[0]

    def change(chunks):
        chunks[0]["doc"] = doc
    _edit_chunks(root, change)
    with pytest.raises(PoolError, match="line 1: unknown doc"):
        Pool(root)


@pytest.mark.parametrize("unit", [None, True, [1], 1.5, {"u": 1}])
def test_bad_unit_type_is_refused(pool_dir, unit):
    root = pool_dir[0]

    def change(docs):
        docs[0]["unit"] = unit
    _edit_docs(root, change)
    with pytest.raises(PoolError, match="line 1: unit"):
        Pool(root)


def test_boolean_versions_are_refused(pool_dir):
    root = pool_dir[0]

    def change(docs):
        docs[0]["versions"] = True
    _edit_docs(root, change)
    with pytest.raises(PoolError, match="line 1: bad id or versions"):
        Pool(root)


@pytest.mark.parametrize("field,value,message", [("version", True, "version True is not an integer"),
                                                 ("seq", False, "seq False is not an integer"),
                                                 ("seq", True, "seq True is not an integer")])
def test_boolean_version_or_seq_is_refused(pool_dir, field, value, message):
    root = pool_dir[0]

    def change(chunks):
        i = next(i for i, c in enumerate(chunks) if c[field] == int(value))
        chunks[i][field] = value
    _edit_chunks(root, change)
    with pytest.raises(PoolError, match=message):
        Pool(root)


@pytest.mark.parametrize("name,line,message", [("docs.jsonl", "[1, 2]", "docs.jsonl line 1: not an object"),
                                               ("docs.jsonl", "null", "docs.jsonl line 1: not an object"),
                                               ("chunks.jsonl.gz", "[1]", "chunks.jsonl.gz line 1: not an object"),
                                               ("chunks.jsonl.gz", "", "chunks.jsonl.gz line 1: not an object")])
def test_line_that_is_not_an_object_is_refused(pool_dir, name, line, message):
    root = pool_dir[0]
    if name == "docs.jsonl":
        lines = (root / name).read_text().splitlines()
        lines[0] = line
        (root / name).write_text("\n".join(lines) + "\n")
    else:
        with gzip.open(root / name, "rt", encoding="utf-8") as f:
            lines = f.read().splitlines()
        lines[0] = line
        with gzip.open(root / name, "wt", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    write_manifest(root)
    with pytest.raises(PoolError, match=message):
        Pool(root)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_embedding_is_refused(pool_dir, value):
    root, _, chunks, emb = pool_dir
    bad = emb.copy()
    bad[len(chunks) - 1, 17] = value
    bad.astype("<f4").tofile(root / "embeddings.f32")
    write_manifest(root)
    with pytest.raises(PoolError, match=f"row {len(chunks) - 1} is not finite"):
        Pool(root)


@pytest.mark.parametrize("rows", [[-1], [0, -3], [10 ** 6]])
def test_vectors_row_outside_is_refused(small, rows):
    pool = small[0]
    with pytest.raises(PoolError, match="row outside"):
        pool.vectors(rows)


# ---- refusals in the module functions ----

def test_world_vector_shape_is_refused(big):
    pool = big[0]
    world_rows, world_vectors = _world(np.random.default_rng(6))
    for bad in (world_vectors[:-1], world_vectors[:, :100], world_vectors.reshape(-1)):
        with pytest.raises(ValueError, match="world_vectors has shape"):
            growth.grown_rows(world_rows, bad, [], pool)


@pytest.mark.parametrize("version", [0, -1, True, "2", 1.0])
def test_bad_template_version_is_refused(big, version):
    pool = big[0]
    with pytest.raises(ValueError, match="current version"):
        _sib(dict(TEMPLATES, a1=_t(AN_ID, version, "u")), pool, 2)


@pytest.mark.parametrize("unit", [None, False])
def test_template_without_a_unit_is_refused(big, unit):
    pool = big[0]
    with pytest.raises(ValueError, match="unit"):
        _sib(dict(TEMPLATES, a1=_t(AN_ID, 1, unit)), pool, 2)


def test_units_compare_as_strings(tmp_path):
    root = tmp_path / "pool"
    write_pool(root, [(AN_ID, 1)] * (2 * M), shuffle=False, units=[3] * M + [4] * M)
    pool = Pool(root)
    for unit_x, unit_y in ((3, 4), ("3", "4"), (3, "4")):
        templates = {"x": _t(AN_ID, 1, unit_x), "y": _t(AN_ID, 1, unit_y)}
        sibs = _sib(templates, pool, K_MAX)
        assert growth.unit_mismatch(sibs, templates, pool)["unit_mismatched"] == 0
        assert [s.pool_doc for s in sibs if s.template == "y"] == [f"g-{i:06d}" for i in range(M + 1, 2 * M + 1)]


def test_sibling_id_clash_is_refused(big):
    pool = big[0]
    clash = {"a": _t(AN_ID, 1, "u"), "a+1": _t(AN_ID, 1, "u")}
    assert _sib(clash, pool, 1) == []
    with pytest.raises(ValueError, match="'a\\+1' is already a world document id"):
        _sib(clash, pool, 2)
    # the siblings of a subset of the world, then a world that holds "a+1"
    sibs = _sib({"a": _t(AN_ID, 1, "u")}, pool, 2)
    with pytest.raises(ValueError, match="already a world document id"):
        growth.readable_at({"a": 1, "a+1": 1}, sibs)
    with pytest.raises(ValueError, match="already a world document id"):
        growth.readable_at({"a+1": 1}, sibs)
    rows = [("a", 1), ("a+1", 1)]
    with pytest.raises(ValueError, match="already a world document id"):
        growth.grown_rows(rows, np.zeros((2, DIMS), dtype=np.float32), sibs, pool)


# ---- more on siblings and units ----

@pytest.mark.parametrize("which", ["uniform", "mixed"])
def test_every_size_is_the_x60_set_cut_at_j(big, mixed, which):
    pool, templates = (big[0], TEMPLATES) if which == "uniform" else (mixed[0], MIXED_TEMPLATES)
    full = _sib(templates, pool, K_MAX)
    for k in range(1, K_MAX + 1):
        assert _sib(templates, pool, k) == [s for s in full if s.j < k]


def test_fallback_takes_the_first_free_document_of_any_unit(tmp_path):
    # units alternate A, C in pool order; y (unit B) has no document of its unit and takes the first free one each time: every C
    root = tmp_path / "pool"
    docs, _, _ = write_pool(root, [(AN_ID, 1)] * (2 * M), shuffle=False, units=["A", "C"] * M)
    pool = Pool(root)
    ids = [d["id"] for d in docs]
    templates = {"x": _t(AN_ID, 1, "A"), "y": _t(AN_ID, 1, "B")}
    sibs = _sib(templates, pool, K_MAX)
    assert [s.pool_doc for s in sibs if s.template == "x"] == ids[0::2]
    assert [s.pool_doc for s in sibs if s.template == "y"] == ids[1::2]


def test_unit_of_sibling_ignores_the_pool_documents_unit(big):
    pool = big[0]
    sibs = _sib(TEMPLATES, pool, 3)
    unit_of = {d: f"unit-{d}" for d in TEMPLATES}
    unit_of.update({s.pool_doc: "pool-unit" for s in sibs})
    assert growth.unit_of_sibling(sibs, unit_of) == {s.id: f"unit-{s.template}" for s in sibs}


# ---- twin_guard edges ----

def test_twin_guard_counts_copies_of_unnormalised_world_vectors():
    rng = np.random.default_rng(16)
    world = _unit(rng, 12) * np.float32(7.0)
    gen = np.vstack([world[[1, 4, 9]], _unit(rng, 5)])
    got = growth.twin_guard(world, gen)
    assert got["identical"] == 3 and got["near_share"] == pytest.approx(3 / 8)


def test_twin_guard_threshold_is_inclusive():
    e1 = np.zeros((1, DIMS), dtype=np.float32)
    e1[0, 0] = 1.0
    e2 = np.zeros((1, DIMS), dtype=np.float32)
    e2[0, 1] = 1.0
    assert growth.twin_guard(e1, e1 * np.float32(2.0), near=1.0)["near_share"] == 1.0
    assert growth.twin_guard(e1, e2, near=0.0)["near_share"] == 1.0
    assert growth.twin_guard(e1, -e1, near=0.0)["near_share"] == 0.0


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("side", ["world", "generated"])
def test_twin_guard_refuses_non_finite(side, value):
    rng = np.random.default_rng(17)
    world, gen = _unit(rng, 5), _unit(rng, 5)
    (world if side == "world" else gen)[2, 3] = value
    with pytest.raises(ValueError, match="NaN or inf"):
        growth.twin_guard(world, gen)


def test_twin_guard_refuses_a_zero_generated_vector(monkeypatch):
    rng = np.random.default_rng(18)
    world, gen = _unit(rng, 5), _unit(rng, 9)
    gen[8] = 0.0
    monkeypatch.setattr(growth, "BLOCK", 4)
    with pytest.raises(ValueError, match="zero vector"):
        growth.twin_guard(world, gen)


def test_twin_guard_leaves_zero_world_vectors_out_of_near():
    rng = np.random.default_rng(19)
    gen = _unit(rng, 4)
    zero_world = np.zeros((3, DIMS), dtype=np.float32)
    got = growth.twin_guard(zero_world, gen, near=-1.0)
    assert got == {"identical": 0, "near_share": 0.0, "near": -1.0}
    world = np.vstack([zero_world, gen[:1] * np.float32(3.0)])
    got = growth.twin_guard(world, gen, near=0.99)
    assert got["identical"] == 0 and got["near_share"] == pytest.approx(1 / 4)


def test_only_the_world_model_at_the_world_dims_loads(pool_dir):
    root = pool_dir[0]
    for model, dims in (("openai/text-embedding-ada-002", 1536), ("openai/text-embedding-3-large", 1536),
                        ("openai/text-embedding-3-small", 1024)):
        _edit_manifest(root, lambda m: m.update(embedding_model=model, dims=dims))
        with pytest.raises(PoolError, match="embedding_model|dims"):
            Pool(root)
    _edit_manifest(root, lambda m: m.update(embedding_model=growth.WORLD_EMBEDDING_MODEL, dims=DIMS))
    Pool(root)


@pytest.mark.parametrize("damage", ["garbage", "truncated", "trailing"])
def test_corrupt_gzip_is_a_pool_error(pool_dir, damage):
    root = pool_dir[0]
    data = (root / "chunks.jsonl.gz").read_bytes()
    bad = {"garbage": b"this is not gzip\n" * 50, "truncated": data[:len(data) // 2], "trailing": data + b"not gzip"}[damage]
    (root / "chunks.jsonl.gz").write_bytes(bad)
    write_manifest(root)
    with pytest.raises(PoolError, match="chunks.jsonl.gz is not gzip-compressed UTF-8"):
        Pool(root)


def test_tampered_file_that_also_fails_to_parse_is_reported_by_sha(pool_dir):
    root = pool_dir[0]
    (root / "docs.jsonl").write_text("{broken\n")
    with pytest.raises(PoolError, match="docs.jsonl: sha256"):
        Pool(root)


def test_non_finite_at_the_end_of_a_full_block_is_refused(pool_dir, monkeypatch):
    root, _, chunks, emb = pool_dir
    assert len(chunks) >= 6
    bad = emb.copy()
    bad[3, 0] = np.nan  # the last row of the second block of 2
    bad.astype("<f4").tofile(root / "embeddings.f32")
    write_manifest(root)
    monkeypatch.setattr(growth, "BLOCK", 2)
    with pytest.raises(PoolError, match="row 3 is not finite"):
        Pool(root)


@pytest.mark.parametrize("name", ["docs.jsonl", "chunks.jsonl.gz", "embeddings.f32"])
def test_file_replaced_right_after_hashing_does_not_reach_the_pool(tmp_path, monkeypatch, name):
    root = tmp_path / "pool"
    docs, chunks, emb = write_pool(root, SMALL_POOL)
    other = tmp_path / "other"
    write_pool(other, [(MEMO_ID, 2)] * 4 + [(AN_EN, 1)] * 3, seed=99)
    assert (other / name).read_bytes() != (root / name).read_bytes()
    replaced = []
    real_digest = growth._digest

    def digest_then_replace(path, h):
        d = real_digest(path, h)
        if Path(path).name == name and not replaced:
            tmp = Path(path).with_name(name + ".new")
            tmp.write_bytes((other / name).read_bytes())
            os.replace(tmp, path)
            replaced.append(name)
        return d
    monkeypatch.setattr(growth, "_digest", digest_then_replace)
    pool = Pool(root)
    assert replaced == [name]
    assert (root / name).read_bytes() == (other / name).read_bytes()
    want = {}
    for d in docs:
        want.setdefault(d["versions"], []).append(d["id"])
    assert pool.by_class() == want
    assert pool._group == {d["id"]: (d["type"], d["lang"]) for d in docs}
    assert pool.n_rows == len(chunks)
    for d in docs:
        for version in range(1, d["versions"] + 1):
            assert pool.rows_of(d["id"], version) == sorted(
                (i for i, c in enumerate(chunks) if c["doc"] == d["id"] and c["version"] == version), key=lambda i: chunks[i]["seq"])
    assert np.array_equal(pool.vectors(list(range(len(chunks)))), emb)
    assert pool.texts(list(range(len(chunks)))) == [(c["breadcrumb"], c["content"]) for c in chunks]


@pytest.mark.parametrize("unit", [UNSET, 1.5, None, True, ("u",)])
def test_template_unit_must_be_a_string_or_an_integer(big, unit):
    pool = big[0]
    with pytest.raises(ValueError, match="UNSET" if unit is UNSET else "not a string or an integer"):
        _sib(dict(TEMPLATES, a1=_t(AN_ID, 1, unit)), pool, 2)


@pytest.mark.parametrize("name", ["docs.jsonl", "chunks.jsonl.gz"])
def test_valid_but_changed_file_is_refused(pool_dir, name):
    # the file still parses; only the sha256 can tell
    root = pool_dir[0]
    if name == "docs.jsonl":
        docs = [json.loads(line) for line in (root / name).read_text().splitlines()]
        docs[0]["topic"] = "another topic"
        (root / name).write_text("".join(json.dumps(d) + "\n" for d in docs))
    else:
        with gzip.open(root / name, "rt", encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f]
        chunks[0]["content"] = "other text"
        with gzip.open(root / name, "wt", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c) + "\n")
    with pytest.raises(PoolError, match=f"{name}: sha256"):
        Pool(root)


def test_units_map(tmp_path):
    root = tmp_path / "pool"
    units = ["u1", 7, "u1", "unit B", 0, "u2"]
    docs, _, _ = write_pool(root, SMALL_POOL, units=units)
    pool = Pool(root)
    got = pool.units()
    assert got == {d["id"]: str(d["unit"]) for d in docs}
    assert list(got) == [d["id"] for d in docs]
    assert all(isinstance(u, str) for u in got.values())
    got[docs[0]["id"]] = "changed"
    got["g-999999"] = "new"
    assert pool.units() == {d["id"]: str(d["unit"]) for d in docs}
    assert pool.units() is not pool.units()


def test_texts_in_the_asked_order(small):
    pool, _, chunks, _ = small
    assert any(c["breadcrumb"] == "" for c in chunks) and any(c["breadcrumb"] for c in chunks)
    rows = [5, 0, 3, 5, len(chunks) - 1]
    assert pool.texts(rows) == [(chunks[r]["breadcrumb"], chunks[r]["content"]) for r in rows]
    assert pool.texts([]) == []
    for d in {c["doc"] for c in chunks}:
        rows = pool.rows_of(d, 1)
        assert [content for _, content in pool.texts(rows)] == [f"{d} v1 s{s}" for s in range(len(rows))]


@pytest.mark.parametrize("rows", [[-1], [0, -3], [10 ** 6]])
def test_texts_row_outside_is_refused(small, rows):
    with pytest.raises(PoolError, match="row outside"):
        small[0].texts(rows)


@pytest.mark.parametrize("field", ["content", "breadcrumb"])
@pytest.mark.parametrize("value", ["missing", None, 3, ["text"]])
def test_content_and_breadcrumb_must_be_strings(pool_dir, field, value):
    root = pool_dir[0]

    def change(chunks):
        if value == "missing":
            del chunks[2][field]
        else:
            chunks[2][field] = value
    _edit_chunks(root, change)
    message = "line 3: not an object with doc, version, seq, content and breadcrumb" if value == "missing" else \
        "line 3: content and breadcrumb must be strings"
    with pytest.raises(PoolError, match=message):
        Pool(root)


def test_empty_breadcrumb_and_content_load(pool_dir):
    root = pool_dir[0]

    def change(chunks):
        chunks[0]["breadcrumb"] = ""
        chunks[0]["content"] = ""
    _edit_chunks(root, change)
    assert Pool(root).texts([0]) == [("", "")]


# ---- k_max from the manifest ----

def _pool_for_x10(tmp_path, extra=0, k_max=10):
    # templates: x (class 2) and y, z (class 1) in AN_ID; x10 needs 9 two-version and 18 more documents
    root = tmp_path / f"pool{k_max}_{extra}"
    write_pool(root, [(AN_ID, 2)] * 9 + [(AN_ID, 1)] * (18 + extra), shuffle=False, k_max=k_max)
    return Pool(root)


X10_TEMPLATES = {"x": _t(AN_ID, 2, "u"), "y": _t(AN_ID, 1, "u"), "z": _t(AN_ID, 1, "u")}


def test_k_max_10_pool_allocates_nine_per_template(tmp_path):
    pool = _pool_for_x10(tmp_path)
    assert pool.k_max == 10
    full = _sib(X10_TEMPLATES, pool, 10)
    assert len(full) == 9 * 3
    for t in X10_TEMPLATES:
        assert [s.j for s in full if s.template == t] == list(range(1, 10))
    ids = [f"g-{i:06d}" for i in range(1, 28)]
    assert [s.pool_doc for s in full if s.template == "x"] == ids[:9]
    assert [s.pool_doc for s in full if s.template == "y"] == ids[9::2]
    assert [s.pool_doc for s in full if s.template == "z"] == ids[10::2]
    for k in range(1, 11):
        assert _sib(X10_TEMPLATES, pool, k) == [s for s in full if s.j < k]
    with pytest.raises(ValueError, match=r"1\.\.10 \(the pool's k_max\), got 11"):
        _sib(X10_TEMPLATES, pool, 11)


def test_k_max_10_pool_one_short_is_refused(tmp_path):
    pool = _pool_for_x10(tmp_path, extra=-1)
    with pytest.raises(PoolError, match=r"class 1: needs 18 .* for x10 \(2 templates\), 17 available"):
        _sib(X10_TEMPLATES, pool, 2)


def test_the_same_documents_are_too_few_for_k_max_60(tmp_path):
    pool = _pool_for_x10(tmp_path, k_max=60)
    assert pool.k_max == 60
    with pytest.raises(PoolError, match=r"class 2: needs 59 .* for x60"):
        _sib(X10_TEMPLATES, pool, 2)


def test_k_max_60_pool_is_unchanged(big):
    pool = big[0]
    assert pool.k_max == 60
    assert len(_sib(TEMPLATES, pool, 60)) == 59 * len(TEMPLATES)
    with pytest.raises(ValueError, match="got 61"):
        _sib(TEMPLATES, pool, 61)


@pytest.mark.parametrize("k_max", ["missing", None, 1, 0, -5, True, "10", 10.0, [10]])
def test_missing_or_invalid_k_max_is_refused(pool_dir, k_max):
    root = pool_dir[0]
    _edit_manifest(root, lambda m: m.pop("k_max") if k_max == "missing" else m.update(k_max=k_max))
    with pytest.raises(PoolError, match="k_max"):
        Pool(root)


# ---- topic keys ----

def test_topic_key_analysis_longest_frame_first():
    # "Penguatan tata kelola" (3 words) is tried before any shorter frame; the object is the rest of the title
    assert growth.topic_key("analysis", "id", "Penguatan tata kelola belanja daerah", "apbn") == \
        ("analysis", "id", "apbn", "belanja daerah")
    assert growth.split_title("Kajian dampak fiskal restrukturisasi badan usaha", "id") == \
        ("Kajian dampak fiskal", "restrukturisasi badan usaha")
    assert growth.split_title("Evaluating the effectiveness of tax incentives", "en") == \
        ("Evaluating the effectiveness of", "tax incentives")
    assert growth.split_title("Reformasi subsidi energi", "id") == ("Reformasi", "subsidi energi")
    # the frame must be followed by a space: a title that is only a frame, or a frame glued to a word, is unsplit
    assert growth.split_title("Reformasi", "id") == (None, "Reformasi")
    assert growth.split_title("Simplifyingly done", "en") == (None, "Simplifyingly done")


def test_topic_key_longest_frame_wins_over_a_shorter_one(monkeypatch):
    monkeypatch.setitem(growth.ANALYSIS_FRAMES, "id", ("Evaluasi", "Evaluasi efektivitas"))
    assert growth.split_title("Evaluasi efektivitas program", "id") == ("Evaluasi efektivitas", "program")
    assert growth.split_title("Evaluasi program", "id") == ("Evaluasi", "program")


def test_topic_key_unsplit_title_is_its_own_object():
    t = "Kebijakan fiskal untuk ketahanan pangan"
    assert growth.topic_key("analysis", "id", t, "kebijakan_fiskal") == ("analysis", "id", "kebijakan_fiskal", t)


def test_topic_key_memo_and_regulation():
    assert growth.topic_key("memo", "en", "Fiscal impact of state enterprise restructuring") == \
        ("memo", "en", "Fiscal impact of state enterprise restructuring")
    assert growth.topic_key("regulation", "id", "tata cara pengembalian pajak", "pajak") == \
        ("regulation", "id", "pajak", "pengembalian pajak")
    assert growth.topic_key("regulation", "id", "tarif perlindungan konsumen", "other") == \
        ("regulation", "id", "other", "perlindungan konsumen")
    assert growth.topic_key("regulation", "en", "procedures for customs refunds", "bea_cukai") == \
        ("regulation", "en", "bea_cukai", "customs refunds")
    # the same words under three kinds give three keys
    keys = {growth.topic_key("analysis", "id", "x y", "d"), growth.topic_key("memo", "id", "x y"),
            growth.topic_key("regulation", "id", "x y", "d")}
    assert len(keys) == 3


@pytest.mark.parametrize("args", [("report", "id", "t", "d"), ("analysis", "id", "t", None), ("regulation", "id", "t", None),
                                  ("memo", "id", "t", "d"), ("analysis", "fr", "t", "d"), ("regulation", "id", "", "d")])
def test_topic_key_refusals(args):
    with pytest.raises(ValueError):
        growth.topic_key(*args)


DATA = Path(__file__).parent.parent / "eval" / "data"


def _corpus():
    docs_path, memos_path = DATA / "documents" / "docs.json", DATA / "same_topic_memos" / "docs.jsonl"
    if not docs_path.is_file() or not memos_path.is_file():
        pytest.skip("corpus data not present")
    docs = json.loads(docs_path.read_text(encoding="utf-8"))["docs"]
    memos = [json.loads(line) for line in memos_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return docs, memos


def test_frames_are_the_corpus_frames():
    # the rule the frames come from: first words that open at least 40 titles of a language, extended while those titles agree
    docs, _ = _corpus()
    for lang in ("id", "en"):
        ts = [d["topic"] for d in docs if d["lang"] == lang]
        first = {}
        for t in ts:
            first[t.split()[0]] = first.get(t.split()[0], 0) + 1
        frames = []
        for w, n in first.items():
            if n < 40:
                continue
            group = [t.split() for t in ts if t.split()[0] == w]
            k = 1
            while k < 5 and all(len(g) > k for g in group) and len({tuple(g[:k + 1]) for g in group}) == 1:
                k += 1
            frames.append(" ".join(group[0][:k]))
        assert sorted(frames) == list(growth.ANALYSIS_FRAMES[lang])


def test_corpus_topic_counts():
    docs, memos = _corpus()
    keys = {d["id"]: growth.topic_key("analysis", d["lang"], d["topic"], d["domain"]) for d in docs}
    memo_keys = {}
    for m in memos:
        memo_keys.setdefault(m["id"], set()).add(growth.topic_key("memo", m["lang"], m["topic"]))
    assert all(len(v) == 1 for v in memo_keys.values())  # every version of a memo has one topic
    keys.update({mid: next(iter(v)) for mid, v in memo_keys.items()})
    assert len(keys) == 1264
    topics = set(keys.values())
    assert len(topics) == 293
    assert sum(t[0] == "analysis" for t in topics) == 233 and sum(t[0] == "memo" for t in topics) == 60
    assert sum(growth.split_title(d["topic"], d["lang"])[0] is None for d in docs) == 22
    per = {}
    for t in topics:
        per[(t[0], t[1])] = per.get((t[0], t[1]), 0) + 1
    assert per == {("analysis", "id"): 174, ("analysis", "en"): 59, ("memo", "id"): 38, ("memo", "en"): 22}


def test_regulation_topic_count():
    plan = DATA / "regulations" / "plan.json"
    if not plan.is_file():
        pytest.skip("regulation data not present")
    regs = json.loads(plan.read_text(encoding="utf-8"))["regulations"]
    assert len(regs) == 300
    topics = {growth.topic_key("regulation", r["lang"], r["title"], r["domain"]) for r in regs}
    # regulation_topic_table.json of the topic plan: 74 topics, 42 Indonesian and 32 English
    assert len(topics) == 74
    assert sum(t[1] == "id" for t in topics) == 42 and sum(t[1] == "en" for t in topics) == 32


# ---- pool topic and seed fields ----

@pytest.mark.parametrize("field,value,message", [("topic", "objek", "topic 'objek' is not a non-empty list"),
                                                 ("topic", [], "topic \\[\\] is not a non-empty list"),
                                                 ("topic", ["analysis", 3], "topic .* is not a non-empty list"),
                                                 ("topic", None, "topic None is not a non-empty list"),
                                                 ("seed", "", "seed '' is not a corpus document id"),
                                                 ("seed", 5, "seed 5 is not a corpus document id"),
                                                 ("seed", None, "seed None is not")])
def test_bad_topic_or_seed_is_refused(pool_dir, field, value, message):
    root = pool_dir[0]

    def change(docs):
        docs[0][field] = value
    _edit_docs(root, change)
    with pytest.raises(PoolError, match=f"line 1: {message}"):
        Pool(root)


def test_pool_without_topic_or_seed_names_the_contract(pool_dir):
    root = pool_dir[0]
    _edit_docs(root, lambda docs: [{k: v for k, v in d.items() if k != "seed"} for d in docs])
    with pytest.raises(PoolError, match="line 1: no seed .*seeded from"):
        Pool(root)


# ---- topic matching, joint over the worlds ----

JK = 5          # k_max of the joint pools
JM = JK - 1
TA = ("analysis", "id", "dom", "alpha")
TB = ("analysis", "id", "dom", "beta")
TM = ("memo", "id", "memo satu")

# Three worlds; a1 is in w1 and w2, b1 in w1 and w3 (with another unit), m1 in w1 and w3 (with another version).
WORLDS = {
    "w1": {"a1": _t(AN_ID, 1, "u1", TA), "a2": _t(AN_ID, 2, "u2", TA), "b1": _t(AN_ID, 1, "u1", TB), "m1": _t(MEMO_ID, 1, "u1", TM)},
    "w2": {"a1": _t(AN_ID, 1, "u1", TA), "a3": _t(AN_ID, 1, "u2", TA), "b2": _t(AN_ID, 2, "u2", TB)},
    "w3": {"b1": _t(AN_ID, 1, "u2", TB), "m1": _t(MEMO_ID, 2, "u1", TM)},
}
# The need, summed over the worlds: TA: 1 template with 2 versions (a2), 4 in all -> JM * 1 two-version and JM * 3 more;
# TB: 1 (b2) and 3 -> JM and JM * 2 more; TM: 1 (m1 of w3) and 2 -> JM and JM more.
EXACT = {TA: (JM, 3 * JM), TB: (JM, 2 * JM), TM: (JM, JM)}


def _joint_pool(root, counts, seeds_of=None, units_of=None, other=True):
    """A pool of topic groups: counts {topic: (two-version documents, one-version documents)}, topics interleaved in pool order;
    a document of another topic of the same (type, lang) is added first when `other` (it must never be given out). seeds_of(topic,
    i) and units_of(topic, i) give the i-th document's seed and unit (SEED and alternating u1, u2 by default)."""
    group_of = {TA: AN_ID, TB: AN_ID, TM: MEMO_ID, TOPIC[AN_ID]: AN_ID}
    rows = []
    if other:
        rows += [(TOPIC[AN_ID], 2, 0)] * (2 * JM)
    for topic, (n2, n1) in counts.items():
        rows += [(topic, 2, i) for i in range(n2)] + [(topic, 1, n2 + i) for i in range(n1)]
    rows.sort(key=lambda r: (r[2], str(r[0])))
    spec = [(group_of[t], v) for t, v, _ in rows]
    topics = [t for t, _, _ in rows]
    seeds = [seeds_of(t, i) if seeds_of else SEED for t, _, i in rows]
    units = [units_of(t, i) if units_of else ("u1", "u2")[i % 2] for t, _, i in rows]
    docs, _, _ = write_pool(root, spec, shuffle=False, units=units, k_max=JK, topics=topics, seeds=seeds)
    return Pool(root), docs


def _all_sibs(pool, worlds=WORLDS, k=JK):
    return growth.siblings_all(worlds, pool, k)


def test_topics_never_mix(tmp_path):
    pool, docs = _joint_pool(tmp_path / "pool", {t: (n2 + 1, n1 + 2) for t, (n2, n1) in EXACT.items()})
    info = {d["id"]: d for d in docs}
    got = _all_sibs(pool)
    assert sum(len(v) for v in got.values()) == JM * sum(len(t) for t in WORLDS.values())
    for w, sibs in got.items():
        for s in sibs:
            t = WORLDS[w][s.template]
            d = info[s.pool_doc]
            assert tuple(d["topic"]) == t[4] and (d["type"], d["lang"]) == t[:2]
            assert d["versions"] >= s.versions == t[2]


def test_no_pool_document_twice_across_worlds(tmp_path):
    pool, _ = _joint_pool(tmp_path / "pool", EXACT)
    got = _all_sibs(pool)
    used = [s.pool_doc for sibs in got.values() for s in sibs]
    assert len(used) == len(set(used)) == JM * sum(len(t) for t in WORLDS.values())


def test_same_document_in_two_worlds_gets_distinct_siblings(tmp_path):
    pool, _ = _joint_pool(tmp_path / "pool", EXACT)
    got = _all_sibs(pool)
    of = lambda w, d: {s.pool_doc for s in got[w] if s.template == d}  # noqa: E731
    for w1, w2, d in (("w1", "w2", "a1"), ("w1", "w3", "b1"), ("w1", "w3", "m1")):
        assert len(of(w1, d)) == len(of(w2, d)) == JM
        assert not of(w1, d) & of(w2, d)
    # the sibling ids are the same in both worlds; the documents behind them differ
    assert {s.id for s in got["w1"] if s.template == "a1"} == {s.id for s in got["w2"] if s.template == "a1"}


def test_exact_sum_is_accepted_and_one_short_is_refused(tmp_path):
    pool, _ = _joint_pool(tmp_path / "exact", EXACT)
    assert len(_all_sibs(pool)["w1"]) == JM * 4
    # one one-version document of TA short: class 1 of TA needs JM * 3 after class 2 took its JM
    pool, _ = _joint_pool(tmp_path / "short1", {**EXACT, TA: (JM, 3 * JM - 1)})
    for k in (2, JK):
        with pytest.raises(PoolError, match=r"topic=\['analysis', 'id', 'dom', 'alpha'\]\) over all worlds, class 1: needs 12 "
                                            r"pool documents with at least 1 versions for x5 \(3 templates\), 11 available"):
            growth.siblings(WORLDS, pool, k, "w3")  # w3 has no TA template; the study is refused for every world
    # one two-version document of TB short (its one-version documents do not count for class 2)
    pool, _ = _joint_pool(tmp_path / "short2", {**EXACT, TB: (JM - 1, 3 * JM)})
    with pytest.raises(PoolError, match=r"'beta'\]\) over all worlds, class 2: needs 4 .* \(1 templates\), 3 available"):
        _all_sibs(pool)
    # each world alone would fit (the largest world needs 8 of TA): only the sum over the worlds is enough
    pool, _ = _joint_pool(tmp_path / "short3", {**EXACT, TA: (JM, 2 * JM)})
    for w in WORLDS:
        growth.siblings({w: WORLDS[w]}, pool, JK, w)
    with pytest.raises(PoolError, match="'alpha'"):
        _all_sibs(pool)


def _seeded_by_templates(topic, i):
    """Seeds that are template ids: the first documents of TA are seeded from a1, of TB from b1, of TM from m1."""
    first = {TA: "a1", TB: "b1", TM: "m1"}.get(topic, SEED)
    return first if i < 3 else ("a2", "a3", "b2", SEED)[i % 4]


def test_a_template_never_gets_a_document_it_seeded(tmp_path):
    # TM: 7 two-version documents, the first 3 seeded from m1, so m1 of w3 (class 2) has exactly 4 of another seed
    counts = {t: (n2 + 3, n1 + 4) for t, (n2, n1) in EXACT.items()}
    pool, docs = _joint_pool(tmp_path / "pool", counts, seeds_of=_seeded_by_templates)
    seed = {d["id"]: d["seed"] for d in docs}
    got = _all_sibs(pool)
    for sibs in got.values():
        for s in sibs:
            assert seed[s.pool_doc] != s.template
    # the check bites: documents seeded from a1 and b1 come first in their group and go to other templates (a2, b2); the documents
    # seeded from m1 come first in TM, whose only templates are m1 (in two worlds), and are never given out
    given = {seed[s.pool_doc] for sibs in got.values() for s in sibs}
    assert {"a1", "b1"} <= given and "m1" not in given
    assert sum(1 for s in got["w3"] if s.template == "m1") == JM
    ref = _reference(WORLDS, docs, k_max=JK)
    assert {(w, s.template, s.j): s.pool_doc for w, sibs in got.items() for s in sibs} == \
        {(w, d, j): ref[(w, d)][j - 1] for (w, d) in ref for j in range(1, JK)}


def test_a_template_left_with_only_its_own_seeds_is_refused(tmp_path):
    worlds = {"w": {"a1": _t(AN_ID, 1, "u1", TA)}}
    pool, _ = _joint_pool(tmp_path / "pool", {TA: (0, JM + 2)}, seeds_of=lambda t, i: "a1" if i >= 2 else SEED)
    with pytest.raises(PoolError, match=r"'alpha'\]\) over all worlds, class 1: no assignment exists: template 'a1' of world 'w' "
                                        r".*Hall's condition fails"):
        growth.siblings(worlds, pool, 2, "w")


def test_joint_allocation_matches_the_reference_with_mixed_units_and_seeds(tmp_path):
    rng = np.random.default_rng(21)
    counts = {t: (n2 + 4, n1 + 6) for t, (n2, n1) in EXACT.items()}
    pool, docs = _joint_pool(tmp_path / "pool", counts, seeds_of=_seeded_by_templates,
                             units_of=lambda t, i: str(rng.choice(["u1", "u2", "u3"])))
    ref = _reference(WORLDS, docs, k_max=JK)
    got = _all_sibs(pool)
    assert {(w, s.template, s.j): s.pool_doc for w, sibs in got.items() for s in sibs} == \
        {(w, d, j): ref[(w, d)][j - 1] for (w, d) in ref for j in range(1, JK)}


def test_joint_siblings_nest_across_k(tmp_path):
    pool, _ = _joint_pool(tmp_path / "pool", EXACT)
    full = _all_sibs(pool)
    for k in range(1, JK + 1):
        part = _all_sibs(pool, k=k)
        for w in WORLDS:
            assert part[w] == [s for s in full[w] if s.j < k]
            assert full[w][:len(part[w])] == part[w]
    assert _all_sibs(pool, k=1) == {w: [] for w in sorted(WORLDS)}


def test_a_world_alone_or_with_all_gives_the_same_siblings(tmp_path):
    pool, _ = _joint_pool(tmp_path / "pool", {t: (n2 + 3, n1 + 4) for t, (n2, n1) in EXACT.items()},
                         seeds_of=_seeded_by_templates)
    every = _all_sibs(pool)
    assert list(every) == sorted(WORLDS)
    for w in WORLDS:
        pool._allocations.clear()
        assert growth.siblings(WORLDS, pool, JK, w) == every[w]
        reordered = {x: dict(reversed(list(WORLDS[x].items()))) for x in reversed(list(WORLDS))}
        assert growth.siblings(reordered, pool, JK, w) == every[w]
    with pytest.raises(ValueError, match="'w9' is not one of the worlds"):
        growth.siblings(WORLDS, pool, JK, "w9")


def test_allocation_is_computed_once_per_set_of_worlds(tmp_path, monkeypatch):
    pool, _ = _joint_pool(tmp_path / "pool", EXACT)
    calls = []
    real = growth.deque  # built once per class, only when an allocation is computed

    def counting(*a):
        calls.append(1)
        return real(*a)
    monkeypatch.setattr(growth, "deque", counting)
    first = {w: growth.siblings(WORLDS, pool, JK, w) for w in WORLDS}
    once = len(calls)
    assert once > 0 and len(pool._allocations) == 1
    assert growth.siblings_all(WORLDS, pool, 3) == {w: [s for s in first[w] if s.j < 3] for w in sorted(WORLDS)}
    assert len(calls) == once and len(pool._allocations) == 1
    # another set of worlds is another allocation
    growth.siblings({"w1": WORLDS["w1"]}, pool, JK, "w1")
    assert len(calls) > once and len(pool._allocations) == 2


def test_template_must_carry_a_topic(tmp_path):
    pool, _ = _joint_pool(tmp_path / "pool", EXACT)
    with pytest.raises(ValueError, match="expected \\(type, lang, current version, unit, topic key\\)"):
        growth.siblings({"w": {"a1": (*AN_ID, 1, "u1")}}, pool, 2, "w")
    for bad in ("alpha", (), ("analysis", 3)):
        with pytest.raises(ValueError, match="is not a non-empty tuple of strings"):
            growth.siblings({"w": {"a1": (*AN_ID, 1, "u1", bad)}}, pool, 2, "w")
    # a list is the same key as a tuple
    as_list = {w: {d: (*t[:4], list(t[4])) for d, t in ts.items()} for w, ts in WORLDS.items()}
    assert growth.siblings_all(as_list, pool, JK) == _all_sibs(pool)


# ---- one pool for documents and regulations ----

def test_one_pool_holds_documents_memos_and_regulations(tmp_path):
    reg_id, reg_en = ("regulation", "id"), ("regulation", "en")
    tr1 = growth.topic_key("regulation", "id", "tata cara pengembalian pajak", "pajak")
    tr2 = growth.topic_key("regulation", "en", "procedures for customs refunds", "bea_cukai")
    worlds = {
        "card1": {"doc-1": _t(AN_ID, 2, "U1", TA), "tc00-U1": _t(MEMO_ID, 1, "U1", TM)},
        "regulation_single": {"reg-0001": (*reg_id, 2, "BPP", tr1), "reg-0002": (*reg_id, 1, "BPP", tr1),
                              "reg-0003": (*reg_en, 1, "DJBC", tr2)},
    }
    spec, topics, seeds, units = [], [], [], []
    for group, topic, v, n, unit, seed in ((AN_ID, TA, 2, JM, "U1", "doc-2"), (MEMO_ID, TM, 1, JM, "U1", "tc00-U2"),
                                           (reg_id, tr1, 2, JM, "BPP", "reg-0002"), (reg_id, tr1, 1, JM, "BPP", "reg-0001"),
                                           (reg_en, tr2, 1, JM, "DJBC", "reg-0009")):
        spec += [(group, v)] * n
        topics += [topic] * n
        seeds += [seed] * n
        units += [unit] * n
    docs, _, _ = write_pool(tmp_path / "pool", spec, shuffle=False, units=units, k_max=JK, topics=topics, seeds=seeds)
    pool = Pool(tmp_path / "pool")
    info = {d["id"]: d for d in docs}
    got = growth.siblings_all(worlds, pool, JK)
    used = [s.pool_doc for sibs in got.values() for s in sibs]
    assert len(used) == len(set(used)) == len(docs)
    for w, sibs in got.items():
        for s in sibs:
            t, d = worlds[w][s.template], info[s.pool_doc]
            assert (d["type"], d["lang"], tuple(d["topic"])) == (t[0], t[1], t[4])
            assert d["seed"] != s.template and d["versions"] >= t[2]
    # reg-0001 (class 2) takes the two-version regulations, all seeded from reg-0002; reg-0002 takes the rest, seeded from reg-0001
    assert {info[s.pool_doc]["seed"] for s in got["regulation_single"] if s.template == "reg-0001"} == {"reg-0002"}
    assert {info[s.pool_doc]["seed"] for s in got["regulation_single"] if s.template == "reg-0002"} == {"reg-0001"}
    assert growth.unit_mismatch(got["regulation_single"], worlds["regulation_single"], pool)["unit_mismatched"] == 0


# ---- same unit first through a repair ----

def test_a_repair_keeps_the_template_on_its_own_unit(tmp_path):
    # k_max 2; pool order g1 (U1, seed C), g2 (U2, seed B), g3 (U1, seed B); templates A (U1) and B (U2) of one group, class 1.
    # The greedy pass gives A g1 and leaves B with no document of another seed; the repair moves A off g1 and takes, for A, the free
    # document of A's unit (g3) rather than the first free one (g2).
    root = tmp_path / "pool"
    write_pool(root, [(AN_ID, 1)] * 3, shuffle=False, units=["U1", "U2", "U1"], seeds=["C", "B", "B"], k_max=2)
    pool = Pool(root)
    templates = {"A": _t(AN_ID, 1, "U1"), "B": _t(AN_ID, 1, "U2")}
    sibs = _sib(templates, pool, 2)
    assert {s.template: s.pool_doc for s in sibs} == {"A": "g-000003", "B": "g-000001"}
    assert growth.unit_mismatch(sibs, templates, pool) == {"siblings": 2, "unit_mismatched": 1, "share": 0.5}


# ---- inconsistent input ----

@pytest.mark.parametrize("topic", [["report", "id", "dom", "objek"], ["analysis", "en", "dom", "objek"], ["memo", "id"],
                                   ["memo", "id", "topik", "lagi"], ["analysis", "id", "objek"]])
def test_pool_topic_of_another_kind_or_lang_is_refused(pool_dir, topic):
    root, docs, _, _ = pool_dir
    i = next(i for i, d in enumerate(docs) if d["lang"] == "id")

    def change(ds):
        ds[i]["topic"] = topic
    _edit_docs(root, change)
    with pytest.raises(PoolError, match=f"line {i + 1}: topic .* is not a topic key of a kind in .* and of the document's lang 'id'"):
        Pool(root)


@pytest.mark.parametrize("field,value", [("type", 3), ("lang", ["id"])])
def test_pool_type_and_lang_must_be_strings(pool_dir, field, value):
    root = pool_dir[0]

    def change(ds):
        ds[0][field] = value
    _edit_docs(root, change)
    with pytest.raises(PoolError, match="line 1: bad type or lang"):
        Pool(root)


@pytest.mark.parametrize("template,message", [
    ((3, "id", 1, "u", TOPIC[AN_ID]), "type 3 and lang 'id' must be strings"),
    (("policy_analysis", None, 1, "u", TOPIC[AN_ID]), "type 'policy_analysis' and lang None must be strings"),
    (("policy_analysis", "en", 1, "u", TOPIC[AN_ID]), "is not a topic key of a kind in .* and of the template's lang 'en'"),
    (("policy_analysis", "id", 1, "u", ("report", "id", "dom", "x")), "is not a topic key of a kind in"),
    (("policy_analysis", "id", 1, "u", ("memo", "id")), "is not a topic key of a kind in"),
    (("policy_analysis", "id", 1, "u", ("memo", "id", "a", "b")), "is not a topic key of a kind in"),
    (("policy_analysis", "id", 1, "u", ("regulation", "id", "dom")), "is not a topic key of a kind in")])
def test_inconsistent_template_is_refused(big, template, message):
    pool = big[0]
    with pytest.raises(ValueError, match=message):
        growth.siblings({"w": dict(TEMPLATES, x1=template)}, pool, 2, "w")
    with pytest.raises(ValueError, match=message):  # also when its world name or id would not sort with the others
        growth.siblings({"w": dict(TEMPLATES, x1=template), "v": {"x1": template}}, pool, 2, "w")


# ---- the allocation digest ----

def test_allocation_digest(tmp_path):
    root = tmp_path / "pool"
    _joint_pool(root, EXACT)
    pool = Pool(root)
    digest = growth.allocation_digest(WORLDS, pool)
    assert len(digest) == 64 and int(digest, 16) >= 0
    # the same worlds under any dict order, with fresh Pool objects
    reordered = {x: dict(reversed(list(WORLDS[x].items()))) for x in reversed(list(WORLDS))}
    assert growth.allocation_digest(reordered, Pool(root)) == digest
    assert growth.allocation_digest(WORLDS, Pool(root)) == digest
    # another world set
    fewer = {w: ts for w, ts in WORLDS.items() if w != "w3"}
    assert growth.allocation_digest(fewer, pool) != digest
    # another unit of one template changes the allocation and the digest
    moved = {w: dict(ts) for w, ts in WORLDS.items()}
    moved["w2"]["a3"] = _t(AN_ID, 1, "u1", TA)
    assert growth.allocation_digest(moved, Pool(root)) != digest
    # a changed pool file (same documents and allocation, other passage text) changes the digest
    alloc = growth.siblings_all(WORLDS, pool, JK)
    _edit_chunks(root, lambda chunks: chunks[0].update(content="another text"))
    changed = Pool(root)
    assert growth.siblings_all(WORLDS, changed, JK) == alloc
    assert growth.allocation_digest(WORLDS, changed) != digest


def test_allocation_digest_holds_each_templates_version_and_unit(tmp_path):
    # every pool document has 2 versions and unit u1: T1 at v=1 or v=2, or with unit u2, gets the same pool documents
    root = tmp_path / "pool"
    write_pool(root, [(AN_ID, 2)] * JM, shuffle=False, units=["u1"] * JM, k_max=JK)
    pool = Pool(root)
    one = {"w": {"T1": _t(AN_ID, 1, "u1")}}
    two = {"w": {"T1": _t(AN_ID, 2, "u1")}}
    other_unit = {"w": {"T1": _t(AN_ID, 1, "u2")}}
    docs = lambda worlds: [s.pool_doc for s in growth.siblings_all(worlds, pool, JK)["w"]]  # noqa: E731
    assert docs(one) == docs(two) == docs(other_unit)
    digests = {growth.allocation_digest(x, pool) for x in (one, two, other_unit)}
    assert len(digests) == 3


def test_a_repair_through_a_same_unit_template_keeps_its_unit(tmp_path):
    # one memo group, k_max 2, templates T1 and T2 both of unit A; pool g1 (A, seed X), g2 (B, seed T2), g3 (A, seed T2).
    # T2 can take only g1; the repair moves T1 to g3 (its unit) rather than g2, so g3 is not left unused while T1 holds a B document
    root = tmp_path / "pool"
    write_pool(root, [(MEMO_ID, 1)] * 3, shuffle=False, units=["A", "B", "A"], seeds=["X", "T2", "T2"], k_max=2)
    pool = Pool(root)
    templates = {"T1": _t(MEMO_ID, 1, "A"), "T2": _t(MEMO_ID, 1, "A")}
    sibs = _sib(templates, pool, 2)
    assert {s.template: s.pool_doc for s in sibs} == {"T1": "g-000003", "T2": "g-000001"}
    assert growth.unit_mismatch(sibs, templates, pool)["unit_mismatched"] == 0


def test_the_repair_prefers_the_unit_of_the_sibling_that_reaches_a_free_document(tmp_path):
    # found by a seeded search over small cases: without the unit preference in the repair, T2 (unit A, class 2) ends on g1 (unit C)
    # and T3 (unit A) on g6; with it, T2 takes g6 (unit A) and T3 g1
    root = tmp_path / "pool"
    rows = [("C", "T1", 2), ("A", "X", 2), ("B", "T3", 2), ("A", "X", 2), ("B", "X", 1), ("A", "T1", 2), ("B", "T2", 1)]
    write_pool(root, [(MEMO_ID, v) for _, _, v in rows], shuffle=False, units=[u for u, _, _ in rows],
               seeds=[s for _, s, _ in rows], k_max=3)
    pool = Pool(root)
    worlds = {"W1": {"T2": _t(MEMO_ID, 2, "A"), "T3": _t(MEMO_ID, 1, "A")}, "W2": {"T1": _t(MEMO_ID, 2, "B")}}
    got = {w: [(s.template, s.j, s.pool_doc) for s in sibs] for w, sibs in growth.siblings_all(worlds, pool, 3).items()}
    assert got == {"W1": [("T2", 1, "g-000006"), ("T3", 1, "g-000001"), ("T2", 2, "g-000004"), ("T3", 2, "g-000005")],
                   "W2": [("T1", 1, "g-000003"), ("T1", 2, "g-000002")]}


def test_the_unit_check_stops_a_breached_allocation(tmp_path):
    # a hand-made breached assignment: P (unit B) holds g1 (C) and Q (unit A) holds g2 (B), while g3 (A, valid for Q) is unused;
    # g4 (A) is seeded from Q and g5 (B) has one version, so neither is a valid document of its unit for Q or P
    root = tmp_path / "pool"
    rows = [("C", "X", 2), ("B", "X", 2), ("A", "X", 2), ("A", "Q", 2), ("B", "X", 1)]
    write_pool(root, [(MEMO_ID, v) for _, _, v in rows], shuffle=False, units=[u for u, _, _ in rows],
               seeds=[s for _, s, _ in rows], k_max=2)
    pool = Pool(root)
    cands = [f"g-00000{i}" for i in range(1, 6)]
    p, q = ("w", "P"), ("w", "Q")
    group = (*MEMO_ID, TOPIC[MEMO_ID])
    units, vclass = {p: "B", q: "A"}, {p: 2, q: 2}
    with pytest.raises(PoolError, match=r"topic=\['memo', 'id', 'topik memo'\]\) over all worlds, class 2: same unit first is "
                                        r"breached: template 'Q' of world 'w' holds 'g-000002' \(unit 'B'\) as sibling 1 while "
                                        r"'g-000003' of its unit 'A' is unused"):
        growth._unit_check(pool, group, cands, {(p, 0): "g-000001", (q, 0): "g-000002"}, units, vclass)
    # every sibling on its own unit: nothing to report
    growth._unit_check(pool, group, cands, {(p, 0): "g-000002", (q, 0): "g-000003"}, units, vclass)
    # both on another unit, with no unused valid document of their unit: g2 and g3 are taken, g4 is seeded from Q, g5 has one
    # version, g1 is of unit C
    growth._unit_check(pool, group, cands, {(p, 0): "g-000003", (q, 0): "g-000002"}, units, vclass)


def test_every_group_is_checked_after_its_assignment(tmp_path, monkeypatch):
    pool, _ = _joint_pool(tmp_path / "pool", EXACT)
    seen = []
    real = growth._unit_check

    def spy(pool_, group, candidates, assign, units, vclass):
        seen.append((group, dict(assign)))
        return real(pool_, group, candidates, assign, units, vclass)
    monkeypatch.setattr(growth, "_unit_check", spy)
    full = growth.siblings_all(WORLDS, pool, JK)
    assert sorted(g for g, _ in seen) == sorted({(t[0], t[1], t[4]) for ts in WORLDS.values() for t in ts.values()})
    final = {((w, s.template), s.j - 1): s.pool_doc for w, sibs in full.items() for s in sibs}
    assert {k: v for _, a in seen for k, v in a.items()} == final


def test_a_repair_never_gives_a_class_too_few_versions(tmp_path):
    # one memo group, k_max 2: S (class 2, unit A) and T (class 1, unit A); pool g1 (A, 2 versions, seed X), g2 (B, 2, seed T),
    # g3 (A, 1 version, seed T). T can take only g1, so the repair moves S; S's own unit offers only g3, which has too few versions
    root = tmp_path / "pool"
    write_pool(root, [(MEMO_ID, 2), (MEMO_ID, 2), (MEMO_ID, 1)], shuffle=False, units=["A", "B", "A"], seeds=["X", "T", "T"],
               k_max=2)
    pool = Pool(root)
    templates = {"S": _t(MEMO_ID, 2, "A"), "T": _t(MEMO_ID, 1, "A")}
    sibs = _sib(templates, pool, 2)
    assert {s.template: s.pool_doc for s in sibs} == {"S": "g-000002", "T": "g-000001"}
    versions = {"g-000001": 2, "g-000002": 2, "g-000003": 1}
    assert all(versions[s.pool_doc] >= templates[s.template][2] == s.versions for s in sibs)


def _biased_case(rng, n):
    """A small case of one memo or analysis group, biased to rows of another unit early in the pool order and rows seeded from the
    templates late; about half have no valid assignment."""
    group, topic = rng.choice([(MEMO_ID, TM), (AN_ID, TA)])
    k = rng.choice([2, 3, 4])
    ids = [f"T{i}" for i in range(1, rng.randint(2, 6) + 1)]
    worlds = {}
    for t in ids:
        worlds.setdefault(rng.choice(["W1", "W2"]), {})[t] = _t(group, rng.choice([1, 1, 2]), rng.choice("AABC"), topic)
    size = (k - 1) * len(ids) + rng.randint(0, 2)
    rows = []
    for i in range(size):
        if i < 0.3 * size:
            rows.append((rng.choice("BAC"), rng.choice(["X", *ids]), rng.choice([1, 2, 2])))
        elif i < 0.6 * size:
            rows.append((rng.choice("AB"), "X", rng.choice([1, 2, 2])))
        else:
            rows.append((rng.choice("AB"), rng.choice(ids), rng.choice([1, 2, 2])))
    return k, group, topic, worlds, rows


def test_property_biased_cases_keep_every_rule(tmp_path):
    import random
    rng = random.Random(20261123)
    served = 0
    for n in range(300):
        k, group, topic, worlds, rows = _biased_case(rng, n)
        root = tmp_path / f"p{n}"
        docs, _, _ = write_pool(root, [(group, v) for _, _, v in rows], shuffle=False, units=[u for u, _, _ in rows],
                                seeds=[s for _, s, _ in rows], topics=[topic] * len(rows), k_max=k)
        pool = Pool(root)
        try:
            full = growth.siblings_all(worlds, pool, k)
        except PoolError as e:
            assert "no assignment exists" in str(e) or "available" in str(e)
            continue
        served += 1
        info = {d["id"]: d for d in docs}
        used = [s.pool_doc for sibs in full.values() for s in sibs]
        assert len(used) == len(set(used)) == (k - 1) * sum(len(ts) for ts in worlds.values())
        unused = set(info) - set(used)
        for w, sibs in full.items():
            for s in sibs:
                t, d = worlds[w][s.template], info[s.pool_doc]
                assert d["versions"] >= t[2] and d["seed"] != s.template and tuple(d["topic"]) == t[4] == topic
                if d["unit"] != t[3]:  # same unit first: no unused valid document of the template's unit
                    assert not [x for x in unused if info[x]["unit"] == t[3] and info[x]["versions"] >= t[2]
                                and info[x]["seed"] != s.template]
        reordered = {w: dict(reversed(list(worlds[w].items()))) for w in reversed(list(worlds))}
        assert growth.siblings_all(reordered, Pool(root), k) == full
        for kk in range(1, k + 1):
            assert growth.siblings_all(worlds, pool, kk) == {w: [s for s in full[w] if s.j < kk] for w in full}
    assert served >= 100


def test_allocation_digest_holds_the_pool_documents(tmp_path):
    # the same world, id, version and unit, but T1 of topic TA or TB: other pool documents, so another digest
    root = tmp_path / "pool"
    write_pool(root, [(AN_ID, 2)] * (2 * JM), shuffle=False, topics=[TA] * JM + [TB] * JM, k_max=JK)
    pool = Pool(root)
    on_a, on_b = {"w": {"T1": _t(AN_ID, 1, "u", TA)}}, {"w": {"T1": _t(AN_ID, 1, "u", TB)}}
    docs = lambda worlds: [s.pool_doc for s in growth.siblings_all(worlds, pool, JK)["w"]]  # noqa: E731
    assert not set(docs(on_a)) & set(docs(on_b))
    assert growth.allocation_digest(on_a, pool) != growth.allocation_digest(on_b, pool)
