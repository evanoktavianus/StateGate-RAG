"""Behaviour tests for the sibling allocation of evalkit.scaling.growth: a deterministic matching over all worlds.

The rules tested (API: siblings(worlds, pool, k, world), siblings_all(worlds, pool, k); a template is (type, lang, v, unit, topic key)):
  - a template never gets a pool document seeded from its own document id; no pool document goes to two templates in any world;
    a sibling's pool document is of the template's group (type, lang, topic key) and has at least the template's v versions;
  - same unit first: a template takes a document of another unit only when no free valid document of its own unit is left;
  - sibling j is the same at every size (x k holds siblings 1 .. k-1, a prefix of x k_max);
  - one pass over all worlds; the allocation is refused ONLY when no valid assignment exists, with a PoolError naming the group,
    the topic and the class;
  - the result does not depend on the insertion order of the dicts nor on a fresh Pool;
  - a sibling's unit, readers and versions are its template's, whatever the pool document's own unit.
Whether a valid assignment exists is decided here by a max-flow over the small cases (source -> template, capacity k_max - 1;
template -> eligible pool document, capacity 1; pool document -> sink, capacity 1).
"""
import gzip
import hashlib
import json
import random
import re
from collections import deque

import numpy as np
import pytest

from evalkit.scaling import growth
from evalkit.scaling.growth import DIMS, Pool, PoolError

MEMO = ("policy_memo", "id")
MEMO_TOPIC = ("memo", "id", "topik memo")
OTHER_TOPIC = ("memo", "id", "topik lain")


# ---- pools ----

def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_pool(root, docs, k_max, seed=0):
    """A pool in `root` from `docs` in pool order: each a dict with type, lang, unit, versions, topic (a tuple) and seed. Ids are
    g-000001 ... in that order; one passage per version. Returns the ids."""
    root.mkdir(parents=True, exist_ok=True)
    lines, chunks, ids = [], [], []
    for i, d in enumerate(docs, 1):
        doc_id = f"g-{i:06d}"
        ids.append(doc_id)
        lines.append({"id": doc_id, "type": d["type"], "lang": d["lang"], "unit": d["unit"], "versions": d["versions"],
                      "domain": "dom", "topic": list(d["topic"]), "seed": d["seed"]})
        for version in range(1, d["versions"] + 1):
            chunks.append({"doc": doc_id, "version": version, "seq": 0, "content": f"{doc_id} v{version}", "breadcrumb": ""})
    (root / "docs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    with gzip.open(root / "chunks.jsonl.gz", "wt", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    v = np.random.default_rng(seed).standard_normal((len(chunks), DIMS)).astype(np.float32)
    (v / np.linalg.norm(v, axis=1, keepdims=True)).astype("<f4").tofile(root / "embeddings.f32")
    files = {name: _sha(root / name) for name in ("docs.jsonl", "chunks.jsonl.gz", "embeddings.f32")}
    (root / "MANIFEST.json").write_text(json.dumps({"files": files, "model": "m", "dims": DIMS, "k_max": k_max,
                                                    "embedding_model": "openai/text-embedding-3-small"}), encoding="utf-8")
    return ids


def _doc(unit, seed, versions=1, group=MEMO, topic=MEMO_TOPIC):
    return {"type": group[0], "lang": group[1], "unit": unit, "versions": versions, "topic": topic, "seed": seed}


def _t(unit, v=1, group=MEMO, topic=MEMO_TOPIC):
    return (*group, v, unit, topic)


# ---- the brute-force side: max-flow over a small case ----

def _eligible(t_key, t, d):
    """Whether pool document d (a docs.jsonl dict with its id) may be a sibling of template t of (world, id) t_key."""
    return ((d["type"], d["lang"], tuple(d["topic"])) == (t[0], t[1], tuple(t[4])) and d["versions"] >= t[2]
            and d["seed"] != t_key[1])


def _flow(worlds, docs, k_max):
    """The max flow of the b-matching templates -> pool documents (augmenting paths found breadth first). `docs`: list of
    docs.jsonl dicts with "id"."""
    temps = sorted((w, d) for w, ts in worlds.items() for d in ts)
    tval = {(w, d): worlds[w][d] for w, d in temps}
    n_t, n_d = len(temps), len(docs)
    src, snk = 0, 1 + n_t + n_d
    graph = [[] for _ in range(snk + 1)]  # edge: [to, cap, cost, rev index]

    def add(a, b, cap, cost):
        graph[a].append([b, cap, cost, len(graph[b])])
        graph[b].append([a, 0, -cost, len(graph[a]) - 1])

    for i, tk in enumerate(temps):
        add(src, 1 + i, k_max - 1, 0)
        for j, d in enumerate(docs):
            if _eligible(tk, tval[tk], d):
                add(1 + i, 1 + n_t + j, 1, 0)
    for j in range(n_d):
        add(1 + n_t + j, snk, 1, 0)
    flow = 0
    while True:
        dist = [None] * (snk + 1)
        prev = [None] * (snk + 1)
        dist[src] = 0
        queue, inq = deque([src]), [False] * (snk + 1)
        inq[src] = True
        while queue:
            a = queue.popleft()
            inq[a] = False
            for idx, (b, cap, c, _) in enumerate(graph[a]):
                if cap > 0 and (dist[b] is None or dist[a] + c < dist[b]):
                    dist[b] = dist[a] + c
                    prev[b] = (a, idx)
                    if not inq[b]:
                        inq[b] = True
                        queue.append(b)
        if dist[snk] is None:
            return flow
        node, push = snk, None
        while node != src:
            a, idx = prev[node]
            push = graph[a][idx][1] if push is None else min(push, graph[a][idx][1])
            node = a
        node = snk
        while node != src:
            a, idx = prev[node]
            e = graph[a][idx]
            e[1] -= push
            graph[node][e[3]][1] += push
            node = a
        flow += push


def _need(worlds, k_max):
    return (k_max - 1) * sum(len(ts) for ts in worlds.values())


def feasible(worlds, docs, k_max):
    return _flow(worlds, docs, k_max) == _need(worlds, k_max)


def _groups(worlds):
    return sorted({(t[0], t[1], tuple(t[4])) for ts in worlds.values() for t in ts.values()})


def _restrict(worlds, group):
    out = {w: {d: t for d, t in ts.items() if (t[0], t[1], tuple(t[4])) == group} for w, ts in worlds.items()}
    return {w: ts for w, ts in out.items() if ts}


def infeasible_groups(worlds, docs, k_max):
    """The groups (type, lang, topic) that have no valid assignment of their own (groups share no pool document)."""
    return [g for g in _groups(worlds) if not feasible(_restrict(worlds, g), docs, k_max)]


def closed_form(worlds, docs, k_max):
    """The generator's quick guard, per group: (A) for each class v, rows with versions >= v >= (k_max - 1) x the templates of
    class >= v; (B) for each template t of class v_t, rows with versions >= v_t not seeded from t >= k_max - 1. Necessary, and
    exact for a single class; with mixed classes it can accept a case with no valid assignment (test_closed_form_is_a_guard_only)."""
    m = k_max - 1
    for g in _groups(worlds):
        temps = [(d, t) for ts in worlds.values() for d, t in ts.items() if (t[0], t[1], tuple(t[4])) == g]
        rows = [d for d in docs if (d["type"], d["lang"], tuple(d["topic"])) == g]
        for v in {t[2] for _, t in temps}:
            if sum(r["versions"] >= v for r in rows) < m * sum(t[2] >= v for _, t in temps):
                return False
        for d, t in temps:
            if sum(r["versions"] >= t[2] and r["seed"] != d for r in rows) < m:
                return False
    return True


def greedy_refuses(worlds, docs, k_max):
    """Whether the greedy rule (classes from the highest v down; per j, per template in (world, id) order: the first
    eligible document of the template's unit and another seed, else the first eligible of any unit and another seed; eligible
    ordered by (versions descending, pool order)) refuses. Used only to show that the random cases include ones it refuses."""
    temps = {(w, d): t for w, ts in worlds.items() for d, t in ts.items()}
    order = {d["id"]: i for i, d in enumerate(docs)}
    for g in _groups(worlds):
        pool = sorted([d for d in docs if (d["type"], d["lang"], tuple(d["topic"])) == g], key=lambda d: (-d["versions"], order[d["id"]]))
        taken = set()
        for v in sorted({t[2] for t in temps.values() if (t[0], t[1], tuple(t[4])) == g}, reverse=True):
            ids = sorted(k for k, t in temps.items() if (t[0], t[1], tuple(t[4])) == g and t[2] == v)
            if sum(1 for d in pool if d["id"] not in taken and d["versions"] >= v) < (k_max - 1) * len(ids):
                return True
            for _ in range(1, k_max):
                for key in ids:
                    free = [d for d in pool if d["id"] not in taken and d["versions"] >= v and d["seed"] != key[1]]
                    same = [d for d in free if str(d["unit"]) == str(temps[key][3])]
                    if not free:
                        return True
                    taken.add((same or free)[0]["id"])
    return False


# ---- the rules, checked on a result ----

def same_unit_first_broken(worlds, docs, full):
    """Same unit first, on the x k_max result: the siblings that hold a row of another unit while a valid row of their template's
    unit (of the group, enough versions, another seed) stays unused. Only the final assignment is seen through the API; a row unused
    at the end was free at every point of the allocation. Returns [(world, sibling id, spare row ids)]."""
    by_id = {d["id"]: d for d in docs}
    free = set(by_id) - {s.pool_doc for w in full for s in full[w]}
    out = []
    for w, ts in worlds.items():
        for s in full[w]:
            t = ts[s.template]
            if str(by_id[s.pool_doc]["unit"]) != str(t[3]):
                spare = sorted(x for x in free if _eligible((w, s.template), t, by_id[x]) and str(by_id[x]["unit"]) == str(t[3]))
                if spare:
                    out.append((w, s.id, spare))
    return out


def check_rules(worlds, docs, pool, k_max):
    """siblings_all at every k satisfies every rule of the module docstring; returns the x k_max result."""
    by_id = {d["id"]: d for d in docs}
    full = growth.siblings_all(worlds, pool, k_max)
    assert list(full) == sorted(worlds)
    used = []
    for w, ts in worlds.items():
        sibs = full[w]
        # order: j = 1 .. k_max - 1, then template id; every template has k_max - 1 siblings
        assert [(s.j, s.template) for s in sibs] == [(j, d) for j in range(1, k_max) for d in sorted(ts)]
        for s in sibs:
            t = ts[s.template]
            assert s.id == f"{s.template}+{s.j}"
            assert s.versions == t[2]
            d = by_id[s.pool_doc]
            assert _eligible((w, s.template), t, d), (w, s, d)
            used.append(s.pool_doc)
    assert len(used) == len(set(used)), "a pool document is used twice"
    assert same_unit_first_broken(worlds, docs, full) == []
    # j-nesting: x k is x k_max cut at j < k, and siblings() agrees with siblings_all()
    for k in range(1, k_max + 1):
        got = growth.siblings_all(worlds, pool, k)
        for w in worlds:
            assert got[w] == [s for s in full[w] if s.j < k]
            assert growth.siblings(worlds, pool, k, w) == got[w]
    return full


# ---- (a) a memo topic the greedy pass refuses although a valid assignment exists ----

K10 = 10
FOUR = {"W1": {"m1": _t("U1"), "m2": _t("U2")}, "W2": {"m3": _t("U3"), "m4": _t("U4")}}  # (world, id) order: m1, m2, m3, m4


def _seed_blocks():
    """36 rows, 9 seeded from each template, each carrying its seed's unit, in pool order m1, m2, m3, m4. No row has another seed's
    unit, so the same-unit preference never applies; greedy takes the first free row of another seed, and by j = 8 the only rows
    left for m4 are its own (refused). A valid assignment exists: each template takes 9 rows of other seeds (9 x 4 = 36)."""
    return [_doc(f"U{i}", f"m{i}") for i in (1, 2, 3, 4) for _ in range(9)]


def _guidance_uneven():
    """Rows built as the generator does: a row generated FOR template t carries t's unit, and its seed is another unit's memo of the
    topic. Rows per template are uneven (18 for m1 seeded from m4, 9 for m2 and 9 for m3 seeded from m1, none for m4), in pool order
    U2, U3, U1. Greedy: m4 has no U4 row and takes the first free row, eating the U2 and U3 rows; m2 and m3 then fall back to the U1
    rows; at j = 7 m4 finds only U1 rows seeded from m4 (refused). Valid: m1 takes 9 U1 rows, m2 and m3 their own rows less the 9
    of them m4 takes, plus the other 9 U1 rows."""
    return ([_doc("U2", "m1") for _ in range(9)] + [_doc("U3", "m1") for _ in range(9)] + [_doc("U1", "m4") for _ in range(18)])


def _guidance_even():
    """Rows built as the generator does, 9 per template: rows for m_i carry U_i and are seeded from m_{i+1} (m4's from m1), in pool
    order m4's rows first. Every template can be served entirely in its own unit."""
    nxt = {1: 2, 2: 3, 3: 4, 4: 1}
    return [_doc(f"U{i}", f"m{nxt[i]}") for i in (4, 3, 2, 1) for _ in range(9)]


A_CASES = {"seed_blocks": _seed_blocks, "guidance_uneven": _guidance_uneven, "guidance_even": _guidance_even}


def _load(tmp_path, name, docs, k_max):
    ids = write_pool(tmp_path / name, docs, k_max)
    return [dict(d, id=i) for d, i in zip(docs, ids)], tmp_path / name


@pytest.mark.parametrize("case", sorted(A_CASES))
def test_a_memo_four_templates_are_served(tmp_path, case):
    docs, root = _load(tmp_path, case, A_CASES[case](), K10)
    assert len(docs) == 36 and {d["seed"] for d in docs} <= {"m1", "m2", "m3", "m4"}
    assert feasible(FOUR, docs, K10)
    if case != "guidance_even":
        assert greedy_refuses(FOUR, docs, K10)  # the case is the one the greedy pass gets wrong
    pool = Pool(root)
    full = check_rules(FOUR, docs, pool, K10)
    seed = {d["id"]: d["seed"] for d in docs}
    every = [s for w in full for s in full[w]]
    assert len(every) == 36 and all(seed[s.pool_doc] != s.template for s in every)
    assert len({s.pool_doc for s in every}) == 36  # all 36 rows, each once


def test_a_guidance_even_keeps_every_unit(tmp_path):
    docs, root = _load(tmp_path, "even", _guidance_even(), K10)
    pool = Pool(root)
    for w, sibs in growth.siblings_all(FOUR, pool, K10).items():
        assert growth.unit_mismatch(sibs, FOUR[w], pool)["unit_mismatched"] == 0


# ---- (b) no valid assignment: refused, naming the group, the topic and the class ----

B_CASES = {
    # m1 needs 9 rows and every row of the topic is seeded from m1
    "all_seeded_from_one": ({"W": {"m1": _t("U1")}}, [_doc("U1", "m1") for _ in range(9)]),
    # 36 rows for 4 templates, 28 of them seeded from m1: m1 has 8 rows it may take, needs 9 (the counts alone are enough)
    "one_template_short_by_one": (FOUR, [_doc("U2", "m1") for _ in range(28)] + [_doc("U1", "m2") for _ in range(8)]),
}


@pytest.mark.parametrize("case", sorted(B_CASES))
def test_b_no_valid_assignment_is_refused(tmp_path, case):
    worlds, docs = B_CASES[case]
    # a second topic that can be served, sorted first, so the refusal has to name the right one
    worlds = {w: dict(ts) for w, ts in worlds.items()}
    worlds.setdefault("W0", {})["z1"] = _t("U1", topic=("memo", "id", "a topik baik"))
    docs = docs + [_doc("U1", "corpus", topic=("memo", "id", "a topik baik")) for _ in range(K10 - 1)]
    docs, root = _load(tmp_path, case, docs, K10)
    assert not feasible(worlds, docs, K10)
    assert infeasible_groups(worlds, docs, K10) == [(*MEMO, MEMO_TOPIC)]
    with pytest.raises(PoolError) as e:
        growth.siblings_all(worlds, Pool(root), K10)
    msg = str(e.value)
    assert "topik memo" in msg and "a topik baik" not in msg
    assert "policy_memo" in msg  # the group
    assert re.search(r"class \d", msg)  # the class
    with pytest.raises(PoolError):
        growth.siblings(worlds, Pool(root), 2, "W0")  # a world whose own templates are fine is refused too: one allocation


# ---- (c) determinism ----

def _surplus_case():
    """Two worlds, two topics, versions 1..3, units mixed, seeds from templates and the corpus, a surplus of rows: many valid
    assignments, so the choice has to be fixed by the rule, not by dict or pool-object order."""
    rng = random.Random(11)
    worlds = {"W1": {"m1": _t("U1", 2), "m2": _t("U2", 1), "a1": _t("U1", 3, topic=OTHER_TOPIC)},
              "W2": {"m1": _t("U3", 1), "m3": _t("U1", 2), "a2": _t("U2", 1, topic=OTHER_TOPIC)}}
    docs = []
    for topic, seeds, n in ((MEMO_TOPIC, ["m1", "m2", "m3", "corpus"], 70), (OTHER_TOPIC, ["a1", "a2", "corpus"], 45)):
        docs += [_doc(rng.choice(["U1", "U2", "U3"]), rng.choice(seeds), rng.randint(1, 3), topic=topic) for _ in range(n)]
    return worlds, docs, 8


def _shuffled(worlds, rng):
    names = list(worlds)
    rng.shuffle(names)
    out = {}
    for w in names:
        ids = list(worlds[w])
        rng.shuffle(ids)
        out[w] = {d: worlds[w][d] for d in ids}
    return out


C_CASES = {"surplus": _surplus_case, "seed_blocks": lambda: (FOUR, _seed_blocks(), K10)}


@pytest.mark.parametrize("case", sorted(C_CASES))
def test_c_same_result_with_fresh_pools(tmp_path, case):
    worlds, docs, k_max = C_CASES[case]()
    docs, root = _load(tmp_path, case, docs, k_max)
    assert feasible(worlds, docs, k_max)
    first = growth.siblings_all(worlds, Pool(root), k_max)
    again = growth.siblings_all(worlds, Pool(root), k_max)
    assert first == again
    assert {w: growth.siblings(worlds, Pool(root), k_max, w) for w in worlds} == first


@pytest.mark.parametrize("case", sorted(C_CASES))
def test_c_same_result_in_any_insertion_order(tmp_path, case):
    worlds, docs, k_max = C_CASES[case]()
    docs, root = _load(tmp_path, case, docs, k_max)
    assert feasible(worlds, docs, k_max)
    want = growth.siblings_all(worlds, Pool(root), k_max)
    rng = random.Random(5)
    for _ in range(6):
        shuffled = _shuffled(worlds, rng)
        assert growth.siblings_all(shuffled, Pool(root), k_max) == want


# ---- a sibling's unit, readers and versions are its template's ----

def test_sibling_borrows_its_templates_unit_readers_and_versions(tmp_path):
    # rows carry units P1..P4 that no template has; same-unit preference cannot be met
    worlds = {"W1": {"m1": _t("U1", 2), "m2": _t("U2", 1)}, "W2": {"m3": _t("U3", 3), "m4": _t("U4", 1)}}
    k_max = 4
    docs = [_doc(f"P{1 + i % 4}", f"m{1 + (i + 1) % 4}", versions=3) for i in range(12)]
    docs, root = _load(tmp_path, "units", docs, k_max)
    pool = Pool(root)
    full = check_rules(worlds, docs, pool, k_max)
    unit_of = {"m1": "U1", "m2": "U2", "m3": "U3", "m4": "U4"}
    askers = [{"m1": 2}, {"m1": 1, "m4": 1}, {"m2": 1, "m3": 3}, {"m3": 2}, {}, {"m1": 2, "m2": 1, "m3": 3, "m4": 1}]
    for w, sibs in full.items():
        assert growth.unit_of_sibling(sibs, unit_of) == {s.id: unit_of[s.template] for s in sibs}
        assert all(pool.units()[s.pool_doc] != unit_of[s.template] for s in sibs)
        assert growth.unit_mismatch(sibs, worlds[w], pool) == {"siblings": len(sibs), "unit_mismatched": len(sibs), "share": 1.0}
        for visible in askers:
            visible = {d: v for d, v in visible.items() if d in worlds[w]}
            got = growth.readable_at(visible, sibs)
            want = dict(visible)
            want.update({s.id: visible[s.template] for s in sibs if s.template in visible})
            assert got == want  # exactly the template's readers, at the template's readable version
        assert all(s.versions == worlds[w][s.template][2] for s in sibs)


# ---- property test over small random cases ----

N_CASES = 500
GROUPS = [(MEMO, ("memo", "id", "topik-alfa")), (MEMO, ("memo", "id", "topik-beta")),
          (("policy_analysis", "en"), ("analysis", "en", "dom", "obyek-gamma"))]
IDS = ["d1", "d2", "d3", "d4", "d5"]


def _random_case(i):
    """A small seeded case: 1-2 worlds, 2-4 templates each (ids may repeat across worlds), up to 3 groups, versions 1..3, units
    U1..U3, k_max 2..4, and per group about as many pool rows as needed (some short, some over), seeded from the group's templates
    or the corpus; half of the rows are built as the generator does (unit of the template they are for, seed another template, the template's versions)."""
    rng = random.Random(1000 + i)
    k_max = rng.choice([2, 3, 4])
    worlds = {}
    for w in range(rng.choice([1, 1, 2])):
        ts = {}
        for d in rng.sample(IDS, rng.randint(2, 4)):
            group, topic = GROUPS[rng.choice([0, 0, 0, 0, 1, 2])]
            ts[d] = (*group, rng.choice([1, 1, 2, 3]), rng.choice(["U1", "U2", "U3"]), topic)
        worlds[f"W{w + 1}"] = ts
    docs = []
    for group, topic in GROUPS:
        mine = [(w, d, t) for w, ts in worlds.items() for d, t in ts.items() if t[4] == topic]
        n = max(0, (k_max - 1) * len(mine) + rng.choice([-1, 0, 0, 0, 1, 1, 2])) if mine else rng.randint(0, 2)
        ids = sorted({d for _, d, _ in mine}) or ["corpus"]
        for _ in range(n):
            if mine and rng.random() < 0.5:
                _, d, t = rng.choice(mine)
                others = [x for x in ids if x != d] or ["corpus"]
                unit, seed, versions = t[3], rng.choice(others), t[2]
            else:
                unit, seed, versions = rng.choice(["U1", "U2", "U3"]), rng.choice(ids * 6 + ["corpus"]), rng.choice([1, 2, 3, 3, 3])
            docs.append({"type": group[0], "lang": group[1], "unit": unit, "versions": versions, "topic": topic, "seed": seed})
    return worlds, docs, k_max


@pytest.fixture(scope="module")
def random_cases(tmp_path_factory):
    base = tmp_path_factory.mktemp("random")
    out = []
    for i in range(N_CASES):
        worlds, docs, k_max = _random_case(i)
        ids = write_pool(base / f"c{i:03d}", docs, k_max, seed=i)
        out.append((i, worlds, [dict(d, id=x) for d, x in zip(docs, ids)], k_max, base / f"c{i:03d}"))
    return out


def test_property_serves_exactly_the_feasible_cases(random_cases):
    n_ok = n_refused = n_hard = n_cross = 0
    failures = []
    for i, worlds, docs, k_max, root in random_cases:
        ok = feasible(worlds, docs, k_max)
        try:
            if ok:
                n_ok += 1
                n_hard += greedy_refuses(worlds, docs, k_max)
                try:
                    full = check_rules(worlds, docs, Pool(root), k_max)
                except PoolError as e:
                    failures.append(f"case {i}: a valid assignment exists but refused: {e}")
                    continue
                # same unit first, on every served case: no sibling of another unit while a valid row of its unit stays free
                broken = same_unit_first_broken(worlds, docs, full)
                if broken:
                    failures.append(f"case {i}: same unit first broken: {broken[:3]}")
                unit = {d["id"]: str(d["unit"]) for d in docs}
                n_cross += any(unit[s.pool_doc] != str(worlds[w][s.template][3]) for w in full for s in full[w])
            else:
                n_refused += 1
                bad = infeasible_groups(worlds, docs, k_max)
                assert bad
                try:
                    growth.siblings_all(worlds, Pool(root), k_max)
                    failures.append(f"case {i}: no valid assignment exists but not refused")
                except PoolError as e:
                    if not any(g[2][-1] in str(e) for g in bad):
                        failures.append(f"case {i}: refusal names none of the topics with no valid assignment "
                                        f"{[g[2] for g in bad]}: {e}")
        except AssertionError as e:
            failures.append(f"case {i}: rule broken: {e}")
    print(f"\nproperty: {len(random_cases)} cases, served {n_ok} ({n_cross} with a sibling of another unit), refused {n_refused}, "
          f"greedy-hard {n_hard}")
    # the generator covers both outcomes, cases the greedy pass gets wrong, and served cases where the unit rule has work to do
    assert n_ok >= 60 and n_refused >= 30 and n_hard >= 10 and n_cross >= 20, (n_ok, n_refused, n_hard, n_cross)
    assert not failures, f"{len(failures)} of {len(random_cases)} cases fail (served {n_ok}, refused {n_refused}, " \
                         f"greedy-hard {n_hard}):\n" + "\n".join(failures[:15])


def test_closed_form_disagreements_are_counted(random_cases):
    """The closed form against the brute force on every random case: counted and the first 3 printed, not asserted (it is a guard
    only). It must never refuse a case the brute force serves, since (A) and (B) are necessary."""
    disagree = []
    for i, worlds, docs, k_max, _ in random_cases:
        cf, bf = closed_form(worlds, docs, k_max), feasible(worlds, docs, k_max)
        if cf != bf:
            assert cf and not bf, f"case {i}: the closed form refuses a feasible case"
            disagree.append((i, k_max, worlds, [(d["id"], d["topic"][-1], d["versions"], d["seed"]) for d in docs]))
    print(f"\nclosed form disagrees with the brute force on {len(disagree)} of {len(random_cases)} cases")
    for i, k_max, worlds, rows in disagree[:3]:
        print(f"  case {i}: k_max {k_max}; templates "
              f"{ {w: {d: (t[2], t[4][-1]) for d, t in ts.items()} for w, ts in worlds.items()} }; rows (id, topic, versions, seed) {rows}")


def test_closed_form_is_a_guard_only(tmp_path):
    """The closed form (A)+(B) is the generator's quick guard, not the feasibility rule. One group, k_max 2: t of class 1, u of
    class 2; r1 (1 version, seeded from t) and r2 (2 versions, seeded from the non-template x). (A): 2 rows >= 1 version for 2
    templates, 1 row >= 2 versions for 1 template; (B): t and u each have r2. Yet r1 serves nobody (t is its seed, u needs 2
    versions) and r2 cannot serve both: no valid assignment, so the allocation is refused."""
    worlds = {"W": {"t": _t("U1", 1), "u": _t("U1", 2)}}
    docs, root = _load(tmp_path, "guard", [_doc("U1", "t", 1), _doc("U1", "x", 2)], 2)
    assert closed_form(worlds, docs, 2)
    assert not feasible(worlds, docs, 2)
    with pytest.raises(PoolError) as e:
        growth.siblings_all(worlds, Pool(root), 2)
    assert "topik memo" in str(e.value)


@pytest.mark.parametrize("from_m1,served", [(27, True), (28, False)])
def test_memo_boundary_27_served_28_refused(tmp_path, from_m1, served):
    """4 memo templates, k_max 10, 36 rows; from_m1 of them seeded from m1 (unit U1, first in pool order), the rest spread over
    m2..m4. m1 may take 36 - from_m1 rows: 9 at 27 (served), 8 at 28 (refused). Single class, so the closed form is exact here."""
    rest = 36 - from_m1
    seeds = ["m1"] * from_m1 + [f"m{2 + i % 3}" for i in range(rest)]
    docs, root = _load(tmp_path, f"b{from_m1}", [_doc("U1" if s == "m1" else f"U{s[1]}", s) for s in seeds], K10)
    assert closed_form(FOUR, docs, K10) == feasible(FOUR, docs, K10) == served
    if served:
        check_rules(FOUR, docs, Pool(root), K10)
    else:
        with pytest.raises(PoolError) as e:
            growth.siblings_all(FOUR, Pool(root), K10)
        assert "topik memo" in str(e.value)


def test_brute_force_checker_by_hand():
    """The max-flow side on cases small enough to count by hand."""
    one = {"W": {"m1": _t("U1")}}
    docs = [dict(_doc("U1", "m1"), id="g1"), dict(_doc("U1", "x"), id="g2")]
    assert feasible(one, docs, 2) and not feasible(one, docs, 3)
    assert not feasible(one, docs[:1], 2)
    two = {"W": {"m1": _t("U1")}, "V": {"m1": _t("U2")}}  # the same id in two worlds: two templates, both exclude seed m1
    assert not feasible(two, docs, 2)
    assert feasible(two, docs + [dict(_doc("U2", "y"), id="g3")], 2)
    v2 = {"W": {"m1": _t("U1", 2)}}
    assert not feasible(v2, docs, 2) and feasible(v2, docs + [dict(_doc("U1", "x", versions=2), id="g4")], 2)
    assert greedy_refuses(FOUR, [dict(d, id=f"g{i}") for i, d in enumerate(_seed_blocks())], K10)
    assert not greedy_refuses(FOUR, [dict(d, id=f"g{i}") for i, d in enumerate(_guidance_even())], K10)


def test_same_unit_check_catches_a_planted_breach():
    """same_unit_first_broken flags a sibling of another unit while a valid row of its template's unit stays free, and only then."""
    worlds = {"W": {"m1": _t("U1")}}
    docs = [dict(_doc("U2", "x"), id="g1"), dict(_doc("U1", "x"), id="g2"), dict(_doc("U1", "m1"), id="g3")]
    sib = lambda d: {"W": [growth.Sibling(id="m1+1", template="m1", j=1, pool_doc=d, versions=1)]}  # noqa: E731
    assert same_unit_first_broken(worlds, docs, sib("g1")) == [("W", "m1+1", ["g2"])]  # g2 is U1, free and valid
    assert same_unit_first_broken(worlds, docs, sib("g2")) == []
    assert same_unit_first_broken(worlds, docs[:1] + docs[2:], sib("g1")) == []  # g3 is U1 but seeded from m1: not valid
