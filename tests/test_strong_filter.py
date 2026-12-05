"""Filtered search at real selectivity (eval/evalkit/scaling/strong_filter.py): the table of several worlds' passages, each pair's
readable set (the union of what its asker reads in every world), the unit tables, each arm's truth, the leak and plan checks, the
ef read back, the readable share, the --show wording; with no database (fake worlds and
a fake database) and, given DATABASE_URL, end to end on a tiny table in PostgreSQL with pgvector. Also E5World built by name."""
import json
import os
import secrets

import numpy as np
import pytest

import growth_fake
from docflow.stores.search_index import Corpus, Passage
from evalkit.scaling import growth

from docflow.stores.search_index import DIMS
from evalkit.scaling import common, digests
from evalkit.scaling import hnsw as I
from evalkit.scaling import strong_filter as S


class _Timeline:
    def __init__(self, version):
        self.version = version


class _Doc:
    def __init__(self, unit, version=1):
        self.unit = unit
        self.timeline = _Timeline(version)


class _World:
    def __init__(self, documents, readable=None):
        self.documents = documents
        self.readable = readable or {}
        self.users = set(self.readable)

    def visible(self, user):
        return dict(self.readable[user])

    def unit_of(self, doc):
        return doc.unit


def _passage(d, v, i):
    return Passage(d, v, i, (0, 0), f"{d} v{v}", f"{d} passage {i} " + "word " * (i % 5), 0)


class _Corpus:
    """Passages per (document, version), numbered from 0, with texts that BM25 tells apart."""

    def __init__(self, docs):
        self.by = {(d, v): [_passage(d, v, i) for i in range(k)] for d, (_, cv, k) in docs.items() for v in range(1, cv + 1)}

    def passages_of(self, d, v):
        return list(self.by.get((d, v), []))

    def every(self):
        return [p for ps in self.by.values() for p in ps]


class FakeWorld:
    """`docs`: document id -> (unit, current version, passages per version); one pair per entry of `visible` (asker askers[i],
    u<i> by default; question <prefix>q<i>), the asker reading that entry in this world."""

    def __init__(self, prefix, docs, visible, dims=4, seed=0, askers=None, corpus=None):
        askers = askers or [f"u{i}" for i in range(len(visible))]
        self.base = {d: _Doc(u, v) for d, (u, v, _) in docs.items()}
        self.corpus = corpus or _Corpus(docs)  # the placed-document worlds share one corpus, the regulations have their own
        self.world = _World(dict(self.base), dict(zip(askers, visible)))
        self.rows = [(d, v, n) for n, (d, v) in enumerate((d, v) for d, (_, cv, k) in docs.items() for v in range(1, cv + 1) for _ in range(k))]
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((len(self.rows), dims)).astype(np.float32) + 0.5
        self.vectors = x / np.linalg.norm(x, axis=1, keepdims=True)
        self.pairs = [({"id": f"{prefix}q{i}", "text": f"question {prefix}{i}"}, askers[i]) for i in range(len(visible))]
        self.pairs_total = len(self.pairs)
        self.sample = {"questions": [q["id"] for q, _ in self.pairs]}
        self._visible = visible
        self._q = {q["id"]: v for (q, _), v in zip(self.pairs, rng.standard_normal((len(visible), dims)).astype(np.float32))}

    def question_vector(self, q):
        return self._q[q["id"]]

    def visible_base(self):
        return [dict(v) for v in self._visible]


def _worlds():
    a_docs, b_docs = {"a0": ("U0", 2, 2), "a1": ("U1", 1, 1)}, {"b0": ("U1", 1, 2), "b1": ("U0", 1, 1)}
    corpus = _Corpus({**a_docs, **b_docs})
    a = FakeWorld("a", a_docs, [{"a0": 1}, {"a0": 2, "a1": 1}], seed=1, corpus=corpus)
    b = FakeWorld("b", b_docs, [{"b0": 1}, {"b1": 1}], seed=2, askers=["u0", "u2"], corpus=corpus)
    return {"wa": a, "wb": b}  # u0 asks in both worlds; u1 only in wa, u2 only in wb


# The pairs: aq0 (u0), aq1 (u1), bq0 (u0), bq1 (u2); their readable sets, the union over both worlds of what each asker reads there
UNION = [{"a0": 1, "b0": 1}, {"a0": 2, "a1": 1}, {"a0": 1, "b0": 1}, {"b1": 1}]


class _Row:
    def __init__(self, value):
        self.value = value

    def fetchone(self):
        return (self.value,)

    def fetchall(self):
        return self.value


class Fake:
    """The database: tables of loaded rows, distances by row number, the session's hnsw.ef_search (40 until set), each table's HNSW
    graph (a token drawn at each build) and the build record table. `fault`:
    "foreign" (the shared HNSW arm returns an unreadable passage of another world first), "foreign_unit" (the same from a unit table),
    "foreign1000" (the shared arm, at ef 1000 only), "version" (an HNSW list holds another version of a readable document), "ef"
    (the session reports another ef), "no_hnsw_unit" (a unit table's plan does not walk its HNSW index), "no_hnsw_unit1" (the same,
    for the second unit's table only), "no_hnsw_control" (nor the control's), "no_hnsw_hybrid" (nor the hybrid's), "exact_hnsw" (an
    exact plan walks the HNSW index), "narrow" (an HNSW search at ef 40 returns one passage), "deep_unread" (an HNSW list to
    HYBRID_DEPTH holds an unreadable passage), "unordered" (the ef 200 hybrid list comes back out of order), "iterative_off" (the
    session ignores hnsw.iterative_scan) or "lost_row" (a loaded table keeps all but its last row)."""

    def __init__(self, fault=None):
        self.fault, self.tables, self.ef, self.asked, self.hnsw, self.iterative = fault, {}, 40, [], False, "off"
        self.limits = []  # (table, through the index, limit) of every filtered search
        self.events = []  # every search and index build, in order: ("search", through the index) or ("build", table)
        self.graphs = {}  # table -> the token of its HNSW graph
        self.build_rows = None  # the rows of the build record table, or None when there is no such table

    def copy(self):
        """The database as a copy of its data directory restores it."""
        out = Fake(self.fault)
        out.tables = {k: list(v) for k, v in self.tables.items()}
        out.graphs = dict(self.graphs)
        out.build_rows = None if self.build_rows is None else [tuple(r) for r in self.build_rows]
        return out

    def execute(self, sql, *a, **k):
        if sql == "RESET ALL":
            self.ef, self.hnsw, self.iterative = 40, False, "off"
        elif sql == I.HNSW_SETTINGS[0]:
            self.hnsw = True
        elif sql.startswith("SET hnsw.ef_search = "):
            self.ef = int(sql.rsplit(" ", 1)[1])
        elif sql.startswith("SET hnsw.iterative_scan = ") and self.fault != "iterative_off":
            self.iterative = sql.rsplit(" ", 1)[1]
        elif sql == "SHOW hnsw.ef_search":
            return _Row(str(self.ef + 1 if self.fault == "ef" else self.ef))
        elif sql == "SHOW hnsw.iterative_scan":
            return _Row(self.iterative)
        elif sql.startswith(f"CREATE TABLE {S.BUILD_TABLE}"):
            self.build_rows = []
        elif sql.startswith(f"DROP TABLE IF EXISTS {S.BUILD_TABLE}"):
            self.build_rows = None
        elif sql.startswith(f"INSERT INTO {S.BUILD_TABLE}"):
            k_, b_, rec = a[0]
            self.build_rows.append((k_, b_, json.loads(rec)))
        elif sql.startswith(f"SELECT size, build, record FROM {S.BUILD_TABLE}"):
            if self.build_rows is None:
                raise RuntimeError(f'relation "{S.BUILD_TABLE}" does not exist')
            return _Row(json.loads(json.dumps(self.build_rows)))
        return None

    def _table(self, conn, name):
        self.tables[name] = []

    def _load(self, conn, name, rows):
        rows = list(rows)
        self.tables[name].extend(rows[:-1] if self.fault == "lost_row" and len(rows) > 1 else rows)

    def _build(self, conn, name, *a):
        self.events.append(("build", name))
        self.graphs[name] = secrets.token_hex(4)
        return 0.1

    def table_digest(self, conn, name):
        return I.rows_digest(self.tables[name])

    def index_digest(self, conn, name):
        return {"blocks": 1, "sha256": self.graphs[name]}

    def entry_element(self, conn, name):
        rows = self.tables[name]
        return {"measured": True, "why": None, "m": 16, "ef_construction": 64, "entry_block": 1, "entry_offset": 1, "entry_level": 1,
                "entry_doc": rows[0][1], "entry_is_generated": "+" in rows[0][1]}

    def _dist(self, name, r):
        """A row's distance: by its row number, except in arm Y's table, where a passage of the x1 table keeps its x1 distance
        and a generated one lies farther than every x1 row."""
        if name != S.SUBST:
            return 0.1 + r[0] / 1000
        x1 = {np.asarray(x[3], dtype=np.float32).tobytes(): x[0] for x in self.tables[S.SHARED]}
        n = x1.get(np.asarray(r[3], dtype=np.float32).tobytes())
        return 0.1 + n / 1000 if n is not None else 0.5 + r[0] / 1000

    def _nearest(self, conn, name, vec, readable, through_index=False, limit=I.LIMIT):
        self.asked.append((name, through_index, self.ef))
        self.limits.append((name, through_index, limit))
        self.events.append(("search", through_index))
        got = sorted(((self._dist(name, r), r[0], r[1], r[2]) for r in self.tables[name] if readable.get(r[1]) == r[2]),
                     key=lambda t: (t[0], t[1]))[:limit]
        if through_index and ((self.fault == "foreign" and name == S.SHARED) or (self.fault == "foreign_unit" and name != S.SHARED)
                              or (self.fault == "foreign1000" and name == S.SHARED and self.ef == 1000)):
            mine = next(iter(readable))[0]  # the fake worlds' documents start with their world's letter
            other = [r for r in self.tables[name] if r[1][0] != mine and readable.get(r[1]) != r[2]][:1]
            got = [(0.05, r[0], r[1], r[2]) for r in other] + got
        if self.fault == "deep_unread" and through_index and limit == S.HYBRID_DEPTH:
            got = [(0.05, r[0], r[1], r[2]) for r in self.tables[name] if readable.get(r[1]) != r[2]][:1] + got
        if self.fault == "unordered" and through_index and limit == S.HYBRID_DEPTH and self.ef == 200:
            got = got[1:2] + got[:1] + got[2:]  # the first two passages swapped, as a relaxed scan can return them
        if self.fault == "narrow" and through_index and self.ef == 40:
            got = got[:1]
        if self.fault == "version" and through_index:
            got = [(0.05, r[0], r[1], r[2]) for r in self.tables[name] if r[1] in readable and readable[r[1]] != r[2]][:1] + got
        return got[:limit]

    def _nearest_all(self, conn, name, vec, limit=I.LIMIT):
        got = [(0.1 + r[0] / 1000, r[0], r[1], r[2]) for r in self.tables[name]][:limit]
        return got[:2] if self.hnsw and self.ef == 40 else got  # the control at ef 40: a narrow search, the two nearest rows

    def _plan(self, conn, name, vec, readable, through_index, limit=I.LIMIT):
        if not through_index:
            return {f"{name}_hnsw"} if self.fault == "exact_hnsw" else {f"{name}_doc_id_version_idx"}
        if (self.fault == "no_hnsw_unit" and name != S.SHARED) or (self.fault == "no_hnsw_unit1" and name == S.UNIT.format(1)):
            return {f"{name}_pkey"}
        if self.fault == "no_hnsw_hybrid" and limit == S.HYBRID_DEPTH:  # the depth-50 query falls back to exact search
            return {f"{name}_doc_id_version_idx"}
        return {f"{name}_hnsw"}

    def _plan_all(self, conn, name, vec):
        if not self.hnsw:
            return {f"{name}_pkey"}  # the exact pass: a sequential scan
        return {f"{name}_pkey"} if self.fault == "no_hnsw_control" else {f"{name}_hnsw"}


MACHINE = {"provenance": {"commit": "c0ffee", "dirty": False, "tree_id": "t1", "source": "git"}, "data_sha": "d1",
           "conditions_at_start": {"threads": {}}}


def _flat(res):
    """A run of one size with that size's row read at the top as well, as the tests of one size read it."""
    return {**res, **res["sizes"][0]}


def _install(monkeypatch, worlds, f, part=None):
    """The fake worlds and database `f` in place of the real ones (db["f"] is the database every connection reaches)."""
    if part is None:
        monkeypatch.delenv("SCALING_PAIR_SLICE", raising=False)
    else:
        monkeypatch.setenv("SCALING_PAIR_SLICE", part)
    db = {"f": f}
    monkeypatch.setattr(S, "world_of", lambda name: worlds[name])
    monkeypatch.setattr(S, "connect", lambda **k: db["f"])
    monkeypatch.setattr(S, "machine", lambda conn=None: json.loads(json.dumps(MACHINE)))
    monkeypatch.setattr(S, "settle", lambda conn, tables: None)
    monkeypatch.setattr(S, "timed", lambda fn, repeats=3: (fn(), 0.001))
    monkeypatch.setattr(S, "write", lambda path, out: None)
    for name in ("_table", "_load", "_nearest", "_nearest_all", "_plan", "_plan_all", "_build", "table_digest", "index_digest",
                 "entry_element"):
        monkeypatch.setattr(I, name, lambda *a, _n=name, **k: getattr(db["f"], _n)(*a, **k))
    monkeypatch.setattr(I, "_build_units", lambda tables: (db["f"].events.extend(("build", t) for t in tables),
                                                           db["f"].graphs.update({t: secrets.token_hex(4) for t in tables}),
                                                           (0.1, {t: 0.1 for t in tables}))[2])
    monkeypatch.setattr(I, "fingerprint", lambda conn, tables: {t: 1 for t in tables})
    return db


def _fake_run(monkeypatch, worlds=None, fault=None, builds=1, first_pairs=None, sizes=(1,), part=None, flat=True, substitution=False):
    worlds = worlds or _worlds()
    f = Fake(fault)
    _install(monkeypatch, worlds, f, part)
    res = S.run(builds, first_pairs=first_pairs, names=tuple(worlds), sizes=sizes, substitution=substitution)
    return (_flat(res) if flat else res), f


def test_the_table_holds_every_world_s_passages_once():
    w = _worlds()
    rows, vectors, owner = S.union(w)
    assert rows == [(d, v) for x in w.values() for d, v, _ in x.rows]
    assert len(vectors) == len(rows) == 4 + 1 + 2 + 1
    assert owner == {"a0": "wa", "a1": "wa", "b0": "wb", "b1": "wb"}
    assert np.array_equal(vectors, np.concatenate([w["wa"].vectors, w["wb"].vectors]))  # each world's own vectors, in order


def test_each_unit_table_holds_every_world_s_documents_of_that_unit(monkeypatch):
    res, f = _fake_run(monkeypatch)
    assert res["units"] == ["U0", "U1"]  # one table per unit id, shared by every world
    by_unit = {S.UNIT.format(n): {r[1] for r in f.tables[S.UNIT.format(n)]} for n, _ in enumerate(res["units"])}
    assert by_unit == {S.UNIT.format(0): {"a0", "b1"}, S.UNIT.format(1): {"a1", "b0"}}
    assert {r[1] for r in f.tables[S.SHARED]} == {"a0", "a1", "b0", "b1"}


def test_every_arm_is_scored_against_its_own_truth(monkeypatch):
    res, _ = _fake_run(monkeypatch)
    filtered, unfiltered = res["exact"]["results"], res["exact_unfiltered"]["results"]
    assert all(a != b for a, b in zip(filtered, unfiltered))  # the filter changes every pair's top 10
    assert all(filtered[i] != filtered[(i + 1) % 4] for i in range(4))  # and no pair's top 10 is the next pair's
    for be in res["builds"][0]["by_ef"].values():
        # the fake HNSW lists are the exact filtered ones (unit_hnsw: every unit the asker reads, merged); the control the unfiltered
        for a in S.ARMS:
            assert be["arms"][a]["recall"] == [1.0] * 4, a
            assert be["arms"][a]["recall_within_exact_10th"] == [1.0] * 4, a
    for key, be in res["builds"][0]["by_ef"].items():
        # the control is scored against the unfiltered top 10 (8 rows here): at ef 40 it returns rows 0 and 1, so 2/8 for every pair,
        # where the filtered top 10s would give other values (pair 0's holds rows 0, 1, 5 and 6: 0.5)
        assert be["control_unfiltered"]["recall"] == ([0.25] * 4 if key == "40" else [1.0] * 4), key


@pytest.mark.parametrize("fault, message", [
    ("foreign_unit", r"unit_hnsw returned 1 passages the asker may not read"),
    ("foreign1000", r"ef 1000: shared_hnsw returned 1 passages the asker may not read"),
    ("version", r"returned 1 passages the asker may not read"),
    ("no_hnsw_unit", r"unit_hnsw: the HNSW index was not used"),
    ("no_hnsw_unit1", r"unit_hnsw: the HNSW index was not used"),
    ("no_hnsw_control", r"control \(shared_hnsw, no filter\): the HNSW index was not used"),
])
def test_each_fault_of_an_hnsw_list_or_plan_stops_the_run(monkeypatch, fault, message):
    with pytest.raises(SystemExit, match=message):
        _fake_run(monkeypatch, fault=fault)


def test_a_regulation_pair_keeps_its_own_world_s_set_and_its_units(monkeypatch):
    w = _worlds()
    w["regulation_single"] = FakeWorld("r", {"reg-0001/text": ("DJA", 2, 2), "reg-0002/text": ("BPP", 1, 1)},
                                       [{"reg-0001/text": 2}, {"reg-0002/text": 1}], seed=3, askers=["lead_DJA", "inv"])
    res, _ = _fake_run(monkeypatch, w)
    assert res["pair_world"][-2:] == ["regulation_single"] * 2
    # its people are in no other world, so the union is their own world's set
    assert res["readable"][-2:] == [{"reg-0001/text": 2}, {"reg-0002/text": 1}]
    assert res["worlds"]["regulation_single"]["people_also_in_another_world"] == 0
    assert res["units"] == ["BPP", "DJA", "U0", "U1"] and res["documents"] == 6
    reg_results = [x for x, wn in zip(res["exact"]["results"], res["pair_world"]) if wn == "regulation_single"]
    assert [{d for d, _, _ in got} for got in reg_results] == [{"reg-0001/text"}, {"reg-0002/text"}]
    assert {v for got in reg_results[:1] for _, v, _ in got} == {2}
    # their unit arm searches the regulations' own unit tables (DJA's, BPP's), so it finds the exact top 10
    tables = {u: S.UNIT.format(n) for n, u in enumerate(res["units"])}
    for be in res["builds"][0]["by_ef"].values():
        unit = be["arms"]["unit_hnsw"]
        assert unit["indexes_used"][-2:] == [[f"{tables['DJA']}_hnsw"], [f"{tables['BPP']}_hnsw"]]
        assert unit["recall"][-2:] == [1.0, 1.0]


def test_a_document_in_two_worlds_is_refused():
    w = _worlds()
    w["wb"] = FakeWorld("b", {"a1": ("U1", 1, 1)}, [{"a1": 1}])
    with pytest.raises(SystemExit, match="a1 is in two worlds"):
        S.union(w)


def test_a_document_id_holding_the_mark_is_refused():
    w = _worlds()
    w["wb"] = FakeWorld("b", {"b+1": ("U1", 1, 1)}, [{"b+1": 1}])
    with pytest.raises(SystemExit, match="holds '\\+'"):
        S.union(w)


def test_a_unit_that_is_not_a_unit_id_string_stops_the_run(monkeypatch):
    w = _worlds()
    w["wb"].base["b1"].unit = None
    with pytest.raises(SystemExit, match="not a unit id string"):
        _fake_run(monkeypatch, w)


def test_a_leak_is_any_result_outside_the_readable_set():
    got = [(0.1, 0, "a0", 1), (0.2, 1, "a0", 2), (0.3, 2, "b0", 1)]
    assert S.leaks(got, {"a0": 1}) == got[1:]
    assert S.recorded(list(reversed(got))) == [["a0", 1, 0.1], ["a0", 2, 0.2], ["b0", 1, 0.3]]


def test_a_person_in_two_worlds_reads_both_worlds_and_a_person_in_one_reads_one(monkeypatch):
    res, _ = _fake_run(monkeypatch)
    assert res["readable"] == UNION
    assert res["worlds"]["wa"]["people_also_in_another_world"] == 1 and res["worlds"]["wb"]["people_also_in_another_world"] == 1
    assert [{d for d, _, _ in got} for got in res["exact"]["results"]] == [{"a0", "b0"}, {"a0", "a1"}, {"a0", "b0"}, {"b1"}]


def test_a_planted_entry_in_the_union_stops_the_run_before_any_search(monkeypatch):
    real = S.union_readable
    monkeypatch.setattr(S, "union_readable", lambda per_world: {**real(per_world), "b1": 1})  # u0 and u1 do not read b1
    with pytest.raises(SystemExit, match="holds versions no world lets them read"):
        _fake_run(monkeypatch)


def test_a_union_that_drops_an_own_world_entry_stops_the_run(monkeypatch):
    real = S.union_readable
    monkeypatch.setattr(S, "union_readable", lambda per_world: {k: v for k, v in real(per_world).items() if k != "a1"})
    with pytest.raises(SystemExit, match="lacks their own world's entries"):
        _fake_run(monkeypatch)


def test_a_document_read_in_two_worlds_is_refused_in_the_union():
    with pytest.raises(SystemExit, match="documents read in two worlds"):
        S.union_readable([{"a0": 1}, {"a0": 1}])


def test_a_readable_set_holding_another_world_s_document_stops_the_run_before_any_search(monkeypatch):
    w = _worlds()
    w["wa"]._visible[1]["b0"] = 1  # a planted cross-world entry
    with pytest.raises(SystemExit, match="documents of another world"):
        _fake_run(monkeypatch, w)


def test_a_passage_of_another_world_in_a_result_stops_the_run(monkeypatch):
    with pytest.raises(SystemExit, match="shared_hnsw returned 1 passages the asker may not read"):
        _fake_run(monkeypatch, fault="foreign")


def test_with_no_fault_every_list_is_recorded_and_the_file_is_complete(monkeypatch):
    res, f = _fake_run(monkeypatch, builds=2)
    assert res["complete"] and res["pairs"] == 4 and res["pair_world"] == ["wa", "wa", "wb", "wb"]
    assert res["pair_ids"] == [["aq0", "u0"], ["aq1", "u1"], ["bq0", "u0"], ["bq1", "u2"]]
    assert res["exact"]["recall_at_10"]["groups"] == ["aq0", "aq1", "bq0", "bq1"]
    for b in res["builds"]:
        for be in b["by_ef"].values():
            for x in [*be["arms"].values(), be["control_unfiltered"]]:
                assert len(x["results"]) == 4 and "by_share" in x
                assert x["generated_share"] == [0.0] * 4 and x["exact_generated_share"] == [0.0] * 4  # x1: no generated document
                assert x["generated_share_mean"] == 0.0 and x["exact_generated_share_mean"] == 0.0
    for b in res["builds"]:  # each build's record: an id, and every index's digest, metapage and entry element
        assert len(b["build_id"]) == 32 and set(b["index"]) == {S.SHARED, S.UNIT.format(0), S.UNIT.format(1)}
        assert all(x["m"] == 16 and x["ef_construction"] == 64 and x["sha256"] for x in b["index"].values())
    assert res["builds"][0]["build_id"] != res["builds"][1]["build_id"]
    assert res["builds"][0]["index"][S.SHARED]["sha256"] != res["builds"][1]["index"][S.SHARED]["sha256"]
    assert res["world_units"] == ["U0", "U1"] and res["pool_units"] is None and res["pairs_digest"] and res["vectors_digest_by_size"]["1"]
    assert res["versions"] == 5 and res["passages_over_x1"] == 1.0 and res["twin_guard"]["identical"] == 0
    assert "same_results_as_build_1" in res["builds"][1]["by_ef"]["200"]["arms"]["unit_hnsw"]
    assert S.incomplete(res) is None and S.ef_problem(res) is None


def test_the_exact_pass_ends_before_any_hnsw_index_is_built(monkeypatch):
    """Exact search (the filtered top 10 and the exact hybrid's semantic list) runs while no HNSW index exists, so no planner can
    serve it from an approximate index."""
    res, f = _fake_run(monkeypatch, builds=2)
    first_build = next(i for i, e in enumerate(f.events) if e[0] == "build")
    exact = [i for i, e in enumerate(f.events) if e == ("search", False)]
    assert exact and max(exact) < first_build
    assert len(exact) == 2 * res["pairs"]  # each pair's exact top 10 and its exact list to HYBRID_DEPTH, once each
    assert all(e == ("search", True) for e in f.events[first_build:] if e[0] == "search")


def test_every_hnsw_query_runs_at_the_ef_read_back(monkeypatch):
    res, f = _fake_run(monkeypatch)
    for key, be in res["builds"][0]["by_ef"].items():
        assert be["ef_issued"] == [int(key)] * 4
    assert {ef for _, through, ef in f.asked if through} == set(I.EF_SEARCH)
    assert all(ef == 40 for _, through, ef in f.asked if not through)  # the exact pass: no HNSW session


def test_a_session_whose_ef_is_not_the_one_asked_for_stops_the_run(monkeypatch):
    with pytest.raises(SystemExit, match="hnsw.ef_search is"):
        _fake_run(monkeypatch, fault="ef")


def test_the_readable_share_is_the_readable_passages_over_every_passage(monkeypatch):
    res, _ = _fake_run(monkeypatch)
    # 8 passages: a0 v1 x2, a0 v2 x2, a1 v1 x1, b0 v1 x2, b1 v1 x1
    assert res["passages"] == 8
    assert res["readable_share"] == [round(x / 8, 6) for x in (4, 3, 4, 1)]
    assert res["own_world_readable_share"] == [round(x / 8, 6) for x in (2, 3, 2, 1)]


def test_a_pilot_keeps_the_first_pairs_of_each_world(monkeypatch):
    res, _ = _fake_run(monkeypatch, first_pairs=1)
    assert res["pilot_first_pairs"] == 1 and res["pair_ids"] == [["aq0", "u0"], ["bq0", "u0"]]  # every world's first pair
    assert "a pilot: the first 1 pairs of each world" in S.show(res)
    res, _ = _fake_run(monkeypatch, first_pairs=2)
    assert res["pair_ids"] == [["aq0", "u0"], ["aq1", "u1"], ["bq0", "u0"], ["bq1", "u2"]]


def test_a_pilot_is_not_taken_with_a_part(monkeypatch):
    monkeypatch.setenv("SCALING_PAIR_SLICE", "0:2")
    with pytest.raises(SystemExit, match="not taken together with a part"):
        S.run(1, first_pairs=1, names=())


def test_a_run_that_builds_its_own_index_takes_no_part_of_the_pairs(monkeypatch):
    with pytest.raises(SystemExit, match="a part never builds its own index"):
        _fake_run(monkeypatch, part="0:2")


def test_a_part_outside_the_pairs_is_refused(monkeypatch):
    snap = _built(monkeypatch, 1, 1)
    with pytest.raises(SystemExit, match="is not a part of the 4 pairs"):
        _measure(monkeypatch, snap, 1, 1, "2:5")


def test_an_exact_plan_on_the_hnsw_index_stops_the_run(monkeypatch):
    with pytest.raises(SystemExit, match="the exact query walked the HNSW index"):
        _fake_run(monkeypatch, fault="exact_hnsw")


def test_a_table_that_does_not_hold_the_rows_loaded_stops_the_run(monkeypatch):
    with pytest.raises(SystemExit, match=r"table scaling_sf_shared holds 7 rows .* not the 8 rows"):
        _fake_run(monkeypatch, fault="lost_row")


def test_each_world_s_pairs_get_their_own_time_and_recall(monkeypatch):
    res, _ = _fake_run(monkeypatch, fault="narrow", worlds={**_worlds(), **{k: v for k, v in _deep_worlds().items()}})
    be = res["builds"][0]["by_ef"]["40"]
    assert list(be["by_world"]) == ["wa", "wb", "wc"] and be["by_world"]["wc"]["hybrid"]["pairs"] == 1
    for n, idx in (("wa", [0, 1]), ("wb", [2, 3]), ("wc", [4])):
        for a in ("shared_hnsw", "unit_hnsw", "hybrid", "control_unfiltered"):
            node = be["hybrid"] if a == "hybrid" else be["control_unfiltered"] if a == "control_unfiltered" else be["arms"][a]
            assert be["by_world"][n][a]["recall_at_10_mean"] == round(sum(node["recall"][i] for i in idx) / len(idx), 4), (n, a)
            assert be["by_world"][n][a]["pairs"] == len(idx)
        assert res["exact_by_world"][n]["exact"]["pairs"] == len(idx)
    assert "Per world of the pairs" in S.show(res)


def test_show_names_the_study_and_its_sizes_and_claims_no_fit(monkeypatch):
    res, _ = _fake_run(monkeypatch, builds=2)
    text = S.show(json.loads(json.dumps(res)))
    assert text.startswith("# Filtered search at real selectivity at corpus size ×1")
    _grown_install(monkeypatch)
    many, _ = _fake_run(monkeypatch, sizes=(1, 2, 3), flat=False)
    text_many = S.show(json.loads(json.dumps(many)))
    assert text_many.startswith("# Filtered search at real selectivity at corpus sizes ×1…×3")
    assert "## Corpus size ×2" in text_many and "## Corpus size ×3" in text_many
    for t in (text, text_many):
        low = t.lower()
        for word in ("scale", "growth", "grown", "multiple", "slope", "linear"):
            assert word not in low, word
    assert "| shared_hnsw | 2 | 200 |" in text and "control (shared index, no filter)" in text
    assert "Hybrid (the exact keyword list" in text and "Per world of the pairs" in text


def test_show_refuses_an_incomplete_file(monkeypatch):
    res, _ = _fake_run(monkeypatch)
    res["complete"] = False
    with pytest.raises(SystemExit, match="not complete"):
        S.show(res)


def test_the_hybrid_is_the_shipped_fusion_at_the_shipped_depth():
    from docflow.document_service import retrieve
    assert S.fuse is retrieve.fuse and S.HYBRID_DEPTH == retrieve.HYBRID_DEPTH == 50 and S.RRF_K == retrieve.RRF_K == 60


def test_the_hybrid_list_is_retrieve_fuse_of_the_keyword_and_semantic_lists():
    ps = [_passage("a0", 1, i) for i in range(4)]
    keyword = [(9.0, ps[3]), (8.0, ps[0])]
    near = [(0.1, 2, "a0", 1), (0.2, 0, "a0", 1), (0.3, 1, "a0", 1)]  # rows 2, 0, 1
    got = S.fused(keyword, near, ps)
    # reciprocal rank fusion (RRF_K 60): row 0 is 2nd in keyword and 2nd in semantic, so first; then rows 3 and 2 (1st once each,
    # in the order they first appeared), then row 1
    assert got == [("a0", 1, 0), ("a0", 1, 3), ("a0", 1, 2), ("a0", 1, 1)]
    assert S.key_recall(got[:2], got) == 0.5 and S.key_recall([], []) == 1.0


def test_the_fusion_is_retrieve_s_own_with_k_60_where_k_changes_the_order():
    from docflow.document_service import retrieve
    ps = [_passage("a0", 1, i) for i in range(30)]
    x, y = ps[0], ps[1]
    # x is 1st in the keyword list only; y is 14th there and 13th in the semantic list. k 60: y (1/74 + 1/73) > x (1/61), so y
    # first; a k of 10 would put x first (1/11 > 1/24 + 1/23)
    keyword = [(1.0, x)] + [(1.0, ps[i]) for i in range(2, 14)] + [(1.0, y)]
    near_rows = list(range(14, 26)) + [1]
    near = [(0.1 + n / 100, r, "a0", 1) for n, r in enumerate(near_rows)]
    got = S.fused(keyword, near, ps)
    want = [(p.doc, p.version, p.seq) for _, p in retrieve.fuse(keyword, [(1 - d, ps[r]) for d, r, _, _ in near], limit=I.LIMIT)]
    assert got == want and got[0] == ("a0", 1, 1) and got[1] == ("a0", 1, 0)


def test_the_short_counts_tell_the_filter_from_the_search():
    lists = [[1] * 50, [1] * 3, [1] * 3]
    assert S.short_counts(lists, [400, 3, 70]) == {"shorter_than_depth": 2, "shorter_than_available": 1}


def _deep_worlds():
    """One world with 60 passages, the pair reading 30 of them: deeper than a list of 10, shallower than HYBRID_DEPTH."""
    docs = {"c0": ("U0", 1, 30), "c1": ("U1", 1, 30)}
    return {"wc": FakeWorld("c", docs, [{"c0": 1}], seed=4)}


def test_both_hybrid_lists_go_to_the_shipped_depth_and_the_keyword_list_is_the_exact_one(monkeypatch):
    w = _deep_worlds()
    res, f = _fake_run(monkeypatch, w)
    corpus = w["wc"].corpus
    keyword = Corpus(corpus.every()).search("question c0", {"c0": 1}, 50)  # the exact keyword list over the readable passages
    assert res["exact_hybrid"]["keyword_lengths"] == [30]
    deep = [lim for name, through, lim in f.limits if lim != I.LIMIT]
    assert deep and set(deep) == {S.HYBRID_DEPTH}
    assert sum(1 for name, through, lim in f.limits if lim == S.HYBRID_DEPTH and through) == len(I.EF_SEARCH)  # one per ef
    # the truth, computed here: the keyword list and every readable row by distance (the fake's order), both to 50, fused
    passages = corpus.passages_of("c0", 1)
    want = [(p.doc, p.version, p.seq) for _, p in S.fuse(keyword, [(1.0, p) for p in passages][:50], limit=I.LIMIT)]
    assert res["exact_hybrid"]["results"] == [[list(x) for x in want]]
    for be in res["builds"][0]["by_ef"].values():
        assert be["hybrid"]["results"] == res["exact_hybrid"]["results"] and be["hybrid"]["recall"] == [1.0]
        assert be["hybrid"]["iterative_scan"] == ["relaxed_order"] and be["hybrid"]["shorter_than_depth"] == 1
        assert be["hybrid"]["shorter_than_available"] == 0


def test_a_narrow_semantic_list_lowers_the_hybrid_recall_and_is_counted(monkeypatch):
    res, _ = _fake_run(monkeypatch, _deep_worlds(), fault="narrow")
    h40, h200 = (res["builds"][0]["by_ef"][k]["hybrid"] for k in ("40", "200"))
    assert h40["shorter_than_available"] == 1 and h40["recall"][0] < 1.0
    assert h200["shorter_than_available"] == 0 and h200["recall"] == [1.0]


def test_an_unreadable_passage_in_the_hybrid_semantic_list_stops_the_run(monkeypatch):
    with pytest.raises(SystemExit, match=r"hybrid returned \d+ passages the asker may not read"):
        _fake_run(monkeypatch, fault="deep_unread")


def test_a_hybrid_query_that_does_not_walk_the_hnsw_index_stops_the_run(monkeypatch):
    with pytest.raises(SystemExit, match="ef 40: hybrid: the HNSW index was not used"):
        _fake_run(monkeypatch, fault="no_hnsw_hybrid")


def test_the_fused_list_does_not_depend_on_the_order_the_semantic_list_came_back_in():
    ps = [_passage("a0", 1, i) for i in range(12)]
    keyword = [(1.0 / (i + 1), ps[11 - i]) for i in range(12)]
    near = [(0.1 + i / 100, i, "a0", 1) for i in range(12)]
    shuffled = [near[i] for i in (3, 0, 9, 10, 1, 2, 11, 4, 8, 5, 7, 6)]
    assert S.fused(keyword, shuffled, ps) == S.fused(keyword, near, ps)
    swapped = near[:9] + [near[10], near[9]] + near[11:]  # rows 9 and 10 out of order, as a relaxed scan can return them
    assert S.fused(keyword, swapped, ps) == S.fused(keyword, near, ps)


def test_an_out_of_order_hnsw_list_is_counted_and_re_sorted_before_fusion(monkeypatch):
    assert S.in_order([(0.1, 3), (0.1, 4), (0.2, 1)]) and not S.in_order([(0.2, 1), (0.1, 3)])
    res, _ = _fake_run(monkeypatch, _deep_worlds(), fault="unordered")  # one pair; its ef 200 list out of order
    counts = {k: (be["hybrid"]["hnsw_lists"], be["hybrid"]["hnsw_out_of_order"]) for k, be in res["builds"][0]["by_ef"].items()}
    assert counts == {"40": (1, 0), "200": (1, 1), "1000": (1, 0)}
    assert res["builds"][0]["hnsw_order"] == {"hnsw_lists": 3, "hnsw_out_of_order": 1}
    assert res["builds"][0]["by_ef"]["200"]["hybrid"]["recall"] == [1.0]  # re-sorted, it fuses as the exact hybrid does
    assert "HNSW lists re-sorted by distance before fusion, as pgvector advises for relaxed_order" in S.show(res)
    assert "HNSW lists re-sorted by distance before fusion, as pgvector advises for relaxed_order" in " ".join(S.__doc__.split())


def test_a_keyword_list_holding_an_unreadable_passage_stops_the_run(monkeypatch):
    class LeakyCorpus(Corpus):  # the keyword half returns a passage outside the readable set first
        def search(self, text, visible, limit=5):
            outside = next(p for p in self.passages if visible.get(p.doc) != p.version)
            return [(9.0, outside)] + super().search(text, visible, limit)
    monkeypatch.setattr(S, "Corpus", LeakyCorpus)
    with pytest.raises(SystemExit, match="the exact arm returned passages the asker may not read"):
        _fake_run(monkeypatch)


def test_the_hybrid_leak_check_reads_the_keyword_semantic_and_fused_lists():
    p_ok, p_bad = _passage("a0", 1, 0), _passage("b1", 1, 0)
    assert S.hybrid_leaks([(1.0, p_ok)], [(0.1, 0, "a0", 1)], [("a0", 1, 0)], {"a0": 1}) == []
    assert S.hybrid_leaks([(1.0, p_bad)], [], [], {"a0": 1}) == [("b1", 1)]
    assert S.hybrid_leaks([], [(0.1, 3, "b1", 1)], [], {"a0": 1}) == [("b1", 1)]
    assert S.hybrid_leaks([], [], [("a0", 2, 0)], {"a0": 1}) == [("a0", 2)]


def test_the_iterative_scan_recorded_is_the_one_the_session_reports(monkeypatch):
    res, _ = _fake_run(monkeypatch, fault="iterative_off")  # a session that ignores the setting
    assert all(be["hybrid"]["iterative_scan"] == ["off"] * 4 for be in res["builds"][0]["by_ef"].values())


def test_a_readable_set_over_two_corpora_is_one_keyword_ranking_over_its_passages(monkeypatch):
    w = _worlds()
    w["wb"].corpus = _Corpus({"b0": ("U1", 1, 2), "b1": ("U0", 1, 1)})  # u0 reads in both worlds, each with its own corpus
    res, _ = _fake_run(monkeypatch, w)
    every = w["wa"].corpus.every() + w["wb"].corpus.every()
    want = Corpus(every).search("question a0", {"a0": 1, "b0": 1}, 50)  # BM25 over the readable passages alone
    assert res["exact_hybrid"]["keyword_lengths"][0] == len(want) == 2  # the two passages that hold a word of the question


# ── Sizes x k from the pool (tests/growth_fake.py in place of evalkit.scaling.growth), parts and their join ──

class TextPool(growth_fake.FakePool):
    """The fake pool with the texts of its passages and its largest size (as growth.Pool gives them)."""

    def __init__(self, k_max=10, **kw):
        super().__init__(**kw)
        self.k_max = k_max

    def texts(self, rows):
        return [(f"pool {r}", f"generated passage {r} " + "word " * (r % 3)) for r in rows]


def fake_siblings_all(worlds, pool, k):
    """growth.siblings_all over the fake pool: one allocation over every world's templates (growth_fake.siblings reads a template's
    version and unit), each world given the siblings of its own templates."""
    merged = {d: t for w in worlds.values() for d, t in w.items()}
    sibs = growth_fake.siblings(merged, pool, k)
    return {w: [x for x in sibs if x.template in worlds[w]] for w in sorted(worlds)}


META = {d: ("policy_analysis", "id", "analysis", f"Reformasi {d}", "pajak") for d in ("a0", "a1", "b0", "b1", "c0", "c1")}


def _grown_install(monkeypatch, pool=None):
    pool = growth_fake.install(monkeypatch, pool or TextPool())
    monkeypatch.setattr(growth, "siblings_all", fake_siblings_all)
    monkeypatch.setattr(growth, "allocation_digest", lambda worlds, pool: "digest-1")
    monkeypatch.setattr(S, "document_meta", lambda *a: dict(META))
    return pool


def test_the_default_sizes_are_every_whole_size_from_1_to_10():
    assert S.SIZES == tuple(range(1, 11))


def test_size_k_holds_every_world_s_documents_with_their_siblings_read_as_their_templates(monkeypatch):
    _grown_install(monkeypatch)
    res, _ = _fake_run(monkeypatch, sizes=(1, 2, 3), flat=False)
    r1, r2, r3 = res["sizes"]
    assert [r["documents"] for r in res["sizes"]] == [4, 8, 12] and [r["generated_documents"] for r in res["sizes"]] == [0, 4, 8]
    # a sibling's version v has one passage in the fake pool: a0 (2 versions) and the three of 1 version add 5 rows per sibling set
    assert [r["passages"] for r in res["sizes"]] == [8, 13, 18] and r3["generated_passages"] == 10
    assert r1["units"] == r2["units"] == ["U0", "U1"]
    # u0 reads a0 v1 and b0 v1 (one in each world): at x3 also a0+1, a0+2, b0+1 and b0+2 at version 1
    assert r1["readable"][0] == UNION[0]
    assert r3["readable_versions"][0] == 6 and r3["readable_share"][0] == round((4 + 4) / 18, 6)
    got = {d for d, _, _ in r3["exact"]["results"][0]}
    assert got <= {"a0", "b0", "a0+1", "a0+2", "b0+1", "b0+2"} and {"a0+1", "b0+2"} <= got
    for r in res["sizes"]:
        for be in r["builds"][0]["by_ef"].values():
            assert all(x["recall"] == [1.0] * 4 for x in be["arms"].values()) and be["hybrid"]["recall"] == [1.0] * 4


def test_each_size_loads_its_own_tables_with_the_siblings_in_their_template_s_unit(monkeypatch):
    _grown_install(monkeypatch)
    res, f = _fake_run(monkeypatch, sizes=(1, 2), flat=False)
    assert {r[1] for r in f.tables[S.UNIT.format(0)]} == {"a0", "b1", "a0+1", "b1+1"}  # the last size's tables
    assert {r[1] for r in f.tables[S.UNIT.format(1)]} == {"a1", "b0", "a1+1", "b0+1"}


def test_a_sibling_in_two_worlds_stops_the_run(monkeypatch):
    _grown_install(monkeypatch)

    def clash(worlds, pool, k):  # b0's first sibling given the id of a0's
        out = fake_siblings_all(worlds, pool, k)
        i = next(i for i, x in enumerate(out["wb"]) if x.template == "b0")
        x = out["wb"][i]
        out["wb"][i] = growth.Sibling("a0+1", x.template, x.j, x.pool_doc, x.versions)
        return out
    monkeypatch.setattr(growth, "siblings_all", clash)
    with pytest.raises(SystemExit, match="sibling a0\\+1 of wb is already a document of wa"):
        _fake_run(monkeypatch, sizes=(1, 2))


def test_the_siblings_are_drawn_in_one_allocation_over_every_world_s_topic_keyed_templates(monkeypatch):
    _grown_install(monkeypatch)
    calls = []
    monkeypatch.setattr(growth, "siblings_all", lambda worlds, pool, k: calls.append((k, worlds)) or fake_siblings_all(worlds, pool, k))
    res, _ = _fake_run(monkeypatch, sizes=(1, 3), flat=False)
    assert [k for k, _ in calls] == [3]  # one allocation per size above x1, over every world
    worlds = calls[0][1]
    assert sorted(worlds) == ["wa", "wb"] and sorted(worlds["wa"]) == ["a0", "a1"] and sorted(worlds["wb"]) == ["b0", "b1"]
    # (type, language, current version, unit, topic key), the key given by growth.topic_key from the title, domain and kind
    assert worlds["wa"]["a0"] == ("policy_analysis", "id", 2, "U0", growth.topic_key("analysis", "id", "Reformasi a0", "pajak"))
    assert worlds["wb"]["b0"][4] == ("analysis", "id", "pajak", "b0")
    pool_docs = [x.pool_doc for xs in fake_siblings_all(worlds, growth.Pool(), 3).values() for x in xs]
    assert len(set(pool_docs)) == len(pool_docs) == 8 and res["sizes"][1]["generated_documents"] == 8
    assert set(res["sizes"][1]["unit_mismatch"]) == {"wa", "wb"} and res["allocation_digest"] == "digest-1"


def test_a_pool_document_serving_two_siblings_stops_the_run(monkeypatch):
    _grown_install(monkeypatch)
    # each world allocated on its own: both worlds' templates of one class and unit take the same pool documents
    monkeypatch.setattr(growth, "siblings_all", lambda worlds, pool, k: {w: fake_siblings_all({w: worlds[w]}, pool, k)[w] for w in worlds})
    with pytest.raises(SystemExit, match="serves two siblings"):
        _fake_run(monkeypatch, sizes=(1, 2))


def test_a_sibling_whose_template_is_another_world_s_stops_the_run(monkeypatch):
    _grown_install(monkeypatch)
    monkeypatch.setattr(growth, "siblings_all", lambda worlds, pool, k: (lambda o: {"wa": o["wa"] + o["wb"][:1], "wb": o["wb"][1:]})(
        fake_siblings_all(worlds, pool, k)))
    with pytest.raises(SystemExit, match="takes its template b"):
        _fake_run(monkeypatch, sizes=(1, 2))


def test_each_size_records_its_peak_memory_and_every_build_its_wall_time(monkeypatch):
    _grown_install(monkeypatch)
    res, _ = _fake_run(monkeypatch, sizes=(1, 2), builds=2, flat=False)
    for r in res["sizes"]:
        m = r["memory"]
        assert m["ru_maxrss_kb"] > 0 and (m["vm_hwm_kb"] is None or m["vm_hwm_kb"] > 0)
        assert [b["build_s"] for b in r["builds"]] == [{"shared_hnsw": 0.1, "unit_hnsw_wall_s": 0.1}] * 2
        assert all(set(b["unit_build_s"]) == {S.UNIT.format(0), S.UNIT.format(1)} for b in r["builds"])
    assert "peak memory MB (VmHWM)" in S.show(res)


def test_the_corpus_metadata_gives_each_document_its_type_language_kind_title_and_domain(tmp_path):
    (tmp_path / "documents").mkdir()
    (tmp_path / "same_topic_memos").mkdir()
    (tmp_path / "regulations").mkdir()
    (tmp_path / "documents" / "docs.json").write_text(json.dumps({"docs": [{"id": "doc-1", "lang": "id", "topic": "Reformasi pajak", "domain": "taxation"}]}))
    memo = {"id": "tc00-U1", "topic": "Kajian dampak fiskal", "lang": "id"}
    (tmp_path / "same_topic_memos" / "docs.jsonl").write_text("\n".join(json.dumps({**memo, "version": v}) for v in (1, 2)) + "\n")
    (tmp_path / "regulations" / "plan.json").write_text(json.dumps({"regulations": [{"id": "reg-0001", "lang": "id", "title": "tarif bea", "domain": "pajak"}]}))
    assert S.document_meta(tmp_path) == {"doc-1": ("policy_analysis", "id", "analysis", "Reformasi pajak", "taxation"),
                                         "tc00-U1": ("policy_memo", "id", "memo", "Kajian dampak fiskal", None),
                                         "reg-0001/text": ("regulation", "id", "regulation", "tarif bea", "pajak")}
    (tmp_path / "same_topic_memos" / "docs.jsonl").write_text(json.dumps({**memo, "version": 1}) + "\n" + json.dumps({**memo, "topic": "x", "version": 2}) + "\n")
    with pytest.raises(SystemExit, match="two entries in the corpus metadata"):
        S.document_meta(tmp_path)


def test_a_size_beyond_the_pool_is_refused_before_any_table(monkeypatch):
    _grown_install(monkeypatch, TextPool(k_max=3))
    with pytest.raises(SystemExit, match="up to x4 asked for, the pool serves up to x3"):
        _fake_run(monkeypatch, sizes=(1, 4))


def test_a_run_of_size_1_opens_no_pool(monkeypatch):
    monkeypatch.setattr(growth, "Pool", lambda *a, **k: pytest.fail("the pool was opened"))
    res, _ = _fake_run(monkeypatch)
    assert res["pool_k_max"] is None


# ── Build once (build_index), measure on a restored copy (measure), join (join_runs), the substitution control ──

def _built(monkeypatch, k, b, worlds=None, fault=None, pool=None):
    """Build k:b on a fresh fake database (the fake pool installed); returns the database as a copy of its data directory holds it."""
    worlds = worlds or _worlds()
    _grown_install(monkeypatch, pool or TextPool())
    f = Fake(fault)
    _install(monkeypatch, worlds, f)
    S.build_index(k, b, names=tuple(worlds))
    return f.copy()


def _measure(monkeypatch, snap, k, b, part=None, worlds=None, change=None):
    """Measure the part `part` of k:b on a restored copy of `snap` (`change` alters the restored copy first)."""
    worlds = worlds or _worlds()
    f = snap.copy()
    if change:
        change(f)
    _install(monkeypatch, worlds, f, part)
    return S.measure(k, b, names=tuple(worlds)), f


def _parts(monkeypatch, cuts, sizes=(1, 2), builds=1, substitution_cuts=None):
    _grown_install(monkeypatch)
    monkeypatch.setattr(S, "commit_record", lambda: dict(MACHINE["provenance"]))
    out = []
    for k in sizes:
        for b in range(1, builds + 1):
            snap = _built(monkeypatch, k, b)
            out += [json.loads(json.dumps(_measure(monkeypatch, snap, k, b, c)[0])) for c in cuts]
            if k == 1 and substitution_cuts:
                for c in substitution_cuts:
                    f = snap.copy()
                    _install(monkeypatch, _worlds(), f)
                    out.append(json.loads(json.dumps(S.substitution_part(b, c, names=("wa", "wb")))))
    return out


def test_a_part_is_a_slice_of_every_world_s_pairs_taken_together(monkeypatch):
    snap = _built(monkeypatch, 1, 1)
    res, f = _measure(monkeypatch, snap, 1, 1, "1:3")
    res = _flat(res)
    assert res["pair_ids"] == [["aq1", "u1"], ["bq0", "u0"]] and res["part"] == [1, 3] and res["pairs_total"] == 4
    assert res["readable"] == UNION[1:3]
    first = next(ef for _, through, ef in f.asked if through)
    assert first == S.rotated(I.EF_SEARCH, 1)[0]  # the first pair of the part turns as pair 1 of the whole run
    assert not any(e[0] == "build" for e in f.events)  # a part builds nothing
    assert res["builds"][0]["build_id"] == res["build_record"]["build_id"] and res["builds"][0]["index"] == res["build_record"]["built"]["index"]


@pytest.mark.parametrize("change, message", [
    (lambda f: setattr(f, "build_rows", None), "holds no build record"),
    (lambda f: f.build_rows.append(f.build_rows[0]), "holds 2 build records"),
    (lambda f: f.tables[S.SHARED].pop(), "table scaling_sf_shared holds 7 rows"),
    (lambda f: f.tables[S.UNIT.format(1)].__setitem__(0, (0, "a1", 2, f.tables[S.UNIT.format(1)][0][3])), "table scaling_sf_unit_1 holds"),
    (lambda f: f.graphs.update({S.SHARED: "rebuilt"}), "the HNSW index of scaling_sf_shared is not the one built"),
    (lambda f: f.graphs.update({S.UNIT.format(0): "rebuilt"}), "the HNSW index of scaling_sf_unit_0 is not the one built"),
    (lambda f: f.build_rows[0][2].update(pairs_digest="other"), "the build's pairs_digest"),
    (lambda f: f.build_rows[0][2]["counts"].update(vectors_digest="other"), "the build's vectors digest"),
])
def test_a_restored_database_that_is_not_the_build_stops_the_part(monkeypatch, change, message):
    snap = _built(monkeypatch, 1, 1)
    with pytest.raises(SystemExit, match=message):
        _measure(monkeypatch, snap, 1, 1, "0:2", change=change)


def test_a_part_of_another_build_number_or_size_is_refused(monkeypatch):
    snap = _built(monkeypatch, 1, 1)
    with pytest.raises(SystemExit, match="holds build 1:1, not 1:2"):
        _measure(monkeypatch, snap, 1, 2, "0:2")


def test_a_part_of_other_vectors_is_refused(monkeypatch):
    snap = _built(monkeypatch, 1, 1)
    w = _worlds()
    w["wa"].vectors = w["wa"].vectors.copy()
    w["wa"].vectors[0] *= 0.5  # this tree's vectors are not those the build loaded
    with pytest.raises(SystemExit, match="the build's vectors digest"):
        _measure(monkeypatch, snap, 1, 1, "0:2", worlds=w)


def test_the_twin_guard_stops_a_build_on_a_generated_vector_identical_to_a_world_vector(monkeypatch):
    w = _worlds()
    pool = TextPool(twin_of={"g-1-U1-000": w["wa"].vectors[4]})  # the pool document a1's sibling 1 takes holds a world vector
    with pytest.raises(SystemExit, match="the twin guard found 1 generated vectors identical"):
        _built(monkeypatch, 2, 1, worlds=w, pool=pool)
    rec = _built(monkeypatch, 2, 1).build_rows[0][2]
    assert rec["twin_guard"]["identical"] == 0 and rec["twin_guard"]["generated_vectors"] == 5
    assert _built(monkeypatch, 2, 2).build_rows[0][2]["twin_guard"] == {"in_build": 1}  # one guard per size, in build 1


def test_joined_parts_give_what_one_run_of_every_pair_gives(monkeypatch):
    joined = S.join_runs(_parts(monkeypatch, ["2:4", "0:2"], builds=2), sizes=(1, 2), builds=2)
    whole = json.loads(json.dumps(_fake_run(monkeypatch, sizes=(1, 2), builds=2, flat=False)[0]))
    assert joined["pairs"] == 4 and joined["pair_ids"] == whole["pair_ids"] and joined["joined"]["parts"] == 8
    assert joined["vectors_digest_by_size"] == whole["vectors_digest_by_size"] and joined["pairs_digest"] == whole["pairs_digest"]
    for j, w in zip(joined["sizes"], whole["sizes"]):
        for key in ("readable_share", "readable_versions", "own_world_readable_share", "versions", "passages_over_x1", "tables"):
            assert j[key] == w[key], key
        assert j["exact"]["results"] == w["exact"]["results"] and j["exact_hybrid"]["results"] == w["exact_hybrid"]["results"]
        assert j["exact"]["exact_generated_share"] == w["exact"]["exact_generated_share"]
        for b in range(2):
            for key in ("40", "200", "1000"):
                jb, wb = j["builds"][b]["by_ef"][key], w["builds"][b]["by_ef"][key]
                assert jb["ef_issued"] == wb["ef_issued"] and jb["by_world"] == {n: {a: {**c} for a, c in x.items()} for n, x in wb["by_world"].items()}
                for a in S.ARMS:
                    for field in ("recall", "results", "recall_at_10_mean", "recall_at_10_mean_ci95", "short_share", "by_share",
                                  "generated_share", "exact_generated_share_mean"):
                        assert jb["arms"][a][field] == wb["arms"][a][field], (a, field)
                    assert jb["arms"][a]["ms"]["values_ms"] == wb["arms"][a]["ms"]["values_ms"]
                    assert jb["arms"][a].get("same_results_as_build_1") == wb["arms"][a].get("same_results_as_build_1")
                assert jb["control_unfiltered"]["recall"] == wb["control_unfiltered"]["recall"]
                for field in ("recall", "recall_at_10_mean", "shorter_than_depth", "shorter_than_available", "iterative_scan"):
                    assert jb["hybrid"][field] == wb["hybrid"][field], field
    assert S.incomplete(joined) is None and S.ef_problem(joined) is None and "joined from 8 parts" in S.show(joined)


@pytest.mark.parametrize("cuts, message", [
    (["0:3", "2:4"], "a gap or an overlap"),
    (["0:1", "2:4"], "a gap or an overlap"),
    (["0:2", "2:3"], "cover pairs 0:3 of 4"),
])
def test_parts_that_overlap_leave_a_gap_or_fall_short_are_refused(monkeypatch, cuts, message):
    with pytest.raises(SystemExit, match=message):
        S.join_runs(_parts(monkeypatch, cuts), sizes=(1, 2), builds=1)


def test_parts_of_one_size_and_build_from_two_builds_are_refused(monkeypatch):
    _grown_install(monkeypatch)
    monkeypatch.setattr(S, "commit_record", lambda: dict(MACHINE["provenance"]))
    a = json.loads(json.dumps(_measure(monkeypatch, _built(monkeypatch, 1, 1), 1, 1, "0:2")[0]))
    b = json.loads(json.dumps(_measure(monkeypatch, _built(monkeypatch, 1, 1), 1, 1, "2:4")[0]))  # 1:1 built a second time
    with pytest.raises(SystemExit, match="the parts of 1:1 come from different builds"):
        S.join_runs([a, b], sizes=(1,), builds=1)


def test_one_build_filed_under_two_build_numbers_is_refused(monkeypatch):
    ps = _parts(monkeypatch, ["0:4"], sizes=(1,), builds=2)
    ps[1]["build_record"] = json.loads(json.dumps(ps[0]["build_record"]))
    ps[1]["build_record"]["build"] = 2
    with pytest.raises(SystemExit, match="hold one build id"):
        S.join_runs(ps, sizes=(1,), builds=2)


def test_exact_lists_that_differ_between_builds_are_refused(monkeypatch):
    ps = _parts(monkeypatch, ["0:4"], sizes=(1,), builds=2)
    ps[1]["sizes"][0]["exact"]["results"][0][0][2] += 0.5
    with pytest.raises(SystemExit, match=r"the exact lists \(exact\) at size x1 differ between build 1 and build 2"):
        S.join_runs(ps, sizes=(1,), builds=2)


def test_a_missing_build_and_a_part_that_built_its_own_index_are_refused(monkeypatch):
    ps = _parts(monkeypatch, ["0:4"], sizes=(1,), builds=2)
    with pytest.raises(SystemExit, match=r"missing \[\(1, 2\)\]"):
        S.join_runs(ps[:1], sizes=(1,), builds=2)
    whole = json.loads(json.dumps(_fake_run(monkeypatch, flat=False)[0]))
    with pytest.raises(SystemExit, match="not a part of a restored build"):
        S.join_runs([ps[0], whole], sizes=(1,), builds=1)


def test_parts_of_other_commits_trees_samples_or_digests_are_refused(monkeypatch):
    for change, message in ((lambda r: r["machine"]["provenance"].update(commit="other"), "different trees"),
                            (lambda r: r["machine"]["provenance"].update(tree_id="t2"), "different trees"),
                            (lambda r: r["machine"]["provenance"].update(dirty=True), "not made in a tree known"),
                            (lambda r: r["worlds"]["wa"]["sample"].update(questions=["x"]), "differ in worlds"),
                            (lambda r: r.update(allocation_digest="digest-2"), "differ in allocation_digest"),
                            (lambda r: r.update(complete=False), "is not complete")):
        ps = _parts(monkeypatch, ["0:2", "2:4"], sizes=(1,))
        change(ps[1])
        with pytest.raises(SystemExit, match=message):
            S.join_runs(ps, sizes=(1,), builds=1)


def test_the_join_refuses_a_cost_study_file_with_other_digests(monkeypatch, tmp_path):
    ps = _parts(monkeypatch, ["0:4"], sizes=(1, 2))
    joined = S.join_runs(ps, sizes=(1, 2), builds=1)
    same = tmp_path / "cost.json"
    same.write_text(json.dumps({k: joined[k] for k in ("allocation_digest", "pairs_digest")} | {"vectors_digest_by_size": {"2": joined["vectors_digest_by_size"]["2"]}}))
    S.join_runs(ps, sizes=(1, 2), builds=1, against=[str(same)])
    for key, value, message in (("pairs_digest", "x", "pairs_digest differs"), ("vectors_digest_by_size", {"2": "x"}, "the vectors at size x2 differ"),
                                ("vectors_digest_by_size", {"5": "x"}, "no size holds a vectors digest in both")):
        other = tmp_path / f"cost_{key}_{len(str(value))}.json"
        other.write_text(json.dumps({**json.loads(same.read_text()), key: value}))
        with pytest.raises(SystemExit, match=message):
            S.join_runs(ps, sizes=(1, 2), builds=1, against=[str(other)])


def test_the_digests_tool_compares_result_files(tmp_path):
    a = {"allocation_digest": "a", "pairs_digest": "p", "vectors_digest_by_size": {"1": "v1", "2": "v2"}}
    assert digests.compare(a, {**a, "vectors_digest_by_size": {"2": "v2"}}) == []
    assert digests.compare(a, {**a, "allocation_digest": "b"}) == ["allocation_digest differs: a and b"]
    assert digests.compare(a, {"pairs_digest": "p"})[0] == "allocation_digest is missing"
    for name, d in (("a.json", a), ("b.json", a), ("c.json", {**a, "pairs_digest": "q"})):
        (tmp_path / name).write_text(json.dumps(d))
    digests.check([tmp_path / "a.json", tmp_path / "b.json"])
    with pytest.raises(SystemExit, match="pairs_digest differs"):
        digests.check([tmp_path / "a.json", tmp_path / "c.json"])
    assert digests.pairs_digest(["w"], [["q", "u"]]) != digests.pairs_digest(["w"], [["q", "v"]])
    v = np.arange(12, dtype=np.float32).reshape(3, 4)
    rows = [("a", 1), ("b", 1), ("a", 1)]
    d = digests.vectors_digest(rows, v)
    assert d == digests.vectors_digest([rows[1], rows[0], rows[2]], v[[1, 0, 2]])  # the order stored does not matter
    assert d != digests.vectors_digest([rows[0], rows[2], rows[1]], v[[2, 0, 1]])  # the place within a version does
    assert d != digests.vectors_digest(rows, v + 1)


def test_the_substitution_control_replaces_the_documents_the_asker_may_not_read(monkeypatch):
    _grown_install(monkeypatch)
    res, f = _fake_run(monkeypatch, sizes=(1,), builds=2, flat=False, substitution=True)
    sub = res["substitution"]["builds"]
    assert [x["build"] for x in sub] == [1, 2] and sub[0]["x_build_id"] == res["sizes"][0]["builds"][0]["build_id"]
    # askers u0 (reads a0 v1, b0 v1), u1 (a0 v2, a1 v1), u2 (b1 v1): the other documents replaced by their sibling 1
    got = {a["asker"]: a for a in sub[0]["askers"]}
    assert sorted(got) == ["u0", "u1", "u2"] and [got[u]["replaced_documents"] for u in ("u0", "u1", "u2")] == [2, 2, 3]
    assert got["u0"]["pair_ids"] == [["aq0", "u0"], ["bq0", "u0"]]
    # a sibling holds one passage per version in the fake pool: u2's Y replaces a0 (2 versions, 4 passages), a1 and b0 (2 passages)
    assert got["u2"]["passages"] == {"X": 8, "Y": 8 - 4 + 2 - 1 + 1 - 2 + 1}
    for ef, s in sub[0]["by_ef"].items():
        assert s["pairs"] == 4 and s["recall_X_mean"] == s["recall_Y_mean"] == 1.0 and s["difference_mean"] == 0.0
    assert S.incomplete(res) is None and "Substitution control at ×1" in S.show(res)


def test_the_substitution_control_stops_when_the_asker_would_read_other_passages(monkeypatch):
    _grown_install(monkeypatch)
    from evalkit.scaling import substitution as SB
    real = SB.substituted

    def leaky(rows, vectors, readable, first, pool):  # a planted Y that also replaces a document the asker reads
        return real(rows, vectors, {k: v for k, v in list(readable.items())[1:]}, first, pool)
    monkeypatch.setattr(SB, "substituted", leaky)
    with pytest.raises(SystemExit, match="replace a readable document|does not read the same passages in X and Y"):
        _fake_run(monkeypatch, sizes=(1,), substitution=True)


def test_the_substitution_control_stops_when_an_exact_list_differs(monkeypatch):
    _grown_install(monkeypatch)
    f = Fake()
    real = f._nearest

    def nearest(conn, name, vec, readable, through_index=False, limit=I.LIMIT):  # arm Y's exact list one passage short
        got = real(conn, name, vec, readable, through_index, limit)
        return got[:-1] if name == S.SUBST and not through_index else got
    f._nearest = nearest
    _install(monkeypatch, _worlds(), f)
    with pytest.raises(SystemExit, match="the exact top 10 differs between X and Y"):
        S.run(1, names=("wa", "wb"), sizes=(1,), substitution=True)


def test_the_substitution_parts_join_on_the_x1_build_they_name(monkeypatch):
    ps = _parts(monkeypatch, ["0:4"], sizes=(1,), builds=2, substitution_cuts=["0:1", "1:3"])
    joined = S.join_runs(ps, sizes=(1,), builds=2, substitution=True)
    whole = json.loads(json.dumps(_fake_run(monkeypatch, sizes=(1,), builds=2, flat=False, substitution=True)[0]))
    for j, w in zip(joined["substitution"]["builds"], whole["substitution"]["builds"]):
        assert j["by_ef"] == w["by_ef"] and [a["asker"] for a in j["askers"]] == [a["asker"] for a in w["askers"]]
    assert S.incomplete(joined) is None
    with pytest.raises(SystemExit, match="cover askers 0:1 of 3"):
        S.join_runs([p for p in ps if p.get("study") != "strong_filter_substitution" or p["substitution"]["askers_part"] != [1, 3]],
                    sizes=(1,), builds=2, substitution=True)
    bad = json.loads(json.dumps(ps))
    sub = next(p for p in bad if p.get("study") == "strong_filter_substitution" and p["substitution"]["build"] == 2)
    sub["substitution"]["x_build_id"] = joined["sizes"][0]["builds"][0]["build_id"]  # build 2's part naming build 1's index
    with pytest.raises(SystemExit, match="arm X is not the x1 build 2"):
        S.join_runs(bad, sizes=(1,), builds=2, substitution=True)
    with pytest.raises(SystemExit, match="the substitution control was not asked for"):
        S.join_runs(ps, sizes=(1,), builds=2)


def test_building_a_world_sets_the_part_aside(monkeypatch):
    seen = []
    monkeypatch.setattr(S, "E5World", lambda name: seen.append(os.environ.get("SCALING_PAIR_SLICE")) or name)
    monkeypatch.setenv("SCALING_PAIR_SLICE", "0:2")
    assert S.world_of("wa") == "wa" and seen == [None] and os.environ["SCALING_PAIR_SLICE"] == "0:2"


def test_an_e5_world_is_built_by_name_with_one_setup(monkeypatch):
    calls = []

    class Corpus:  # each world its own corpus (as the regulations have theirs), with its own vectors and row numbers
        def __init__(self, base, rows):
            self._embeddings = np.arange(rows * DIMS, dtype=np.float32) + base
            self.rows = rows

        def passages_of(self, d, v):
            return [type("P", (), {"doc": d, "version": v, "row": self.rows - 1})()]

    corpora = {"w1": Corpus(0.0, 1), "w2": Corpus(1e6, 3), "regulation_single": Corpus(2e6, 2)}

    def world_pairs(name):
        calls.append(name)
        return _World({f"d-{name}": _Doc("U0")}), corpora.get(name, corpora["w1"]), []

    monkeypatch.setattr(common.U, "G", {})
    # the setup holds the placed worlds' corpus (w1's here) and the regulations' own
    monkeypatch.setattr(common.U, "setup", lambda: (calls.append("setup"), common.U.G.update(syn=({}, corpora["w1"]),
                                                                                             reg=(None, corpora["regulation_single"]))))
    monkeypatch.setattr(common, "world_pairs", world_pairs)
    monkeypatch.setattr(common, "sample_of", lambda name, pairs: {"questions": []})
    monkeypatch.setattr(common, "check_sample", lambda name, sample: None)
    monkeypatch.delenv("SCALING_PAIR_SLICE", raising=False)
    a, b = common.E5World("w1"), common.E5World("w2")
    assert calls == ["setup", "w1", "w2"] and (a.name, b.name) == ("w1", "w2")
    assert a.rows == [("d-w1", 1, 0)] and b.rows == [("d-w2", 1, 2)]
    assert np.array_equal(a.vectors[0], corpora["w1"]._embeddings[:DIMS])
    assert np.array_equal(b.vectors[0], corpora["w2"]._embeddings[2 * DIMS:3 * DIMS])
    r = common.E5World("regulation_single")  # the regulations' rows carry their own corpus's stored vectors and row numbers
    assert r.rows == [("d-regulation_single", 1, 1)]
    assert np.array_equal(r.vectors[0], corpora["regulation_single"]._embeddings[DIMS:2 * DIMS])
    assert not np.array_equal(r.vectors[0], corpora["w1"]._embeddings[:DIMS])
    assert calls == ["setup", "w1", "w2", "regulation_single"]
    c = common.E5World()  # no name: the world WF, with the setup loaded anew as before
    assert calls[-2:] == ["setup", common.WF] and c.name == common.WF


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="needs DATABASE_URL (PostgreSQL with pgvector)")
def test_the_run_end_to_end_on_a_tiny_table_in_postgresql(monkeypatch):
    monkeypatch.delenv("SCALING_PAIR_SLICE", raising=False)
    tag = secrets.token_hex(3)
    monkeypatch.setattr(S, "SHARED", f"sf_test_{tag}_shared")
    monkeypatch.setattr(S, "UNIT", f"sf_test_{tag}_unit_{{}}")
    a_docs = {f"a{i}": (f"U{i % 2}", 1 + i % 2, 3) for i in range(30)}
    b_docs = {f"b{i}": (f"U{i % 2}", 1, 3) for i in range(30)}
    corpus = _Corpus({**a_docs, **b_docs})
    a = FakeWorld("a", a_docs, [{f"a{i}": 1 for i in range(0, 30, 3)}, {"a1": 2, "a3": 2}], dims=DIMS, seed=5, corpus=corpus)
    b = FakeWorld("b", b_docs, [{f"b{i}": 1 for i in range(10)}], dims=DIMS, seed=6, corpus=corpus)
    worlds = {"wa": a, "wb": b}
    monkeypatch.setattr(S, "world_of", lambda name: worlds[name])
    monkeypatch.setattr(S, "machine", lambda conn=None: {})
    loaded = {}
    real_load = I._load

    def load(conn, name, rows):  # what each table holds once loaded, read back from the database
        real_load(conn, name, rows)
        loaded[name] = {r[0] for r in conn.execute(f"SELECT DISTINCT doc_id FROM {name}").fetchall()}
    monkeypatch.setattr(I, "_load", load)
    res = _flat(S.run(1, names=("wa", "wb"), sizes=(1,)))
    docs_of = {u: {d for d, (uu, _, _) in {**a_docs, **b_docs}.items() if uu == u} for u in ("U0", "U1")}
    assert res["units"] == ["U0", "U1"]
    assert {u: loaded[S.UNIT.format(n)] for n, u in enumerate(res["units"])} == docs_of
    assert loaded[S.SHARED] == set(a_docs) | set(b_docs)
    for a_ in S.ARMS:  # at ef 1000 the tiny graphs are searched whole: both arms find the exact top 10
        assert res["builds"][0]["by_ef"]["1000"]["arms"][a_]["recall_at_10_mean"] >= 0.99, a_
    rows, vectors, _ = S.union({"wa": FakeWorld("a", a_docs, [], dims=DIMS, seed=5), "wb": FakeWorld("b", b_docs, [], dims=DIMS, seed=6)})
    assert res["complete"] and res["pairs"] == 3 and res["passages"] == len(rows) == 15 * 3 + 15 * 6 + 30 * 3
    qs = [a.question_vector({"id": "aq0"}), a.question_vector({"id": "aq1"}), b.question_vector({"id": "bq0"})]
    own = a.visible_base() + b.visible_base()
    vis = [{**own[0], **own[2]}, own[1], {**own[0], **own[2]}]  # u0 asks in both worlds
    assert res["readable"] == vis
    for p, (q, v) in enumerate(zip(qs, vis)):  # exact is the brute-force filtered top 10
        dist = 1 - (vectors @ q) / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q))
        want = sorted((j for j, (d, ver) in enumerate(rows) if v.get(d) == ver), key=lambda j: dist[j])[:I.LIMIT]
        assert [(d, ver) for d, ver, _ in res["exact"]["results"][p]] == [rows[j] for j in want]
        assert res["readable_share"][p] == round(sum(1 for d, ver in rows if v.get(d) == ver) / len(rows), 6)
    for key, be in res["builds"][0]["by_ef"].items():
        assert be["ef_issued"] == [int(key)] * 3
        for x in be["arms"].values():
            assert x["leaks"] == 0 and all(any(i.endswith("_hnsw") for i in u) for u in x["indexes_used"])
    assert S.show(res).startswith("# Filtered search")
    conn = common.connect()
    left = conn.execute("SELECT count(*) FROM pg_tables WHERE tablename LIKE %s", (f"sf_test_{tag}%",)).fetchone()[0]
    conn.close()
    assert left == 0


def test_two_people_who_share_an_id_with_different_records_are_two_askers(monkeypatch):
    from docflow.stores.people_roles_units import User
    w = _worlds()
    w["wa"].world.users = {"u0": User("u0", unit="U1"), "u1": User("u1")}
    w["wb"].world.users = {"u0": User("u0", unit="U3"), "u2": User("u2")}  # another person under the id u0
    assert S.person_ids(w) == {("wa", "u0"): "u0@wa", ("wb", "u0"): "u0@wb", ("wa", "u1"): "u1", ("wb", "u2"): "u2"}
    res, _ = _fake_run(monkeypatch, w)
    assert res["pair_ids"] == [["aq0", "u0@wa"], ["aq1", "u1"], ["bq0", "u0@wb"], ["bq1", "u2"]]
    assert res["readable"] == [{"a0": 1}, UNION[1], {"b0": 1}, UNION[3]]  # each reads only their own world's documents
    assert [{d for d, _, _ in got} for got in res["exact"]["results"]] == [{"a0"}, {"a0", "a1"}, {"b0"}, {"b1"}]
    assert res["people_qualified"] == ["u0@wa", "u0@wb"] and res["askers_qualified"] == ["u0@wa", "u0@wb"]
    assert res["worlds"]["wa"]["people_also_in_another_world"] == 0
    # the same record in both worlds: one person, whose readable set is the union
    w = _worlds()
    w["wa"].world.users = {"u0": User("u0", unit="U1"), "u1": User("u1")}
    w["wb"].world.users = {"u0": User("u0", unit="U1"), "u2": User("u2")}
    res, _ = _fake_run(monkeypatch, w)
    assert res["readable"] == UNION and res["askers_qualified"] == []


def test_a_qualified_id_that_is_another_person_s_id_stops_the_run():
    from docflow.stores.people_roles_units import User
    w = _worlds()
    w["wa"].world.users = {"u0": User("u0", unit="U1"), "u0@wb": User("u0@wb")}
    w["wb"].world.users = {"u0": User("u0", unit="U3")}
    with pytest.raises(SystemExit, match="are ids of other people"):
        S.person_ids(w)


def test_every_e5_world_is_in_the_table_the_regulations_included():
    from evalkit.scaling import sample
    assert S.WORLDS == sample.WORLDS and S.WORLDS[-1] == "regulation_single"
