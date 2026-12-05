"""Search with no access control, exact against approximate (pgvector HNSW): every passage of a namespace is ranked, with no visible
list, once by the engine's exact whole-unit search and once through the HNSW index. The part "nofilter" of the approximate-index arm
(`ann.py`); the record format is in ANN_RECORDS.md. The engine's code is not changed.

    python -m evalkit.doccost.ann_nofilter build --dsn DSN --namespace union_latest --out build_latest.json
    python -m evalkit.doccost.ann_nofilter run   --dsn DSN --namespace union --files FILES --pairs pairs.json --size x1 \\
                                                 [--start 0 --end 120] [--modes NE,N40,N200,NP40,NP200] [--repetitions 3] --out nofilter_union_x1.json

`build` is `ann.build` (the same index, the same parameters) on the given namespace; a namespace the main arm has already indexed needs
no second build. `run` writes `<out>.rows.jsonl` (one header line, then one line per pair per mode) and `<out>` (the header with counts).

What is the engine's and what is the arm's
-------------------------------------------
Exact (mode NE): the engine's own whole-unit searches, `PartitionedIndex.similar` and `.search` with `units=` every unit of the
namespace on a repository with `fold_visible_filter` set (the engine's statements, the visible-list condition folded away): the
semantic top 10, the semantic list of depth HYBRID_DEPTH, the keyword list of depth HYBRID_DEPTH, and the two lists fused by the
engine's `retrieve.fuse` to the hybrid top 10. `retrieve.hybrid` itself is not called: it takes a visible set of one version per
document, and here every stored version is ranked; `fuse`, the depth constant and the cut are the ones `hybrid` uses.

Approximate (modes N40, N200, NP40, NP200): per unit the arm's statement with no visible-list condition (`ann.statement(table,
filtered=False)` through `ann.unit_search`), the units' lists merged by the engine's whole-unit sort key (similarity, then row;
`ann.merge_by_row`), so equal similarities are ordered by the engine's key after the index has returned. N40 and N200 force the index
the way the main arm does (enable_sort = off) at hnsw.ef_search 40 and 200; NP40 and NP200 leave the planner free at the same two
values. The plan each unit's statement used is recorded (EXPLAIN ANALYZE, untimed). Hybrid: the engine's keyword list and the
approximate semantic list of depth HYBRID_DEPTH through `fuse`, top 10. With hnsw.iterative_scan off one index scan yields at most
hnsw.ef_search rows, so a unit's list of depth 50 holds at most 40 rows at ef_search 40 (`short50`, `rows50`, `delivered50` per unit).

Nothing here depends on the asker: every distinct question of the chosen pairs is computed once and its result is written on the line
of every pair of that question (pair index, question, asker, target, third, workflow). Rows are stored as [document, version, passage
seq, score]; whether a target document is found (any version of it among the top k) is scored elsewhere from these rows.

Equal similarities at the cut: `tie_at_cut10` / `tie_at_cut50` (an equal score straddles the cut) and `equal_at_cut10` /
`equal_at_cut50`: the rows kept that have the score of the last returned row, the rows after the cut with that score, and the pairs
of rows among them. For the exact search the rows after the cut are seen through the engine's list one deeper than the hybrid depth
(so at most 41 rows after the 10th and one after the 50th); for an approximate search through the rows the units returned at that
limit and the merge cut away.

Times: per question every mode once untimed, then `repetitions` timed passes with the order of the modes rotated each pass; in a pass
a mode's semantic search (top 10) is timed, then its hybrid search (keyword list, semantic list of depth 50, fusion). Times are of
this machine and this run only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import ann, pairs as pairs_mod, record, store

K = ann.K
PART = "nofilter"
EXACT = "NE"
MODES = {"NE": "exact, no access control: the engine's own whole-unit statements over every unit",
         "N40": "approximate, no access control, index forced by planner settings (enable_sort = off), hnsw.ef_search 40",
         "N200": "approximate, no access control, index forced by planner settings (enable_sort = off), hnsw.ef_search 200",
         "NP40": "approximate, no access control, planner left alone, hnsw.ef_search 40",
         "NP200": "approximate, no access control, planner left alone, hnsw.ef_search 200"}
# the forced and the free settings are the main arm's (its modes AF and A), with hnsw.ef_search set to 40 or 200
SETTINGS = {"NE": {},
            "N40": {**ann.SETTINGS["AF"], "hnsw.ef_search": "40"},
            "N200": {**ann.SETTINGS["AF"], "hnsw.ef_search": "200"},
            "NP40": {**ann.SETTINGS["A"], "hnsw.ef_search": "40"},
            "NP200": {**ann.SETTINGS["A"], "hnsw.ef_search": "200"}}


def hybrid_depth() -> int:
    """The depth of each list the engine's hybrid search fuses."""
    from docflow.document_service.retrieve import HYBRID_DEPTH

    return HYBRID_DEPTH


def open_whole(dsn: str, ns: str, files: str | Path):
    """(repository, the engine's partitioned index on it, its units) with the visible-list condition folded away, so the units are
    searched whole. The repository refuses a person's visible list while it is so marked."""
    from docflow.document_service.retrieve import PartitionedIndex

    repo = store.open_repository(dsn, ns, files)
    repo.fold_visible_filter = True
    return repo, PartitionedIndex(repo), list(repo.units())


def equal_at_cut(scored: list, limit: int) -> dict:
    """Of a sorted, uncut list of (score, passage): the rows among the first `limit` with the score of the last returned row (`kept`),
    the rows after the cut with that score (`cut_away`), and the pairs of rows among all of them (`pairs`)."""
    top = scored[:limit]
    if not top:
        return {"kept": 0, "cut_away": 0, "pairs": 0}
    last = top[-1][0]
    kept = sum(1 for s, _ in top if s == last)
    away = sum(1 for s, _ in scored[limit:] if s == last)
    n = kept + away
    return {"kept": kept, "cut_away": away, "pairs": n * (n - 1) // 2}


# ── exact: the engine's own whole-unit searches ────────────────────────────────────────────────────────────────────────────

def exact_semantic(index, units, vector, limit: int) -> list:
    """The engine's whole-unit search by meaning over `units`: [(similarity, passage)], best first, ties by row."""
    return index.similar(vector, {}, limit, units=units)


def exact_keyword(index, units, query: str, limit: int) -> list:
    """The engine's whole-unit keyword search over `units` (BM25 over every stored passage of them)."""
    return index.search(query, {}, limit, units=units)


def exact_hybrid(index, units, query: str, vector, k: int = K) -> list:
    """Keyword list and semantic list of the engine's hybrid depth, fused by the engine's `fuse`, cut to `k`."""
    from docflow.document_service.retrieve import HYBRID_DEPTH, fuse

    return fuse(exact_keyword(index, units, query, HYBRID_DEPTH), exact_semantic(index, units, vector, HYBRID_DEPTH), limit=k)


def exact(index, units, query: str, vector, k: int = K) -> dict:
    """Every exact list of one question: `top10` (semantic, limit k), `rows50` (semantic, the hybrid depth), `beyond` (semantic, one
    deeper than the hybrid depth: only to see equal scores at the cuts), `keyword50`, `hybrid` (fused, cut to k) and `fused` (uncut)."""
    from docflow.document_service.retrieve import HYBRID_DEPTH, fuse

    # one exact search one deeper than the hybrid depth; the top k and the depth-50 list are its prefixes (the engine's whole-unit
    # search keeps the order (similarity, row) at every limit)
    beyond = exact_semantic(index, units, vector, HYBRID_DEPTH + 1)
    rows50 = beyond[:HYBRID_DEPTH]
    keyword = exact_keyword(index, units, query, HYBRID_DEPTH)
    return {"top10": beyond[:k], "rows50": rows50, "beyond": beyond, "keyword50": keyword,
            "hybrid": fuse(keyword, rows50, limit=k), "fused": fuse(keyword, rows50)}


def exact_by_reference(repo, index, units, query: str, vector, k: int = K) -> dict:
    """The exact lists of one question when the HNSW index exists (approximate-mode run): the semantic lists from a statement no index
    can serve (ordering `+ 0`), per unit, merged by (similarity, row), one deeper than the hybrid depth; the keyword list from the
    engine (keyword search does not use the vector index). The exact mode itself (NE) is made before the index is built."""
    from psycopg import sql
    from docflow.document_service.retrieve import HYBRID_DEPTH, fuse
    from docflow.stores.postgres_repository import vector_literal

    q = vector_literal(vector)
    lists = []
    for unit in sorted(units):
        table = repo._x(unit, "chunks")
        plain = ann.statement(table, filtered=False, index_usable=False)
        with repo._read() as conn:
            if ann.uses_index(conn.execute(sql.SQL("EXPLAIN (FORMAT JSON) ") + plain, (q, q, HYBRID_DEPTH + 1), prepare=False).fetchone()[0]):
                raise RuntimeError("the reference statement scanned the HNSW index")
            rows = conn.execute(plain, (q, q, HYBRID_DEPTH + 1), prepare=False).fetchall()
        lists.append([(float(r[7]), _passage_of(r)) for r in rows])
    beyond = ann.merge_by_row(lists, HYBRID_DEPTH + 1)
    rows50 = beyond[:HYBRID_DEPTH]
    keyword = exact_keyword(index, units, query, HYBRID_DEPTH)
    return {"top10": beyond[:k], "rows50": rows50, "beyond": beyond, "keyword50": keyword,
            "hybrid": fuse(keyword, rows50, limit=k), "fused": fuse(keyword, rows50)}


def exact_proof(repo, units, vector, beyond: list) -> dict:
    """The exact rows are exact: per unit the plan of the engine's whole-unit statement (ordering `embedding <=> q, row_no`, no
    visible-list condition) scans no HNSW index (EXPLAIN, not run), and the per-unit lists of a statement no index can serve
    (ordering `+ 0`), merged by (similarity, row), hold the same passages as the engine's list (ties at the cut aside)."""
    from psycopg import sql
    from docflow.stores.postgres_repository import vector_literal

    q = vector_literal(vector)
    hnsw, lists = 0, []
    for unit in sorted(units):
        table = repo._x(unit, "chunks")
        engine = sql.SQL("SELECT " + ann.COLUMNS + ", 1 - (embedding <=> %s::vector) AS similarity FROM {} WHERE embedding IS NOT NULL "
                         "ORDER BY embedding <=> %s::vector, row_no LIMIT %s").format(table)
        plain = ann.statement(table, filtered=False, index_usable=False)
        with repo._read() as conn:
            hnsw += ann.uses_index(conn.execute(sql.SQL("EXPLAIN (FORMAT JSON) ") + engine, (q, q, len(beyond)), prepare=False).fetchone()[0])
            rows = conn.execute(plain, (q, q, len(beyond)), prepare=False).fetchall()
        lists.append([(float(r[7]), _passage_of(r)) for r in rows])
    reference = ann.merge_by_row(lists, len(beyond))
    return {"engine_plans_with_hnsw": hnsw, "exact_proven": ann.same_ties_aside(beyond, reference)}


def _passage_of(r):
    from docflow.stores.postgres_repository import _passage
    return _passage(r)


# ── approximate: the arm's statement with no visible-list condition ────────────────────────────────────────────────────────

def approximate(repo, units, vector, limit: int, settings: dict, explain: bool = False) -> tuple[list, list]:
    """Per unit the arm's statement with no visible-list condition under `settings`, the units' rows merged by the engine's whole-unit
    key (similarity, then row) and NOT cut: the caller takes the first `limit`. Returns (merged [(similarity, passage)], per unit
    {"unit", "rows"} and, with `explain`, the facts of its plan: `index`, `delivered`, `shape`, `chosen`)."""
    from docflow.stores.postgres_repository import vector_literal

    q = vector_literal(vector)
    lists, facts = [], []
    for unit in sorted(units):
        table = repo._x(unit, "chunks")  # looked up before the read takes the connection
        with repo._read() as conn:
            rows, f = ann.unit_search(conn, table, q, limit, settings, part=None, explain=explain)
        lists.append(rows)
        facts.append({"unit": unit, "rows": len(rows), **f})
    return ann.merge_by_row(lists, sum(len(x) for x in lists)), facts


def approximate_hybrid(repo, index, units, query: str, vector, settings: dict, k: int = K) -> list:
    """The engine's keyword list and the approximate semantic list, both of the engine's hybrid depth, fused by `fuse`, cut to `k`."""
    from docflow.document_service.retrieve import HYBRID_DEPTH, fuse

    merged, _ = approximate(repo, units, vector, HYBRID_DEPTH, settings)
    return fuse(exact_keyword(index, units, query, HYBRID_DEPTH), merged[:HYBRID_DEPTH], limit=k)


def per_unit_rows(facts10: list, facts50: list, unit_passages: dict, k: int, depth: int) -> list:
    """Per unit: its passages, the rows its statement returned at LIMIT k and at LIMIT depth, the rows the HNSW index node handed on,
    whether fewer came back than the limit allows, and whether the plan scanned the index. With no access control every passage of
    a unit is visible."""
    out = []
    for a, b in zip(facts10, facts50):
        n = unit_passages.get(a["unit"], 0)
        out.append({"unit": a["unit"], "visible_passages": n, "unit_passages": n, "rows10": a["rows"], "rows50": b["rows"],
                    "delivered10": a.get("delivered"), "delivered50": b.get("delivered"),
                    "short10": a["rows"] < min(k, n), "short50": b["rows"] < min(depth, n),
                    "index_used": bool(a.get("index")), "index_used50": bool(b.get("index")),
                    "shape10": a.get("shape"), "shape50": b.get("shape"),
                    "chosen10": a.get("chosen"), "chosen50": b.get("chosen"),
                    "alternative10": a.get("alternative"), "alternative50": b.get("alternative"), "alternative_is10": a.get("alternative_is")})
    return out


def _share(c: dict) -> dict:
    return {x: c[x] for x in ("correct", "recall", "returned", "exact_returned")}


# ── one question ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def question_result(repo, index, units, unit_passages: dict, query: str, vector, modes: list[str], repetitions: int) -> dict:
    """{mode: the fields of one record line that do not depend on the pair} for one question: the rows of every mode (answers, with
    the plans, untimed), then the times."""
    from docflow.document_service.retrieve import HYBRID_DEPTH, fuse

    if EXACT in modes:
        # NE: the engine's own statements, run before any HNSW index exists, proven against the statement no index can serve
        e = exact(index, units, query, vector)
        proof = exact_proof(repo, units, vector, e["beyond"])
        if proof["engine_plans_with_hnsw"] or not proof["exact_proven"]:
            raise RuntimeError(f"the exact rows are not proven exact: {proof}")
    else:
        e, proof = exact_by_reference(repo, index, units, query, vector), None
    out = {}
    if EXACT in modes:
        out[EXACT] = {"semantic": {"top10": ann.rows_of(e["top10"]), "rows50": ann.rows_of(e["rows50"]),
                                   "length10": len(e["top10"]), "length50": len(e["rows50"]),
                                   "tie_at_cut10": ann.tie_at_cut(e["beyond"], K), "tie_at_cut50": ann.tie_at_cut(e["beyond"], HYBRID_DEPTH),
                                   "equal_at_cut10": equal_at_cut(e["beyond"], K), "equal_at_cut50": equal_at_cut(e["beyond"], HYBRID_DEPTH),
                                   "per_unit": []},
                      "hybrid": {"top10": ann.rows_of(e["hybrid"]), "length10": len(e["hybrid"]), "tie_at_cut10": ann.tie_at_cut(e["fused"], K)},
                      "keyword50": ann.rows_of(e["keyword50"]),
                      "exact_share": {"semantic": _share(ann.compare(e["top10"], e["top10"])),
                                      "hybrid": _share(ann.compare(e["hybrid"], e["hybrid"], ties=False))},
                      "plan": {"units": len(units), "units_index_used": 0, "shapes": [], "max_scan_tuples_reached_inferred": 0}, "exact_proof": proof}
    for m in modes:
        if m == EXACT:
            continue
        how = True if SETTINGS[m].get("enable_sort") == "off" else "plan"  # forced: EXPLAIN ANALYZE (rows handed on); planner free: plan + one run
        got10, f10 = approximate(repo, units, vector, K, SETTINGS[m], explain=how)
        got50, f50 = approximate(repo, units, vector, HYBRID_DEPTH, SETTINGS[m], explain=how)
        top10, rows50 = got10[:K], got50[:HYBRID_DEPTH]
        fused = fuse(e["keyword50"], rows50)
        hybrid = fuse(e["keyword50"], rows50, limit=K)
        units_rows = per_unit_rows(f10, f50, unit_passages, K, HYBRID_DEPTH)
        out[m] = {"semantic": {"top10": ann.rows_of(top10), "rows50": ann.rows_of(rows50), "length10": len(top10), "length50": len(rows50),
                               "tie_at_cut10": ann.tie_at_cut(got10, K), "tie_at_cut50": ann.tie_at_cut(got50, HYBRID_DEPTH),
                               "equal_at_cut10": equal_at_cut(got10, K), "equal_at_cut50": equal_at_cut(got50, HYBRID_DEPTH),
                               "per_unit": units_rows},
                  "hybrid": {"top10": ann.rows_of(hybrid), "length10": len(hybrid), "tie_at_cut10": ann.tie_at_cut(fused, K)},
                  "exact_share": {"semantic": _share(ann.compare(e["top10"], top10)),
                                  "hybrid": _share(ann.compare(e["hybrid"], hybrid, ties=False))},
                  "plan": {"units": len(units_rows), "units_index_used": sum(u["index_used"] for u in units_rows),
                           "units_index_used50": sum(u["index_used50"] for u in units_rows),
                           "shapes": sorted({s for u in units_rows for s in (u["shape10"], u["shape50"]) if s}),
                           "max_scan_tuples_reached_inferred": 0}}
    # times: every mode once untimed, then the timed passes, the order of the modes rotated each pass
    semantic = {m: (lambda: exact_semantic(index, units, vector, K)) if m == EXACT
                else (lambda m=m: approximate(repo, units, vector, K, SETTINGS[m])[0][:K]) for m in modes}
    hybrid_of = {m: (lambda: exact_hybrid(index, units, query, vector)) if m == EXACT
                 else (lambda m=m: approximate_hybrid(repo, index, units, query, vector, SETTINGS[m])) for m in modes}
    for m in modes:
        semantic[m]()
        hybrid_of[m]()
    times = {m: {"semantic": [], "hybrid": []} for m in modes}
    for r in range(repetitions):
        for m in modes[r % len(modes):] + modes[:r % len(modes)]:
            t = time.perf_counter()
            semantic[m]()
            times[m]["semantic"].append(round(1000 * (time.perf_counter() - t), 3))
            t = time.perf_counter()
            hybrid_of[m]()
            times[m]["hybrid"].append(round(1000 * (time.perf_counter() - t), 3))
    for m in modes:
        out[m]["times_ms"] = times[m]
    return out


def expand(todo: list, results: dict, base: dict, settings: dict | None = None) -> list[dict]:
    """The record lines of the pairs: `todo` is [(pair index, pair)], `results` {question: {mode: fields}} (`question_result`), `base`
    the fields every line carries (part, size, namespace). One line per pair per mode, in the order of the pairs; every pair of a
    question gets that question's rows with its own pair index, asker, target, third and workflow."""
    lines = []
    for i, p in todo:
        for mode, fields in results[p["question"]].items():
            lines.append({"kind": "pair_mode", **base, "pair": i, "question": p["question"], "asker": p["asker"], "target": p.get("target"),
                          "third": p.get("third"), "workflow": p.get("workflow"), "mode": mode,
                          "setting": (settings or {}).get(mode), "visible_share": 1.0, **fields})
    return lines


# ── one run ────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def run(dsn: str, ns: str, files: str, pairs_file: str, size: str, start: int, end: int, modes: list[str], repetitions: int, out: str) -> dict:
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise SystemExit(f"unknown modes {unknown}; known: {sorted(MODES)}")
    listed = json.loads(Path(pairs_file).read_text())
    chosen = (listed["pairs"] if isinstance(listed, dict) else listed)[start:end]
    qs = pairs_mod.question_set()
    vecs = pairs_mod.vectors([p["question"] for p in chosen])
    todo, skipped = [], []
    for i, p in enumerate(chosen, start):
        why = "not in the question set" if p["question"] not in qs else "no stored vector" if p["question"] not in vecs else None
        (skipped.append(dict(p, pair=i, reason=why)) if why else todo.append((i, p)))
    conn = store.connect(dsn)
    schemas = store.unit_schemas(conn, ns)
    unit_passages = {u: int(conn.execute(f"SELECT count(*) FROM {store.q(s)}.chunks WHERE embedding IS NOT NULL").fetchone()[0]) for u, s in schemas.items()}
    indexed = {u: bool(conn.execute("SELECT to_regclass(%s)", (f"{s}.{ann.INDEX}",)).fetchone()[0]) for u, s in schemas.items()}
    missing = [u for u in schemas if unit_passages[u] and not indexed[u]]
    if missing and any(m != EXACT for m in modes):
        raise SystemExit(f"{len(missing)} units of {ns} have passages and no HNSW index ({ann.INDEX}): run `build` on this namespace first")
    documents = {r[0] for r in conn.execute(f"SELECT doc_id FROM {store.q(ns)}.document_units").fetchall()}
    versions = int(sum(conn.execute(f"SELECT count(*) FROM {store.q(s)}.versions").fetchone()[0] for s in schemas.values()))
    if EXACT in modes and any(conn.execute("SELECT to_regclass(%s)", (f"{s}.{ann.INDEX}",)).fetchone()[0] for s in store.unit_schemas(conn, ns).values()):
        raise RuntimeError("NE is made before the HNSW index of the namespace exists: run --modes NE first, then build, then the other modes")
    in_force = {m: ann.settings_in_force(conn, SETTINGS[m]) for m in modes}
    repo, index, units = open_whole(dsn, ns, files)
    base = {"part": PART, "size": size, "namespace": ns}
    by_question: dict = {}
    for i, p in todo:
        by_question.setdefault(p["question"], []).append((i, p))
    head = {**base, "study": "search with no access control, exact against approximate", "description": __doc__.split("\n\n")[0],
            "pairs_file": pairs_file, "pairs_file_sha256": pairs_mod.sha256_of(Path(pairs_file)), "block": [start, end], "k": K,
            "hybrid_depth": hybrid_depth(), "repetitions": repetitions, "modes": {m: MODES[m] for m in modes}, "settings": {m: SETTINGS[m] for m in modes},
            "settings_in_force": in_force, "provenance": record.provenance(), "started": record.now(),
            "pairs": len(todo), "questions": len(by_question), "skipped": skipped,
            "units": len(schemas), "units_with_index": sum(indexed.values()), "unit_passages": unit_passages,
            "passages_total": sum(unit_passages.values()), "documents": len(documents), "versions": versions,
            "targets_not_in_namespace": sorted({p.get("target") for _, p in todo if p.get("target") not in documents}, key=str),
            "load_average_before": os.getloadavg(),
            "computed": "once per distinct question; the question's rows and times are written on the line of every pair of that question",
            "timing": "per question, every mode's semantic and hybrid search once untimed, then the timed passes with the order of the "
                      "modes rotated each pass; times are of this machine and this run only"}
    recpath = Path(out).with_name(Path(out).name + ".rows.jsonl")
    recpath.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        with recpath.open("w") as rec:
            rec.write(json.dumps({"kind": "header", **head}, default=str) + "\n")
            for n, (question, its_pairs) in enumerate(by_question.items()):
                result = question_result(repo, index, units, unit_passages, qs[question]["text"], vecs[question], modes, repetitions)
                for line in expand(its_pairs, {question: result}, base, in_force):
                    rec.write(json.dumps(line, default=str) + "\n")
                    written += 1
                rec.flush()
                if n % 10 == 0:
                    print(f"HEARTBEAT {record.now()} question {n + 1}/{len(by_question)}", file=sys.stderr, flush=True)
    finally:
        repo.close()
        conn.close()
    return {**head, "finished": record.now(), "load_average_after": os.getloadavg(), "rows_file": str(recpath), "lines": written,
            "lines_expected": len(todo) * len(modes)}


def _write(obj, path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    os.replace(tmp, p)
    print(f"wrote {p}", file=sys.stderr)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evalkit.doccost.ann_nofilter", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build", help="the arm's HNSW index (ann.build, the same parameters) on every unit of the namespace, then ANALYZE")
    s.add_argument("--dsn", default=os.environ.get("DATABASE_URL", ""))
    s.add_argument("--namespace", required=True)
    s.add_argument("--maintenance-work-mem", default="1GB")
    s.add_argument("--rebuild", action="store_true", help="drop an existing index first and build it again with the same settings")
    s.add_argument("--out", required=True)
    s = sub.add_parser("run", help="per pair and mode: the rows of the search with no access control, exact and approximate; lines as they are made")
    s.add_argument("--dsn", default=os.environ.get("DATABASE_URL", ""))
    s.add_argument("--namespace", required=True, help="union (every version) or union_latest (newest version only)")
    s.add_argument("--files", required=True)
    s.add_argument("--pairs", required=True)
    s.add_argument("--size", required=True, help="the size label written on every line (x1, x3, x10)")
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--end", type=int, default=120)
    s.add_argument("--modes", default=",".join(MODES))
    s.add_argument("--repetitions", type=int, default=3)
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        _write(ann.build(a.dsn, a.namespace, a.maintenance_work_mem, a.rebuild), a.out)
    else:
        _write(run(a.dsn, a.namespace, a.files, a.pairs, a.size, a.start, a.end, a.modes.split(","), a.repetitions, a.out), a.out)


if __name__ == "__main__":
    main()
