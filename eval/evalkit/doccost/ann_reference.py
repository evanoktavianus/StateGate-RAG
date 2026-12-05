"""The approximate vector index (pgvector HNSW) over only the passages a person may read: the reference part of the approximate-index
arm (`ann.py`). No visible list is sent and no access decision is made in the search: the table searched holds nothing else.

    python -m evalkit.doccost.ann_reference --dsn DSN --namespace union --files FILES --pairs PAIRS --size x1 \\
                                            [--start 0 --end 120] [--repetitions 3] [--askers 1/49 | --slice 1/2] --out ref_x1_a.json

What is done, one asker at a time (the askers of the pairs [start:end), numbered 1, 2, ... in the order they first appear):

  1. the asker's permitted-only reference is built (`reference.build`): a namespace of its own, one schema per unit, holding only the
     asker's visible version of each visible document and its passages. The run stops when the reference does not hold exactly the
     permitted passages, or when a unit's rows do not follow the order of the visible list (`tie_order_consistent`);
  2. mode RE, exact, for each of the asker's pairs: the engine's own statements on the reference (`reference.open_index`): semantic
     top 10, the semantic list of depth 50, the keyword list of depth 50, and hybrid by the engine's own `retrieve.hybrid`. These are
     made and timed BEFORE the HNSW index exists on the reference, so no plan of the exact statements can scan it;
  3. the HNSW index is put on every unit schema of the reference by `ann.build` (pgvector's defaults: m 16, ef_construction 64);
  4. modes R40 and R200, for each of the asker's pairs: per unit the arm's statement with NO visible-list condition
     (`ann.statement(table, filtered=False)`), the index forced as the arm forces it (`enable_sort = off`, the settings of the arm's
     modes AF and F200: hnsw.ef_search 40 and 200, iterative scan off), at depth 10 (semantic) and depth 50 (the list hybrid fuses).
     The plan of every unit statement is read (EXPLAIN ANALYZE, untimed); the run stops when one does not scan the HNSW index. The
     unit lists are merged by the engine's key (similarity, place of the document in the visible list, row), so equal similarities
     are ordered by that key after the index returned them; `tie_at_cut` says whether the row after the last returned one has its
     similarity. Hybrid: `retrieve.hybrid` on a corpus whose keyword search is the engine's on the reference and whose semantic
     search returns the approximate list; the top 10 are kept;
  5. the reference is dropped. One asker's reference exists at a time, so the disk does not grow.

Times: per pair, RE is timed while no index exists (one untimed call, then `repetitions` timed ones); R40 and R200 are timed after
the index is built (each once untimed, then `repetitions` passes with the order of the two rotated each pass). Semantic: the search
at depth 10 with the merge. Hybrid: the engine's keyword search, the mode's semantic list of depth 50 and the engine's fusion, uncut
(`ann.hybrid_rows`), as the arm times its modes.

Output: `<out>.rows.jsonl`, one header line and one line per pair per mode in the layout of ANN_RECORDS.md (part "reference"), written
after each asker; `<out>`, a summary (the references built, the lines written, the ties at the cut).

`--askers a/b` keeps the askers numbered a to b (both included); `--slice k/n` keeps every n-th asker starting at the k-th. Either
splits a size into processes that write to different `--out` files; the reference namespaces are named by the asker's number, so
processes of one database do not meet."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import ann, collection, pairs as pairs_mod, record, reference, run as run_mod, store

K = ann.K
DEPTH = 50  # the depth of the two lists a hybrid search fuses (retrieve.HYBRID_DEPTH, checked in `run`)
EXACT = "RE"
APPROXIMATE = ("R40", "R200")
MODES = {"RE": "exact on the permitted-only reference: the engine's own statements, no visible list, made before the HNSW index exists there",
         "R40": "approximate on the permitted-only reference: HNSW (m 16, ef_construction 64), no visible-list condition, index forced "
                "(enable_sort = off), hnsw.ef_search 40, iterative scan off",
         "R200": "as R40 with hnsw.ef_search 200"}
SETTINGS = {"RE": {}, "R40": dict(ann.SETTINGS["AF"]), "R200": dict(ann.SETTINGS["F200"])}
TIMING = ("per pair: RE timed while the reference has no HNSW index (one untimed call, then the timed ones); R40 and R200 timed after "
          "the index is built (each once untimed, then the timed passes, their order rotated each pass). semantic: the search at depth "
          "10 with the merge over units; hybrid: the engine's keyword search, the mode's semantic list of depth 50 and the engine's "
          "fusion, uncut. Times are of this machine and this run only")


# ── which askers a process takes ───────────────────────────────────────────────────────────────────────────────────────────

def asker_order(pairs: list[dict]) -> list[str]:
    """The askers of the pairs in the order they first appear."""
    return list(dict.fromkeys(p["asker"] for p in pairs))


def _two(text: str, name: str) -> tuple[int, int]:
    try:
        a, b = (int(x) for x in text.replace("-", "/").split("/"))
    except ValueError:
        raise ValueError(f"--{name} takes two whole numbers written a/b, not {text!r}") from None
    return a, b


def select_askers(order: list[str], askers: str | None = None, slice_: str | None = None) -> list[tuple[int, str]]:
    """(number, asker) of the askers a process takes; numbers start at 1 and follow `order`. `askers` "a/b": the askers numbered a to
    b, both included (b may be past the last one). `slice_` "k/n": every n-th asker starting at the k-th (k from 1 to n). Neither: all."""
    numbered = list(enumerate(order, start=1))
    if askers and slice_:
        raise ValueError("give --askers or --slice, not both")
    if askers:
        a, b = _two(askers, "askers")
        if a < 1 or b < a:
            raise ValueError(f"--askers a/b needs 1 <= a <= b, not {askers!r}")
        return [(i, x) for i, x in numbered if a <= i <= b]
    if slice_:
        k, n = _two(slice_, "slice")
        if n < 1 or not 1 <= k <= n:
            raise ValueError(f"--slice k/n needs 1 <= k <= n, not {slice_!r}")
        return [(i, x) for i, x in numbered if (i - 1) % n == k - 1]
    return numbered


# ── the searches on the reference ──────────────────────────────────────────────────────────────────────────────────────────

class ReferenceCorpus:
    """A corpus for `retrieve.hybrid` on the reference. `.search` is the engine's keyword search there (the units searched whole: the
    visible list the engine hands over is not sent). `.similar` is the engine's exact search there or, with `semantic`, what
    `semantic(vector, limit)` returns (the approximate list)."""

    def __init__(self, index, units, semantic=None):
        self.index, self.units, self.semantic = index, list(units), semantic

    def search(self, query, visible, limit=5):
        return self.index.search(query, {}, limit, units=self.units)

    def similar(self, vector, visible, limit=5):
        if self.semantic is None:
            return self.index.similar(vector, {}, limit, units=self.units)
        return self.semantic(vector, limit)


def check_reference(info: dict) -> None:
    """Stops when the reference does not hold exactly the permitted passages, or when a unit's rows do not follow the visible list."""
    if not info["complete"]:
        raise RuntimeError(f"reference {info['namespace']}: it does not hold exactly the permitted passages (permitted {info['permitted']}, "
                           f"held passages {info['passages']}, vectors {info['vector_passages']}, word rows {info['word_rows']}, term rows {info['term_rows']})")
    wrong = sorted(u for u, ok in info["tie_order_consistent"].items() if not ok)
    if wrong:
        raise RuntimeError(f"reference {info['namespace']}: the rows of units {wrong} do not follow the order of the visible list")


def exact(index, units, access, asker: str, query: str, vector) -> dict:
    """The exact rows on the reference, by the engine's own code: semantic top K, the semantic list of depth DEPTH + 1 (one more row,
    to see a tie at the cut), the keyword list of depth DEPTH, and the engine's hybrid, uncut. All as [(score, Passage)]."""
    return {"top": index.similar(vector, {}, K, units=units),
            "deep": index.similar(vector, {}, DEPTH + 1, units=units),
            "keyword": index.search(query, {}, DEPTH, units=units),
            "hybrid": ann.hybrid_rows(access, ReferenceCorpus(index, units), asker, query, vector)}


def approximate(repo, units, q: str, limit: int, settings: dict, place: dict, explain: bool = False) -> tuple[list, dict]:
    """Per unit of the reference, the arm's statement with no visible-list condition under `settings` (`ann.unit_search`), then the
    engine's merge: similarity, place of the document in the visible list, row. `q` is the vector as SQL text. Returns (every row the
    units returned, in that order and not cut, as (similarity, Passage); per unit the rows it returned (`rows`) and, with `explain`,
    the facts of its plan: `index`, `delivered`, `shape`, `chosen`)."""
    lists, facts = [], {}
    for unit in units:
        with repo._read() as conn:
            rows, f = ann.unit_search(conn, repo._x(unit, "chunks"), q, limit, settings, None, explain)
        lists.append(rows)
        facts[unit] = {**f, "rows": len(rows)}
    return ann.merge(lists, place, sum(len(x) for x in lists)), facts


def timed_passes(semantic: dict, hybrid: dict, modes: list[str], repetitions: int) -> dict:
    """{mode: {"semantic": [ms, ...], "hybrid": [ms, ...]}}: for each kind, every mode's call once untimed, then `repetitions` timed
    passes with the order of the modes rotated each pass."""
    out = {m: {} for m in modes}
    for kind, timers in (("semantic", semantic), ("hybrid", hybrid)):
        for m in modes:
            timers[m]()
        times = {m: [] for m in modes}
        for r in range(repetitions):
            for m in modes[r % len(modes):] + modes[:r % len(modes)]:
                t = time.perf_counter()
                timers[m]()
                times[m].append(time.perf_counter() - t)
        for m in modes:
            out[m][kind] = [round(1000 * x, 3) for x in times[m]]
    return out


def _same(a: list, b: list) -> bool:
    return ann.rows_of(a) == ann.rows_of(b)


# ── one asker ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

def measure_asker(conn, dsn: str, src_ns: str, ref_ns: str, root, access, asker: str, visible: dict, requests: list[dict], *,
                  repetitions: int = 3, total_passages: int | None = None, in_force: dict | None = None,
                  maintenance_work_mem: str = "1GB", require_index: bool = True) -> tuple[list[dict], dict]:
    """Builds the asker's reference `ref_ns` beside the collection `src_ns`, measures the modes on it for each of `requests`, and drops
    it (also on an error). `access` is what `retrieve.hybrid` asks for the visible set, the guidance and the state (the service's
    enforcement). A request is {"query": text, "vector": [...], and what the line repeats: "pair", "question", "target", "third",
    "workflow"}. `total_passages`: the passages with a vector of the whole collection (for `visible_share`). `in_force`: per mode the
    settings in force, as the header records them. Returns (the lines, one per request per mode, in the order RE, R40, R200 within a
    request; the facts of the reference and of its index)."""
    from docflow.stores.postgres_repository import vector_literal

    if repetitions < 1:
        raise ValueError("at least one timed repetition")
    in_force = in_force or {m: ann.settings_in_force(conn, SETTINGS[m]) for m in MODES}
    info = reference.build(conn, dsn, src_ns, ref_ns, visible, root)
    info["asker"] = asker
    index = None
    try:
        check_reference(info)
        units = list(info["units"])
        place = {doc: j for j, doc in enumerate(visible)}
        index = reference.open_index(dsn, ref_ns, root)
        repo = index.repository
        schemas = store.unit_schemas(conn, ref_ns)
        held = {u: int(conn.execute(f"SELECT count(*) FROM {store.q(schemas[u])}.chunks WHERE embedding IS NOT NULL").fetchone()[0]) for u in units}
        share = (sum(held.values()) / total_passages) if total_passages else None

        # mode RE, while the reference has no HNSW index: the rows, then the times
        if any(conn.execute("SELECT to_regclass(%s)", (f"{schemas[u]}.{ann.INDEX}",)).fetchone()[0] for u in units):
            raise RuntimeError(f"reference {ref_ns}: an HNSW index is there before the exact rows are made")
        exacts, times = [], []
        for r in requests:
            query, vec = r["query"], r["vector"]
            exacts.append(exact(index, units, access, asker, query, vec))
            times.append(timed_passes({EXACT: lambda: index.similar(vec, {}, K, units=units)},
                                      {EXACT: lambda: ann.hybrid_rows(access, ReferenceCorpus(index, units), asker, query, vec)},
                                      [EXACT], repetitions))

        # the HNSW index on every unit schema of the reference, with the arm's own build
        built = ann.build(dsn, ref_ns, maintenance_work_mem=maintenance_work_mem)
        info["index"] = {"build_seconds": built["seconds"], "bytes": sum(u["index_bytes"] for u in built["units"].values()),
                         "passages": built["passages"], "duplicate_vectors": built["duplicate_vectors"],
                         "equal_vector_pairs": built["equal_vector_pairs"], "definition": built["index"]}
        missing = [u for u in units if not conn.execute("SELECT to_regclass(%s)", (f"{schemas[u]}.{ann.INDEX}",)).fetchone()[0]]
        if missing:
            raise RuntimeError(f"reference {ref_ns}: no HNSW index on units {missing}")

        # modes R40 and R200
        lines = []
        modes = list(APPROXIMATE)
        for r, e, t_exact in zip(requests, exacts, times):
            query, vec = r["query"], r["vector"]
            q = vector_literal(vec)
            base = {"kind": "pair_mode", "part": "reference", "size": r.get("size"), "namespace": src_ns, "pair": r.get("pair"),
                    "question": r.get("question"), "asker": asker, "target": r.get("target"), "third": r.get("third"),
                    "workflow": r.get("workflow"), "visible_share": share}
            e_top, e_deep, e_hybrid = e["top"], e["deep"], e["hybrid"]
            # the engine's exact statement again, now that the index is there: whether it still returns the rows made without it
            again = index.similar(vec, {}, K, units=units)
            line = {**base, "mode": EXACT, "setting": in_force[EXACT],
                    "semantic": {"top10": ann.rows_of(e_top), "rows50": ann.rows_of(e_deep[:DEPTH]), "length10": len(e_top),
                                 "length50": min(len(e_deep), DEPTH), "tie_at_cut10": ann.tie_at_cut(e_deep, K),
                                 "tie_at_cut50": ann.tie_at_cut(e_deep, DEPTH), "per_unit": []},
                    "hybrid": {"top10": ann.rows_of(e_hybrid[:K]), "length10": len(e_hybrid[:K]), "tie_at_cut10": ann.tie_at_cut(e_hybrid, K)},
                    "keyword50": ann.rows_of(e["keyword"]),
                    "exact_share": {"semantic": ann.compare(e_top, e_top), "hybrid": ann.compare(e_hybrid[:K], e_hybrid[:K], ties=False)},
                    "plan": {"units": len(units), "units_index_used": 0, "shapes": [], "max_scan_tuples_reached_inferred": 0},
                    "times_ms": t_exact[EXACT], "exact_made_without_index": True, "exact_same_with_index_present": _same(again, e_top)}
            lines.append(line)
            made = {}
            for m in modes:
                all10, f10 = approximate(repo, units, q, K, SETTINGS[m], place, explain=True)
                all50, f50 = approximate(repo, units, q, DEPTH, SETTINGS[m], place, explain=True)
                other = sorted({u for f in (f10, f50) for u in units if not f[u]["index"]})
                if other and require_index:
                    raise RuntimeError(f"reference {ref_ns}, mode {m}, question {r.get('question')}: the plans of units {other} do not scan the "
                                       f"HNSW index ({sorted({f[u]['shape'] for f in (f10, f50) for u in other})})")
                got, deep = all10[:K], all50[:DEPTH]
                fused = ann.hybrid_rows(access, ReferenceCorpus(index, units, semantic=lambda v, limit, deep=deep: deep[:limit]), asker, query, vec)
                per_unit = [{"unit": u, "visible_passages": held[u], "unit_passages": held[u], "rows10": f10[u]["rows"], "rows50": f50[u]["rows"],
                             "delivered10": f10[u]["delivered"], "delivered50": f50[u]["delivered"],
                             "short10": f10[u]["rows"] < min(K, held[u]), "short50": f50[u]["rows"] < min(DEPTH, held[u]),
                             "index_used": bool(f10[u]["index"] and f50[u]["index"]), "index_used10": f10[u]["index"], "index_used50": f50[u]["index"]}
                            for u in units]
                made[m] = {**base, "mode": m, "setting": in_force[m],
                           "semantic": {"top10": ann.rows_of(got), "rows50": ann.rows_of(deep), "length10": len(got), "length50": len(deep),
                                        "tie_at_cut10": ann.tie_at_cut(all10, K), "tie_at_cut50": ann.tie_at_cut(all50, DEPTH), "per_unit": per_unit},
                           "hybrid": {"top10": ann.rows_of(fused[:K]), "length10": len(fused[:K]), "tie_at_cut10": ann.tie_at_cut(fused, K)},
                           "exact_share": {"semantic": ann.compare(e_top, got), "hybrid": ann.compare(e_hybrid[:K], fused[:K], ties=False)},
                           "plan": {"units": len(units), "units_index_used": sum(x["index_used"] for x in per_unit),
                                    "shapes": sorted({f[u]["shape"] for f in (f10, f50) for u in units}), "max_scan_tuples_reached_inferred": 0}}
            semantic = {m: (lambda m=m: approximate(repo, units, q, K, SETTINGS[m], place)[0][:K]) for m in modes}
            hybrid = {m: (lambda m=m: ann.hybrid_rows(access, ReferenceCorpus(
                index, units, semantic=lambda v, limit, m=m: approximate(repo, units, q, limit, SETTINGS[m], place)[0][:limit]), asker, query, vec))
                for m in modes}
            t = timed_passes(semantic, hybrid, modes, repetitions)
            for m in modes:
                made[m]["times_ms"] = t[m]
                lines.append(made[m])
        return lines, info
    finally:
        if index is not None:
            index.repository.close()
        reference.drop(conn, ref_ns)


# ── one run ────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def run(dsn: str, ns: str, files: str, pairs_file: str, size: str, out: str, *, start: int = 0, end: int | None = 120, repetitions: int = 3,
        askers: str | None = None, slice_: str | None = None, ref_prefix: str = "annref", ref_root: str = "doccost_ref_files",
        maintenance_work_mem: str = "1GB") -> dict:
    """The reference part at one size on the pairs [start:end) of the pairs file, for the askers `--askers` or `--slice` keeps. Writes
    `<out>.rows.jsonl` as it goes and returns the summary."""
    from docflow.document_service import retrieve
    from docflow.document_service.service import DocumentService

    if retrieve.HYBRID_DEPTH != DEPTH:
        raise RuntimeError(f"the engine fuses lists of depth {retrieve.HYBRID_DEPTH}, this part reads depth {DEPTH}")
    loaded = collection.load(dsn, ns, files)
    world = loaded.world
    access = DocumentService(world, retrieve.PartitionedIndex(loaded.repo)).enforcement
    listed = json.loads(Path(pairs_file).read_text())
    chosen = (listed["pairs"] if isinstance(listed, dict) else listed)[start:end]
    todo, skipped, qs, vecs = run_mod.requests_of(chosen, world)
    order = asker_order(todo)
    taken = select_askers(order, askers, slice_)
    conn = store.connect(dsn)
    total = sum(int(conn.execute(f"SELECT count(*) FROM {store.q(s)}.chunks WHERE embedding IS NOT NULL").fetchone()[0])
                for s in store.unit_schemas(conn, ns).values())
    in_force = {m: ann.settings_in_force(conn, SETTINGS[m]) for m in MODES}
    head = {"part": "reference", "size": size, "namespace": ns, "pairs_file": pairs_file, "pairs_file_sha256": pairs_mod.sha256_of(Path(pairs_file)),
            "block": [start, end], "k": K, "hybrid_depth": DEPTH, "repetitions": repetitions, "modes": dict(MODES), "settings_in_force": in_force,
            "provenance": record.provenance(), "started": record.now(),
            "description": __doc__.split("\n\n")[0], "settings": {m: dict(s) for m, s in SETTINGS.items()}, "timing": TIMING,
            "askers_of_the_block": len(order), "askers_option": askers, "slice_option": slice_,
            "askers_taken": [[i, a] for i, a in taken], "pairs_taken": sum(1 for p in todo if p["asker"] in {a for _, a in taken}),
            "passages_total": total, "skipped": skipped, "postgres": record.postgres(conn), "load_average_before": record.load_average()}
    rowspath = Path(out).with_name(Path(out).name + ".rows.jsonl")
    rowspath.parent.mkdir(parents=True, exist_ok=True)
    refs, written = [], 0
    ties = {m: {"semantic10": 0, "semantic50": 0, "hybrid10": 0} for m in MODES}
    index_changes_exact = 0
    t0 = time.perf_counter()
    with rowspath.open("w") as rowsf:
        rowsf.write(json.dumps({"kind": "header", **head}, default=str) + "\n")
        rowsf.flush()
        position = {id(x): start + j for j, x in enumerate(chosen)}  # a pair is numbered by its place in the pairs file
        for n, (number, asker) in enumerate(taken):
            requests = [{"pair": position[id(p)], "size": size, "question": p["question"], "target": p.get("target"), "third": p.get("third"),
                         "workflow": p.get("workflow"), "query": qs[p["question"]]["text"], "vector": vecs[p["question"]]}
                        for p in todo if p["asker"] == asker]
            visible = world.visible(asker, for_search=True)
            t = time.perf_counter()
            lines, info = measure_asker(conn, dsn, ns, f"{ref_prefix}{number}", ref_root, access, asker, visible, requests,
                                        repetitions=repetitions, total_passages=total, in_force=in_force,
                                        maintenance_work_mem=maintenance_work_mem)
            for line in lines:
                rowsf.write(json.dumps(line, default=str) + "\n")
                m = line["mode"]
                ties[m]["semantic10"] += line["semantic"]["tie_at_cut10"]
                ties[m]["semantic50"] += line["semantic"]["tie_at_cut50"]
                ties[m]["hybrid10"] += line["hybrid"]["tie_at_cut10"]
                index_changes_exact += (m == EXACT and not line["exact_same_with_index_present"])
            rowsf.flush()
            os.fsync(rowsf.fileno())
            written += len(lines)
            refs.append({"number": number, "asker": asker, "pairs": len(requests), "seconds": round(time.perf_counter() - t, 1),
                         **{k: info[k] for k in ("namespace", "units", "documents", "passages", "vector_passages", "bytes", "build_seconds", "index")}})
            print(f"HEARTBEAT {record.now()} asker {n + 1}/{len(taken)} (number {number}, {len(requests)} pairs, "
                  f"{info['vector_passages']} passages, {refs[-1]['seconds']} s)", file=sys.stderr, flush=True)
    return {**head, "finished": record.now(), "seconds": round(time.perf_counter() - t0, 1), "load_average_after": record.load_average(),
            "rows_file": str(rowspath), "lines": written, "references": refs, "ties_at_the_cut": ties,
            "pairs_where_the_exact_statement_changed_with_the_index_present": index_changes_exact,
            "peak_memory_kb": record.peak_memory_kb()}


def _write(obj, path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    os.replace(tmp, p)
    print(f"wrote {p}", file=sys.stderr)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evalkit.doccost.ann_reference", description=__doc__.split("\n\n")[0])
    ap.add_argument("--dsn", default=os.environ.get("DATABASE_URL", ""))
    ap.add_argument("--namespace", default="union")
    ap.add_argument("--files", required=True, help="the files folder of the collection")
    ap.add_argument("--pairs", required=True, help="the pairs file")
    ap.add_argument("--size", required=True, help="the size label written on every line (x1, x3, x10)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=120)
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--askers", help="a/b: only the askers numbered a to b (both included), in the order they first appear in the pairs")
    ap.add_argument("--slice", dest="slice_", help="k/n: only every n-th asker starting at the k-th")
    ap.add_argument("--ref-prefix", default="annref", help="the reference namespaces are named <prefix><asker number>")
    ap.add_argument("--ref-files", default="doccost_ref_files", help="the files folder the reference repositories are opened with")
    ap.add_argument("--maintenance-work-mem", default="1GB")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = run(a.dsn, a.namespace, a.files, a.pairs, a.size, a.out, start=a.start, end=a.end, repetitions=a.repetitions, askers=a.askers,
              slice_=a.slice_, ref_prefix=a.ref_prefix, ref_root=a.ref_files, maintenance_work_mem=a.maintenance_work_mem)
    _write(res, a.out)


if __name__ == "__main__":
    main()
