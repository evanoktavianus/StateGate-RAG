# Approximate-index arm: record format and shared helpers

Every part (main `ann.py`, reference `ann_reference.py`, no access control `ann_nofilter.py`) writes one JSON-lines file
`<out>.rows.jsonl`: one header line, then ONE LINE PER PAIR PER MODE. The scorer (`ann_score.py`) reads only these files.

## Header line

```json
{"kind": "header", "part": "main" | "reference" | "nofilter", "size": "x1", "namespace": "union", "pairs_file": "...",
 "pairs_file_sha256": "...", "block": [0, 120], "k": 10, "hybrid_depth": 50, "repetitions": 3,
 "modes": {"<mode>": "<description>"}, "settings_in_force": {"<mode>": {"hnsw.ef_search": "40", "hnsw.iterative_scan": "off",
 "hnsw.max_scan_tuples": "20000", "hnsw.scan_mem_multiplier": "1", "enable_sort": "on"}}, "provenance": {...}, "started": "..."}
```

## One line per pair per mode

```json
{"kind": "pair_mode", "part": "main", "size": "x1", "pair": 0, "question": "q123", "asker": "U2.req", "target": "doc-id",
 "third": 0, "workflow": "...", "mode": "AF", "setting": {...same as settings_in_force[mode]...},
 "visible_share": 0.045,
 "semantic": {
    "top10":  [["doc", 2, 7, 0.8123], ...],          // final top 10 as returned: [document, version, passage seq, similarity], rank = position
    "rows50": [["doc", 2, 7, 0.8123], ...],          // the semantic list of depth 50 as returned (the list hybrid fuses); may be shorter
    "length10": 10, "length50": 50,
    "tie_at_cut10": false, "tie_at_cut50": false,    // an equal similarity straddles the cut (the item after the last returned has the same score)
    "per_unit": [{"unit": "U1", "visible_passages": 120, "unit_passages": 10518,
                  "rows10": 10, "rows50": 38,          // rows the unit's statement returned at LIMIT 10 / LIMIT 50
                  "delivered10": 40, "delivered50": 40,// rows the HNSW index node handed on to the filter (EXPLAIN ANALYZE rows x loops); null without the index
                  "short10": false, "short50": true,  // returned fewer than min(limit, visible passages of the unit)
                  "index_used": true}]
 },
 "hybrid": {"top10": [["doc", 2, 7, 0.0325], ...], "length10": 10, "tie_at_cut10": false},   // fused score (reciprocal rank fusion)
 "keyword50": [["doc", 2, 7, 12.3], ...],             // only on the line of mode "E" (keyword search is exact in every mode)
 "exact_share": {"semantic": {"correct": 9, "recall": 0.9, "returned": 10, "exact_returned": 10},
                 "hybrid":   {"correct": 8, "recall": 0.8, "returned": 10, "exact_returned": 10}},   // against mode E of the same part
 "plan": {"units": 13, "units_index_used": 3, "shapes": ["Limit > Nested Loop > Index Scan(ann_hnsw_embedding) > Function Scan"],
          "max_scan_tuples_reached_inferred": 0},     // iterative modes: units with delivered >= max_scan_tuples, or short and unit_passages > max_scan_tuples
 "times_ms": {"semantic": [12.1, 11.9, 12.3], "hybrid": [30.2, 29.8, 31.0]},   // timed passes after one untimed warm-up, modes rotated
 "api_equal": {"semantic": true, "hybrid": true}       // main only, mode E only: equals DocumentService.similar / .hybrid row for row
}
```

Rows: `[document, version, passage seq, score]`; version and seq are integers, score a float (similarity 1 − cosine distance for
semantic, the fused score for hybrid, BM25 for keyword). Top 5 = the first 5 of `top10`. The target document is found when any row's
document equals `target` (for `union` without access control: any version).

Mode names: main E, A, B, AF (forced, ef_search 40), F100, F200, F400, F1000 (forced, ef_search n), BF (forced, iterative scan
strict_order, ef_search 40). Reference part: RE (exact on the reference), R40, R200 (forced, ef_search 40 / 200). No-filter part, per
namespace: NE (exact), N40, N200 (forced), NP40, NP200 (planner free); put the namespace in `"namespace"` on each line.

## Helpers in ann.py the other parts may call (do not edit ann.py)

| helper | what it does |
|---|---|
| `build(dsn, ns, maintenance_work_mem="1GB", rebuild=False) -> dict` | HNSW index `ann_hnsw_embedding` (pgvector defaults, vector_cosine_ops) on every unit schema of namespace `ns`, then ANALYZE |
| `SETTINGS`, `FORCED`, `ITERATIVE`, `SHOWN` | the planner/pgvector settings per mode; which modes force the index; which use iterative scan; the settings recorded |
| `set_local(conn, settings: dict)` | `SET LOCAL` each setting inside the current transaction |
| `settings_in_force(conn, settings: dict) -> dict` | the values of `SHOWN` after those settings, in a transaction of its own |
| `statement(table, filtered=True, index_usable=True) -> sql.Composed` | the arm's statement; `filtered=False`: no visible-list condition (args `(q, q, limit)` instead of `(q, docs, versions, q, limit)`); `index_usable=False`: ordering `(embedding <=> q) + 0`, which no index serves (exact) |
| `unit_search(conn, table, q, limit, settings, part=None, explain=False) -> (rows, facts)` | one unit's statement under `settings` in its own transaction; `part` = {doc: version} visible list or None for no filter; rows = [(similarity, Passage)]; facts with explain: `index`, `delivered`, `shape`, `chosen` cost |
| `merge(lists, place, limit)` | the engine's merge: sort by (−similarity, place of the document in the visible set, row), cut to `limit` |
| `merge_by_row(lists, limit)` | the engine's merge without a visible set (whole-unit search): (−similarity, row) |
| `tie_at_cut(scored, limit) -> bool` | whether the item after position `limit` has the same score as the last kept one (`scored` sorted, uncut) |
| `delivered(plan) -> int or None` | rows the HNSW index node handed on (Actual Rows x Actual Loops) |
| `ListCorpus(keyword_index, semantic_rows)` | wrapper for `retrieve.hybrid`: `.search` is the engine's keyword search, `.similar` returns the given semantic list (cut to the asked limit) |
| `hybrid_rows(access, corpus, user, query, vector)` | `retrieve.hybrid(...)` with no cut; returns the fused list (score, Passage), best first |
| `rows_of(scored) -> list` | `[[doc, version, seq, score], ...]` |
| `compare(exact, got, ties=True) -> dict` | share of the exact top 10 in `got` (ties at the 10th score count) |
| `vector_literal`, `key(p)` | the vector as SQL text; (doc, version, seq) |

## Rules every part keeps

- `pair` is the pair's place in the pairs file (0–119 for the first 120), never a count after skipped pairs; a skipped pair is listed
  in the header (`skipped`) and does not shift the numbers.
- Exact rows are exact: mode E (main) records `engine_plans_with_hnsw` (EXPLAIN of the engine's own statement per unit, at depth 10 and
  50; must be 0) and checks on every pair that its lists equal the per-unit lists of a statement no index can serve (ordering `+ 0`),
  merged by the engine's rule (ties at the cut aside); the run stops otherwise. The reference part makes RE before the HNSW index of the
  reference exists.
- Reference part: RE is made and timed before the reference's index is built, so it is not rotated with R40 / R200, and its lines carry
  `exact_same_with_index_present` (RE made again once the index exists, compared).
- Settings names: forced at ef_search 40 = `SETTINGS["AF"]`, at 200 = `SETTINGS["F200"]` (main, reference R40/R200, no-filter N40/N200);
  planner free = `SETTINGS["A"]` with ef_search set (no-filter NP40/NP200).
- Main lines also carry `top_units` (the unit of each returned top-10 passage) and `exact_found` (per passage of E's top 10, whether it
  was returned), for the per-unit tables.
- The exact modes E (main) and NE (no-filter) are made BEFORE the HNSW index of the namespace exists.
  `ann run --modes E` (and `ann_nofilter run --modes NE`) refuse to run when the index exists; the approximate modes run after
  the build, main with `--exact-from <E rows file>` (each pair's E rows are then the reference, and the engine's statement is recorded
  as `engine_plans_with_hnsw_when_index_present`), no-filter with its exact lists from the statement no index can serve. E and NE are
  therefore timed apart from the approximate modes, not rotated with them (as RE).
