"""The timed run of one size: every pair, every channel, by stage. One process per size, one JSON per size.

Channels (`stages.CHANNELS`): the three searches (keyword, vector, hybrid), list, open and open_version (the pair's open document, which
the asker may open, by id and by the version they open), open_refused and open_version_refused (a document, or a version, the asker may
not open), each the Document service's own call; and the agent's read tools called directly with no model (tool_list, tool_open,
tool_open_refused, tool_open_version, tool_open_version_refused, and the search tool with each kind: tool_search (keyword),
tool_search_semantic, tool_search_hybrid), each reported with tool_minus_direct, its time less its
direct counterpart's in the same pass. Not timed: state-changing actions, and any model call (none is made).

For each asker of the pairs (in the order of the pairs file): with the reference on (the document test), the asker's permitted-only
reference is built (not timed; its build time and size are recorded). Then for each of the asker's pairs and each channel:

  * one warm-up pass, discarded: the plain request (the service, timed around the whole call), the staged request (`stages.Staged`)
    and, for a search with the reference on, the reference request;
  * `repetitions` timed passes; pass r runs plain, staged, reference when r is even and reference, staged, plain when r is odd.

Every pass checks that the staged request returned exactly the plain request's answer (the timers change nothing) and, for a search
with the reference, that the reference returned the plain request's ranking (ids and order, scores within 1e-9 relative). Every
difference is listed under `failures`.

Reported per channel over every timed request (pairs x repetitions), median and 95th percentile with bootstrap intervals that resample
whole questions: the staged request's stages, plain_request, instrumentation = e_request - plain_request of the same pass (search and
list), reference_request and access_adds = plain_request - reference_request of the same pass (searches with the reference), and the
visible-set stage per document and per history entry (microseconds)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import collection, copies, pairs as pairs_mod, record, reference, stages, stats, store

SEARCH_STAGES = ("a_visible", "b_store_list", "c_keyword", "d_vector", "rest", "e_request")
STAGES = {"keyword": ("a_visible", "b_store_list", "c_keyword", "rest", "e_request"),
          "vector": ("a_visible", "b_store_list", "d_vector", "rest", "e_request"),
          "hybrid": SEARCH_STAGES,
          "list": ("a_visible", "per_document", "e_request"),
          **{c: ("decision", "e_request") for c in stages.OPENS},
          **{c: ("e_request",) for c in stages.TOOLS}}
REFUSED = ("open_refused", "open_version_refused", "tool_open_refused", "tool_open_version_refused")
DESCRIPTION = ("Every read access point is timed: the six direct calls of the Document service (list; open; open a named version; keyword, "
               "semantic and hybrid search), open and open-version each for a document or version the asker may open and one they may not (refused), "
               "and the four agent tools (list, open, open version, search) called directly with no model, each reported beside its direct "
               "counterpart with the difference. Not timed: state-changing actions (they change the document, so a repetition would not be the "
               "same request), and any model call (none is made: question vectors are the stored ones).")
EXPECTATION = ("Expected, printed beside the results and not enforced: search and list grow with the number of documents; open does not grow "
               "with the number of documents but grows with that document's history length; the ranking stages do not grow with the history length.")


def header(kind: str, size: str, pairs_file: str, settings: dict) -> dict:
    return {"study": kind, "size": size, "description": DESCRIPTION, "expectation": EXPECTATION, "started": record.now(),
            "provenance": record.provenance(), "settings": {**settings, "pairs_file": str(pairs_file), "pairs_file_sha256": pairs_mod.sha256_of(Path(pairs_file))}}


def versions_for(world, p: dict) -> dict:
    """The named versions of a pair: the version the asker opens of the open document, and a (document, version) the asker may not
    open by name: another version of the open document where it has one, else the newest version of the asker's hidden document."""
    doc = world.documents[p["open_doc"]]
    mine = world.readable_version(p["open_doc"], p["asker"], for_search=False)
    other = next((v for v in range(1, doc.timeline.version + 1) if v != mine), None)
    if other is not None:
        refused = (p["open_doc"], other)
    elif p.get("hidden_doc") in world.documents:
        refused = (p["hidden_doc"], world.documents[p["hidden_doc"]].timeline.version)
    else:
        refused = (None, None)
    return {"open_version": mine, "refused_version_doc": refused[0], "refused_version": refused[1]}


def requests_of(chosen: list[dict], world) -> tuple[list[dict], list[dict], dict, dict]:
    """(pairs to time, pairs skipped with the reason, question set, vectors)."""
    qs = pairs_mod.question_set()
    vecs = pairs_mod.vectors([p["question"] for p in chosen])
    todo, skipped = [], []
    for p in chosen:
        why = ("no stored vector" if p["question"] not in vecs else "the asker is not a person of this collection" if p["asker"] not in world.users
               else "its open document is not in this collection" if p.get("open_doc") not in world.documents else None)
        (skipped.append(dict(p, reason=why)) if why else todo.append(p))
    return todo, skipped, qs, vecs


def time_pairs(world, repo, todo: list[dict], qs: dict, vecs: dict, *, channels, repetitions: int, warmup: int, limit: int,
               conn=None, dsn: str | None = None, namespace: str | None = None, ref_prefix: str = "dcref", ref_root: str = "doccost_ref_files",
               with_reference: bool = True, reference_askers: int | None = None, records=None) -> tuple[list, list, list]:
    """`reference_askers`: only the first that many askers (in the order of the pairs) get the permitted-only reference (None: all)."""
    from docflow.stores.postgres_repository import PREPARED_BELOW

    if repetitions < 1 or warmup < 1:
        raise SystemExit("at least one warm-up pass and one timed repetition")
    stages.check_stock_world(world)
    plain, staged = stages.Plain(world, repo), stages.Staged(world, repo)
    failures, per_pair, refs = [], [], []
    for i, asker in enumerate(dict.fromkeys(p["asker"] for p in todo)):
        # the asker's first calls of the visible set in this process (finding, then opening), timed: on an engine that keeps no
        # decisions between calls they cost what every later call costs; the timed repetitions are compared with them
        t = stages.clock()
        visible = world.visible(asker, for_search=True)
        first_find = stages.clock() - t
        t = stages.clock()
        world.visible(asker, for_search=False)
        first_open = stages.clock() - t
        info, index = None, None
        if with_reference and (reference_askers is None or i < reference_askers):
            ref_ns = f"{ref_prefix}{i}"
            info = reference.build(conn, dsn, namespace, ref_ns, visible, ref_root)
            info["asker"] = asker
            refs.append(info)
            if not info["complete"]:
                failures.append({"asker": asker, "what": "the reference does not hold every permitted passage", "detail": info["permitted"]})
            index = reference.open_index(dsn, ref_ns, ref_root)
        try:
            for p in (x for x in todo if x["asker"] == asker):
                req = {"query": qs[p["question"]]["text"], "vector": vecs[p["question"]], "open_doc": p.get("open_doc"),
                       "hidden_doc": p.get("hidden_doc") if p.get("hidden_doc") in world.documents else None, **versions_for(world, p)}
                todo_channels = [c for c in channels if stages.available(c, req)]
                row = {**p, "visible_documents_here": len(visible), "store_statements": "may be prepared" if len(visible) < PREPARED_BELOW else "planned each time",
                       "open_doc_history_entries": len(world.documents[req["open_doc"]].timeline.entries),
                       "hidden_doc_history_entries": len(world.documents[req["hidden_doc"]].timeline.entries) if req["hidden_doc"] in world.documents else None,
                       "first_calls": {"visible_find": first_find, "visible_open": first_open, "first_pair_of_asker": not any(r["asker"] == asker for r in per_pair)},
                       "channels": {}}
                if info:
                    row.update(passages_ranked=info["passages"], vector_passages=info["vector_passages"])
                row["named_versions"] = {k: req[k] for k in ("open_version", "refused_version_doc", "refused_version")}
                row["not_available"] = [c for c in channels if c not in todo_channels]
                for ch in todo_channels:
                    ref_on = index is not None and ch in stages.SEARCHES
                    for _ in range(warmup):
                        plain.run(ch, asker, req, limit)
                        staged.run(ch, asker, req, limit)
                        if ref_on:
                            stages.timed_reference(index, info["units"], ch, req["query"], req["vector"], limit)
                    reps = []
                    for r in range(repetitions):
                        got = {}
                        order = ("plain", "staged", "reference") if r % 2 == 0 else ("reference", "staged", "plain")
                        for side in order:
                            if side == "plain":
                                got["plain"] = plain.run(ch, asker, req, limit)
                            elif side == "staged":
                                got["staged"] = staged.run(ch, asker, req, limit)
                            elif ref_on:
                                got["reference"] = stages.timed_reference(index, info["units"], ch, req["query"], req["vector"], limit)
                        (pa, pe), (sa, st) = got["plain"], got["staged"]
                        same = stages.answer_rows(ch, pa) == stages.answer_rows(ch, sa)
                        rep = {**{k: st[k] for k in STAGES[ch]}, "plain_request": pe, "order": "even" if r % 2 == 0 else "odd", "staged_equals_plain": same,
                               "visible_docs": st.get("visible_docs")}
                        if not same:
                            failures.append({"question": p["question"], "asker": asker, "channel": ch, "repetition": r, "what": "the staged request answered otherwise than the plain request"})
                        refused = pa == "not found" or pa == {"error": "not_found"}
                        if stages.TOOLS.get(ch, ch) in stages.OPENS and refused != (ch in REFUSED):
                            failures.append({"question": p["question"], "asker": asker, "channel": ch, "repetition": r,
                                             "what": "a refusal was expected and the document was opened" if ch in REFUSED else "the document was refused"})
                        if ref_on:
                            rh, rt = got["reference"]
                            cmp = stages.compare(stages.ranked_rows(pa), stages.ranked_rows(rh))
                            rep.update(reference_request=rt, reference_equals_normal=cmp["equal"], max_score_difference=cmp["max_score_difference"], hits=len(pa))
                            if not cmp["equal"]:
                                failures.append({"question": p["question"], "asker": asker, "channel": ch, "repetition": r, "what": "the reference ranking differs from the normal request", **cmp})
                        reps.append(rep)
                    row["channels"][ch] = reps
                per_pair.append(row)
                if records is not None:  # on disk before anything is computed from it
                    i_row = len(per_pair) - 1
                    records.write("row", index=i_row, row={k: v for k, v in row.items() if k != "channels"})
                    for ch, reps in row["channels"].items():
                        for rep in reps:
                            records.write("rep", index=i_row, channel=ch, rec=rep)
                    records.sync()
        finally:
            if index is not None:
                index.repository.close()
                reference.drop(conn, f"{ref_prefix}{i}")
    return per_pair, refs, failures


def summarise(per_pair: list[dict], channels, documents: int, history_entries: int | None = None, stages_map: dict | None = None,
              instrumented=None) -> dict:
    """`stages_map`: the measures of each channel (default the direct test's); `instrumented`: the channels whose timed and untimed
    requests are compared (default the searches and list). Every measure keeps its own labels (pair, asker, question) for each of its
    values: a measure that exists for some requests only (the reference, for the askers that have one) is summarised over those."""
    stages_map = STAGES if stages_map is None else stages_map
    instrumented = (*stages.SEARCHES, "list") if instrumented is None else tuple(instrumented)
    out = {}
    for ch in channels:
        series: dict[str, list] = {}
        reps_every = [rep for row in per_pair for rep in row["channels"].get(ch, [])]
        reps_all = [rep for rep in reps_every if rep.get("status_ok", True)]  # an answer with an unexpected status is left out, and counted

        def add(k, v, row):
            series.setdefault(k, []).append((v, f"{row['question']}|{row['asker']}", row["asker"], row["question"]))

        for row in per_pair:
            for i, rep in enumerate(row["channels"].get(ch, [])):
                if not rep.get("status_ok", True):
                    continue
                for k in stages_map[ch]:
                    add(k, rep[k] * 1e3, row)
                if "plain_request" in rep:
                    add("plain_request", rep["plain_request"] * 1e3, row)
                    if ch in instrumented:
                        add("instrumentation", (rep["e_request"] - rep["plain_request"]) * 1e3, row)
                if ch in stages.TOOLS:
                    direct = row["channels"].get(stages.TOOLS[ch], [])
                    if i < len(direct) and direct[i].get("status_ok", True):
                        side = "plain_request" if "plain_request" in rep and "plain_request" in direct[i] else "e_request"
                        add("tool_minus_direct", (rep[side] - direct[i][side]) * 1e3, row)
                if "reference_request" in rep:
                    add("reference_request", rep["reference_request"] * 1e3, row)
                    if "reference_server" in rep:  # over HTTP: the timed normal request against the reference request of the same pass
                        adds = rep["e_request"] - rep["reference_request"]
                        add("access_adds", adds * 1e3, row)
                        add("access_adds_checking", rep["a_visible"] * 1e3, row)
                        add("access_adds_enforcing", (adds - rep["a_visible"]) * 1e3, row)
                        add("normal_minus_reference_server_totals", (rep["server_total"] - rep["reference_server"]) * 1e3, row)
                        if ch in stages.SEARCHES and "pass" in rep:  # each side's ranking in each timed pass: a drift from pass to pass shows here
                            add(f"normal_ranking_pass{rep['pass']}", (rep["server_total"] - rep["a_visible"]) * 1e3, row)
                            add(f"reference_ranking_pass{rep['pass']}", rep["reference_server"] * 1e3, row)
                    else:
                        add("access_adds", (rep["plain_request"] - rep["reference_request"]) * 1e3, row)
                if "first_reader" in rep:  # the same measures for first and later readers of the question's data in the pass
                    lab = "first_reader" if rep["first_reader"] else "later_reader"
                    for k in ("e_request", "c_keyword", "d_vector"):
                        if k in rep and k in stages_map[ch]:
                            add(f"{k}_{lab}", rep[k] * 1e3, row)
                    if "reference_request" in rep and "reference_first_reader" in rep:
                        add(f"reference_request_{'first_reader' if rep['reference_first_reader'] else 'later_reader'}", rep["reference_request"] * 1e3, row)
                if "a_visible" in rep:
                    add("a_visible_per_document_us", rep["a_visible"] * 1e6 / documents, row)
                    if history_entries:
                        add("a_visible_per_history_entry_us", rep["a_visible"] * 1e6 / history_entries, row)
        if not reps_all:
            continue
        cols = {k: list(zip(*v)) for k, v in series.items()}  # k -> (values, pairs, askers, questions)
        normal = stats.median(stats.pair_values(*cols["plain_request" if "plain_request" in cols else "e_request"][:3])[1])
        m = {k: stats.pair_summary(list(v), list(pa), list(asks), normal if k in stats.DIFFERENCES else None, list(qs), "us" if k.endswith("_us") else "ms")
             for k, (v, pa, asks, qs) in cols.items()}
        m["requests"] = len(reps_all)
        m["left_out_unexpected_status"] = len(reps_every) - len(reps_all)
        m["staged_equals_plain"] = sum(r.get("staged_equals_plain", False) for r in reps_all)
        if any("reference_equals_normal" in r for r in reps_all):
            m["reference_equals_normal"] = sum(r.get("reference_equals_normal", False) for r in reps_all)
            m["requests_with_reference"] = sum("reference_equals_normal" in r for r in reps_all)
        out[ch] = m
    firsts = [row for row in per_pair if row.get("first_calls", {}).get("first_pair_of_asker")]
    if firsts:
        groups = [row["asker"] for row in firsts]
        pair_of = [f"{row['question']}|{row['asker']}" for row in firsts]
        m = {}
        for k in ("visible_find", "visible_open"):
            v = [row["first_calls"][k] * 1e3 for row in firsts]
            m[k] = stats.pair_summary(v, pair_of, groups, None, [row["question"] for row in firsts])
        m["requests"] = len(firsts)
        m["note"] = ("each asker's first call of the visible set in the process (one per asker), against which the timed a_visible of the "
                     "searches (finding) and of list (opening) are compared: equal distributions when the engine keeps nothing between calls")
        out["first_calls"] = m
    return out


def block(pairs_file: str, start: int, end: int | None) -> tuple[list[dict], dict]:
    """Pairs [start:end) of the fixed ordered list, and the block's record."""
    full = json.loads(Path(pairs_file).read_text())["pairs"]
    end = len(full) if end is None else min(end, len(full))
    return full[start:end], {"start": start, "end": end, "list_length": len(full), "rule": stats.RULE}


def run(dsn: str, namespace: str, files: str, pairs_file: str, size: str, *, repetitions: int = 3, warmup: int = 1, start: int = 0, end: int | None = 120,
        channels=stages.CHANNELS, limit: int = 5, ref_prefix: str = "dcref", ref_root: str = "doccost_ref_files", seed: int = 1,
        reference_askers: int | None = None, out_path: str | None = None) -> dict:
    """The document test at one size, on the pairs [start:end) of the pairs file; the reference for every asker, or for the first
    `reference_askers` (the large sizes). With `out_path`, every pair's requests are written to `<out_path>.records.jsonl` as soon as
    they are timed (`records`), and the result is made from that file (`finish`)."""
    from .records import Records
    from docflow.stores.postgres_repository import PREPARED_BELOW

    out = header("document cost", size, pairs_file, {"repetitions": repetitions, "warmup": warmup, "limit": limit, "channels": list(channels),
                                                     "prepared_below": PREPARED_BELOW, "seed": seed,
                                                     "reference_askers": reference_askers})
    chosen, out["block"] = block(pairs_file, start, end)
    conn = store.connect(dsn)
    out["postgres"] = record.postgres(conn)
    loaded = collection.load(dsn, namespace, files)
    world, repo = loaded.world, loaded.repo
    out["collection"] = {"namespace": namespace, "load_seconds": loaded.seconds, **collection.describe(conn, namespace, world),
                         "history_entries_total": sum(len(d.timeline.entries) for d in world.documents.values()),
                         "copies": copies.recorded(conn, namespace),
                         "chunk_indexes": store.indexes_of(conn, next(iter(store.unit_schemas(conn, namespace).values())))}
    out["settings"]["prepare_threshold"] = repo._conn.prepare_threshold
    todo, skipped, qs, vecs = requests_of(chosen, world)
    out["pairs"] = {"asked": len(chosen), "timed": len(todo), "skipped": skipped}
    out["load_average_before_timing"] = record.load_average()
    records = Records(str(out_path) + ".records.jsonl") if out_path else None
    if records is not None:
        records.write("header", **out)
        records.sync()
    t = time.perf_counter()
    try:
        per_pair, refs, failures = time_pairs(world, repo, todo, qs, vecs, channels=channels, repetitions=repetitions, warmup=warmup, limit=limit,
                                              conn=conn, dsn=dsn, namespace=namespace, ref_prefix=ref_prefix, ref_root=ref_root, with_reference=True,
                                              reference_askers=reference_askers, records=records)
        tail = {"timed_seconds": round(time.perf_counter() - t, 1), "references": refs, "failures": failures, "peak_memory_kb": record.peak_memory_kb(),
                "load_average_after_timing": record.load_average(), "finished": record.now()}
        if records is not None:
            records.write("tail", **tail)
    finally:
        if records is not None:
            records.close()
        repo.close()
        conn.close()
    if records is not None:
        from .records import load

        return finish(load(records.path))
    return finish({"header": out, "rows": per_pair, "tail": tail})


def finish(saved: dict) -> dict:
    """A direct run's result from what it saved (`records.load`): the header, the pairs with their requests, the tail; the summary
    computed here. A run that did not reach its tail is marked unfinished and summarised over what it timed."""
    out = {**saved["header"], "per_pair": saved["rows"]}
    if saved["tail"] is None:
        out["unfinished"] = True
        out.setdefault("failures", []).append({"what": "the run stopped before its end: summarised over the pairs it timed"})
    else:
        out.update(saved["tail"])
    out["summary"] = summarise(out["per_pair"], out["settings"]["channels"], out["collection"]["documents"], out["collection"].get("history_entries_total"))
    return out


def history_run(dsn: str, namespace: str, files: str, pairs_file: str, size: str, multiplier: int, *, repetitions: int = 5, warmup: int = 1,
                start: int = 0, end: int | None = 120, channels=stages.CHANNELS, limit: int = 5, check_people: int | None = None,
                oracle_per_group: int = 3, oracle_people: int = 40, seed: int = 1, method: str = "walk", subset: int | None = None) -> dict:
    """The history test at one multiplier, on the x1 collection: the histories lengthened in this process (`histories.lengthen`), checked,
    then the pairs [start:end) timed as in the document test, without the reference (the passages do not change). With `subset`, only
    that many documents are lengthened (`histories.subset`: every workflow with a loop on some path, the pairs' open documents first):
    a pilot of the build time per document and of the cost of a request on such documents. Each multiplier is its own process and
    builds its own lengthened world from the x1 collection."""
    from docflow.stores.postgres_repository import PREPARED_BELOW

    from . import histories

    out = header("history cost", size, pairs_file, {"repetitions": repetitions, "warmup": warmup, "limit": limit, "channels": list(channels),
                                                    "prepared_below": PREPARED_BELOW, "seed": seed, "multiplier": multiplier,
                                                    "check_people": check_people, "oracle_per_group": oracle_per_group, "oracle_people": oracle_people,
                                                    "method": method, "subset": subset,
                                                    "rule": "walks rebuilt from creation; the extra rounds taken at the earliest state on the path that has a loop "
                                                            "and where a round leaves access unchanged; a walk that cannot be rebuilt is lengthened in its present state"})
    chosen, out["block"] = block(pairs_file, start, end)
    conn = store.connect(dsn)
    out["postgres"] = record.postgres(conn)
    loaded = collection.load(dsn, namespace, files)
    world, repo = loaded.world, loaded.repo
    out["collection"] = {"namespace": namespace, "load_seconds": loaded.seconds, **collection.describe(conn, namespace, world)}
    people = sorted(world.users) if check_people is None else histories.oracle_people(world, check_people, seed)
    t = time.perf_counter()
    before = histories.visible_sets(world, people)
    before_s = round(time.perf_counter() - t, 1)
    originals = {d: doc.timeline for d, doc in world.documents.items()}
    from docflow.document_service.retrieve import PartitionedIndex

    index = PartitionedIndex(repo)
    texts = lambda d, v: [p.content for p in sorted(index.passages_of(d, v), key=lambda p: p.seq)] or None  # the host's binding: a signature binds to these
    only = histories.subset(world, subset, [p.get("open_doc") for p in chosen], seed) if subset else None
    done = histories.lengthen(world, multiplier, method, only=only, texts=texts)
    if only is not None:
        out["histories_subset"] = {"documents": len(only), "by_workflow": {w: sum(1 for d in only if world.documents[d].workflow == w) for w in sorted(world.workflows)}}
    out["histories"] = {k: v for k, v in done.items() if k != "walks"}
    out["histories"]["walks_recorded"] = len(done["walks"])
    out["checks"] = {"same_access": {**histories.same_access(before, world), "before_seconds": before_s}}
    if done["walks"]:
        sample = histories.oracle_sample(done, world, oracle_per_group, seed)
        askers = [p["asker"] for p in chosen]
        out["checks"]["oracle"] = histories.oracle_check(world, done, originals, sample, histories.oracle_people(world, oracle_people, seed, askers[:10]))
    failures = []
    for name, c in out["checks"].items():
        if not c["ok"]:
            failures.append({"what": f"check {name} failed", **{k: v for k, v in c.items() if k.startswith("first")}})
    todo, skipped, qs, vecs = requests_of(chosen, world)
    out["pairs"] = {"asked": len(chosen), "timed": len(todo), "skipped": skipped}
    out["load_average_before_timing"] = record.load_average()
    t = time.perf_counter()
    per_pair, _, timing_failures = time_pairs(world, repo, todo, qs, vecs, channels=channels, repetitions=repetitions, warmup=warmup, limit=limit,
                                              with_reference=False)
    out["timed_seconds"] = round(time.perf_counter() - t, 1)
    out.update(per_pair=per_pair, failures=failures + timing_failures,
               summary=summarise(per_pair, channels, len(world.documents), done["entries"]["total"]),
               peak_memory_kb=record.peak_memory_kb(), load_average_after_timing=record.load_average(), finished=record.now())
    repo.close()
    conn.close()
    return out
