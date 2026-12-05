"""The commands of the document-cost test; `python -m evalkit.doccost <command> --help` for each. See the package docstring."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def _write(obj, path: str | None) -> None:
    text = json.dumps(obj, indent=1, default=str) + "\n"
    if path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".part")
        tmp.write_text(text)
        os.replace(tmp, p)
        print(f"wrote {p}", file=sys.stderr)
    else:
        sys.stdout.write(text)


def _db(ap, namespace=True) -> None:
    ap.add_argument("--dsn", default=os.environ.get("DATABASE_URL", ""), help="PostgreSQL connection string (default $DATABASE_URL)")
    if namespace:
        ap.add_argument("--namespace", required=True, help="the repository namespace of the collection (a union snapshot's is in its build.json, e.g. union)")
        ap.add_argument("--files", required=True, help="the folder of the collection's version files (a restored snapshot's is root/<files of where.json>)")


def _shape(plan: list) -> list:
    """A plan without its cost and row estimates: the nodes, their order and their conditions."""
    import re

    return [re.sub(r"\s*\(cost=[^)]*\)", "", line) for line in plan]


def maintain_cmd(a, collection, pairs, store) -> dict:
    """`maintain`: the collection vacuumed (store.maintain); with --pairs, the ranking statements' plans of the first two pairs before and
    after, and the statements whose plan changed in shape (nodes, order, conditions; estimates left out). The world is read and closed before the vacuum, so no session of this command is open."""
    from . import observe

    picks, plans_before = [], []
    if a.pairs:
        loaded = collection.load(a.dsn, a.namespace, a.files)
        rows = json.loads(Path(a.pairs).read_text())["pairs"][:2]
        qs, vecs = pairs.question_set(), pairs.vectors([r["question"] for r in rows])
        picks = [(r["asker"], r["question"], loaded.world.visible(r["asker"], for_search=True)) for r in rows]
        loaded.repo.close()
        plans_before = [observe.plans(a.dsn, a.namespace, a.files, vis, qs[q]["text"], vecs[q]) for _, q, vis in picks]
    conn = store.connect(a.dsn)
    try:
        res = store.maintain(conn, [a.namespace, *a.also])
    finally:
        conn.close()
    if picks:
        changed = []
        for (asker, q, vis), before in zip(picks, plans_before):
            after = observe.plans(a.dsn, a.namespace, a.files, vis, qs[q]["text"], vecs[q])
            for b, c in zip(before, after):
                if _shape(b["plan"]) != _shape(c["plan"]):
                    changed.append({"asker": asker, "question": q, "statement": b["statement"], "before": b["plan"], "after": c["plan"]})
            if len(before) != len(after):
                changed.append({"asker": asker, "question": q, "statements_before": len(before), "statements_after": len(after)})
        res["plans"] = {"pairs": [[x, q] for x, q, _ in picks], "statements": sum(len(p) for p in plans_before), "changed": changed}
    return res


def main(argv=None) -> None:
    from .stages import CHANNELS

    ap = argparse.ArgumentParser(prog="python -m evalkit.doccost", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("size", help="read a snapshot's archive through and add up what it unpacks to (nothing is written)")
    s.add_argument("--snapshot", required=True, help="a snapshot folder: where.json, build.json or build_combined.json, snap.tar.zst, snap.sha256")
    s.add_argument("--out", help="write the JSON here (default: print it)")

    s = sub.add_parser("restore", help="restore a snapshot as a private PostgreSQL cluster under --root on --port (no existing cluster is touched)")
    s.add_argument("--snapshot", required=True)
    s.add_argument("--root", required=True, help="an empty folder on a disk with room for the unpacked archive (see `size`)")
    s.add_argument("--port", type=int, required=True, help="a free port for the private cluster")
    s.add_argument("--need-bytes", type=int, help="what the archive unpacks to (from `size`); read from the archive when not given")
    s.add_argument("--dry-run", action="store_true", help="print the steps only")
    s.add_argument("--out")

    s = sub.add_parser("synth", help="write the small synthetic collection (N documents of eval/data/documents) into a new namespace")
    _db(s)
    s.add_argument("--docs", type=int, default=120, help="how many documents (default 120); the targets of the sampled questions come first")
    s.add_argument("--out")

    s = sub.add_parser("load", help="load the World of a namespace and describe it; with --build, check its digest against the snapshot's build record")
    _db(s)
    s.add_argument("--build", help="build.json of the snapshot: its world_digest must be the loaded world's")
    s.add_argument("--out")

    s = sub.add_parser("copies", help="add factor-1 copies of every document of the namespace, in PostgreSQL (x100 = x10 with --factor 10)")
    _db(s)
    s.add_argument("--factor", type=int, required=True, help="the size after copying, as a multiple of the size before (2 or more)")
    s.add_argument("--out")

    s = sub.add_parser("originals", help="a new namespace holding only the original documents of a copied namespace (x10 again from x100)")
    _db(s)
    s.add_argument("--to", required=True, help="the new namespace")
    s.add_argument("--out")

    s = sub.add_parser("check-copies", help="every person x every copy (or a sample): the decision on the copy equals the decision on its original")
    _db(s)
    s.add_argument("--sample", type=int, help="check this many random (person, copy) cells instead of all")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--out")

    s = sub.add_parser("pairs", help="the fixed ordered list of every usable (question, asker) pair, chosen once on the x1 collection; every size and both tests read it")
    _db(s)
    s.add_argument("--n", type=int, help="keep only the first N of the list (default: all usable pairs)")
    s.add_argument("--seed", type=int, default=20261128)
    s.add_argument("--out", required=True)

    s = sub.add_parser("references", help="build the permitted-only reference of every asker of a pairs file, check one request per mode against it, drop it; nothing is timed")
    _db(s)
    s.add_argument("--pairs", required=True)
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--end", type=int, default=6)
    s.add_argument("--ref-prefix", default="dcref")
    s.add_argument("--ref-root", default="doccost_ref_files")
    s.add_argument("--out")

    s = sub.add_parser("run", help="the timed run of one size (one process per size), written as one JSON")
    _db(s)
    s.add_argument("--pairs", required=True, help="the pairs file (`pairs`)")
    s.add_argument("--size", required=True, help="the label of this size, e.g. x1, x10, x100, synthetic")
    s.add_argument("--start", type=int, default=0, help="the block: pairs [start:end) of the ordered list (default 0:120)")
    s.add_argument("--end", type=int, default=120)
    s.add_argument("--repetitions", type=int, default=3)
    s.add_argument("--warmup", type=int, default=1)
    s.add_argument("--channels", default=",".join(CHANNELS), help="comma-separated; default every read access point: " + ",".join(CHANNELS))
    s.add_argument("--limit", type=int, default=5)
    s.add_argument("--seed", type=int, default=1, help="recorded; the run itself draws nothing at random")
    s.add_argument("--ref-prefix", default="dcref", help="namespaces of the references: <prefix><n>, made and dropped one asker at a time")
    s.add_argument("--ref-root", default="doccost_ref_files", help="the (empty) files folder of the reference repositories")
    s.add_argument("--reference-askers", type=int, help="build the reference only for the first N askers of the block (x30, x100); default every asker")
    s.add_argument("--out", required=True)

    s = sub.add_parser("history-loops", help="the loop of every workflow and state, and how many documents of a collection are in each state, with or without one")
    _db(s)
    s.add_argument("--out")

    s = sub.add_parser("history-run", help="the history test at one multiplier on the x1 collection (one process per multiplier), written as one JSON")
    _db(s)
    s.add_argument("--pairs", required=True)
    s.add_argument("--size", required=True, help="the label, e.g. h1, h10, h100")
    s.add_argument("--multiplier", type=int, required=True, help="the target: each lengthened document reaches at least this times its history entries")
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--end", type=int, default=120)
    s.add_argument("--repetitions", type=int, default=3)
    s.add_argument("--warmup", type=int, default=1)
    s.add_argument("--channels", default=",".join(CHANNELS), help="comma-separated; default every read access point: " + ",".join(CHANNELS))
    s.add_argument("--limit", type=int, default=5)
    s.add_argument("--check-people", type=int, help="compare the visible sets of this many people (seeded sample) before and after; default all")
    s.add_argument("--oracle-per-group", type=int, default=3, help="lengthened documents per (workflow, state) given to the oracle")
    s.add_argument("--oracle-people", type=int, default=40, help="people (seeded sample, plus the first askers) whose answers the oracle gives")
    s.add_argument("--method", choices=("walk", "append"), default="walk", help="walk: rebuild each walk from creation with the loops on the way (default); append: loops in the present state")
    s.add_argument("--subset", type=int, help="pilot: lengthen only this many documents (every workflow with a loop, the pairs' open documents first)")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--out", required=True)

    s = sub.add_parser("sizes", help="one process per size: `run` (document test) or `history-run` for every size of a list given here, each writing its own JSON")
    s.add_argument("--test", choices=("documents", "histories"), required=True)
    s.add_argument("--size", action="append", required=True,
                   help="documents: LABEL=DSN|NAMESPACE|FILES (repeat per size, e.g. x1, x3, x10, x30, x100); histories: LABEL=MULTIPLIER (e.g. h1=1, h3=3)")
    s.add_argument("--dsn", default=os.environ.get("DATABASE_URL", ""), help="histories: the x1 collection")
    s.add_argument("--namespace", help="histories: the x1 collection's namespace")
    s.add_argument("--files", help="histories: the x1 collection's files")
    s.add_argument("--out-dir", required=True)
    s.add_argument("rest", nargs=argparse.REMAINDER, help="after --: options passed to every run (e.g. --pairs P --start 0 --end 60)")

    s = sub.add_parser("serve", help="one engine server process on a loopback socket (the engine's HTTP application) for the HTTP test")
    from . import httpserve, httpclient

    httpserve.add_arguments(s)
    _db(s)

    s = sub.add_parser("http-run", help="the HTTP test of one size: starts the normal servers (timers on and off), runs as their client, writes one JSON")
    httpclient.add_arguments(s)

    s = sub.add_parser("check-subset", help="from one run: the first N pairs (or questions) of the fixed list against all, per channel and measure")
    s.add_argument("run", help="the run's result file or its .records.jsonl")
    s.add_argument("--first", type=int, default=120)
    s.add_argument("--by", choices=("pair", "question"), default="pair")
    s.add_argument("--pairs", help="the fixed ordered list (default: the run's own pairs file, when its sha256 matches)")
    s.add_argument("--group", action="append", help="a row field that makes groups (repeatable; default: third and workflow)")
    s.add_argument("--md")
    s.add_argument("--json")

    s = sub.add_parser("people-run", help="the people test at one factor: the x1 people copied into a namespace of the factor, checks, then http-run of the original askers")
    from . import people

    people.add_arguments(s)

    s = sub.add_parser("workflow-run", help="the workflow test, part B, at one size: a generated workflow and test collection, checks, then http-run of the five test people")
    from . import workflows

    workflows.add_arguments(s)

    s = sub.add_parser("workflow-file", help="print a generated workflow file of part B (nothing is written to the database)")
    s.add_argument("--part", choices=("rules", "states"), required=True)
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--rules-per-state", type=int, default=10)
    s.add_argument("--rule-kind", choices=("document", "person"), default="document")

    s = sub.add_parser("workflow-real", help="the workflow test, part A: the times of x1 HTTP runs grouped by the workflow of each pair's document, with the rules per state")
    _db(s)
    s.add_argument("inputs", nargs="+", help="x1 http-run JSON files (or their .records.jsonl beside them)")
    s.add_argument("--md", required=True)
    s.add_argument("--json", required=True)

    s = sub.add_parser("summarise", help="make a run's JSON from its saved per-request records (<out>.records.jsonl), e.g. after a stop")
    s.add_argument("--records", required=True, nargs="+", help="one run's records, or the records of several machines' slices of one size")
    s.add_argument("--out", required=True)

    s = sub.add_parser("join", help="join the per-size JSON files (blocks of a size merged) into one table with precision and log-log slopes")
    s.add_argument("inputs", nargs="+")
    s.add_argument("--md", required=True)
    s.add_argument("--json", required=True)
    s.add_argument("--target", type=float, default=5.0, help="precision target in percent (default 5)")

    s = sub.add_parser("precision", help="per measure of each size (blocks merged), whether the half-width of its 95%% interval is within the target, and the worst measure")
    s.add_argument("inputs", nargs="+")
    s.add_argument("--target", type=float, default=5.0)

    s = sub.add_parser("hnsw", help="the HNSW index of the collection's chunks (build or drop, no ANALYZE) and the database-level search setting (set or reset), each recorded")
    _db(s, namespace=False)
    s.add_argument("--namespace", required=True)
    s.add_argument("--action", choices=("build", "drop", "set", "reset", "show"), required=True)
    s.add_argument("--ef-search", type=int, help="with set: hnsw.ef_search for every new session of the database (hnsw.iterative_scan is set off)")
    s.add_argument("--maintenance-work-mem", default="1GB")
    s.add_argument("--out")

    s = sub.add_parser("maintain", help="VACUUM (ANALYZE) every table of the namespaces with no other session open, then CHECKPOINT; records the visibility before and after and, with --pairs, the ranking plans of the first two pairs before and after")
    _db(s)
    s.add_argument("--also", nargs="*", default=[], help="further namespaces vacuumed with it (e.g. union_latest)")
    s.add_argument("--pairs", help="the fixed pairs file: the plans of its first two pairs are compared before and after")
    s.add_argument("--out")

    s = sub.add_parser("drop", help="drop a namespace this package made (a synthetic collection or a reference)")
    _db(s, namespace=False)
    s.add_argument("--namespace", required=True)

    a = ap.parse_args(argv)
    from . import collection, copies, join, pairs, record, reference, run, stages, store

    if a.cmd == "size":
        info = collection.snapshot_files(Path(a.snapshot))
        t = time.perf_counter()
        info["unpacks_to"] = collection.archive_contents(Path(info["archive"]), info["where"])
        info["seconds"] = round(time.perf_counter() - t, 1)
        _write(info, a.out)
    elif a.cmd == "restore":
        _write(collection.restore_plan(Path(a.snapshot), Path(a.root), a.port) if a.dry_run else
               collection.restore(Path(a.snapshot), Path(a.root), a.port, a.need_bytes), a.out)
    elif a.cmd == "synth":
        prefer = [q["doc"] for qid, q in pairs.question_set().items() if qid in set(pairs.sample_ids())]
        res = collection.build_synthetic(a.dsn, a.namespace, a.files, a.docs, prefer)
        conn = store.connect(a.dsn)
        res["analyze_seconds"] = store.analyze(conn, store.namespace_schemas(conn, a.namespace))
        res["counts"] = store.counts(conn, a.namespace)
        res["bytes"] = store.size_bytes(conn, store.namespace_schemas(conn, a.namespace))
        _write(res, a.out)
    elif a.cmd == "load":
        loaded = collection.load(a.dsn, a.namespace, a.files)
        conn = store.connect(a.dsn)
        res = {"namespace": a.namespace, "load_seconds": loaded.seconds, **collection.describe(conn, a.namespace, loaded.world),
               "copies": copies.recorded(conn, a.namespace), "peak_memory_kb": record.peak_memory_kb()}
        if a.build:
            want = json.loads(Path(a.build).read_text())["world_digest"]
            res["world_digest"] = collection.world_digest(loaded.world)
            res["world_digest_is_the_build's"] = res["world_digest"] == want
        _write(res, a.out)
    elif a.cmd == "copies":
        conn = store.connect(a.dsn)
        res = copies.make_copies(conn, a.namespace, a.factor)
        res["bytes_after"] = store.size_bytes(conn, store.namespace_schemas(conn, a.namespace))
        _write(res, a.out)
        if res["problems"]:
            sys.exit("the copies are not complete: " + "; ".join(res["problems"]))
    elif a.cmd == "originals":
        _write(copies.extract_originals(store.connect(a.dsn), a.dsn, a.namespace, a.to, a.files), a.out)
    elif a.cmd == "check-copies":
        loaded = collection.load(a.dsn, a.namespace, a.files)
        res = copies.check_copies(loaded.world, sample=a.sample, seed=a.seed)
        _write(res, a.out)
        if not res["ok"]:
            sys.exit("a copy is decided differently from its original")
    elif a.cmd == "pairs":
        loaded = collection.load(a.dsn, a.namespace, a.files)
        ids = pairs.sample_ids()
        qs = pairs.question_set()
        have = set(pairs.vectors(ids))
        conn = store.connect(a.dsn)
        res = pairs.select(loaded.world, qs, ids, have, a.n, a.seed, pairs.passages_counter(conn, a.namespace))
        res.update({"selected_on": {"namespace": a.namespace, "documents": len(loaded.world.documents)},
                    "question_sample": str(pairs.SAMPLE), "question_sample_sha256": pairs.sha256_of(pairs.SAMPLE)})
        _write(res, a.out)
    elif a.cmd == "references":
        loaded = collection.load(a.dsn, a.namespace, a.files)
        chosen = json.loads(Path(a.pairs).read_text())["pairs"][a.start:a.end]
        qs, vecs = pairs.question_set(), pairs.vectors([p["question"] for p in chosen])
        conn = store.connect(a.dsn)
        plain = stages.Plain(loaded.world, loaded.repo)
        out = []
        for i, asker in enumerate(dict.fromkeys(p["asker"] for p in chosen)):
            visible = loaded.world.visible(asker, for_search=True)
            info = reference.build(conn, a.dsn, a.namespace, f"{a.ref_prefix}{i}", visible, a.ref_root)
            index = reference.open_index(a.dsn, f"{a.ref_prefix}{i}", a.ref_root)
            p = next(x for x in chosen if x["asker"] == asker)
            info["asker"], info["checked_question"], info["equal"] = asker, p["question"], {}
            if p["question"] in vecs:
                for mode in stages.MODES:
                    hits, _ = plain.run(mode, asker, {"query": qs[p["question"]]["text"], "vector": vecs[p["question"]]}, 5)
                    ref, _ = stages.timed_reference(index, info["units"], mode, qs[p["question"]]["text"], vecs[p["question"]], 5)
                    info["equal"][mode] = stages.compare(stages.ranked_rows(hits), stages.ranked_rows(ref))
            index.repository.close()
            reference.drop(conn, f"{a.ref_prefix}{i}")
            out.append(info)
        _write({"namespace": a.namespace, "references": out}, a.out)
    elif a.cmd == "run":
        res = run.run(a.dsn, a.namespace, a.files, a.pairs, a.size, repetitions=a.repetitions, warmup=a.warmup, start=a.start, end=a.end,
                      channels=tuple(a.channels.split(",")), limit=a.limit, ref_prefix=a.ref_prefix, ref_root=a.ref_root, seed=a.seed,
                      reference_askers=a.reference_askers, out_path=a.out)
        _write(res, a.out)
        if res["failures"]:
            print(f"{len(res['failures'])} FAILURES: see 'failures' in {a.out}", file=sys.stderr)
    elif a.cmd == "history-loops":
        from . import histories

        loaded = collection.load(a.dsn, a.namespace, a.files)
        w = loaded.world
        res = {}
        for d in w.documents.values():
            m = w.workflows[d.workflow]
            kind = histories.guard_kind(m, d.timeline.choices())
            loop = histories.loops(m, kind).get(d.timeline.state)
            key = f"{d.workflow} / {d.timeline.state}" + (f" / {kind}" if kind else "")
            r = res.setdefault(key, {"documents": 0, "loop": list(loop) if loop else None})
            r["documents"] += 1
        _write({"namespace": a.namespace, "states": dict(sorted(res.items())),
                "from_states": {n: list(histories.from_states(m)) for n, m in sorted(w.workflows.items())}}, a.out)
    elif a.cmd == "history-run":
        res = run.history_run(a.dsn, a.namespace, a.files, a.pairs, a.size, a.multiplier, repetitions=a.repetitions, warmup=a.warmup, start=a.start,
                              end=a.end, channels=tuple(a.channels.split(",")), limit=a.limit, check_people=a.check_people,
                              oracle_per_group=a.oracle_per_group, oracle_people=a.oracle_people, seed=a.seed, method=a.method, subset=a.subset)
        _write(res, a.out)
        if res["failures"]:
            print(f"{len(res['failures'])} FAILURES: see 'failures' in {a.out}", file=sys.stderr)
    elif a.cmd == "sizes":
        import subprocess

        rest = [x for x in a.rest if x != "--"]
        for spec in a.size:
            label, _, value = spec.partition("=")
            out = str(Path(a.out_dir) / f"{a.test}_{label}.json")
            if a.test == "documents":
                dsn, ns, files = value.split("|")
                cmd = ["run", "--dsn", dsn, "--namespace", ns, "--files", files, "--size", label, "--out", out, *rest]
            else:
                cmd = ["history-run", "--dsn", a.dsn, "--namespace", a.namespace, "--files", a.files, "--size", label, "--multiplier", value, "--out", out, *rest]
            print(f"{record.now()} {label}: {' '.join(cmd[:1])} -> {out}", file=sys.stderr, flush=True)
            subprocess.run([sys.executable, "-m", "evalkit.doccost", *cmd], check=True)
    elif a.cmd == "serve":
        from . import httpserve

        httpserve.serve(a)
    elif a.cmd == "http-run":
        from . import httpclient

        res = httpclient.http_run(a)
        _write(res, a.out)
        if res["failures"]:
            print(f"{len(res['failures'])} FAILURES: see 'failures' in {a.out}", file=sys.stderr)
    elif a.cmd == "check-subset":
        from . import subset

        run_res = subset.load_run(a.run)
        listed, _ = subset.fixed_list(run_res, a.pairs)
        rep = subset.check_subset(run_res, a.first, a.by, listed, tuple(a.group) if a.group else subset.GROUPS)
        if a.md:
            Path(a.md).write_text(subset.markdown(rep))
        _write(rep, a.json)

    elif a.cmd == "people-run":
        from . import people

        res = people.people_run(a)
        _write(res, a.out)
        if res["failures"]:
            print(f"{len(res['failures'])} FAILURES: see 'failures' in {a.out}", file=sys.stderr)
    elif a.cmd == "workflow-run":
        from . import workflows

        res = workflows.workflow_run(a)
        _write(res, a.out)
        if res["failures"]:
            print(f"{len(res['failures'])} FAILURES: see 'failures' in {a.out}", file=sys.stderr)
    elif a.cmd == "workflow-file":
        from . import workflows

        sys.stdout.write(workflows.generate(a.part, a.n, a.rules_per_state, kind=a.rule_kind))
    elif a.cmd == "workflow-real":
        from . import workflows

        loaded = collection.load(a.dsn, a.namespace, a.files)
        res = workflows.part_a(a.inputs, loaded.world)
        Path(a.md).write_text(workflows.part_a_markdown(res))
        _write(res, a.json)
    elif a.cmd == "summarise":
        from . import httpclient
        from .records import load

        saved = httpclient.merge_saved([load(x) for x in a.records])
        http = (saved["header"].get("settings") or {}).get("interface") == "http"
        res = httpclient.finish(saved) if http else run.finish(saved)
        _write(res, a.out)
    elif a.cmd == "join":
        j = join.join(a.inputs, a.target)
        Path(a.md).write_text(join.markdown(j))
        _write(j, a.json)
    elif a.cmd == "precision":
        j = join.join(a.inputs, a.target)
        out = {"target_pct": a.target, "rule": j["rule"], "sizes": {}}
        for size, rows in j["precision_by_pairs"].items():
            last = rows[-1]
            out["sizes"][size] = {"pairs": last["pairs"], "all_within": last["all_within"], "worst": last["worst"],
                                  "first_pairs_within": next((r["pairs"] for r in rows if r["all_within"]), None), "measures": last["measures"]}
        _write(out, None)
    elif a.cmd == "hnsw":
        from . import hnsw
        conn = store.connect(a.dsn)
        if a.action == "build":
            res = hnsw.build(conn, a.namespace, a.maintenance_work_mem)
        elif a.action == "drop":
            res = hnsw.drop(conn, a.namespace)
        elif a.action == "set":
            if a.ef_search is None:
                sys.exit("--action set needs --ef-search")
            hnsw.set_search(conn, a.ef_search)
            res = {"set": {"hnsw.ef_search": a.ef_search, "hnsw.iterative_scan": "off"}, "at": record.now()}
        elif a.action == "reset":
            hnsw.reset_search(conn)
            res = {"reset": ["hnsw.ef_search", "hnsw.iterative_scan"], "at": record.now()}
        else:
            res = {}
        res.update(namespace=a.namespace, unit_schemas_with_index=hnsw.present(conn, a.namespace), settings_of_a_new_session=hnsw.search_settings(a.dsn))
        conn.close()
        _write(res, a.out)
    elif a.cmd == "maintain":
        _write(maintain_cmd(a, collection, pairs, store), a.out)
    elif a.cmd == "drop":
        conn = store.connect(a.dsn)
        if a.namespace in ("union", "docflow") or a.namespace.startswith("union_"):
            sys.exit(f"{a.namespace} is not a namespace this package makes")
        store.drop_namespace(conn, a.namespace)


if __name__ == "__main__":
    main()
