"""The eight E5 worlds held in one table, and their generated siblings at sizes x1 .. x10 (evalkit.scaling.growth).

The union build (`evalkit.scaling.union`) and E5 at larger sizes (`evalkit.e5_scale`) take from here: WORLDS (the seven placed-document
worlds and the regulations), `templates_of` and `unit_ids` (the templates of the siblings and the units of each world), `owners`,
`passages_of`, `world_of` and `check_siblings`. The rest of the module is the filtered-search measurement these functions were written
for (exact, shared and per-unit HNSW, hybrid; evalkit.scaling.hnsw); it has no command. In its hybrid arm the
HNSW lists re-sorted by distance before fusion, as pgvector advises for relaxed_order, are counted when they were not already in
(distance, row) order."""
from __future__ import annotations

import dataclasses
import json
import os
import resource
import statistics
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path

import numpy as np

from docflow.document_service.retrieve import HYBRID_DEPTH, RRF_K, fuse
from docflow.stores.search_index import Corpus, Passage
from evalkit.commit_record import commit_record
from evalkit.retrieval_utility import ROOT
from evalkit.scaling import digests, growth, parts
from evalkit.scaling import hnsw as I
from evalkit.scaling import substitution as SB
from evalkit.scaling.common import E5World, connect, machine, rotated, settle, summary, summary_ms, timed, write

TITLE = "filtered search at real selectivity"
SIZES = tuple(range(1, 11))  # x1 .. x10: every whole size of the pool, the smaller ones nested in the larger
BUILDS = 3  # each size's indexes are built this many times (pgvector's build is not seeded)
WORLDS = ("card1_policy_analysis_simple", "card2_policy_analysis_individual", "card5_policy_analysis_sensitive", "card7_official_document",
          "knowledge_asset", "policy_analysis_other_unit_single", "policy_analysis_team_single", "regulation_single")
ARMS = ("shared_hnsw", "unit_hnsw")
SHARED = "scaling_sf_shared"
UNIT = "scaling_sf_unit_{}"
SUBST = "scaling_sf_subst"  # arm Y of the substitution control, one asker at a time
BUILD_TABLE = "scaling_sf_build"  # the record of the build the database holds
MARK = I.MARK  # refused in a world document id: a "+" names a generated document
SUBST_ARMS = ("X", "Y")


def world_of(name: str):
    """The E5 world `name`, built in this process (the E5 setup is loaded once for every world), with all of its sampled pairs: a part
    of this study (SCALING_PAIR_SLICE) is a slice of the pairs of every world taken together (prepare()), not of each world's, so the
    setting is set aside while the world is built."""
    part = os.environ.pop("SCALING_PAIR_SLICE", None)
    try:
        return E5World(name)
    finally:
        if part is not None:
            os.environ["SCALING_PAIR_SLICE"] = part


def owners(worlds: dict) -> dict:
    """Document id -> world of every world's documents. Stops the run if a document is in two worlds, or if a document id holds MARK."""
    owner: dict = {}
    for name, w in worlds.items():
        for d in w.base:
            if d in owner:
                sys.exit(f"strong_filter: document {d} is in two worlds ({owner[d]} and {name}): the table would hold it twice")
            if MARK in d:
                sys.exit(f"strong_filter: document id {d} holds {MARK!r}")
            owner[d] = name
    return owner


def union(worlds: dict) -> tuple[list, np.ndarray, dict]:
    """(rows (document id, version), their vectors, document id -> world) of every world's passages, in WORLDS order (owners())."""
    owner = owners(worlds)
    rows = [(d, v) for w in worlds.values() for d, v, _ in w.rows]
    vectors = np.concatenate([np.asarray(w.vectors, dtype=np.float32) for w in worlds.values()])
    if len(rows) != len(vectors):
        sys.exit("strong_filter: the rows and the vectors do not match one to one")
    return rows, vectors, owner


def person_ids(worlds: dict) -> dict:
    """(world, person id) -> the id of that person in the table, by the union's rule (evalkit.scaling.union_ids): the id itself when
    every world that holds it holds the same record, else "<id>@<world>" in every world that holds it, so two different people who
    share an id in two worlds are never one asker (their readable sets are not merged)."""
    from evalkit.scaling.union_ids import Ids, conflicts
    ids = Ids(*conflicts(worlds))
    out = {(name, u): ids.person(name, u) for name, w in worlds.items() for u in w.world.users}
    known = {u for w in worlds.values() for u in w.world.users}
    clash = sorted({p for (_, u), p in out.items() if p != u and p in known})
    if clash:
        sys.exit(f"strong_filter: the qualified person ids {clash[:3]} are ids of other people")
    return out


def foreign(readable: dict, own: dict) -> list:
    """The documents of a readable set that are not documents of the pair's own world (`own`: its documents)."""
    return sorted(d for d in readable if d not in own)


def unit_id(unit) -> str:
    """A world unit as the name of its table: a unit id string; any other value (None, a number) stops the run."""
    if not isinstance(unit, str) or not unit:
        sys.exit(f"strong_filter: a world unit is not a unit id string: {unit!r}")
    return unit


def readable_share(readable: dict, rows: list) -> float:
    """The share of the rows (document id, version) an asker may read."""
    return sum(1 for d, v in rows if readable.get(d) == v) / len(rows) if rows else 0.0


def leaks(got: list, readable: dict) -> list:
    """The results (distance, row, document id, version) that hold a version outside the asker's readable set; a document of
    another world is never in it."""
    return [x for x in got if readable.get(x[2]) != x[3]]


def recorded(results: list) -> list:
    """The results of one query as [document id, version, cosine distance], nearest first (by distance, then row: under
    hnsw.iterative_scan = relaxed_order a list can come back slightly out of order)."""
    return [[r[2], int(r[3]), float(r[0])] for r in sorted(results, key=lambda r: (float(r[0]), int(r[1])))]


def same_results(results: list, first: list) -> list[bool]:
    """Per pair, whether a build's recorded results are those of build 1."""
    return [r == f for r, f in zip(results, first)]


def arm_summary(results: list, exact: list, secs: list, groups: list, leaks_checked: bool = True) -> dict:
    """An arm at one build and ef, scored against `exact` (the filtered exact lists; for the control, the unfiltered ones): time
    (common.summary), recall@10 per pair by passage and within the exact 10th distance, each mean with its 95% interval (questions
    resampled, hnsw.mean_ci), the generated share of each list and of the exact list it is scored against, each with its mean, the
    pairs below 0.8 and the lists with fewer than LIMIT results. `leaks` is 0 for a list checked against the readable set (a leak
    stops the run) and None for the unfiltered lists."""
    rec = [I.recall(g, e) for g, e in zip(results, exact)]
    wit = [I.recall_within(g, e) for g, e in zip(results, exact)]
    short = [len(g) < I.LIMIT for g in results]
    gen = [round(I.generated_share(g), 4) for g in results]
    egen = [round(I.generated_share(e), 4) for e in exact]
    return {"ms": summary(secs, groups), "recall_at_10": summary_ms(rec, groups), "recall_at_10_mean": round(statistics.mean(rec), 4),
            "recall_at_10_mean_ci95": I.mean_ci(rec, groups), "recall": rec,
            "recall_within_exact_10th_mean": round(statistics.mean(wit), 4), "recall_within_exact_10th_mean_ci95": I.mean_ci(wit, groups),
            "recall_within_exact_10th": wit, "generated_share": gen, "generated_share_mean": round(statistics.mean(gen), 4),
            "exact_generated_share": egen, "exact_generated_share_mean": round(statistics.mean(egen), 4),
            "pairs_recall_below_0.8": sum(r < 0.8 for r in rec), "short_results": sum(short),
            "short_share": round(sum(short) / len(short), 4), "leaks": 0 if leaks_checked else None}


def visible_of(w, person: str) -> dict:
    """What `person` reads in world `w` (document id -> version), as E5World.visible_base gives it; {} for a person the world does
    not hold."""
    w.world.documents = dict(w.base)
    return dict(w.world.visible(person)) if person in w.world.users else {}


def union_readable(per_world: list[dict]) -> dict:
    """One person's readable set over every world: the union of their readable sets in each. Stops the run if two worlds give
    the same document."""
    out: dict = {}
    for v in per_world:
        both = sorted(set(out) & set(v))
        if both:
            sys.exit(f"strong_filter: documents read in two worlds: {both[:3]}")
        out.update(v)
    return out


def check_union(union: dict, own: dict, person: str, seen: dict, owner: dict, template: dict | None = None) -> None:
    """Stops the run unless every entry of a union readable set is what its document's own world lets the person read (`seen`: world
    -> person -> readable set; `owner`: document -> world; `template`: document -> the world document whose access it takes, a sibling's
    template, itself for a world document), and the own-world set is part of it."""
    t = template or {}
    wrong = [(d, v) for d, v in union.items() if d not in owner or seen[owner[d]].get(person, {}).get(t.get(d, d)) != v]
    if wrong:
        sys.exit(f"strong_filter: the readable set of {person} holds versions no world lets them read, e.g. {wrong[:3]}")
    missing = [d for d, v in own.items() if union.get(d) != v]
    if missing:
        sys.exit(f"strong_filter: the readable set of {person} lacks their own world's entries, e.g. {missing[:3]}")


def passages_of(w) -> list:
    """A world's passages in the order of its rows (E5World.rows: each document up to its current version, each version's passages
    in order)."""
    return [p for d, doc in w.base.items() for v in range(1, doc.timeline.version + 1) for p in w.corpus.passages_of(d, v)]


def fused(keyword: list, near: list, passage: list) -> list:
    """The hybrid top LIMIT as (document id, version, passage number): retrieve.fuse of the keyword list ((score, passage)) and the
    semantic list (distance, row, document id, version), each row's passage taken from `passage` (row -> passage). The semantic list
    is put in order first (by distance, then row): under hnsw.iterative_scan = relaxed_order it can come back slightly out of order,
    and fusion scores by rank."""
    near = sorted(near, key=lambda r: (float(r[0]), int(r[1])))
    return [(p.doc, p.version, p.seq) for _, p in fuse(keyword, [(1 - float(r[0]), passage[int(r[1])]) for r in near], limit=I.LIMIT)]


def in_order(near: list) -> bool:
    """Whether a semantic list (distance, row, ...) came back in (distance, row) order."""
    keys = [(float(r[0]), int(r[1])) for r in near]
    return keys == sorted(keys)


def hybrid_leaks(keyword: list, near: list, hyb: list, readable: dict) -> list:
    """What a hybrid list holds outside the readable set: in its keyword list ((score, passage)), its semantic list (distance, row,
    document id, version) or its fused list ((document id, version, passage number))."""
    return ([(p.doc, p.version) for _, p in keyword if readable.get(p.doc) != p.version] + [x[2:] for x in leaks(near, readable)]
            + [(d, v) for d, v, _ in hyb if readable.get(d) != v])


def key_recall(got: list, want: list) -> float:
    """The share of the exact hybrid top list that this list found (by passage)."""
    return len(set(map(tuple, got)) & set(map(tuple, want))) / len(want) if want else 1.0


def short_counts(lists: list, available: list) -> dict:
    """The semantic lists shorter than HYBRID_DEPTH, and those shorter than the passages the pair may read (up to HYBRID_DEPTH),
    which only the search, not the filter, explains."""
    return {"shorter_than_depth": sum(len(x) < HYBRID_DEPTH for x in lists),
            "shorter_than_available": sum(len(x) < min(HYBRID_DEPTH, a) for x, a in zip(lists, available))}


def slice_of(text: str | None, total: int, what: str) -> tuple[int, int] | None:
    """start:stop as a part of `total` items, or None for no part. Stops the run for a part outside 0..total or an empty one."""
    if not text:
        return None
    lo, hi = (int(x) for x in text.split(":"))
    if not 0 <= lo < hi <= total:
        sys.exit(f"strong_filter: {what} {text} is not a part of the {total} {'pairs' if what == 'SCALING_PAIR_SLICE' else 'askers'}")
    return lo, hi


def pair_slice(total: int) -> tuple[int, int] | None:
    """The part of the pairs this run takes (SCALING_PAIR_SLICE=start:stop over the pairs of every world taken together, in WORLDS
    order and each world's sample order), or None for every pair."""
    return slice_of(os.environ.get("SCALING_PAIR_SLICE"), total, "SCALING_PAIR_SLICE")


# The corpus metadata under eval/data that gives each world document its type, language, kind, title (a memo: its topic) and domain
META_FILES = (("documents/docs.json", "policy_analysis", "analysis"), ("same_topic_memos/docs.jsonl", "policy_memo", "memo"),
              ("regulations/plan.json", "regulation", "regulation"))


def document_meta(data: Path = ROOT / "eval" / "data") -> dict[str, tuple[str, str, str, str, str | None]]:
    """Every world document's (type, language, topic kind, title, domain): the policy analyses (documents/docs.json: the title is
    its "topic"), the same-topic memos (same_topic_memos/docs.jsonl, one line per version: the memo's topic string, no domain) and
    the regulations (regulations/plan.json: the world's document of a regulation is its text, <id>/text). Stops the run if one
    document is given two different entries."""
    out: dict = {}

    def put(d, got):
        if out.setdefault(d, got) != got:
            sys.exit(f"strong_filter: {d} has two entries in the corpus metadata: {out[d]} and {got}")
    for name, doc_type, kind in META_FILES:
        text = (data / name).read_text(encoding="utf-8")
        if kind == "analysis":
            for x in json.loads(text)["docs"]:
                put(x["id"], (doc_type, x["lang"], kind, x["topic"], x["domain"]))
        elif kind == "memo":
            for x in (json.loads(line) for line in text.splitlines() if line.strip()):
                put(x["id"], (doc_type, x["lang"], kind, x["topic"], None))
        else:
            for x in json.loads(text)["regulations"]:
                put(x["id"] + "/text", (doc_type, x["lang"], kind, x["title"], x["domain"]))
    return out


def world_templates(base: dict, meta: dict, unit_of: dict) -> dict[str, tuple]:
    """A world's documents as growth templates: document id -> (type, language, current version, unit, growth.topic_key(kind,
    language, title, domain)). Stops the run if a document has no entry in the corpus metadata."""
    missing = sorted(d for d in base if d not in meta)
    if missing:
        sys.exit(f"strong_filter: {len(missing)} world documents have no entry in the corpus metadata, e.g. {missing[:3]}")
    out = {}
    for d, doc in base.items():
        doc_type, lang, kind, title, domain = meta[d]
        out[d] = (doc_type, lang, doc.timeline.version, unit_of[d], growth.topic_key(kind, lang, title, domain))
    return out


def unit_ids(worlds: dict) -> dict[str, str]:
    """Every world document's unit as a unit id string (unit_id), over every world."""
    return {d: unit_id(w.world.unit_of(doc)) for w in worlds.values() for d, doc in w.base.items()}


def templates_of(worlds: dict, unit_of: dict, meta: dict | None = None) -> dict[str, dict[str, tuple]]:
    """{world: {document id: template}} of every world (world_templates), from the corpus metadata (document_meta when `meta` is
    not given): the input of growth's one allocation, the same for every study that grows these worlds."""
    meta = document_meta() if meta is None else meta
    return {name: world_templates(w.base, meta, unit_of) for name, w in worlds.items()}


def check_siblings(sibs: dict, owner: dict) -> dict:
    """The siblings of one size from growth.siblings_all ({world: [Sibling]}), checked: every sibling's template is a document of its
    world, and no pool document serves two siblings in the table (two worlds given the same generated text and vectors)."""
    by_doc: dict = {}
    for world, xs in sibs.items():
        for x in xs:
            if owner.get(x.template) != world:
                sys.exit(f"strong_filter: sibling {x.id} of {world} takes its template {x.template} from {owner.get(x.template)}")
            if x.pool_doc in by_doc:
                sys.exit(f"strong_filter: pool document {x.pool_doc} serves two siblings, {by_doc[x.pool_doc]} and {x.id}")
            by_doc[x.pool_doc] = x.id
    return sibs


def peak_memory() -> dict:
    """The process's peak resident memory so far, in kB: getrusage's ru_maxrss and /proc/self/status's VmHWM (None where there is
    no /proc)."""
    hwm = None
    try:
        hwm = next(int(line.split()[1]) for line in open("/proc/self/status") if line.startswith("VmHWM:"))
    except (OSError, StopIteration):
        pass
    return {"ru_maxrss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "vm_hwm_kb": hwm}


def grown(worlds: dict, sibs: dict, pool, owner: dict, unit_of: dict) -> tuple[list, np.ndarray, dict, dict, dict]:
    """The table of one size: every world's rows grown by its siblings (growth.grown_rows: the world's own rows first, then each
    sibling's), in WORLDS order, with their vectors; each document's world and template (a world document is its own template), and
    each document's unit (growth.unit_of_sibling: a sibling's is its template's). Stops the run if a sibling id is a document of
    another world or a sibling of another world, or if the grown rows do not begin with the world's own."""
    rows, vecs, world_of_doc, template, units = [], [], dict(owner), {d: d for d in owner}, dict(unit_of)
    for name, w in worlds.items():
        own = [(d, v) for d, v, _ in w.rows]
        s = sibs.get(name) or []
        r, v = growth.grown_rows(own, w.vectors, s, pool) if s else (own, np.asarray(w.vectors, dtype=np.float32))
        if list(r[:len(own)]) != own or len(r) != len(v):
            sys.exit(f"strong_filter: {name}: the grown rows do not begin with the world's own rows, or are not one per vector")
        for x in s:
            if x.id in world_of_doc:
                sys.exit(f"strong_filter: sibling {x.id} of {name} is already a document of {world_of_doc[x.id]}")
            world_of_doc[x.id], template[x.id] = name, x.template
        if s:
            units.update({d: unit_id(u) for d, u in growth.unit_of_sibling(s, unit_of).items()})
        rows += list(r)
        vecs.append(np.asarray(v, dtype=np.float32))
    return rows, np.concatenate(vecs), world_of_doc, template, units


def keyword_corpus(worlds: dict, sibs: dict, pool, rows: list) -> tuple[Corpus, list]:
    """The keyword corpus of one size, one passage per table row and in its order: each world's passages, then its siblings' (each
    version 1 .. versions, each version's passages in the pool's order, growth.Pool.rows_of, under the sibling id, with the pool's
    breadcrumb and content, growth.Pool.texts). Returns the corpus and its passages (row -> passage). Corpus.search scores only the
    passages a readable set allows, with their statistics alone, so one corpus serves every pair. Stops the run if the passages do
    not follow the table's rows."""
    out = []
    for name, w in worlds.items():
        out += [replace(p, row=len(out) + n) for n, p in enumerate(passages_of(w))]
        place, pool_rows = [], []
        for x in sibs.get(name) or []:
            for v in range(1, x.versions + 1):
                for seq, r in enumerate(pool.rows_of(x.pool_doc, v)):
                    place.append((x.id, v, seq))
                    pool_rows.append(r)
        texts = pool.texts(pool_rows) if pool_rows else []
        if len(texts) != len(pool_rows):
            sys.exit(f"strong_filter: the pool gave {len(texts)} texts for {len(pool_rows)} passages")
        for (d, v, seq), (crumb, content) in zip(place, texts):
            out.append(Passage(d, v, seq, (0, 0), crumb, content, len(out)))
    if [(p.doc, p.version) for p in out] != list(rows):
        sys.exit("strong_filter: the keyword corpus does not follow the rows of the table")
    return Corpus(out), out


def ef_problem(res: dict) -> str | None:
    """Why a run's rows do not belong to the ef they are filed under, or None: in every size and build, the by_ef keys are the run's
    ef_search list, each entry's ef_search is its key, and every pair's ef_issued (the ef the session reported) is that key, one per pair."""
    want = sorted(str(e) for e in res.get("ef_search", []))
    for r in res.get("sizes", []):
        for b in r.get("builds", []):
            where = f"size {r.get('size')}, build {b.get('build')}"
            if sorted(b.get("by_ef", {})) != want:
                return f"{where}: ef rows {sorted(b.get('by_ef', {}))}, not the run's {want}"
            for key, be in b["by_ef"].items():
                if be.get("ef_search") != int(key):
                    return f"{where}: the ef {key} row holds ef_search {be.get('ef_search')}"
                issued = be.get("ef_issued") or []
                if len(issued) != res.get("pairs") or any(v != int(key) for v in issued):
                    return f"{where}: the ef {key} row holds {len(issued)} issued ef values for {res.get('pairs')} pairs, or another ef"
    return None


# ── One study: the worlds, the pairs, the pool (prepare); one size: its table and readable sets (size_data) ──

class Study:
    """What every size of a run shares: the worlds, the pairs this process measures, the pool and the run's header (`out`)."""


def prepare(first_pairs: int | None, names, sizes: list, builds: int, sliced: bool, need_pool: bool = False) -> Study:
    """The worlds, every pair (and its digest, before a part is taken), the part of the pairs this process measures
    (SCALING_PAIR_SLICE, only where `sliced`), what each asker reads in each world, the worlds' units, and for sizes above x1 (or
    `need_pool`) the pool, the templates, the allocation digest and the pool's units, checked against the worlds'."""
    if first_pairs is not None and os.environ.get("SCALING_PAIR_SLICE"):
        sys.exit("strong_filter: --pairs (a pilot) is not taken together with a part of the pairs (SCALING_PAIR_SLICE)")
    if not sliced and os.environ.get("SCALING_PAIR_SLICE"):
        sys.exit("strong_filter: a part of the pairs (SCALING_PAIR_SLICE) is measured only on a restored build (--measure): a part never "
                 "builds its own index")
    st = Study()
    st.worlds = worlds = {n: world_of(n) for n in names}
    _, _, st.owner = union(worlds)
    st.person_of = person_ids(worlds)
    pairs, qv, own, groups, pair_world, texts, gold = [], [], [], [], [], [], []
    st.unit_of = unit_ids(worlds)
    per_world = {}
    for name, w in worlds.items():
        if first_pairs is not None:
            w.pairs = w.pairs[:first_pairs]
        seen = w.visible_base()
        for (q, u), v in zip(w.pairs, seen):
            bad = foreign(v, w.base)
            if bad:
                sys.exit(f"strong_filter: {name}: the readable set of ({q['id']}, {u}) holds documents of another world, e.g. {bad[:3]}")
            pairs.append((q["id"], st.person_of.setdefault((name, u), u)))
            qv.append(w.question_vector(q))
            own.append(v)
            texts.append(q["text"])
            gold.append(q.get("doc"))
            groups.append(q["id"])
            pair_world.append(name)
        per_world[name] = {"documents": len(w.base), "passages": len(w.rows), "pairs": len(w.pairs), "pairs_total": w.pairs_total,
                           "sample": w.sample}
    st.total = total = len(pairs)
    pairs_digest = digests.pairs_digest(pair_world, pairs)
    st.part = part = pair_slice(total) if sliced else None
    st.lo, hi = part or (0, total)
    st.pairs, st.qv, st.own, st.groups, st.pair_world, st.texts, st.gold = (x[st.lo:hi] for x in (pairs, qv, own, groups, pair_world, texts, gold))
    st.all_pairs = pairs
    people = sorted({u for _, u in st.pairs})
    raw = {p: u for (_, u), p in st.person_of.items()}
    st.seen = {name: {p: visible_of(w, raw[p]) if st.person_of.get((name, raw[p])) == p else {} for p in people} for name, w in worlds.items()}
    users = {name: {p for (n, _), p in st.person_of.items() if n == name} for name in worlds}
    for name in worlds:
        per_world[name]["people_also_in_another_world"] = len({p for p in users[name] if any(p in users[o] for o in worlds if o != name)})
    st.pool, st.templates, digest, pool_units = None, {}, None, None
    world_units = sorted(set(st.unit_of.values()))
    if max(sizes) > 1 or need_pool:  # a run of x1 alone opens no pool
        st.pool = growth.Pool()
        k_max = getattr(st.pool, "k_max", None)
        if k_max is None or max(max(sizes), 2 if need_pool else 1) > k_max:
            sys.exit(f"strong_filter: sizes up to x{max(sizes)} asked for, the pool serves up to x{k_max} (MANIFEST.json)")
        pool_units = sorted(I.pool_unit_ids(st.pool), key=repr)
        I.check_units(set(pool_units), set(world_units))
        st.templates = templates_of(worlds, st.unit_of)  # {world: {document id: template}}
        digest = growth.allocation_digest(st.templates, st.pool)  # the allocation and the pool's MANIFEST
    qualified = {p for (_, u), p in st.person_of.items() if p != u}  # people whose id two worlds hold with different records
    st.x1_passages = sum(len(w.rows) for w in worlds.values())
    st.out = {"study": "strong_filter", "title": TITLE, "worlds": per_world, "pairs": len(st.pairs), "pairs_total": total,
              "pair_offset": st.lo, "part": None if part is None else [st.lo, hi], "pilot_first_pairs": first_pairs,
              "pair_ids": [list(p) for p in st.pairs], "pair_world": st.pair_world, "arms": ["exact", *ARMS, "hybrid"], "limit": I.LIMIT,
              "hnsw_settings": list(I.HNSW_SETTINGS), "exact_settings": list(I.EXACT_SETTINGS), "ef_search": list(I.EF_SEARCH),
              "builds_requested": builds,
              "build_settings": {"maintenance_work_mem": I.BUILD_MEMORY, "max_parallel_maintenance_workers": I.BUILD_WORKERS,
                                 "unit_maintenance_work_mem": I.UNIT_BUILD_MEMORY, "unit_max_parallel_maintenance_workers": I.UNIT_BUILD_WORKERS,
                                 "unit_builds": "at the same time, one connection each"},
              "hybrid": {"depth": HYBRID_DEPTH, "rrf_k": RRF_K, "fusion": "retrieve.fuse",
                         "keyword": "Corpus.search over the readable passages of the size (BM25, breadcrumb and content), the exact list",
                         "semantic_index": "the shared HNSW index, the same filter and settings as shared_hnsw",
                         "reference": "exact semantic search to the same depth, fused with the same keyword list"},
              "readable_set": "the union over every world of what the asker reads there (a sibling: what they read of its template); an id two worlds hold with different records is one person per world (id@world)",
              "sizes_requested": list(sizes), "pool_k_max": getattr(st.pool, "k_max", None), "allocation_digest": digest,
              "pairs_digest": pairs_digest, "vectors_digest_by_size": {}, "world_units": world_units, "pool_units": pool_units,
              "people_qualified": sorted(qualified), "askers_qualified": sorted({p for _, p in pairs if p in qualified}),
              "complete": False, "sizes": []}
    return st


def size_data(st: Study, k: int, guard: bool = True) -> dict:
    """Size x k: its siblings, rows, vectors, each document's world, template and unit, each table's rows, the size's counts, the
    vectors digest and (with `guard`) the twin guard, which stops the run on a generated vector identical to a world vector."""
    try:
        sibs = check_siblings(growth.siblings_all(st.templates, st.pool, k), st.owner) if k > 1 else {}
    except (growth.PoolError, ValueError) as e:  # a size the pool cannot serve
        sys.exit(f"strong_filter at size x{k}: no siblings: {type(e).__name__}: {e}")
    rows, vectors, world_of_doc, template, unit_all = grown(st.worlds, sibs, st.pool, st.owner, st.unit_of)
    gen = np.fromiter((I.is_generated(d) for d, _ in rows), dtype=bool, count=len(rows))
    twin = None
    if guard:
        twin = {**growth.twin_guard(vectors[~gen], vectors[gen]), "generated_vectors": int(gen.sum())} if gen.any() else \
            {"identical": 0, "near_share": None, "near": None, "generated_vectors": 0}
        if twin["identical"] != 0:
            sys.exit(f"strong_filter at size x{k}: the twin guard found {twin['identical']} generated vectors identical to a world "
                     f"vector ({twin}): the run stops")
    units = sorted(set(unit_all.values()))
    unit_no = {u: n for n, u in enumerate(units)}
    tables = {SHARED: []}
    tables.update({UNIT.format(unit_no[u]): [] for u in units})
    for n, ((d, v), x) in enumerate(zip(rows, vectors)):
        tables[SHARED].append((n, d, v, x))
        tables[UNIT.format(unit_no[unit_all[d]])].append((n, d, v, x))
    versions = sum(t[2] for ts in st.templates.values() for t in ts.values()) if st.templates else \
        sum(doc.timeline.version for w in st.worlds.values() for doc in w.base.values())
    versions += sum(x.versions for xs in sibs.values() for x in xs)
    counts = {"size": k, "passages": len(rows), "units": units, "documents": len(world_of_doc),
              "generated_documents": len(world_of_doc) - len(st.owner), "versions": versions,
              "generated_passages": int(gen.sum()), "passages_over_x1": round(len(rows) / st.x1_passages, 4),
              "unit_mismatch": {name: growth.unit_mismatch(sibs[name], st.templates[name], st.pool) for name in sibs},
              "vectors_digest": digests.vectors_digest(rows, vectors)}
    return {"k": k, "sibs": sibs, "rows": rows, "vectors": vectors, "world_of_doc": world_of_doc, "template": template,
            "unit_all": unit_all, "unit_no": unit_no, "tables": tables, "twin_guard": twin, "counts": counts}


def readable_sets(st: Study, sd: dict) -> list[dict]:
    """Each pair's readable set at the size, checked against every world (check_union)."""
    vis = []
    for (_, u), o in zip(st.pairs, st.own):
        v = union_readable([growth.readable_at(st.seen[name][u], sd["sibs"][name]) if sd["sibs"].get(name) else st.seen[name][u]
                            for name in st.worlds])
        check_union(v, o, u, st.seen, sd["world_of_doc"], sd["template"])
        vis.append(v)
    return vis


def table_digests(tables: dict) -> dict:
    """Each table's (rows, sha256) of the rows loaded into it, as hnsw.ROW_DIGEST_SQL computes it in PostgreSQL."""
    return {tb: dict(zip(("rows", "sha256"), I.rows_digest(rs))) for tb, rs in tables.items()}


def check_tables(conn, want: dict, where: str) -> None:
    """Stops the run unless every table in PostgreSQL holds exactly the rows `want` gives it (row count and sha256)."""
    for tb, w in want.items():
        n, d = I.table_digest(conn, tb)
        if (n, d) != (w["rows"], w["sha256"]):
            sys.exit(f"{where}: table {tb} holds {n} rows with sha256 {d}, not the {w['rows']} rows with sha256 {w['sha256']} expected")


def load(conn, sd: dict) -> float:
    """Every table of the size created and loaded, then settled; returns the seconds."""
    t = time.time()
    for tb, rs in sd["tables"].items():
        I._table(conn, tb)
        I._load(conn, tb, rs)
    settle(conn, list(sd["tables"]))
    return round(time.time() - t, 1)


def build(conn, tables: list[str], b: int) -> dict:
    """Build b of every table's HNSW index (the shared one, then every unit's at the same time), settled; its record: a new build
    id, the build times, each index's size, page digest (hnsw.index_digest), metapage and entry element (hnsw.entry_element)."""
    shared_s = I._build(conn, tables[0])
    units_s, each_s = I._build_units(tables[1:])
    settle(conn, tables)
    return {"build": b, "build_id": uuid.uuid4().hex, "build_s": {"shared_hnsw": round(shared_s, 1), "unit_hnsw_wall_s": round(units_s, 1)},
            "unit_build_s": {tb: round(x, 1) for tb, x in each_s.items()}, "fingerprint": I.fingerprint(conn, tables),
            "index": {tb: {**I.index_digest(conn, tb), **I.entry_element(conn, tb)} for tb in tables}}


def exact_pass(conn, k: int, st: Study, vis: list, keyword: list, passage: list) -> dict:
    """The exact lists of every pair: the filtered top 10, the filtered list to HYBRID_DEPTH fused with the keyword list (the exact
    hybrid) and the unfiltered top 10, each timed; every plan read first, none may walk an HNSW index. Stops the run on a list holding
    a passage the pair may not read."""
    I._session(conn, I.EXACT_SETTINGS)
    exact, exact_s, exact_all, exact_all_s, exact_deep, exact_hyb, exact_hyb_s = [], [], [], [], [], [], []
    for p, (x, r) in enumerate(zip(st.qv, vis)):
        where = f"strong_filter at size x{k}: pair {p}"
        for tb_used in (I._plan(conn, SHARED, x, r, False, HYBRID_DEPTH), I._plan(conn, SHARED, x, r, False), I._plan_all(conn, SHARED, x)):
            I.check_exact(where, tb_used)
        (deep, hyb), s = timed(lambda: (lambda near: (near, fused(keyword[p], near, passage)))(I._nearest(conn, SHARED, x, r, False, HYBRID_DEPTH)))
        exact_deep.append(deep)
        exact_hyb.append(hyb)
        exact_hyb_s.append(s)
        got, s = timed(lambda: I._nearest(conn, SHARED, x, r))
        exact.append(got)
        exact_s.append(s)
        got, s = timed(lambda: I._nearest_all(conn, SHARED, x))
        exact_all.append(got)
        exact_all_s.append(s)
    conn.execute("RESET ALL")
    bad = [p for p, (e, d, h, v) in enumerate(zip(exact, exact_deep, exact_hyb, vis)) if leaks(e, v) or hybrid_leaks(keyword[p], d, h, v)]
    if bad:
        sys.exit(f"strong_filter at size x{k}: the exact arm returned passages the asker may not read for pairs {bad[:5]}")
    return {"exact": exact, "exact_s": exact_s, "exact_all": exact_all, "exact_all_s": exact_all_s, "exact_deep": exact_deep,
            "exact_hyb": exact_hyb, "exact_hyb_s": exact_hyb_s}


ISLAND_R_MIN = 0.1  # the island rule (fixed in advance): the exact top 10 must hold generated passages at least this fraction as readily as real non-gold ones, like for like


def island_sums(exact: list, vis: list, rows: list, golds: list) -> dict:
    """Over the pairs, the sums of each pair's generated share and real non-gold share (a real passage of a document other than the question's own) of its exact top 10 and of the
    passages it may read: the parts of r(10) = (generated share of the top 10 / generated share of the readable passages) / (real non-gold share of the top 10 / real non-gold share
    of the readable passages). A sibling is a generated document (MARK in its id); sums, so that the parts of a split run add up."""
    count: dict = {}
    for d, v in rows:
        count[(d, v)] = count.get((d, v), 0) + 1
    out = {"pairs": len(exact), "gen_top10": 0.0, "nongold_top10": 0.0, "gen_scope": 0.0, "nongold_scope": 0.0}
    for e, r, gold in zip(exact, vis, golds):
        gen = non = total = 0
        for d, v in r.items():
            n = count.get((d, v), 0)
            total += n
            if MARK in d:
                gen += n
            elif d != gold:
                non += n
        out["gen_scope"] += gen / total if total else 0.0
        out["nongold_scope"] += non / total if total else 0.0
        out["gen_top10"] += I.generated_share(e)
        out["nongold_top10"] += sum(1 for x in e if MARK not in x[2] and x[2] != gold) / len(e) if e else 0.0
    return out


def island_summary(sums: dict) -> dict:
    """The means of island_sums and r(10) (None where a denominator is 0: nothing generated to see, as at x1)."""
    n = max(sums["pairs"], 1)
    m = {k: sums[k] / n for k in ("gen_top10", "nongold_top10", "gen_scope", "nongold_scope")}
    r = (m["gen_top10"] / m["gen_scope"]) / (m["nongold_top10"] / m["nongold_scope"]) if m["gen_scope"] > 0 and m["nongold_scope"] > 0 and m["nongold_top10"] > 0 else None
    return {"pairs": sums["pairs"], "sums": sums, **{k: round(x, 6) for k, x in m.items()}, "r10": None if r is None else round(r, 6)}


def join_island(parts: list) -> dict:
    """The island summary of the parts of one size taken together (their sums added)."""
    return island_summary({k: sum(x["sums"][k] for x in parts) for k in parts[0]["sums"]})


def check_island(summary: dict, where: str) -> None:
    """Stops the run (an island: a strange result, a cause hunt, no wording) when r(10) is below ISLAND_R_MIN."""
    if summary["r10"] is not None and summary["r10"] < ISLAND_R_MIN:
        sys.exit(f"strong_filter: {where}: island: r(10) = {summary['r10']} is below {ISLAND_R_MIN}: the generated documents do not enter the exact top 10 of the real questions "
                 f"(generated share of the top 10 {summary['gen_top10']}, of the readable passages {summary['gen_scope']}); a strange result: hunt the cause, no wording")


def check_island_growth(sizes: list) -> None:
    """Across sizes: the generated share of the exact top 10 at the largest size must be above the one at the smallest; otherwise stop."""
    have = [r for r in sizes if r.get("island")]
    if len(have) >= 2 and not have[-1]["island"]["gen_top10"] > have[0]["island"]["gen_top10"]:
        sys.exit(f"strong_filter: island: the generated share of the exact top 10 at x{have[-1]['size']} ({have[-1]['island']['gen_top10']}) is not above the one at x{have[0]['size']} "
                 f"({have[0]['island']['gen_top10']}); a strange result: hunt the cause, no wording")


def exact_rows(st: Study, ex: dict, rows: list, vis: list, keyword: list) -> dict:
    """The size row's exact entries."""
    available = [sum(1 for d, v in rows if r.get(d) == v) for r in vis]
    island = island_summary(island_sums(ex["exact"], vis, rows, st.gold))
    return {"island": island, "exact": {**arm_summary(ex["exact"], ex["exact"], ex["exact_s"], st.groups), "results": [recorded(e) for e in ex["exact"]]},
            "available": available,
            "exact_hybrid": {"ms": summary(ex["exact_hyb_s"], st.groups), **short_counts(ex["exact_deep"], available),
                             "keyword_lengths": [len(kw) for kw in keyword], "results": [list(map(list, h)) for h in ex["exact_hyb"]]},
            "exact_unfiltered": {**arm_summary(ex["exact_all"], ex["exact_all"], ex["exact_all_s"], st.groups, leaks_checked=False),
                                 "results": [recorded(e) for e in ex["exact_all"]]}}


def hnsw_pass(conn, k: int, st: Study, sd: dict, vis: list, keyword: list, passage: list, ex: dict, shares: list,
              available: list, built: dict) -> dict:
    """Every pair at every ef on the indexes of `built`: both HNSW arms, the hybrid and the control, each plan and list checked; the
    build's by_ef entries added to `built`."""
    unit_no, unit_all = sd["unit_no"], sd["unit_all"]
    read_units = [[UNIT.format(unit_no[x]) for x in sorted({unit_all[d] for d in v})] for v in vis]  # the units holding what the asker reads
    per = {ef: {"got": {a: [] for a in ARMS}, "secs": {a: [] for a in ARMS}, "plans": {a: [] for a in ARMS},
                "ctrl": [], "ctrl_s": [], "ctrl_plans": [], "issued": [],
                "hyb": [], "hyb_s": [], "hyb_deep": [], "hyb_plans": [], "iterative_scan": [], "unordered": 0} for ef in I.EF_SEARCH}
    offset = st.lo
    for p, (x, r) in enumerate(zip(st.qv, vis)):
        for ef in rotated(I.EF_SEARCH, offset + p):  # by the pair's place among every pair, so joined parts turn as one run
            e = per[ef]
            e["issued"].append(I.hnsw_session(conn, ef))
            for arm in rotated(ARMS, offset + p):
                tbs = [SHARED] if arm == "shared_hnsw" else read_units[p]
                used = [I._plan(conn, tb, x, r, True) for tb in tbs]
                I.check_hnsw(f"strong_filter at size x{k}: pair {p}: ef {ef}: {arm}", tbs, used)
                e["plans"][arm].append(sorted(set().union(*used)))
                if arm == "shared_hnsw":
                    res, s = timed(lambda: I._nearest(conn, SHARED, x, r, True))
                else:
                    res, s = timed(lambda: I.merge([I._nearest(conn, tb, x, r, True) for tb in tbs]))
                leak = leaks(res, vis[p])
                if leak:
                    sys.exit(f"strong_filter at size x{k}: pair {p}: ef {ef}: {arm} returned {len(leak)} passages the asker may not "
                             f"read, e.g. {leak[0][1:]}")
                e["got"][arm].append(res)
                e["secs"][arm].append(s)
            # the hybrid arm: the shared index's semantic list to HYBRID_DEPTH under the same filter, fused with the keyword list
            used = I._plan(conn, SHARED, x, r, True, HYBRID_DEPTH)
            I.check_hnsw(f"strong_filter at size x{k}: pair {p}: ef {ef}: hybrid", [SHARED], [used])
            e["hyb_plans"].append(sorted(used))
            e["iterative_scan"].append(conn.execute("SHOW hnsw.iterative_scan").fetchone()[0])
            (deep, hyb), s = timed(lambda: (lambda near: (near, fused(keyword[p], near, passage)))(I._nearest(conn, SHARED, x, r, True, HYBRID_DEPTH)))
            leak = hybrid_leaks(keyword[p], deep, hyb, vis[p])
            if leak:
                sys.exit(f"strong_filter at size x{k}: pair {p}: ef {ef}: hybrid returned {len(leak)} passages the asker may not read, "
                         f"e.g. {leak[0]}")
            e["unordered"] += not in_order(deep)  # before fused() re-sorts it
            e["hyb"].append(hyb)
            e["hyb_s"].append(s)
            e["hyb_deep"].append(deep)
            used = I._plan_all(conn, SHARED, x)
            I.check_hnsw(f"strong_filter at size x{k}: pair {p}: ef {ef}: control (shared_hnsw, no filter)", [SHARED], [used])
            e["ctrl_plans"].append(sorted(used))
            res, s = timed(lambda: I._nearest_all(conn, SHARED, x))
            e["ctrl"].append(res)
            e["ctrl_s"].append(s)
    conn.execute("RESET ALL")
    built["by_ef"] = {}
    groups = st.groups
    for ef in I.EF_SEARCH:
        e = per[ef]
        arms = {}
        for a in ARMS:
            y = {**arm_summary(e["got"][a], ex["exact"], e["secs"][a], groups), "indexes_used": e["plans"][a],
                 "hnsw_used_share": 1.0, "results": [recorded(g) for g in e["got"][a]]}
            y["by_share"] = I.by_share(y["recall"], shares, groups)
            arms[a] = y
        ctrl = {**arm_summary(e["ctrl"], ex["exact_all"], e["ctrl_s"], groups, leaks_checked=False),
                "indexes_used": e["ctrl_plans"], "hnsw_used_share": 1.0, "results": [recorded(g) for g in e["ctrl"]]}
        ctrl["by_share"] = I.by_share(ctrl["recall"], shares, groups)
        hybrid = hybrid_summary([key_recall(h, w_) for h, w_ in zip(e["hyb"], ex["exact_hyb"])], e["hyb_s"], groups,
                                [len(d) for d in e["hyb_deep"]], available)
        hybrid.update(iterative_scan=e["iterative_scan"], indexes_used=e["hyb_plans"], hnsw_lists=len(e["hyb_deep"]),
                      hnsw_out_of_order=e["unordered"], results=[list(map(list, h)) for h in e["hyb"]])
        built["by_ef"][str(ef)] = {"ef_search": ef, "ef_issued": e["issued"], "arms": arms, "control_unfiltered": ctrl, "hybrid": hybrid}
    built["hnsw_order"] = {"hnsw_lists": sum(x["hybrid"]["hnsw_lists"] for x in built["by_ef"].values()),
                           "hnsw_out_of_order": sum(x["hybrid"]["hnsw_out_of_order"] for x in built["by_ef"].values())}
    return built


def compare_with_build_1(row: dict, built: dict) -> None:
    """Per pair, arm and ef: whether `built` returned build 1's results (another graph can return others)."""
    if not row["builds"]:
        return
    first = row["builds"][0]
    for key, be in built["by_ef"].items():
        for a in ARMS:
            be["arms"][a]["same_results_as_build_1"] = same_results(be["arms"][a]["results"], first["by_ef"][key]["arms"][a]["results"])
        be["control_unfiltered"]["same_results_as_build_1"] = same_results(be["control_unfiltered"]["results"],
                                                                             first["by_ef"][key]["control_unfiltered"]["results"])


def by_world(row: dict, pair_world: list) -> None:
    """The time and recall of every arm, per world of the pairs: in the size row (exact, exact_hybrid, exact_unfiltered) and in
    each build and ef (by_world: {world: {arm: {pairs, ms_median, recall_at_10_mean}}}), from the per-pair lists."""
    names = list(dict.fromkeys(pair_world))
    idx = {n: [i for i, w in enumerate(pair_world) if w == n] for n in names}

    def cell(node, i, with_recall=True):
        out = {"pairs": len(i), "ms_median": round(statistics.median(node["ms"]["values_ms"][j] for j in i), 1)}
        if with_recall:
            out["recall_at_10_mean"] = round(statistics.mean(node["recall"][j] for j in i), 4)
        return out
    row["exact_by_world"] = {n: {"exact": cell(row["exact"], i, False), "exact_hybrid": cell(row["exact_hybrid"], i, False),
                                 "exact_unfiltered": cell(row["exact_unfiltered"], i, False)} for n, i in idx.items()}
    for b in row["builds"]:
        for be in b["by_ef"].values():
            nodes = {**be["arms"], "hybrid": be["hybrid"], "control_unfiltered": be["control_unfiltered"]}
            be["by_world"] = {n: {a: cell(x, i) for a, x in nodes.items()} for n, i in idx.items()}


def size_row(sd: dict, vis: list, rows: list, own: list, twin, load_s) -> dict:
    return {**sd["counts"], "twin_guard": twin, "readable_versions": [len(v) for v in vis],
            "readable_share": [round(readable_share(v, rows), 6) for v in vis],
            "own_world_readable_share": [round(readable_share(v, rows), 6) for v in own], "load_s": load_s, "builds": []}


def run(builds: int = BUILDS, out_path: str | None = None, first_pairs: int | None = None, names=WORLDS, sizes=SIZES,
        substitution: bool = False) -> dict:
    """Every size on this machine: `sizes` the corpus sizes (x1 the worlds as they are; x k each world with siblings 1 .. k-1 of every
    document, from the pool), `builds` index builds per size, each measured. `first_pairs` (a pilot only): the first N pairs of each
    world, recorded. With `substitution`, the substitution control on each build at x1. No part of the pairs is taken here
    (SCALING_PAIR_SLICE is refused): parts measure a restored build (measure())."""
    if builds < 1:
        raise ValueError("at least one build")
    sizes = [int(k) for k in sizes]
    if not sizes or sizes != sorted(set(sizes)) or sizes[0] < 1:
        raise ValueError(f"sizes must be distinct whole sizes from 1 up, in order: {sizes}")
    if substitution and 1 not in sizes:
        raise ValueError("the substitution control is measured at x1: sizes must hold 1")
    st = prepare(first_pairs, names, sizes, builds, sliced=False, need_pool=substitution)
    conn = connect(prepare=False)
    out = st.out
    out.update(mode="one machine", machine=machine(conn))
    if substitution:
        out["substitution"] = {"builds": []}
    for k in sizes:
        sd = size_data(st, k)
        rows = sd["rows"]
        out["vectors_digest_by_size"][str(k)] = sd["counts"]["vectors_digest"]
        corpus, passage = keyword_corpus(st.worlds, sd["sibs"], st.pool, rows)
        vis = readable_sets(st, sd)
        keyword = [corpus.search(t, v, HYBRID_DEPTH) for t, v in zip(st.texts, vis)]  # the exact keyword list of each pair
        del corpus
        want = table_digests(sd["tables"])
        load_s = load(conn, sd)
        check_tables(conn, want, f"strong_filter at size x{k}")
        row = size_row(sd, vis, rows, st.own, sd["twin_guard"], load_s)
        row["tables"] = want
        ex = exact_pass(conn, k, st, vis, keyword, passage)  # before any HNSW index exists
        row.update(exact_rows(st, ex, rows, vis, keyword))
        check_island(row["island"], f"size x{k}")
        tables = list(sd["tables"])
        for b in range(1, builds + 1):
            built = build(conn, tables, b)
            hnsw_pass(conn, k, st, sd, vis, keyword, passage, ex, row["readable_share"], row["available"], built)
            compare_with_build_1(row, built)
            row["builds"].append(built)
            if substitution and k == 1:
                out["substitution"]["builds"].append(substitute(conn, st, sd, vis, built, b))
            by_world(row, st.pair_world)
            if out_path:
                write(out_path, {**out, "sizes": out["sizes"] + [row]})
            print(json.dumps({"size": k, "build": b, **{f"{a} ef {ef}": (built["by_ef"][str(ef)]["arms"][a]["ms"]["median"],
                                                                          built["by_ef"][str(ef)]["arms"][a]["recall_at_10_mean"])
                                                         for ef in I.EF_SEARCH for a in ARMS}}), flush=True)
        for tb in tables:
            conn.execute(f"DROP TABLE IF EXISTS {tb}")
        if k == sizes[0]:
            row["readable"] = vis
        row["memory"] = peak_memory()
        print(json.dumps({"size": k, "passages": len(rows), "peak_memory": row["memory"],
                          "build_s": [b["build_s"] for b in row["builds"]]}), flush=True)
        out["sizes"].append(row)
        if out_path:
            write(out_path, out)
        del rows, passage, keyword, vis, sd
    check_island_growth(out["sizes"])
    out["complete"] = True
    return out


# ── Build once, measure on restored copies ──

def size_build(text: str) -> tuple[int, int]:
    k, b = (int(x) for x in text.split(":"))
    if k < 1 or b < 1:
        sys.exit(f"strong_filter: {text} is not SIZE:BUILD with both from 1")
    return k, b


def build_index(k: int, b: int, out_path: str | None = None, names=WORLDS) -> dict:
    """Size x k's tables and build b of their HNSW indexes, made once for every part that measures them: loaded and checked
    (every table's rows hashed in PostgreSQL against the rows loaded), the twin guard on build 1, the indexes built and described
    (build()), and the build's record written into the database (BUILD_TABLE, one row) and returned. The database is then saved
    as a copy of its data directory (scripts/pg_snapshot.sh save)."""
    st = prepare(None, names, [k], BUILDS, sliced=False, need_pool=True)
    conn = connect(prepare=False)
    sd = size_data(st, k, guard=b == 1)  # the vectors of a size are those of build 1 (the vectors digest): one guard per size
    want = table_digests(sd["tables"])
    load_s = load(conn, sd)
    check_tables(conn, want, f"strong_filter --build-index {k}:{b}")
    built = build(conn, list(sd["tables"]), b)
    record = {"size": k, "build": b, "build_id": built["build_id"], "allocation_digest": st.out["allocation_digest"],
              "pairs_digest": st.out["pairs_digest"], "counts": sd["counts"], "tables": want,
              "twin_guard": sd["twin_guard"] if b == 1 else {"in_build": 1}, "load_s": load_s, "built": built,
              "made_by": machine(conn)["provenance"], "memory": peak_memory()}
    conn.execute(f"DROP TABLE IF EXISTS {BUILD_TABLE}")
    conn.execute(f"CREATE TABLE {BUILD_TABLE} (size int NOT NULL, build int NOT NULL, record jsonb NOT NULL)")
    conn.execute(f"INSERT INTO {BUILD_TABLE} VALUES (%s, %s, %s::jsonb)", (k, b, json.dumps(record)))
    settle(conn, [BUILD_TABLE])
    out = {"study": "strong_filter_build", "record": record, "machine": machine(conn), "complete": True}
    if out_path:
        write(out_path, out)
    print(json.dumps({"size": k, "build": b, "build_id": built["build_id"], "passages": sd["counts"]["passages"],
                      "build_s": built["build_s"], "load_s": load_s}), flush=True)
    return out


def restored(conn, st: Study, sd: dict, k: int, b: int, where: str) -> dict:
    """The build record of the restored database, checked: one record, of size k and build b, of this tree's allocation, pairs and
    vectors, with every table's rows those this tree loads and the tables in PostgreSQL holding exactly them, and every HNSW index
    page for page the one built (hnsw.index_digest). Stops the run otherwise."""
    try:
        recs = conn.execute(f"SELECT size, build, record FROM {BUILD_TABLE}").fetchall()
    except Exception as e:  # no build record: not a restored build
        sys.exit(f"{where}: the database holds no build record ({BUILD_TABLE}): {type(e).__name__}: {str(e).strip()}")
    if len(recs) != 1:
        sys.exit(f"{where}: the database holds {len(recs)} build records, not one")
    size, build_no, rec = recs[0]
    rec = rec if isinstance(rec, dict) else json.loads(rec)
    if (size, build_no) != (k, b) or (rec.get("size"), rec.get("build")) != (k, b):
        sys.exit(f"{where}: the database holds build {size}:{build_no}, not {k}:{b}")
    for key in ("allocation_digest", "pairs_digest"):
        if rec.get(key) != st.out[key]:
            sys.exit(f"{where}: the build's {key} {rec.get(key)} is not this run's {st.out[key]}")
    if rec["counts"].get("vectors_digest") != sd["counts"]["vectors_digest"]:
        sys.exit(f"{where}: the build's vectors digest {rec['counts'].get('vectors_digest')} is not this run's {sd['counts']['vectors_digest']}")
    want = table_digests(sd["tables"])
    if want != rec["tables"]:
        sys.exit(f"{where}: the rows this run loads are not the build's ({sorted(want)} against {sorted(rec['tables'])})")
    check_tables(conn, want, where)
    for tb, x in rec["built"]["index"].items():
        got = I.index_digest(conn, tb)
        if got["sha256"] is None or (got["blocks"], got["sha256"]) != (x.get("blocks"), x.get("sha256")):
            sys.exit(f"{where}: the HNSW index of {tb} is not the one built ({got} against blocks {x.get('blocks')}, sha256 {x.get('sha256')})")
    return rec


def measure(k: int, b: int, out_path: str | None = None, names=WORLDS) -> dict:
    """This machine's part of the pairs (SCALING_PAIR_SLICE) on the restored build k:b (restored()): the exact lists, then every
    arm at every ef, on the indexes as they were built. Builds nothing."""
    st = prepare(None, names, [k], BUILDS, sliced=True, need_pool=True)
    conn = connect(prepare=False)
    out = st.out
    out.update(mode="part of a restored build", machine=machine(conn))
    sd = size_data(st, k, guard=False)  # the build's twin guard is in its record
    rows = sd["rows"]
    out["vectors_digest_by_size"][str(k)] = sd["counts"]["vectors_digest"]
    where = f"strong_filter --measure {k}:{b}"
    rec = restored(conn, st, sd, k, b, where)  # before anything touches the tables
    settle(conn, list(sd["tables"]))
    out["build_record"] = rec
    out["snapshot_sha256"] = os.environ.get("SCALING_SNAPSHOT_SHA256")
    corpus, passage = keyword_corpus(st.worlds, sd["sibs"], st.pool, rows)
    vis = readable_sets(st, sd)
    keyword = [corpus.search(t, v, HYBRID_DEPTH) for t, v in zip(st.texts, vis)]
    del corpus
    row = size_row(sd, vis, rows, st.own, rec["twin_guard"], rec["load_s"])
    row["tables"] = rec["tables"]
    ex = exact_pass(conn, k, st, vis, keyword, passage)
    row.update(exact_rows(st, ex, rows, vis, keyword))
    built = json.loads(json.dumps(rec["built"]))
    hnsw_pass(conn, k, st, sd, vis, keyword, passage, ex, row["readable_share"], row["available"], built)
    row["builds"].append(built)
    by_world(row, st.pair_world)
    if k == 1:
        row["readable"] = vis
    row["memory"] = peak_memory()
    out["sizes"].append(row)
    out["complete"] = True
    if out_path:
        write(out_path, out)
    return out


# ── The substitution control ──

def substitute(conn, st: Study, sd: dict, vis: list, x_built: dict, b: int, askers: tuple[int, int] | None = None) -> dict:
    """The substitution control on build b of x1 (arm X: the shared table and index as they stand): for each asker (all, or the part
    `askers` of the sorted askers of every pair), arm Y's table (evalkit.scaling.substitution) loaded and its HNSW index built; stops unless the
    asker reads the same passages in X and Y and each pair's exact top 10 is the same in both; then each pair of the asker at every
    ef, both arms, plans and lists checked."""
    check_siblings(growth.siblings_all(st.templates, st.pool, 2), st.owner)
    first = SB.first_siblings(st.templates, st.pool)
    templates = {d: t for ts in st.templates.values() for d, t in ts.items()}
    versions = {d: t[2] for d, t in templates.items()}
    people = sorted({u for _, u in st.pairs})
    lo, hi = askers or (0, len(people))
    out = {"build": b, "x_build_id": x_built["build_id"], "askers_total": len(people), "askers_part": [lo, hi], "askers": []}
    for u in people[lo:hi]:
        idx = [p for p, (_, a) in enumerate(st.pairs) if a == u]
        readable = vis[idx[0]]
        if any(vis[p] != readable for p in idx):
            sys.exit(f"strong_filter: substitution: the pairs of {u} have different readable sets")
        try:
            rows_y, vecs_y, used = SB.substituted(sd["rows"], sd["vectors"], readable, first, st.pool)
            n_read = SB.check(sd["rows"], sd["vectors"], rows_y, vecs_y, readable, used, versions)
        except SB.SubstitutionError as e:
            sys.exit(f"strong_filter: substitution: {u}: {e}")
        read_y = growth.readable_at(readable, used)
        I._table(conn, SUBST)
        I._load(conn, SUBST, [(n, d, v, x) for n, ((d, v), x) in enumerate(zip(rows_y, vecs_y))])
        settle(conn, [SUBST])
        y_s = I._build(conn, SUBST)
        settle(conn, [SUBST])
        y_index = {**I.index_digest(conn, SUBST), **I.entry_element(conn, SUBST)}
        I._session(conn, I.EXACT_SETTINGS)
        exact = {}
        for p in idx:
            for arm, tb in zip(SUBST_ARMS, (SHARED, SUBST)):
                I.check_exact(f"strong_filter: substitution: {u}: pair {p}: {arm}", I._plan(conn, tb, st.qv[p], readable, False))
                exact[(p, arm)] = I._nearest(conn, tb, st.qv[p], readable)
            if recorded(exact[(p, "X")]) != recorded(exact[(p, "Y")]):
                sys.exit(f"strong_filter: substitution: {u}: pair {p}: the exact top 10 differs between X and Y")
        conn.execute("RESET ALL")
        per = {str(ef): {a: {"recall": [], "secs": [], "short": []} for a in SUBST_ARMS} for ef in I.EF_SEARCH}
        for p in idx:
            for ef in rotated(I.EF_SEARCH, st.lo + p):
                I.hnsw_session(conn, ef)
                for arm in rotated(SUBST_ARMS, st.lo + p):
                    tb = SHARED if arm == "X" else SUBST
                    I.check_hnsw(f"strong_filter: substitution: {u}: pair {p}: ef {ef}: {arm}", [tb], [I._plan(conn, tb, st.qv[p], readable, True)])
                    res, s = timed(lambda: I._nearest(conn, tb, st.qv[p], readable, True))
                    if leaks(res, readable if arm == "X" else read_y):
                        sys.exit(f"strong_filter: substitution: {u}: pair {p}: ef {ef}: {arm} returned a passage the asker may not read")
                    e = per[str(ef)][arm]
                    e["recall"].append(I.recall(res, exact[(p, arm)]))
                    e["secs"].append(s)
                    e["short"].append(len(res) < I.LIMIT)
        conn.execute("RESET ALL")
        conn.execute(f"DROP TABLE IF EXISTS {SUBST}")
        out["askers"].append({"asker": u, "pairs": idx, "pair_ids": [list(st.pairs[p]) for p in idx],
                              "groups": [st.groups[p] for p in idx], "replaced_documents": len(used),
                              "unit_mismatch": growth.unit_mismatch(used, templates, st.pool),
                              "passages": {"X": len(sd["rows"]), "Y": len(rows_y)}, "readable_passages": n_read,
                              "y_build_s": round(y_s, 1), "y_index": y_index,
                              "by_ef": {ef: {a: {"recall": x["recall"], "ms": [round(s * 1000, 3) for s in x["secs"]], "short": sum(x["short"])}
                                             for a, x in d.items()} for ef, d in per.items()}})
    out["by_ef"] = substitution_summary(out["askers"])
    return out


def substitution_summary(askers: list) -> dict:
    """Per ef, over every pair of the askers: the mean recall@10 in X and in Y, the mean difference (Y minus X) with its 95%
    interval (questions resampled), the pairs whose recall differs, and the lists shorter than LIMIT."""
    out = {}
    groups = [g for a in askers for g in a["groups"]]
    for ef in (askers[0]["by_ef"] if askers else {}):
        rx = [r for a in askers for r in a["by_ef"][ef]["X"]["recall"]]
        ry = [r for a in askers for r in a["by_ef"][ef]["Y"]["recall"]]
        diff = [y - x for x, y in zip(rx, ry)]
        out[ef] = {"pairs": len(diff), "recall_X_mean": round(statistics.mean(rx), 4), "recall_Y_mean": round(statistics.mean(ry), 4),
                   "difference_mean": round(statistics.mean(diff), 4), "difference_ci95": I.mean_ci(diff, groups),
                   "pairs_differing": sum(d != 0 for d in diff),
                   "short_X": sum(a["by_ef"][ef]["X"]["short"] for a in askers), "short_Y": sum(a["by_ef"][ef]["Y"]["short"] for a in askers)}
    return out


def substitution_part(b: int, askers: str | None = None, out_path: str | None = None, names=WORLDS) -> dict:
    """The substitution control on the restored build 1:b (restored()), for the part `askers` (start:stop) of the sorted askers of
    every pair. Builds only arm Y's index of each asker."""
    st = prepare(None, names, [1], BUILDS, sliced=False, need_pool=True)
    conn = connect(prepare=False)
    sd = size_data(st, 1, guard=False)
    where = f"strong_filter --substitution-part {b}"
    rec = restored(conn, st, sd, 1, b, where)
    settle(conn, list(sd["tables"]))
    vis = readable_sets(st, sd)
    part = slice_of(askers, len({u for _, u in st.pairs}), "--askers")
    sub = substitute(conn, st, sd, vis, rec["built"], b, part)
    out = {"study": "strong_filter_substitution", "pairs_total": st.total, "pairs_digest": st.out["pairs_digest"],
           "allocation_digest": st.out["allocation_digest"], "build_record": rec, "snapshot_sha256": os.environ.get("SCALING_SNAPSHOT_SHA256"),
           "ef_search": list(I.EF_SEARCH), "substitution": sub, "machine": machine(conn), "complete": True}
    if out_path:
        write(out_path, out)
    return out


def hybrid_summary(rec: list, secs_or_ms: list, groups: list, lengths: list, available: list, in_ms: bool = False) -> dict:
    """The hybrid arm at one build and ef: time, recall@10 against the exact hybrid per pair with its mean and 95% interval, and the
    semantic lists shorter than HYBRID_DEPTH and than the passages the pair may read (from each list's length)."""
    return {"ms": summary_ms(secs_or_ms, groups) if in_ms else summary(secs_or_ms, groups), "recall_at_10": summary_ms(rec, groups),
            "recall_at_10_mean": round(statistics.mean(rec), 4), "recall_at_10_mean_ci95": I.mean_ci(rec, groups), "recall": rec,
            "semantic_lengths": list(lengths), "shorter_than_depth": sum(n < HYBRID_DEPTH for n in lengths),
            "shorter_than_available": sum(n < min(HYBRID_DEPTH, a) for n, a in zip(lengths, available)), "leaks": 0}


def incomplete(res: dict) -> str | None:
    """Why a run file is not a whole run (None when it is): no strong_filter run, a run that stopped before its last size, sizes other
    than those asked for, a size with another number of builds, or a substitution control without a build for each build asked for."""
    if res.get("study") != "strong_filter":
        return "is not a strong_filter run"
    got = [r.get("size") for r in res.get("sizes", [])]
    if res.get("complete") is not True:
        return f"is not complete: it stopped after sizes {got} of {res.get('sizes_requested')}"
    if got != list(res.get("sizes_requested") or []):
        return f"holds sizes {got}, not the sizes asked for {res.get('sizes_requested')}"
    bad = [r["size"] for r in res["sizes"] if len(r.get("builds", [])) != res.get("builds_requested")]
    if bad:
        return f"holds another number of builds than the {res.get('builds_requested')} asked for at sizes {bad}"
    sub = res.get("substitution")
    if sub is not None and [x.get("build") for x in sub.get("builds", [])] != list(range(1, res["builds_requested"] + 1)):
        return f"holds a substitution control of builds {[x.get('build') for x in sub.get('builds', [])]}"
    return None


def spread(xs: list) -> str:
    """The 10th, 50th and 90th percentiles and the range of a list (nearest rank)."""
    xs = sorted(xs)
    at = lambda q: xs[round(q * (len(xs) - 1))]
    return f"p10 {at(0.1):.4f}, median {statistics.median(xs):.4f}, p90 {at(0.9):.4f}, range {xs[0]:.4f}–{xs[-1]:.4f}"


def sizes_wording(sizes: list) -> str:
    """The corpus sizes of a run as the table names them: "at corpus size x1", or "at corpus sizes x1…x10"."""
    return f"at corpus size ×{sizes[0]}" if len(sizes) == 1 else f"at corpus sizes ×{sizes[0]}…×{sizes[-1]}"


def show(res: dict, name: str = "the file") -> str:
    why = incomplete(res) or ef_problem(res)
    if why:
        sys.exit(f"{name} {why}: not shown")
    sizes = [r["size"] for r in res["sizes"]]
    f = lambda d: f"{d['median']} [{d['median_ci95'][0]}, {d['median_ci95'][1]}]"
    ci = lambda x, k: f"{x[k]} [{x[k + '_ci95'][0]}, {x[k + '_ci95'][1]}]"
    lines = [f"# {TITLE[0].upper()}{TITLE[1:]} {sizes_wording(sizes)}", "",
             f"{res['pairs']} question-asker pairs"
             + (f" (a pilot: the first {res['pilot_first_pairs']} pairs of each world)" if res.get("pilot_first_pairs") is not None else "")
             + (f", joined from {res['joined']['parts']} parts" if res.get("joined") else "")
             + "; size ×k holds every world's documents and, for each, siblings 1 .. k-1 read by whoever reads it; semantic search and "
             "hybrid search; time median [95% interval] ms; recall@10 against exact, mean [95% interval] by passage and within the exact "
             "10th distance; intervals resample questions with all their askers.", "",
             f"Allocation digest {res.get('allocation_digest')}; pairs digest {res.get('pairs_digest')}; units of the worlds "
             f"{res.get('world_units')}, of the pool {res.get('pool_units')}.", "",
             "| World | Documents (×1) | Passages (×1) | Pairs | people also in another world |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {n} | {w['documents']} | {w['passages']:,} | {sum(1 for x in res['pair_world'] if x == n)} | "
              f"{w.get('people_also_in_another_world', '-')} |" for n, w in res["worlds"].items()]

    def peak(r):  # the peak resident memory at the end of the size, in MB (one value per machine for a joined file)
        m = r.get("memory") or {}
        ms = m.get("per_machine", [m])
        return "/".join("-" if not x or x.get("vm_hwm_kb") is None else str(round(x["vm_hwm_kb"] / 1024)) for x in ms)

    def twin(r):
        g = r.get("twin_guard") or {}
        return f"{g.get('identical', '-')} identical, near share {g.get('near_share', '-')} (>= {g.get('near', '-')})"
    lines += ["", "| Size | Documents | Versions | Passages | Generated passages | passages over ×1 | Units | twin guard | "
              "readable share per pair | own world alone | peak memory MB (VmHWM) |",
              "|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|"]
    lines += [f"| ×{r['size']} | {r['documents']:,} | {r.get('versions', '-')} | {r['passages']:,} | {r.get('generated_passages', '-')} | "
              f"{r.get('passages_over_x1', '-')} | {len(r['units'])} | {twin(r)} | {spread(r['readable_share'])} | "
              f"{spread(r['own_world_readable_share'])} | {peak(r)} |" for r in res["sizes"]]
    lines += ["", "Recall@10 mean at each size (build 1):", "",
              "| Arm | ef_search | " + " | ".join(f"×{k}" for k in sizes) + " |", "|---|---:|" + "---:|" * len(sizes)]
    for ef in res["ef_search"]:
        for a in [*ARMS, "hybrid", "control (shared index, no filter)"]:
            pick = lambda be: be["arms"][a] if a in ARMS else (be["hybrid"] if a == "hybrid" else be["control_unfiltered"])
            lines.append(f"| {a} | {ef} | " + " | ".join(str(pick(r["builds"][0]["by_ef"][str(ef)])["recall_at_10_mean"]) for r in res["sizes"]) + " |")

    def same(x):
        v = x.get("same_results_as_build_1")
        return f"{sum(v)}/{len(v)}" if v else "-"

    def row(name, build, ef, x):
        return (f"| {name} | {build} | {ef} | {f(x['ms'])} | {ci(x, 'recall_at_10_mean')} | {ci(x, 'recall_within_exact_10th_mean')} | "
                f"{x['pairs_recall_below_0.8']} | {x['short_share']} | {'-' if x['leaks'] is None else x['leaks']} | "
                f"{x.get('hnsw_used_share', '-')} | {x.get('generated_share_mean', '-')} | {x.get('exact_generated_share_mean', '-')} | {same(x)} |")
    named = lambda be: [*((a, be["arms"][a]) for a in ARMS), ("control (shared index, no filter)", be["control_unfiltered"])]
    side = lambda d: "no pair" if d is None else f"{d['mean']} ({d['pairs']} pairs, {d['questions']} questions)"
    for r in res["sizes"]:
        lines += ["", f"## Corpus size ×{r['size']} ({r['passages']:,} passages)", "",
                  "| Arm | Build | ef_search | ms | recall@10 mean [95% interval] | recall within the exact 10th distance | pairs below 0.8 | "
                  "fewer than 10 | leaks | HNSW index used | generated share of the list | generated share of the exact top 10 | "
                  "pairs with build 1's results |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        e = r["exact"]
        lines.append(f"| exact | - | - | {f(e['ms'])} | 1.0 | 1.0 | 0 | {e['short_share']} | {e['leaks']} | - | {e.get('generated_share_mean', '-')} | - | - |")
        lines.append(f"| exact, no filter | - | - | {f(r['exact_unfiltered']['ms'])} | 1.0 | 1.0 | 0 | {r['exact_unfiltered']['short_share']} | - | - | "
                     f"{r['exact_unfiltered'].get('generated_share_mean', '-')} | - | - |")
        isl = r.get("island")
        if isl:
            lines += ["", f"Island check (do generated documents enter the exact top 10 of the real questions?): r(10) = (generated share of the top 10 {isl['gen_top10']} / of the readable passages {isl['gen_scope']}) / "
                          f"(real non-gold share of the top 10 {isl['nongold_top10']} / of the readable passages {isl['nongold_scope']}) = {isl['r10'] if isl['r10'] is not None else 'n/a'} "
                          f"(stop below {ISLAND_R_MIN}, and when the generated top-10 share at the largest size is not above the smallest's).", ""]
        for b in r["builds"]:
            for ef in res["ef_search"]:
                for nm, x in named(b["by_ef"][str(ef)]):
                    lines.append(row(nm, b["build"], ef, x))
        lines += ["", "Each build's indexes (m and ef_construction from the metapage; the shared index's entry element and its document; "
                  "a joined file holds one build per (size, build), measured by every part):", "",
                  "| Build | build id | m | ef_construction | entry level | entry document | a generated document | shared index blocks | why not read |",
                  "|---:|---|---:|---:|---:|---|---|---:|---|"]
        for b in r["builds"]:
            x = (b.get("index") or {}).get(SHARED) or {}
            lines.append(f"| {b['build']} | {b.get('build_id', '-')} | {x.get('m', '-')} | {x.get('ef_construction', '-')} | "
                         f"{x.get('entry_level', '-')} | {x.get('entry_doc', '-')} | {x.get('entry_is_generated', '-')} | "
                         f"{x.get('blocks', '-')} | {x.get('why') or '-'} |")
        lines += ["", f"Hybrid (the exact keyword list and the shared index's semantic list under the filter, both to depth "
                  f"{res['hybrid']['depth']}, fused by reciprocal rank fusion, k {res['hybrid']['rrf_k']}; recall@10 against the exact "
                  "semantic list to the same depth fused with the same keyword list; semantic lists shorter than the depth, and shorter than "
                  "the passages the pair may read; HNSW lists re-sorted by distance before fusion, as pgvector advises for relaxed_order, "
                  "and the lists that came back out of that order):", "",
                  "| Build | ef_search | ms | recall@10 mean [95% interval] | shorter than the depth | shorter than readable | hnsw.iterative_scan | "
                  "out of order / HNSW lists |",
                  "|---:|---:|---:|---:|---:|---:|---|---:|"]
        eh = r["exact_hybrid"]
        lines.append(f"| exact | - | {f(eh['ms'])} | 1.0 | {eh['shorter_than_depth']} | {eh['shorter_than_available']} | - | - |")
        for b in r["builds"]:
            for ef in res["ef_search"]:
                h = b["by_ef"][str(ef)]["hybrid"]
                lines.append(f"| {b['build']} | {ef} | {f(h['ms'])} | {ci(h, 'recall_at_10_mean')} | {h['shorter_than_depth']} | "
                             f"{h['shorter_than_available']} | {', '.join(sorted(set(h['iterative_scan'])))} | "
                             f"{h.get('hnsw_out_of_order', '-')} / {h.get('hnsw_lists', '-')} |")
        lines += ["", "Per world of the pairs (build 1): median ms and mean recall@10 of each arm, at each ef:", "",
                  "| World | Pairs | ef_search | shared_hnsw ms | shared_hnsw recall | unit_hnsw ms | unit_hnsw recall | hybrid ms | "
                  "hybrid recall | control ms | control recall | exact ms |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for n, ex in (r.get("exact_by_world") or {}).items():
            for ef in res["ef_search"]:
                w = r["builds"][0]["by_ef"][str(ef)]["by_world"][n]
                cells = " | ".join(f"{w[a]['ms_median']} | {w[a]['recall_at_10_mean']}" for a in (*ARMS, "hybrid", "control_unfiltered"))
                lines.append(f"| {n} | {ex['exact']['pairs']} | {ef} | {cells} | {ex['exact']['ms_median']} |")
        lines += ["", "Mean recall@10 by readable share: the pairs at or below the median share and those above it, mean (pairs), and "
                  "the difference (at or below minus above) with its 95% interval (questions resampled, both sides from one draw):", "",
                  "| Arm | Build | ef_search | at or below the median share | above the median share | difference [95% interval] | reading |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for b in r["builds"]:
            for ef in res["ef_search"]:
                for nm, x in named(b["by_ef"][str(ef)]):
                    d = x["by_share"]
                    diff = "-" if d["difference"] is None else f"{d['difference']} [{d['difference_ci95'][0]}, {d['difference_ci95'][1]}]"
                    lines.append(f"| {nm} | {b['build']} | {ef} | {side(d['at_or_below'])} | {side(d['above'])} | {diff} | "
                                 f"{I.describe_share_difference(d)} |")
    sub = res.get("substitution")
    if sub:
        lines += ["", "## Substitution control at ×1", "",
                  "Arm X: the ×1 table and its shared index. Arm Y: the same table with every document the asker may not read replaced by "
                  "its generated sibling 1 (same unit, workflow, type, language, topic and version count), with its own index. The asker "
                  "reads the same passages in both, and every exact top 10 is the same in both. Recall@10 of the shared index under the "
                  "filter, against exact, mean over the pairs; difference Y minus X with its 95% interval (questions resampled):", "",
                  "| Build | ef_search | pairs | recall X | recall Y | difference [95% interval] | pairs whose recall differs | fewer than 10 (X / Y) |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for x in sub["builds"]:
            for ef, s in x["by_ef"].items():
                lines.append(f"| {x['build']} | {ef} | {s['pairs']} | {s['recall_X_mean']} | {s['recall_Y_mean']} | {s['difference_mean']} "
                             f"[{s['difference_ci95'][0]}, {s['difference_ci95'][1]}] | {s['pairs_differing']} | {s['short_X']} / {s['short_Y']} |")
    return "\n".join(lines)


# ── The parts of one run, joined ──

PART_SAME = ("worlds", "pairs_total", "askers_qualified", "pilot_first_pairs", "arms", "limit", "hnsw_settings", "exact_settings", "ef_search",
             "build_settings", "hybrid", "readable_set", "pool_k_max", "allocation_digest", "pairs_digest", "world_units",
             "pool_units")  # equal in every part
SIZE_SAME = ("size", "passages", "units", "documents", "generated_documents", "versions", "generated_passages", "passages_over_x1",
             "unit_mismatch", "vectors_digest", "tables")  # what names one size


def _cat(nodes: list, key: str) -> list:
    return [x for n in nodes for x in n[key]]


def join_arm(nodes: list, groups: list, shares: list, leaks_checked: bool = True) -> dict:
    """One arm at one size, build and ef over every part: its per-pair lists joined in pair order and every figure computed again
    from them, as arm_summary computes it over one run."""
    rec, wit = _cat(nodes, "recall"), _cat(nodes, "recall_within_exact_10th")
    gen, egen = _cat(nodes, "generated_share"), _cat(nodes, "exact_generated_share")
    results = _cat(nodes, "results")
    short = [len(g) < I.LIMIT for g in results]
    out = {"ms": summary_ms(_cat([n["ms"] for n in nodes], "values_ms"), groups), "recall_at_10": summary_ms(rec, groups),
           "recall_at_10_mean": round(statistics.mean(rec), 4), "recall_at_10_mean_ci95": I.mean_ci(rec, groups), "recall": rec,
           "recall_within_exact_10th_mean": round(statistics.mean(wit), 4), "recall_within_exact_10th_mean_ci95": I.mean_ci(wit, groups),
           "recall_within_exact_10th": wit, "generated_share": gen, "generated_share_mean": round(statistics.mean(gen), 4),
           "exact_generated_share": egen, "exact_generated_share_mean": round(statistics.mean(egen), 4),
           "pairs_recall_below_0.8": sum(r < 0.8 for r in rec), "short_results": sum(short),
           "short_share": round(sum(short) / len(short), 4), "leaks": 0 if leaks_checked else None, "results": results}
    if "indexes_used" in nodes[0]:
        out.update(indexes_used=_cat(nodes, "indexes_used"), hnsw_used_share=1.0, by_share=I.by_share(rec, shares, groups))
    return out


def _group(runs: list, names: list, k: int, b: int, total: int) -> tuple[list, list]:
    """The parts of build k:b in pair order, checked: one build (one build id, one record, one snapshot), and every pair once."""
    ids = {r["build_record"]["build_id"] for r in runs}
    if len(ids) != 1:
        parts.stop(f"the parts of {k}:{b} come from different builds: {sorted(ids)}")
    recs = [json.dumps(r["build_record"], sort_keys=True) for r in runs]
    if any(x != recs[0] for x in recs):
        parts.stop(f"the parts of {k}:{b} hold different build records")
    snaps = {r.get("snapshot_sha256") for r in runs}
    if len(snaps) != 1:
        parts.stop(f"the parts of {k}:{b} were restored from different copies: {sorted(map(str, snaps))}")
    order = sorted(range(len(runs)), key=lambda i: runs[i]["part"][0] if runs[i].get("part") else 0)
    runs, names = [runs[i] for i in order], [names[i] for i in order]
    at = 0
    for n, r in zip(names, runs):
        lo, hi = r["part"] or (0, total)
        if lo != at:
            parts.stop(f"{n} starts at pair {lo}, not at {at}: a gap or an overlap between the parts of {k}:{b}")
        if hi - lo != r["pairs"] or len(r["pair_ids"]) != r["pairs"]:
            parts.stop(f"{n} holds {r['pairs']} pairs for its part {lo}:{hi}")
        at = hi
    if at != total:
        parts.stop(f"the parts of {k}:{b} cover pairs 0:{at} of {total}")
    return runs, names


def join_runs(runs: list, names: list | None = None, sizes=SIZES, builds: int = BUILDS, substitution: bool = False,
              against: list | None = None) -> dict:
    """The parts of one run joined: each part one machine's pairs (SCALING_PAIR_SLICE) on one restored (size, build) (measure()),
    and with `substitution` the substitution control's parts (substitution_part()). Refused unless every part is complete, none is a
    pilot, all come from one clean tree, one machine type and one data (parts.check_machines), share every setting and sample
    (PART_SAME); every (size, build) asked for has parts from one build that cover every pair once (_group), no two builds share a
    build id, every build of a size names that size the same way (SIZE_SAME) and gives the same exact lists; the substitution parts of
    each build cover every asker once on the x1 build of that number. `against`: other studies' result files whose digests
    (evalkit.scaling.digests.compare) must agree with the joined file's."""
    names = names or [f"part {i}" for i in range(len(runs))]
    sizes = [int(k) for k in sizes]
    main = [(n, r) for n, r in zip(names, runs) if r.get("study") == "strong_filter"]
    subs = [(n, r) for n, r in zip(names, runs) if r.get("study") == "strong_filter_substitution"]
    other = [n for n, r in zip(names, runs) if r.get("study") not in ("strong_filter", "strong_filter_substitution")]
    if other:
        parts.stop(f"not parts of this study: {other}")
    if not main:
        parts.stop("no part of the measured builds")
    for n, r in main:
        if r.get("complete") is not True:
            parts.stop(f"{n} is not complete")
        if r.get("build_record") is None:
            parts.stop(f"{n} is not a part of a restored build (no build record): each part measures an index built once")
        if r.get("pilot_first_pairs") is not None:
            parts.stop("a pilot is not a part")
    for key in PART_SAME:
        if any(r.get(key) != main[0][1].get(key) for _, r in main):
            parts.stop(f"the parts differ in {key}")
    commit, tree = parts.check_machines([Path(n) for n, _ in main] + [Path(n) for n, _ in subs], [r for _, r in main] + [r for _, r in subs])
    total = main[0][1]["pairs_total"]
    by: dict = {}
    for n, r in main:
        rec = r["build_record"]
        by.setdefault((rec["size"], rec["build"]), []).append((n, r))
    missing = [(k, b) for k in sizes for b in range(1, builds + 1) if (k, b) not in by]
    extra = sorted(set(by) - {(k, b) for k in sizes for b in range(1, builds + 1)})
    if missing or extra:
        parts.stop(f"the parts do not hold exactly the builds asked for: missing {missing}, not asked for {extra}")
    ids = [by[key][0][1]["build_record"]["build_id"] for key in by]
    if len(set(ids)) != len(ids):
        parts.stop("two (size, build) parts hold one build id: a build measured twice under two numbers")
    first = None
    out = None
    for k in sizes:
        row = None
        for b in range(1, builds + 1):
            rs, ns = _group([r for _, r in by[(k, b)]], [n for n, _ in by[(k, b)]], k, b, total)
            if first is None:
                first = rs
                out = {key: rs[0][key] for key in PART_SAME}
                pair_ids = _cat(rs, "pair_ids")
                out.update(study="strong_filter", title=rs[0]["title"], pairs=len(pair_ids), pair_offset=0, part=None, pair_ids=pair_ids,
                           pair_world=_cat(rs, "pair_world"), sizes_requested=sizes, builds_requested=builds, mode="joined",
                           vectors_digest_by_size={}, complete=True, machine={"per_machine": [r["machine"] for r in rs]}, sizes=[],
                           joined={"parts": len(main), "files": [n for n, _ in main] + [n for n, _ in subs], "commit": commit,
                                   "tree_id": tree, "tool": commit_record()})
                parts.require_own_tree(out)
            if [x for r in rs for x in r["pair_ids"]] != out["pair_ids"]:
                parts.stop(f"the parts of {k}:{b} hold other pairs than those of the first build")
            groups = [q for q, _ in out["pair_ids"]]
            sr = [r["sizes"][0] for r in rs]
            for key in SIZE_SAME:
                if any(x.get(key) != sr[0].get(key) for x in sr) or (row is not None and sr[0].get(key) != row.get(key)):
                    parts.stop(f"the parts differ in {key} at size x{k}")
            shares = _cat(sr, "readable_share")
            if row is None:
                row = {key: sr[0].get(key) for key in SIZE_SAME}
                row.update(twin_guard=sr[0].get("twin_guard"), memory={"per_machine": [x.get("memory") for x in sr]},
                           readable_versions=_cat(sr, "readable_versions"), readable_share=shares,
                           own_world_readable_share=_cat(sr, "own_world_readable_share"), available=_cat(sr, "available"),
                           island=join_island([x["island"] for x in sr]),
                           load_s=sr[0].get("load_s"),
                           exact=join_arm([x["exact"] for x in sr], groups, shares),
                           exact_unfiltered=join_arm([x["exact_unfiltered"] for x in sr], groups, shares, leaks_checked=False),
                           exact_hybrid={"ms": summary_ms(_cat([x["exact_hybrid"]["ms"] for x in sr], "values_ms"), groups),
                                         "shorter_than_depth": sum(x["exact_hybrid"]["shorter_than_depth"] for x in sr),
                                         "shorter_than_available": sum(x["exact_hybrid"]["shorter_than_available"] for x in sr),
                                         "keyword_lengths": _cat([x["exact_hybrid"] for x in sr], "keyword_lengths"),
                                         "results": _cat([x["exact_hybrid"] for x in sr], "results")}, builds=[])
                if "readable" in sr[0]:
                    row["readable"] = _cat(sr, "readable")
                out["vectors_digest_by_size"][str(k)] = row["vectors_digest"]
            else:
                for key in ("exact", "exact_unfiltered"):
                    if _cat([x[key] for x in sr], "results") != row[key]["results"]:
                        parts.stop(f"the exact lists ({key}) at size x{k} differ between build 1 and build {b}")
                if _cat([x["exact_hybrid"] for x in sr], "results") != row["exact_hybrid"]["results"]:
                    parts.stop(f"the exact hybrid lists at size x{k} differ between build 1 and build {b}")
            bs = [x["builds"][0] for x in sr]
            rec = rs[0]["build_record"]
            built = {**{key: rec["built"][key] for key in ("build", "build_id", "build_s", "unit_build_s", "fingerprint", "index")},
                     "snapshot_sha256": rs[0].get("snapshot_sha256"), "parts": len(rs), "by_ef": {}}
            for key in bs[0]["by_ef"]:
                es = [x["by_ef"][key] for x in bs]
                hs = [x["hybrid"] for x in es]
                hyb = hybrid_summary(_cat(hs, "recall"), _cat([h["ms"] for h in hs], "values_ms"), groups, _cat(hs, "semantic_lengths"),
                                     row["available"], in_ms=True)
                hyb.update(iterative_scan=_cat(hs, "iterative_scan"), indexes_used=_cat(hs, "indexes_used"), results=_cat(hs, "results"),
                           hnsw_lists=sum(h["hnsw_lists"] for h in hs), hnsw_out_of_order=sum(h["hnsw_out_of_order"] for h in hs))
                built["by_ef"][key] = {"ef_search": es[0]["ef_search"], "ef_issued": _cat(es, "ef_issued"),
                                       "arms": {a: join_arm([x["arms"][a] for x in es], groups, shares) for a in ARMS},
                                       "control_unfiltered": join_arm([x["control_unfiltered"] for x in es], groups, shares, leaks_checked=False),
                                       "hybrid": hyb}
            built["hnsw_order"] = {"hnsw_lists": sum(x["hybrid"]["hnsw_lists"] for x in built["by_ef"].values()),
                                   "hnsw_out_of_order": sum(x["hybrid"]["hnsw_out_of_order"] for x in built["by_ef"].values())}
            compare_with_build_1(row, built)
            row["builds"].append(built)
        if (row.get("twin_guard") or {}).get("identical") != 0:
            parts.stop(f"the twin guard of size x{k} (build 1's record) does not give 0 identical vectors: {row.get('twin_guard')}")
        by_world(row, out["pair_world"])
        check_island(row["island"], f"size x{k} (every part together)")
        out["sizes"].append(row)
    check_island_growth(out["sizes"])
    if substitution:
        out["substitution"] = join_substitution(subs, out, builds)
    elif subs:
        parts.stop("substitution parts given, but the substitution control was not asked for")
    for f in against or []:
        bad = digests.compare(out, json.loads(Path(f).read_text()))
        if bad:
            parts.stop(f"the digests differ from {f}: " + "; ".join(bad))
    return out


def join_substitution(subs: list, out: dict, builds: int) -> dict:
    """The substitution parts of each build: on the x1 build of that number (the same build id as the measured parts), from one
    sample, covering every asker once; the summary computed again over every pair."""
    x1 = {b["build"]: b["build_id"] for b in out["sizes"][0]["builds"]} if out["sizes"] and out["sizes"][0]["size"] == 1 else {}
    res = {"builds": []}
    for b in range(1, builds + 1):
        mine = [(n, r) for n, r in subs if r["substitution"]["build"] == b]
        if not mine:
            parts.stop(f"no substitution part of build {b}")
        for n, r in mine:
            if r.get("complete") is not True:
                parts.stop(f"{n} is not complete")
            for key in ("pairs_digest", "allocation_digest", "pairs_total"):
                if r.get(key) != out.get(key):
                    parts.stop(f"{n}: its {key} is not the measured parts'")
            if r["substitution"]["x_build_id"] != x1.get(b) or r["build_record"]["build_id"] != x1.get(b):
                parts.stop(f"{n}: arm X is not the x1 build {b} the measured parts used")
        mine.sort(key=lambda x: x[1]["substitution"]["askers_part"][0])
        at, total = 0, mine[0][1]["substitution"]["askers_total"]
        for n, r in mine:
            lo, hi = r["substitution"]["askers_part"]
            if lo != at or r["substitution"]["askers_total"] != total:
                parts.stop(f"{n}: askers {lo}:{hi}, not from {at}: a gap or an overlap between the substitution parts of build {b}")
            at = hi
        if at != total:
            parts.stop(f"the substitution parts of build {b} cover askers 0:{at} of {total}")
        askers = [a for _, r in mine for a in r["substitution"]["askers"]]
        res["builds"].append({"build": b, "x_build_id": x1[b], "askers_total": total, "askers": askers,
                              "by_ef": substitution_summary(askers)})
    return res
