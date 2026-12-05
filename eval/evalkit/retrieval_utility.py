"""E5, retrieval utility with the question set, from the stored vectors only (no model call, no network).

For each content and version question and for each of up to two askers who may read the target, the three searches (words, meaning, both) run on the
asker's own view, as the service runs them (`world.visible(user, for_search=True)`, then the corpus). What is scored, for k = 5 and 10:

  document recall@k     1 if a passage of the target document is among the top k passages (the target is the only relevant document and the asker may read it:
                        that is what "authorized" means here; a question whose target the asker cannot read is not asked of that asker)
  evidence recall@k     1 if a top-k passage of the target document holds the expected answer text (asked only where that text is in some passage of the version the asker reads)
  readable-version doc recall / precision@k   the same two measures counting only passages of the version the asker may read (a passage of another version of the target is not a hit)
  readable-version evidence recall / precision@k   the same two for the evidence text: only passages of the version the asker may read count
  stale value in the top 10 (version questions)   1 if a passage of the top 10 that belongs to another version of the target document holds `answer_a` or `answer_b` as a whole token
                        string that does not occur anywhere in the full text of the version the asker reads, so the value stands only in another version
  context precision@k   the share of the k returned passages that are (document) from the target document, (evidence) hold the expected answer text

The expected answer of a content question is its answer; of a version question, the answer of the version the asker reads. Status questions are answered from the
document's state, not from passages, so they are not scored here (counted). The regulation questions are reported on their own: the regulation number helps words.

    python -m evalkit.retrieval_utility --json eval/results/runs/e5/utility.json --md eval/results/runs/e5/utility.md [--workers 4] [--limit N | --pilot N] [--no-filter | --latest-only]
    python -m evalkit.retrieval_utility --latest-only --json eval/results/runs/e5/utility-latest.json     # no access control, newest version of every document only
    python -m evalkit.retrieval_utility --show eval/results/runs/e5/utility.json     # the tables of a stored result, nothing is run
    python -m evalkit.retrieval_utility --numbers eval/results/runs/e5/utility-latest.json --condition newest_version     # its numbers, written next to it as utility-latest_numbers.json and .csv
    python -m evalkit.retrieval_utility --growth 3 --substitution [--latest-only | --no-filter] --json DIR/x3/utility-sub.json     # arm Y of the substitution control at x3 (evalkit.e5_scale.Substitution): the asker's hidden original documents replaced by their sibling 1
    python -m evalkit.retrieval_utility --growth 3 --oracle-check --json DIR/x3/utility.json     # the same at size x3 (evalkit.e5_scale), the access-controlled arm checked against the oracle

`--scope-from-oracle` (access control only) takes each asker's readable versions, the scope and the served version, from the independent oracle instead of the engine; a run each
way compared with `python -m evalkit.e5_scale --parity` gives no difference when the engine equals the oracle.
`--growth k` runs the same program on the repository grown to size x k (`evalkit.e5_scale`; x0, the default, is the original corpus). `--oracle-check` (access control only) checks every
result against the independent oracle's visible set and the visible share of generated documents; the run stops and writes no result (only `<stem>_STOP.json`) if a check fails.

A run writes the flat object `numbers` (the keys of `RETRIEVAL_UTILITY_KEYS.md`, prefixed by the condition: access_control, every_version, newest_version) into the json and `<stem>_numbers.csv` next to it.
Every row also holds `visible_passages` (the passages of the versions the asker may read) and `scope_passages` (the passages of the scope the search scored).
"""

from __future__ import annotations

import array
import json
import re
import sys
import time
from collections import defaultdict
import multiprocessing as mp
from pathlib import Path

from docflow import Machine
from docflow.document_service import retrieve
from docflow.stores.search_index import DIMS, Corpus
from docflow.support import regulations as R

from . import corpus as C
from . import e5_scale, known, qplan
from .numbers_out import Numbers, slug, write_csv
from .report import wilson_upper

ROOT = Path(__file__).resolve().parents[2]
KS = (5, 10)
MODES = ("keyword", "semantic", "hybrid")
G: dict = {}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def question_vectors() -> dict[tuple, list[float]]:
    index = json.loads((ROOT / "eval/data/questions" / "embeddings_index.json").read_text())
    raw = array.array("f")
    raw.frombytes((ROOT / "eval/data/questions" / "embeddings.f32").read_bytes())
    return {(r["id"], r["role"]): list(raw[i * DIMS:(i + 1) * DIMS]) for i, r in enumerate(index)}


def check_vectors(corpus, label: str) -> None:
    """Raises `ValueError` unless the corpus holds one vector of `DIMS` numbers for every passage (a vector file that was not joined, or is missing, leaves semantic search empty and the hybrid search keyword-only)."""
    have = len(corpus._embeddings) if corpus._embeddings is not None else 0
    if have != len(corpus.passages) * DIMS:
        raise ValueError(f"the vector files of {label} do not hold one vector for every passage ({have} numbers for {len(corpus.passages)} passages): join them again with scripts/join_vectors.py")


def setup(data: Path = ROOT / "eval/data/documents", topics: Path = ROOT / "eval/data/same_topic_memos", reg: Path = ROOT / "eval/data/regulations") -> None:
    questions = json.loads((ROOT / "eval/data/questions" / "questions.json").read_text())
    G["questions"] = questions
    G["vec"] = question_vectors()
    docs = json.loads((data / "docs.json").read_text())["docs"]
    corpus, manifest = known.load(data, topics, embeddings=True)
    check_vectors(corpus, "the documents and the same-topic memos")
    G["alignment"] = {"topic_passages": len(corpus.passages) - (data / "embeddings.f32").stat().st_size // (DIMS * 4), "vectors_one_per_chunk": True}
    pairs = qplan.version_pairs(qplan.chunks_by_version(data), docs)
    built = C.build(manifest, corpus, need=qplan.need_of(pairs))
    G["syn"] = (built.worlds, corpus, {a["doc"]: a for a in built.assignment})
    G["built"] = built
    rplan, rdocs = R.load(reg)
    rworld = R.build_world({"regulation_single": Machine.load(ROOT / "workflows" / "regulation_single.yml")}, rplan, rdocs, release_by="anyone", approve_by="anyone")
    reg_corpus = Corpus.load(reg, embeddings=True)
    check_vectors(reg_corpus, "the regulations")
    G["reg"] = (rworld, reg_corpus, {r["id"]: r for r in rplan["regulations"]})
    G["reg_plan"], G["reg_docs"] = rplan, rdocs
    G["pool_needed"] = bool(SUBSTITUTION)  # the loader opens the pool at x1 for the substitution control (this module may be __main__: the loader cannot read its flag)
    e5_scale.grow(G, GROWTH)  # x0: nothing changes


def served_texts(corpus: Corpus, doc: str, version: int) -> list[str]:
    return [norm(p.content) for p in corpus.passages_of(doc, version)]


def askers(q: dict) -> list[tuple[str, str, object, dict]]:
    """[(category, user, world, corpus)] — up to two askers who may read the target document."""
    if q["workflow"] == "regulation_single":
        world, corpus, regs = G["reg"]
        reg = regs[q["doc"].split("/")[0]]
        found = []
        for cat, group in (("same unit", ("lead", "team", "staff")), ("outside the unit", ("inv", "emp", "cit", "xorg"))):
            for persona in group:
                u = R.persona_user(reg, persona)
                if u and q["doc"] in world.visible(u, for_search=True):
                    found.append((cat + ":" + persona, u, world, corpus))
                    break
        return found
    worlds, corpus, assignment = G["syn"]
    world = worlds[q["workflow"]]
    a = assignment[q["doc"]]
    org = a["organization"]
    found, seen = [], set()
    for u in sorted(world.users):
        usr = world.users[u]
        cat = "same unit" if usr.unit == a["unit"] else "another unit of the same organization" if usr.org == org else "another organization" if usr.org else "outsider"
        if cat in seen or q["doc"] not in world.visible(u, for_search=True):
            continue
        seen.add(cat)
        found.append((cat, u, world, corpus))
    order = ["same unit", "another unit of the same organization", "another organization", "outsider"]
    return sorted(found, key=lambda f: order.index(f[0]))[:2]


def aligned_value(q: dict, corpus: Corpus, version: int) -> str | None:
    """The value a version question asks for in a version outside the compared pair: the text that stands, in that version, where the pair's second answer stands in its sentence.
    The sentence of the pair (`sent_b`) is cut at the answer into the words on its left and on its right (60 characters, then 40). If the version holds the sentence unchanged, the answer is `answer_b`; else, if both contexts are at least 20 characters long (a value at the very
    start or end of the sentence has too little context on one side), the text between the two contexts is the value, if it is found once. None if neither."""
    sent, answer = norm(q["pair"]["sent_b"]), norm(q["answer_b"])
    at = sent.find(answer)
    if at < 0:
        return None
    text = " ".join(norm(p.content) for p in corpus.passages_of(q["doc"], version))
    for width in (60, 40):
        left, right = sent[max(0, at - width):at], sent[at + len(answer):at + len(answer) + width]
        if left + answer + right in text:
            return q["answer_b"]
        if len(left) < 20 or len(right) < 20:
            continue
        found = set(re.findall(re.escape(left) + r"(.{1,160}?)" + re.escape(right), text))
        if len(found) == 1:
            return found.pop()
    return None


def stale_values(q: dict, corpus: Corpus, served: int) -> list[str]:
    """The values of a version question that stand only in the other version of its pair: `answer_a` and `answer_b` (lower-cased), each kept only if it does not occur, as a whole
    token string, anywhere in the full text of the version the asker reads."""
    if q["kind"] != "version":
        return []
    text = " ".join(norm(p.content) for p in corpus.passages_of(q["doc"], served))
    return [v for v in {norm(q["answer_a"]), norm(q["answer_b"])} if not whole(v, text)]


def stale_in_top(top: list, doc: str, served: int, stale: list[str]) -> bool:
    """Whether a passage of the top ranks that belongs to another version of the target document holds one of the stale values as a whole token string."""
    return bool(stale) and any(p.doc == doc and p.version != served and whole(v, norm(p.content)) for _, p in top for v in stale)


def whole(value: str, text: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text))


def expected(q: dict, corpus: Corpus, served: int) -> str | None:
    """What a correct passage holds: the answer of a content question; for a version question the answer of the version the asker reads (`answer_a` or `answer_b` if that version is
    one of the compared pair, else the value in the aligned sentence of the version read, `aligned_value`)."""
    if q["kind"] == "content":
        return q["answer"]
    if served == q["pair"]["a"]:
        return q["answer_a"]
    if served == q["pair"]["b"]:
        return q["answer_b"]
    return aligned_value(q, corpus, served)


GROWTH = 0  # set by `--growth k`: the size x k of the repository (evalkit.e5_scale); 0 is the original corpus
SUBSTITUTION = None  # set by `--substitution` (with `--growth k`): arm Y of the substitution control (evalkit.e5_scale.Substitution); the run is one arm, written to its own file
ORACLE_CHECK = False  # set by `--oracle-check`: every result of the access-controlled arm is checked against the independent oracle (evalkit.e5_scale)
SCOPE_FROM_ORACLE = False  # set by `--scope-from-oracle` (access control only): the asker's readable versions, the scope of the search and the served version, are taken from the independent
#                            oracle (evalkit.e5_scale) instead of the engine; a run each way gives the same rows when the engine equals the oracle (e5_scale --parity compares them)
NO_FILTER = False  # set by `--no-filter`: every search reads every version of every document of the corpus, what an unguarded index would return
LATEST_ONLY = False  # set by `--latest-only`: no access control either, but every search reads only the NEWEST version of every document of the corpus (all units, organisations and
#                      workflows): what an index of current versions returns. "Newest version" is as in `bench.latest_versions` (the document's current version, `timeline.version`),
#                      here over the whole corpus instead of one workflow's world.


class _Everything:
    """In place of the dict of versions a person may read: every (document, version) of the corpus. The search reads only `items()`."""

    def __init__(self, corpus) -> None:
        self._items = [(d, v) for (d, v) in corpus.by_version]

    def items(self):
        return self._items


_ALL: dict = {}
_NEWEST: dict = {}


def newest_versions(corpus) -> dict:
    """{document: its current version} for every document of the corpus (the same set of documents that the every-version reference searches), whoever may read it.
    The current version is the one the workflow engine holds (`timeline.version`, as `bench.latest_versions` takes it), from the world that holds the document; a document of the corpus
    that no world holds keeps its highest version in the corpus. The corpus can hold more versions of a document than its world has reached; those are not newest here, whatever the
    state of the document (a draft or a document under review counts at its latest draft). The search reads only `items()` of the scope it is given, so a dict serves."""
    if id(corpus) not in _NEWEST:
        worlds = [G["reg"][0]] if corpus is G["reg"][1] else list(G["syn"][0].values())
        current = {doc_id: d.timeline.version for w in worlds for doc_id, d in w.documents.items()}
        newest: dict = {}
        for d, v in corpus.by_version:
            newest[d] = max(v, newest.get(d, 0))
        _NEWEST[id(corpus)] = {d: min(current.get(d, v), v) if d in current else v for d, v in newest.items()}
    return _NEWEST[id(corpus)]
def _everything(corpus) -> _Everything:
    if id(corpus) not in _ALL:
        _ALL[id(corpus)] = _Everything(corpus)
    return _ALL[id(corpus)]


def passage_count(corpus, scope) -> int:
    """The passages of the (document, version) pairs of `scope` (a dict of versions, or anything with `items()`): the candidate set a search over the scope scores."""
    return sum(len(corpus.by_version.get((d, v), ())) for d, v in scope.items())


def one(i: int, check=None) -> list[dict]:
    """The rows of question i. `check(q, user, lists)`, if given, sees every list of results of the access-controlled arm (the oracle check)."""
    q = G["questions"][i]
    out = []
    if q["kind"] == "status":
        return out
    forms = [("original", q["text"], "question")] + [("paraphrase", t, f"paraphrase.{k}") for k, t in enumerate(q["paraphrases"])]
    for cat, user, world, corpus in askers(q):
        vis = e5_scale.view(G, q["workflow"], world.visible(user, for_search=True))  # at a size x k, with the generated documents of the templates the asker may read
        if SCOPE_FROM_ORACLE:
            vis = G["oracle_sets"][(q["workflow"], user)]  # the oracle's visible set of this asker (computed once per asker before the workers fork)
        base = corpus  # the in-memory corpus, on which the passages of a scope are counted
        visible_passages = passage_count(base, vis)
        corpus = _index(q, world, corpus)  # PostgreSQL when DATABASE_URL is set, else the in-memory corpus
        served = vis[q["doc"]]
        if LATEST_ONLY:  # the newest version here is the document's current version in its world, as `bench.latest_versions` takes it
            current = world.documents[q["doc"]].timeline.version if q["doc"] in world.documents else None
            assert current is None or newest_versions(corpus)[q["doc"]] == current, f"{q['doc']}: newest {newest_versions(corpus)[q['doc']]}, in the world {current}"
        want = expected(q, corpus, served)
        has_text = bool(want) and any(norm(want) in t for t in served_texts(corpus, q["doc"], served))
        stale = stale_values(q, corpus, served)
        scope = _everything(corpus) if NO_FILTER else newest_versions(corpus) if LATEST_ONLY else vis
        if SUBSTITUTION is not None and scope is not vis:  # the access-controlled scope holds only what the asker reads: the same in both arms
            scope = SUBSTITUTION.scope(base, q["workflow"], user, scope)
        scope_passages = visible_passages if scope is vis else passage_count(base, scope)
        mix = e5_scale.scope_mix(base, scope, q["doc"], scope_passages) if G.get("growth") is not None else None  # generated and real non-gold shares of the passages the asker may see
        for form, text, role in forms:
            vec = G["vec"][(q["id"], role)]
            words = corpus.search(text, scope, retrieve.HYBRID_DEPTH)
            meaning = corpus.similar(vec, scope, retrieve.HYBRID_DEPTH)
            ranked = {"keyword": words, "semantic": meaning, "hybrid": retrieve.fuse(words, meaning)}
            if check is not None:
                check(q, user, ranked)
            for mode in MODES:
                hits = ranked[mode]
                row = {"id": q["id"], "kind": q["kind"], "regulation": q["workflow"] == "regulation_single", "workflow": q["workflow"], "asker": cat, "form": form, "role": role, "mode": mode, "evidence_scored": has_text, "visible_passages": visible_passages, "scope_passages": scope_passages}
                for k in KS:
                    top = hits[:k]
                    doc_hits = [p for _, p in top if p.doc == q["doc"]]
                    ev_hits = [p for p in doc_hits if has_text and norm(want) in norm(p.content)]
                    if q["kind"] == "version" and k == KS[-1]:   # a value that stands only in another version than the one the asker reads, in a passage of the top 10
                        row["stale_value_in_top10"] = stale_in_top(top, q["doc"], served, stale)
                    if (NO_FILTER or LATEST_ONLY) and k == KS[-1]:  # a document or version in the top k that the asker may not read
                        row[f"hidden_in_top{k}"] = any(vis.get(p.doc) != p.version for _, p in top)
                    row[f"doc_recall@{k}"] = bool(doc_hits)
                    row[f"doc_precision@{k}"] = len(doc_hits) / k
                    readable = [p for p in doc_hits if p.version == served]   # only passages of the version the asker may read count as hits
                    row[f"doc_recall_readable@{k}"] = bool(readable)
                    row[f"doc_precision_readable@{k}"] = len(readable) / k
                    if has_text:
                        row[f"evidence_recall@{k}"] = bool(ev_hits)
                        row[f"evidence_precision@{k}"] = len(ev_hits) / k
                        ev_readable = [p for p in ev_hits if p.version == served]   # a passage counts only if it belongs to the version the asker may read
                        row[f"evidence_recall_readable@{k}"] = bool(ev_readable)
                        row[f"evidence_precision_readable@{k}"] = len(ev_readable) / k
                if mix is not None:
                    row.update(e5_scale.island_fields(hits, q["doc"], mix))
                out.append(row)
    return out


_INDEX: dict = {}


def _index(q: dict, world, corpus):
    """The index the searches of this question read: the PostgreSQL index of the world (one per workflow, loaded once per process) or the corpus."""
    from . import pgstore
    if not pgstore.enabled():
        return corpus
    key = q["workflow"]
    if (key, id(world)) not in _INDEX:
        _INDEX[(key, id(world))] = pgstore.LazyIndex(world, corpus, key)
    return _INDEX[(key, id(world))]


def spread(n: int) -> list[int]:
    """About `n` question indices spread evenly over the whole question set (so over its workflows), status questions included (they score nothing)."""
    total = len(G["questions"])
    return sorted({int(i * total / n) for i in range(n)})


def one_checked(i: int) -> tuple[list[dict], int, list[dict]]:
    """The rows of question i, the number of results checked against the oracle's sets (`G["oracle_sets"]`) and those outside them."""
    c = e5_scale.Checker(G["oracle_sets"])
    return one(i, c), c.checked, c.outside


def run(workers: int = 4, limit: int | None = None, pilot: int | None = None) -> dict:
    t0 = time.time()
    setup()
    ids = spread(pilot) if pilot else list(range(min(len(G["questions"]), limit) if limit else len(G["questions"])))
    n = len(ids)
    extra: dict = {}
    global SUBSTITUTION
    if SUBSTITUTION is True:
        SUBSTITUTION = e5_scale.Substitution(G)
    if ORACLE_CHECK or GROWTH or SCOPE_FROM_ORACLE or SUBSTITUTION is not None:
        pairs = e5_scale.distinct_askers(G, ids, askers)
        extra["visible_share"] = e5_scale.visible_shares(G, pairs)  # stops on a gap over 5 points
    if SUBSTITUTION is not None:  # arm Y for each asker, once, before the workers fork; stops on any substitution the shared module's check refuses
        extra["substitution"] = SUBSTITUTION.prepare(pairs)
    if ORACLE_CHECK or SCOPE_FROM_ORACLE:  # once per distinct asker, before the workers fork; stops if engine and oracle differ, except when the scope is the oracle's (the rows then show the difference)
        G["oracle_sets"], report = e5_scale.oracle_sets(G, pairs, stop=not SCOPE_FROM_ORACLE)
        if SCOPE_FROM_ORACLE:
            extra["scope"] = {"from": "oracle", **report}
    with mp.get_context("fork").Pool(workers) as pool:  # forked after the setup: the worlds and vectors are shared, not copied (macOS starts processes by `spawn`, which would not have them)
        if ORACLE_CHECK:
            parts = pool.map(one_checked, ids, chunksize=8)
            extra["oracle_check"] = e5_scale.verdict(sum(p[1] for p in parts), [x for p in parts for x in p[2]], report)  # stops on any result outside
            parts = [p[0] for p in parts]
        else:
            parts = pool.map(one, ids, chunksize=8)
    rows = [r for p in parts for r in p]
    if G.get("growth") is not None:
        extra["island"] = e5_scale.island_check(e5_scale.island_cells(rows), f"{'substitution ' if SUBSTITUTION is not None else ''}{'every_version' if NO_FILTER else 'newest_version' if LATEST_ONLY else 'access_control'} x{GROWTH}")
    status = sum(q["kind"] == "status" for q in G["questions"])
    if GROWTH:
        g = G["growth"]
        extra["growth"] = {"digest": g.digest, "generated_documents": {w: len(s) for w, s in sorted(g.siblings.items())}, "recall_label": e5_scale.RECALL_LABEL}
    return {"condition": "every_version" if NO_FILTER else "newest_version" if LATEST_ONLY else "access_control", "size": GROWTH, "alignment": G["alignment"], "rows": rows, "questions": n,
            "status_not_scored": status, "seconds": round(time.time() - t0, 1), **extra}


def _pg_on() -> bool:
    from . import pgstore
    return pgstore.enabled()


def aggregate(rows: list[dict], keyf, where=lambda r: True) -> dict:
    agg: dict = defaultdict(lambda: defaultdict(float))
    for r in rows:
        if not where(r):
            continue
        a = agg[keyf(r)]
        a["pairs"] += 1
        for k in KS:
            a[f"doc_recall@{k}"] += r[f"doc_recall@{k}"]
            a[f"doc_precision@{k}"] += r[f"doc_precision@{k}"]
            if f"doc_recall_readable@{k}" in r:
                a[f"doc_recall_readable@{k}"] += r[f"doc_recall_readable@{k}"]
                a[f"doc_precision_readable@{k}"] += r[f"doc_precision_readable@{k}"]
            if f"hidden_in_top{k}" in r:
                a[f"hidden_in_top{k}"] += r[f"hidden_in_top{k}"]
            if f"stale_value_in_top{k}" in r:
                a[f"stale_value_in_top{k}"] += r[f"stale_value_in_top{k}"]
                a["stale_n"] += k == KS[-1]
            if f"evidence_recall_readable@{k}" in r:
                a[f"evidence_recall_readable@{k}"] += r[f"evidence_recall_readable@{k}"]
                a[f"evidence_precision_readable@{k}"] += r[f"evidence_precision_readable@{k}"]
            if f"evidence_recall@{k}" in r:
                a[f"evidence_n"] += k == KS[0]
                a[f"evidence_recall@{k}"] += r[f"evidence_recall@{k}"]
                a[f"evidence_precision@{k}"] += r[f"evidence_precision@{k}"]
    return agg


def table(rows: list[dict], title: str, keyf, where=lambda r: True) -> list[str]:
    agg = aggregate(rows, keyf, where)
    hidden = any(f"hidden_in_top{KS[-1]}" in r for r in rows)
    has_readable = any("doc_recall_readable@5" in r for r in rows)
    stale_col = any("stale_value_in_top10" in r for r in rows)
    head = ["group", "queries (n)", "doc recall@5", "doc recall@10", "doc precision@5", "doc precision@10", "readable-version doc recall@5", "readable-version doc precision@5", "queries with evidence text", "readable-version evidence recall@5", "readable-version evidence precision@5", "evidence recall@5", "evidence recall@10", "evidence precision@5", "evidence precision@10"] + (["hidden in top 10"] if hidden else []) + (["stale value in top 10 (version questions)"] if stale_col else [])
    out = [f"**{title}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for key, a in sorted(agg.items()):
        n, e = a["pairs"], a["evidence_n"]
        f = lambda x, d: f"{x / d:.3f}" if d else "-"
        out.append("| " + " | ".join([" / ".join(key) if isinstance(key, tuple) else str(key), str(int(n)), f(a["doc_recall@5"], n), f(a["doc_recall@10"], n), f(a["doc_precision@5"], n),
                                      f(a["doc_precision@10"], n), f(a["doc_recall_readable@5"], n) if has_readable else "-", f(a["doc_precision_readable@5"], n) if has_readable else "-", str(int(e)), f(a["evidence_recall_readable@5"], e) if has_readable else "-", f(a["evidence_precision_readable@5"], e) if has_readable else "-", f(a["evidence_recall@5"], e), f(a["evidence_recall@10"], e), f(a["evidence_precision@5"], e), f(a["evidence_precision@10"], e)] + ([f(a[f"hidden_in_top{KS[-1]}"], n)] if hidden else []) + ([f"{int(a['stale_value_in_top10'])}/{int(a['stale_n'])}" if a["stale_n"] else "-"] if stale_col else [])) + " |")
    return out + [""]


def to_markdown(res: dict) -> str:
    rows = res["rows"]
    pairs = len({(r["id"], r["asker"]) for r in rows})
    out = ["# E5: retrieval utility with the question set (stored vectors, no model call)", "",
           f"{res['questions']} questions; {res['status_not_scored']} status questions are answered from the document's state and are not scored here; {len({r['id'] for r in rows})} content and version questions were asked of "
           f"{pairs} (question, asker) pairs, each as the original question and as its three paraphrases (reported separately), each with three searches. {res['seconds']} s. "
           f"Topic-passage vectors: {res['alignment']}.", "",
           "Context precision is in every row: *doc precision@k* is the share of the k returned passages that come from the target document, *evidence precision@k* the share that hold the expected answer text.", ""]
    syn, reg = (lambda r: not r["regulation"]), (lambda r: r["regulation"])
    out += table(rows, "Main table, synthetic-set questions: query form and search mode", lambda r: (r["form"], r["mode"]), syn)
    out += table(rows, "Regulation questions, reported separately: query form and search mode", lambda r: (r["form"], r["mode"]), reg)
    out += table(rows, "Synthetic-set questions, by kind, form and mode", lambda r: (r["kind"], r["form"], r["mode"]), syn)
    out += table(rows, "Regulation questions, by kind, form and mode", lambda r: (r["kind"], r["form"], r["mode"]), reg)
    out += table(rows, "Synthetic-set questions, by workflow and mode (original questions)", lambda r: (r["workflow"], r["mode"]), lambda r: syn(r) and r["form"] == "original")
    out += table(rows, "By who asks and mode (original questions, all)", lambda r: (r["asker"].split(":")[0], r["mode"]), lambda r: r["form"] == "original")
    return "\n".join(out)


CONDITIONS = ("access_control", "every_version", "newest_version")
GROUPS = ("working_documents", "regulations", "all")
FORMS = ("original", "paraphrase")
METRICS = tuple(f"{what}{kind}@{k}" for k in KS for what in ("doc", "evidence") for kind in ("_recall", "_precision", "_recall_readable", "_precision_readable"))


def group_rows(rows: list[dict], group: str) -> list[dict]:
    return rows if group == "all" else [r for r in rows if r["regulation"] == (group == "regulations")]


def numbers(res: dict, condition: str) -> Numbers:
    """The numbers of one result file under stable keys (`RETRIEVAL_UTILITY_KEYS.md`), prefixed by its condition: `access_control` (the service's search on the asker's view), `every_version` (`--no-filter`),
    `newest_version` (`--latest-only`). Counts of questions, askers and rows; per group, question form and search mode the mean of every metric, the shares of rows with a hidden document or version in the
    top 10 and with a stale value in the top 10, and the median number of passages the asker may read and of passages the search scored. A metric no row of the group carries is null with a reason."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition {condition!r}: one of {CONDITIONS}")
    nums = Numbers()
    rows = res["rows"]
    base = f"e5.{condition}"
    nums.put(f"{base}.n_questions", res["questions"])
    nums.put(f"{base}.n_status_questions_not_scored", res["status_not_scored"])
    nums.put(f"{base}.n_questions_scored", len({r["id"] for r in rows}))
    nums.put(f"{base}.n_rows", len(rows))
    nums.put(f"{base}.n_question_asker_pairs", len({(r["id"], r["asker"]) for r in rows}))
    for asker in sorted({slug(r["asker"].split(":")[0]) for r in rows}):
        nums.put(f"{base}.askers.{asker}.n_question_asker_pairs", len({(r["id"], r["asker"]) for r in rows if slug(r["asker"].split(":")[0]) == asker}))
    for kind in ("content", "version"):
        nums.put(f"{base}.kind.{kind}.n_questions", len({r["id"] for r in rows if r["kind"] == kind}))
    for g in GROUPS:
        gr = group_rows(rows, g)
        pairs = {(r["id"], r["asker"]): r for r in gr}
        nums.put(f"{base}.scope.{g}.n_question_asker_pairs", len(pairs))
        nums.put_median(f"{base}.scope.{g}.median_visible_passages", [r["visible_passages"] for r in pairs.values() if "visible_passages" in r], "the result file holds no passage counts")
        nums.put_median(f"{base}.scope.{g}.median_scope_passages", [r["scope_passages"] for r in pairs.values() if "scope_passages" in r], "the result file holds no passage counts")
        for form in FORMS:
            for mode in MODES:
                cell = [r for r in gr if r["form"] == form and r["mode"] == mode]
                c = f"{base}.cell.{g}.{form}.{mode}"
                nums.put(f"{c}.n_rows", len(cell))
                nums.put(f"{c}.n_questions", len({r["id"] for r in cell}))
                nums.put(f"{c}.n_evidence_rows", sum(r["evidence_scored"] for r in cell))
                for m in METRICS:
                    vals = [float(r[m]) for r in cell if m in r]
                    nums.put(f"{c}.{m}", sum(vals) / len(vals) if vals else None, "no row of the cell carries the metric")
                for flag in ("hidden_in_top10", "stale_value_in_top10"):
                    vals = [bool(r[flag]) for r in cell if flag in r]
                    nums.put(f"{c}.{flag}.k", sum(vals))
                    nums.put(f"{c}.{flag}.n", len(vals))
                    nums.put(f"{c}.{flag}.share", sum(vals) / len(vals) if vals else None, "no row of the cell carries the flag")
    return nums


def write_numbers(nums: Numbers, stem: Path, into: dict | None = None) -> None:
    """`<stem>_numbers.csv` (key,value) next to the result file, and `<stem>_numbers.json` unless the numbers are put into the result itself (`into`)."""
    write_csv(stem.with_name(stem.name + "_numbers.csv"), nums)
    if into is None:
        stem.with_name(stem.name + "_numbers.json").write_text(json.dumps({"numbers": nums}, ensure_ascii=False, indent=1), encoding="utf-8")


def main(argv: list[str]) -> None:
    global NO_FILTER, LATEST_ONLY, GROWTH, ORACLE_CHECK, SCOPE_FROM_ORACLE, SUBSTITUTION
    if "--show" in argv:
        print(to_markdown(json.loads(Path(argv[argv.index("--show") + 1]).read_text())))
        return
    if "--numbers" in argv:    # the numbers of a stored result file: `--numbers FILE [--condition access_control|every_version|newest_version]`, written next to it
        path = Path(argv[argv.index("--numbers") + 1])
        stored = json.loads(path.read_text())
        condition = argv[argv.index("--condition") + 1] if "--condition" in argv else stored.get("condition")
        if condition is None:
            sys.exit("the result file does not name its condition: give --condition access_control, every_version or newest_version")
        write_numbers(numbers(stored, condition), path.with_suffix(""))
        return
    NO_FILTER, LATEST_ONLY, ORACLE_CHECK, SCOPE_FROM_ORACLE = "--no-filter" in argv, "--latest-only" in argv, "--oracle-check" in argv, "--scope-from-oracle" in argv
    SUBSTITUTION = True if "--substitution" in argv else None
    argv = [a for a in argv if a not in ("--no-filter", "--latest-only", "--oracle-check", "--scope-from-oracle", "--substitution")]
    if NO_FILTER and LATEST_ONLY:
        sys.exit("--no-filter and --latest-only are two different references: run them one at a time")
    if (ORACLE_CHECK or SCOPE_FROM_ORACLE) and (NO_FILTER or LATEST_ONLY):
        sys.exit("--oracle-check and --scope-from-oracle are for the access-controlled arm: run them without --no-filter and --latest-only")
    if (NO_FILTER or LATEST_ONLY) and _pg_on():
        sys.exit("--no-filter and --latest-only read the in-memory corpus: unset DATABASE_URL or set DOCFLOW_STORE=memory")
    args = dict(zip(argv[::2], argv[1::2]))
    GROWTH = int(args.get("--growth", 0))
    if SUBSTITUTION and not GROWTH:
        sys.exit("--substitution is measured at a grown size: give --growth k (k = 1 .. 10); x0 is the stored run")
    if SUBSTITUTION and _pg_on():
        sys.exit("--substitution reads the in-memory corpus: unset DATABASE_URL or set DOCFLOW_STORE=memory")
    if GROWTH and _pg_on():
        sys.exit("--growth reads the in-memory corpus: unset DATABASE_URL or set DOCFLOW_STORE=memory")
    try:
        res = run(int(args.get("--workers", 4)), int(args["--limit"]) if "--limit" in args else None, int(args["--pilot"]) if "--pilot" in args else None)
    except e5_scale.Stop as stop:
        if "--json" in args:
            Path(args["--json"]).parent.mkdir(parents=True, exist_ok=True)
            Path(args["--json"]).with_name(Path(args["--json"]).stem + "_STOP.json").write_text(json.dumps(stop.report, indent=1, default=str))
        print(json.dumps(stop.report, indent=1, default=str))
        sys.exit(f"STOP: {stop}")
    res["numbers"] = numbers(res, res["condition"])
    if "--json" in args:
        Path(args["--json"]).parent.mkdir(parents=True, exist_ok=True)
        Path(args["--json"]).write_text(json.dumps(res))
        write_numbers(res["numbers"], Path(args["--json"]).with_suffix(""), into=res)
    text = to_markdown(res)
    if "--md" in args:
        Path(args["--md"]).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
