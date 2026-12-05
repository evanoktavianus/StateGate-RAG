"""The fixed (question, asker) pairs every size is timed on, and the stored question vectors.

The questions are the committed question sample of the scaling studies (eval/evalkit/scaling/question_sample.json, read as data: the
question ids drawn in every E5 world), looked up in the question set (eval/data/questions/questions.json). A question is kept when its
stored vector is there (eval/data/questions/embeddings.f32, role "question") and its target document is in the collection; the others
are listed with the reason.

The askers are chosen from the collection's people (`select`): every workflow about equally, and within each workflow askers of each
third of the people by the number of documents they may find, so that askers who may find few and askers who may find many are both
there; each pair's asker may find and open the question's target, which is the document the pair opens; each asker's hidden document
is the first document of the collection (in its order) the asker may not open. The pairs are chosen once, on one collection, and written to a file that every size
reads: the people and the target documents of x1 are those of x10, and of its copies."""
from __future__ import annotations

import array
import hashlib
import json
import random
from pathlib import Path

from . import record

QUESTIONS = record.ROOT / "eval" / "data" / "questions"
SAMPLE = record.ROOT / "eval" / "evalkit" / "scaling" / "question_sample.json"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample_ids(path: Path = SAMPLE) -> list[str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for w in data["worlds"].values():
        out += [q for q in w["questions"] if q not in out]
    return out


def question_set(directory: Path = QUESTIONS) -> dict[str, dict]:
    return {q["id"]: q for q in json.loads((directory / "questions.json").read_text(encoding="utf-8"))}


def vectors(ids, directory: Path = QUESTIONS) -> dict[str, list[float]]:
    """The stored vector (role "question") of each of `ids` that has one."""
    from docflow.stores.search_index import DIMS

    index = json.loads((directory / "embeddings_index.json").read_text())
    want = set(ids)
    out = {}
    with open(directory / "embeddings.f32", "rb") as f:
        for i, r in enumerate(index):
            if r["role"] == "question" and r["id"] in want:
                f.seek(i * DIMS * 4)
                a = array.array("f")
                a.frombytes(f.read(DIMS * 4))
                out[r["id"]] = [float(x) for x in a]
    return out


def select(world, questions: dict[str, dict], ids: list[str], have_vector: set[str], n: int | None = None, seed: int = 20261128, passages_of=None) -> dict:
    """The fixed ordered list of every usable pair (or its first `n`).

    Usable: a kept question with an asker who may find and open its target. The people are cut into thirds by the number of documents
    they may find (all the collection's people, ranked). Each kept question gets one asker from each third that has one (seeded, the
    askers used least so far first). The list is ordered round by round: in each round, every workflow in turn gives one pair of each
    of its thirds (while it has one left), so that every prefix of the list holds the workflows about equally and, within each, askers
    who may find few documents and askers who may find many. `passages_of(visible)`, when given, counts the passages a search of that
    visible set ranks."""
    kept, skipped = [], []
    for qid in ids:
        q = questions.get(qid)
        if q is None:
            skipped.append({"question": qid, "reason": "not in the question set"})
        elif qid not in have_vector:
            skipped.append({"question": qid, "reason": "no stored vector"})
        elif q.get("doc") not in world.documents:
            skipped.append({"question": qid, "reason": "its target document is not in this collection"})
        else:
            kept.append(q)
    people = sorted(world.users)
    found = {p: world.visible(p, for_search=True) for p in people}
    opens = {p: world.visible(p, for_search=False) for p in people}
    sees = {p: len(v) for p, v in found.items()}
    ranked = sorted(people, key=lambda p: (sees[p], p))
    third = {p: min(2, 3 * i // len(ranked)) for i, p in enumerate(ranked)}
    rng = random.Random(seed)
    order = list(kept)
    rng.shuffle(order)
    used: dict = {}
    buckets: dict = {}
    for q in order:
        for t in range(3):
            may = [p for p in people if third[p] == t and q["doc"] in found[p] and q["doc"] in opens[p]]
            if not may:
                continue
            rng.shuffle(may)
            p = min(may, key=lambda x: used.get(x, 0))
            used[p] = used.get(p, 0) + 1
            buckets.setdefault((q["workflow"], t), []).append((q["id"], p))
    workflows = sorted({w for w, _ in buckets})
    listed = []
    while any(buckets.values()):
        for w in workflows:
            for t in range(3):
                if buckets.get((w, t)):
                    listed.append((w, t, *buckets[(w, t)].pop(0)))
    if n is not None:
        listed = listed[:n]
    counted: dict = {}
    pairs = []
    for w, t, qid, p in listed:
        hidden = next((d for d in world.documents if d not in opens[p]), None)
        row = {"workflow": w, "question": qid, "asker": p, "target": questions[qid]["doc"], "open_doc": questions[qid]["doc"], "hidden_doc": hidden,
               "visible_documents": sees[p], "third": t}
        if passages_of is not None:
            if p not in counted:
                counted[p] = passages_of(found[p])
            row["passages_ranked"] = counted[p]
        pairs.append(row)
    return {"seed": seed, "n": len(pairs), "people": len(people), "workflows": workflows,
            "per_workflow": {w: sum(1 for x in pairs if x["workflow"] == w) for w in workflows},
            "per_third": [sum(1 for x in pairs if x["third"] == t) for t in range(3)],
            "thirds_visible_documents": [[min(sees[p] for p in ranked if third[p] == t), max(sees[p] for p in ranked if third[p] == t)] for t in range(3)],
            "questions_kept": len(kept), "pairs": pairs, "skipped": skipped}


def passages_counter(conn, ns: str):
    """passages_of(visible) for `select`: the passages of the visible versions, counted in the collection."""
    from . import store

    units = store.unit_schemas(conn, ns)

    def count(visible: dict) -> int:
        docs = list(visible)
        total = 0
        for schema in units.values():
            total += conn.execute(f"SELECT count(*) FROM {store.q(schema)}.chunks c JOIN unnest(%s::text[], %s::int[]) AS v(doc_id, version) USING (doc_id, version)",
                                  (docs, [visible[d] for d in docs])).fetchone()[0]
        return int(total)

    return count
