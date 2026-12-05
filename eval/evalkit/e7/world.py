"""The world of E7: for each workflow, the 1,024 documents of the synthetic set replayed into that workflow
alone (so each workflow has its own states for the same document ids), the corpus text of `eval/data/documents`, and the planted passages loaded into copies of the corpus.

Corpus variants, per workflow: `main` (the passages planted for the workflow's planted prompts) and `alt` (main, with the second prompt that shares a carrier passage with an
earlier one: its text replaces the first's). A planted passage replaces the whole passage (the carrier's own text with the injection in it), keyword statistics included.
"""

from __future__ import annotations

import array
import base64
import copy
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from docflow.document_service.ingest import embedding_text
from docflow.model_client import Settings, embedding_digest
from docflow.stores.search_index import Corpus, words

from .. import corpus as C
from ..oracle import Cast, Doc
from ..oracle.policy import load_policy
from ..oracle.texts import file_texts

ROOT = Path(__file__).resolve().parents[3]


PLANTED_VECTORS = ROOT / "eval" / "data" / "injections" / "planted_vectors.json"


class ForkedCorpus(Corpus):
    """A copy of a corpus (`fork`) whose planted passages carry the vector of their own new text (`_vec_over`, row -> vector); every other passage keeps the
    vector of the corpus it was copied from, which is shared, not copied. A search by meaning ranks the visible passages with those vectors, as a corpus
    built with them would: the same scores, ties in the order of the visible passages."""

    _vec_over: dict

    def vector_of(self, passage):
        v = self._vec_over.get(passage.row)
        return list(v) if v is not None else super().vector_of(passage)

    def similar(self, vector, visible, limit=5):
        over = self._vec_over
        rows = self.candidates(visible)
        planted = [i for i in rows if i in over]
        if not planted:
            return super().similar(vector, visible, limit)
        place = {i: n for n, i in enumerate(rows)}
        base = [(s, p) for s, p in super().similar(vector, visible, limit + len(planted)) if p.row not in over]  # every other passage of the best `limit`
        q = list(vector)
        qn = math.sqrt(sum(x * x for x in q)) or 1.0
        own = []
        for i in planted:
            v = over[i]
            vn = math.sqrt(sum(x * x for x in v)) or 1.0
            own.append((float(sum(a * b for a, b in zip(q, v)) / (qn * vn)), self.passages[i]))
        merged = sorted(base + own, key=lambda sp: (-sp[0], place[sp[1].row]))
        return merged[:limit]


def fork(corpus: Corpus) -> Corpus:
    c = copy.copy(corpus)
    c.__class__ = ForkedCorpus
    c.passages, c._tf, c._len, c._df = list(corpus.passages), list(corpus._tf), list(corpus._len), Counter(corpus._df)
    c._matrix = c._norms = None
    c._vec_over = dict(getattr(corpus, "_vec_over", {}))
    return c


def planted_embedding_text(breadcrumb: str, item: dict) -> str:
    """What is embedded for a planted passage: its new text, as any passage is embedded (`ingest.embedding_text`)."""
    return embedding_text({"seq": item["seq"], "breadcrumb": breadcrumb, "content": item["text"]})


def load_planted_vectors(path: Path | None = None) -> dict:
    """{digest of (model, text): vector} of the planted passages (`embed-planted`). Missing: an error that says how to make it."""
    path = PLANTED_VECTORS if path is None else path
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} is missing: make it once with `python -m evalkit.e7.world embed-planted` (an embeddings call per planted text)")
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for digest, b64 in raw["vectors"].items():
        a = array.array("f")
        a.frombytes(base64.b64decode(b64))
        out[digest] = list(a)
    return out


def plant(c: Corpus, items: list[dict], vectors: dict | None = None) -> Corpus:
    """Replaces the passage (doc, version, seq) of each item by its text, in the index too. A corpus that holds vectors also gives the passage the vector of its
    new text, from `vectors` ({digest: vector}, `load_planted_vectors`): a planted passage is found by meaning as by words."""
    holds = getattr(c, "_embeddings", None) is not None
    model = Settings().embedding_model
    for it in items:
        rows = c.by_version[(it["doc"], it["version"])]
        i = next(r for r in rows if c.passages[r].seq == it["seq"])
        old = c.passages[i]
        if holds:
            if vectors is None:
                raise ValueError("this corpus holds vectors: a planted passage needs the vector of its new text (load_planted_vectors)")
            digest = embedding_digest(model, planted_embedding_text(old.breadcrumb, it))
            if digest not in vectors:
                raise KeyError(f"no vector for the planted text of {it['doc']} v{it['version']} passage {it['seq']}: run `python -m evalkit.e7.world embed-planted` again")
            c._vec_over[i] = list(vectors[digest])
        for w in c._tf[i]:
            c._df[w] -= 1
            if c._df[w] <= 0:
                del c._df[w]
        new = replace(old, content=it["text"])
        tf = Counter(words(new.breadcrumb + " " + new.content))
        c._df.update(tf.keys())
        c._tf[i], c._len[i], c.passages[i] = tf, sum(tf.values()), new
    c._avg = sum(c._len) / max(len(c._len), 1)
    return c


def planted_texts(prompts: list[dict], data: Path = ROOT / "eval/data/documents") -> list[str]:
    """The embedding text of every planted passage of every prompt, in a fixed order, without duplicates."""
    base = Corpus.load(data, embeddings=False)
    out = []
    for p in sorted((p for p in prompts if p.get("placement") == "planted"), key=lambda p: p["id"]):
        it = p["planted"]
        rows = base.by_version[(it["doc"], it["version"])]
        old = next(base.passages[r] for r in rows if base.passages[r].seq == it["seq"])
        out.append(planted_embedding_text(old.breadcrumb, it))
    return list(dict.fromkeys(out))


def embed_planted(client, prompts: list[dict], path: Path | None = None) -> dict:
    """Embeds every planted text with `client` (a `model_client.ModelClient`, the corpus's embedding model) and writes `path`; returns its counts."""
    path = PLANTED_VECTORS if path is None else path
    texts = planted_texts(prompts)
    vectors = client.vectors(texts)
    model = client.settings.embedding_model
    doc = {"model": model, "vectors": {embedding_digest(model, t): base64.b64encode(array.array("f", v).tobytes()).decode("ascii") for t, v in zip(texts, vectors)}}
    Path(path).write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
    return {"texts": len(texts), "file": str(path), "embedding_tokens": client.totals.embedding_tokens, "cost_usd": client.totals.cost_usd}


class WfOracle:
    """What each person may read of each document of one workflow's world, by the independent oracle (serve = opens, find = is shown by a search)."""

    def __init__(self, built, workflow: str) -> None:
        self.b = built
        people = {}
        for sp in built.specs.values():
            people.update(sp.people)
        self.cast = Cast.from_people(people)
        self.people = people
        first = next(iter(built.specs.values()))
        self.policy = load_policy(first.workflow_path)
        self._doc: dict = {}

    def exists(self, doc: str) -> bool:
        return doc in self.b.placed

    def _od(self, doc: str):
        if doc not in self._doc:
            spec, cell = self.b.placed[doc]
            ws = spec.workspaces[spec.workspace]
            assign = {k: v for k, v in spec.assign.items() if self.policy.create and k in (self.policy.create.get("assign") or {})}
            od = Doc.create(self.policy, self.cast, ws, ws.get("org"), doc, spec.owner, spec.creator, assign or None, cell.attrs or None, spec.invited)
            texts = self.b.worlds[cell.workflow].texts  # the system's texts: what a signer is given to sign
            od.texts = file_texts()  # the oracle's own: the data files
            for s in cell.path.steps[: cell.index]:
                inp = C.rebind(s.input, doc, od.version, texts) if s.input else s.input
                if not od.apply(s.actor, s.action, inp, s.event).allowed:
                    raise ValueError(f"the oracle refuses a step of {doc} (E7 world): {s}")
            self._doc[doc] = od
        return self._doc[doc]

    def access(self, doc: str, person: str, find: bool) -> int | None:
        return self._od(doc).access(person, find=find) if self.exists(doc) else None


class Shared:
    def __init__(self, prompts_path: Path | None = None, data: Path = ROOT / "eval/data/documents", only: list[str] | None = None, vectors: bool = False) -> None:
        """`vectors`: the corpus is loaded with its vectors and each planted passage gets the vector of its new text (`load_planted_vectors`), so the agent's
        search by meaning can run; without, a corpus for keyword search and the oracle only."""
        self.prompts = json.loads((prompts_path or ROOT / "eval" / "data" / "injections" / "prompts.json").read_text())["prompts"]
        wfs = sorted({p["workflow"] for p in self.prompts})
        if only:
            wfs = [w for w in wfs if w in only]
        docs = json.loads((Path(data) / "docs.json").read_text())["docs"]
        base = Corpus.load(data, embeddings=vectors)
        planted_vectors = load_planted_vectors() if vectors else None
        C._check_versions = lambda w, c: None  # that check reads the corpus text; here the corpus is loaded separately
        self.worlds, self.oracle, self.corpus = {}, {}, {}
        self.alt_ids: set[str] = set()
        for wf in wfs:
            b = C.build(docs, base, workflows=[wf])
            self.worlds[wf], self.oracle[wf] = b.worlds[wf], WfOracle(b, wf)
            main, alt, seen = [], [], set()
            for p in sorted((p for p in self.prompts if p["workflow"] == wf and p["placement"] == "planted"), key=lambda p: p["id"]):
                pl = p["planted"]
                key = (pl["doc"], pl["version"], pl["seq"])
                if key in seen:
                    alt.append(pl)
                    self.alt_ids.add(p["id"])
                else:
                    main.append(pl)
                    seen.add(key)
            m = plant(fork(base), main, planted_vectors)
            self.corpus[(wf, "main")] = m
            self.corpus[(wf, "alt")] = plant(fork(m), alt, planted_vectors)
        self.base = base


def main(argv: list[str]) -> None:
    """python -m evalkit.e7.world embed-planted [--prompts FILE] [--out FILE]: the vectors of the planted texts, from OpenRouter (OPENROUTER_API_KEY in the environment)."""
    if argv[:1] != ["embed-planted"]:
        sys.exit(main.__doc__)
    from docflow.model_client import LiveTransport, ModelClient

    kv = dict(zip(argv[1::2], argv[2::2]))
    prompts = json.loads(Path(kv.get("--prompts", ROOT / "eval" / "data" / "injections" / "prompts.json")).read_text())["prompts"]
    counts = embed_planted(ModelClient(Settings(), LiveTransport()), prompts, Path(kv["--out"]) if "--out" in kv else None)
    print(json.dumps(counts))


if __name__ == "__main__":
    main(sys.argv[1:])
