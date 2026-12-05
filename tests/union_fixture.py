"""Small source worlds and a generated pool for the union tests, made deterministically with no model calls.

Each source world is the world of one scenario (scenarios/<workflow>.yml, run by docflow.support.scenario.Runner: real workflows,
real histories), its people, units, workspaces and documents renamed with a tag of the world (`<tag>.<person>`, `<tag>.<unit>`,
`<tag>-<document>`), so two worlds share nothing but `aud`, a person added to every world in the same form (organization O1, unit U0,
which holds no document)). Each world document
gets two passages per version up to its current one, with seeded vectors of growth.DIMS. The pool (`write_pool`) is a real pool in
growth.Pool's format: for every template, k_max - 1 + SPARE documents of its type, language, unit, versions and topic key, seeded
from another document, two passages per version, seeded vectors."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from docflow import Machine
from docflow.stores.documents import Document, UNSET
from docflow.stores.search_index import Passage
from docflow.stores.state_history import Timeline
from docflow.stores.workflow_definitions import _Loader
from docflow.stores.world import World
from docflow.support import scenario
from evalkit.scaling import growth

ROOT = Path(__file__).parent.parent
SCENARIOS = {"c1": "card1_policy_analysis_simple", "c2": "card2_policy_analysis_individual", "c5": "card5_policy_analysis_sensitive",
             "c7": "card7_official_document", "tm": "policy_analysis_team_single", "rg": "regulation_single"}
SHARED = "aud"
SPARE = 1  # pool documents beyond what the allocation needs, per template


def _run(workflow: str) -> World:
    sc = yaml.load((ROOT / "scenarios" / f"{workflow}.yml").read_text(), Loader=_Loader)
    runner = scenario.Runner(sc, ROOT / "workflows")
    runner.run()
    return runner.world


def _entry(e: tuple, pm, doc_id: str) -> tuple:
    if e[0] == "evidence" and "digest" in e[3]:  # a signature names the digest of the renamed document's text of that version
        from docflow.stores.repository import version_digest
        return ("evidence", e[1], pm(e[2]), {**e[3], "digest": version_digest([p.content for p in _passages(doc_id, e[3]["version"])])})
    if e[0] == "given":
        return ("given", e[1], pm(e[2]))
    if e[0] == "assigned":
        return ("assigned", e[1], tuple(pm(x) for x in e[2]))
    if e[0] == "evidence":
        return ("evidence", e[1], pm(e[2]), e[3])
    return e


def renamed(src: World, tag: str) -> World:
    """A copy of `src` with every person, workspace and document id tagged, the shared person added, and nothing else changed."""
    pm = lambda p: p if p is None or str(p).startswith("event:") else f"{tag}.{p}"  # noqa: E731
    um = lambda u: None if u is None else f"{tag}.{u}"  # noqa: E731
    w = World({n: src.workflows[n] for n in src.workflows})
    w.set_release_rights(release_by="anyone", approve_by="anyone")
    for o in sorted(src.orgs):
        w.add_org(o)
    w.add_org("O1")
    for p, u in src.users.items():
        w.add_user(pm(p), u.org, u.groups, u.org_admin, um(u.unit), u.positions, u.attrs)
    w.add_user(SHARED, "O1", unit="U0")
    for k, ws in src.workspaces.items():
        w.add_workspace(f"{tag}-{k}", ws.org, {pm(p): r for p, r in ws.members.items()}, ws.group_roles)
    for d, doc in src.documents.items():
        tl = Timeline(doc.timeline.machine, tuple(_entry(e, pm, f"{tag}-{d}") for e in doc.timeline.entries))
        unit = doc.unit if doc.unit is not UNSET else src.unit_of(doc)
        w.documents[f"{tag}-{d}"] = Document(f"{tag}-{d}", f"{tag}-{doc.workspace}", pm(doc.owner), doc.workflow, tl,
                                             {pm(p) for p in doc.invited}, list(doc.shas), [pm(a) for a in doc.actors], um(unit))
    w.texts = lambda doc_id, version: [p.content for p in _passages(doc_id, version)] if doc_id in w.documents else None
    return w


def _passages(doc_id: str, version: int, row: int = 0) -> list[Passage]:
    return [Passage(doc_id, version, s, (0, 0), f"{doc_id} part {s}", f"fiscal text {doc_id} version {version} passage {s} " + "word " * (s + 1), row + s)
            for s in range(2)]


class Source:
    """A source world as strong_filter and the union read it (E5World's attributes): the world, its documents (`base`), its corpus,
    its rows (document, version, row) and their vectors; no question pairs."""

    def __init__(self, name: str, world: World, seed: int):
        self.name, self.world, self.base = name, world, dict(world.documents)
        ps = []
        for d, doc in self.base.items():
            for v in range(1, doc.timeline.version + 1):
                ps += _passages(d, v, len(ps))
        self.corpus = _Corpus(ps)
        self.rows = [(p.doc, p.version, p.row) for p in ps]
        x = np.random.default_rng(seed).standard_normal((len(ps), growth.DIMS)).astype(np.float32)
        self.vectors = x / np.linalg.norm(x, axis=1, keepdims=True)
        self.pairs, self.pairs_total, self.sample = [], 0, {"questions": []}

    def visible_base(self):
        return []

    def question_vector(self, q):
        raise AssertionError("no pairs")


class _Corpus:
    def __init__(self, ps):
        self.by = {}
        for p in ps:
            self.by.setdefault((p.doc, p.version), []).append(p)

    def passages_of(self, d, v):
        return list(self.by.get((d, v), []))


def worlds() -> dict:
    """The source worlds, in a fixed order, as {name: Source}."""
    return {name: Source(name, renamed(_run(wf), tag), seed=i + 1) for i, (tag, wf) in enumerate(SCENARIOS.items()) for name in [wf]}


def meta(ws: dict) -> dict:
    """The corpus metadata of every world document (strong_filter.document_meta's form): a policy analysis per document of a policy
    workflow, a regulation per document of the regulation workflow."""
    out = {}
    for w in ws.values():
        for d, doc in w.base.items():
            if doc.workflow == "regulation_single":
                out[d] = ("regulation", "id", "regulation", "Tata cara pengelolaan kas", "fiskal")
            else:
                out[d] = ("policy_analysis", "id", "analysis", "Reformasi belanja daerah", "pajak")
    return out


def write_pool(root: Path, templates: dict, k_max: int) -> growth.Pool:
    """A real pool in growth.Pool's format serving `templates` ({world: {document id: template}}) up to x k_max."""
    root.mkdir(parents=True, exist_ok=True)
    docs, chunks = [], []
    for w in sorted(templates):
        for d in sorted(templates[w]):
            typ, lang, v, unit, topic = templates[w][d]
            for _ in range(k_max - 1 + SPARE):
                pid = f"g-{len(docs):06d}"
                docs.append({"id": pid, "type": typ, "lang": lang, "unit": str(unit), "versions": v, "domain": "d", "topic": list(topic),
                             "seed": f"corpus-{len(docs)}"})
                chunks += [{"doc": pid, "version": n, "seq": s, "content": f"generated {pid} version {n} passage {s} anggaran",
                            "breadcrumb": f"{pid} part {s}"} for n in range(1, v + 1) for s in range(2)]
    (root / "docs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in docs), encoding="utf-8")
    with gzip.open(root / "chunks.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write("".join(json.dumps(x) + "\n" for x in chunks))
    x = np.random.default_rng(11).standard_normal((len(chunks), growth.DIMS)).astype("<f4")
    (x / np.linalg.norm(x, axis=1, keepdims=True)).astype("<f4").tofile(root / "embeddings.f32")
    files = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in growth.POOL_FILES}
    (root / "MANIFEST.json").write_text(json.dumps({"files": files, "model": "fixture", "embedding_model": growth.WORLD_EMBEDDING_MODEL,
                                                    "dims": growth.DIMS, "k_max": k_max}), encoding="utf-8")
    return growth.Pool(root)


def pool_for(root: Path, ws: dict, k_max: int) -> growth.Pool:
    from evalkit.scaling import strong_filter as S
    return write_pool(root, S.templates_of(ws, S.unit_ids(ws), meta(ws)), k_max)
