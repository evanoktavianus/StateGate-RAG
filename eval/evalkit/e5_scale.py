"""E5 at every repository size: the same program, questions, gold answers, search modes and measures as `retrieval_utility`, on the
original corpus (x0) and on the corpus grown with generated documents (x1 .. x10). This module holds what the sizes add to the program:

  the growth hook    `--growth k` reads the grown repository through one loader (`LOADER`, a function of the size and the E5 setup `G`
                     that returns a `Grown`). `load_union` builds it from the generated pool (`$STATEGATE_GENERATED_POOL`) with the allocation of the union
                     snapshots and the filtered-search study. At x0 nothing is loaded and nothing changes.
  the oracle check   `--oracle-check` (access control only): every passage that a search of the access-controlled arm returns (the word,
                     meaning and fused lists, in full) must belong to a (document, version) that the independent oracle lets the asker
                     find. The oracle is built from the placement cells as the concurrency rig builds it (`concurrency.rig.OracleWorld`:
                     each document carried to its cell by the steps of its path, through the oracle's own interpreter), and from the
                     table of `tests/oracle_regulation.py` for the regulations. At a size x k each generated document has an oracle
                     document of its own, not the engine's `readable_at`: a working document is created and carried through the steps
                     of its cell (`Grown.cell_of`) by the oracle's interpreter under its own id, its signatures checked against its own
                     text file (`Grown.oracle_texts`); a generated regulation is read from the table with its template's regulation
                     (organization, unit, state). The oracle's visible set is computed
                     once per distinct asker (world, person), before the searches. The run stops, and no result is written, on any
                     passage outside the oracle's set, and also when the engine's visible set of an asker differs from the oracle's.
  the visible share  per asker, the share of the world's original documents and the share of its generated documents that the asker
                     may read (the engine's view). The generated documents take their readers from their templates, so the two shares
                     should be close: a gap over 5 points stops the run.

    python -m evalkit.e5_scale --parity STORED.json NEW.json     # row-by-row comparison of two result files (stored fields only)

What the absolute recall of a grown size measures: the original answer document among growing distractors.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGULATION_WORLD = "regulation_single"
SHARE_GAP_POINTS = 5.0
SHOWN = 20  # problems listed in full in a stop report; the count covers all
RECALL_LABEL = "the original answer document among growing distractors"


class Stop(Exception):
    """A check of the run failed: the run stops and writes no result. `report` says what was checked and what failed."""

    def __init__(self, what: str, report: dict) -> None:
        super().__init__(what)
        self.report = {"stop": what, **report}


# --- the growth hook ------------------------------------------------------------------------------------------------------------


@dataclass
class Grown:
    """The repository at size x k as E5 reads it.

    syn_corpus   every passage of the original working-document corpus (the same rows, texts and vectors) followed by the passages of
                 every generated document of the working-document worlds, with their vectors
    reg_corpus   the same for the regulation corpus and the generated regulations
    siblings     {world name: [scaling.growth.Sibling]}: the world names are the workflows of the E5 worlds and "regulation_single";
                 a sibling id is "<template id>+<j>", its versions are 1 .. its template's current version
    digest       scaling.growth.allocation_digest of the allocation the siblings come from
    """

    k: int
    syn_corpus: object
    reg_corpus: object
    siblings: dict
    digest: str
    oracle_texts: object = None  # (document id, version) -> its passage texts in order, from the generated document's own text file (not the index), or None
    cell_of: object = None       # sibling -> (spec, cell) the oracle replays for it; None: its template's placement (`Built.placed`), until the manifest of the generated documents names one
    pool: object = None          # the generated pool (scaling.growth.Pool) and the templates {world: {document id: template}} the allocation was made from: only the substitution control reads them
    templates: object = None
    _ids: dict = field(default_factory=dict, repr=False)

    def generated(self, world: str) -> set[str]:
        if world not in self._ids:
            self._ids[world] = {s.id for s in self.siblings.get(world, [])}
        return self._ids[world]

    def readable(self, world: str, vis: dict) -> dict:
        """The asker's view in the grown world: their readable versions and, for each generated document whose template they may read,
        the same version under the generated document's id (`scaling.growth.readable_at`)."""
        from .scaling import growth
        return growth.readable_at(vis, self.siblings.get(world, []))


POOL_ENV = "STATEGATE_GENERATED_POOL"  # the folder of the generated pool (growth.Pool: MANIFEST.json, docs.jsonl, chunks.jsonl.gz, embeddings.f32); default growth.POOL_DIR


def pool_path() -> Path:
    from .scaling import growth
    return Path(os.environ.get(POOL_ENV) or growth.POOL_DIR)


def load_union(k: int, G: dict) -> Grown:
    """The grown repository of size x k, from the generated pool (`$STATEGATE_GENERATED_POOL`, MANIFEST checked by growth.Pool).

    The allocation is the union snapshots' and the filtered-search study's (scaling.union.allocation: strong_filter's templates of every
    world, one growth.siblings_all over all of them, checked by strong_filter.check_siblings; its digest is growth.allocation_digest):
    the E5 worlds (the working-document worlds of G["syn"][0] and the regulation world G["reg"][0]) stand in the place of the study's
    E5World objects, with the same documents and units. The corpora are scaling.union.grown_corpus: the original passages first and
    unchanged, then each sibling's versions 1 .. its template's current version, under the sibling id, with the pool's text and vectors.
    x1 holds no generated document and no digest; its pool and templates are opened only for the substitution control."""
    from types import SimpleNamespace
    from .scaling import growth, strong_filter as S, union as UN
    syn, reg = G["syn"][1], G["reg"][1]
    if k == 1 and not G.get("pool_needed"):
        return Grown(1, syn, reg, {}, None)
    pool = growth.Pool(pool_path())
    worlds = {n: SimpleNamespace(base=dict(w.documents), world=w) for n, w in G["syn"][0].items()}
    worlds[REGULATION_WORLD] = SimpleNamespace(base=dict(G["reg"][0].documents), world=G["reg"][0])
    sibs, digest, templates = UN.allocation(worlds, pool, k)
    if not templates:
        templates = S.templates_of(worlds, S.unit_ids(worlds))
    reg_sibs = sibs.get(REGULATION_WORLD, [])
    syn_sibs = [x for n, xs in sorted(sibs.items()) if n != REGULATION_WORLD for x in xs]
    own = {x.id: x for xs in sibs.values() for x in xs}

    def oracle_texts(doc: str, version: int):
        """The generated document's own text, from the pool's file (not the grown index)."""
        x = own.get(doc)
        if x is None or not 1 <= version <= x.versions:
            return None
        return [content for _, content in pool.texts(pool.rows_of(x.pool_doc, version))]

    return Grown(k, UN.grown_corpus(syn, syn_sibs, pool) if syn_sibs else syn, UN.grown_corpus(reg, reg_sibs, pool) if reg_sibs else reg,
                 sibs, digest, oracle_texts=oracle_texts if sibs else None, pool=pool, templates=templates)


LOADER = load_union


def grow(G: dict, k: int) -> None:
    """Put the repository of size x k in place of the original one in the E5 setup `G` (x0: nothing changes). Checks what the loader
    gives: its size, the original passages unchanged in both corpora, every generated version present, the vectors complete."""
    if k == 0:
        return
    if k < 0:
        raise ValueError(f"--growth {k}: a size is 0 or more")
    g = LOADER(k, G)
    if g.k != k:
        raise ValueError(f"the loader gave size x{g.k} for --growth {k}")
    from .retrieval_utility import check_vectors
    for name, old, new in (("working documents", G["syn"][1], g.syn_corpus), ("regulations", G["reg"][1], g.reg_corpus)):
        check_vectors(new, f"the grown {name}")
        for key, rows in old.by_version.items():
            got = new.by_version.get(key)
            if got is None or [new.passages[i].content for i in got] != [old.passages[i].content for i in rows]:
                raise ValueError(f"the grown {name} does not hold {key} of the original corpus unchanged")
    worlds = {**G["syn"][0], REGULATION_WORLD: G["reg"][0]}
    for w, sibs in g.siblings.items():
        if w not in worlds:
            raise ValueError(f"the loader gave siblings of {w!r}, which is not an E5 world")
        corpus = g.reg_corpus if w == REGULATION_WORLD else g.syn_corpus
        for s in sibs:
            if s.id in worlds[w].documents:
                raise ValueError(f"sibling id {s.id!r} is a document of {w}")
            if s.template not in worlds[w].documents:
                raise ValueError(f"sibling {s.id!r}: its template {s.template!r} is not a document of {w}")
            missing = [v for v in range(1, s.versions + 1) if not corpus.by_version.get((s.id, v))]
            if missing:
                raise ValueError(f"sibling {s.id!r}: versions {missing} have no passage in the grown corpus")
    G["syn"] = (G["syn"][0], g.syn_corpus, G["syn"][2])
    G["reg"] = (G["reg"][0], g.reg_corpus, G["reg"][2])
    G["growth"] = g


def view(G: dict, world: str, vis: dict) -> dict:
    """The asker's view at the run's size: `vis` at x0, with the generated documents of the world added at x k."""
    g = G.get("growth")
    return g.readable(world, vis) if g is not None else vis


# --- the oracle -------------------------------------------------------------------------------------------------------------------


def _oracle_regulation():
    spec = importlib.util.spec_from_file_location("oracle_regulation", ROOT / "tests" / "oracle_regulation.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Oracle:
    """What the independent oracle lets each person find, per E5 world, at the run's size; the worlds of the working documents and the
    oracle documents of the generated ones are built on first use."""

    def __init__(self, G: dict) -> None:
        self.G = G
        self._worlds: dict = {}
        self._policies: dict = {}
        self._gen: dict = {}
        self._regm = _oracle_regulation()
        versions: dict[str, int] = {}
        for d in G["reg_docs"]:
            if d["kind"] == "text":
                versions[d["doc"]] = max(versions.get(d["doc"], 0), d["version"])
        self._reg = self._regm.visible(G["reg_plan"], versions)
        self._reg_users = self._regm.users(G["reg_plan"])
        self._regs = {r["id"]: r for r in G["reg_plan"]["regulations"]}

    def _world(self, wf: str):
        if wf not in self._worlds:
            from .concurrency.rig import OracleWorld, people_of
            from .concurrency.source import E5Source
            if "rows" not in self.G:  # the manifest rows of every placed document, made once (the concurrency source's, as the rig reads them)
                self.G["rows"] = E5Source(None, None, None)._make_rows(self.G["built"])
            rows = [r for r in self.G["rows"] if r["workflow"] == wf]
            self._worlds[wf] = OracleWorld.from_manifest(rows, people_of(self.G["syn"][0][wf]))
        return self._worlds[wf]

    def _generated_doc(self, wf: str, s):
        """The oracle document of a generated working document: created under its own id from the placement of its cell and carried
        through the cell's steps by the oracle's interpreter; a signature binds to the digest of its own text (the system's texts are the
        grown index's, the oracle's its own text file)."""
        key = (wf, s.id)
        if key not in self._gen:
            from . import corpus as C
            from .oracle import Doc
            from .oracle.policy import load_policy
            g = self.G["growth"]
            if g.oracle_texts is None:
                raise ValueError("the grown repository gives no texts of the generated documents for the oracle (Grown.oracle_texts)")
            ow = self._world(wf)
            if wf not in self._policies:
                self._policies[wf] = load_policy(ow.policy_paths[wf])
            policy = self._policies[wf]
            spec, cell = g.cell_of(s) if g.cell_of is not None else self.G["built"].placed[s.template]
            ws = spec.workspaces[spec.workspace]
            create = {k: v for k, v in spec.assign.items() if policy.create and k in (policy.create.get("assign") or {})}
            od = Doc.create(policy, ow.cast, ws, ws.get("org"), s.id, spec.owner, spec.creator, create or None, cell.attrs or None, spec.invited)
            od.texts = g.oracle_texts
            index = g.syn_corpus

            def system(doc_id, version):
                found = [p.content for p in index.passages_of(doc_id, version)]
                return found or None

            for st in cell.path.steps[: cell.index]:
                if not od.apply(st.actor, st.action, C.rebind(st.input, s.id, od.version, system), st.event).allowed:
                    raise ValueError(f"the oracle refuses a step of the generated document {s.id}: {st}")
            if od.version != s.versions:
                raise ValueError(f"the generated document {s.id} reaches version {od.version} in the oracle, its grown versions are 1 .. {s.versions}")
            self._gen[key] = od
        return self._gen[key]

    def _generated(self, world: str, person: str) -> dict[str, int]:
        g = self.G.get("growth")
        if g is None:
            return {}
        out = {}
        if world == REGULATION_WORLD:
            u = self._reg_users.get(person)
            for s in g.siblings.get(world, []):
                reg = self._regs[s.template.rsplit("/", 1)[0]]
                if u is not None and self._regm.relation(u, reg) in self._regm.TABLE[reg["state"]]:
                    out[s.id] = s.versions  # the table serves the latest version, as for the regulation's own text
            return out
        for s in g.siblings.get(world, []):
            v = self._generated_doc(world, s).access(person, find=True)
            if v is not None:
                out[s.id] = v
        return out

    def visible(self, world: str, person: str) -> dict[str, int]:
        """{document: version} the person finds in the world, at the run's size."""
        base = dict(self._reg.get(person, {})) if world == REGULATION_WORLD else self._world(world).visible(person, find=True)
        return {**base, **self._generated(world, person)}


def distinct_askers(G: dict, ids: list[int], askers) -> list[tuple[str, str]]:
    """Every (world, person) that asks a scored question of `ids`, in first-asked order."""
    seen: dict = {}
    for i in ids:
        q = G["questions"][i]
        if q["kind"] == "status":
            continue
        for _cat, user, _world, _corpus in askers(q):
            seen.setdefault((q["workflow"], user), None)
    return list(seen)


def engine_view(G: dict, world: str, person: str) -> dict:
    w = G["reg"][0] if world == REGULATION_WORLD else G["syn"][0][world]
    return view(G, world, w.visible(person, for_search=True))


def oracle_sets(G: dict, pairs: list[tuple[str, str]], oracle: Oracle | None = None, stop: bool = True) -> tuple[dict, dict]:
    """({(world, person): the oracle's visible set at the run's size}, a report), each set computed once. Stops when the engine's view of
    an asker differs from the oracle's; with `stop` False the differences are in the report instead (a run whose scope is the oracle's)."""
    oracle = oracle or Oracle(G)
    sets, differ = {}, []
    for world, person in pairs:
        o = oracle.visible(world, person)  # at x k with its own oracle documents of the generated ones, not the engine's readable_at
        sets[(world, person)] = o
        e = engine_view(G, world, person)
        if e != o:
            only_e = sorted(set(e.items()) - set(o.items()))
            only_o = sorted(set(o.items()) - set(e.items()))
            differ.append({"world": world, "person": person, "engine_only": only_e[:SHOWN], "oracle_only": only_o[:SHOWN], "n_engine_only": len(only_e), "n_oracle_only": len(only_o)})
    report = {"askers": len(pairs), "askers_engine_equals_oracle": len(pairs) - len(differ)}
    if differ and stop:
        raise Stop("the engine's visible set differs from the oracle's", {**report, "askers_differing": len(differ), "differences": differ[:SHOWN]})
    if differ:
        report = {**report, "askers_differing": len(differ), "differences": differ[:SHOWN]}
    return sets, report


class Checker:
    """Counts the results checked against the oracle's sets and keeps those outside them. One per worker process."""

    def __init__(self, sets: dict) -> None:
        self.sets, self.checked, self.outside = sets, 0, []

    def __call__(self, q: dict, user: str, lists: dict) -> None:
        o = self.sets[(q["workflow"], user)]
        for name, hits in lists.items():
            for _score, p in hits:
                self.checked += 1
                if o.get(p.doc) != p.version:
                    self.outside.append({"question": q["id"], "person": user, "list": name, "doc": p.doc, "version": p.version, "oracle_version": o.get(p.doc)})


def verdict(checked: int, outside: list[dict], report: dict) -> dict:
    """The oracle check of a run: raises Stop on any result outside the oracle's set, with the count of results checked."""
    out = {**report, "results_checked": checked, "results_outside": len(outside)}
    if outside:
        raise Stop("a result of the access-controlled arm lies outside the oracle's visible set", {**out, "outside": outside[:SHOWN]})
    if checked == 0:
        raise Stop("the oracle check saw no result", out)
    return out


# --- the substitution control ---------------------------------------------------------------------------------------------------------


class Substitution:
    """The substitution control of E5 at size x k (`retrieval_utility --substitution`), by the shared module `scaling.substitution` and its rules.

    Arm X is the run as it is; arm Y is the same run in which, for each asker, every original document the asker may read no version of is
    replaced by its sibling 1 (`SB.substituted`, then `SB.check`: the replacement has its template's version count, no readable document is
    replaced, and the asker reads the same passages, with the same vectors, in X and in Y). The sibling stands in the asker's scope in
    place of the original, with versions 1 .. its template's current version. A sibling 1 that the asker may not read and that is already
    in the grown repository (x2 and up) is the replacement itself, so it is not counted twice; the other generated documents stay. The
    access-controlled arm never scores a document the asker may not read, so its scope is the same in X and in Y.

    At x1 the repository holds no generated document: the sibling-1 passages the control needs are added to the corpora (texts and vectors from
    the pool), and every scope of arm Y is made without them, so a run of arm Y gives the same rows for what the asker reads."""

    def __init__(self, G: dict) -> None:
        from .scaling import substitution as SB
        g = G.get("growth")
        if g is None or g.pool is None or g.templates is None:
            raise Stop("the substitution control needs the grown repository with its pool and templates (Grown.pool, Grown.templates); run it with --growth k", {})
        self.SB, self.G, self.g = SB, G, g
        self.first = SB.first_siblings(g.templates, g.pool)
        self.versions = {d: t[2] for ws in g.templates.values() for d, t in ws.items()}
        self.added: set = set()
        for corpus in (G["syn"][1], G["reg"][1]):
            self._ensure(corpus)
        self.per_asker: dict = {}

    def _ensure(self, corpus) -> None:
        """Every sibling 1 whose template is a document of the corpus has all its versions in the corpus (those missing are added, and remembered)."""
        have = {d for d, _ in corpus.by_version}
        for template, s in self.first.items():
            if template not in have:
                continue
            for v in range(1, s.versions + 1):
                if corpus.by_version.get((s.id, v)):
                    continue
                rows = self.g.pool.rows_of(s.pool_doc, v)
                texts = self.g.pool.texts(rows)
                corpus.add_passages(s.id, v, [(seq, (0, 0), crumb, text) for seq, (crumb, text) in enumerate(texts)], [list(x) for x in self.g.pool.vectors(rows)])
                self.added.add(s.id)

    def prepare(self, pairs: list[tuple[str, str]]) -> dict:
        """Arm Y for each distinct asker, once, before the workers fork; stops (Stop) on any substitution that fails the module's check."""
        import numpy as np
        first_version: dict = {}
        for corpus in (self.G["syn"][1], self.G["reg"][1]):
            for d, v in corpus.by_version:
                first_version[(id(corpus), d)] = min(v, first_version.get((id(corpus), d), v))
        for world, person in pairs:
            corpus = self.G["reg"][1] if world == REGULATION_WORLD else self.G["syn"][1]
            readable = engine_view(self.G, world, person)
            docs = [d for d, _ in corpus.by_version if d not in self.added]
            originals = [d for d in self.SB.hidden(docs, readable) if d in self.first]
            rows, vecs = [], []
            for d, v in readable.items():
                for i in corpus.by_version.get((d, v), ()):
                    rows.append((d, v))
                    vecs.append(corpus.vector_of(corpus.passages[i]))
            for d in originals:  # X's passage of each hidden original that stands in place of the document (its first passage)
                v = first_version[(id(corpus), d)]
                rows.append((d, v))
                vecs.append(corpus.vector_of(corpus.passages[corpus.by_version[(d, v)][0]]))
            vecs = np.asarray(vecs, dtype=np.float32).reshape(len(rows), -1)
            try:
                rows_y, vecs_y, used = self.SB.substituted(rows, vecs, readable, self.first, self.g.pool)
                read = self.SB.check(rows, vecs, rows_y, vecs_y, readable, used, self.versions)
            except self.SB.SubstitutionError as e:
                raise Stop(f"substitution: {world} / {person}: {e}", {"world": world, "person": person}) from e
            self.per_asker[(world, person)] = {"replaced": originals, "used": used, "readable_passages": read}
        return self.summary()

    def summary(self) -> dict:
        v = self.per_asker.values()
        return {"module": "evalkit.scaling.substitution", "askers": len(self.per_asker), "replaced_documents": sum(len(a["replaced"]) for a in v),
                "readable_passages_checked": sum(a["readable_passages"] for a in v), "sibling_passages_added_at_x1": len(self.added)}

    def scope(self, corpus, world: str, person: str, scope):
        """Arm Y's scope for an asker from arm X's: `scope` is a dict of versions or has `items()`. A scope with nothing to replace is returned as it is."""
        a = self.per_asker[(world, person)]
        if not a["replaced"] and not self.added:
            return scope
        drop = set(a["replaced"]) | {s.id for s in a["used"]}
        pairs = [(d, v) for d, v in scope.items() if d not in drop and d not in self.added]
        newest = isinstance(scope, dict)
        for s in a["used"]:
            if newest:
                pairs.append((s.id, s.versions))
            else:
                pairs += [(s.id, v) for v in range(1, s.versions + 1)]
        return dict(pairs) if newest else Pairs(pairs)


class Pairs:
    """A scope of (document, version) pairs, read through `items()` as the search reads a dict of versions."""

    def __init__(self, pairs: list) -> None:
        self._pairs = pairs

    def items(self):
        return self._pairs


# --- the island check ----------------------------------------------------------------------------------------------------------------
#
# Do the generated documents enter the neighbourhood of the real questions? A run whose generated passages never reach the top 10 (an "island") is a
# strange result and a cause hunt, never wording. The measure is like for like (the L8 logic), per size, arm, mode and question form:
#     r(k) = (generated share of the top k / generated share of the passages the asker may see) / (real non-gold share of the top k / real non-gold share of the passages the asker may see)
# "real" is an original document, "non-gold" is a document other than the question's own. r is reported at k = 1, 5 and 10 (n/a where a denominator is 0, as at x0, where no generated document exists).
# STOP (fixed in advance, not tuned): r(10) < ISLAND_R_MIN (this covers "never appears", r = 0), or the generated top-10 share at the largest size is not above the one at the smallest
# (e5_by_size, across sizes). A passage is generated when its document id holds MARK, as in strong_filter.
ISLAND_KS = (1, 5, 10)
ISLAND_R_MIN = 0.1
MARK = "+"


def is_generated(doc: str) -> bool:
    return MARK in doc


def scope_mix(base, scope, gold: str, scope_passages: int) -> dict:
    """The generated share and the real non-gold share of the passages of `scope` (anything with `items()`), for the question whose gold document is `gold`."""
    gen = gold_n = 0
    for d, v in scope.items():
        n = len(base.by_version.get((d, v), ()))
        if is_generated(d):
            gen += n
        elif d == gold:
            gold_n += n
    total = max(scope_passages, 1)
    return {"gen": gen / total, "nongold": (scope_passages - gen - gold_n) / total}


def island_fields(hits: list, gold: str, mix: dict) -> dict:
    """The row fields of the island check for one ranked list `hits` ((score, passage) pairs): at k = 1, 5, 10 the generated share and the real non-gold share of the top k, whether a generated
    passage stands above the first passage of the gold document in the top 10, and the scope's two shares."""
    out = {"gen_scope_share": mix["gen"], "nongold_scope_share": mix["nongold"]}
    for k in ISLAND_KS:
        top = hits[:k]
        n = max(len(top), 1)
        out[f"gen_top{k}"] = sum(is_generated(p.doc) for _, p in top) / n
        out[f"nongold_top{k}"] = sum((not is_generated(p.doc)) and p.doc != gold for _, p in top) / n
    above = False
    for _, p in hits[:10]:
        if p.doc == gold:
            break
        if is_generated(p.doc):
            above = True
            break
    out["gen_above_gold"] = above
    return out


def island_cells(rows: list[dict]) -> list[dict]:
    """Per (mode, form): rows, unique questions, the means of the scope shares, and for k = 1, 5, 10 the means of the two top-k shares and r(k) (None when a denominator is 0); the share of
    questions with a generated passage above the gold. Rows without the island fields (x0) give no cell."""
    cells: dict = {}
    for r in rows:
        if "gen_top10" in r:
            cells.setdefault((r["mode"], r["form"]), []).append(r)
    out = []
    for (mode, form), rs in sorted(cells.items()):
        m = lambda f: sum(float(x[f]) for x in rs) / len(rs)  # noqa: E731
        gvis, nvis = m("gen_scope_share"), m("nongold_scope_share")
        cell = {"mode": mode, "form": form, "rows": len(rs), "questions": len({x["id"] for x in rs}), "generated_share_of_scope": gvis, "real_nongold_share_of_scope": nvis}
        for k in ISLAND_KS:
            g, n = m(f"gen_top{k}"), m(f"nongold_top{k}")
            cell[f"generated_top{k}"], cell[f"real_nongold_top{k}"] = g, n
            cell[f"r{k}"] = (g / gvis) / (n / nvis) if gvis > 0 and nvis > 0 and n > 0 else None
        above: dict = {}
        for x in rs:
            above[x["id"]] = above.get(x["id"], False) or bool(x["gen_above_gold"])
        cell["questions_with_generated_above_gold"] = sum(above.values()) / len(above)
        out.append(cell)
    return out


def island_check(cells: list[dict], label: str) -> list[dict]:
    """The cells themselves; raises Stop when r(10) of any cell is below ISLAND_R_MIN (an island: no result is written)."""
    low = [c for c in cells if c["r10"] is not None and c["r10"] < ISLAND_R_MIN]
    if low:
        raise Stop(f"island: {label}: the generated documents do not enter the top 10 of the real questions (r(10) below {ISLAND_R_MIN}); a strange result: hunt the cause, no wording", {"cells": cells, "cells_below": low})
    return cells


# --- the visible share --------------------------------------------------------------------------------------------------------------


def visible_shares(G: dict, pairs: list[tuple[str, str]]) -> dict:
    """Per asker, the share of the world's original documents and of its generated documents in the engine's view; a gap over
    SHARE_GAP_POINTS percentage points stops the run. At x0 there is no generated document and the share is null."""
    g = G.get("growth")
    rows = []
    for world, person in pairs:
        w = G["reg"][0] if world == REGULATION_WORLD else G["syn"][0][world]
        vis = engine_view(G, world, person)
        orig = set(w.documents)
        gen = g.generated(world) if g is not None else set()
        vo, vg = len(orig & set(vis)), len(gen & set(vis))
        so = 100.0 * vo / len(orig) if orig else None
        sg = 100.0 * vg / len(gen) if gen else None
        rows.append({"world": world, "person": person, "original": len(orig), "original_visible": vo, "generated": len(gen), "generated_visible": vg,
                     "original_share_points": so, "generated_share_points": sg, "gap_points": abs(sg - so) if sg is not None and so is not None else None})
    gaps = [r for r in rows if r["gap_points"] is not None]
    out = {"askers": rows, "max_gap_points": max((r["gap_points"] for r in gaps), default=None), "limit_points": SHARE_GAP_POINTS}
    over = [r for r in gaps if r["gap_points"] > SHARE_GAP_POINTS]
    if over:
        raise Stop(f"the visible share of generated documents differs from that of original documents by more than {SHARE_GAP_POINTS} points", {**out, "askers_over": over[:SHOWN], "n_askers_over": len(over)})
    return out


# --- parity -------------------------------------------------------------------------------------------------------------------------

KEY = ("id", "asker", "form", "role", "mode")


def parity(stored: dict, new: dict) -> dict:
    """Row-by-row comparison of a stored result with a new one: rows matched on (id, asker, form, role, mode); every field the stored
    row holds must be equal in the new row (fields the stored file does not hold, as the passage counts, are listed but not compared)."""
    a = {tuple(r[k] for k in KEY): r for r in stored["rows"]}
    b = {tuple(r[k] for k in KEY): r for r in new["rows"]}
    if len(a) != len(stored["rows"]) or len(b) != len(new["rows"]):
        raise ValueError("a result file holds two rows with the same (id, asker, form, role, mode)")
    only_stored, only_new = sorted(a.keys() - b.keys()), sorted(b.keys() - a.keys())
    differ, fields = [], {}
    for key in sorted(a.keys() & b.keys()):
        bad = [f for f in a[key] if a[key][f] != b[key].get(f, "<absent>")]
        if bad:
            differ.append({"row": list(key), "fields": {f: [a[key][f], b[key].get(f, "<absent>")] for f in bad}})
            for f in bad:
                fields[f] = fields.get(f, 0) + 1
    top = {f: [stored.get(f), new.get(f)] for f in ("questions", "status_not_scored", "condition") if stored.get(f) != new.get(f) and f in stored}
    return {"rows_stored": len(a), "rows_new": len(b), "rows_equal": len(a.keys() & b.keys()) - len(differ), "rows_only_stored": len(only_stored),
            "rows_only_new": len(only_new), "rows_differing": len(differ), "fields_differing": fields, "top_level_differing": top,
            "new_fields_not_compared": sorted({f for r in new["rows"][:1] for f in r} - {f for r in stored["rows"][:1] for f in r}),
            "questions_only_stored": sorted({k[0] for k in only_stored}), "questions_only_new": sorted({k[0] for k in only_new}),
            "first_differing": differ[:SHOWN], "equal": not (only_stored or only_new or differ or top)}


def main(argv: list[str]) -> int:
    if argv[:1] == ["--parity"] and len(argv) in (3, 5):
        out = parity(json.loads(Path(argv[1]).read_text()), json.loads(Path(argv[2]).read_text()))
        text = json.dumps(out, indent=1)
        if len(argv) == 5 and argv[3] == "--out":
            Path(argv[4]).write_text(text + "\n")
        print(text)
        return 0 if out["equal"] else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
