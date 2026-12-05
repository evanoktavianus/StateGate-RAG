"""Where a world for the oracle comes from: one world holding the documents of every workflow, and a manifest that says, for each document, how it was made.

A source gives three things:

    source.world()       a new world: every workflow, every document, every person
    source.manifest()    one row per document of that world (see below): what the oracle replays, without reading anything of the world
    source.name          a short name of the source

A manifest row is plain JSON:

    doc              the document's id
    workflow         the workflow it runs; `workflow_file` the workflow's file, relative to the repository root
    workspace        the workspace's id; `workspace_def` its definition (`org`, `members`, `group_roles`) as the cast gives it
    owner, creator   the author and the person who created it (creator null: the author)
    assign, attrs    what the creation names (slots and their people) and sets (attribute values)
    invited          the people invited to it
    steps            the steps that brought it where it stands, oldest first: {actor, action, input, event} (actor null: an event the host fires);
                     a step's signature digest is filled in by the replayer from the text files, never taken from the row
    text_file        the file that holds the texts of its versions, relative to `eval/data` (lines of `doc`, `version`, `seq`, `content`)

`E5Source` is the world of the E5 experiment: the documents `eval/data/placement.json` places, each in its workflow's world (`evalkit.corpus.build`),
all put into one world. Two workflows' casts can name the same person differently (the people every cast adds for "another unit" and "another
organization" are named after the unit only). The union keeps the first workflow's person in the order of `evalkit.paths.WORKFLOWS`, and the oracle reads
the people of the union, so system and oracle read the same people.
`union_info` says how many people were kept that way.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "eval" / "data"
ROW_KEYS = ("doc", "workflow", "workflow_file", "workspace", "workspace_def", "owner", "creator", "assign", "attrs", "invited", "steps", "text_file")


class ManifestError(ValueError):
    """A manifest that cannot be read as the format above, or that does not describe the world it comes with."""


def check_rows(rows: list[dict]) -> None:
    """Raises `ManifestError` when a row lacks a key of the format, has a key it does not know, or names a document twice."""
    seen: set[str] = set()
    for i, r in enumerate(rows):
        missing, extra = [k for k in ROW_KEYS if k not in r], sorted(set(r) - set(ROW_KEYS))
        if missing or extra:
            raise ManifestError(f"manifest row {i} ({r.get('doc')}): missing {missing}, unknown {extra}")
        if r["doc"] in seen:
            raise ManifestError(f"manifest names {r['doc']} twice")
        seen.add(r["doc"])
        for s in r["steps"]:
            if set(s) != {"actor", "action", "input", "event"}:
                raise ManifestError(f"manifest row {r['doc']}: a step is not {{actor, action, input, event}}: {s}")


def match_world(rows: list[dict], world) -> list[str]:
    """What differs between a manifest and the world it comes with: the documents, and each document's workflow, owner and workspace."""
    out = []
    got, want = set(world.documents), {r["doc"] for r in rows}
    if got != want:
        out.append(f"the world holds {len(got)} documents, the manifest {len(want)}; {len(got - want)} only in the world, {len(want - got)} only in the manifest")
    for r in rows:
        d = world.documents.get(r["doc"])
        if d is not None and (d.workflow, d.owner, d.workspace) != (r["workflow"], r["owner"], r["workspace"]):
            out.append(f"{r['doc']}: the world has (workflow, owner, workspace) {(d.workflow, d.owner, d.workspace)}, the manifest {(r['workflow'], r['owner'], r['workspace'])}")
    return out


def union(worlds: dict, texts) -> tuple[object, dict]:
    """One world holding every organization, person, workspace and document of `worlds` (name -> world, in the order given): each document is the
    built object (timeline, history, invited people, unit), and runs the machine its own world registered. A person or workspace held by more
    than one world is kept as the first world holds it. Returns (world, info): `info` counts the people and workspaces kept from an earlier
    world and differing in a later one."""
    from docflow.stores.world import World

    registry = {}
    for w in worlds.values():
        for name in w.workflows:
            registry.setdefault(name, w._registry[name])
    out = World(registry)
    out.texts = texts
    info = {"people_differing": [], "workspaces_differing": [], "people_shared": 0}
    for name, w in worlds.items():
        for o in sorted(w.orgs, key=str):
            out.add_org(o)
        for uid, u in w.users.items():
            if uid in out.users:
                info["people_shared"] += 1
                k = out.users[uid]
                if (k.org, k.unit, tuple(k.groups), tuple(k.positions), dict(k.attrs), k.org_admin) != (u.org, u.unit, tuple(u.groups), tuple(u.positions), dict(u.attrs), u.org_admin):
                    info["people_differing"].append((uid, name))
                continue
            out.add_user(uid, u.org, u.groups, u.org_admin, u.unit, u.positions, u.attrs)
        for wid, ws in w.workspaces.items():
            if wid in out.workspaces:
                k = out.workspaces[wid]
                if (k.org, dict(k.members), dict(k.group_roles)) != (ws.org, dict(ws.members), dict(ws.group_roles)):
                    info["workspaces_differing"].append((wid, name))
                continue
            out.add_workspace(wid, ws.org, ws.members, ws.group_roles)
    for w in worlds.values():
        for d, doc in w.documents.items():
            if d in out.documents:
                raise ValueError(f"document {d} is in two worlds")
            with out.writing():
                out.documents[d] = doc
    wrong = [d for d, doc in out.documents.items() if doc.timeline.machine is not out.workflows[doc.workflow]]
    if wrong:
        raise ValueError(f"{len(wrong)} documents run another machine than the one the union registers for their workflow, e.g. {wrong[0]}")
    out.verify_rules()
    return out, info


def text_files_of(docs: set[str], files: list[Path]) -> dict[str, str]:
    """doc -> the file (relative to `eval/data`) whose lines hold its texts; a document in none of them is left out."""
    out: dict[str, str] = {}
    for f in files:
        opener = gzip.open if f.suffix == ".gz" else open
        with opener(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    d = json.loads(line)["doc"]
                    if d in docs and d not in out:
                        out[d] = str(f.relative_to(DATA))
    return out


class E5Source:
    """The E5 world: every document of `eval/data/placement.json` in one world (see the module docstring)."""

    name = "e5-placement"

    def __init__(self, corpus, docs: list[dict], need: dict) -> None:
        self.corpus, self.docs, self.need = corpus, docs, need
        self._rows: list[dict] | None = None
        self.union_info: dict | None = None

    def _built(self):
        from evalkit import corpus as C

        return C.build(self.docs, self.corpus, need=self.need)

    def world(self):
        from evalkit import paths as paths_mod

        built = self._built()
        order = [w for w in paths_mod.WORKFLOWS if w in built.worlds] + sorted(set(built.worlds) - set(paths_mod.WORKFLOWS))
        world, info = union({w: built.worlds[w] for w in order}, self.corpus.texts)
        self.union_info = {"people_shared": info["people_shared"], "people_differing": len(info["people_differing"]),
                           "workspaces_differing": len(info["workspaces_differing"])}
        if self._rows is None:
            self._rows = self._make_rows(built)
        return world

    def manifest(self) -> list[dict]:
        if self._rows is None:
            self.world()
        return self._rows

    def _make_rows(self, built) -> list[dict]:
        plain = DATA / "documents" / "chunks.jsonl"
        files = [plain if plain.exists() else DATA / "documents" / "chunks.jsonl.gz", DATA / "same_topic_memos" / "chunks.jsonl.gz"]
        where = text_files_of(set(built.placed), files)
        rows = []
        for doc_id in sorted(built.placed):
            spec, cell = built.placed[doc_id]
            machine = built.worlds[cell.workflow].workflows[cell.workflow]
            assign = {k: list(v) for k, v in spec.assign.items() if machine.create and k in machine.create.assign}
            rows.append({"doc": doc_id, "workflow": cell.workflow, "workflow_file": str(spec.workflow_path.relative_to(ROOT)), "workspace": spec.workspace,
                         "workspace_def": json.loads(json.dumps(spec.workspaces[spec.workspace])), "owner": spec.owner, "creator": spec.creator,
                         "assign": assign, "attrs": dict(cell.attrs), "invited": list(spec.invited),
                         "steps": [json.loads(json.dumps(s.to_json())) for s in cell.path.steps[: cell.index]], "text_file": where.get(doc_id)})
        missing = [r["doc"] for r in rows if r["text_file"] is None]
        if missing:
            raise ManifestError(f"{len(missing)} documents have no text in the data files, e.g. {missing[0]}")
        check_rows(rows)
        return rows
