"""The oracle rows of a restored union snapshot that `scaling.union_source` reads, made from its manifest instead of from the E5 placement (`source.E5Source`).

    generated_rows(...)          the oracle rows of the generated documents, from the snapshot's manifest of them (`union.write_manifest`) and the rows of their templates
    regulation_originals(...)    the oracle rows of the original regulations: the creation, uploads, submission and host events of their world
    regulation_rows(snapshot)    those rows for a snapshot (`UnionSnapshot.regulation_rows`)

The rows follow the contract of `scaling.union_source` (the keys of `source.ROW_KEYS`, one row per document of the world and no other, union ids, steps that bring the
document to the state and version the world holds it in), checked with `source.check_rows`. For the generated documents the checks are the ones here: a template without
a row, a manifest cell of another workflow or with other attributes than its template's row, a version without text in the snapshot's chunks file, a chunks file that is
not the one the manifest names (`union.read_manifest`). Any of them stops (`ManifestError`)."""

from __future__ import annotations

import copy
import os
from pathlib import Path

from . import source as source_mod

ManifestError = source_mod.ManifestError


def generated_rows(manifest_dir: str | Path, template_rows: dict[str, dict], kind: str | None = None) -> list[dict]:
    """The oracle rows of the generated documents of a snapshot, in the order of its manifest.

    `manifest_dir` holds the manifest `union.write_manifest` made (MANIFEST and the chunks file); `template_rows` maps each template document id to ITS oracle row (the
    union ids already applied: `UnionSnapshot.original_rows()` and the regulation rows). A generated document is its template's row with `doc` the generated id and
    `text_file` the snapshot's own chunks file (an absolute path, which `DATA / absolute` reads as it is), so that a signature step is bound to the digest of the
    generated document's own text. Stops (`ManifestError`) on a chunks file that is not the manifest's, a template with no row, a manifest cell or regulation that
    does not fit its template's row, and a version of a generated document with no text in the chunks file. `kind` "cell" or "regulation" keeps only the generated
    documents whose manifest row holds a placement cell or a regulation (the others are another caller's)."""
    from evalkit.scaling import union as U

    manifest_dir = Path(manifest_dir)
    try:
        man, texts = U.read_manifest(manifest_dir)
    except U.UnionError as e:
        raise ManifestError(str(e)) from e
    chunks = str((manifest_dir / man["chunks"]["file"]).resolve())
    rows, seen = [], set()
    for r in man["documents"]:
        doc, t = r["doc"], r["template"]
        if kind is not None and (kind == "regulation") != (r.get("regulation") is not None):
            continue
        if doc in seen:
            raise ManifestError(f"the snapshot's manifest names {doc} twice")
        seen.add(doc)
        base = template_rows.get(t)
        if base is None:
            raise ManifestError(f"{doc}: its template {t} has no oracle row")
        cell = r.get("cell")
        if cell is not None:
            if cell.get("workflow") != base["workflow"]:
                raise ManifestError(f"{doc}: its manifest cell runs {cell.get('workflow')}, its template's row {base['workflow']}")
            if dict(cell.get("attrs") or {}) != dict(base["attrs"] or {}):
                raise ManifestError(f"{doc}: its manifest cell has attributes {cell.get('attrs')}, its template's row {base['attrs']}")
        elif r.get("regulation") is None:
            raise ManifestError(f"{doc}: its manifest row holds neither a placement cell nor a regulation")
        elif base["workflow"] != "regulation_single":
            raise ManifestError(f"{doc}: named a regulation, but its template's row runs {base['workflow']}")
        for v in range(1, int(r["versions"]) + 1):
            if not texts(doc, v):
                raise ManifestError(f"{doc}: the snapshot's chunks file holds no text of version {v}")
        row = copy.deepcopy(base)
        row["doc"] = doc
        row["text_file"] = chunks
        rows.append(row)
    source_mod.check_rows(rows)
    return rows


REGULATION_WORLD = "regulation_single"
REGULATION_TEXTS = "regulations/chunks.jsonl"


def regulation_originals(plan: dict, docs: list[dict], ids, workspaces: dict | None = None, text_file: str = REGULATION_TEXTS) -> list[dict]:
    """The oracle rows of the regulation documents, one per regulation of the plan, as `docflow.support.regulations.build_world` makes the documents: the lead
    creates the document for the team and names the team and the invited person; the team uploads each later version and submits it for review unless it is
    still a working draft; then the host fires, in the order of `promulgation_order`, `promulgate` on each regulation that comes into force, `amend` on every
    regulation its amendments name and `repeal` on every regulation it repeals. Every person and workspace is under the union's id (`ids`, world
    "regulation_single"). `workspaces` maps a workspace id of the regulation world to (org, members, group roles); a workspace not in it has no members."""
    from docflow.support import regulations as R

    W = REGULATION_WORLD
    person = lambda pid: ids.person(W, pid)
    versions: dict[str, int] = {}
    for d in docs:
        if d["kind"] == "text":
            versions[d["doc"]] = max(versions.get(d["doc"], 0), d["version"])
    regs = {r["id"]: r for r in plan["regulations"]}
    step = lambda actor, action, event=None: {"actor": actor, "action": action, "input": {}, "event": event}
    rows, steps = {}, {}
    for reg in plan["regulations"]:
        team, lead, inv = (R.persona_user(reg, p) for p in ("team", "lead", "inv"))
        doc = R.text_id(reg)
        if doc not in versions:
            raise ManifestError(f"{doc}: the regulation set holds no text of it")
        wid = f"ws-{reg['org']}"
        org, members, roles = (workspaces or {}).get(wid, (reg["org"], {}, {}))
        steps[doc] = [step(person(team), "upload") for _ in range(versions[doc] - 1)]
        if reg["state"] != "working_draft":
            steps[doc].append(step(person(team), "submit_for_review"))
        rows[doc] = {"doc": doc, "workflow": W, "workflow_file": f"workflows/{W}.yml", "workspace": ids.workspace(W, wid),
                     "workspace_def": {"org": org, "members": {person(k): v for k, v in sorted(members.items())}, "group_roles": dict(sorted(roles.items()))},
                     "owner": person(team), "creator": person(lead), "assign": {"drafting_team": [person(team)], "invited": [person(inv)]}, "attrs": {},
                     "invited": [], "steps": steps[doc], "text_file": text_file}
    for rid in R.promulgation_order(plan):
        steps[R.text_id(regs[rid])].append(step(None, "promulgate", "promulgated"))
        for a in regs[rid]["amending"]:
            steps[R.text_id(regs[a["target"]])].append(step(None, "amend", "amendment_in_force"))
        for target in (r for r in plan["regulations"] if r["repeals"] == rid):
            steps[R.text_id(target)].append(step(None, "repeal", "repeal_in_force"))
    return [rows[d] for d in sorted(rows)]


def regulation_rows(snapshot) -> list[dict]:
    """The rows of every regulation document of a snapshot: the originals (`regulation_originals`, from the plan the E5 setup holds, the regulation world's workspaces
    and the snapshot's ids) and, from size 2, the generated ones (`generated_rows`, kind "regulation")."""
    from evalkit import retrieval_utility as RU

    plan, docs = snapshot.regulation_plan()
    ws = {wid: (w.org, dict(w.members), dict(w.group_roles)) for wid, w in RU.G["reg"][0].workspaces.items()}
    rows = regulation_originals(plan, docs, snapshot.ids(), ws)
    if snapshot.size > 1:
        by_doc = {r["doc"]: r for r in rows}
        rows += generated_rows(snapshot.ref.manifest, by_doc, kind="regulation")
    source_mod.check_rows(rows)
    return sorted(rows, key=lambda r: r["doc"])


# the flags ----------------------------------------------------------------------------------------------------------------------------------------


