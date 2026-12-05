"""One world holding the documents of several worlds of one workflow each, (tests/test_union_world_all_workflows.py).

The workflows keep their released rules (the same Machine objects, so every document runs the released version). Each document
keeps its history, sharing and record of who acted (copied, so the given worlds are not changed), and a version's text is read
from the world the document came from.

With `prefixes` (one per world), every id of that world is prefixed with it: its documents, and with `apart=True` also its people
and workspaces, everywhere they are named (owners, sharing, workspace members, who acted, and the people a history names: chosen,
given, evidence). Organizations and units keep their names. Without `apart`, a person or workspace known to several worlds under
one id is taken from the first world that knows it, and a workspace's members are those of every world."""
from __future__ import annotations

from dataclasses import replace

from docflow.stores.documents import Document
from docflow.stores.state_history import Timeline
from docflow.stores.world import World


def _renamed(entry: tuple, p) -> tuple:
    kind = entry[0]
    if kind == "assigned":
        return (kind, entry[1], tuple(p(u) for u in entry[2]))
    if kind == "given":
        return (kind, entry[1], p(entry[2]), *entry[3:])
    if kind == "evidence":
        return (kind, entry[1], p(entry[2]), *entry[3:])
    return entry


def union(worlds, prefixes=None, apart: bool = False) -> World:
    worlds = list(worlds)
    prefixes = list(prefixes) if prefixes is not None else [""] * len(worlds)
    machines = {}
    for w in worlds:
        for name in w.workflows:
            machines.setdefault(name, w.workflows[name])
    u = World(machines)
    texts = {}
    for w, pre in zip(worlds, prefixes):
        p = (lambda x, pre=pre: pre + x) if apart else (lambda x: x)
        for name in w.workflows:
            u.released.setdefault(name, dict(w.released[name]))
            u.versions.setdefault(name, dict(w.versions.get(name, {})))
        u._recorded |= set(w._recorded)
        u.orgs |= set(w.orgs)
        for uid, user in w.users.items():
            u.users.setdefault(p(uid), replace(user, id=p(uid), attrs=dict(user.attrs)))
        for wid, ws in w.workspaces.items():
            members = {p(m): r for m, r in ws.members.items()}
            if p(wid) in u.workspaces:
                u.workspaces[p(wid)].members.update({m: r for m, r in members.items() if m not in u.workspaces[p(wid)].members})
            else:
                u.workspaces[p(wid)] = replace(ws, id=p(wid), members=members, group_roles=dict(ws.group_roles))
        for orig, doc in w.documents.items():
            did = pre + orig
            assert did not in u.documents, f"document {did} is in two worlds"
            timeline = Timeline(doc.timeline.machine, tuple(_renamed(e, p) for e in doc.timeline.entries)) if apart else doc.timeline
            actors = [p(a) if a in w.users else a for a in doc.actors]
            u.documents[did] = Document(did, p(doc.workspace), p(doc.owner), doc.workflow, timeline, {p(i) for i in doc.invited},
                                        list(doc.shas), actors, doc.unit)
            texts[did] = (w.texts, orig)
    u.texts = lambda doc_id, version: texts[doc_id][0](texts[doc_id][1], version) if doc_id in texts else None
    return u
