"""The oracle's copy of a world: `OracleWorld.from_manifest(rows, people)` creates each document of a manifest and drives it through its steps with the
oracle's own interpreter (`evalkit.oracle`), the workflow read from its file and the texts from the text files the manifest names, never from the system or
from PostgreSQL; `agree_at_start(world)` lists every person and document on which the system's world and the oracle give another answer. `people_of(world)` is
the people of a world as the oracle reads them. Used by `evalkit.e5_scale` and by the tests of the union snapshot's rows.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from evalkit.oracle import Cast, Doc
from evalkit.oracle.doc import version_sha
from evalkit.oracle.policy import load_policy

from . import truth as truth_mod

ROOT = Path(__file__).resolve().parents[3]


def people_of(world) -> dict:
    return {pid: {"org": u.org, "unit": u.unit, "groups": list(u.groups), "positions": list(u.positions), "attrs": dict(u.attrs), "org_admin": u.org_admin}
            for pid, u in world.users.items()}


class OracleWorld:
    """Every document of the world as the oracle reads it, all sharing one cast (so a person who moves moves for every document). Each workflow has its
    policy (the version in force); a release replaces the policy of its workflow's documents only."""

    def __init__(self, docs: dict[str, Doc], cast: Cast, policies: dict, policy_paths: dict[str, Path], workflow_of: dict[str, str]) -> None:
        self.docs, self.cast, self.policies, self.policy_paths, self.workflow_of = docs, cast, policies, policy_paths, workflow_of

    @property
    def workflows(self) -> list[str]:
        return sorted(self.policies)

    def docs_of(self, workflow: str) -> list[str]:
        return sorted(d for d, w in self.workflow_of.items() if w == workflow)

    @classmethod
    def from_manifest(cls, rows: list[dict], people: dict) -> "OracleWorld":
        """Each document created and driven through its steps as its manifest row says, by the oracle's own interpreter, with the workflow read from its file and
        the texts from the text files (a signature step is bound to the digest of the file's text of the version it signs). A step the oracle refuses stops."""
        cast = Cast.from_people(people)
        paths = {r["workflow"]: ROOT / r["workflow_file"] for r in rows}
        policies = {w: load_policy(p) for w, p in sorted(paths.items())}
        signing = {w for w, pol in policies.items() if any(((t or {}).get("requires") or {}).get("type") == "signature" for s in pol.states for t in pol.actions(s).values())}
        texts = truth_mod.of_manifest(rows, full={r["doc"] for r in rows if r["workflow"] in signing})
        docs, workflow_of = {}, {}
        for r in rows:
            policy = policies[r["workflow"]]
            ws = r["workspace_def"]
            od = Doc.create(policy, cast, ws, ws.get("org"), r["doc"], r["owner"], r["creator"], r["assign"] or None, r["attrs"] or None, r["invited"])
            if not isinstance(od, Doc):
                raise ValueError(f"the oracle refuses to create {r['doc']} (concurrency rig): {od}")
            od.texts = texts.texts  # the oracle's own: the text files
            for s in r["steps"]:
                inp = dict(s["input"] or {})
                if "signature" in inp:
                    inp["signature"] = {**inp["signature"], "digest": version_sha(texts.texts(r["doc"], od.version))}
                if not od.apply(s["actor"], s["action"], inp, s["event"]).allowed:
                    raise ValueError(f"the oracle refuses a step of {r['doc']} (concurrency rig): {s}")
            docs[r["doc"]] = od
            workflow_of[r["doc"]] = r["workflow"]
        return cls(docs, cast, policies, paths, workflow_of)

    def release(self, workflow: str, policy) -> None:
        """The version `policy` of `workflow` goes live: every document of that workflow reads it; the documents of the other workflows keep theirs."""
        self.policies[workflow] = policy
        for d in self.docs_of(workflow):
            self.docs[d].policy = policy

    def move(self, person: str, **changes) -> None:
        """A person's unit changes in the cast every document reads. What a document's history names (assigned, invited, author) is a name and stays."""
        self.cast[person] = replace(self.cast[person], **changes)
        for od in self.docs.values():  # a staff change: an approval it leaves met is completed (`Doc.after_staff_change`)
            od.after_staff_change()

    def visible(self, user: str, find: bool) -> dict[str, int]:
        out = {}
        for d, od in self.docs.items():
            v = od.access(user, find=find)
            if v is not None:
                out[d] = v
        return out

    def signature_problems(self, world) -> list[str]:
        """A signature the system holds binds the digest of the text it signed: the text files (as the oracle reads them) must give the same digest for that version.
        A system whose passages differ from the files (their order, their text) fails here. Only the documents both hold are looked at."""
        bad = []
        for d in sorted(set(world.documents) & set(self.docs)):
            for e in world.documents[d].timeline.entries:
                if e[0] == "evidence" and len(e) > 3 and e[3].get("digest") is not None:
                    want = version_sha(self.docs[d].texts(d, e[3]["version"]))
                    if e[3]["digest"] != want:
                        bad.append(f"{d}: the system holds a signature of version {e[3]['version']} over a text of digest {str(e[3]['digest'])[:12]}, the text files' digest is {str(want)[:12]}")
        return bad

    def agree_at_start(self, world) -> list[str]:
        """Where system and oracle differ on any (person, document) at the start, for opening and for finding, and on any document's state and workflow. Empty: they agree."""
        bad = []
        if set(world.documents) != set(self.docs):
            bad.append(f"the system holds {len(world.documents)} documents, the oracle {len(self.docs)}")
        for d in sorted(set(world.documents) & set(self.docs)):
            if (world.state_of(d), world.documents[d].workflow) != (self.docs[d].state, self.workflow_of[d]):
                bad.append(f"{d}: system (state, workflow) {(world.state_of(d), world.documents[d].workflow)}, oracle {(self.docs[d].state, self.workflow_of[d])}")
        both = sorted(set(world.documents) & set(self.docs))
        bad += self.signature_problems(world)
        for u in sorted(world.users):
            for d in both:
                for find in (False, True):
                    s = world.readable_version(d, u, for_search=find)
                    o = self.docs[d].access(u, find=find)
                    if s != o:
                        bad.append(f"{u} {'finds' if find else 'opens'} {d}: system {s}, oracle {o}")
        return bad


