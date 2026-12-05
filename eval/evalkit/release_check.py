"""E4 property check for workflow releases: after a release, every answer equals that of a world loaded fresh with the new version.

In every situation of every path of the E2 walk of a workflow (the same paths and situations as the request grid), on a copy of
the live world (its people, workspaces, documents and histories):

    1. every person's search and open sets are asked once (so the visible-set cache holds decisions made under the old version);
    2. two other versions of the same workflow file are released in turn, each with the same states and actions:
         "nothing"   every access rule gives nothing (who had a version loses it);
         "reversed"  every state's access rules in reverse order, and every state's guidance changed;
       then the original version is released again by its hash (a rollback);
    3. after each release, every answer is compared with a world built fresh from the released text and the same histories:
       for every person, the search set and the open set (`visible`), and for every document the version they open and the
       version a search finds (`readable_version`), the guidance they get and the host's guidance, and the state; and the
       release's impact report must list exactly the (document, person, open/find) answers that changed.

The engine's own refusal is noted too: after every release `verify_rules` must hold (every document runs the machine of its workflow), and a
release or a check that raises `RulesDiverged` is counted apart (`rules_diverged`), as the engine going on with rules other than those released.

A case is one compared answer. Every release must be accepted (the versions are compatible by construction); the two variants change the
rules, so each is kept pending and approved by a second known person of the world, explicitly (`--no-approval` leaves them pending, to
show that the second-person rule applies on the grid). Before each release, the impact report decided by classes of people must equal
the one decided person by person.

The summary of each workflow (and its line in --json) holds the pooled counts and `by_release`: the same counts for each release on its own
("nothing", "reversed", "rollback"), with the situations in which that release differed; summed over the releases they are the pooled counts.

    python -m evalkit.release_check [workflow ...] [--brief] [--json out.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from docflow.stores.documents import Document
from docflow.stores.state_history import Timeline
from docflow.stores.workflow_definitions import _Loader
from docflow.stores.workflow_releases import RulesDiverged, impact, machine_from_text, sha256_text
from docflow.stores.world_store import approve_pending
from docflow.stores.world import World

from .paths import WORKFLOWS
from .run import Run

ROOT = Path(__file__).resolve().parents[2]


def variants(text: str) -> dict[str, str]:
    """The two other versions of a workflow file, as YAML text: same states and actions, other access and guidance."""
    raw = yaml.load(text, Loader=_Loader)

    def edit(fn):
        r = yaml.load(text, Loader=_Loader)
        for name, state in r["states"].items():
            if state is None:
                state = r["states"][name] = {}
            fn(name, state)
        return yaml.safe_dump(r, sort_keys=False, allow_unicode=True)

    def nothing(name, state):
        for rule in state.get("access") or []:
            rule["serve"] = "nothing"
            rule["find"] = "nothing"

    def reversed_(name, state):
        if state.get("access"):
            state["access"] = list(reversed(state["access"]))
        state["guidance"] = (state.get("guidance") or f"State {name}.") + " (released again)"

    assert raw["states"]
    return {"nothing": edit(nothing), "reversed": edit(reversed_)}


def copy_of(world: World, name: str, machine, text: str) -> World:
    """A world with the same people, workspaces and documents (histories shared: they are never changed in place), under `machine`."""
    w = World({name: machine})
    w.set_release_rights(release_by="anyone", approve_by="anyone")  # the check grants the two rights itself: nobody has them by default
    w.orgs, w.users, w.workspaces, w.digest = set(world.orgs), dict(world.users), dict(world.workspaces), world.digest
    sha = sha256_text(text)
    w.released[name] = {"sha256": sha, "text": text}
    w.versions[name] = {sha: text}
    for d in world.documents.values():
        w.documents[d.id] = Document(d.id, d.workspace, d.owner, d.workflow, Timeline(machine, d.timeline.entries), set(d.invited), unit=d.unit)
    return w


def answers(world: World) -> dict:
    out = {}
    for user in world.users:
        out[("visible", user, True)] = world.visible(user, for_search=True)
        out[("visible", user, False)] = world.visible(user, for_search=False)
        for doc_id in world.documents:
            out[("open", doc_id, user)] = world.readable_version(doc_id, user, for_search=False)
            out[("find", doc_id, user)] = world.readable_version(doc_id, user, for_search=True)
            out[("guidance", doc_id, user)] = world.guidance(doc_id, user)
    for doc_id in world.documents:
        out[("guidance", doc_id, None)] = world.guidance(doc_id)
        out[("state", doc_id)] = world.state_of(doc_id)
    return out


class Check:
    def __init__(self, workflow: str, approve: bool = True) -> None:
        self.approve, self.pending = approve, 0  # approve False: no second person, so a release kept pending is not made
        self.workflow = workflow
        self.text = (ROOT / "workflows" / f"{workflow}.yml").read_text(encoding="utf-8")
        self.others = variants(self.text)
        self.machines = {"original": machine_from_text(self.text), **{k: machine_from_text(t) for k, t in self.others.items()}}
        self.cases = self.disagreements = self.releases = self.refused = self.situations = self.rules_diverged = self.differing_situations = 0
        self.first: list[dict] = []
        self.by_release: dict[str, dict] = {}  # the same counts, release by release (nothing, reversed, rollback)

    def _note(self, what: dict) -> None:
        self.disagreements += 1
        self._differs = True
        if len(self.first) < 5:
            self.first.append(what)

    def _diverged(self, label: str, error: Exception) -> None:
        self.rules_diverged += 1
        self._differs = True
        if len(self.first) < 5:
            self.first.append({"release": label, "engine": f"RulesDiverged: {error}"[:200]})

    def _release(self, world: World, name: str, **version) -> dict:
        """Releases a version as the first known person of the world. A release that changes the rules is kept pending; with `approve` it is
        approved, explicitly, by the second known person (the release log names both); without it, it stays pending and nothing is made live,
        which shows that the second-person rule applies to the rule-changing variants of the grid."""
        releaser, approver, *_ = world.users
        report = world.release(name, by=releaser, **version)
        if report["status"] == "pending" and self.approve:
            approve_pending(world, name, report["release_id"], by=approver)
            report = {**report, "status": "accepted", "accepted": True}
        return report

    def situation(self, live: World) -> None:
        self.situations += 1
        self._differs = False
        try:
            self._situation(live)
        finally:
            self.differing_situations += self._differs

    def _situation(self, live: World) -> None:
        name = self.workflow
        world = copy_of(live, name, self.machines["original"], self.text)
        before = answers(world)  # step 1: the cache now holds decisions made under the original version
        for label, text in [*self.others.items(), ("rollback", None)]:
            start = self._counts()
            try:
                before = self._one_release(world, live, name, label, text, before)
            finally:
                self._add(label, start)

    _KEYS = ("releases", "refused", "pending", "rules_diverged", "cases", "disagreements")

    def _counts(self) -> dict:
        return {k: getattr(self, k) for k in self._KEYS}

    def _add(self, label: str, start: dict) -> None:
        """Adds what one release of one situation counted to that release's own counts (`by_release`); the pooled counts are kept as they were."""
        row = self.by_release.setdefault(label, {**{k: 0 for k in self._KEYS}, "differing_situations": 0})
        now = self._counts()
        for k in self._KEYS:
            row[k] += now[k] - start[k]
        row["differing_situations"] += (now["disagreements"] > start["disagreements"]) or (now["rules_diverged"] > start["rules_diverged"])

    def _one_release(self, world: World, live: World, name: str, label: str, text, before: dict) -> dict:
        """One release of a situation (a variant, or the rollback when `text` is None) and its checks; returns the answers to compare the next one with."""
        target = self.machines["original" if text is None else label]
        self.cases += 1  # the impact report decided by classes of people is the one decided person by person
        if impact(world, name, target, world.workflows[name]) != impact(world, name, target, world.workflows[name], classes=False):
            self._note({"release": label, "impact": "the report by classes differs from the report person by person"})
        if text is None:
            text, label_m, version = self.text, "original", {"sha": sha256_text(self.text)}
        else:
            label_m, version = label, {"text": text}
        try:
            report = self._release(world, name, **version)
        except RulesDiverged as e:  # the engine refuses to go on: the world runs rules other than those it released
            self._diverged(label, e)
            return before
        self.releases += 1
        if report["accepted"]:
            try:
                world.verify_rules()  # every document must run the rules just released
            except RulesDiverged as e:
                self._diverged(label, e)
        if not report["accepted"]:
            if report["status"] == "pending":
                self.pending += 1  # the second person's approval is needed and was not given: nothing was made live
            else:
                self.refused += 1
                self._note({"release": label, "refused": report["reasons"][:3]})
            return before
        got = answers(world)
        fresh = answers(copy_of(live, name, self.machines[label_m], text))
        for key in fresh.keys() | got.keys():
            self.cases += 1
            if got.get(key) != fresh.get(key):
                self._note({"release": label, "answer": repr(key), "after_release": got.get(key), "fresh": fresh.get(key)})
        # the impact report lists exactly the open and find answers that changed
        listed = {(r["doc"], r["person"], r["mode"]) for k in ("gains", "losses", "version_changes") for r in report["impact"][k]}
        changed = {(k[1], k[2], k[0]) for k in fresh if k[0] in ("open", "find") and before.get(k) != fresh[k]}
        self.cases += 1
        if listed != changed:
            self._note({"release": label, "impact_report": sorted(listed ^ changed)[:5]})
        before = got
        return before

    def summary(self) -> dict:
        return {"workflow": self.workflow, "situations": self.situations, "releases": self.releases, "refused": self.refused,
                "pending": self.pending, "rules_diverged": self.rules_diverged, "differing_situations": self.differing_situations,
                "cases": self.cases, "disagreements": self.disagreements, "first": self.first,
                "by_release": {k: dict(v) for k, v in self.by_release.items()}}


def check(workflow: str, approve: bool = True) -> dict:
    c = Check(workflow, approve)
    Run(workflow, http=False, install=c.situation).run()
    return c.summary()


def main(argv: list[str]) -> None:
    args = [a for a in argv if not a.startswith("--")]
    out = argv[argv.index("--json") + 1] if "--json" in argv else None
    if out in args:
        args.remove(out)
    approve = "--no-approval" not in argv  # without a second person every release kept pending stays pending
    results = [check(wf, approve) for wf in (args or WORKFLOWS)]
    for r in results:
        print(f"{r['workflow']}: {r['situations']} situations, {r['releases']} releases ({r['refused']} refused, {r['pending']} kept pending), {r['cases']} cases, "
              f"{r['disagreements']} disagreements in {r['differing_situations']} situations, {r['rules_diverged']} RulesDiverged" + ("" if not r["first"] or "--brief" in argv else f", first: {r['first'][0]}"))
    total = sum(r["disagreements"] for r in results)
    print(f"all: {sum(r['cases'] for r in results)} cases, {total} disagreements, {sum(r['differing_situations'] for r in results)} situations with a difference, "
          f"{sum(r['rules_diverged'] for r in results)} RulesDiverged")
    if out:
        Path(out).write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
