"""Planted faults in these parts of the engine (workflow releases and their approval, the release check of the engine, the second-person rule,
reloading from a repository, votes and signatures, the search over units, keyword statistics on PostgreSQL): a set ADDED to the nine faults of
`evalkit.system_mutants`, which stay as they are and are reported apart. Each fault is put into a COPY of `src/` in a temporary directory, never
into the repository; each patch must match exactly once (a fault written as several patches changes one thing that the engine does in several
places, and each of its patches must match once).

    python -m evalkit.system_mutants_added [workflow ...] [--json OUT.json] [--jobs N] [--faults a,b] [--allow-dirty] [--repo memory|postgres] [--pool N]
    python -m evalkit.system_mutants_added walks <the arguments of evalkit.coverage.system_fault>

The first form runs, on the clean copy and on each fault, per workflow: the request grid (`evalkit.run`), the release check (`evalkit.release_check`),
the probes P7 and P7b, the release attempts (`evalkit.release_attempts`) and the units a search opens (`evalkit.units_asked`), with the same commands, time limits and reading of their results
files as `evalkit.system_mutants`. A fault is KILLED by a check that finds a difference on its copy while the clean copy of the same workflow
finds none (the release attempts: a disagreement with the independent expected answers of `evalkit.oracle.release_steps` and
`evalkit.oracle.releases`, compared by status and rules in force; the units asked: a unit opened that holds no document the oracle lets the person find, or one not opened that does). A failed run is never a
kill. A release-attempts run that cannot start because the expected answers (`evalkit.oracle.releases`, `evalkit.oracle.release_steps`) are not on the tree is "not run" (no answer to compare with), not a
crash and not a pass. `--repo` and `--pool` choose the store the release attempts run on (`evalkit.release_attempts --repo --pool`). A fault whose code only a PostgreSQL store runs (`NEEDS`) is "not run" when DATABASE_URL is unset.

The second form runs the person-move walk sets (`evalkit.coverage.system_fault`) on these faults: the walks with staff moves, which the grid
and the release check do not make.

`EXPECTED` says, for every fault, which checks are expected to kill it and why. `patches(name)` says how many patches a fault is written as (all in one file).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from . import system_mutants as base

ROOT = Path(__file__).resolve().parents[2]

WORLD = "src/docflow/stores/world.py"
RELEASES = "src/docflow/stores/workflow_releases.py"

ADDED_MUTANTS = [
    # ── approvals ──
    # the approver is compared with the field that names who approved (empty while pending), not with who released: the releaser approves their own release
    ("approval_by_the_releaser_accepted", WORLD,
     "            elif normal_id(by) == normal_id(pend[\"released_by\"]):\n",
     "            elif normal_id(by) == normal_id(pend.get(\"approved_by\")):\n"),
    # the digest given is checked for its form only: an approval with the digest of another text is accepted
    ("approval_digest_checked_for_form_only", WORLD,
     "            elif not dry_run and str(text_sha).strip().lower() != pend[\"sha256\"]:\n",
     "            elif not dry_run and not all(c in \"0123456789abcdef\" for c in str(text_sha).strip().lower()):\n"),
    # under the writer lock, the right to approve is checked again for the person who released, not for the approver
    ("approve_right_not_rechecked_at_commit", WORLD,
     "            person = self._may(by, \"approve\")\n            releaser = self._may(pend[\"released_by\"], \"release\")\n",
     "            person = self._may(pend[\"released_by\"], \"approve\")\n            releaser = self._may(pend[\"released_by\"], \"release\")\n"),
    # the time allowed, in seconds, is read as milliseconds: a pending release times out after 86.4 s instead of 24 h
    ("pending_ttl_read_as_milliseconds", WORLD,
     ").total_seconds() > self.pending_ttl:\n",
     ").total_seconds() > self.pending_ttl / 1000:\n"),
    # only a release made live at once replaces a pending one; a version made live by an approval does not, so the older pending release stays approvable
    ("approved_release_does_not_replace_pending", WORLD,
     "        if any(e[\"workflow\"] == name and e[\"n\"] > release_id and e.get(\"accepted\") for e in self.release_log):\n",
     "        if any(e[\"workflow\"] == name and e[\"n\"] > release_id and e.get(\"accepted\") and e.get(\"release_id\") is None for e in self.release_log):\n"),
    # an identical pending release is looked for with the wrong field: a second identical release is kept pending beside the first
    ("identical_pending_release_allowed", WORLD,
     "                                             and e[\"previous_sha256\"] == current and self._find_pending(name, e[\"n\"])[1] == \"pending\"\n",
     "                                             and e[\"previous_sha256\"] == report[\"sha256\"] and self._find_pending(name, e[\"n\"])[1] == \"pending\"\n"),
    # ── what a release is checked against ──
    # the release check of the engine (`check`) looks only at documents already on the new rules (none): nothing is ever refused by it
    ("release_compatibility_check_skipped", RELEASES,
     "    for doc in documents:\n        tl = doc.timeline\n",
     "    for doc in (d for d in documents if d.timeline.machine is new):\n        tl = doc.timeline\n"),
    # the documents the repository holds and the world does not are not looked for when a release is made (in its evaluation and at its commit)
    ("missing_documents_skipped_at_release", WORLD,
     ("            missing = self.store.missing_documents(_LiveIds(self), name)\n",
      "                missing = self.store.missing_documents(self, name)\n                if missing:\n                    report[\"reasons\"].append("),
     ("            missing = [] if not approving else self.store.missing_documents(_LiveIds(self), name)\n",
      "                missing = []\n                if missing:\n                    report[\"reasons\"].append(")),
    # the same, when a release is approved (in the approval's evaluation and at its commit)
    ("missing_documents_skipped_at_approval", WORLD,
     ("            missing = self.store.missing_documents(_LiveIds(self), name)\n",
      "                missing = self.store.missing_documents(self, name)\n                if missing:\n                    problems.append("),
     ("            missing = [] if approving else self.store.missing_documents(_LiveIds(self), name)\n",
      "                missing = []\n                if missing:\n                    problems.append(")),
    # ── what needs a second person (`rules_changed`): one part of the workflow left out of the comparison ──
    ("rules_changed_ignores_initial", RELEASES,
     "    parts = ((\"name\", old.name, new.name), (\"where a new document starts\", old.initial, new.initial),\n",
     "    parts = ((\"name\", old.name, new.name),\n"),
    ("rules_changed_ignores_create", RELEASES,
     "             (\"default_access\", old.default_access, new.default_access), (\"create\", old.create, new.create),\n",
     "             (\"default_access\", old.default_access, new.default_access),\n"),
    ("rules_changed_ignores_default_access", RELEASES,
     "             (\"default_access\", old.default_access, new.default_access), (\"create\", old.create, new.create),\n",
     "             (\"create\", old.create, new.create),\n"),
    ("rules_changed_ignores_attributes", RELEASES,
     "             (\"attributes and their allowed values\", old.attributes, new.attributes),\n",
     ""),
    # ── which version runs ──
    # a world loaded from the repository runs the last version the repository keeps (a pending one included), not the released one
    ("reload_runs_last_kept_version", "src/docflow/stores/world_store.py",
     "    workflows = files if files is not None else {name: machine_from_text(text) for name, (text, _) in stored.items()}\n",
     "    workflows = files if files is not None else {name: machine_from_text([t for m, _, t in repo.workflow_versions() if m == name][-1]) for name in stored}\n"),
    # a release by hash alone (a rollback) is read as a release of the saved file: the hash is used only to check a text that is given
    ("rollback_by_hash_ignored", WORLD,
     "        report, machine, text = self._evaluate(view, name, by, text, sha, dry_run=dry_run, first=first)\n",
     "        report, machine, text = self._evaluate(view, name, by, text, sha if text is not None else None, dry_run=dry_run, first=first)\n"),
    # ── actions ──
    # an outside event is checked as a person's step when the action is not one an event fires: the event takes the owner's action
    ("outside_event_takes_a_persons_action", "src/docflow/access_control/access_policy_engine/machine.py",
     "        if transition.event is not None or ctx.event is not None:\n",
     "        if transition.event is not None:\n"),
    # the votes of a round are read from the same action, not from the other actions of the state: a member votes for both sides, and a second vote
    # for the same side is refused as a vote for the other side
    ("one_vote_per_round_not_enforced", "src/docflow/stores/state_history.py",
     "                                               if other != action and t.requires is not None and requirements.counts_people(t.requires) for p in self.given(other)))\n",
     "                                               if other == action and t.requires is not None and requirements.counts_people(t.requires) for p in self.given(other)))\n"),
    # a signature is checked for a digest being there, not for it being the digest of the current version
    ("signature_not_bound_to_the_digest", "src/docflow/access_control/access_policy_engine/requirements.py",
     "        if ctx.digest is None or sig[\"digest\"] != ctx.digest:\n",
     "        if ctx.digest is None or not sig[\"digest\"]:\n"),
    # ── search ──
    # a search asks every unit of the repository, those that hold no document the person may find included (with an empty visible list)
    ("search_asks_every_unit", "src/docflow/document_service/retrieve.py",
     "        return dict(sorted(parts.items()))\n",
     "        return dict(sorted({**{u: {} for u in self.repository.units()}, **parts}.items()))\n"),
    # on PostgreSQL, the number of passages holding a query word is counted over the whole unit, hidden passages included
    ("postgres_keyword_statistics_count_hidden_passages", "src/docflow/stores/postgres_repository.py",
     "            held = dict(conn.execute(sql.SQL(\"SELECT t.term, count(*) FROM {} t WHERE \" + self._filter(\"(t.doc_id, t.version) IN \" + self.VISIBLE) +\n",
     "            held = dict(conn.execute(sql.SQL(\"SELECT t.term, count(*) FROM {} t WHERE \" + \"(TRUE OR (t.doc_id, t.version) IN \" + self.VISIBLE + \")\" +\n"),
    # ── further release promises ──
    # a release is settled only by an expiry, not by its approval: an approved release is still found pending and can be approved again
    ("approved_release_not_settled", WORLD,
     "        if any(e.get(\"release_id\") == release_id and (e.get(\"status\") == \"expired\" or e.get(\"accepted\")) for e in self.release_log):\n",
     "        if any(e.get(\"release_id\") == release_id and e.get(\"status\") == \"expired\" for e in self.release_log):\n"),
    # the right of the person who released is looked at again as a right to approve, before the commit and at it: a releaser who lost the right
    # to release (and may still approve) does not make the release expire (two patches: the check before the commit, and the commit's own)
    ("releaser_right_to_release_not_rechecked", WORLD,
     ("            elif self._may(pend[\"released_by\"], \"release\") is not None:\n",
      "            releaser = self._may(pend[\"released_by\"], \"release\")\n"),
     ("            elif self._may(pend[\"released_by\"], \"approve\") is not None:\n",
      "            releaser = self._may(pend[\"released_by\"], \"approve\")\n")),
    # a world with a repository is taken to have the first release of every workflow on record: a first release that changes nothing goes live
    # at once, with no second person
    ("first_release_taken_as_on_record", WORLD,
     "        return self.store is None or name in self._recorded\n",
     "        return True\n"),
    # what needs a second person leaves out the access rules, the guidance of the states, or the transitions
    ("rules_changed_ignores_access_rules", RELEASES,
     "             (\"access rules\", old.access, new.access), (\"guidance of the states\", old.guidance, new.guidance),\n",
     "             (\"guidance of the states\", old.guidance, new.guidance),\n"),
    ("rules_changed_ignores_guidance", RELEASES,
     "             (\"access rules\", old.access, new.access), (\"guidance of the states\", old.guidance, new.guidance),\n",
     "             (\"access rules\", old.access, new.access),\n"),
    ("rules_changed_ignores_transitions", RELEASES,
     "             (\"attributes and their allowed values\", old.attributes, new.attributes),\n"
     "             (\"transitions (where they go, who may take them, what they require, assign or choose, their event)\", old.states, new.states))\n",
     "             (\"attributes and their allowed values\", old.attributes, new.attributes),)\n"),
    # under the writer lock, the release check is made again only on documents already on the new rules (none): a document that moved since the
    # evaluation is not looked at, at a release's commit or at an approval's commit
    ("release_check_not_made_again_at_release_commit", WORLD,
     "            report[\"reasons\"] += check_release([d for d in self.documents.values() if d.workflow == name], base, machine)\n",
     "            report[\"reasons\"] += check_release([d for d in self.documents.values() if d.workflow == name and d.timeline.machine is machine], base, machine)\n"),
    ("release_check_not_made_again_at_approval_commit", WORLD,
     "            problems = check_release([d for d in self.documents.values() if d.workflow == name], base, machine)\n",
     "            problems = check_release([d for d in self.documents.values() if d.workflow == name and d.timeline.machine is machine], base, machine)\n"),
    # only a version made live by an approval replaces a pending release; one made live at once (comments or white space only) does not
    ("comments_only_release_does_not_replace_pending", WORLD,
     "        if any(e[\"workflow\"] == name and e[\"n\"] > release_id and e.get(\"accepted\") for e in self.release_log):\n",
     "        if any(e[\"workflow\"] == name and e[\"n\"] > release_id and e.get(\"accepted\") and e.get(\"release_id\") is not None for e in self.release_log):\n"),
    # an approval with no digest is taken as one with nothing to compare: it is accepted
    ("approval_without_digest_accepted", WORLD,
     "            elif not dry_run and text_sha is None:\n"
     "                report[\"reasons\"].append(\"approve with `text_sha`, the digest of the rule text that is released (`sha256` of the release)\")\n"
     "            elif not dry_run and str(text_sha).strip().lower() != pend[\"sha256\"]:\n",
     "            elif not dry_run and text_sha is not None and str(text_sha).strip().lower() != pend[\"sha256\"]:\n"),
    # a grant of the right to release or approve is not checked for terms that need a document or for addresses of unknown people
    ("release_rights_not_checked", WORLD,
     "                    problem = _grant_problem(f\"{label}_by\", term, known)\n",
     "                    problem = None\n"),
    # ── the planned decision (listing and search: `World.visible` -> `access.plan_for` / `readable_version_planned`) ──
    # the planned decision forgets default deny: a person no rule covers falls through to the standing rule of `own`
    ("planned_default_deny_ignored", "src/docflow/access_control/access_policy_engine/access.py",
     "\n    if timeline.machine.default_access == \"deny\":\n        return None  # nothing says they may: default deny\n",
     "\n"),
    # the plans of one call of `visible` are kept by workspace and workflow, not by state: a document in another state is decided with the rules
    # of the state met first
    ("planned_cache_ignores_state", WORLD,
     "            key = (ws, id(machine), state)\n",
     "            key = (ws, id(machine))\n"),
    # a dry run of a release goes on to the commit: it is logged, and made pending or live like a release
    ("dry_run_release_is_made", WORLD,
     "        if dry_run:\n            return report\n        return self._commit_release(name, by, report, machine, text, first)\n",
     "        return self._commit_release(name, by, report, machine, text, first)\n"),
]

NEEDS = {"postgres_keyword_statistics_count_hidden_passages": "postgres"}  # the code the fault is in runs only on a PostgreSQL store

# Which checks of the evaluation are expected to kill each fault (grid, release_check, release_attempts, walks: the person-move walk sets,
# P7, P7b), and why; an empty list is a fault no check of the evaluation reaches, with the reason.
EXPECTED = {
    "approval_by_the_releaser_accepted": (["release_attempts"], "self_approval; the release check always approves as a second person"),
    "approval_digest_checked_for_form_only": (["release_attempts"], "wrong_digest; the release check always gives the right digest"),
    "approve_right_not_rechecked_at_commit": (["release_attempts"], "right_lost_before_commit: the step takes the approver's right away after the approval's "
                                                                    "first check of the person and before its commit (a controlled interleaving); the check before "
                                                                    "the commit alone refuses an approver who never held the right"),
    "pending_ttl_read_as_milliseconds": (["release_attempts"], "ttl_before (a controlled clock: 24 h less 60 s finds it expired); the release check approves at once"),
    "approved_release_does_not_replace_pending": (["release_attempts"], "replaced; the release check never leaves a release pending while another goes live"),
    "identical_pending_release_allowed": (["release_attempts"], "identical_pending; the release check never releases a version twice while pending"),
    "release_compatibility_check_skipped": (["release_attempts"], "incompatible, blocking_state; the release check's versions are compatible by construction"),
    "missing_documents_skipped_at_release": (["release_attempts"], "missing_at_release (a world opened from an in-memory repository); the release check's worlds have no "
                                                                   "repository. Two patches: the commit makes its checks again only when the first evaluation found "
                                                                   "no reasons, so the evaluation's check alone, or the commit's alone, still refuses"),
    "missing_documents_skipped_at_approval": (["release_attempts"], "missing_at_approval; two patches for the same reason (the approval's evaluation and its commit)"),
    "rules_changed_ignores_initial": (["release_attempts"], "only_initial; the release check's versions change the access rules, which still need a second person"),
    "rules_changed_ignores_create": (["release_attempts"], "only_create; the same"),
    "rules_changed_ignores_default_access": (["release_attempts"], "only_default_access, on the way back (own to deny gives nobody more, so only rules_changed asks for "
                                                                   "a second person); the way there gives people more and is pending for that reason too"),
    "rules_changed_ignores_attributes": (["release_attempts"], "only_attributes; the same as only_initial"),
    "reload_runs_last_kept_version": (["release_attempts"], "reload; the release check never reloads a world"),
    "rollback_by_hash_ignored": (["release_check", "release_attempts"], "the release check's rollback and the attempts' rollback are releases by hash"),
    "outside_event_takes_a_persons_action": (["release_attempts"], "event_at_person_action: the host fires an outside event at each action the workflow file "
                                                                   "gives a person; the grid and the walks fire only the events the workflow names"),
    "one_vote_per_round_not_enforced": (["grid"], "knowledge_asset: a member who has voted is asked the other action and the same one again"),
    "signature_not_bound_to_the_digest": (["grid"], "card7_official_document: the grid asks the signature over the version before the newest"),
    "search_asks_every_unit": (["units_asked"], "the units the search opens are counted and compared with the units of the documents the oracle lets the "
                                                "person find; the answers and rankings stay the same, so no other check sees it"),
    "postgres_keyword_statistics_count_hidden_passages": (["P7b"], "on PostgreSQL only (DATABASE_URL set): P7b ranks over a repository with hidden "
                                                                    "passages; the in-memory runs do not run this code"),
    "approved_release_not_settled": (["release_attempts"], "approved_twice: B approves the same release a second time"),
    "releaser_right_to_release_not_rechecked": (["release_attempts"], "releaser_lost_right: the host takes A's right to release away while A's release is pending. "
                                                                       "Two patches: the check before the commit and the commit's own, for the reason above"),
    "first_release_taken_as_on_record": (["release_attempts"], "first_release: a world with an empty repository releases its workflow for the first time"),
    "rules_changed_ignores_access_rules": (["release_attempts"], "only_access (and replaced, which releases V2: only the access rules differ); the way back from it "
                                                                  "gives people more, the way there gives them less"),
    "rules_changed_ignores_guidance": (["release_attempts"], "only_guidance: a guidance change gives nobody more, so only rules_changed asks for a second person"),
    "rules_changed_ignores_transitions": (["release_attempts"], "only_transitions, on the way that gives nobody a new action"),
    "release_check_not_made_again_at_release_commit": (["release_attempts"], "blocking_before_release_commit: the step moves the documents after the release's "
                                                                              "evaluation and before its commit (a controlled interleaving)"),
    "release_check_not_made_again_at_approval_commit": (["release_attempts"], "blocking_before_approval_commit: the same, between the approval's evaluation and its commit"),
    "comments_only_release_does_not_replace_pending": (["release_attempts"], "comments_meanwhile: a comments-only version goes live while V is pending (Q15)"),
    "approval_without_digest_accepted": (["release_attempts"], "missing_digest: B approves with no digest"),
    "release_rights_not_checked": (["release_attempts"], "rights_refusals: the host grants the rights to `author`, to an unknown address, and to nobody (None)"),
    "dry_run_release_is_made": (["release_attempts"], "dry_run: a dry run of V, then V released for real"),
    "planned_default_deny_ignored": (["grid", "visible_oracle"], "the listing and search channels of the grid (list, tool_list, keyword, semantic, hybrid, tool_search) go through "
                                              "`visible`, the planned decision; opening does not, so it still agrees. Unit test: "
                                              "test_access_planned.py::test_the_planned_decision_is_the_decision[deny]; visible_oracle compares `visible` with the oracle directly"),
    "planned_cache_ignores_state": (["visible_oracle"], "visible_oracle compares `world.visible(person)` with the oracle, person by person and mode by mode, "
                                                        "on the utility world of 8 documents in different states, where one plan serves documents of "
                                                        "several states. The grid, the walks and the release check hold one document per world; P7 compares "
                                                        "two rankings that both go through the same `visible`. Unit tests: test_visible_planned_world.py"),
}

# The attempt kinds of `evalkit.release_attempts` a fault is put there to make differ (a kill by another kind is reported apart, with why).
ONLY_KINDS = ("only_initial", "only_create", "only_default_access", "only_attributes", "only_access", "only_guidance", "only_transitions")
KILL_KINDS = {
    "approval_by_the_releaser_accepted": ("self_approval",), "approval_digest_checked_for_form_only": ("wrong_digest",),
    "approve_right_not_rechecked_at_commit": ("right_lost_before_commit",), "pending_ttl_read_as_milliseconds": ("ttl_before",),
    "approved_release_does_not_replace_pending": ("replaced",), "identical_pending_release_allowed": ("identical_pending",),
    "release_compatibility_check_skipped": ("incompatible", "blocking_state", "blocking_before_release_commit", "blocking_before_approval_commit"),
    "missing_documents_skipped_at_release": ("missing_at_release",), "missing_documents_skipped_at_approval": ("missing_at_approval",),
    "rules_changed_ignores_initial": ("only_initial",), "rules_changed_ignores_create": ("only_create",),
    "rules_changed_ignores_default_access": ("only_default_access",), "rules_changed_ignores_attributes": ("only_attributes",),
    "reload_runs_last_kept_version": ("reload",), "rollback_by_hash_ignored": ("rollback", *ONLY_KINDS),
    "outside_event_takes_a_persons_action": ("event_at_person_action",), "approved_release_not_settled": ("approved_twice",),
    "releaser_right_to_release_not_rechecked": ("releaser_lost_right",), "first_release_taken_as_on_record": ("first_release",),
    "rules_changed_ignores_access_rules": ("only_access", "replaced"), "rules_changed_ignores_guidance": ("only_guidance",),
    "rules_changed_ignores_transitions": ("only_transitions",),
    "release_check_not_made_again_at_release_commit": ("blocking_before_release_commit",),
    "release_check_not_made_again_at_approval_commit": ("blocking_before_approval_commit",),
    "comments_only_release_does_not_replace_pending": ("comments_meanwhile",), "approval_without_digest_accepted": ("missing_digest",),
    "release_rights_not_checked": ("rights_refusals",), "dry_run_release_is_made": ("dry_run",),
}
# Kinds that differ for a reason other than the one the fault is put there for, and why (named in the row, never hidden).
ALSO_DIFFERS = {
    ("reload_runs_last_kept_version", "missing_at_approval"): "the scenario drops a document from the world behind the engine's back; the approval that "
        "finds it missing expires the release, the store then puts the world back from the repository (recover, restore), and that load runs the "
        "faulty loader: a second real path through the same fault, not a leak between scenarios",
}
# The kinds that release V (the release check's "reversed" version: every state's access rules in reverse order and its guidance changed). On a
# workflow whose states each hold one access rule (card1), reversing them changes nothing, so V differs from the version in force in its
# guidance alone, and a fault that leaves the guidance out of what needs a second person makes every one of them go live at once.
V_KINDS = ("self_approval", "wrong_digest", "no_right", "right_lost_before_commit", "ttl_before", "ttl_after", "replaced", "identical_pending",
           "rollback", "approved_twice", "releaser_lost_right", "comments_meanwhile", "missing_digest", "dry_run", "missing_at_release",
           "missing_at_approval", "reload")
ALSO_DIFFERS.update({("rules_changed_ignores_guidance", k): "it releases V, which on a workflow whose states each hold one access rule (card1) "
                     "differs from the version in force in its guidance alone (see V_KINDS)" for k in V_KINDS})
ALSO_DIFFERS.update({
    ("release_compatibility_check_skipped", "only_transitions"): "the only_transitions version changes an action that documents hold people's parts of (on card7, the "
        "`pass` of approve); the expected answer is refused by the release check the fault skips: the same fault on another path",
    **{("rules_changed_ignores_transitions", k): "the blocking version changes a counted action's `pass` when the step records a part (card7, "
       "knowledge_asset): a change of the transitions alone, which the fault makes go live at once" for k in ("blocking_state", "blocking_before_approval_commit")},
})

ATTEMPTS = "release_attempts"
UNITS = "units_asked"
VISIBLE = "visible_oracle"
ROUNDS = "round_moves"


def fault_names() -> list[str]:
    return [m[0] for m in ADDED_MUTANTS]


def patches(name: str) -> int:
    """How many patches a fault is written as (one change the engine makes in several places of one file)."""
    old = next(m[2] for m in ADDED_MUTANTS if m[0] == name)
    return len(old) if isinstance(old, tuple) else 1


def apply(name: str, dest: Path) -> None:
    """Puts the fault `name` into the copy of `src` under `dest`; every patch of it must match exactly once."""
    for n, rel, old, new in ADDED_MUTANTS:
        if n == name:
            f = dest / rel
            text = f.read_text(encoding="utf-8")
            olds, news = (old, new) if isinstance(old, tuple) else ((old,), (new,))
            for o, w in zip(olds, news, strict=True):
                if text.count(o) != 1:
                    raise SystemExit(f"{name}: a patch matches {text.count(o)} times in {rel}, not once")
                text = text.replace(o, w)
            f.write_text(text, encoding="utf-8")
            return
    raise KeyError(name)


def _env(d: str) -> dict:
    return {**os.environ, "PYTHONPATH": f"{d}/src:{ROOT}/eval:{ROOT}/.vendor:" + os.environ.get("PYTHONPATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}


@contextmanager
def _copy(name: str | None):
    """A temporary copy of `src` with the fault `name` in it (none: the clean copy)."""
    with tempfile.TemporaryDirectory() as d:
        shutil.copytree(ROOT / "src", Path(d) / "src", ignore=shutil.ignore_patterns("__pycache__"))
        if name:
            apply(name, Path(d))
        yield d


def run_grid(workflow: str, name: str | None) -> tuple[int, str]:
    """As `system_mutants.run_grid`, on a copy with an added fault."""
    with _copy(name) as d:
        counts = Path(d) / "counts.json"
        out = base._run([sys.executable, "-m", "evalkit.run", workflow, "--brief", "--no-http", "--counts", str(counts)], _env(d), 1800)
        if out.returncode != 0 or not counts.exists():
            return -1, (out.stderr.strip().splitlines() or [f"exit {out.returncode}, no counts written"])[-1][:200]
        return int(json.loads(counts.read_text())["disagreements"]), (out.stdout.strip().splitlines() or [""])[-1]


def run_release(workflow: str, name: str | None) -> tuple[int, str, int, int]:
    """As `system_mutants.run_release`: (differing answers, last line, situations with a difference, RulesDiverged)."""
    with _copy(name) as d:
        results = Path(d) / "release.json"
        out = base._run([sys.executable, "-m", "evalkit.release_check", workflow, "--brief", "--json", str(results)], _env(d), 1800)
        if out.returncode != 0 or not results.exists():
            return -1, (out.stderr.strip().splitlines() or [f"exit {out.returncode}, no results written"])[-1][:200], 0, 0
        rows = json.loads(results.read_text())
        return (sum(r["disagreements"] for r in rows), out.stdout.strip().splitlines()[-1], sum(r["differing_situations"] for r in rows),
                sum(r["rules_diverged"] for r in rows))


def run_probe7(workflow: str, name: str | None) -> tuple[str, dict]:
    """As `system_mutants.run_probe7`: (the line, the statuses of P7 and P7b)."""
    code = ("import json, sys; from evalkit import probes; r = probes.p7_hidden_changes_ranking(sys.argv[1]); r2 = probes.p7b_cross_unit_ranking(); "
            "open(sys.argv[2], 'w').write(json.dumps({x.probe: {'status': x.status, 'counts': x.counts} for x in (r, r2)})); "
            "print('P7', r.status, r.counts, '| P7b', r2.status, r2.counts)")
    with _copy(name) as d:
        results = Path(d) / "probe.json"
        out = base._run([sys.executable, "-W", "ignore", "-c", code, workflow, str(results)], _env(d), 600)
        line = (out.stdout.strip().splitlines() or ["P7 crashed " + out.stderr.strip()[-100:]])[-1]
        if out.returncode != 0 or not results.exists():
            return line, {p: "crashed" for p in base.PROBES}
        got = json.loads(results.read_text())
        return line, {p: got[p]["status"] for p in base.PROBES}


ATTEMPTS_STORE = ("memory", None)  # the store the release attempts run on (`--repo`, `--pool` of `main`)


def run_attempts(workflow: str, name: str | None, repo: str | None = None, pool: int | None = None) -> tuple[int, str, dict | None]:
    """(disagreements, last line, the summary) of the release attempts on a copy with the fault, on the store `repo` (memory or postgres;
    None: `ATTEMPTS_STORE`), read through a pool of `pool` connections when given; disagreements -1 when the run fails, -2 when
    it cannot start because the expected answers (`evalkit.oracle.releases`, `evalkit.oracle.release_steps`) are not on the tree. An engine error inside a scenario is a
    failed run (-1), never a kill."""
    with _copy(name) as d:
        results = Path(d) / "attempts.json"
        repo, pool = (repo, pool) if repo is not None else ATTEMPTS_STORE
        store = ["--repo", repo, *(["--pool", str(pool)] if pool else [])]
        out = base._run([sys.executable, "-m", "evalkit.release_attempts", workflow, "--brief", "--json", str(results), *store], _env(d), 3600)
        if out.returncode == 2 and not results.exists():
            return -2, "not run: the expected answers (evalkit.oracle.releases, evalkit.oracle.release_steps) are not on this tree", None
        if out.returncode != 0 or not results.exists():
            return -1, (out.stderr.strip().splitlines() or [f"exit {out.returncode}, no results written"])[-1][:200], None
        rows = json.loads(results.read_text())
        if any(r["errors"] for r in rows):
            return -1, f"{sum(r['errors'] for r in rows)} scenarios raised in the engine: {rows[0]['first'][:1]}"[:200], rows[0] if len(rows) == 1 else None
        return sum(r["disagreements"] for r in rows), out.stdout.strip().splitlines()[-1], rows[0] if len(rows) == 1 else None


def run_visible(workflow: str, name: str | None) -> tuple[int, str]:
    """(visible sets that differ from the oracle, last line) of `evalkit.visible_oracle` on a copy with the fault; -1 when the run fails."""
    with _copy(name) as d:
        results = Path(d) / "visible.json"
        out = base._run([sys.executable, "-m", "evalkit.visible_oracle", workflow, "--json", str(results)], _env(d), 600)
        if out.returncode != 0 or not results.exists():
            return -1, (out.stderr.strip().splitlines() or [f"exit {out.returncode}, no results written"])[-1][:200]
        return sum(r["disagreements"] for r in json.loads(results.read_text())), out.stdout.strip().splitlines()[-1]


def run_rounds(workflow: str, name: str | None) -> tuple[int, str]:
    """(steps of `evalkit.round_moves` that differ from the oracle, last line) on a copy with the fault; -1 when the run fails. The walks are on
    the fixture workflow, not on `workflow`: the same for every workflow."""
    with _copy(name) as d:
        results = Path(d) / "rounds.json"
        out = base._run([sys.executable, "-m", "evalkit.round_moves", "--json", str(results)], _env(d), 600)
        if out.returncode != 0 or not results.exists():
            return -1, (out.stderr.strip().splitlines() or [f"exit {out.returncode}, no results written"])[-1][:200]
        return sum(r["disagreements"] for r in json.loads(results.read_text())), out.stdout.strip().splitlines()[-1]


def run_units(workflow: str, name: str | None) -> tuple[int, str]:
    """(searches that open other units than those of the visible documents, last line) of `evalkit.units_asked` on a copy with the fault;
    -1 when the run fails."""
    with _copy(name) as d:
        results = Path(d) / "units.json"
        out = base._run([sys.executable, "-m", "evalkit.units_asked", workflow, "--json", str(results)], _env(d), 600)
        if out.returncode != 0 or not results.exists():
            return -1, (out.stderr.strip().splitlines() or [f"exit {out.returncode}, no results written"])[-1][:200]
        return sum(r["disagreements"] for r in json.loads(results.read_text())), out.stdout.strip().splitlines()[-1]


def kill_kinds(name: str, attempts: dict | None) -> dict:
    """Per fault: the attempt kinds that differ (disagreements by kind), the kinds the fault is there to make differ, the others with the reason
    when one is known, whether the kill is clean (the intended kinds differ and no other does, or the others are explained), and the first
    differences the run kept."""
    by_kind = {k: v["disagreements"] for k, v in ((attempts or {}).get("by_kind") or {}).items() if v["disagreements"]}
    intended = KILL_KINDS.get(name, ())
    other = {k: ALSO_DIFFERS.get((name, k), "not explained") for k in by_kind if k not in intended}
    return {"differing_kinds": by_kind, "intended_kinds": list(intended), "other_kinds": other,
            "clean_kill": bool(set(by_kind) & set(intended)) and all(why != "not explained" for why in other.values()),
            "release_attempts_first": (attempts or {}).get("first", [])}


def classify(n: int, r: int, rs: int, rd: int, a: int, probe_status: dict | None = None, gate: dict | None = None, probe_line: str = "", u: int = 0, vis: int = 0, rm: int = 0) -> dict:
    """`system_mutants.classify` with the release attempts beside the grid and the release check: `a` disagreements with the expected answers
    (a kill when above 0), -1 a failed run (never a kill), -2 not run (no expected answers on the tree: neither a kill nor a failed run). `u`: the
    searches of `evalkit.units_asked` that open other units than those of the visible documents, `vis`: the visible sets of
    `evalkit.visible_oracle` that differ from the oracle, `rm`: the steps of `evalkit.round_moves` that differ from the oracle (each a kill
    when above 0; -1 a failed run)."""
    row = base.classify(n, r, rs, rd, probe_status, gate, probe_line)
    row["killed_by"] = [*row["killed_by_grid_release_check"], *([ATTEMPTS] if a > 0 else []), *([UNITS] if u > 0 else []), *([VISIBLE] if vis > 0 else []), *([ROUNDS] if rm > 0 else []), *row["probe_kills"]]
    crashed = n < 0 or r < 0 or a == -1 or u == -1 or vis == -1 or rm == -1
    row["verdict"] = base._verdict(row["killed_by"], crashed)
    if row["verdict"] == "survived" and a == -2:
        row["verdict"] = "not_run"  # nothing killed it and the release attempts could not run: not a survivor
    row["release_attempts_disagreements"] = a
    row["release_attempts_run"] = {-2: "not_run", -1: "crashed"}.get(a, "run")
    row["units_asked_disagreements"] = u
    row["visible_oracle_disagreements"] = vis
    row["round_moves_disagreements"] = rm
    return row


def clean_is_reliable(clean: dict) -> bool:
    return (base.clean_is_reliable(clean) and clean.get("release_attempts_disagreements", 0) <= 0 and clean.get("release_attempts_disagreements") != -1
            and clean.get("units_asked_disagreements", 0) == 0 and clean.get("visible_oracle_disagreements", 0) == 0
            and clean.get("round_moves_disagreements", 0) == 0)


def tally(rows: list[dict]) -> dict:
    """`system_mutants.tally`, with the release attempts' kills and the faults not run (they need PostgreSQL) counted apart."""
    run = [r for r in rows if r["verdict"] != "not_run"]
    out = base.tally(run)
    out["not_run"] = sum(r["verdict"] == "not_run" for r in rows)
    out["rows"] = len(rows)
    for check in (ATTEMPTS, UNITS, VISIBLE, ROUNDS):
        kills = out[f"{check}_kills"] = {"only": 0, "also": 0, "faults": []}
        for row in run:
            if row.get("unreliable") or row["verdict"] != "killed" or check not in row["killed_by"]:
                continue
            kills["only" if row["killed_by"] == [check] else "also"] += 1
            if row["fault"] not in kills["faults"]:
                kills["faults"].append(row["fault"])
    return out


USAGE = "usage: python -m evalkit.system_mutants_added [workflow ...] [--json OUT.json] [--jobs N] [--faults a,b] [--allow-dirty] [--repo memory|postgres] [--pool N]"


def _runs(pool, wf: str, name: str | None) -> tuple:
    return (pool.submit(run_grid, wf, name), pool.submit(run_release, wf, name), pool.submit(run_probe7, wf, name), pool.submit(run_attempts, wf, name),
            pool.submit(run_units, wf, name), pool.submit(run_visible, wf, name),
            pool.submit(run_rounds, wf, name))


def main(argv: list[str]) -> None:
    os.environ["STATEGATE_PATHS_CACHE"] = "off"
    from .commit_record import commit_record, require_clean

    args = list(argv)
    if args and args[0] == "walks":
        return walks(args[1:])
    allow_dirty = "--allow-dirty" in args
    if allow_dirty:
        args.remove("--allow-dirty")
    out_file = faults = None
    repo, pool = "memory", None
    for flag in ("--json", "--faults", "--repo", "--pool"):
        if flag in args:
            i = args.index(flag)
            if i + 1 >= len(args):
                raise SystemExit(f"{flag} needs a value\n{USAGE}")
            if flag == "--json":
                out_file = args[i + 1]
            elif flag == "--faults":
                faults = args[i + 1].split(",")
            elif flag == "--repo":
                repo = args[i + 1]
            else:
                pool = int(args[i + 1])
            del args[i:i + 2]
    if repo not in ("memory", "postgres") or (pool is not None and repo != "postgres") or (repo == "postgres" and not os.environ.get("DATABASE_URL")):
        raise SystemExit(f"--repo is memory or postgres (postgres needs DATABASE_URL); --pool needs --repo postgres\n{USAGE}")
    global ATTEMPTS_STORE
    ATTEMPTS_STORE = (repo, pool)
    faults = faults or fault_names()
    unknown = sorted(set(faults) - set(fault_names()))
    if unknown:
        raise SystemExit(f"not added faults: {unknown}\n{USAGE}")
    jobs = base._jobs(args)
    if jobs > 1 and os.environ.get("DATABASE_URL"):
        raise SystemExit("--jobs above 1 runs in memory only: unset DATABASE_URL, since the runs would share one database")
    record = commit_record()
    require_clean(record, allow_dirty)
    workflows = args or ["card1_policy_analysis_simple"]
    postgres = bool(os.environ.get("DATABASE_URL"))
    pool = ThreadPoolExecutor(max_workers=jobs)
    try:
        runs = {}
        for wf in workflows:
            runs[wf, None] = _runs(pool, wf, None)
            for name in faults:
                if NEEDS.get(name) == "postgres" and not postgres:
                    continue
                runs[wf, name] = _runs(pool, wf, name)
        rows, clean, timed_out = _collect(workflows, faults, runs, postgres, out_file, record, jobs)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    if out_file:
        write_json(out_file, workflows, faults, rows, clean, record, complete=True, jobs=jobs, timed_out=timed_out)
    if timed_out:
        print(f"{len(timed_out)} runs timed out: " + "; ".join(f"{t['workflow']} {t['fault'] or 'clean copy'} {t['check']}" for t in timed_out), flush=True)
        raise SystemExit(3)


def _collect(workflows, faults, runs, postgres, out_file, record, jobs):
    rows, clean, timed_out = [], {}, []

    def note(wf, name, check, text):
        if "timed out after" in text:
            timed_out.append({"workflow": wf, "fault": name, "check": check})

    for wf in workflows:
        g, rel, pr, at, un, vi, ro = runs[wf, None]
        n, line = g.result()
        r, rline, rs, rd = rel.result()
        cprobe, cstatus = pr.result()
        a, aline, attempts = at.result()
        u, uline = un.result()
        vis, vline = vi.result()
        rm, rmline = ro.result()
        for check, text in (("grid", line), ("release_check", rline), ("probe", cprobe), (ATTEMPTS, aline), (UNITS, uline), (VISIBLE, vline), (ROUNDS, rmline)):
            note(wf, None, check, text)
        gate = base.probe_gate(cstatus)
        clean[wf] = {"grid_disagreements": n, "release_check_differing_answers": r, "release_check_differing_situations": rs, "rules_diverged": rd,
                     "release_attempts_disagreements": a, "release_attempts_line": aline, "release_attempts": attempts,
                     "units_asked_disagreements": u, "units_asked_line": uline, "visible_oracle_disagreements": vis, "visible_oracle_line": vline,
                     "round_moves_disagreements": rm, "round_moves_line": rmline,
                     "probe_p7": cprobe, "probe_p7_status": cstatus, "probe_as_killer": gate}
        reliable = clean_is_reliable(clean[wf])
        print(f"{wf}: clean copy -> {n} disagreements; release check {r} disagreements, {rd} RulesDiverged; release attempts {aline}; units asked {uline}; visible {vline}; round moves {rmline}"
              + ("" if reliable else "  (THE CLEAN COPY DISAGREES OR FAILED: its faults are unreliable)"), flush=True)
        for name in faults:
            if (wf, name) not in runs:
                row = {"workflow": wf, "fault": name, "verdict": "not_run", "killed_by": [], "why": "the fault is in code only a PostgreSQL store runs; DATABASE_URL is unset",
                       "expected_killers": EXPECTED[name][0], "unreliable": False}
                print(f"{wf}: {name} -> not run (needs PostgreSQL)", flush=True)
                rows.append(row)
                continue
            g, rel, pr, at, un, vi, ro = runs[wf, name]
            n, line = g.result()
            r, rline, rs, rd = rel.result()
            probe, probe_status = pr.result()
            a, aline, attempts_f = at.result()
            u, uline = un.result()
            vis, vline = vi.result()
            rm, rmline = ro.result()
            for check, text in (("grid", line), ("release_check", rline), ("probe", probe), (ATTEMPTS, aline), (UNITS, uline), (VISIBLE, vline), (ROUNDS, rmline)):
                note(wf, name, check, text)
            row = classify(n, r, rs, rd, a, probe_status, gate, probe, u, vis, rm)
            expected = EXPECTED[name][0]
            verdict = row["verdict"] + (" by " + ", ".join(row["killed_by"]) if row["killed_by"] else "")
            print(f"{wf}: {name} -> {verdict} (expected: {', '.join(expected) or 'not reached'}); grid {n}, release check {r}/{rd}, "
                  f"release attempts {a}, units asked {u}, visible {vis}, round moves {rm}, probe {probe}", flush=True)
            kinds = kill_kinds(name, attempts_f)
            if kinds["differing_kinds"]:
                print(f"    release attempts by kind: {kinds['differing_kinds']}; intended {list(kinds['intended_kinds'])}"
                      + (f"; also {kinds['other_kinds']}" if kinds["other_kinds"] else ""), flush=True)
            rows.append({"workflow": wf, "fault": name, **row, **kinds, "expected_killers": expected, "probe_p7": probe, "probe_p7_status": probe_status,
                         "release_attempts_line": aline, "units_asked_line": uline, "visible_oracle_line": vline, "round_moves_line": rmline, "unreliable": not reliable})
            if out_file:
                write_json(out_file, workflows, faults, rows, clean, record, complete=False, jobs=jobs, timed_out=timed_out)
    return rows, clean, timed_out


def write_json(path, workflows, faults, rows, clean, record, complete=True, jobs=1, timed_out=None) -> None:
    Path(path).write_text(json.dumps({"tool": "evalkit.system_mutants_added", "commit": record["commit"], "provenance": record, "complete": complete,
                                      "workflows": workflows, "faults": faults, "patches": {f: patches(f) for f in faults}, "expected": {f: {"killers": EXPECTED[f][0], "why": EXPECTED[f][1]} for f in faults},
                                      "needs": {f: NEEDS[f] for f in faults if f in NEEDS}, "postgres": bool(os.environ.get("DATABASE_URL")),
                                      "jobs": jobs, "timed_out": list(timed_out or []), "clean": clean, "summary": tally(rows), "rows": rows},
                                     indent=1, default=str), encoding="utf-8")


# ── the person-move walk sets, on the added faults ─────────────────────────────────────────────────────


@contextmanager
def _added_in_system_fault():
    """`evalkit.coverage.system_fault` with the added faults in place of the nine (its module `system_mutants` swapped, in this process only,
    for one that holds the added list and puts its faults in); the module is put back afterwards."""
    from .coverage import system_fault

    held = system_fault.system_mutants
    system_fault.system_mutants = SimpleNamespace(MUTANTS=ADDED_MUTANTS, apply=apply)
    try:
        yield system_fault
    finally:
        system_fault.system_mutants = held


def walks(argv: list[str]) -> None:
    """`evalkit.coverage.system_fault` (its run and its `merge`) on the added faults."""
    with _added_in_system_fault() as system_fault:
        system_fault.main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
