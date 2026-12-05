"""Two features of the language that none of the eight workflow files uses, each run through the request grid against the oracle on every
channel, as the eight are: an access rule whose search answer differs from its open answer (`find` ≠ `serve`), and `default_access: own`.
The workflows are copies kept beside this test (tests/fixtures/feature_grids/); the files in workflows/ are not changed.

The PostgreSQL runs need DATABASE_URL; without it they are skipped, like every PostgreSQL test of the repository."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from evalkit import paths as P
from evalkit.people import extend, policy_terms
from evalkit.run import READ, Run
from evalkit.worlds import load_spec

FIX = Path(__file__).parent / "fixtures" / "feature_grids"
FIND = FIX / "regulation_find_differs.yml"
OWN = FIX / "card1_default_own.yml"
# card 1's workspace gives two people a role: a member of the unit (editor) and a person of another unit (viewer); the author has none
OWN_WORKSPACES = {"w": {"org": "O1", "members": {"staff": "editor", "other": "viewer"}}}
# two more people with no role: one the document is opened to (invited), one who can be named as helper (group helpers)
OWN_PEOPLE = {"inv": {"org": "O1", "unit": "U2"}, "holder": {"org": "O1", "unit": "U2", "groups": ["helpers"]}}


def spec_for(kind: str):
    if kind == "find":
        spec = replace(load_spec("regulation_single"), workflow_file=FIND)
    else:
        base = load_spec("card1_policy_analysis_simple")
        spec = replace(base, workflow_file=OWN, workspaces=OWN_WORKSPACES, people={**base.people, **OWN_PEOPLE}, invited=["inv"])
    extend(spec, policy_terms(spec.workflow_path))
    return spec


def grid(kind: str, repo: str = "memory") -> Run:
    spec = spec_for(kind)
    ps = P.generate(spec.workflow, spec=spec)
    return Run(spec.workflow, ps=ps, repo=repo, everyone=True).run()


@pytest.fixture(scope="module", params=["find", "own"])
def memory_run(request):
    return request.param, grid(request.param)


def _changed(shipped: str, copy: Path) -> tuple[list[str], list[str]]:
    """The lines of workflows/<shipped> the copy removes, and the lines it adds, leaving out the copy's own header comment."""
    import difflib

    old = (Path(__file__).parent.parent / "workflows" / shipped).read_text().splitlines()
    rows = list(difflib.ndiff(old, copy.read_text().splitlines()))
    removed = [l[2:] for l in rows if l.startswith("- ")]
    added = [l[2:] for l in rows if l.startswith("+ ") and not l[2:].startswith("#")]
    return removed, added


def test_the_copies_differ_from_the_workflow_files_in_the_one_feature_only():
    assert _changed("regulation_single.yml", FIND) == (
        ["        find: latest"],
        ["        find: { from: working_draft }  # a search shows the draft as it was when last sent back for revision: find differs from serve"])
    assert _changed("card1_policy_analysis_simple.yml", OWN) == (
        ["default_access: deny"],
        ["default_access: own                 # a person no rule covers who has standing (a role, invited, the author or a current slot holder) reads the latest version",
         "      comment: { to: working_document, by: anyone, assign: { helper: { from: { group: helpers }, min: 1, max: 1 } } }   # anyone with standing; names a helper, who gets standing"])


def test_the_grid_agrees_with_the_oracle_on_every_channel_in_memory(memory_run):
    kind, run = memory_run
    assert run.records and run.disagreements() == [], (kind, run.disagreements()[:5])
    assert not run.step_findings, (kind, run.step_findings[:3])
    channels = {r["channel"] for r in run.records}
    every = {*READ, "action"}  # every read channel of the grid (run.READ) and the actions
    # creation is asked where the workflow has a `create` rule: the regulation has one, card 1 has none (as in workflows/)
    assert channels == (every | {"create"} if kind == "find" else every), channels
    assert run.http_findings and all(f.get("same_status_and_body") and f.get("same_tool_result") for f in run.http_findings), run.http_findings


def test_a_search_shows_another_version_than_the_one_opened(memory_run):
    """(find) In review after a revision and a new upload, the team opens the newest draft and a search shows the draft as it was when it
    was sent back; the grid asked both and the oracle expected both."""
    kind, run = memory_run
    if kind != "find":
        pytest.skip("the find copy only")
    opened = {(r["path"], r["index"], r["person"]): r["want"] for r in run.records if r["channel"] == "get"}
    found = {(r["path"], r["index"], r["person"]): r["want"] for r in run.records if r["channel"] == "keyword"}
    differ = [k for k in opened if k in found and opened[k] and found[k] and opened[k] != found[k]]
    assert differ, "no situation where the search answer differs from the open answer"


def test_a_person_no_rule_covers_reads_the_latest_version_under_own(memory_run):
    """(own) In the working document only the author is covered; a unit member with a role in the workspace is covered by no rule and,
    under own, opens the latest version; a person with no role gets nothing."""
    kind, run = memory_run
    if kind != "own":
        pytest.skip("the own copy only")
    rows = [r for r in run.records if r["channel"] == "get" and r["state"] == "working_document"]
    staff = [r for r in rows if r["person"] == "staff"]
    ext = [r for r in rows if r["person"] == "ext"]
    assert staff and all(r["want"] for r in staff), "the unit member with a role is not given the document"
    assert ext and not any(r["want"] for r in ext)


def own_cases(run) -> dict[str, dict[str, int]]:
    """(own) The people with standing but no role, in the grid's records: the invited person, the author, the helper once named. For each,
    the requests of an action granted and refused, and the reads (get) given and not given, in the situations where they have standing."""
    named = {(r["path"], r["index"]) for r in run.records if r["channel"] == "action" and r["person"] == "holder" and r["target"] == "comment" and r["want"]}
    out = {}
    for who, where in (("inv", None), ("analyst", None), ("holder", named)):
        rows = [r for r in run.records if r["person"] == who and (where is None or (r["path"], r["index"]) in where)]
        out[who] = {"actions_granted": sum(1 for r in rows if r["channel"] == "action" and r["want"]),
                    "actions_refused": sum(1 for r in rows if r["channel"] == "action" and not r["want"]),
                    "reads_given": sum(1 for r in rows if r["channel"] == "get" and r["want"]),
                    "reads_not_given": sum(1 for r in rows if r["channel"] == "get" and not r["want"])}
    return out


def test_standing_without_a_role_is_exercised_for_acting_and_reading_under_own(memory_run):
    """(own) The invited person with no role acts under `by: anyone`; the author has no role; the helper, once named, has standing and no
    role. Each acts and is asked to read in the grid, so the read rule for people with standing and no role is exercised whatever it is."""
    kind, run = memory_run
    if kind != "own":
        pytest.skip("the own copy only")
    cases = own_cases(run)
    for who in ("inv", "analyst", "holder"):
        assert cases[who]["actions_granted"] > 0, (who, cases[who])
        assert cases[who]["reads_given"] + cases[who]["reads_not_given"] > 0, (who, cases[who])
    assert any(r["person"] == "inv" and r["target"] == "comment" and r["want"] for r in run.records if r["channel"] == "action")
    assert any(r["person"] == "holder" and r["target"] == "comment" and not r["want"] for r in run.records if r["channel"] == "action")  # before being named
    # what they read: no access rule covers inv or holder, so under own each read given is the latest version there, the highest version the
    # grid asks of the document in that situation
    latest = {}
    for r in run.records:
        if r["channel"] == "get_version":
            doc, v = str(r["target"]).rsplit("@", 1)
            key = (r["path"], r["index"], doc)
            latest[key] = max(latest.get(key, 0), int(v))
    named = {(r["path"], r["index"]) for r in run.records if r["channel"] == "action" and r["person"] == "holder" and r["target"] == "comment" and r["want"]}
    reads = [r for r in run.records if r["channel"] == "get" and r["want"] and (r["person"] == "inv" or (r["person"] == "holder" and (r["path"], r["index"]) in named))]
    assert reads and all(list(r["want"]) == [(r["target"], latest[(r["path"], r["index"], r["target"])])] for r in reads), [r for r in reads[:3]]


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="needs DATABASE_URL")
@pytest.mark.parametrize("kind", ["find", "own"])
def test_the_grid_agrees_with_the_oracle_on_postgres(kind):
    run = grid(kind, repo="postgres")
    assert run.records and run.disagreements() == [], (kind, run.disagreements()[:5])
    assert not run.step_findings
