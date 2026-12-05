"""The change study end to end on the request-grid walks: `drive.sh` over the fifteen changes and the controls, in a copy of the
repository, must report every change equal and every control detected or showing a difference (about five minutes).

Also: the counts of histories that are not reachable after a release follow from the histories themselves, and the numbers of
distinct histories of the walks are pinned (a regression lock on the walk sets, not evidence for the study's results)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CS = ROOT / "eval" / "results" / "change_study"
CHANGES = [f"C{i}" for i in range(15)]
CONTROLS = ["P1_version", "N1_create_by", "N2_create_assign", "N3_choose", "N4_c3_wrong_note", "N5_committee_size", "N6_c11_all_levels",
            "N7_c14_pass3", "W1", "W2", "W3", "W4", "T1_notetaker", "T2_participants"]


def _before(workflow: str) -> Path:
    """The "before" file of the change study: the fixture kept for the workflow if any, else the repository's file."""
    kept = CS / "fixtures" / f"base_{workflow}.yml"
    return kept if kept.exists() else ROOT / "workflows" / f"{workflow}.yml"


def _work(tmp_path) -> Path:
    work = tmp_path / "work"
    (work / "base" / "eval").mkdir(parents=True)
    for d in ("src", "scenarios", "workflows"):
        shutil.copytree(ROOT / d, work / "base" / d)
    shutil.copy(ROOT / "pyproject.toml", work / "base")
    shutil.copytree(ROOT / "eval" / "evalkit", work / "base" / "eval" / "evalkit")
    for d in ("edits", "expected", "controls", "fixtures"):
        shutil.copytree(CS / d, work / d)
    shutil.copy(CS / "drive.sh", work)
    return work


def _drive(work: Path, *args: str) -> str:
    r = subprocess.run(["bash", "./drive.sh", *args], cwd=work, env=dict(os.environ, PY=sys.executable), capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    return r.stdout


def test_every_change_is_equal_and_every_control_is_caught(tmp_path):
    work = _work(tmp_path)
    assert _drive(work, *CHANGES).strip().splitlines()[-1] == "changes equal: 15/15"
    assert _drive(work, "--controls", *CONTROLS).strip().splitlines()[-1] == "controls detected: 9/9; differences shown: 5/5"


def test_an_edit_that_drops_a_role_keeps_the_cast_of_the_coverage_walks(tmp_path):
    """W2 makes filing event-only, so the edited file no longer names the filing position; the coverage walks' moves of filing staff
    must still find their people (the cast comes from both versions), and the control must be detected."""
    work = _work(tmp_path)
    r = subprocess.run(["bash", "./drive.sh", "--controls", "W2"], cwd=work, env=dict(os.environ, PY=sys.executable, WALKS="coverage"),
                       capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0 and r.stdout.strip().splitlines()[-1] == "controls detected: 1/1; differences shown: 0/0", r.stdout[-2000:]


def test_not_reachable_counts_follow_from_the_histories(tmp_path):
    """C9: one expected row (the approver whose own part is pending) per history not reachable after a release; C14: two (both
    members who gave a part). Each such history holds exactly that many parts of `approve`."""
    from evalkit.change_study import compare, study

    for tag, workflow, parts in (("C9", "card7_official_document", 1), ("C14", "knowledge_asset", 2)):
        out = study(workflow, _before(workflow), CS / "edits" / f"{tag}.yml")
        c = compare(out, json.loads((CS / "expected" / f"{tag}.json").read_text(encoding="utf-8")))
        nr = [h for h in out["histories"].values() if h.get("compared_as") == "not_reachable"]
        assert nr and all(len(h["pending"]["approve"]) == parts for h in nr)
        assert c["equal"] and c["not_reachable_n"] == parts * len(nr) and c["replay_checked"] == len(nr)
        assert c["rows_checked_by_replay"] == len(nr) and c["rows_declared_unreachable"] == (parts - 1) * len(nr)


# Regression lock: the distinct histories of the walks of the "before" files as the change study replays them (request grid / coverage walks).
PINNED = {"card2_policy_analysis_individual": (25, 419), "card7_official_document": (47, 772), "knowledge_asset": (51, 2446)}


@pytest.mark.parametrize("workflow", sorted(PINNED))
def test_the_walk_sets_keep_their_histories(workflow):
    from evalkit.change_study import study

    path = _before(workflow)
    for walks, n in zip(("standard", "coverage"), PINNED[workflow]):
        assert study(workflow, path, path, walks)["distinct_histories"] == n, (workflow, walks)


def _c10_coverage(work: Path) -> str:
    r = subprocess.run(["bash", "./drive.sh", "C10"], cwd=work, env=dict(os.environ, PY=sys.executable, WALKS="coverage"), capture_output=True, text=True, timeout=3000)
    return (r.stdout.strip().splitlines() or [""])[-1] + "\n" + "\n".join(l for l in r.stdout.splitlines() if l.startswith("check:"))


def test_c10_on_the_coverage_walks_expects_the_author_without_a_role_and_still_catches_a_row_that_is_not_expected(tmp_path):
    """C10 sets `default_access: own`. Under `own` a person with standing but no role (the author: standing is a name, not a place)
    reads the latest version, opened and found, in the four states no rule covers them in: the `author_apart` histories (the author is not the assigned analyst),
    also after the author or the analyst moves unit. The expected rows come from that rule text (token `AUTHOR&!ASSIGNED:analyst`)."""
    work = _work(tmp_path)
    ok = _c10_coverage(work)
    assert ok.splitlines()[0] == "changes equal: 1/1", ok
    # an observed difference that no expected row names is still a failure: leave out the author's rows of one state
    f = work / "expected" / "C10.json"
    rows = json.loads(f.read_text())
    keep = [r for r in rows if not (r["state"] == "submitted" and r["persons"] == ["AUTHOR&!ASSIGNED:analyst"])]
    assert len(keep) == len(rows) - 2
    f.write_text(json.dumps(keep))
    bad = _c10_coverage(work)
    assert bad.splitlines()[0] == "changes equal: 0/1" and "'status': 'unequal'" in bad and "'unexpected_n': 48" in bad, bad
    # and an expected row that does not happen is a failure too: the author at a state they are covered in (the assigned analyst's own rule)
    f.write_text(json.dumps(rows + [{"state": "working_document", "persons": ["ASSIGNED:analyst"], "what": "open", "before": "none", "after": "latest"}]))
    extra = _c10_coverage(work)
    assert extra.splitlines()[0] == "changes equal: 0/1" and "'missing_n'" in extra and "'missing_n': 0" not in extra, extra
