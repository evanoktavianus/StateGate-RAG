"""The change study's replay of a coverage variant's `checks` reports a request whose answer an edit changes.

In the published changes the variant check (naming the invited committee-group member to the committee, knowledge management) is
refused under both versions, so it gives no rows. This test makes the edit that changes its answer: dropping `invited` from the
committee's `except`. The check must then be accepted under the edited version in every working situation of the coverage walks.

The coverage package (`evalkit.coverage`) is part of the repository; without it the test fails. It is skipped only in a tree that
says it holds the language and change study alone (`STATEGATE_LANGUAGE_ONLY=1`).
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VARIANT = "invited_member"  # the knowledge-management variant whose `checks` name the invited member to the committee


def _coverage_or_fail():
    try:
        importlib.import_module("evalkit.coverage.spec")
    except ImportError as error:
        if os.environ.get("STATEGATE_LANGUAGE_ONLY") == "1":
            pytest.skip("language-only tree: no coverage package")
        pytest.fail(f"evalkit.coverage cannot be imported: {error}")


def test_checks_replay_reports_a_check_whose_answer_the_edit_changes(tmp_path):
    _coverage_or_fail()
    from evalkit.change_study import study

    original = ROOT / "eval" / "results" / "change_study" / "fixtures" / "base_knowledge_asset.yml"  # the change study's "before" file
    text = original.read_text(encoding="utf-8")
    old = "except: [author, invited]"
    assert text.count(old) == 1, "the committee's except is not where the test expects it"
    edited = tmp_path / "knowledge_asset.yml"
    edited.write_text(text.replace(old, "except: [author]"), encoding="utf-8")

    out = study("knowledge_asset", original, edited, "coverage")
    checks = [r for r in out["rows"] if r["what"] == "check:submit"]
    assert checks, "the check replay reported nothing"
    assert all(r["state"] == "working" and r["person"] == "km" for r in checks)
    assert all(r["before"].startswith("refused") and r["after"].startswith("to:quality_assurance|") for r in checks)
    # one row for every distinct history of that variant in state `working`, counted from the histories, not from the rows
    working = {hid for hid, h in out["histories"].items() if h["state"] == "working" and h["attrs"].get("variant") == VARIANT}
    assert working and {r["history"] for r in checks} == working and len(checks) == len(working)


def test_checks_replay_gives_no_rows_for_an_unrelated_edit(tmp_path):
    _coverage_or_fail()
    from evalkit.change_study import study

    original = ROOT / "eval" / "results" / "change_study" / "fixtures" / "base_knowledge_asset.yml"  # the change study's "before" file
    text = original.read_text(encoding="utf-8")
    old = 'guidance: "Unapproved working document; do not present it as a knowledge asset."'
    assert old in text
    edited = tmp_path / "knowledge_asset.yml"
    edited.write_text(text.replace(old, 'guidance: "Unapproved working document."', 1), encoding="utf-8")

    out = study("knowledge_asset", original, edited, "coverage")
    assert not [r for r in out["rows"] if r["what"].startswith("check:")]
