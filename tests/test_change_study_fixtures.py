"""The change study's "before" files (`eval/results/change_study/fixtures/base_<workflow>.yml`) are the repository's workflow files
without the status notes of card 2 and the official documents, without knowledge management's committee level setting
(C1's edit), and as the workflows were before the rules of a document without a group, of the recipient as a post and of the
committee formed after the submission that decides by majority. Every line in which a "before" file and the repository's file
differ is a state's `guidance:` line, a comment, the `by` of knowledge management's `set_level`, a line of those rules (listed below,
each of them must be among the differences), or in the state `awaiting_committee` that the rules add. Each before file is replayed in the
cast kept beside it (`world_<workflow>.yml`, `scenario_<workflow>.yml`): it is checked that the cast is there."""

from __future__ import annotations

import difflib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "eval" / "results" / "change_study" / "fixtures"
BEFORE = sorted(FIXTURES.glob("base_*.yml"))
# The lines of the three rules, without their trailing comments: those only the before file has ('-') and those only the repository's file has ('+').
RULE_BATCH = {
    'card2_policy_analysis_individual': {
        '-': [
            '      submit_for_review: { to: group_head_review, by: { assigned: analyst } }',
        ],
        '+': [
            '      submit_for_review: { to: group_head_review, by: { assigned: analyst }, unless: { group: none } }',
            '      submit_without_group: { to: submitted, by: { assigned: analyst }, when: { group: none } }',
        ],
    },
    'card7_official_document': {
        '-': [
            '    recipient: { from: anyone, min: 1, max: 1 }',
            '  set: [secrecy]',
            '      - { who: [author, { assigned: signer }, { assigned: recipient }], serve: { from: signed }, find: { from: signed } }',
            '      - { who: [author, { assigned: signer }, { assigned: recipient }], serve: { from: signed }, find: { from: signed } }',
        ],
        '+': [
            '  recipient_post: {}',
            '  recipient_unit: {}',
            '  set: [secrecy, recipient_post, recipient_unit]',
            '      - { who: [author, { assigned: signer }, { all: [{ same: { position: recipient_post } }, { same: { unit: recipient_unit } }] }], serve: { from: signed }, find: { from: signed } }',
            '      - { who: [author, { assigned: signer }, { all: [{ same: { position: recipient_post } }, { same: { unit: recipient_unit } }] }], serve: { from: signed }, find: { from: signed } }',
        ],
    },
    'knowledge_asset': {
        '-': [
            '      submit:',
            '        to: quality_assurance',
            '        by: [author, { all: [{ group: knowledge management }, unit] }]',
            '        assign:',
            '          committee: { from: { group: committee }, min: 3, odd: true, except: [author, invited] }',
            '        requires: { type: approval, pass: all, choices: [level] }',
            '      request_changes: { to: working, by: { assigned: committee } }',
        ],
        '+': [
            '      submit: { to: awaiting_committee, by: [author, { all: [{ group: knowledge management }, unit] }] }',
            '        requires: { type: approval, pass: majority, choices: [level] }',
            '      request_changes: { to: working, by: { assigned: committee }, requires: { type: approval, pass: majority } }',
        ],
    },
}
SET_LEVEL_BY = {"-": "        by: { all: [{ group: knowledge management }, unit] }", "+": "        by: { assigned: committee }"}


def _plain(text: str, workflow: str) -> list[str]:
    """The lines of a workflow file without trailing comments, and without the state `awaiting_committee` that the rules add."""
    lines, skip, out = [re.sub(r"\s+#.*$", "", x.rstrip()) for x in text.splitlines()], False, []
    for line in lines:
        if workflow == "knowledge_asset" and line == "  awaiting_committee:":
            skip = True
            continue
        if skip and re.match(r"^  \S", line):
            skip = False
        if not skip:
            out.append(line)
    return out


def _allowed(sign: str, line: str, workflow: str) -> bool:
    if sign == "+" and re.fullmatch(r"    guidance: \"[^\"]+\"", line):  # a state's status note, in the repository's file only
        return True
    if line.strip().startswith("#"):
        return True
    return workflow == "knowledge_asset" and line == SET_LEVEL_BY[sign]


def test_every_edited_workflow_has_its_before_file():
    targets = {p.read_text(encoding="utf-8").split()[1] for d in ("edits", "controls") for p in (FIXTURES.parent / d).glob("*.target")}
    existing = {t for t in targets if (ROOT / "workflows" / f"{t}.yml").exists()}  # a new workflow file has no "before"
    assert {p.name[len("base_"):-len(".yml")] for p in BEFORE} == existing


@pytest.mark.parametrize("before", BEFORE, ids=[p.name for p in BEFORE])
def test_a_before_file_differs_from_the_repository_file_only_by_status_notes_and_the_committee_level_setting(before):
    workflow = before.name[len("base_"):-len(".yml")]
    assert (FIXTURES / f"world_{workflow}.yml").is_file() and (FIXTURES / f"scenario_{workflow}.yml").is_file(), "the before file has no cast kept beside it"
    old = _plain(before.read_text(encoding="utf-8"), workflow)
    new = _plain((ROOT / "workflows" / f"{workflow}.yml").read_text(encoding="utf-8"), workflow)
    changed = [(x[0], x[1:]) for x in list(difflib.unified_diff(old, new, lineterm="", n=0))[2:] if x[:1] in "+-" and x[1:].strip()]
    rules = RULE_BATCH.get(workflow, {"-": [], "+": []})
    other = [(s, line) for s, line in changed if not _allowed(s, line, workflow) and line not in rules[s]]
    assert not other, other[:5]
    for sign in "-+":  # a listed line that is no difference any more is a stale entry
        assert sorted(line for s, line in changed if s == sign and line in rules[sign]) == sorted(rules[sign]), (workflow, sign)
    # the committee level setting is made whole or not at all
    if workflow == "knowledge_asset":
        assert sum(line == SET_LEVEL_BY["-"] for s, line in changed if s == "-") == sum(line == SET_LEVEL_BY["+"] for s, line in changed if s == "+")
