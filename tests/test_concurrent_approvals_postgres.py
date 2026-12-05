"""Several approvers approve the same pending action at the same moment, with the world writing through to
PostgreSQL: the action takes effect exactly when the workflow's `pass` is met (`all` of card 7's approvers, a majority of the knowledge
asset's committee), every approval is recorded once (none lost, none doubled), the later ones are refused, and the repository's events,
and a world loaded back from the repository, hold the same history (`evalkit.coverage.concurrent.repetition` checks each of these).
The same repetitions run here on the in-memory repository too, at every size the run module uses.

A PostgreSQL variant skips when DATABASE_URL is not set, unless STATEGATE_REQUIRE_POSTGRES is set: then it fails, so a run that asks for
PostgreSQL cannot pass without it."""

import os
import sys

import pytest

from docflow.stores.world import World
from evalkit.coverage import concurrent
from evalkit.oracle import Cast, Doc
from evalkit.oracle.policy import load_policy

SIZES = [(w, n) for w, sizes in (("card7_official_document", (2, 3, 5)), ("knowledge_asset", (3, 5))) for n in sizes]


def postgres_or_skip() -> None:
    if os.environ.get("DATABASE_URL"):
        pytest.importorskip("psycopg")
        return
    if os.environ.get("STATEGATE_REQUIRE_POSTGRES"):
        pytest.fail("STATEGATE_REQUIRE_POSTGRES is set but DATABASE_URL is not: the PostgreSQL variant was asked for and cannot run")
    pytest.skip("DATABASE_URL is not set: the PostgreSQL repository is not tested")


@pytest.mark.skipif(not hasattr(World, "reading"), reason="this engine has no writer lock")
@pytest.mark.parametrize("kind", ["memory", "postgres"])
@pytest.mark.parametrize("mode", ["all_at_once", "duplicates"])
@pytest.mark.parametrize("workflow,n", SIZES)
def test_concurrent_approvals_on_a_repository(workflow, n, mode, kind, tmp_path):
    if kind == "postgres":
        postgres_or_skip()
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(10):
            r = concurrent.repetition(workflow, kind, n, mode, tmp_path)
            assert r["problems"] == [], r
            need = n if workflow == "card7_official_document" else n // 2 + 1  # `pass: all`; `pass: majority` is floor(n/2) + 1 (language reference, rules)
            assert r["accepted"] == need  # exactly the approvals the rule needs take effect
    finally:
        sys.setswitchinterval(old)


def oracle_outcome(n: int, action: str) -> tuple[int, str]:
    """(the approvals after which the action takes effect, the state it leads to), from the oracle: the knowledge asset brought to quality
    assurance as `concurrent.bring_to_state` brings it, then the committee's approvals given one at a time."""
    spec, ids = concurrent.spec_for("knowledge_asset", n)
    policy, cast = load_policy(spec.workflow_path), Cast.from_people(spec.people)
    ws = spec.workspaces[spec.workspace]
    assign = {k: v for k, v in spec.assign.items() if policy.create and k in (policy.create.get("assign") or {})}
    od = Doc.create(policy, cast, ws, ws.get("org"), spec.doc_id, spec.owner, spec.creator, assign or None, {k: v[0] for k, v in spec.attrs.items()} or None, spec.invited)
    for who, step, inp in (("km", "submit", None), ("km", "form_committee", {"committee": ids}), (ids[0], "set_level", {"level": "unit", "readers": []})):
        assert od.apply(who, step, inp).allowed, step
    start = od.state
    for k, who in enumerate(ids, 1):
        assert od.apply(who, action).allowed, (who, action)
        if od.state != start:
            return k, od.state
    raise AssertionError(f"the oracle never completes {action} with {n} approvals")


@pytest.mark.skipif(not hasattr(World, "reading"), reason="this engine has no writer lock")
@pytest.mark.parametrize("kind", ["memory", "postgres"])
@pytest.mark.parametrize("mode", ["all_at_once", "duplicates"])
@pytest.mark.parametrize("n", [3, 5])
def test_concurrent_requests_for_changes_take_effect_as_the_oracle_says(n, mode, kind, tmp_path, monkeypatch):
    """The committee's `request_changes` (`pass: majority`) sent by all members at once: as many are accepted as the oracle needs, the
    document goes where the oracle says, and nothing is lost or doubled."""
    if kind == "postgres":
        postgres_or_skip()
    need, target = oracle_outcome(n, "request_changes")
    monkeypatch.setitem(concurrent.TARGETS, "knowledge_asset", ("request_changes", target, "quality_assurance"))
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(10):
            r = concurrent.repetition("knowledge_asset", kind, n, mode, tmp_path)
            assert r["problems"] == [], r
            assert r["accepted"] == need, (r, need)
    finally:
        sys.setswitchinterval(old)
