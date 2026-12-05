"""`evalkit.release_attempts`: the wrong release attempts made in every situation, compared with the expected answers of
`evalkit.oracle.release_steps` (release rules: `evalkit.oracle.releases`, under the settings of the open questions, `SETTINGS`), an outside
event fired at a person's action, and grants of the rights; on an in-memory repository and on PostgreSQL."""

import os

from datetime import datetime, timezone

import pytest
import yaml

from docflow.stores.workflow_definitions import _Loader
from docflow.stores.workflow_releases import ReleaseRefused, machine_from_text, sha256_text
from evalkit import release_attempts as ra
from evalkit.paths import WORKFLOWS
from evalkit.release_check import ROOT
from evalkit.run import Run

SIMPLE = "card1_policy_analysis_simple"


def parsed(text):
    return yaml.load(text, Loader=_Loader)


def text_of(workflow):
    return (ROOT / "workflows" / f"{workflow}.yml").read_text(encoding="utf-8")


def test_the_expected_answers_take_each_documents_author_and_invited_people_from_the_world_file_and_stop_where_the_world_differs():
    """`setting_of`: every document of the grid is the world file's document, so its author and invited people are the world file's; a copy of
    the live world in which one document has another author, or one more invited person, stops the check with an error naming the document."""
    import dataclasses
    from types import SimpleNamespace

    from evalkit.worlds import load_spec

    got = {}

    def once(live):
        if got:
            return
        spec = load_spec(SIMPLE)
        got["equal"] = ra.setting_of(live, SIMPLE)
        got["stated"] = (spec.owner, tuple(sorted(spec.invited)))
        doc = sorted(got["equal"].documents)[0]
        other = next(p for p in live.users if p != live.documents[doc].owner and p not in live.documents[doc].invited)
        for change in ({"owner": other}, {"invited": set(live.documents[doc].invited) | {other}}):
            copy = SimpleNamespace(documents={**live.documents, doc: dataclasses.replace(live.documents[doc], **change)})
            with pytest.raises(ValueError) as e:
                ra.setting_of(copy, SIMPLE)
            got.setdefault("errors", []).append((doc, str(e.value)))

    Run(SIMPLE, http=False, install=once).run(max_paths=1)
    assert got["equal"].documents and set(got["equal"].documents.values()) == {got["stated"]}
    assert len(got["errors"]) == 2 and all(doc in msg and "differ from the world file" in msg for doc, msg in got["errors"])


# ── the settings and the adapter ──


def test_every_open_question_of_the_expected_answers_is_answered_in_one_place_with_its_source():
    from evalkit.oracle.releases import QUESTIONS

    assert set(ra.SETTINGS) == set(QUESTIONS) and all(value and source for value, source in ra.SETTINGS.values())
    a = ra.assumptions()
    assert a.pending_lifetime.total_seconds() == 24 * 3600 and a.at_limit_expired is False and a.identical_pending == "refused"
    assert a.new_pending_ends_older is False and a.refusal_before_expiry is True and a.approve_not_pending == "refused"
    assert a.rollback_any_earlier and a.rollback_unreleased and a.rollback_current == "refused" and a.value_whitespace_is_layout is False


def test_the_expected_answers_read_each_document_from_its_history():
    seen, seen_people = [], []

    def once(live):
        if seen:
            return
        people = list(live.users)
        seen_people.extend(people)
        setting = ra.setting_of(live, SIMPLE)
        doc = sorted(setting.documents)[0]
        entries = ((*live.documents[doc].timeline.entries, ("chose", "level", "L2"), ("given", "mark_finalized", people[0])))
        w = ra.oracle_world(SIMPLE, text_of(SIMPLE), people, people[:2], people[:2], setting, {doc: entries})
        seen.append((w.views(SIMPLE)[0], w.docs[doc].owner == live.documents[doc].owner, ra._in_force(w, SIMPLE)))

    Run(SIMPLE, http=False, install=once).run(max_paths=1)
    view, same_owner, in_force = seen[0]
    assert view.state == "working_document" and view.values.get("level") == "L2" and view.pending == {"mark_finalized": [seen_people[0]]} and same_owner and in_force == sha256_text(text_of(SIMPLE))


# ── the comparison ──


def test_the_same_steps_agree_and_every_kind_of_difference_is_named():
    t = text_of(SIMPLE)
    s = sha256_text(t)
    rules = ra.rules_digest(machine_from_text(t))
    texts = {s: t}
    assert ra.compare([(0, "pending", s, rules)], [(0, "pending", s)], texts) == ([], 0)
    assert "status accepted != expected refused" in ra.compare([(0, "accepted", s, rules)], [(0, "refused", s)], texts)[0][0]["what"]
    assert "text in force differs" in ra.compare([(0, "pending", "x" * 64, rules)], [(0, "pending", s)], texts)[0][0]["what"]
    assert "rules the engine runs" in ra.compare([(0, "pending", s, "documents differ")], [(0, "pending", s)], texts)[0][0]["what"]
    assert ra.compare([(0, "pending", s, rules)], [(0, "pending", s), (1, "accepted", s)], texts)[0][0]["what"] == "the steps compared differ"
    assert "rules the engine runs" in ra.compare([(0, "pending", s, rules)], [(0, "pending", "unknown")], texts)[0][0]["what"]


def test_an_undetermined_expected_answer_is_counted_apart_and_ends_the_comparison_of_its_scenario():
    t = text_of(SIMPLE)
    s = sha256_text(t)
    rules = ra.rules_digest(machine_from_text(t))
    got = [(0, "pending", s, rules), (1, "accepted", "y" * 64, rules), (2, "refused", s, rules)]
    want = [(0, "pending", s), (1, "undetermined", s), (2, "accepted", s)]
    assert ra.compare(got, want, {s: t}) == ([], 2)


# ── the versions released (inputs) ──


@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_each_one_part_version_is_a_workflow_that_differs_in_that_part_alone(workflow):
    text = text_of(workflow)
    raw = parsed(text)
    for kind, part in (("only_initial", "initial"), ("only_create", "create"), ("only_default_access", "default_access"), ("only_attributes", "attributes")):
        one = ra.ONLY[kind](text)
        if (workflow, kind) == (SIMPLE, "only_initial"):  # two states, and the first is the only way into the second: no other start is a workflow
            assert one is None
            continue
        assert one is not None, kind
        machine_from_text(one)
        got = parsed(one)
        assert got.get(part) != raw.get(part), kind
        assert {k: v for k, v in got.items() if k != part} == {k: v for k, v in raw.items() if k != part}, kind


@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_a_version_without_a_state_has_no_trace_of_it_and_an_action_changed_leads_elsewhere(workflow):
    text = text_of(workflow)
    raw = parsed(text)
    states = list(raw["states"])
    gone, fallback = states[-1], states[0]
    dropped = ra.drop_state(text, gone, fallback)
    assert dropped is not None and gone not in parsed(dropped)["states"]
    assert f"from: {gone}" not in dropped and f"to: {gone}" not in dropped
    for state in states:
        for action, t in ((raw["states"][state] or {}).get("on") or {}).items():
            made = ra.change_action(text, state, action)
            if made is None:
                continue
            got = parsed(made)["states"][state]["on"][action]
            assert got != t and {k: v for k, v in got.items() if k not in ("to", "requires")} == {k: v for k, v in t.items() if k not in ("to", "requires")}
            if t.get("requires"):
                assert got["to"] == t["to"] and got["requires"]["pass"] != t["requires"].get("pass", "any")
    # card1: an upload that leaves, or a mark_finalized that stays, leaves a state no action reaches; it has no action that needs people's parts
    assert any(ra.change_action(text, s, a) for s in states for a in ((raw["states"][s] or {}).get("on") or {})) == (workflow != SIMPLE)
    assert ra.drop_state(text, "no_such_state", fallback) is None


def test_the_blocking_version_follows_what_the_step_did():
    text = text_of(SIMPLE)
    before = {"d": (("version", 1), ("state", "working_document"))}
    moved = {"d": (*before["d"], ("state", "finalized"))}
    v, why = ra.blocking_version(text, before, moved)
    assert v is not None and "finalized" not in parsed(v)["states"] and why == "drops state finalized"
    uploaded = {"d": (*before["d"], ("version", 2))}
    assert ra.blocking_version(text, before, uploaded)[0] is None
    assert ra.blocking_version(text, before, before) == (None, "the step changes no document")


# ── the scenarios ──


def test_every_kind_is_made_or_named_with_why_it_is_not():
    text = text_of(SIMPLE)
    entries = {"d": (("version", 1), ("state", "working_document"))}
    made, skipped = ra.scenarios(SIMPLE, text, ["a", "b", "c"], entries, None, 86400.0)
    kinds = {s.kind for s in made} | {s.kind for s in skipped}
    assert kinds == set(ra.KINDS) - set(ra.STEP_KINDS)  # made by the step itself, not as release scenarios
    # the first situation of a path has no step before it; card1 cannot start elsewhere, and no action of it can be defined otherwise
    assert sorted(s.kind for s in skipped) == ["blocking_before_approval_commit", "blocking_before_release_commit", "blocking_state", "only_initial",
                                               "only_transitions"]
    made, skipped = ra.scenarios(SIMPLE, text, ["a", "b"], entries, None, 86400.0)
    assert "no_right" in {s.kind for s in skipped} and "no_right" not in {s.kind for s in made}
    made, skipped = ra.scenarios(SIMPLE, text, ["a"], entries, None, 86400.0)
    assert made == [] and {s.kind for s in skipped} == set(ra.KINDS)
    made, _ = ra.scenarios(SIMPLE, text, ["a", "b", "c"], entries, None, 86400.0, kinds=("ttl_after",))
    assert [s.kind for s in made] == ["ttl_after"] and made[0].ops[1] == ra.Op("clock", seconds=86400.0 + 60)


def test_the_clock_moves_the_engines_reading_of_the_time_and_is_put_back():
    import docflow.stores.world as world_module

    real = world_module.datetime
    with ra.clock(3600):
        moved = world_module.datetime.now(timezone.utc)
        assert (moved - datetime.now(timezone.utc)).total_seconds() > 3590
    assert world_module.datetime is real


# ── on the engine ──


def run(kinds=ra.KINDS):
    a = ra.Attempts(SIMPLE, kinds=tuple(kinds))
    Run(SIMPLE, http=False, install=a.situation).run()
    return a.summary()


def test_on_the_clean_engine_every_attempt_agrees_with_the_expected_answers():
    r = run()
    assert r["situations"] > 0 and r["errors"] == 0, r["first"]
    assert r["disagreements"] == 0 and r["differing_situations"] == 0, r["first"]
    assert r["undetermined"] == 0, r["first_undetermined"]
    made = {k for k, v in r["by_kind"].items() if v["scenarios"]}
    assert made == set(ra.KINDS) - {"only_initial", "only_transitions"}  # card1 cannot start in another state or define an action otherwise
    assert r["settings"]["Q1"].startswith("24 h")


def test_a_fault_letting_the_releaser_approve_is_found_by_the_self_approval_attempt(monkeypatch):
    import docflow.stores.world as world_module

    monkeypatch.setattr(world_module, "normal_id", lambda who: object())  # no two people compare as the same: the releaser may approve
    r = run(("self_approval", "wrong_digest", "no_right"))
    assert r["by_kind"]["self_approval"]["differing_scenarios"] == r["situations"]
    assert r["by_kind"]["wrong_digest"]["disagreements"] == r["by_kind"]["no_right"]["disagreements"] == 0
    assert "status accepted != expected refused" in r["first"][0]["what"]


def test_the_interleaving_takes_the_right_away_after_the_first_check_and_the_commit_refuses():
    seen = []

    def once(live):
        if seen:
            return
        people = list(live.users)
        w = ra.engine_world(live, SIMPLE, text_of(SIMPLE), {}, people[:2], people[:2])
        report = w.release(SIMPLE, by=people[0], text=ra.variants(text_of(SIMPLE))["reversed"])
        ra.lose_right_before_commit(w, people[1], people[:2], people[:2])
        with pytest.raises(ReleaseRefused) as e:
            w.approve_release(SIMPLE, report["release_id"], by=people[1], text_sha=report["sha256"])
        seen.append((e.value.report["status"], e.value.report["reasons"], "_evaluate" in w.__dict__, w._may(people[1], "approve")))

    Run(SIMPLE, http=False, install=once).run(max_paths=1)
    status, reasons, still_wrapped, why = seen[0]
    assert status == "refused" and "may not approve" in reasons[0] and not still_wrapped and why is not None


def test_an_outside_event_at_a_persons_action_is_refused_and_a_fault_that_lets_it_through_is_found(monkeypatch):
    assert ra.person_actions(SIMPLE, "working_document") == ["mark_finalized", "upload"]
    for workflow in WORKFLOWS:  # an action the file gives an event is never among those a person takes
        for state, body in parsed(text_of(workflow))["states"].items():
            evented = {a for a, t in ((body or {}).get("on") or {}).items() if isinstance(t, dict) and t.get("event")}
            assert not evented & set(ra.person_actions(workflow, state))
    assert any(t.get("event") for b in parsed(text_of("regulation_single"))["states"].values() for t in ((b or {}).get("on") or {}).values() if isinstance(t, dict))
    r = run(("event_at_person_action",))
    assert r["by_kind"]["event_at_person_action"]["steps"] > 0 and r["disagreements"] == 0 and r["errors"] == 0
    from docflow.access_control.access_policy_engine import machine as machine_module

    real = machine_module.Machine.check

    def by_person(self, transition, ctx):  # the fault: an event is checked as the owner's step when the action names no event
        from dataclasses import replace
        return real(self, transition, replace(ctx, event=None) if transition.event is None else ctx)

    monkeypatch.setattr(machine_module.Machine, "check", by_person)
    r = run(("event_at_person_action",))
    assert r["by_kind"]["event_at_person_action"]["disagreements"] > 0


def test_the_repository_scenarios_run_on_the_engine_and_reload_a_world():
    a = ra.Attempts(SIMPLE, kinds=ra.REPOSITORY_KINDS)
    seen = []

    def once(live):
        if seen:
            return
        seen.append(live)
        entries = {d.id: tuple(d.timeline.entries) for d in live.documents.values()}
        made, _ = ra.scenarios(SIMPLE, a.text, list(live.users), entries, None, a.ttl, ra.REPOSITORY_KINDS)
        assert {sc.kind for sc in made} == set(ra.REPOSITORY_KINDS)
        for sc in made:
            got = ra.play_engine(sc, live, SIMPLE, a.text, list(live.users)[:2], list(live.users)[:2])
            want = ra.play_oracle(sc, SIMPLE, a.text, list(live.users), list(live.users)[:2], list(live.users)[:2], ra.setting_of(live, SIMPLE))
            assert [g[0] for g in got] == [w[0] for w in want]
            assert ra.compare(got, want, {sha256_text(t): t for t in [a.text, *(op.text for op in sc.ops if op.text)]}) == ([], 0)

    Run(SIMPLE, http=False, install=once).run(max_paths=1)
    assert seen


def test_without_the_expected_answers_on_the_tree_nothing_is_compared(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "evalkit.oracle.releases", None)
    with pytest.raises(SystemExit) as e:
        ra.Attempts(SIMPLE)
    assert e.value.code == ra.ORACLE_MISSING


@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_the_access_guidance_and_transition_versions_change_only_that_part_of_the_states(workflow):
    text = text_of(workflow)
    raw = parsed(text)
    top = lambda r: {k: v for k, v in r.items() if k != "states"}  # noqa: E731
    for kind, key in (("only_access", "access"), ("only_guidance", "guidance"), ("only_transitions", "on")):
        one = ra.ONLY[kind](text)
        if one is None:
            assert (workflow, kind) == (SIMPLE, "only_transitions")
            continue
        got = parsed(one)
        assert top(got) == top(raw) and set(got["states"]) == set(raw["states"]), kind
        rest = lambda r: {s: {k: v for k, v in (b or {}).items() if k != key} for s, b in r["states"].items()}  # noqa: E731
        assert rest(got) == rest(raw) and any((got["states"][s] or {}).get(key) != (raw["states"][s] or {}).get(key) for s in raw["states"]), kind


def test_a_change_of_the_rights_and_documents_moving_before_a_commit_are_given_to_both_sides():
    seen = []

    def once(live):
        if seen:
            return
        seen.append(1)
        people = list(live.users)
        entries = {d.id: tuple(d.timeline.entries) for d in live.documents.values()}
        t = text_of(SIMPLE)
        for kind in ("releaser_lost_right", "approved_twice", "first_release", "comments_meanwhile", "missing_digest", "dry_run"):
            sc = next(s for s in ra.scenarios(SIMPLE, t, people, entries, None, 86400.0, kinds=(kind,))[0])
            got = ra.play_engine(sc, live, SIMPLE, t, people[:2], people[:2])
            want = ra.play_oracle(sc, SIMPLE, t, people, people[:2], people[:2], ra.setting_of(live, SIMPLE))
            assert ra.compare(got, want, {sha256_text(x): x for x in [t, *(op.text for op in sc.ops if op.text)]}) == ([], 0), (kind, got, want)
            seen.append((kind, [w[1] for w in want]))
        assert ra.rights_attempts(live, SIMPLE, t, people, ra.setting_of(live, SIMPLE)) == ([], 0)

    Run(SIMPLE, http=False, install=once).run(max_paths=1)
    expected = dict(seen[1:])
    assert expected["releaser_lost_right"] == ["pending", "accepted", "expired"] and expected["approved_twice"] == ["pending", "accepted", "refused"]
    assert expected["first_release"] == ["pending", "accepted"] and expected["comments_meanwhile"] == ["pending", "accepted", "expired"]
    assert expected["missing_digest"] == ["pending", "refused"] and expected["dry_run"] == ["pending", "pending", "accepted"]


def test_an_engine_that_refuses_to_go_on_gives_a_status_no_expected_answer_has():
    from docflow.stores.workflow_releases import RulesDiverged
    from docflow.stores.world_store import LogDiverged

    assert ra.refused_to_go_on(RulesDiverged("x")) == "rules_diverged" and ra.refused_to_go_on(LogDiverged("x")) == "log_diverged"
    t = text_of(SIMPLE)
    s = sha256_text(t)
    diffs, _ = ra.compare([(0, "log_diverged", None, None)], [(0, "pending", None)], {s: t})
    assert diffs and "status log_diverged != expected pending" in diffs[0]["what"]


# ── the expected answers of the release steps are the oracle's ──


def test_the_answers_to_a_reload_a_dry_run_a_grant_an_outside_event_and_a_lost_right_come_from_the_oracle(monkeypatch):
    """Each of these is answered by `evalkit.oracle.release_steps`: an oracle made to answer otherwise makes the same engine differ."""
    from evalkit.oracle import release_steps as rs

    clean = run(("reload", "dry_run", "rights_refusals", "event_at_person_action", "right_lost_before_commit", "releaser_lost_right"))
    assert clean["disagreements"] == 0 and clean["errors"] == 0 and clean["undetermined"] == 0, clean["first"]
    no = lambda *a, **k: rs.Answer(rs.REFUSED, ("changed for the test",))  # noqa: E731
    yes = lambda *a, **k: rs.Answer(rs.ACCEPTED, ("changed for the test",))  # noqa: E731
    monkeypatch.setattr(rs.ReleaseWorld, "_reload", no)
    monkeypatch.setattr(rs.ReleaseWorld, "_act", yes)
    monkeypatch.setattr(rs, "dry_run", lambda world, step, people=(): rs.DryRun(rs.Answer(rs.REFUSED)))
    monkeypatch.setattr(rs.ReleaseWorld, "_rights", yes)  # every grant accepted and none applied
    r = run(("reload", "dry_run", "rights_refusals", "event_at_person_action", "right_lost_before_commit", "releaser_lost_right"))
    for kind in ("reload", "dry_run", "rights_refusals", "event_at_person_action", "releaser_lost_right", "right_lost_before_commit"):
        assert r["by_kind"][kind]["disagreements"] > 0, kind


def test_an_undetermined_grant_is_counted_apart(monkeypatch):
    from evalkit.oracle import release_steps as rs

    monkeypatch.setattr(rs.ReleaseWorld, "_rights", lambda self, s: rs.Answer(rs.UNDETERMINED, (), ("RS3",), (rs.REFUSED, rs.ACCEPTED)))
    r = run(("rights_refusals",))
    k = r["by_kind"]["rights_refusals"]
    assert k["undetermined"] == len(ra.RIGHTS_GRANTS) * r["situations"] and k["steps"] == 0 and k["disagreements"] == 0


# ── on PostgreSQL ──


DATABASE_URL = os.environ.get("DATABASE_URL")


@pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL is not set: the release attempts on PostgreSQL are not run")
@pytest.mark.parametrize("pool", [None, 2])
def test_the_repository_scenarios_and_the_first_release_agree_with_the_oracle_on_postgres(pool):
    kinds = (*ra.REPOSITORY_KINDS, "first_release")
    a = ra.Attempts(SIMPLE, kinds=kinds, repo="postgres", pool=pool)
    Run(SIMPLE, http=False, repo="postgres", pool=pool, install=a.situation).run(max_paths=2)
    r = a.summary()
    assert r["store"] == "postgres" + (f" (pool {pool})" if pool else "")
    assert {k for k, v in r["by_kind"].items() if v["scenarios"]} == set(kinds)
    assert r["steps"] > 0 and r["disagreements"] == 0 and r["errors"] == 0 and r["undetermined"] == 0, r["first"]


@pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL is not set: the release attempts on PostgreSQL are not run")
def test_a_postgres_repository_made_for_a_scenario_is_dropped_after_it():
    made = []
    repositories = ra.postgres_repositories()

    def new():
        made.append(repositories())
        return made[-1]

    seen = []

    def once(live):
        if seen:
            return
        seen.append(1)
        people = list(live.users)
        sc = next(s for s in ra.scenarios(SIMPLE, text_of(SIMPLE), people, {d.id: tuple(d.timeline.entries) for d in live.documents.values()}, None,
                                          86400.0, kinds=("reload",))[0])
        ra.play_engine(sc, live, SIMPLE, text_of(SIMPLE), people[:2], people[:2], new)

    Run(SIMPLE, http=False, install=once).run(max_paths=1)
    assert len(made) == 1
    with pytest.raises(Exception):
        made[0].workflows()  # closed after the scenario


def test_the_store_options_are_checked():
    with pytest.raises(ValueError):
        ra.Attempts(SIMPLE, repo="sqlite")
    with pytest.raises(ValueError):
        ra.Attempts(SIMPLE, pool=2)
    with pytest.raises(SystemExit):
        ra.main(["--repo", "memory", "--pool", "2", SIMPLE])


@pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL is not set: the release attempts on PostgreSQL are not run")
@pytest.mark.parametrize("pool", [None, 2])
def test_on_postgres_every_kind_plays_on_a_world_written_to_postgres(monkeypatch, pool):
    from docflow.stores.postgres_repository import PostgresRepository

    built, stored, fresh = [], [], []
    real_engine, real_repository, real_fresh = ra.engine_world, ra.repository_world, ra.fresh_world

    def engine(*a, **k):
        built.append(1)
        return real_engine(*a, **k)

    def repository(world, name, *a, **k):
        w, repo = real_repository(world, name, *a, **k)
        stored.append((type(repo), name in dict(repo.workflows()), len(list(repo.workflow_versions()))))
        return w, repo

    def made_fresh(*a, **k):
        fresh.append(type(a[5] if len(a) > 5 else k.get("repo")))
        return real_fresh(*a, **k)

    monkeypatch.setattr(ra, "engine_world", engine)
    monkeypatch.setattr(ra, "repository_world", repository)
    monkeypatch.setattr(ra, "fresh_world", made_fresh)
    a = ra.Attempts(SIMPLE, repo="postgres", pool=pool)
    Run(SIMPLE, http=False, repo="postgres", pool=pool, install=a.situation).run(max_paths=1)
    r = a.summary()
    assert r["disagreements"] == 0 and r["errors"] == 0 and r["undetermined"] == 0, r["first"]
    made = {k for k, v in r["by_kind"].items() if v["scenarios"]}
    assert made == set(ra.KINDS) - {"only_initial", "only_transitions"}  # card1, as in memory
    assert set(r["store_of_kind"].values()) == {"postgresql" + (f" (pool {pool})" if pool else "")}
    # every world built from the live world (each scenario but the fresh one, each outside event, each grant) was saved to PostgreSQL, which
    # then held the workflow and its versions; the fresh world was built over PostgreSQL
    assert built and len(stored) == len(built) and all(t is PostgresRepository and has and n > 0 for t, has, n in stored)
    assert fresh and set(fresh) == {PostgresRepository}


def test_in_memory_the_store_of_each_kind_is_named():
    a = ra.Attempts(SIMPLE)
    where = a.store_of_kind()
    assert {k for k, v in where.items() if v == "in-memory repository"} == {*ra.REPOSITORY_KINDS, "first_release", "writes_while_diverged"}
    assert set(where.values()) == {"in-memory repository", "in-memory world"}


# ── grants that cover people without a document, a release of the text in force, writes while the rules differ ──


NEW_KINDS = ("release_text_in_force", "grants_that_cover", "writes_while_diverged")


def test_the_new_kinds_agree_with_the_oracle_and_say_which_writes_were_made():
    r = run(NEW_KINDS)
    assert r["errors"] == 0 and r["disagreements"] == 0 and r["undetermined"] == 0, r["first"]
    assert all(r["by_kind"][k]["steps"] > 0 for k in NEW_KINDS), r["by_kind"]
    assert {"release", "approve", "rollback", "person change", "create"} <= set(r["writes"]), (r["writes"], r["not_made"])
    assert any(w.startswith("Move") for w in r["writes"]) and any(w.startswith("Upload") for w in r["writes"]), (r["writes"], r["not_made"])


def test_an_outside_event_is_among_the_writes_tried_while_the_rules_differ_where_the_state_declares_one():
    a = ra.Attempts("regulation_single", kinds=("writes_while_diverged",))
    Run("regulation_single", http=False, install=a.situation).run()
    r = a.summary()
    assert r["errors"] == 0 and r["disagreements"] == 0 and r["undetermined"] == 0, r["first"]
    assert any(w.startswith("Event") for w in r["writes"]), (r["writes"], r["not_made"])


def test_an_engine_that_lets_writes_through_while_the_rules_differ_is_found(monkeypatch):
    import docflow.stores.world as world_module

    monkeypatch.setattr(world_module.World, "verify_rules", lambda self: None)
    r = run(("writes_while_diverged",))
    assert r["by_kind"]["writes_while_diverged"]["disagreements"] > 0 and "while the rules differ" in r["first"][0]["what"]


def test_an_engine_that_takes_a_guidance_change_live_at_once_differs_on_the_approval_of_the_pending_release_and_raises_nothing(monkeypatch):
    import docflow.stores.world as world_module

    real = world_module.rules_changed
    monkeypatch.setattr(world_module, "rules_changed", lambda old, new: [r for r in real(old, new) if "guidance of the states" not in r])
    r = run(("writes_while_diverged",))
    assert r["errors"] == 0, r["first"]
    assert r["by_kind"]["writes_while_diverged"]["disagreements"] > 0, r["by_kind"]
    assert r["writes"].get("approve") == r["situations"], (r["writes"], r["not_made"])


def test_an_oracle_that_decides_writes_under_the_released_rules_while_they_differ_makes_the_engine_differ(monkeypatch):
    from evalkit.oracle import release_steps as rs

    real = rs.ReleaseWorld.__init__

    def as_released(self, *a, **k):
        real(self, *a, **k)
        self.step_assume = rs.StepAssumptions(diverged="as_released")

    monkeypatch.setattr(rs.ReleaseWorld, "__init__", as_released)
    r = run(("writes_while_diverged",))
    assert r["by_kind"]["writes_while_diverged"]["disagreements"] > 0


def test_a_grant_read_otherwise_by_the_oracle_makes_the_engine_differ(monkeypatch):
    from evalkit.oracle import release_steps as rs

    real = rs.covered
    monkeypatch.setattr(rs, "covered", lambda terms, person, org=None: False if set(map(str, terms)) & set(ra.COVERING_GRANTS) else real(terms, person, org))
    r = run(("grants_that_cover",))
    assert r["by_kind"]["grants_that_cover"]["disagreements"] > 0 and "grant" in r["first"][0]["what"]


def test_a_second_approval_of_an_expired_release_is_refused_and_a_releaser_who_loses_the_right_before_the_commit_expires_it():
    seen = {}

    def once(live):
        if seen:
            return
        people = list(live.users)
        entries = {d.id: tuple(d.timeline.entries) for d in live.documents.values()}
        t = text_of(SIMPLE)
        for kind in ("approved_after_expiry", "releaser_lost_right_before_commit", "right_lost_before_commit"):
            sc = ra.scenarios(SIMPLE, t, people, entries, None, 86400.0, kinds=(kind,))[0][0]
            got = ra.play_engine(sc, live, SIMPLE, t, people[:2], people[:2])
            want = ra.play_oracle(sc, SIMPLE, t, people, people[:2], people[:2], ra.setting_of(live, SIMPLE))
            seen[kind] = ([g[1] for g in got], [w[1] for w in want])

    Run(SIMPLE, http=False, install=once).run(max_paths=1)
    # the specification, Approve: "an approval of a release already approved or expired is refused"; "W' expires unless r is still covered by Rt_rel";
    # "If r', the right to approve or H fails, the approval is refused"
    assert seen["approved_after_expiry"] == (["pending", "expired", "refused"],) * 2
    assert seen["releaser_lost_right_before_commit"] == (["pending", "expired"],) * 2
    assert seen["right_lost_before_commit"] == (["pending", "refused"],) * 2
