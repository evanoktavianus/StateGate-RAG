"""Releases, rollbacks and approvals on both implementations of the repository (`h`: memory, PostgreSQL, PostgreSQL with a pool), each
test written from what the module docstring of src/docflow/stores/workflow_releases.py and the docstrings of `World.release`,
`World.approve_release` and `workflow_releases.check` say."""

import dataclasses
import pytest

from docflow import Machine
from docflow.stores.workflow_files import WorkflowFiles
from docflow.stores.workflow_releases import LockUpgrade, ReleaseRefused, check, impact, rows_digest, sha256_text, widening_rows
from docflow.stores.world import World
from docflow.stores.world_store import LogDiverged, WorkflowDiverged, WriteThrough, approve_pending, load_world, release_all_first_versions
from docflow.support.model import Refused
from conftest import WORKFLOWS
from test_repository import h, vec  # noqa: F401  (the repository fixture, on both implementations)
from test_workflow_release import OFFICIAL, SIMPLE, TEXT, WIDER, answers, edited, go_live, people, provider, simple_world

RENAMED = TEXT[SIMPLE].replace("finalized", "done").replace("mark_done", "mark_finalized")  # the state `finalized` is called `done`
NARROWER = TEXT[OFFICIAL].replace("values: [SR, R, T, B]", "values: [SR, R, T]").replace("{ secrecy: B }", "{ secrecy: T }")  # B no longer allowed
KA = "knowledge_asset"
KA_TEXT = (WORKFLOWS / f"{KA}.yml").read_text(encoding="utf-8")
COMMITTEE = ["c1", "c2", "c3"]
for _t in (RENAMED, NARROWER):
    assert _t not in (TEXT[SIMPLE], TEXT[OFFICIAL])


def stored(h):  # noqa: F811
    return simple_world(WriteThrough(h.repo, provider))


def official_stored(h, secrecy="T"):  # noqa: F811
    world = World({OFFICIAL: Machine.load(WORKFLOWS / f"{OFFICIAL}.yml")}, WriteThrough(h.repo, provider))
    people(world)
    release_all_first_versions(world, by="a", approved_by="b")
    world.add_document("o1", "W1", "a", OFFICIAL, assign={"approvers": ["b", "d"], "signer": ["b"]},
                       attrs={"secrecy": secrecy, "recipient_post": "clerk", "recipient_unit": "U2"})
    return world


def unchanged(world, h, before, seq, sha):  # noqa: F811
    """Nothing a request can see has changed, in the world or in the repository, and a world loaded from the repository agrees."""
    assert answers(world) == before and world.seq == seq and world.workflow_sha(SIMPLE if SIMPLE in world.workflows else OFFICIAL) == sha
    name = SIMPLE if SIMPLE in world.workflows else OFFICIAL
    assert h.repo.workflows()[name][1] == sha
    assert load_world(h.repo).workflow_sha(name) == sha


def test_a_release_by_a_person_without_the_right_stays_refused_on_a_stored_world(h):  # noqa: F811
    """On a world written to a repository (in memory, and on PostgreSQL with DATABASE_URL set), as on a world alone: only the person the host
    named may release; the release is worked out without being made (`dry_run`)."""
    world = stored(h)
    world.set_release_rights(release_by={"user": "a@example.test"}, approve_by={"user": "d@example.test"})
    refused = world.release(SIMPLE, by="c", text=WIDER, dry_run=True)
    assert refused["status"] == "refused" and any("may not release" in r for r in refused["reasons"]), refused
    allowed = world.release(SIMPLE, by="a", text=WIDER, dry_run=True)
    assert allowed["status"] != "refused", allowed


# ── A rollback the release refuses ───────────────────────────────────────


def test_a_rollback_to_an_unknown_digest_is_refused_changes_nothing_and_is_logged_as_refused(h):  # noqa: F811
    """"A rollback is releasing an earlier version again, through the same steps"; a release is refused when "it cannot be read";
    "Every attempt, accepted, pending, refused or expired, is kept in the world's release log" (and, with a store, in the repository)."""
    world = stored(h)
    assert go_live(world, SIMPLE, text=WIDER)["accepted"]
    before, seq, sha, n = answers(world), world.seq, world.workflow_sha(SIMPLE), len(world.release_log)
    report = world.release(SIMPLE, by="a", sha="f" * 64)
    assert report["status"] == "refused" and not report["accepted"] and any("no version" in r for r in report["reasons"]), report
    unchanged(world, h, before, seq, sha)
    entry = world.release_log[-1]
    assert len(world.release_log) == n + 1 and entry["status"] == "refused" and entry["accepted"] is False and entry["reasons"] == report["reasons"]
    kept = h.repo.releases()[-1]
    assert (kept["n"], kept["status"], kept["accepted"], kept["reasons"], kept["sha256"]) == (n + 1, "refused", False, report["reasons"], "f" * 64)
    assert load_world(h.repo).release_log[-1]["status"] == "refused"


def test_a_rollback_to_a_version_whose_check_fails_is_refused_changes_nothing_and_is_logged_as_refused(h):  # noqa: F811
    """A rollback goes "through the same steps": it is refused when a document's history cannot be read under the earlier
    version (`check` (a): a state it does not have), the version in force stays, and the attempt is logged as refused, with the rule text
    kept under its digest."""
    world = stored(h)
    original = sha256_text(TEXT[SIMPLE])
    assert go_live(world, SIMPLE, text=RENAMED)["accepted"]
    world.act("d1", "a", "mark_finalized")
    assert world.state_of("d1") == "done"  # a state the original version does not have
    before, seq, sha, n = answers(world), world.seq, world.workflow_sha(SIMPLE), len(world.release_log)
    report = world.release(SIMPLE, by="a", sha=original)
    assert report["status"] == "refused" and any("is in state 'done', which the new version does not have" in r for r in report["reasons"]), report
    unchanged(world, h, before, seq, sha)
    assert sha == sha256_text(RENAMED)
    entry = world.release_log[-1]
    assert len(world.release_log) == n + 1 and (entry["status"], entry["accepted"], entry["sha256"]) == ("refused", False, original)
    assert world.versions[SIMPLE][original] == TEXT[SIMPLE]  # the text the refused entry names is kept under its digest
    kept = h.repo.releases()[-1]
    assert (kept["status"], kept["sha256"], kept["reasons"]) == ("refused", original, report["reasons"])
    assert dict((s, t) for _, s, t in h.repo.workflow_versions())[original] == TEXT[SIMPLE]


# ── The release log keeps the counts and the digest of the rows ──


def test_the_release_log_keeps_the_impact_counts_and_the_digest_of_the_rows_of_a_pending_release(h):  # noqa: F811
    """The impact report "says who gains or loses a version, whose version or guidance changes, what actions they may take"; the
    host gives "a number for each kind of change"; the log entry of a pending release keeps those counts and `rows_digest`, "a fingerprint
    of exactly these rows" (the rows that give someone more), in the world and in the repository."""
    world = stored(h)
    preview = world.release(SIMPLE, by="a", text=WIDER, dry_run=True)
    report = world.release(SIMPLE, by="a", text=WIDER)
    assert report["status"] == "pending"
    counts = {k: len(v) for k, v in preview["impact"].items() if isinstance(v, list)}
    assert counts["gains"] == 4  # b and d gain the open and the find of d1
    digest = rows_digest(widening_rows(preview["impact"]))
    for entry in (world.release_log[-1], h.repo.releases()[-1], load_world(h.repo).release_log[-1]):
        assert entry["status"] == "pending" and entry["n"] == report["release_id"]
        assert {k: entry["impact"][k] for k in counts} == counts, entry["impact"]
        assert entry["rows_digest"] == digest == report["rows_digest"]


# ── Every check is made again at the approval ────────────────────────────


def test_at_the_approval_a_document_the_world_no_longer_holds_expires_the_release(h):  # noqa: F811
    """"Under the writer lock the approval makes again the checks the release made (`check`, the documents the repository holds, ...)"."""
    world = stored(h)
    pend = world.release(SIMPLE, by="a", text=WIDER)
    assert pend["status"] == "pending"
    sha = world.workflow_sha(SIMPLE)
    del world.documents["d1"]  # the world has lost a document the repository holds
    with pytest.raises(ReleaseRefused, match="does not hold") as refused:
        world.approve_release(SIMPLE, pend["release_id"], by="c", text_sha=pend["sha256"])
    assert refused.value.report["status"] == "expired" and world.workflow_sha(SIMPLE) == sha and h.repo.workflows()[SIMPLE][1] == sha
    assert world.release_log[-1]["status"] == "expired"


def test_at_the_approval_a_value_the_pending_version_no_longer_allows_expires_the_release(h):  # noqa: F811
    """`check` (b) is made again at the approval, on the documents as they are then: a document made after the release holds a
    value the pending version does not allow."""
    world = official_stored(h, secrecy="T")
    pend = world.release(OFFICIAL, by="a", text=NARROWER)
    assert pend["status"] == "pending", pend
    sha = world.workflow_sha(OFFICIAL)
    world.add_document("o2", "W1", "a", OFFICIAL, assign={"approvers": ["b"], "signer": ["b"]}, attrs={"secrecy": "B", "recipient_post": "clerk", "recipient_unit": "U2"})
    with pytest.raises(ReleaseRefused, match="holds secrecy = 'B', which the new version does not allow") as refused:
        world.approve_release(OFFICIAL, pend["release_id"], by="c", text_sha=pend["sha256"])
    assert refused.value.report["status"] == "expired" and world.workflow_sha(OFFICIAL) == sha and h.repo.workflows()[OFFICIAL][1] == sha
    assert load_world(h.repo).workflow_sha(OFFICIAL) == sha


def pass_any(raw):
    for actions in raw["states"].values():
        for t in (actions.get("on") or {}).values():
            if isinstance(t, dict) and (t.get("requires") or {}).get("type") == "approval":
                t["requires"] = {**t["requires"], "pass": "any"}


def test_at_the_approval_a_half_collected_action_the_pending_version_changes_expires_the_release(h):  # noqa: F811
    """`check` (c) is made again at the approval: an approval given after the release leaves `approve` half collected, and the
    pending version changes what `approve` requires."""
    world = official_stored(h)
    world.act("o1", "a", "submit")
    pend = world.release(OFFICIAL, by="a", text=edited(TEXT[OFFICIAL], pass_any))
    assert pend["status"] == "pending", pend  # nothing is half collected yet: the release check passes
    sha = world.workflow_sha(OFFICIAL)
    world.act("o1", "b", "approve")  # one of two approvers
    with pytest.raises(ReleaseRefused, match=r"has 1 part\(s\) of 'approve' recorded in 'under_approval'") as refused:
        world.approve_release(OFFICIAL, pend["release_id"], by="c", text_sha=pend["sha256"])
    assert refused.value.report["status"] == "expired" and world.workflow_sha(OFFICIAL) == sha and h.repo.workflows()[OFFICIAL][1] == sha
    world.act("o1", "d", "approve")  # the version in force still needs both
    assert world.state_of("o1") == "approved"


# ── Refused approvals write nothing; a release is approved once, also after a restart ──


def test_a_refused_approval_writes_nothing_to_the_repository_and_leaves_the_release_pending(h):  # noqa: F811
    """"An approval refused because of the person or the digest leaves it pending" and is not logged; a wrong digest
    "never expires it or writes a log entry"."""
    world = stored(h)
    p = world.release(SIMPLE, by="a", text=WIDER)
    seq, log, kept = world.seq, [dict(e) for e in world.release_log], h.repo.releases()
    for kw in ({"by": "c", "text_sha": "0" * 64}, {"by": "c", "text_sha": None}, {"by": "a", "text_sha": p["sha256"]}, {"by": "nobody", "text_sha": p["sha256"]}):
        with pytest.raises(ReleaseRefused):
            world.approve_release(SIMPLE, p["release_id"], **kw)
        assert world.seq == seq and [dict(e) for e in world.release_log] == log and h.repo.releases() == kept, kw
    assert [x["n"] for x in world.pending_releases(SIMPLE)] == [p["release_id"]]
    # a wrong digest on a release that another version has replaced: refused for the digest, not judged expired, nothing written
    assert world.release(SIMPLE, by="a", text=TEXT[SIMPLE] + "\n# a comment\n")["status"] == "accepted"
    seq, log, kept = world.seq, [dict(e) for e in world.release_log], h.repo.releases()
    with pytest.raises(ReleaseRefused) as refused:
        world.approve_release(SIMPLE, p["release_id"], by="c", text_sha="0" * 64)
    assert refused.value.report["status"] == "refused" and world.seq == seq and [dict(e) for e in world.release_log] == log and h.repo.releases() == kept


def test_a_release_is_approved_once_also_in_a_world_loaded_again_from_the_repository(h):  # noqa: F811
    """"Each pending release can be approved once": a world loaded from the repository reads the approval off the stored log.
    A release still pending when the world is loaded again can be approved there, once."""
    world = stored(h)
    done = world.release(SIMPLE, by="a", text=WIDER)
    approve_pending(world, SIMPLE, done["release_id"], by="c")
    waiting = world.release(SIMPLE, by="a", text=TEXT[SIMPLE].replace("serve: { from: finalized }, find: { from: finalized }", "serve: latest, find: latest"))
    assert waiting["status"] == "pending", waiting
    again = load_world(h.repo, release_by="anyone", approve_by="anyone")
    again.store = WriteThrough(h.repo, provider)
    with pytest.raises(ReleaseRefused, match="no pending release"):
        again.approve_release(SIMPLE, done["release_id"], by="d", text_sha=done["sha256"])
    assert again.approve_release(SIMPLE, waiting["release_id"], by="d", text_sha=waiting["sha256"])["status"] == "accepted"
    third = load_world(h.repo, release_by="anyone", approve_by="anyone")
    third.store = WriteThrough(h.repo, provider)
    with pytest.raises(ReleaseRefused, match="no pending release"):
        third.approve_release(SIMPLE, waiting["release_id"], by="c", text_sha=waiting["sha256"])
    assert third.workflow_sha(SIMPLE) == waiting["sha256"]


def test_an_expiry_by_the_time_limit_is_logged_as_expired():
    """On the world alone. "The release expires, and is logged as such, if ... the time allowed (`pending_ttl`) has passed"."""
    world = simple_world()
    pend = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    world.pending_ttl = -1
    with pytest.raises(ReleaseRefused, match="time allowed"):
        world.approve_release(SIMPLE, pend, by="c", text_sha=sha256_text(WIDER))
    assert world.release_log[-1]["status"] == "expired" and world.release_log[-1]["release_id"] == pend


def test_an_expiry_by_the_time_limit_is_logged_as_expired_in_the_repository(h):  # noqa: F811
    """The same, with a store: the entry is "kept in the release log (and, with a store, in the repository)"."""
    world = stored(h)
    pend = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    world.pending_ttl = -1
    with pytest.raises(ReleaseRefused, match="time allowed"):
        world.approve_release(SIMPLE, pend, by="c", text_sha=sha256_text(WIDER))
    assert world.release_log[-1]["status"] == "expired"
    assert [(e["status"], e.get("release_id")) for e in h.repo.releases()][-1] == ("expired", pend)
    assert load_world(h.repo).release_log[-1]["status"] == "expired"


# ── The in-memory tests of first releases and diverged worlds, on both stores ──


def test_the_first_release_with_a_repository_is_pending_and_no_document_is_made_before_it_is_approved(h):  # noqa: F811
    """"A world with a repository runs a workflow only after its first release has been approved"."""
    world = World({SIMPLE: Machine.load(WORKFLOWS / f"{SIMPLE}.yml")}, WriteThrough(h.repo, provider))
    people(world)
    with pytest.raises(Refused, match="first release"):
        world.add_document("d1", "W1", "a", SIMPLE)
    report = world.release(SIMPLE, by="a", text=TEXT[SIMPLE])
    assert report["status"] == "pending" and report["needs_second_person"] == ["the first release of the workflow"]
    with pytest.raises(Refused, match="first release"):
        world.add_document("d1", "W1", "a", SIMPLE)
    assert h.repo.documents() == []
    approve_pending(world, SIMPLE, report["release_id"], by="b")
    world.add_document("d1", "W1", "a", SIMPLE)
    assert [r.doc_id for r in h.repo.documents()] == ["d1"]


def test_documents_of_a_workflow_with_no_first_release_are_held_back_until_it_is_approved(h):  # noqa: F811
    """Documents "were held back from the repository until this first release: they are written now"."""
    world = World({SIMPLE: Machine.from_text(TEXT[SIMPLE])})
    people(world)
    world.add_document("d1", "W1", "a", SIMPLE)
    world.store = WriteThrough(h.repo, provider)
    world.add_org("O1")
    assert h.repo.workflows() == {} and h.repo.documents() == []
    pend = world.release(SIMPLE, by="a", text=TEXT[SIMPLE])
    assert pend["status"] == "pending" and h.repo.documents() == []
    approve_pending(world, SIMPLE, pend["release_id"], by="b")
    assert [r.doc_id for r in h.repo.documents()] == ["d1"] and h.repo.workflows()[SIMPLE][1] == sha256_text(TEXT[SIMPLE])
    assert world.store.in_sync(world)


def test_files_saved_since_cannot_write_to_a_repository_that_holds_the_released_workflow(h, tmp_path):  # noqa: F811
    """`WorkflowDiverged`."""
    stored(h)
    held = len(h.repo.releases())
    (tmp_path / f"{SIMPLE}.yml").write_text(WIDER)
    w = World(WorkflowFiles(tmp_path), WriteThrough(h.repo, provider))
    with pytest.raises(WorkflowDiverged, match="stored"):
        w.add_org("O9")
    assert h.repo.workflows()[SIMPLE][1] == sha256_text(TEXT[SIMPLE]) and len(h.repo.releases()) == held


def test_a_world_whose_log_does_not_extend_the_repositorys_entry_by_entry_cannot_write(h):  # noqa: F811
    """`LogDiverged`."""
    world = stored(h)
    go_live(world, SIMPLE, text=WIDER)
    other = load_world(h.repo)
    other.store = WriteThrough(h.repo, provider)
    other.add_org("O5")
    forged = load_world(h.repo)
    forged.release_log[1] = {**forged.release_log[1], "released_by": "someone else"}
    forged.store = WriteThrough(h.repo, provider)
    with pytest.raises(LogDiverged):
        forged.add_org("O6")
    assert "O6" not in h.repo.orgs()


def test_a_repository_holding_two_people_whose_ids_differ_only_in_case_is_not_loaded(h):  # noqa: F811
    """Two people whose ids differ only in case: the repository is not loaded."""
    from docflow.stores.people_roles_units import User
    from docflow.stores.repository import RepositoryError

    stored(h)
    h.repo.put_person(User("A", "O1", (), False, "U1", (), {}))
    with pytest.raises(RepositoryError, match="same once case"):
        load_world(h.repo)


# ── What `check` refuses (a release that let a half-collected vote count under other rules lets the wrong person act) ──


def _half_approved():
    world = World({OFFICIAL: Machine.load(WORKFLOWS / f"{OFFICIAL}.yml")})
    people(world)
    world.add_document("o1", "W1", "a", OFFICIAL, assign={"approvers": ["b", "d"], "signer": ["b"]}, attrs={"secrecy": "R", "recipient_post": "clerk", "recipient_unit": "U2"})
    world.act("o1", "a", "submit")
    world.act("o1", "b", "approve")
    return world


@pytest.mark.parametrize("change", ["by", "when", "unless", "removed"])
def test_a_half_collected_action_whose_people_or_guards_change_or_that_is_removed_is_refused(change):
    """`check` (c): who may take it ("only the set of who may take it counts"), the attributes it applies to, "or the action is gone"."""
    world = _half_approved()
    old = world.workflows[OFFICIAL]
    state = world.state_of("o1")
    t = old.states[state]["approve"]
    extra = old.states["draft"]["submit"].by  # `author`: a term `approve` does not have
    assert set(map(repr, extra)) - set(map(repr, t.by))
    actions = dict(old.states[state])
    if change == "removed":
        del actions["approve"]
    else:
        actions["approve"] = {"by": dataclasses.replace(t, by=(*t.by, *extra)), "when": dataclasses.replace(t, when={"secrecy": ("R", "T")}),
                              "unless": dataclasses.replace(t, unless={"secrecy": ("SR",)})}[change]
    new = dataclasses.replace(old, states={**old.states, state: actions})
    problems = check(list(world.documents.values()), old, new)
    expected = "an action the new version does not accept there" if change == "removed" else "changes what that action is"
    assert any("part(s) of 'approve'" in p and expected in p for p in problems), problems


def test_a_document_holding_an_attribute_the_new_version_does_not_declare_is_refused():
    """`check` (b): a document "names one it does not declare"."""
    world = _half_approved()
    old = world.workflows[OFFICIAL]
    new = dataclasses.replace(old, attributes={k: v for k, v in old.attributes.items() if k != "recipient_post"})
    problems = check(list(world.documents.values()), old, new)
    assert any("holds recipient_post = 'clerk', which the new version does not declare" in p for p in problems), problems


def ministry_world():
    world = World({KA: Machine.load(WORKFLOWS / f"{KA}.yml")})  # the ministry of tests/conftest_ministry.py
    world.set_release_rights(release_by="anyone", approve_by="anyone")
    world.add_org("O1"), world.add_org("O2")
    for u, unit in (("ann", "U1"), ("bob", "U1"), ("cat", "U2"), ("u1b", "U1"), ("u1x", "U1"), ("m2", "U2")):
        world.add_user(u, "O1", unit=unit)
    world.add_user("km1", "O1", groups=("Knowledge management",), unit="U1")
    for i in range(1, 6):
        world.add_user(f"c{i}", "O1", groups=("Committee",), unit="U2")
    world.add_user("ext", "O2")
    world.add_workspace("ws", "O1", {"ann": "contributor", "bob": "contributor", "cat": "contributor", "u1b": "viewer"},
                        {"Knowledge management": "editor", "Committee": "viewer"})
    world.add_document("k1", "ws", "ann", KA)
    for who, action, inp in (("ann", "submit", None), ("km1", "form_committee", {"committee": COMMITTEE}),
                             ("c1", "set_level", {"level": "organization", "readers": []}), ("c1", "approve", None), ("c2", "approve", None),
                             ("ann", "start_update", None), ("ann", "upload", {})):
        world.act("k1", who, action, input=inp or {})
    assert world.state_of("k1") == "working" and world.documents["k1"].timeline.version == 2
    return world


def test_a_document_holding_a_choice_value_the_new_version_does_not_offer_is_refused():
    """`check` (b): a choice value the new version does not offer."""
    world = ministry_world()
    old = world.workflows[KA]
    states = {s: {a: (dataclasses.replace(t, choose={k: tuple(o for o in v if o != "organization") for k, v in t.choose.items()}) if "level" in t.choose else t)
                  for a, t in acts.items()} for s, acts in old.states.items()}
    new = dataclasses.replace(old, states=states)
    assert "organization" not in new.choices()["level"]
    problems = check(list(world.documents.values()), old, new)
    assert any("holds the choice level = 'organization', which the new version does not offer" in p for p in problems), problems


# ── Older and newer versions in the impact report ────────────────────────


def test_serving_an_older_version_is_not_a_gain_but_still_needs_a_second_person():
    """"Serving an older version and a change of guidance are not gains, though ... still needs the second person"."""
    world = ministry_world()
    older = edited(KA_TEXT, lambda raw: raw["states"]["working"]["access"][0].update(serve={"from": "disseminated"}, find={"from": "disseminated"}))
    report = world.release(KA, by="ann", text=older, dry_run=True)
    moved = [(r["person"], r["before"], r["after"]) for r in report["impact"]["version_changes"]]
    assert ("ann", 2, 1) in moved and all(a < b for _, b, a in moved), moved  # the author now gets version 1
    assert report["widenings"] == [] and report["impact"]["gains"] == []
    live = world.release(KA, by="ann", text=older)
    assert live["status"] == "pending" and live["needs_second_person"] and live["widenings"] == []


def test_serving_a_newer_version_is_a_widening():
    """`widenings`: a person "reaches a newer version of one"."""
    world = ministry_world()
    newer = edited(KA_TEXT, lambda raw: raw["states"]["working"]["access"][3].update(serve="latest", find="latest"))
    assert world.readable_version("k1", "u1x") == 1  # a reader of the organization, served the released version
    report = world.release(KA, by="ann", text=newer, dry_run=True)
    assert any("reach a newer version" in w for w in report["widenings"]), report["widenings"]
    assert ("newer", "k1", "u1x", "open") in {r[:4] for r in widening_rows(report["impact"])}


# ── Who is told apart by name ────────────────────────────────────────────


@pytest.mark.parametrize("term", ["{ user: b@example.test }", "{ attr: { id: b } }"])
def test_the_impact_of_a_version_that_names_a_person_is_the_same_by_classes_and_person_by_person(term):
    """"A workflow that can tell people apart by their address or id is decided person by person"."""
    world = simple_world()
    for u in ("e", "f", "g"):
        world.add_user(u, "O1", unit="U1")
    world.add_document("d2", "W1", "a", SIMPLE)
    world.act("d2", "a", "mark_finalized")
    text = TEXT[SIMPLE].replace("      - { who: author, serve: latest, find: latest }", f"      - {{ who: [author, {term}], serve: latest, find: latest }}")
    assert text != TEXT[SIMPLE]
    machine = Machine.from_text(text)
    old = world.workflows[SIMPLE]
    by_class = impact(world, SIMPLE, machine, old)
    assert by_class == impact(world, SIMPLE, machine, old, classes=False)
    assert {(r["doc"], r["person"]) for r in by_class["gains"]} == {("d1", "b")}  # b alone, not the others of b's unit and workspace


# ── Further cases ────────────────────────────────────────────────────────


def test_the_approval_digest_is_compared_with_white_space_and_case_ignored():
    """`text_sha` is "compared after trimming surrounding white space and ignoring case"."""
    world = simple_world()
    p = world.release(SIMPLE, by="a", text=WIDER)
    assert world.approve_release(SIMPLE, p["release_id"], by="c", text_sha="  " + p["sha256"].upper() + "\n")["status"] == "accepted"
    assert world.workflow_sha(SIMPLE) == sha256_text(WIDER)


def test_release_reports_and_the_log_say_which_state_of_the_world_they_were_worked_out_as_of(monkeypatch):
    """The report "says which state of the world it is 'as of' (`as_of_seq`)", and the log keeps it; a change made between
    the snapshot and the commit does not move it."""
    world = simple_world()
    seq = world.seq
    assert world.release(SIMPLE, by="a", text=WIDER, dry_run=True)["as_of_seq"] == seq
    real = world._evaluate

    def evaluate(*a, **k):
        out = real(*a, **k)
        world.add_user("late", "O1", unit="U1")  # a change of the world after the snapshot
        return out

    monkeypatch.setattr(world, "_evaluate", evaluate)
    report = world.release(SIMPLE, by="a", text=WIDER)
    assert report["as_of_seq"] == seq and world.release_log[-1]["as_of_seq"] == seq and world.seq == seq + 1
    monkeypatch.undo()
    seq = world.seq
    preview = world.approve_release(SIMPLE, report["release_id"], by="c", text_sha=None, dry_run=True)
    assert preview["as_of_seq"] == seq
    world.approve_release(SIMPLE, report["release_id"], by="c", text_sha=report["sha256"])
    assert world.release_log[-1]["as_of_seq"] == seq


def test_set_release_rights_inside_a_request_raises_lock_upgrade_and_changes_nothing():
    """"made by a thread that holds `reading()` it raises `LockUpgrade`"."""
    world = simple_world()
    rights = world._rights
    with world.reading():
        with pytest.raises(LockUpgrade):
            world.set_release_rights(release_by=[{"user": "a@example.test"}], approve_by="anyone")
    assert world._rights == rights


def test_writing_is_one_change_of_the_world(h):  # noqa: F811
    """`writing()`: "It is one change of the world like an action: it moves the state number (`seq`), calls `on_change`, writes
    what the calls inside it touched to a store"; a call that raised is put back as the repository holds it."""
    world = stored(h)
    calls = []
    world.on_change = lambda w: calls.append(w.seq)
    seq = world.seq
    with world.writing():
        world.add_user("x1", "O1", unit="U1")
        world.add_user("x2", "O1", unit="U2")
    assert world.seq == seq + 1 and calls == [seq + 1]
    assert {"x1", "x2"} <= {u.id for u in h.repo.people()}
    with pytest.raises(RuntimeError):
        with world.writing():
            world.add_user("x3", "O1", unit="U1")
            raise RuntimeError("the host's call failed")
    assert world.seq == seq + 1 and calls == [seq + 1] and "x3" not in world.users and "x3" not in {u.id for u in h.repo.people()}


def test_a_decision_records_the_state_of_the_world_it_was_made_in():
    """Every decision log entry holds `state_seq`, "the state of the world this decision was made in"."""
    import array

    from docflow.document_service.service import DocumentService
    from docflow.stores.search_index import Corpus

    world = simple_world()
    service = DocumentService(world, Corpus([], array.array("f")))
    service.list_documents("a")
    first = service.log[-1]["state_seq"]
    world.act("d1", "a", "mark_finalized")
    service.list_documents("a")
    assert first == world.seq - 1 and service.log[-1]["state_seq"] == first + 1


def test_a_lower_version_number_uploaded_after_a_higher_one_leaves_the_newest_the_highest(ctx):
    """A timeline's version is "the highest `version`" ("The newest version (the highest, not the last recorded)")."""
    from docflow.stores.state_history import Timeline
    from conftest import load

    tl = Timeline.new(load("report")).act("upload", ctx("ann", version=7)).act("upload", ctx("ann", version=3))
    assert tl.version == 7
