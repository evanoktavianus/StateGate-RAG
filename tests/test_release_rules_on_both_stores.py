"""The rules of releasing a workflow version, on both stores: the in-memory repository and PostgreSQL (with one connection, and with a
pool for reads).

Every test asks what people open, list and find (keyword, meaning, hybrid) in the live world and in a world loaded again from the
repository; on PostgreSQL the second one is loaded over a connection of its own. Who opens what is worked out by hand from the workflow
file: d1 is a working document (only its author a), d2 is finalized (its author and the people of its unit: a, b and d; not c). The wider
version also opens a working document to the author's unit. See src/docflow/stores/workflow_releases.py.
"""

import pytest

from docflow import Machine
from docflow.access_control.enforcement import NotFound
from docflow.document_service.retrieve import PartitionedIndex
from docflow.document_service.service import DocumentService
from docflow.stores.workflow_releases import ReleaseRefused, sha256_text
from docflow.stores.world import World
from docflow.stores.world_store import WriteThrough, load_world, open_world, release_all_first_versions
from test_access_control import QUERY
from test_release_rules import RENAMED, after_the_approval_is_evaluated
from test_repository import DATABASE_URL, h  # noqa: F401  (the repository fixture, on both implementations)
from test_workflow_release import OFFICIAL, SIMPLE, TEXT, WIDER, edited, people, provider, simple_world, with_note

OLD_SHA, WIDER_SHA = sha256_text(TEXT[SIMPLE]), sha256_text(WIDER)
OLD = {"a": {"d1": 1, "d2": 1}, "b": {"d2": 1}, "c": {}, "d": {"d2": 1}}
NEW = {"a": {"d1": 1, "d2": 1}, "b": {"d1": 1, "d2": 1}, "c": {}, "d": {"d1": 1, "d2": 1}}
RIGHTS = {"release_by": "anyone", "approve_by": "anyone"}


@pytest.fixture
def again(h):  # noqa: F811
    """A function giving the repository as another process opens it: on PostgreSQL a connection of its own to the same tables and files."""
    opened = []

    def reopen():
        if h.kind == "memory":
            return h.repo
        from docflow.stores.postgres_repository import PostgresRepository

        repo = PostgresRepository(DATABASE_URL, h.root, namespace=h.repo.ns, pool_size=None if h.repo._pool is None else 4)
        opened.append(repo)
        return repo

    yield reopen
    for repo in opened:
        repo.close()


@pytest.fixture(params=["live", "restarted"])
def started(request, h, again):  # noqa: F811
    """`started(world)`: the world a server goes on with, the one that was running or one opened again from the repository."""

    def start(world):
        return world if request.param == "live" else open_world(again(), content=provider, **RIGHTS)

    return start


def two_documents(h):  # noqa: F811
    world = simple_world(WriteThrough(h.repo, provider))
    world.add_document("d2", "W1", "a", SIMPLE)
    world.act("d2", "a", "mark_finalized")
    return world


def reach(world, repo):
    """person -> {document: version}: what they open, list and find, which must all be the same here (the rules give one version to both)."""
    service = DocumentService(world, PartitionedIndex(repo))
    out = {}
    for user in world.users:
        got = {}
        for doc_id in world.documents:
            try:
                answer = service.get_document(user, doc_id)
            except NotFound:
                continue
            got[doc_id] = answer["version"]
            assert [p.content for p in answer["passages"]] == [f"{doc_id} v{answer['version']} text"], (user, doc_id)
        assert {x.id: x.version for x in service.list_documents(user)} == got, user
        for hits in (service.search(user, "text", 50), service.similar(user, QUERY, 50), service.hybrid(user, "text", QUERY, 50)):
            assert sorted((x.doc, x.version) for x in hits) == sorted(got.items()), user
        out[user] = got
    return out


def held(repo):
    """What the repository holds apart from the release log and the texts of versions that are not released."""
    documents = repo.documents()
    return {"released": repo.workflows(), "documents": documents, "people": repo.people(), "units": repo.units(),
            "events": {r.doc_id: repo.events(r.unit, r.doc_id) for r in documents},
            "versions": {r.doc_id: repo.versions(r.unit, r.doc_id) for r in documents},
            "passages": {r.doc_id: repo.index(r.unit).passages_of(r.doc_id, 1) for r in documents}}


def loaded(repo):
    """A world loaded from the repository, and nothing else: no store, no file."""
    return load_world(repo, **RIGHTS)


def pending_ids(world, name=SIMPLE):
    return [e["n"] for e in world.pending_releases(name)]


# ── A release that fails the check ────────────────────────────────────


def finalized_document(h):  # noqa: F811
    return two_documents(h), SIMPLE, RENAMED, "d2: is in state 'finalized', which the new version does not have", OLD


def official_document(h):  # noqa: F811
    """o1, author a, approvers b and d: a draft, and then a document under approval, is opened by those three."""
    world = World({OFFICIAL: Machine.load(_workflow_file(OFFICIAL))}, WriteThrough(h.repo, provider))
    people(world)
    release_all_first_versions(world, by="a", approved_by="b")
    world.add_document("o1", "W1", "a", OFFICIAL, assign={"approvers": ["b", "d"], "signer": ["b"]},
                       attrs={"secrecy": "B", "recipient_post": "clerk", "recipient_unit": "U2"})
    return world, {"a": {"o1": 1}, "b": {"o1": 1}, "c": {}, "d": {"o1": 1}}


def _workflow_file(name):
    from conftest import WORKFLOWS

    return WORKFLOWS / f"{name}.yml"


def value_not_allowed(h):  # noqa: F811
    world, table = official_document(h)
    narrower = TEXT[OFFICIAL].replace("values: [SR, R, T, B]", "values: [SR, R, T]").replace("{ secrecy: B }", "{ secrecy: T }")
    return world, OFFICIAL, narrower, "o1: holds secrecy = 'B', which the new version does not allow", table


def approval_half_collected(h):  # noqa: F811
    world, table = official_document(h)
    world.act("o1", "a", "submit")
    world.act("o1", "b", "approve")  # one of two approvers: recorded, not complete

    def one_is_enough(raw):
        raw["states"]["under_approval"]["on"]["approve"]["requires"]["pass"] = "any"

    return world, OFFICIAL, edited(TEXT[OFFICIAL], one_is_enough), "o1: has 1 part(s) of 'approve' recorded in 'under_approval'", table


@pytest.mark.parametrize("case", [finalized_document, value_not_allowed, approval_half_collected], ids=lambda f: f.__name__)
def test_a_release_that_fails_the_check_is_refused_and_the_old_version_stays_in_force(h, again, started, case):  # noqa: F811
    world, name, text, why, table = case(h)
    world = started(world)
    before, log = held(h.repo), h.repo.releases()
    states = {d: world.state_of(d) for d in world.documents}
    report = world.release(name, by="a", text=text)
    assert report["status"] == "refused" and not report["accepted"]
    assert len(report["reasons"]) == 1 and report["reasons"][0].startswith(why), report["reasons"]
    with pytest.raises(ReleaseRefused, match="no pending release"):  # and nobody can approve it
        world.approve_release(name, report["release_id"], by="c", text_sha=sha256_text(text))
    repo = again()
    after = loaded(repo)
    assert held(repo) == before and repo.workflows()[name] == (TEXT[name], sha256_text(TEXT[name]))
    entries = repo.releases()
    assert entries[:-1] == log and len(entries) == len(log) + 1  # the attempt is the one thing that was written
    assert (entries[-1]["status"], entries[-1]["accepted"], entries[-1]["sha256"], entries[-1]["released_by"]) == ("refused", False, sha256_text(text), "a")
    for w in (world, after):
        assert w.workflow_sha(name) == sha256_text(TEXT[name]) and pending_ids(w, name) == []
        assert {d: w.state_of(d) for d in w.documents} == states
        assert w.workflows[name] == Machine.from_text(TEXT[name])
    assert reach(world, h.repo) == table and reach(after, repo) == table
    with pytest.raises(ReleaseRefused, match="no pending release"):
        after.approve_release(name, report["release_id"], by="c", text_sha=sha256_text(text))


# ── A change of the rules waits for a second person ───────────────────


def test_a_rule_change_gives_a_reader_of_an_existing_document_nothing_until_it_is_approved(h, again, started):  # noqa: F811
    world = started(two_documents(h))
    before, log = held(h.repo), h.repo.releases()
    report = world.release(SIMPLE, by="a", text=WIDER)
    assert report["status"] == "pending" and report["sha256"] == WIDER_SHA
    n = report["release_id"]

    def still_waiting():
        repo = again()
        after = loaded(repo)
        assert held(repo) == before and len(repo.releases()) == len(log) + 1
        assert (repo.releases()[-1]["status"], repo.releases()[-1]["accepted"]) == ("pending", False)
        for w, r in ((world, h.repo), (after, repo)):
            assert pending_ids(w) == [n] and w.workflow_sha(SIMPLE) == OLD_SHA and reach(w, r) == OLD

    still_waiting()
    for digest in (OLD_SHA, "0" * 64, "", WIDER_SHA[:12]):
        with pytest.raises(ReleaseRefused, match="is not the digest of the text"):
            world.approve_release(SIMPLE, n, by="c", text_sha=digest)
    with pytest.raises(ReleaseRefused, match="approve with `text_sha`"):
        world.approve_release(SIMPLE, n, by="c", text_sha=None)
    still_waiting()
    with pytest.raises(ReleaseRefused, match="different person"):
        world.approve_release(SIMPLE, n, by="a", text_sha=WIDER_SHA)
    still_waiting()
    world.set_release_rights(release_by="anyone", approve_by=[{"user": "c@example.test"}])
    with pytest.raises(ReleaseRefused, match="may not approve"):
        world.approve_release(SIMPLE, n, by="d", text_sha=WIDER_SHA)
    with pytest.raises(ReleaseRefused, match="not a known person"):
        world.approve_release(SIMPLE, n, by="stranger", text_sha=WIDER_SHA)
    still_waiting()

    done = world.approve_release(SIMPLE, n, by="c", text_sha=WIDER_SHA)
    assert done["status"] == "accepted" and (done["released_by"], done["approved_by"]) == ("a", "c")
    repo = again()
    after = loaded(repo)
    assert repo.workflows()[SIMPLE] == (WIDER, WIDER_SHA)
    assert {k: v for k, v in held(repo).items() if k != "released"} == {k: v for k, v in before.items() if k != "released"}  # no history changed
    assert [(e["status"], e["released_by"], e["approved_by"], e["release_id"]) for e in repo.releases()[len(log):]] == [
        ("pending", "a", None, None), ("accepted", "a", "c", n)]
    for w, r in ((world, h.repo), (after, repo)):
        assert w.workflow_sha(SIMPLE) == WIDER_SHA and pending_ids(w) == [] and reach(w, r) == NEW
    with pytest.raises(ReleaseRefused, match="no pending release"):  # once
        after.approve_release(SIMPLE, n, by="d", text_sha=WIDER_SHA)


def test_a_pending_release_is_approved_in_a_world_opened_after_a_restart(h, again):  # noqa: F811
    world = two_documents(h)
    n = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    next_world = open_world(again(), content=provider, **RIGHTS)
    with pytest.raises(ReleaseRefused, match="different person"):  # who made it is kept with it
        next_world.approve_release(SIMPLE, n, by="a", text_sha=WIDER_SHA)
    assert pending_ids(next_world) == [n] and reach(next_world, next_world.store.repo) == OLD
    assert next_world.approve_release(SIMPLE, n, by="c", text_sha=WIDER_SHA)["status"] == "accepted"
    repo = again()
    assert reach(next_world, next_world.store.repo) == NEW and reach(loaded(repo), repo) == NEW
    assert repo.workflows()[SIMPLE] == (WIDER, WIDER_SHA)


# ── A rollback is a release of an earlier version ─────────────────────


def test_a_rollback_by_hash_takes_the_access_back_once_it_is_approved(h, again, started):  # noqa: F811
    world = two_documents(h)
    n = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    world.approve_release(SIMPLE, n, by="c", text_sha=WIDER_SHA)
    world = started(world)
    assert reach(world, h.repo) == NEW
    log = len(h.repo.releases())

    unknown = world.release(SIMPLE, by="a", sha="0" * 64)
    assert unknown["status"] == "refused" and any("no version" in r for r in unknown["reasons"])
    back = world.release(SIMPLE, by="a", sha=OLD_SHA)
    assert back["status"] == "pending" and (back["sha256"], back["previous_sha256"]) == (OLD_SHA, WIDER_SHA)
    repo = again()
    assert reach(world, h.repo) == NEW and reach(loaded(repo), repo) == NEW  # not yet
    with pytest.raises(ReleaseRefused, match="different person"):
        world.approve_release(SIMPLE, back["release_id"], by="a", text_sha=OLD_SHA)
    with pytest.raises(ReleaseRefused, match="is not the digest"):
        world.approve_release(SIMPLE, back["release_id"], by="d", text_sha=WIDER_SHA)
    assert world.approve_release(SIMPLE, back["release_id"], by="d", text_sha=OLD_SHA)["status"] == "accepted"

    repo = again()
    after = loaded(repo)
    for w, r in ((world, h.repo), (after, repo)):
        assert w.workflow_sha(SIMPLE) == OLD_SHA and reach(w, r) == OLD and pending_ids(w) == []
    assert repo.workflows()[SIMPLE] == (TEXT[SIMPLE], OLD_SHA)
    assert {(name, sha) for name, sha, _ in repo.workflow_versions()} == {(SIMPLE, OLD_SHA), (SIMPLE, WIDER_SHA)}  # both are kept
    assert [(e["status"], e["sha256"], e["approved_by"]) for e in repo.releases()[log:]] == [
        ("refused", "0" * 64, None), ("pending", OLD_SHA, None), ("accepted", OLD_SHA, "d")]
    with pytest.raises(ReleaseRefused, match="no pending release"):  # the first release does not come back
        after.approve_release(SIMPLE, n, by="d", text_sha=WIDER_SHA)


# ── A document the repository holds and the world does not ────────────

# d3 is a working document of c, in unit U2: only c opens it
OLD_AND_D3 = {**OLD, "c": {"d3": 1}}


def another_process_adds_a_document(again):
    """Another world on the same repository makes d3, in another unit than the rest: the first world knows nothing of it."""
    other = open_world(again(), content=provider, **RIGHTS)
    other.add_document("d3", "W1", "c", SIMPLE)


def old_version_in_force(world, again, log):
    repo = again()
    after = loaded(repo)
    assert repo.workflows()[SIMPLE] == (TEXT[SIMPLE], OLD_SHA) and after.workflow_sha(SIMPLE) == world.workflow_sha(SIMPLE) == OLD_SHA
    assert [r.doc_id for r in repo.documents()] == ["d1", "d2", "d3"] and reach(after, repo) == OLD_AND_D3
    assert {u: r for u, r in reach(world, repo).items() if u != "c"} == {u: r for u, r in OLD.items() if u != "c"}
    assert [e for e in repo.releases()[log:] if e["accepted"]] == []
    return repo, after


MISSING_ONE = rf"does not hold 1 document\(s\) of {SIMPLE}"


def test_a_world_that_lacks_a_document_of_the_repository_cannot_release(h, again, started):  # noqa: F811
    world = started(two_documents(h))
    log = len(h.repo.releases())
    another_process_adds_a_document(again)
    assert "d3" not in world.documents
    preview = world.release(SIMPLE, by="a", text=WIDER, dry_run=True)
    assert preview["status"] == "refused" and "does not hold 1 document(s) of " + SIMPLE in preview["reasons"][0] and len(preview["reasons"]) == 1
    report = world.release(SIMPLE, by="a", text=WIDER)
    assert report["status"] == "refused" and "does not hold 1 document(s) of " + SIMPLE in report["reasons"][0] and pending_ids(world) == []
    repo, after = old_version_in_force(world, again, log)
    assert [(e["status"], e["sha256"]) for e in repo.releases()[log:]] == [("refused", WIDER_SHA)] and pending_ids(after) == []
    assert after.release(SIMPLE, by="a", text=WIDER, dry_run=True)["status"] == "pending"  # a world that holds d3 may make it


def test_a_document_that_appears_in_the_repository_while_a_release_is_worked_out_refuses_it(h, again, started, monkeypatch):  # noqa: F811
    world = started(two_documents(h))
    log = len(h.repo.releases())
    evaluate = world._evaluate

    def evaluated(*args, **kwargs):
        out = evaluate(*args, **kwargs)
        another_process_adds_a_document(again)  # after the evaluation, before the commit: only the commit's own check can see it
        return out

    monkeypatch.setattr(world, "_evaluate", evaluated)
    report = world.release(SIMPLE, by="a", text=WIDER)
    assert report["status"] == "refused" and "does not hold 1 document(s) of " + SIMPLE in report["reasons"][0] and pending_ids(world) == []
    repo, after = old_version_in_force(world, again, log)
    assert [(e["status"], e["sha256"]) for e in repo.releases()[log:]] == [("refused", WIDER_SHA)] and pending_ids(after) == []


def test_a_world_that_lacks_a_document_of_the_repository_cannot_approve(h, again, started):  # noqa: F811
    world = started(two_documents(h))
    log = len(h.repo.releases())
    n = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    assert world.approve_release(SIMPLE, n, by="c", text_sha=None, dry_run=True)["would_approve"]  # nothing is missing yet
    another_process_adds_a_document(again)
    assert "d3" not in world.documents
    preview = world.approve_release(SIMPLE, n, by="c", text_sha=None, dry_run=True)
    assert not preview["would_approve"] and "does not hold 1 document(s) of " + SIMPLE in preview["reasons"][0]
    with pytest.raises(ReleaseRefused, match=MISSING_ONE):
        world.approve_release(SIMPLE, n, by="c", text_sha=WIDER_SHA)
    old_version_in_force(world, again, log)


def test_a_document_that_appears_in_the_repository_while_an_approval_is_worked_out_refuses_it(h, again, started, monkeypatch):  # noqa: F811
    world = started(two_documents(h))
    log = len(h.repo.releases())
    n = world.release(SIMPLE, by="a", text=WIDER)["release_id"]
    after_the_approval_is_evaluated(monkeypatch, world, lambda: another_process_adds_a_document(again))
    with pytest.raises(ReleaseRefused, match=MISSING_ONE):
        world.approve_release(SIMPLE, n, by="c", text_sha=WIDER_SHA)
    old_version_in_force(world, again, log)


def test_a_document_of_another_workflow_that_the_world_lacks_does_not_refuse_a_release(h, again):  # noqa: F811
    """The check is about the documents of the workflow that is released: o9 is under the other one."""
    world = World({n: Machine.load(_workflow_file(n)) for n in (SIMPLE, OFFICIAL)}, WriteThrough(h.repo, provider))
    people(world)
    release_all_first_versions(world, by="a", approved_by="b")
    other = open_world(again(), content=provider, **RIGHTS)
    other.add_document("o9", "W1", "c", OFFICIAL, assign={"approvers": ["b"], "signer": ["b"]},
                       attrs={"secrecy": "B", "recipient_post": "clerk", "recipient_unit": "U2"})
    assert "o9" not in world.documents
    report = world.release(SIMPLE, by="a", text=WIDER)
    assert report["status"] == "pending", report["reasons"]
    assert world.approve_release(SIMPLE, report["release_id"], by="c", text_sha=WIDER_SHA)["status"] == "accepted"
    repo = again()
    assert repo.workflows()[SIMPLE] == (WIDER, WIDER_SHA) and loaded(repo).documents.keys() == {"o9"}
    guided = edited(TEXT[OFFICIAL], with_note("draft", "A changed note."))
    assert world.release(OFFICIAL, by="a", text=guided)["status"] == "refused"  # but a release of its own workflow is refused
