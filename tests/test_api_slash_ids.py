"""Documents whose id holds "/" (the regulation documents are named `reg-NNNN/text`, `reg-NNNN/rec-N`) are reached through every route that
names a document, and a person who may not read one is refused exactly as for a document that does not exist. A path is read from its end:
`/documents/<id>/versions/<n>` is version n of <id>, so an id that itself ends in `/versions/<n>` is opened at a named version only."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from api_kit import Stack, raw  # noqa: E402
from evalkit.worlds import text_of  # noqa: E402

SLASHED = "reg-0285/text"
ENDS_LIKE_A_VERSION = "reg-0001/versions/3"
OUTSIDER = "z_other_org"  # of another organization, named on no document: may open none


def make(s: Stack, doc_id: str) -> str:
    """The spec's document under the id `doc_id`, made through HTTP by its creator."""
    sp = s.spec
    s.ids.append(doc_id)
    creator = sp.creator or sp.owner
    body = {"workspace": sp.workspace, "workflow": sp.workflow, "owner": None if sp.owner == creator else sp.owner, "invited": sp.invited,
            "assign": {k: v for k, v in sp.assign.items() if s.world.workflows[sp.workflow].create and k in s.world.workflows[sp.workflow].create.assign} or None,
            "attrs": {k: v[0] for k, v in sp.attrs.items()} or None, "text": text_of(doc_id, 1)}
    r = s.post(creator, "/documents", body)
    assert r.status_code == 200 and r.json()["id"] == doc_id, r.text
    return doc_id


@pytest.fixture
def s():
    stack = Stack("regulation_single")
    make(stack, SLASHED)
    make(stack, ENDS_LIKE_A_VERSION)
    return stack


def reader(s: Stack, doc_id: str) -> str:
    return next(p for p in sorted(s.spec.people) if s.world.readable_version(doc_id, p) is not None)


def test_a_reader_opens_a_document_whose_id_holds_a_slash_and_a_named_version_of_it(s):
    who = reader(s, SLASHED)
    r = s.get(who, f"/documents/{SLASHED}")
    assert r.status_code == 200 and r.json()["id"] == SLASHED and r.json() == s.host.open(who, SLASHED)
    r = s.get(who, f"/documents/{SLASHED}/versions/1")
    assert r.status_code == 200 and (r.json()["id"], r.json()["version"]) == (SLASHED, 1) and r.json() == s.host.open(who, SLASHED, "1")


@pytest.mark.parametrize("suffix", ["", "/versions/1"])
def test_a_person_who_may_not_read_it_is_refused_as_for_a_document_that_does_not_exist(s, suffix):
    assert s.world.readable_version(SLASHED, OUTSIDER) is None
    hidden, missing = s.get(OUTSIDER, f"/documents/{SLASHED}{suffix}"), s.get(OUTSIDER, f"/documents/reg-9999/text{suffix}")
    assert hidden.status_code == 404 and raw(hidden) == raw(missing) and sorted(hidden.headers.items()) == sorted(missing.headers.items())


def test_an_upload_and_an_action_on_such_a_document_answer_as_the_host_does(s):
    owner = s.spec.owner
    before = s.world.documents[SLASHED].timeline.version
    r = s.post(owner, f"/documents/{SLASHED}/versions", {"text": text_of(SLASHED, before + 1)})
    assert r.status_code in (200, 403, 404), r.text
    if r.status_code == 200:
        assert s.world.documents[SLASHED].timeline.version == before + 1
    hidden, missing = (s.post(OUTSIDER, f"/documents/{d}/actions", {"action": "submit_for_review"}) for d in (SLASHED, "reg-9999/text"))
    assert hidden.status_code == 404 and raw(hidden) == raw(missing)


def test_an_id_that_ends_like_a_version_is_opened_at_a_named_version_and_its_bare_path_is_read_as_a_version_of_the_rest(s):
    who = reader(s, ENDS_LIKE_A_VERSION)
    r = s.get(who, f"/documents/{ENDS_LIKE_A_VERSION}/versions/1")
    assert r.status_code == 200 and (r.json()["id"], r.json()["version"]) == (ENDS_LIKE_A_VERSION, 1)
    bare, missing = s.get(who, f"/documents/{ENDS_LIKE_A_VERSION}"), s.get(who, "/documents/reg-9999/versions/3")
    assert bare.status_code == 404 and raw(bare) == raw(missing)  # version 3 of "reg-0001", which does not exist
