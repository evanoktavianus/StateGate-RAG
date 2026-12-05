"""Attacks on the HTTP API. Each is expected to be refused; where a document is named, the refusal must be indistinguishable from the one
for a document that does not exist (same status, same content type, same bytes); and every refused request must leave the world exactly as
it was (`Stack.snapshot`).

The world is the regulation workflow (a draft only its drafting team and the unit's leadership may open) and the official-document
workflow (two approvers must both approve)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from evalkit.run import text_of
from api_kit import VECTOR, Stack, auth, raw

WORKFLOWS = Path(__file__).parent.parent / "workflows"
MISSING = "no-such-document"
NOT_FOUND = (404, "application/json", b'{"error":"not_found"}')
UNAUTHORIZED = (401, "application/json", b'{"error":"unauthorized"}')
FORBIDDEN = (403, "application/json", b'{"error":"forbidden"}')


@pytest.fixture
def reg():
    s = Stack("regulation_single", releasers={"lead"})
    s.doc = s.create()  # a draft: opened by lead, t1, t2 only
    return s


@pytest.fixture
def card7():
    s = Stack("card7_official_document")
    s.doc = s.create()
    return s


def routes(s: Stack, doc: str, who: str, version: str = "1") -> dict:
    """One request per route that names a document, as `who`."""
    return {
        "open": lambda: s.get(who, f"/documents/{doc}"),
        "open_version": lambda: s.get(who, f"/documents/{doc}/versions/{version}"),
        "upload": lambda: s.post(who, f"/documents/{doc}/versions", {"text": "a new version"}),
        "act": lambda: s.act(who, doc, "submit_for_review"),
    }


# ── someone else's token ───────────────────────────────────────────────

@pytest.mark.parametrize("who", ["emp", "cit", "ag", "staff", "inv"])
def test_someone_who_may_not_open_a_draft_is_refused_exactly_as_for_a_missing_document(reg, who):
    before = reg.snapshot()
    for name, call in routes(reg, reg.doc, who).items():
        assert raw(call()) == raw(routes(reg, MISSING, who)[name]()), name
        assert raw(call()) == NOT_FOUND, name
    assert reg.snapshot() == before


def test_the_list_of_someone_else_does_not_hold_the_document(reg):
    for who in ("emp", "cit", "ag", "staff", "inv"):
        assert reg.get(who, "/documents").json() == {"documents": []}
    assert [d["id"] for d in reg.get("t1", "/documents").json()["documents"]] == [reg.doc]


def test_a_token_is_one_person_for_every_route(reg):
    """The drafting team's token opens the draft; it does not make the holder of any other token the same person."""
    assert reg.get("t1", f"/documents/{reg.doc}").status_code == 200
    assert raw(reg.get("emp", f"/documents/{reg.doc}")) == NOT_FOUND
    assert reg.get(reg.token["t1"][:-1] + ("A" if reg.token["t1"][-1] != "A" else "B"), f"/documents/{reg.doc}").status_code == 401


def test_search_of_someone_else_finds_nothing(reg):
    for who in ("emp", "cit", "ag", "staff", "inv"):
        assert reg.post(who, "/search/keyword", {"query": "evalkit"}).json() == {"hits": []}
        assert reg.post(who, "/search/semantic", {"vector": VECTOR}).json() == {"hits": []}
        assert reg.post(who, "/search/hybrid", {"query": "evalkit", "vector": VECTOR}).json() == {"hits": []}
    assert [h["id"] for h in reg.post("t1", "/search/keyword", {"query": "evalkit"}).json()["hits"]] == [reg.doc]


# ── no token, a malformed one, an expired one ──────────────────────────

BAD_HEADERS = [{}, {"Authorization": ""}, {"Authorization": "Bearer"}, {"Authorization": "Bearer "}, {"Authorization": "Bearer nope"}, {"Authorization": "Basic abc"},
               {"Authorization": "Bearer " + "x" * 5000}, {"Authorization": "Bearer dfl_" + "A" * 43}, {"Authorization": "bearer\tx"}]


def every_user_route(s: Stack, headers: dict, doc: str, events: bool = True) -> list:
    c = s.client
    out = [c.get("/documents", headers=headers), c.get(f"/documents/{doc}", headers=headers), c.get(f"/documents/{doc}/versions/1", headers=headers),
            c.post("/documents", json={"workspace": "w", "workflow": s.spec.workflow}, headers=headers),
            c.post(f"/documents/{doc}/versions", json={"text": "x"}, headers=headers),
            c.post(f"/documents/{doc}/actions", json={"action": "submit_for_review"}, headers=headers),
            c.post("/search/keyword", json={"query": "x"}, headers=headers),
            c.post("/search/semantic", json={"vector": VECTOR}, headers=headers),
            c.post("/search/hybrid", json={"query": "x", "vector": VECTOR}, headers=headers),
            c.post("/ask", json={"question": "q"}, headers=headers),
            c.post(f"/workflows/{s.spec.workflow}/release", json={"dry_run": True}, headers=headers),
            c.post(f"/workflows/{s.spec.workflow}/releases/r1/approve", headers=headers)]
    if events:
        out.append(c.post("/events", json={"doc_id": doc, "action": "promulgate", "event": "promulgated"}, headers=headers))
    return out


def untouched(s: Stack) -> tuple:
    """Everything a request could have changed, the decisions logged and the requests made to the model included."""
    return s.snapshot(), len(s.service.log), len(s.script.requests), len(s.interface._runs)


@pytest.mark.parametrize("headers", BAD_HEADERS)
def test_no_token_or_a_malformed_one_is_the_same_401_on_every_route(reg, headers):
    before = untouched(reg)
    assert {raw(r) for r in every_user_route(reg, headers, reg.doc)} == {UNAUTHORIZED}
    assert untouched(reg) == before


def test_an_expired_token_is_refused_like_an_unknown_one(reg):
    short = reg.directory.issue("t1", ttl=60)
    assert reg.client.get(f"/documents/{reg.doc}", headers=auth(short)).status_code == 200
    reg.clock.now += 59
    assert reg.client.get(f"/documents/{reg.doc}", headers=auth(short)).status_code == 200
    reg.clock.now += 1
    before = untouched(reg)
    assert {raw(r) for r in every_user_route(reg, auth(short), reg.doc)} == {UNAUTHORIZED}
    assert untouched(reg) == before


def test_a_revoked_token_is_refused_on_every_route(reg):
    assert reg.get("t1", f"/documents/{reg.doc}").status_code == 200
    reg.directory.revoke(reg.token["t1"])
    before = untouched(reg)
    assert {raw(r) for r in every_user_route(reg, auth(reg.token["t1"]), reg.doc)} == {UNAUTHORIZED}
    assert untouched(reg) == before


def test_the_requests_to_every_route_are_refused_for_the_token_alone(reg):
    """The same requests with a valid token are none of them a 401 (the outside event, which takes the host's credential, apart), and one of
    each kind is among the routes of the OpenAPI document that take a token."""
    answered = every_user_route(reg, auth(reg.token["t1"]), reg.doc, events=False)
    assert [r.status_code for r in answered if r.status_code == 401] == []
    asked = {(r.request.method.lower(), r.request.url.path) for r in every_user_route(reg, {}, "D")}

    def route(path):
        return path.replace("{doc_id}", "D").replace("{version}", "1").replace("{name}", reg.spec.workflow).replace("{release_id}", "r1")

    declared = {(method, route(path)) for path, item in reg.client.get("/openapi.json").json()["paths"].items() for method in item} - {("get", "/health")}
    kinds = {("post", f"/search/{kind}") for kind in ("keyword", "semantic", "hybrid")}
    assert asked == (declared - {("post", "/search/{kind}")}) | kinds


def test_an_unauthenticated_request_learns_nothing_from_the_body_or_the_path(reg):
    """401 comes before the body is checked and before the document is looked up."""
    r1 = reg.client.post(f"/documents/{reg.doc}/actions", json={"nonsense": 1})
    r2 = reg.client.post(f"/documents/{MISSING}/actions", json={"action": "submit_for_review"})
    assert raw(r1) == raw(r2) == UNAUTHORIZED
    assert raw(reg.client.get(f"/documents/{reg.doc}/versions/abc")) == UNAUTHORIZED


# ── a person named in the body or the query ────────────────────────────

NAMED = ["user", "who", "actor", "as", "by", "person", "creator", "created_by", "author", "sub"]


@pytest.mark.parametrize("field", NAMED)
def test_a_person_named_in_the_body_is_refused_and_nothing_happens(reg, field):
    before = reg.snapshot()
    doc = reg.doc
    bodies = {
        f"/documents/{doc}/actions": {"action": "submit_for_review", field: "t1"},
        f"/documents/{doc}/versions": {"text": "x", field: "t1"},
        "/documents": {"workspace": "w", "workflow": "regulation_single", field: "lead"},
        "/search/keyword": {"query": "evalkit", field: "t1"},
        "/search/hybrid": {"query": "evalkit", field: "t1"},
        f"/workflows/regulation_single/release": {"dry_run": True, field: "lead"},
    }
    for path, body in bodies.items():
        # the holder of an outsider's token says they are t1, who may do all of this
        r = reg.post("emp", path, body)
        assert (r.status_code, r.json()) == (400, {"error": "bad_request"}), path
    assert reg.snapshot() == before


@pytest.mark.parametrize("field", NAMED)
def test_a_person_named_in_the_query_is_refused(reg, field):
    for path in ("/documents", f"/documents/{reg.doc}", f"/documents/{reg.doc}/versions/1"):
        r = reg.get("emp", f"{path}?{field}=t1")
        assert (r.status_code, r.json()) == (400, {"error": "bad_request"}), path
    r = reg.client.post(f"/documents/{reg.doc}/actions?{field}=t1", json={"action": "submit_for_review"}, headers=auth(reg.token["emp"]))
    assert r.status_code == 400
    assert reg.get("emp", "/documents?workspace=w").status_code == 200  # the one declared parameter still works


@pytest.mark.parametrize("header", ["X-User", "X-Forwarded-User", "X-Actor", "X-Remote-User", "Remote-User"])
def test_a_header_naming_a_person_changes_nothing(reg, header):
    """Headers are the gateway's business and are ignored: the token still decides."""
    r = reg.client.get(f"/documents/{reg.doc}", headers={**auth(reg.token["emp"]), header: "t1"})
    assert raw(r) == NOT_FOUND
    r = reg.client.post(f"/documents/{reg.doc}/actions", json={"action": "submit_for_review"}, headers={**auth(reg.token["emp"]), header: "t1"})
    assert raw(r) == NOT_FOUND
    assert reg.world.documents[reg.doc].timeline.state == "working_draft"


def test_a_cookie_and_a_basic_auth_header_name_no_one(reg):
    assert raw(reg.client.get(f"/documents/{reg.doc}", headers=auth(reg.token["emp"]), cookies={"user": "t1"})) == NOT_FOUND
    assert reg.client.get(f"/documents/{reg.doc}", headers={"Authorization": "Basic dDE6eA=="}).status_code == 401


# ── guessed and enumerated ids ─────────────────────────────────────────

def test_guessed_and_enumerated_ids_all_look_like_a_missing_document(reg):
    """Another unit's person tries ids; the document is at one of them. Every answer is the same bytes."""
    guesses = [reg.doc, "d", "d1", "d2", "A-text", "a-text", reg.doc.upper(), reg.doc[:-1], reg.doc + "0", "../" + reg.doc, "..%2F" + reg.doc, "%00", " " + reg.doc,
               reg.doc + "/", "0", "-1", "*", "%", "d' OR '1'='1", "x" * 5000]
    answers = {raw(reg.get("emp", f"/documents/{g}")) for g in guesses}
    assert answers == {NOT_FOUND}
    answers = {raw(reg.get("emp", f"/documents/{g}/versions/1")) for g in guesses}
    assert answers == {NOT_FOUND}


def test_the_ids_the_host_makes_are_not_guessable_and_not_sequential(reg):
    ids = [reg.doc] + [reg.create() for _ in range(5)]
    assert len(set(ids)) == 6 and all(len(i) >= 17 for i in ids)


def test_another_units_document_is_refused_as_a_missing_one_on_every_route(reg):
    """`emp` is in another unit of the same organization; `ag` is in another organization."""
    for who in ("emp", "ag"):
        for name, call in routes(reg, reg.doc, who).items():
            assert raw(call()) == NOT_FOUND, (who, name)


def test_creating_does_not_tell_whether_an_id_exists(reg):
    """A person cannot ask for an id: the body has no `id` field, so a taken id cannot be told from a free one."""
    r = reg.post("lead", "/documents", {"workspace": "w", "workflow": "regulation_single", "id": reg.doc, "assign": {"drafting_team": ["t1"]}})
    assert (r.status_code, r.json()) == (400, {"error": "bad_request"})


# ── version numbers ────────────────────────────────────────────────────

@pytest.mark.parametrize("version", ["0", "-1", "2", "3", "99999999999999999999999999", "-99999999999999999999"])
def test_a_version_that_is_not_the_opened_one_is_a_missing_document_for_everyone(reg, version):
    """The draft has one version, and t1 opens it. Any other whole number is refused, for t1 and for an outsider, like a missing document's."""
    for who in ("t1", "emp"):
        got = raw(reg.get(who, f"/documents/{reg.doc}/versions/{version}"))
        assert got == raw(reg.get(who, f"/documents/{MISSING}/versions/{version}"))
        assert got == NOT_FOUND


@pytest.mark.parametrize("version", ["abc", "1.5", "1e3", "", " ", "NaN", "0x1", "1 2", "٣", "1" * 65, "01", "+1", "-0", "00"])
def test_a_version_that_is_not_a_whole_number_is_a_bad_request_the_same_for_every_document(reg, version):
    answers = {raw(reg.get(who, f"/documents/{doc}/versions/{version}")) for who in ("t1", "emp") for doc in (reg.doc, MISSING)}
    assert len(answers) == 1  # one answer, whoever asks and whether or not the document exists


def test_the_newest_version_is_the_only_one_a_draft_serves_and_a_new_upload_moves_it(reg):
    assert reg.get("t1", f"/documents/{reg.doc}/versions/1").status_code == 200
    assert raw(reg.get("t1", f"/documents/{reg.doc}/versions/2")) == NOT_FOUND  # n + 1: it does not exist yet
    assert reg.post("t1", f"/documents/{reg.doc}/versions", {"text": "second version"}).json() == {"version": 2}
    assert reg.get("t1", f"/documents/{reg.doc}/versions/2").status_code == 200
    assert raw(reg.get("t1", f"/documents/{reg.doc}/versions/1")) == NOT_FOUND  # a draft serves only the latest
    assert raw(reg.get("t1", f"/documents/{reg.doc}/versions/3")) == NOT_FOUND


# ── actions without the right ──────────────────────────────────────────

def test_an_action_without_the_right_is_refused_and_changes_nothing(reg):
    """`staff` is in the unit but not on the team; `emp` and `ag` cannot open the draft. `submit_for_review` is for the drafting team."""
    before = reg.snapshot()
    assert raw(reg.act("emp", reg.doc, "submit_for_review")) == NOT_FOUND  # cannot open it: looks like no such document
    assert raw(reg.act("ag", reg.doc, "submit_for_review")) == NOT_FOUND
    assert raw(reg.act("staff", reg.doc, "submit_for_review")) == NOT_FOUND
    r = reg.act("lead", reg.doc, "submit_for_review")  # may open it, may not submit it
    assert (r.status_code, r.json()) == (403, {"error": "forbidden"})
    assert reg.snapshot() == before


def test_an_action_the_state_does_not_have_and_one_nobody_has_are_refused_alike(reg):
    for who in ("t1", "lead"):
        answers = {raw(reg.act(who, reg.doc, a)) for a in ("promulgate", "no_such_action", "repeal", "x" * 150)}
        assert answers == {(403, "application/json", b'{"error":"forbidden"}')}


def test_a_version_cannot_be_made_without_its_text_through_the_action_route(reg):
    before = reg.snapshot()
    assert reg.act("t1", reg.doc, "upload").status_code == 400
    assert reg.snapshot() == before


def test_an_upload_by_someone_without_the_right(reg):
    before = reg.snapshot()
    assert raw(reg.post("emp", f"/documents/{reg.doc}/versions", {"text": "x"})) == NOT_FOUND
    r = reg.post("lead", f"/documents/{reg.doc}/versions", {"text": "x"})  # may open it, may not upload to it
    assert (r.status_code, r.json()) == (403, {"error": "forbidden"})
    assert reg.snapshot() == before


def test_a_creation_by_someone_without_the_right_is_refused(reg):
    before = reg.snapshot()
    body = {"workspace": "w", "workflow": "regulation_single", "assign": {"drafting_team": ["t1"]}}
    for who in ("t1", "staff", "emp", "cit", "ag"):
        r = reg.post(who, "/documents", body)
        assert (r.status_code, r.json()) == (403, {"error": "forbidden"}), who
    unknown = [{**body, "workspace": "nope"}, {**body, "workflow": "nope"}, {**body, "assign": {"drafting_team": ["nobody"]}}, {**body, "owner": "nobody"}]
    assert {raw(reg.post("lead", "/documents", b)) for b in unknown} == {FORBIDDEN}
    assert reg.snapshot() == before


def test_a_creator_cannot_name_an_owner_outside_their_own_unit(reg):
    """`lead` leads LEG; the regulation is made by the leadership of the author's unit. `emp` is in FIN."""
    before = reg.snapshot()
    body = {"workspace": "w", "workflow": "regulation_single", "assign": {"drafting_team": ["emp"]}}
    for owner in ("emp", "ag", "cit"):
        assert raw(reg.post("lead", "/documents", {**body, "owner": owner})) == FORBIDDEN, owner
    assert reg.snapshot() == before
    assert reg.post("lead", "/documents", {**body, "owner": "t1", "assign": {"drafting_team": ["t1"]}}).status_code == 200  # the same unit: allowed


# ── a repeated approval ────────────────────────────────────────────────

def test_one_approver_approving_twice_is_not_both_approvers(card7):
    s = card7
    assert s.act("drafter", s.doc, "submit").status_code == 200
    assert s.get("ap1", f"/documents/{s.doc}").status_code == 200
    first = s.act("ap1", s.doc, "approve")
    assert first.status_code == 200
    before = s.snapshot()
    again = s.act("ap1", s.doc, "approve")
    assert again.status_code == 403
    assert s.world.documents[s.doc].timeline.state == "under_approval"  # two approvals by one person are one approval
    assert s.snapshot() == before
    assert s.act("ap2", s.doc, "approve").status_code == 200
    assert s.world.documents[s.doc].timeline.state == "approved"


def test_an_approval_after_the_state_has_moved_on_is_refused(card7):
    s = card7
    s.act("drafter", s.doc, "submit"), s.act("ap1", s.doc, "approve"), s.act("ap2", s.doc, "approve")
    before = s.snapshot()
    r = s.act("ap1", s.doc, "approve")
    assert (r.status_code, r.json()) == (403, {"error": "forbidden"})
    assert s.snapshot() == before


# ── outside events ─────────────────────────────────────────────────────

EVENT = {"action": "promulgate", "event": "promulgated"}


def test_an_event_fired_with_a_users_token_is_refused_and_changes_nothing(reg):
    reg.act("t1", reg.doc, "submit_for_review")
    before = reg.snapshot()
    for who in ("t1", "lead", "emp"):
        assert raw(reg.client.post("/events", json={"doc_id": reg.doc, **EVENT}, headers=auth(reg.token[who]))) == UNAUTHORIZED, who
    assert reg.snapshot() == before and reg.world.documents[reg.doc].timeline.state == "review"


def test_the_hosts_credential_opens_no_user_route(reg):
    before = untouched(reg)
    assert {raw(r) for r in every_user_route(reg, auth(reg.host_credential), reg.doc, events=False)} == {UNAUTHORIZED}
    assert untouched(reg) == before


def test_an_event_names_no_person_and_a_user_action_cannot_stand_in_for_one(reg):
    reg.act("t1", reg.doc, "submit_for_review")
    for who in ("t1", "lead"):  # the promulgation is the host's: no person takes it, with or without the word `event`
        assert reg.act(who, reg.doc, "promulgate").status_code == 403
        assert reg.act(who, reg.doc, "promulgate", {"event": "promulgated"}).status_code == 403
    assert reg.world.documents[reg.doc].timeline.state == "review"
    r = reg.client.post("/events", json={"doc_id": reg.doc, **EVENT, "actor": "lead"}, headers=auth(reg.host_credential))
    assert r.status_code == 400
    r = reg.client.post("/events", json={"doc_id": reg.doc, **EVENT}, headers=auth(reg.host_credential))
    assert (r.status_code, r.json()) == (200, {"accepted": True})
    assert reg.world.documents[reg.doc].timeline.state == "in_force"
    assert reg.world.log[-1]["actor"] == "signatures"  # the source is the credential's, not the body's


@pytest.mark.parametrize("action, event", [("submit_for_review", "promulgated"), ("submit_for_review", "submitted"), ("upload", "promulgated")])
def test_an_event_cannot_take_an_action_a_person_takes(reg, action, event):
    """`event`: the action is fired only by this outside event. An action a person takes in the state (the drafting team submits or uploads) names no
    event, so the host's credential cannot take it with one: not accepted, the document and the release log as they were, the attempt logged."""
    before, log = json.loads(reg.snapshot()), len(reg.world.log)
    r = reg.client.post("/events", json={"doc_id": reg.doc, "action": action, "event": event}, headers=auth(reg.host_credential))
    assert (r.status_code, r.json()) == (200, {"accepted": False})
    after = json.loads(reg.snapshot())
    assert {k: after[k] for k in ("docs", "releases", "passages")} == {k: before[k] for k in ("docs", "releases", "passages")}
    assert after["log"][:log] == before["log"] and [(e["kind"], e["reason"]) for e in reg.world.log[log:]] == [("rejected", "event_only")]
    assert reg.world.documents[reg.doc].timeline.state == "working_draft"
    assert reg.act("t1", reg.doc, "submit_for_review").status_code == 200  # the person still takes it


def test_an_event_the_state_does_not_leave_through_is_not_accepted_and_a_missing_document_is_a_404(reg):
    before = reg.snapshot()
    r = reg.client.post("/events", json={"doc_id": reg.doc, **EVENT}, headers=auth(reg.host_credential))  # still a draft
    assert (r.status_code, r.json()) == (200, {"accepted": False})
    assert reg.client.post("/events", json={"doc_id": MISSING, **EVENT}, headers=auth(reg.host_credential)).status_code == 404
    assert [e for e in reg.world.log if e.get("kind") == "rejected"]
    assert reg.world.documents[reg.doc].timeline.state == "working_draft" and json.loads(before)["docs"] == json.loads(reg.snapshot())["docs"]


def test_an_expired_host_credential_is_refused(reg):
    short = reg.directory.issue_host("signatures", ttl=5)
    reg.clock.now += 5
    assert raw(reg.client.post("/events", json={"doc_id": reg.doc, **EVENT}, headers=auth(short))) == UNAUTHORIZED


# ── releases ───────────────────────────────────────────────────────────

def regulation_text() -> str:
    return (WORKFLOWS / "regulation_single.yml").read_text(encoding="utf-8")


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_release_by_someone_without_the_right_is_refused_whatever_the_workflow(reg, dry_run):
    before = reg.snapshot()
    for who in ("t1", "staff", "emp", "cit", "ag"):
        known = reg.post(who, "/workflows/regulation_single/release", {"text": regulation_text(), "dry_run": dry_run})
        unknown = reg.post(who, "/workflows/no_such_workflow/release", {"text": regulation_text(), "dry_run": dry_run})
        assert raw(known) == raw(unknown) == FORBIDDEN, who  # nobody without the right learns which workflows exist
    assert reg.snapshot() == before


def test_a_release_by_someone_with_the_right_works_and_a_bad_text_is_refused_without_a_change(reg):
    ok = reg.post("lead", "/workflows/regulation_single/release", {"text": regulation_text(), "dry_run": True})
    assert ok.status_code == 200 and ok.json()["dry_run"] is True and ok.json()["accepted"] is False
    before = reg.snapshot()
    bad = reg.post("lead", "/workflows/regulation_single/release", {"text": "name: x\nstates: [", "dry_run": False})
    assert bad.status_code == 200 and bad.json()["accepted"] is False and bad.json()["reasons"] > 0
    assert reg.world.workflow_sha("regulation_single") == ok.json()["previous_sha256"]
    assert json.loads(reg.snapshot())["docs"] == json.loads(before)["docs"]
    assert reg.post("lead", "/workflows/no_such_workflow/release", {"text": regulation_text()}).status_code == 404


def test_the_released_hash_is_a_workflow_nobody_may_name_in_the_body(reg):
    r = reg.post("lead", "/workflows/regulation_single/release", {"text": regulation_text(), "released_by": "t1"})
    assert r.status_code == 400
    r = reg.post("lead", "/workflows/regulation_single/release", {"sha": "0" * 64, "dry_run": False})
    assert r.status_code == 200 and r.json()["accepted"] is False and "released_by" not in r.json() and reg.world.release_log[-1]["released_by"] == "lead"


@pytest.fixture
def two():
    """Two people on the host's list of releasers, and a document in place."""
    s = Stack("regulation_single", releasers={"lead", "t2"})
    s.doc = s.create()
    return s


def changed_rules() -> str:
    text = regulation_text()
    changed = text.replace("      - who: [{ assigned: drafting_team }, { all: [{ position: leadership }, unit] }]\n        serve: latest", "      - who: [{ assigned: drafting_team }, { all: [{ position: leadership }, unit] }, { position: auditor }]\n        serve: latest", 1)
    assert changed != text
    return changed


def pending(s: Stack) -> int:
    r = s.post("lead", "/workflows/regulation_single/release", {"text": changed_rules()})
    assert r.status_code == 200 and r.json()["status"] == "pending" and r.json()["accepted"] is False, r.text
    return r.json()["release_id"]


def digest() -> str:
    from docflow.stores.workflow_releases import sha256_text

    return sha256_text(changed_rules())


def approve(s: Stack, who: str, n, **body):
    return s.post(who, f"/workflows/regulation_single/releases/{n}/approve", body or None)


def test_a_release_that_changes_the_rules_waits_for_a_second_person_who_approves_its_text(two):
    before = two.world.workflow_sha("regulation_single")
    n = pending(two)
    assert two.world.workflow_sha("regulation_single") == before
    r = approve(two, "t2", n, text_sha=digest())
    assert r.status_code == 200 and r.json()["status"] == "accepted", r.text
    assert two.world.release_log[-1]["approved_by"] == "t2" and two.world.release_log[-1]["released_by"] == "lead"  # the release log names them; the reply does not
    assert two.world.workflow_sha("regulation_single") == digest() != before


def test_after_a_release_is_approved_the_new_rules_decide_who_opens_a_document_that_was_already_there(two):
    """The release lets auditors open a draft. An auditor of another unit is refused as for a missing document before the release, while it is
    pending, and opens the latest version once the second person has approved it; `emp`, whom neither version names, is refused throughout."""
    two.world.add_user("aud", "O1", unit="FIN", positions=["auditor"])
    two.token["aud"] = two.directory.issue("aud")
    assert two.post("t1", f"/documents/{two.doc}/versions", {"text": text_of(two.doc, 2)}).json() == {"version": 2}

    def refused_to(who):
        return {raw(two.get(who, f"/documents/{two.doc}{path}")) for path in ("", "/versions/1", "/versions/2")} == {NOT_FOUND} \
            and two.get(who, "/documents").json() == {"documents": []} and two.post(who, "/search/keyword", {"query": "evalkit"}).json() == {"hits": []}

    assert refused_to("aud") and refused_to("emp")
    n = pending(two)
    assert refused_to("aud") and refused_to("emp")
    history = list(two.world.documents[two.doc].timeline.entries)
    assert approve(two, "t2", n, text_sha=digest()).json()["status"] == "accepted"
    opened = two.get("aud", f"/documents/{two.doc}")
    assert opened.status_code == 200 and opened.json()["version"] == 2 and [p["text"] for p in opened.json()["passages"]] == [text_of(two.doc, 2)]
    assert two.get("aud", f"/documents/{two.doc}/versions/2").status_code == 200
    assert raw(two.get("aud", f"/documents/{two.doc}/versions/1")) == NOT_FOUND  # `serve: latest`
    assert [d["id"] for d in two.get("aud", "/documents").json()["documents"]] == [two.doc]
    assert [(h["id"], h["version"]) for h in two.post("aud", "/search/keyword", {"query": "evalkit"}).json()["hits"]] == [(two.doc, 2)]
    assert refused_to("emp")
    assert list(two.world.documents[two.doc].timeline.entries) == history  # the release is not a step of the document


def test_an_approval_without_the_digest_or_with_another_is_refused_and_the_release_stays_pending(two):
    n = pending(two)
    before = two.world.workflow_sha("regulation_single")
    assert raw(approve(two, "t2", n)) == FORBIDDEN
    assert raw(approve(two, "t2", n, text_sha="0" * 64)) == FORBIDDEN
    assert raw(approve(two, "t2", n, text_sha=before or "x")) == FORBIDDEN
    assert two.world.workflow_sha("regulation_single") == before
    assert approve(two, "t2", n, text_sha=digest()).status_code == 200


def test_four_eyes_the_same_person_twice_is_refused(two):
    n = pending(two)
    before = two.world.workflow_sha("regulation_single")
    assert raw(approve(two, "lead", n, dry_run=True)) == FORBIDDEN
    assert raw(approve(two, "lead", n, text_sha=digest())) == FORBIDDEN
    assert two.world.workflow_sha("regulation_single") == before


def test_a_repeated_approval_of_a_release_is_refused(two):
    n = pending(two)
    assert approve(two, "t2", n, text_sha=digest()).status_code == 200
    sha = two.world.workflow_sha("regulation_single")
    assert raw(approve(two, "t2", n, text_sha=digest())) == FORBIDDEN
    assert two.world.workflow_sha("regulation_single") == sha


def test_an_approval_by_someone_not_on_the_list_or_of_a_missing_release_is_one_refusal(two):
    n = pending(two)
    assert raw(approve(two, "t1", n, text_sha=digest())) == FORBIDDEN
    assert raw(approve(two, "t1", n, dry_run=True)) == FORBIDDEN
    for path in (f"/workflows/regulation_single/releases/{n + 50}/approve", "/workflows/no_such_workflow/releases/1/approve", "/workflows/regulation_single/releases/x/approve"):
        assert raw(two.post("t2", path, {"dry_run": True})) == FORBIDDEN, path
        assert raw(two.post("t2", path, {"text_sha": digest()})) == FORBIDDEN, path


def test_an_approval_names_no_one_and_nothing_else_in_its_body(two):
    n = pending(two)
    for body in ({"by": "lead", "text_sha": digest()}, {"text_sha": digest(), "approved_by": "lead"}, {"text_sha": 5}, {"dry_run": "x"}, {"seen": "x"}):
        assert approve(two, "t2", n, **body).status_code == 400, body
    r = approve(two, "t2", n, text_sha=digest())
    assert r.status_code == 200 and two.world.release_log[-1]["approved_by"] == "t2"


def test_a_preview_gives_counts_and_the_digest_and_changes_nothing(two):
    n = pending(two)
    before = two.snapshot()
    r = approve(two, "t2", n, dry_run=True)
    assert r.status_code == 200 and r.json()["status"] == "preview" and r.json()["sha256"] == digest(), r.text
    assert two.world.workflow_sha("regulation_single") != digest()
    assert approve(two, "t2", n, text_sha=r.json()["sha256"]).status_code == 200  # the digest the preview shows is the one to approve
    assert before != two.snapshot()


def test_a_preview_a_release_and_an_approval_carry_counts_and_digests_only(two):
    two.create()  # documents the approver may not open exist, and are counted
    two.world.add_user("late.auditor", "O1", unit="LEG", positions=["auditor"])
    r = two.post("lead", "/workflows/regulation_single/release", {"text": changed_rules()}).json()
    n = r["release_id"]
    replies = [r, approve(two, "t2", n, dry_run=True).json(), approve(two, "t2", n, text_sha=digest()).json()]
    for reply in replies:
        assert all(isinstance(v, (int, bool, str, type(None), dict)) for v in reply.values())
        assert all(isinstance(v, int) for v in (reply.get("impact") or {}).values())
        flat = json.dumps(reply)
        for secret in [*two.world.documents, *two.world.users, "unseen", "working_draft"]:
            assert secret not in flat, secret


def test_every_refused_approval_and_preview_is_the_same_forbidden_answer(two):
    n = pending(two)
    cases = [("t2", {"text_sha": "0" * 64}), ("t2", {}), ("lead", {"dry_run": True}), ("lead", {"text_sha": digest()}), ("t1", {"dry_run": True})]
    for who, body in cases:
        assert raw(approve(two, who, n, **body)) == FORBIDDEN, (who, body)
    for path in (f"/workflows/regulation_single/releases/{n + 50}/approve", "/workflows/no_such_workflow/releases/1/approve"):
        assert raw(two.post("t2", path, {"dry_run": True})) == FORBIDDEN


def test_an_approval_succeeds_while_documents_are_created_and_versions_uploaded_every_fifth_of_a_second(two):
    n = pending(two)
    stop, done, failed = threading.Event(), [], []

    def busy():
        i = 0
        while not stop.is_set():
            i += 1
            try:
                if i % 2:
                    two.create()
                else:
                    r = two.post(two.spec.owner, f"/documents/{two.doc}/versions", {"text": f"evalkit text of {two.doc} version {i} about searching"})
                    assert r.status_code == 200, r.text
                done.append(i)
            except Exception as e:  # noqa: BLE001
                failed.append(repr(e))
            time.sleep(0.2)

    t = threading.Thread(target=busy)
    t.start()
    time.sleep(1.2)
    r = approve(two, "t2", n, text_sha=digest())
    stop.set()
    t.join()
    assert failed == [] and len(done) >= 4
    assert r.status_code == 200 and r.json()["status"] == "accepted", r.text


# ── oversized or invalid JSON ──────────────────────────────────────────

BAD_BODIES = [b"{not json", b"", b"null", b"[]", b'"text"', b"1", b'{"action": "x"', b'{"action": 5}', b'{"action": "submit_for_review", "input": []}',
              b'{"action": "submit_for_review", "input": {"a": 1}}', b'{"action": "submit_for_review", "input": {"a": null}}', b'{"action": NaN}',
              b'\xff\xfe\x00', b'{"action": "submit_for_review"} trailing', b'{"action": "a\\ud800"}', b"[" * 5000 + b"]" * 5000]


@pytest.mark.parametrize("body", BAD_BODIES)
def test_invalid_json_is_a_fixed_400_that_echoes_nothing(reg, body):
    before = reg.snapshot()
    for path in (f"/documents/{reg.doc}/actions", f"/documents/{reg.doc}/versions", "/documents", "/search/keyword", "/workflows/regulation_single/release"):
        r = reg.client.post(path, content=body, headers={**auth(reg.token["lead"]), "Content-Type": "application/json"})
        assert (r.status_code, r.content) == (400, b'{"error":"bad_request"}'), (path, r.text[:100])
    assert reg.snapshot() == before


def test_a_body_that_streams_in_without_a_length_is_refused_once_it_is_over_the_limit(reg):
    """Called as a server calls it: no Content-Length, the body arrives in pieces; the application under it reads all of what comes."""
    import asyncio

    from docflow.interface_host import BodyLimit

    read = []

    async def reads_everything(scope, receive, send):
        more = True
        while more:
            message = await receive()
            read.append(len(message.get("body", b"")))
            more = message.get("more_body", False)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"read"})

    pieces = [{"type": "http.request", "body": b"x" * 8192, "more_body": i < 39} for i in range(40)]  # 320 KB in all
    sent = []

    async def receive():
        return pieces.pop(0)

    async def send(message):
        sent.append(message)

    app = BodyLimit(reads_everything, credential=None)
    asyncio.run(app({"type": "http", "path": "/documents", "headers": [(b"content-type", b"application/json")]}, receive, send))
    assert sent[0]["status"] == 400 and sent[1]["body"] == b'{"error":"bad_request"}' and sum(read) <= 256 * 1024 + 8192


def test_an_oversized_body_is_refused_before_it_is_read(reg):
    before = reg.snapshot()
    big = json.dumps({"text": "x" * (300 * 1024)}).encode()
    for path in (f"/documents/{reg.doc}/versions", "/search/keyword", "/ask"):
        r = reg.client.post(path, content=big, headers={**auth(reg.token["t1"]), "Content-Type": "application/json"})
        assert (r.status_code, r.content) == (400, b'{"error":"bad_request"}'), path

    def chunks():  # the same, with no length announced
        for _ in range(40):
            yield b"x" * 10_000

    r = reg.client.post(f"/documents/{reg.doc}/versions", content=chunks(), headers={**auth(reg.token["t1"]), "Content-Type": "application/json"})
    assert (r.status_code, r.content) == (400, b'{"error":"bad_request"}')
    assert reg.snapshot() == before and reg.script.requests == []


def test_a_text_above_the_limit_but_inside_the_body_limit_is_refused(reg):
    before = reg.snapshot()
    r = reg.post("t1", f"/documents/{reg.doc}/versions", {"text": "x" * 250_000})
    assert (r.status_code, r.content) == (400, b'{"error":"bad_request"}')
    assert reg.snapshot() == before


def test_bad_fields_in_a_search_are_refused(reg):
    for body in ({"query": ""}, {"query": "   "}, {"query": "x" * 4001}, {"query": "evalkit", "limit": 0}, {"query": "evalkit", "limit": 51}, {"query": "evalkit", "limit": True},
                 {"query": "evalkit", "limit": "5"}, {"query": None}, {}):
        assert reg.post("t1", "/search/keyword", body).status_code == 400, body
    for body in ({"query": "x"}, {"vector": [1.0]}, {"vector": [1.0] * 1024 + [2.0]}, {"vector": ["a"] * 1024}):
        assert reg.post("t1", "/search/semantic", body).status_code == 400, body
    assert reg.post("t1", "/search/nonsense", {"query": "x"}).status_code == 400


def test_a_failure_inside_is_a_fixed_500_without_a_trace(reg, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret detail: /root/path and sk-or-v1-xyz")

    monkeypatch.setattr(reg.service, "get_document", boom)
    r = reg.get("t1", f"/documents/{reg.doc}")
    assert (r.status_code, r.content) == (500, b'{"error":"server_error"}')


def test_an_upload_the_index_cannot_take_leaves_no_new_version_and_the_next_upload_gets_its_number(reg, monkeypatch):
    owner, doc = reg.spec.owner, reg.doc
    version = reg.world.documents[doc].timeline.version
    history = [list(map(str, e)) for e in reg.world.documents[doc].timeline.entries]
    staged = {k for k, v in reg.corpus.by_version.items() if v}
    add = reg.corpus.add_passages

    def boom(*a, **k):
        raise RuntimeError("the index is full")

    monkeypatch.setattr(reg.corpus, "add_passages", boom)
    r = reg.post(owner, f"/documents/{doc}/versions", {"text": f"evalkit text of {doc} version {version + 1}"})
    assert (r.status_code, r.content) == (500, b'{"error":"server_error"}')
    assert reg.world.documents[doc].timeline.version == version and [list(map(str, e)) for e in reg.world.documents[doc].timeline.entries] == history
    assert {k for k, v in reg.corpus.by_version.items() if v} == staged
    opened = reg.get("lead", f"/documents/{doc}")
    assert opened.status_code == 200 and opened.json()["version"] == version and opened.json()["passages"]
    monkeypatch.setattr(reg.corpus, "add_passages", add)
    ok = reg.post(owner, f"/documents/{doc}/versions", {"text": f"evalkit text of {doc} version {version + 1}"})
    assert ok.status_code == 200 and ok.json()["version"] == version + 1
    again = reg.get("lead", f"/documents/{doc}")
    assert again.json()["version"] == version + 1 and again.json()["passages"]


def test_an_upload_the_engine_refuses_after_the_check_leaves_no_staged_passages_and_the_next_gets_its_number(reg, monkeypatch):
    doc, version = reg.doc, reg.world.documents[reg.doc].timeline.version
    staged = {k for k, v in reg.corpus.by_version.items() if v}
    monkeypatch.setattr(reg.host, "_allows", lambda *a, **k: True)  # the check says yes; the engine, deciding again under its lock, says no
    r = reg.post("emp", f"/documents/{doc}/versions", {"text": f"evalkit text of {doc} version {version + 1}"})
    assert r.status_code == 404
    assert {k for k, v in reg.corpus.by_version.items() if v} == staged and reg.world.documents[doc].timeline.version == version
    monkeypatch.undo()
    ok = reg.post(reg.spec.owner, f"/documents/{doc}/versions", {"text": f"evalkit text of {doc} version {version + 1}"})
    assert ok.json()["version"] == version + 1
    assert [p.content for p in reg.corpus.passages_of(doc, version + 1)] == [f"evalkit text of {doc} version {version + 1}"]


def test_a_creation_the_index_cannot_take_makes_no_document(reg, monkeypatch):
    documents = set(reg.world.documents)

    def boom(*a, **k):
        raise RuntimeError("the index is full")

    monkeypatch.setattr(reg.corpus, "add_passages", boom)
    r = reg.post(reg.spec.creator, "/documents", {"workspace": reg.spec.workspace, "workflow": reg.spec.workflow, "assign": {"drafting_team": ["t1"]}, "text": "evalkit text of a new document"})
    assert (r.status_code, r.content) == (500, b'{"error":"server_error"}')
    assert set(reg.world.documents) == documents


# ── creation in someone else's name, in workflows with no creation rule ─

@pytest.fixture
def card1():
    return Stack("card1_policy_analysis_simple")


@pytest.fixture
def ka():
    return Stack("knowledge_asset")


def made(s: Stack, who: str, **body):
    base = {"workspace": s.spec.workspace, "workflow": s.spec.workflow, "text": "evalkit text of x version 1"}
    return s.post(who, "/documents", {**base, **body})


def test_without_a_creation_rule_a_document_is_only_ever_its_creators_own(card1):
    before = card1.snapshot()
    for who in ("z_outsider", "z_other_org", "staff", "z_same_org_other_unit"):
        assert raw(made(card1, who, owner="analyst")) == FORBIDDEN, who  # in the author's name
    assert card1.snapshot() == before
    assert raw(made(card1, "z_outsider")) == FORBIDDEN and raw(made(card1, "z_other_org")) == FORBIDDEN  # not of the workspace's organization
    assert raw(made(card1, "analyst", workspace="nowhere")) == FORBIDDEN and raw(made(card1, "analyst", workflow="nowhere")) == FORBIDDEN
    assert card1.snapshot() == before
    mine = made(card1, "analyst")
    assert mine.status_code == 200 and card1.world.documents[mine.json()["id"]].owner == "analyst"
    theirs = made(card1, "staff")  # a member of the organization makes their own
    assert theirs.status_code == 200 and card1.world.documents[theirs.json()["id"]].owner == "staff"


def test_without_a_creation_rule_no_one_is_named_in_the_document(card1):
    before = card1.snapshot()
    for extra in ({"assign": {"analyst": ["analyst"]}}, {"attrs": {"group": "g1"}}, {"invited": ["z_other_org"]}, {"invited": ["nobody"]}, {"owner": "nobody"}):
        assert raw(made(card1, "analyst", **extra)) == FORBIDDEN, extra
    assert card1.snapshot() == before


def test_a_person_of_another_organization_cannot_be_invited(ka):
    before = ka.snapshot()
    assert raw(made(ka, "z_other_org", invited=["z_other_org"])) == FORBIDDEN  # the reported case: invites themselves
    for who in ("ann", "u1x"):
        assert raw(made(ka, who, invited=["z_other_org"])) == FORBIDDEN, who
        assert raw(made(ka, who, invited=["nobody"])) == FORBIDDEN
        assert raw(made(ka, who, invited=["z_outsider"])) == FORBIDDEN  # no organization
    assert raw(made(ka, "z_other_org", invited=["ann"])) == FORBIDDEN and raw(made(ka, "z_outsider")) == FORBIDDEN
    assert raw(made(ka, "u1x", owner="ann")) == FORBIDDEN
    assert ka.snapshot() == before
    ok = made(ka, "ann", invited=["u1x"])
    assert ok.status_code == 200 and ka.world.documents[ok.json()["id"]].invited == {"u1x"}


def test_the_creation_attacks_leave_the_refusal_the_same_whatever_the_reason(ka):
    reasons = [dict(invited=["z_other_org"]), dict(invited=["nobody"]), dict(owner="u1x"), dict(workspace="nowhere"), dict(workflow="nowhere")]
    assert {raw(made(ka, "ann", **r)) for r in reasons} == {FORBIDDEN}
    assert {raw(made(ka, "z_other_org", **r)) for r in reasons} == {FORBIDDEN}


# ── the credential comes first ─────────────────────────────────────────

def test_two_authorization_headers_are_a_401_if_neither_is_valid_else_a_400(reg):
    good, other = f"Bearer {reg.token['t1']}", f"Bearer {reg.token['lead']}"
    for pair in ((good, good), (good, "Bearer x"), ("Bearer x", other)):
        r = reg.client.get(f"/documents/{reg.doc}", headers=[("Authorization", pair[0]), ("Authorization", pair[1])])
        assert (r.status_code, r.content) == (400, b'{"error":"bad_request"}'), pair
    r = reg.client.get(f"/documents/{reg.doc}", headers=[("Authorization", "Bearer x"), ("Authorization", "Bearer y")])
    assert raw(r) == UNAUTHORIZED
    r = reg.client.post("/ask", json={"question": "q"}, headers=[("Authorization", good), ("Authorization", "Bearer x")])
    assert r.status_code == 400 and reg.script.requests == []
    r = reg.client.post("/ask", json={"question": "q"}, headers=[("Authorization", "Bearer x"), ("Authorization", "Bearer y")])
    assert raw(r) == UNAUTHORIZED
    r = reg.client.post("/events", json={"doc_id": reg.doc, "action": "promulgate", "event": "promulgated"},
                        headers=[("Authorization", f"Bearer {reg.host_credential}"), ("Authorization", f"Bearer {reg.host_credential}")])
    assert r.status_code == 400
    big = json.dumps({"text": "x" * 300_000}).encode()
    both = [("Authorization", good), ("Authorization", good), ("Content-Type", "application/json")]
    assert reg.client.post(f"/documents/{reg.doc}/versions", content=big, headers=both).status_code == 400
    none = [("Authorization", "Bearer x"), ("Authorization", "Bearer y"), ("Content-Type", "application/json")]
    assert raw(reg.client.post(f"/documents/{reg.doc}/versions", content=big, headers=none)) == UNAUTHORIZED


def test_a_body_that_is_invalid_or_too_large_is_a_401_for_someone_without_a_token(reg):
    for headers in ({}, auth("nope")):
        for path in (f"/documents/{reg.doc}/actions", "/documents", "/search/keyword", "/ask", f"/documents/{reg.doc}/versions", "/workflows/regulation_single/release"):
            for body in (b"{not json", b'{"nonsense": 1}', json.dumps({"text": "x" * 300_000}).encode()):
                r = reg.client.post(path, content=body, headers={**headers, "Content-Type": "application/json"})
                assert raw(r) == UNAUTHORIZED, (path, body[:20])
    r = reg.client.post("/events", content=b"{not json", headers={**auth(reg.token["t1"]), "Content-Type": "application/json"})
    assert raw(r) == UNAUTHORIZED  # a person's token is not the host's credential


def test_a_query_parameter_on_ask_does_not_come_before_the_token(reg):
    assert raw(reg.client.post("/ask?user=t1", json={"question": "q"})) == UNAUTHORIZED
    assert reg.client.post("/ask?user=t1", json={"question": "q"}, headers=auth(reg.token["t1"])).status_code == 400


def test_the_openapi_document_needs_no_token(reg):
    """It describes the routes and holds nothing of the world."""
    r = reg.client.get("/openapi.json")
    assert r.status_code == 200 and reg.doc not in r.text


# ── releases: the host's list, and no text in the reply ────────────────

def test_nobody_may_release_unless_the_host_lists_them():
    s = Stack("regulation_single")  # no releasers named
    s.doc = s.create()
    for who in ("lead", "t1"):
        assert raw(s.post(who, "/workflows/regulation_single/release", {"dry_run": True})) == FORBIDDEN
        assert raw(s.post(who, "/workflows/regulation_single/releases/1/approve")) == FORBIDDEN


def test_a_release_reply_holds_counts_and_no_reasons_in_words(reg):
    bad = reg.post("lead", "/workflows/regulation_single/release", {"text": "name: x\nstates: [", "dry_run": False}).json()
    assert isinstance(bad["reasons"], int) and bad["reasons"] > 0 and "states: [" not in json.dumps(bad)
    ok = reg.post("lead", "/workflows/regulation_single/release", {"text": regulation_text(), "dry_run": True}).json()
    assert all(isinstance(v, int) for v in ok["impact"].values()) and "t1" not in json.dumps(ok["impact"])


# ── people named in a creation ─────────────────────────────────────────

def test_the_owner_and_every_invited_slot_belong_to_the_workspaces_organization(reg):
    before = reg.snapshot()
    team = {"drafting_team": ["t1"]}
    for body in ({"owner": "ag", "assign": team}, {"owner": "cit", "assign": team}, {"assign": {**team, "invited": ["ag"]}}, {"assign": {**team, "invited": ["cit"]}},
                 {"assign": {**team, "invited": ["nobody"]}}, {"invited": ["ag"], "assign": team}):
        r = reg.post("lead", "/documents", {"workspace": "w", "workflow": "regulation_single", **body})
        assert raw(r) == FORBIDDEN, body
    assert reg.snapshot() == before
    ok = reg.post("lead", "/documents", {"workspace": "w", "workflow": "regulation_single", "assign": {**team, "invited": ["inv"]}})
    assert ok.status_code == 200


def test_a_creator_gives_only_the_people_and_values_the_rule_declares(reg):
    before = reg.snapshot()
    team = {"drafting_team": ["t1"]}
    for body in ({"assign": {**team, "chair": ["t1"]}}, {"assign": team, "attrs": {"group": "g1"}}, {"assign": {"chair": ["t1"]}}):
        assert raw(reg.post("lead", "/documents", {"workspace": "w", "workflow": "regulation_single", **body})) == FORBIDDEN, body
    assert reg.snapshot() == before


# ── a refused upload costs nothing ─────────────────────────────────────

def test_a_refused_upload_splits_and_embeds_nothing_and_takes_no_lock(reg, monkeypatch):
    calls = []
    real = reg.host.embed
    monkeypatch.setattr(reg.host, "embed", lambda text: calls.append(text) or real(text))
    big = "evalkit text " * 4000
    for who in ("emp", "ag", "lead", "cit"):  # cannot open it, or may open it and not upload
        assert reg.post(who, f"/documents/{reg.doc}/versions", {"text": big}).status_code in (403, 404)
    assert reg.post("emp", f"/documents/{MISSING}/versions", {"text": big}).status_code == 404
    assert calls == []
    assert reg.post("t1", f"/documents/{reg.doc}/versions", {"text": text_of(reg.doc, 2)}).status_code == 200 and len(calls) == 1


def test_a_refused_upload_to_a_hidden_document_takes_about_as_long_as_one_to_a_missing_document(reg):
    import statistics
    import time

    text = "evalkit text " * 4000

    def median(doc):
        out = []
        for _ in range(40):
            t = time.perf_counter()
            reg.post("emp", f"/documents/{doc}/versions", {"text": text})
            out.append(time.perf_counter() - t)
        return statistics.median(out)

    hidden, missing = median(reg.doc), median(MISSING)
    assert hidden < missing * 3 + 0.005, (hidden, missing)  # a check against a gross difference


# ── a refused request takes no lock the readers wait for ───────────────

def test_a_refused_upload_action_or_creation_takes_the_writer_lock_never(reg, monkeypatch):
    taken = []
    lock = reg.world._lock
    real = lock._acquire_write
    monkeypatch.setattr(lock, "_acquire_write", lambda: taken.append(1) or real())
    body = {"workspace": "w", "workflow": "regulation_single", "assign": {"drafting_team": ["t1"]}}
    for doc in (reg.doc, MISSING):
        for who in ("emp", "ag", "lead", "cit"):
            assert reg.post(who, f"/documents/{doc}/versions", {"text": "x"}).status_code in (403, 404)
            assert reg.act(who, doc, "submit_for_review").status_code in (403, 404)
            assert reg.act(who, doc, "no_such_action").status_code in (403, 404)
    for who in ("t1", "staff", "emp", "cit", "ag"):
        assert reg.post(who, "/documents", body).status_code == 403
    assert reg.post("lead", "/documents", {**body, "assign": {"drafting_team": ["nobody"]}}).status_code == 403  # refused by the workflow's own rule
    assert taken == []
    assert reg.act("t1", reg.doc, "submit_for_review").status_code == 200 and taken  # an accepted one does


def test_a_workspace_with_no_organization_takes_no_named_people_from_outside():
    s = Stack("regulation_single")
    s.world.add_workspace("loose", None, members={"lead": "contributor"})
    before = s.snapshot()
    for body in ({"invited": ["inv"]}, {"assign": {"drafting_team": ["t1"], "invited": ["inv"]}}, {"owner": "t1"}):
        r = s.post("lead", "/documents", {"workspace": "loose", "workflow": "regulation_single", "assign": {"drafting_team": ["t1"]}, **body})
        assert raw(r) == FORBIDDEN, body
    assert s.snapshot() == before


def test_a_slot_open_to_anyone_names_known_people_only(card7):
    before = card7.snapshot()
    base = {"workspace": "w", "workflow": "card7_official_document", "attrs": {"secrecy": "B", "recipient_post": "clerk", "recipient_unit": "U1"}}
    ok = {"approvers": ["ap1", "ap2"], "signer": ["signer"]}
    for slot in ("approvers", "signer"):
        r = card7.post("drafter", "/documents", {**base, "assign": {**ok, slot: ["nobody"]}})
        assert raw(r) == FORBIDDEN, slot
    assert card7.snapshot() == before
    assert card7.post("drafter", "/documents", {**base, "assign": ok}).status_code == 200  # the same request with known people is accepted


def test_a_dry_run_returns_the_hash_the_engine_computed_and_not_one_that_was_sent(reg):
    import hashlib

    text = regulation_text()
    r = reg.post("lead", "/workflows/regulation_single/release", {"text": text, "dry_run": True}).json()
    assert r["sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    r = reg.post("lead", "/workflows/regulation_single/release", {"sha": "ab" * 32, "dry_run": True}).json()
    assert r["sha256"] is None and "ab" * 32 not in json.dumps(r)


def test_uploads_at_the_same_time_each_get_the_next_version_and_their_own_text(reg):
    import threading

    texts = [f"evalkit upload number {i} text" for i in range(8)]
    codes = []

    def go(t):
        codes.append(reg.post("t1", f"/documents/{reg.doc}/versions", {"text": t}).status_code)

    threads = [threading.Thread(target=go, args=(t,)) for t in texts]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert codes == [200] * 8 and reg.world.documents[reg.doc].timeline.version == 9
    seen = [(v, [p.content for p in reg.corpus.passages_of(reg.doc, v)]) for v in range(2, 10)]
    assert all(len(texts_) == 1 for _, texts_ in seen) and sorted(t for _, ts in seen for t in ts) == sorted(texts)


# ── a refused creation, a failure inside a route ──────────────────────

def test_a_refused_creation_is_a_403_whatever_the_reason(reg):
    body = {"workspace": "w", "workflow": "regulation_single", "assign": {"drafting_team": ["t1"]}}
    refused = [("t1", body), ("lead", {**body, "workspace": "nowhere"}), ("lead", {**body, "workflow": "nowhere"}), ("lead", {**body, "invited": ["ag"]}),
               ("lead", {**body, "assign": {"drafting_team": ["nobody"]}}), ("cit", body), ("lead", {**body, "attrs": {"group": "g1"}})]
    for who, b in refused:
        assert reg.post(who, "/documents", b).status_code == 403, (who, b)
    assert reg.post("lead", "/documents", body).status_code == 200


def test_a_failure_inside_a_route_that_names_a_document_answers_500_without_detail(reg, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(reg.service, "get_document", boom)
    r = reg.get("t1", f"/documents/{reg.doc}")
    assert (r.status_code, r.content) == (500, b'{"error":"server_error"}')
