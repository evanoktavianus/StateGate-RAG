"""The HTTP routes, used as intended: every channel with a token, the answers the in-process calls give, and a version's text reaching
the search index. The refusals are in test_api_attacks.py."""

from __future__ import annotations

import json

import pytest

from api_kit import VECTOR, Stack, auth, raw


@pytest.fixture
def reg():
    s = Stack("regulation_single", releasers={"lead"})
    s.doc = s.create()
    return s


def test_create_returns_the_id_the_version_and_the_state(reg):
    r = reg.post("lead", "/documents", {"workspace": "w", "workflow": "regulation_single", "owner": "t1", "assign": {"drafting_team": ["t1", "t2"], "invited": ["inv"]}})
    assert r.status_code == 200 and set(r.json()) == {"id", "version", "state"} and (r.json()["version"], r.json()["state"]) == (1, "working_draft")
    assert reg.world.documents[r.json()["id"]].owner == "t1"  # the owner is who it is made for; the creator is the token's person


def test_every_read_channel_answers_the_team_and_only_the_team(reg):
    for who, sees in (("t1", True), ("t2", True), ("lead", True), ("emp", False), ("inv", False)):
        listed = [d["id"] for d in reg.get(who, "/documents").json()["documents"]]
        assert (listed == [reg.doc]) is sees
        assert (reg.get(who, f"/documents/{reg.doc}").status_code == 200) is sees
        assert (reg.get(who, f"/documents/{reg.doc}/versions/1").status_code == 200) is sees
        for kind, body in (("keyword", {"query": "evalkit"}), ("semantic", {"vector": VECTOR}), ("hybrid", {"query": "evalkit", "vector": VECTOR})):
            hits = reg.post(who, f"/search/{kind}", body).json()["hits"]
            assert ([h["id"] for h in hits] == [reg.doc]) is sees, (who, kind)


def test_the_http_answers_equal_the_in_process_ones(reg):
    doc = reg.get("t1", f"/documents/{reg.doc}").json()
    inside = reg.service.get_document("t1", reg.doc)
    assert doc == {"id": inside["id"], "version": inside["version"], "state": inside["state"], "guidance": inside["guidance"],
                   "passages": [{"seq": p.seq, "pages": list(p.pages), "text": p.content} for p in inside["passages"]],
                   "digest": reg.world.digest(inside["id"], inside["version"])}  # the host adds the digest a signature of this version carries
    listed = reg.get("t1", "/documents").json()["documents"]
    assert [(d["id"], d["version"], d["state"], d["workflow"], d["guidance"]) for d in listed] == [(r.id, r.version, r.state, r.workflow, r.guidance) for r in reg.service.list_documents("t1")]
    hits = reg.post("t1", "/search/keyword", {"query": "evalkit", "limit": 3}).json()["hits"]
    assert [(h["id"], h["version"], h["score"]) for h in hits] == [(h.doc, h.version, h.score) for h in reg.service.search("t1", "evalkit", 3)]


def test_a_workspace_filter_and_a_limit(reg):
    assert [d["id"] for d in reg.get("t1", "/documents?workspace=w").json()["documents"]] == [reg.doc]
    assert reg.get("t1", "/documents?workspace=elsewhere").json() == {"documents": []}
    reg.post("t1", f"/documents/{reg.doc}/versions", {"text": "evalkit " * 400})
    assert len(reg.post("t1", "/search/keyword", {"query": "evalkit", "limit": 1}).json()["hits"]) == 1


def test_an_upload_makes_the_next_version_with_its_text_in_the_index(reg):
    r = reg.post("t1", f"/documents/{reg.doc}/versions", {"text": "the second draft says zebra"})
    assert r.status_code == 200 and r.json() == {"version": 2}
    assert reg.world.documents[reg.doc].timeline.version == 2
    opened = reg.get("t1", f"/documents/{reg.doc}").json()
    assert opened["version"] == 2 and "zebra" in opened["passages"][0]["text"]
    assert [h["version"] for h in reg.post("t1", "/search/keyword", {"query": "zebra"}).json()["hits"]] == [2]
    assert reg.post("t2", f"/documents/{reg.doc}/versions", {"text": "third"}).json() == {"version": 3}


def test_a_refused_upload_leaves_nothing_in_the_index(reg):
    passages = len(reg.corpus.passages)
    assert reg.post("lead", f"/documents/{reg.doc}/versions", {"text": "not allowed"}).status_code == 403
    assert reg.post("emp", f"/documents/{reg.doc}/versions", {"text": "not allowed"}).status_code == 404
    assert len(reg.corpus.passages) == passages


def test_an_action_moves_the_document_and_the_new_state_decides_who_reads(reg):
    assert reg.act("t1", reg.doc, "submit_for_review").json() == {"accepted": True}
    assert reg.get("inv", f"/documents/{reg.doc}").status_code == 200  # invited people read it in review
    assert reg.get("emp", f"/documents/{reg.doc}").status_code == 404
    assert reg.act("lead", reg.doc, "request_revision").status_code == 200
    assert reg.get("inv", f"/documents/{reg.doc}").status_code == 404  # and no longer once it goes back to the draft


def test_the_host_fires_an_event_and_everyone_then_reads(reg):
    reg.act("t1", reg.doc, "submit_for_review")
    r = reg.client.post("/events", json={"doc_id": reg.doc, "action": "promulgate", "event": "promulgated"}, headers=auth(reg.host_credential))
    assert r.json() == {"accepted": True}
    assert reg.get("cit", f"/documents/{reg.doc}").status_code == 200 and reg.get("cit", "/documents").json()["documents"][0]["state"] == "in_force"


def test_a_release_dry_run_reports_and_changes_nothing(reg):
    text = reg.world.versions["regulation_single"][reg.world.workflow_sha("regulation_single")] if reg.world.workflow_sha("regulation_single") else None
    from pathlib import Path

    text = text or (Path(__file__).parent.parent / "workflows" / "regulation_single.yml").read_text(encoding="utf-8")
    before = reg.snapshot()
    r = reg.post("lead", "/workflows/regulation_single/release", {"text": text, "dry_run": True})
    assert r.status_code == 200 and "released_by" not in r.json() and r.json()["dry_run"] is True
    assert set(r.json()["impact"]) >= {"gains", "losses", "version_changes", "guidance_changes"}
    assert reg.snapshot() == before


def test_the_agent_path_is_unchanged(reg):
    r = reg.post("t1", "/ask", {"question": "What is in force?"})
    assert r.status_code == 200 and r.json()["answer"] == "The answer."


# ── the text returned is the text of the version returned ───────────────

from evalkit.run import text_of  # noqa: E402


def passages(r) -> list[str]:
    return [p["text"] for p in r.json()["passages"]]


@pytest.fixture
def updating():
    """An approved asset open to its organization, its author has started an update and uploaded a draft: version 1 is the release, 2 the draft."""
    s = Stack("knowledge_asset")
    s.doc = s.create("ann")
    assert s.act("ann", s.doc, "submit").status_code == 200
    assert s.act("km", s.doc, "form_committee", {"committee": ["c1", "c2", "c3"]}).status_code == 200
    s.act("c1", s.doc, "set_level", {"level": "organization"})
    for c in ("c1", "c2"):  # a majority of the committee
        s.act(c, s.doc, "approve")
    assert s.act("ann", s.doc, "start_update").status_code == 200
    assert s.post("ann", f"/documents/{s.doc}/versions", {"text": text_of(s.doc, 2)}).json() == {"version": 2}
    return s


READERS = ("u1x", "z_unit_no_role", "z_same_org_other_unit", "c1", "m2")


@pytest.mark.parametrize("reader", READERS)
def test_a_reader_opens_the_release_and_its_text_not_the_draft(updating, reader):
    s = updating
    got = s.get(reader, f"/documents/{s.doc}")
    assert got.status_code == 200 and got.json()["version"] == 1 and passages(got) == [text_of(s.doc, 1)]


@pytest.mark.parametrize("reader", READERS)
def test_a_reader_asking_for_the_release_by_number_gets_its_text_and_not_the_draft_by_number(updating, reader):
    s = updating
    assert passages(s.get(reader, f"/documents/{s.doc}/versions/1")) == [text_of(s.doc, 1)]
    assert s.get(reader, f"/documents/{s.doc}/versions/2").status_code == 404


@pytest.mark.parametrize("kind", ["keyword", "semantic", "hybrid"])
@pytest.mark.parametrize("reader", READERS)
def test_a_search_finds_the_release_text_for_a_reader(updating, reader, kind):
    s = updating
    body = {"keyword": {"query": "evalkit"}, "semantic": {"vector": VECTOR}, "hybrid": {"query": "evalkit", "vector": VECTOR}}[kind]
    hits = s.post(reader, f"/search/{kind}", body).json()["hits"]
    assert [(h["version"], h["passage"]["text"]) for h in hits] == [(1, text_of(s.doc, 1))]


@pytest.mark.parametrize("who", ["ann", "km"])
def test_the_author_and_the_units_knowledge_managers_read_the_draft_with_the_draft_text(updating, who):
    s = updating
    got = s.get(who, f"/documents/{s.doc}")
    assert got.json()["version"] == 2 and passages(got) == [text_of(s.doc, 2)]
    assert passages(s.get(who, f"/documents/{s.doc}/versions/2")) == [text_of(s.doc, 2)]


@pytest.mark.parametrize("who", ["z_other_org", "z_outsider"])
def test_outsiders_find_neither_version_of_an_asset_open_to_the_organization(updating, who):
    s = updating
    assert s.get(who, f"/documents/{s.doc}").status_code == 404 and s.get(who, f"/documents/{s.doc}/versions/1").status_code == 404


def test_every_passage_every_channel_is_the_text_of_its_version(reg):
    for n in (2, 3):
        assert reg.post("t1", f"/documents/{reg.doc}/versions", {"text": text_of(reg.doc, n)}).json() == {"version": n}
    assert passages(reg.get("t1", f"/documents/{reg.doc}")) == [text_of(reg.doc, 3)]
    assert passages(reg.get("t1", f"/documents/{reg.doc}/versions/3")) == [text_of(reg.doc, 3)]
    for kind, body in (("keyword", {"query": "evalkit"}), ("semantic", {"vector": VECTOR}), ("hybrid", {"query": "evalkit", "vector": VECTOR})):
        hits = reg.post("t1", f"/search/{kind}", body).json()["hits"]
        assert [(h["id"], h["version"], h["passage"]["text"]) for h in hits] == [(reg.doc, 3, text_of(reg.doc, 3))], kind
