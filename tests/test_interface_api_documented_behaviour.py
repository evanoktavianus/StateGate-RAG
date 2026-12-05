"""The HTTP layer against what the docstrings of src/docflow/interface_host.py and src/docflow/interface_api.py say."""

from __future__ import annotations

import array

import pytest

from api_kit import Stack, auth, embed, raw
from test_api_attacks import FORBIDDEN, approve, digest, pending, two  # noqa: F401  (the fixture with two people on the list of releasers)


def test_an_expired_release_is_the_same_forbidden_answer_over_http(two):  # noqa: F811
    """"Everything the engine refuses (no such release, the same person, no digest or another one, the release expired) is
    one 403 without a reason." The approval is not made."""
    n = pending(two)
    before = two.world.workflow_sha("regulation_single")
    two.world.pending_ttl = -1  # the time allowed has passed
    assert raw(approve(two, "t2", n, text_sha=digest())) == FORBIDDEN
    assert raw(approve(two, "t2", n, dry_run=True)) == FORBIDDEN
    assert two.world.workflow_sha("regulation_single") == before


def test_no_route_gives_the_log_of_a_run():
    """`Interface.run_log`: "The log of a run, for the host (not reachable through the HTTP layer)". A question is asked, then
    every route of the app is called with the run's id in every place a path takes a value: no reply holds the question or the model's
    answer, and no route answers 200 with the run's id in its path."""
    s = Stack("regulation_single")
    s.doc = s.create()
    marker = "QUESTION-MARKER-7f3a"
    r = s.post(s.spec.owner, "/ask", {"question": f"what does {marker} say?"})
    assert r.status_code == 200, r.text
    run_id = r.json()["run_id"]
    assert marker in str(s.interface.run_log(run_id))  # the host has the log
    headers = auth(s.token[s.spec.owner])
    seen = []
    for route in s.client.app.routes:
        path = getattr(route, "path", "")
        if "{" not in path:
            continue
        concrete = path.replace("{doc_id:path}", run_id)
        for name in ("doc_id", "version", "name", "release_id", "kind"):
            concrete = concrete.replace("{" + name + "}", run_id)
        for method in sorted(getattr(route, "methods", ()) or ()):
            reply = s.client.request(method, concrete, headers=headers, json={})
            seen.append((method, concrete, reply.status_code))
            assert marker not in reply.text and "The answer." not in reply.text, (method, concrete, reply.text)
            assert reply.status_code != 200, (method, concrete)
    for path in (f"/runs/{run_id}", f"/run_log/{run_id}", f"/ask/{run_id}", f"/log/{run_id}", f"/runs/{run_id}/log"):
        reply = s.client.get(path, headers=headers)
        assert reply.status_code in (404, 405) and marker not in reply.text, (path, reply.status_code)
    assert seen


def test_the_approval_digest_is_compared_with_white_space_and_case_ignored_over_http(two):  # noqa: F811
    """"The digest is compared with surrounding whitespace and letter case ignored." """
    n = pending(two)
    r = approve(two, "t2", n, text_sha="  " + digest().upper() + "\n")
    assert r.status_code == 200 and r.json()["status"] == "accepted", r.text
    assert two.world.workflow_sha("regulation_single") == digest()


def test_a_host_over_a_corpus_with_vectors_needs_an_embed_function():
    """"the corpus holds vectors: give the host an `embed` function so uploaded versions get theirs"."""
    from docflow.authentication_directory import AuthenticationDirectory
    from docflow.document_service.service import DocumentService
    from docflow.interface_host import Host
    from docflow.stores.search_index import Corpus
    from evalkit.worlds import build_cast, load_spec

    world = build_cast(load_spec("regulation_single"))
    service = DocumentService(world, Corpus([], array.array("f", [])))
    with pytest.raises(ValueError, match="embed"):
        Host(AuthenticationDirectory(world), service, embed=None)
    assert Host(AuthenticationDirectory(world), service, embed=embed) is not None
