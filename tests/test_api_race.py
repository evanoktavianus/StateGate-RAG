"""Refused requests while the host changes the world: no error, and a request for a hidden document fails as one for a missing document does."""

from __future__ import annotations

import collections
import threading
import time

import pytest

from api_kit import VECTOR, Stack, raw
from docflow.interface_host import Refusal
from evalkit.worlds import text_of

MISSING = "no-such-document"


def changing_people(world, stop, prefix):
    i = 0
    while not stop.is_set():
        world.add_user(f"{prefix}{i}", org="O1", unit="LEG")
        i += 1
        time.sleep(0.001)


def test_no_host_call_fails_while_people_are_added_and_hidden_and_missing_fail_alike():
    s = Stack("regulation_single")
    doc = s.create()
    host = s.host
    calls = {
        "act hidden": lambda: host.act("emp", doc, "submit_for_review", None), "act missing": lambda: host.act("emp", MISSING, "submit_for_review", None),
        "upload hidden": lambda: host.upload("emp", doc, "x"), "upload missing": lambda: host.upload("emp", MISSING, "x"),
        "open hidden": lambda: host.open("emp", doc), "open missing": lambda: host.open("emp", MISSING),
        "create refused": lambda: host.create("lead", "w", "regulation_single", None, [], {"drafting_team": ["nobody"]}, None, None),
        "create": lambda: host.create("lead", "w", "regulation_single", None, [], {"drafting_team": ["t1"]}, None, None),
        "search": lambda: host.search("emp", "keyword", "evalkit", None, 5),
    }
    stop, errors, counts = threading.Event(), collections.Counter(), collections.Counter()

    def hammer():
        while not stop.is_set():
            for name, call in calls.items():
                counts[name] += 1
                try:
                    call()
                except Refusal:
                    pass
                except Exception:  # noqa: BLE001
                    errors[name] += 1

    threads = [threading.Thread(target=changing_people, args=(s.world, stop, "zz"))] + [threading.Thread(target=hammer) for _ in range(2)]
    [t.start() for t in threads]
    time.sleep(3)
    stop.set()
    [t.join() for t in threads]
    assert sum(counts.values()) > 100 and dict(errors) == {}


def test_over_http_a_hidden_and_a_missing_document_get_the_same_statuses_while_people_are_added():
    s = Stack("regulation_single")
    doc = s.create()
    stop = threading.Event()
    people = threading.Thread(target=changing_people, args=(s.world, stop, "yy"))
    people.start()
    seen = {"hidden": collections.Counter(), "missing": collections.Counter()}
    for _ in range(150):
        for kind, d in (("hidden", doc), ("missing", MISSING)):
            seen[kind][raw(s.act("emp", d, "submit_for_review"))] += 1
            seen[kind][raw(s.post("emp", f"/documents/{d}/versions", {"text": "x"}))] += 1
            seen[kind][raw(s.get("emp", f"/documents/{d}"))] += 1
    stop.set()
    people.join()
    assert set(seen["hidden"]) == set(seen["missing"]) == {(404, "application/json", b'{"error":"not_found"}')}


def test_searches_during_uploads_return_each_passage_with_the_text_of_its_version():
    s = Stack("regulation_single")
    doc = s.create()
    stop, bad, hits, uploads = threading.Event(), [], [0], [0]
    texts = {(doc, 1): text_of(doc, 1)}  # the exact text of every version of the document, the created one included

    def uploader():
        i = 0
        while not stop.is_set():
            i += 1
            text = f"evalkit text of {doc} version {i + 1} about searching"
            texts[(doc, i + 1)] = text  # known before the upload is sent, so a hit on the new version always has its text to compare with
            r = s.post(s.spec.owner, f"/documents/{doc}/versions", {"text": text})
            if r.status_code != 200 or r.json()["version"] != i + 1:
                bad.append(("upload", r.status_code, r.text))
            uploads[0] += 1

    def searcher(kind):
        while not stop.is_set():
            r = s.post("lead", f"/search/{kind}", {**({"query": "evalkit searching"} if kind != "semantic" else {}), **({"vector": VECTOR} if kind != "keyword" else {}), "limit": 5})
            if r.status_code != 200:
                bad.append((kind, r.status_code))
                continue
            for h in r.json()["hits"]:
                hits[0] += 1
                if h["passage"]["text"] != texts.get((h["id"], h["version"])):  # a hit carries exactly the text of the version it names
                    bad.append((kind, h["id"], h["version"], h["passage"]["text"]))

    threads = [threading.Thread(target=uploader)] + [threading.Thread(target=searcher, args=(k,)) for k in ("keyword", "semantic", "hybrid")]
    [t.start() for t in threads]
    time.sleep(3)
    stop.set()
    [t.join() for t in threads]
    assert uploads[0] > 5 and hits[0] > 5 and bad == []


@pytest.mark.parametrize("slow_index", [0.0, 0.02])
def test_the_newest_version_always_opens_with_its_passages_while_versions_are_uploaded(slow_index):
    s = Stack("regulation_single")
    doc = s.create()
    add = s.host._stage

    def slow_add(*args):  # the time the index takes to take a version's passages, made long enough to be hit
        time.sleep(slow_index)
        return add(*args)

    s.host._stage = slow_add
    stop, bad, opened, uploads = threading.Event(), [], [0], [0]

    def uploader():
        i = 0
        while not stop.is_set():
            i += 1
            r = s.post(s.spec.owner, f"/documents/{doc}/versions", {"text": f"evalkit text of {doc} version {i + 1} about searching"})
            if r.status_code != 200:
                bad.append(("upload", r.status_code))
            uploads[0] += 1

    def reader():
        while not stop.is_set():
            r = s.get("lead", f"/documents/{doc}")
            opened[0] += 1
            if r.status_code != 200 or not r.json()["passages"] or not all(p["text"] for p in r.json()["passages"]):
                bad.append(("open", r.status_code, r.json().get("version")))

    def searcher():
        while not stop.is_set():
            r = s.post("lead", "/search/keyword", {"query": "evalkit searching", "limit": 5})
            for h in r.json()["hits"] if r.status_code == 200 else []:
                v = s.get("lead", f"/documents/{h['id']}/versions/{h['version']}")  # the version the hit names, exactly
                if v.status_code == 200 and not v.json()["passages"]:
                    bad.append(("hit opens without passages", h["version"]))
                elif v.status_code == 404 and s.get("lead", f"/documents/{h['id']}").json()["version"] <= h["version"]:  # not openable by number only once a newer version is the one served
                    bad.append(("hit's own version does not open", h["version"]))

    threads = [threading.Thread(target=uploader), threading.Thread(target=reader), threading.Thread(target=reader), threading.Thread(target=searcher)]
    [t.start() for t in threads]
    time.sleep(3)
    stop.set()
    [t.join() for t in threads]
    assert uploads[0] > 5 and opened[0] > 20 and bad == []
