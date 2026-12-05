"""A person's search asks only the units that hold a document they may find, on both stores.

`PartitionedIndex` goes to a unit's index through `repository.index(unit)`; the calls are recorded here for the keyword, the meaning and
the hybrid search and for the passages of one document. What each person sees, and so which units are asked, is written out by hand.

Every unit Ui holds di (read by its author, its unit and whoever it was opened to) and hi (read by its author only). The last unit also
holds s, which the people it was opened to may open but never find in a search.
"""

import pytest

from docflow import Machine
from docflow.access_control.enforcement import NotFound
from docflow.document_service.retrieve import PartitionedIndex
from docflow.document_service.service import DocumentService
from docflow.stores.world import World
from docflow.stores.world_store import WriteThrough, load_world, release_all_first_versions
from test_access_control import QUERY
from test_repository import h  # noqa: F401  (the repository fixture, on both implementations)
from test_workflow_release import provider


def workflow(name, rule):
    return Machine.from_text(f"name: {name}\ninitial: open\ndefault_access: deny\n\nstates:\n  open:\n    access:\n      - {rule}\n    on: {{}}\n")


WORKFLOWS = {"shared": workflow("Shared", "{ who: [author, unit, invited], serve: latest }"),
             "closed": workflow("Closed", "{ who: author, serve: latest }"),
             "opened_only": workflow("Opened only", "{ who: [author, invited], serve: latest, find: nothing }")}

# person -> (the documents a search finds for them, those they may only open), for the units U1..Un
SEEN = {3: {"one": ("d1", ""), "two": ("d1 d2", ""), "opener": ("d1", "s"), "nobody": ("", ""), "every": ("d1 d2 d3", "s"),
            "writer1": ("d1 h1", ""), "writer2": ("d2 h2", ""), "writer3": ("d3 h3", "s")},
        5: {"one": ("d1", ""), "two": ("d1 d2", ""), "opener": ("d1", "s"), "nobody": ("", ""), "every": ("d1 d2 d3 d4 d5", "s"),
            "writer1": ("d1 h1", ""), "writer2": ("d2 h2", ""), "writer3": ("d3 h3", ""), "writer4": ("d4 h4", ""), "writer5": ("d5 h5", "s")}}


def unit_of(doc, n):
    return f"U{n}" if doc == "s" else "U" + doc[1:]


@pytest.fixture(params=[3, 5], ids=["three units", "five units"])
def ministry(request, h, monkeypatch):  # noqa: F811
    """(number of units, the service on a world loaded from the repository, the list of units asked so far)."""
    n = request.param
    world = World(dict(WORKFLOWS), WriteThrough(h.repo, provider))
    world.set_release_rights(release_by="anyone", approve_by="anyone")
    world.add_org("O1")
    for i in range(1, n + 1):
        world.add_user(f"writer{i}", "O1", unit=f"U{i}")
    for who, unit in (("one", "U1"), ("two", None), ("opener", None), ("nobody", None), ("every", None)):
        world.add_user(who, "O1", unit=unit)
    world.add_workspace("W1", "O1", members={u: "viewer" for u in world.users})
    release_all_first_versions(world, by="writer1", approved_by="writer2")
    for i in range(1, n + 1):
        guests = ["every", *(["two"] if i in (1, 2) else []), *(["opener"] if i == 1 else [])]
        world.add_document(f"d{i}", "W1", f"writer{i}", "shared", invited=guests)
        world.add_document(f"h{i}", "W1", f"writer{i}", "closed", invited=guests)
    world.add_document("s", "W1", f"writer{n}", "opened_only", invited=["opener", "every"])
    service = DocumentService(load_world(h.repo), PartitionedIndex(h.repo))
    asked, index = [], h.repo.index

    def recorded(unit):
        asked.append(unit)
        return index(unit)

    monkeypatch.setattr(h.repo, "index", recorded)
    return n, service, asked


SEARCHES = {"keyword": lambda service, who: service.search(who, "text", 50),
            "semantic": lambda service, who: service.similar(who, QUERY, 50),
            "hybrid": lambda service, who: service.hybrid(who, "text", QUERY, 50)}


@pytest.mark.parametrize("channel", SEARCHES)
def test_a_search_asks_only_the_units_that_hold_a_document_the_person_may_find(ministry, channel):
    n, service, asked = ministry
    assert set(service.world.users) == set(SEEN[n])
    for who, (found, _) in SEEN[n].items():
        found = found.split()
        units = {unit_of(d, n) for d in found}
        asked.clear()
        hits = SEARCHES[channel](service, who)
        assert set(asked) == units, (who, asked)
        assert sorted((x.doc, x.version) for x in hits) == sorted((d, 1) for d in found), who  # and every one of them, with all its documents
    few = {w: n - len({unit_of(d, n) for d in found.split()}) for w, (found, _) in SEEN[n].items()}
    assert few["one"] >= 2 and few["two"] == n - 2 and few["every"] == 0  # the table: at least two units not asked, two of the units asked, all asked


def test_the_passages_of_a_document_are_asked_of_its_unit_only_and_of_none_when_it_may_not_be_opened(ministry):
    n, service, asked = ministry
    refused = 0
    for who, (found, opened) in SEEN[n].items():
        may = {*found.split(), *opened.split()}
        asked.clear()
        assert {x.id for x in service.list_documents(who)} == may and asked == []
        for doc in service.world.documents:
            asked.clear()
            if doc in may:
                assert [p.content for p in service.get_document(who, doc)["passages"]] == [f"{doc} v1 text"]
                assert asked == [unit_of(doc, n)], (who, doc)
            else:
                with pytest.raises(NotFound):
                    service.get_document(who, doc)
                assert asked == [], (who, doc)
                refused += 1
    assert refused


@pytest.mark.parametrize("channel", ["keyword", "semantic", "passages"])
def test_the_index_asked_directly_with_a_visible_list_goes_to_the_units_of_that_list(ministry, channel):
    """The same on `PartitionedIndex` itself, with the visible list given: two units of three, or of five, whatever the order of the list."""
    n, service, asked = ministry
    index = service.corpus
    for docs in (["d1", "d2"], ["d2", "d1"], ["d3", "h3"], ["h2", "d3"], ["d1"]):
        asked.clear()
        visible = {d: 1 for d in docs}
        if channel == "passages":
            got = [index.passages_of(d, 1)[0] for d in docs]
        elif channel == "keyword":
            got = [p for _, p in index.search("text", visible, 50)]
        else:
            got = [p for _, p in index.similar(QUERY, visible, 50)]
        assert set(asked) == {unit_of(d, n) for d in docs}, docs
        assert sorted(p.doc for p in got) == sorted(docs), docs
    asked.clear()
    assert index.search("text", {}, 50) == [] and index.similar(QUERY, {}, 50) == [] and asked == []
