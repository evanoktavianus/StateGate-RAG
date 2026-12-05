"""The `role` of an access rule (workflows/language_reference.txt, access): `none` withholds the document from the people the rule covers;
`editor`, `contributor` and `viewer` are labels that change no access decision (who may act is set by each action's `by`).

The knowledge asset workflow, as written (`role: viewer` on its level rules) and with every `role: viewer` written `role: editor`, gives the
same answers to every person on every read channel (list, get, get of each version, keyword, meaning and hybrid search, guidance) and the
same accepted and refused actions, along a walk through every state. Written `role: none`, the same rules withhold the document."""

import array

from docflow import Machine, Refused
from docflow.document_service.service import DocumentService
from docflow.access_control.enforcement import NotFound
from docflow.stores.search_index import DIMS, Corpus
from docflow.stores.world import World
from evalkit.run import clone_world
from conftest import WORKFLOWS

KA = (WORKFLOWS / "knowledge_asset.yml").read_text(encoding="utf-8")
EDITOR = KA.replace("role: viewer", "role: editor")
NONE = KA.replace("role: viewer", "role: none")
assert EDITOR != KA and NONE != KA and KA.count("role: viewer") >= 4
PEOPLE = ["ann", "bob", "u1b", "u1x", "m2", "km1", "c1", "c2", "c3", "c4", "ext"]
COMMITTEE = ["c1", "c2", "c3"]
INPUTS = {"form_committee": {"committee": COMMITTEE}, "set_level": {"level": "unit", "readers": []}}
STEPS = [("ann", "submit"), ("km1", "form_committee"), ("c1", "set_level"), ("c1", "approve"), ("c2", "approve"), ("ann", "start_update"),
         ("ann", "upload"), ("ann", "submit")]
QUERY = [1.0] + [0.0] * (DIMS - 1)


def world_of(text):
    w = World({"knowledge_asset": Machine.from_text(text)})
    w.add_org("O1"), w.add_org("O2")
    for u, unit in (("ann", "U1"), ("bob", "U1")):
        w.add_user(u, "O1", unit=unit)
    w.add_user("u1b", "O1", unit="U1"), w.add_user("u1x", "O1", unit="U1"), w.add_user("m2", "O1", unit="U2")
    w.add_user("km1", "O1", groups=("Knowledge management",), unit="U1")
    for i in range(1, 5):
        w.add_user(f"c{i}", "O1", groups=("Committee",), unit="U2")
    w.add_user("ext", "O2")
    w.add_workspace("ws", "O1", {"ann": "contributor", "bob": "contributor", "u1b": "viewer"}, {"Knowledge management": "editor", "Committee": "viewer"})
    w.add_document("d", "ws", "ann", "knowledge_asset")
    corpus = Corpus([], array.array("f"))
    corpus.add("d", 1, ["asset zebra one"], [[1.0, 0.1] + [0.0] * (DIMS - 2)])
    return w, corpus


def answers(w, corpus):
    """Every answer a person gets about the document now, and whether each action of its state is accepted for them."""
    gw = DocumentService(w, corpus)
    out = {"state": w.state_of("d")}
    tl = w.documents["d"].timeline
    for p in PEOPLE:
        got = {"open": w.readable_version("d", p), "find": w.readable_version("d", p, for_search=True), "guidance": w.guidance("d", p),
               "list": [(x.id, x.version, x.guidance) for x in gw.list_documents(p)],
               "search": [(h.doc, h.version, h.guidance) for h in gw.search(p, "zebra")],
               "similar": [(h.doc, h.version) for h in gw.similar(p, QUERY)],
               "hybrid": [(h.doc, h.version) for h in gw.hybrid(p, "zebra", QUERY)]}
        for v in range(1, tl.version + 1):
            try:
                got[f"get{v}"] = gw.get_document(p, "d", v)["version"]
            except NotFound:
                got[f"get{v}"] = None
        for action in tl.machine.states[tl.state]:
            try:
                clone_world(w).act("d", p, action, input=dict(INPUTS.get(action, {})))
                got[action] = None
            except Refused as r:
                got[action] = r.reason
        out[p] = got
    return out


def walk(text):
    w, corpus = world_of(text)
    seen = [answers(w, corpus)]
    for who, action in STEPS:
        w.act("d", who, action, input=dict(INPUTS.get(action, {})))
        if action == "upload":
            corpus.add("d", w.documents["d"].timeline.version, ["asset zebra again"], [[1.0, 0.2] + [0.0] * (DIMS - 2)])
        seen.append(answers(w, corpus))
    return seen


def test_viewer_and_editor_on_an_access_rule_give_the_same_answers_everywhere():
    viewer, editor = walk(KA), walk(EDITOR)
    assert [s["state"] for s in viewer] == ["working", "awaiting_committee", "quality_assurance", "quality_assurance", "quality_assurance",
                                             "disseminated", "working", "working", "awaiting_committee"]
    assert viewer == editor
    assert any(s["u1x"]["open"] is not None for s in viewer)  # the level rules (`when: { level: unit }`, `who: unit`) were reached


def test_none_on_the_same_rules_withholds_the_document():
    viewer, none = walk(KA), walk(NONE)
    reached = [(i, p) for i, s in enumerate(viewer) for p in PEOPLE if p != "ann" and s[p]["open"] is not None and none[i][p]["open"] is None]
    assert reached  # someone the level rule opened it to under `viewer` is withheld under `none`
    for i, p in reached:
        assert none[i][p]["find"] is None and none[i][p]["list"] == [] and none[i][p]["search"] == [] and none[i][p][f"get{1}"] is None
