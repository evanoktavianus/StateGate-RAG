"""`author` covers the document's owner (workflows/language_reference.txt, who terms): the person the host names as owner when the document is
created. Under card 7, a document created by x for y belongs to y: `author` covers y and not x, in the engine and in the oracle."""

import yaml

from docflow import Machine, Refused
from docflow.stores.world import World
from evalkit.oracle.doc import Cast, Doc
from evalkit.oracle.policy import Loader, from_dict
from conftest import WORKFLOWS

CARD7 = (WORKFLOWS / "card7_official_document.yml").read_text(encoding="utf-8")
PEOPLE = {"x": {"org": "O", "unit": "U1"}, "y": {"org": "O", "unit": "U1"}, "ap": {"org": "O", "unit": "U1"}, "sg": {"org": "O", "unit": "U1"}}
ASSIGN = {"approvers": ["ap"], "signer": ["sg"]}
ATTRS = {"secrecy": "R", "recipient_post": "head", "recipient_unit": "U2"}


def test_a_document_created_by_x_for_y_has_y_as_its_author():
    w = World({"card7": Machine.from_text(CARD7)})
    w.add_org("O")
    for pid, p in PEOPLE.items():
        w.add_user(pid, org=p["org"], unit=p["unit"])
    w.add_workspace("W", "O")
    w.add_document("d", "W", "y", "card7", creator="x", assign=ASSIGN, attrs=ATTRS)
    od = Doc.create(from_dict(yaml.load(CARD7, Loader=Loader)), Cast.from_people(PEOPLE), {"org": "O", "members": {}, "group_roles": {}}, "O", "d", "y", "x",
                    ASSIGN, ATTRS)
    assert isinstance(od, Doc)
    assert w.documents["d"].owner == "y" and w.documents["d"].actors[0] == "x"  # x is recorded as who created it
    # draft: `author` and the approvers read the latest version
    assert (w.readable_version("d", "y"), od.access("y")) == (1, 1)
    assert (w.readable_version("d", "x"), od.access("x")) == (None, None)
    # submit is `by: author`
    assert od.decide("x", "submit").reason == "not_permitted"
    try:
        w.act("d", "x", "submit")
        raise AssertionError("x submitted")
    except Refused as r:
        assert r.reason == "not_permitted"
    assert od.apply("y", "submit").allowed
    w.act("d", "y", "submit")
    assert w.state_of("d") == od.state == "under_approval"
