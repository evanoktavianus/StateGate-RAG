"""A refusal for a document the person may not open does not keep alive what the lookup built: the members of the workspace are freed inside the call, as for a document that does not exist."""

import gc

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from docflow.interface_host import NotFoundHere  # noqa: E402
from docflow.support.model import Person  # noqa: E402
from evalkit import refusal_timing as rt  # noqa: E402
from evalkit.run import GHOST  # noqa: E402


def live_people() -> int:
    gc.collect()
    return sum(1 for o in gc.get_objects() if type(o) is Person)


@pytest.fixture(scope="module")
def world():
    spec, h, labels = rt.state_world("regulation_single", 120)
    assert len(h.world.users) > 100  # the check for a list of the people in a frame needs a world with more people than it
    assert rt.timed_person(h, list(h.world.documents)) == WHO
    return h


WHO = "z_other_org"
CALLS = {
    "open": lambda host, d: host.open(WHO, d),
    "open_version": lambda host, d: host.open(WHO, d, "1"),
    "upload": lambda host, d: host.upload(WHO, d, "text"),
    "act": lambda host, d: host.act(WHO, d, "submit_for_review", None),
}


@pytest.mark.parametrize("route", sorted(CALLS))
@pytest.mark.parametrize("doc", ["h4", "h500", GHOST])
def test_after_a_refusal_the_members_it_built_are_not_alive_and_the_refusal_has_no_context(world, route, doc):
    host = world.host
    base = live_people()
    with pytest.raises(NotFoundHere) as refused:
        CALLS[route](host, doc)
    assert live_people() == base  # the exception is still alive here, and so is its traceback: nothing of the lookup is held by it
    exc = refused.value
    assert exc.__context__ is None and exc.__cause__ is None
    frames = []
    tb = exc.__traceback__
    while tb is not None:
        frames.append(tb.tb_frame)
        tb = tb.tb_next
    assert not any(len(v) > 100 for f in frames for v in f.f_locals.values() if isinstance(v, (list, tuple)))  # no frame of the refusal holds a list of the people


@pytest.mark.parametrize("route", ["open", "open_version", "upload", "act"])
def test_the_refusal_reply_is_the_same_bytes_for_a_hidden_document_and_one_that_does_not_exist(world, route):
    call = rt.identifier_routes(world, WHO, ["submit_for_review"], "amend")[route if route != "act" else "act_submit_for_review"][1]
    a, b = call("h4"), call(GHOST)
    assert (a.status_code, a.content, sorted(a.headers.items())) == (b.status_code, b.content, sorted(b.headers.items()))
    assert a.status_code == 404 and a.content == b'{"error":"not_found"}'


@pytest.fixture(scope="module")
def multistate():
    spec, h, entries, states = rt.build_multistate_world(120)
    assert len(h.world.users) > 100
    return h


MULTI_CALLS = {
    "act_approve": lambda host, d: host.act(rt.MULTI_WHO, d, "approve", None),
    "act_submit": lambda host, d: host.act(rt.MULTI_WHO, d, "submit", None),
    "open": lambda host, d: host.open(rt.MULTI_WHO, d),
    "upload": lambda host, d: host.upload(rt.MULTI_WHO, d, "text"),
}


@pytest.mark.parametrize("route", sorted(MULTI_CALLS))
@pytest.mark.parametrize("doc", ["under-approval", "first-draft", GHOST])
def test_the_same_holds_in_the_world_with_a_document_under_approval(multistate, route, doc):
    host = multistate.host
    base = live_people()
    with pytest.raises(NotFoundHere) as refused:
        MULTI_CALLS[route](host, doc)
    assert live_people() == base
    assert refused.value.__context__ is None and refused.value.__cause__ is None
