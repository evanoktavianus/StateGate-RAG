"""The PostgreSQL namespace of an index is named after the content of its corpus: a corpus with changed passage text and the same counts is another namespace, never the old store. In-memory fakes only: no database."""

from types import SimpleNamespace

from evalkit import pgstore


def corpus(texts, vectors=None):
    passages = [SimpleNamespace(doc="d", version=1, seq=i, pages=(1, 1), breadcrumb="b", content=t) for i, t in enumerate(texts)]
    return SimpleNamespace(passages=passages, _embeddings=vectors)


def namespace(c, key="w|main"):
    world = SimpleNamespace(orgs={"O1"}, users={"u": 1, "v": 2}, workspaces={}, documents={"d": 1}, workflows={"policy": object()})
    return pgstore.LazyIndex(world, c, key)._ns


def test_a_corpus_with_a_changed_passage_and_the_same_counts_is_another_namespace():
    a, same, changed = corpus(["alpha", "beta"]), corpus(["alpha", "beta"]), corpus(["alpha", "BETA"])
    assert namespace(a) == namespace(same) and namespace(a) != namespace(changed)
    assert pgstore.content_digest(a) == pgstore.content_digest(same) != pgstore.content_digest(changed)


def test_changed_vectors_are_another_namespace_too():
    import array
    assert namespace(corpus(["x"], array.array("f", [1.0, 2.0]))) != namespace(corpus(["x"], array.array("f", [1.0, 2.5])))
    assert namespace(corpus(["x"], array.array("f", [1.0]))) != namespace(corpus(["x"]))


# ── the world ──

import dataclasses

import pytest


@dataclasses.dataclass
class Doc:
    id: str
    workspace: str
    versions: tuple


def world(docs=None, users=None, workspaces=None):
    docs = docs if docs is not None else {"d": Doc("d", "W1", (1, 2))}
    return SimpleNamespace(orgs={"O1"}, users={**(users or {"u": ("O1", "unit-a")}), "v": ("O1", "unit-a")}, workspaces=workspaces or {"W1": ("O1", {"u": "contributor"})}, documents=docs, workflows={"policy": object()})


@pytest.fixture(autouse=True)
def no_first_releases(monkeypatch):
    """The index makes the first release of each workflow of a real world when it is built; these worlds are stand-ins that hold what the namespace is made of."""
    import docflow.stores.world_store as WS
    monkeypatch.setattr(WS, "release_all_first_versions", lambda *a, **k: None)


def ns(w, c=None):
    return pgstore.LazyIndex(w, c or corpus(["alpha"]), "w|main")._ns


def test_a_changed_world_with_the_same_counts_is_another_namespace():
    base = ns(world())
    assert ns(world()) == base                                                               # the same world, built again: the same namespace
    assert ns(world(docs={"d": Doc("d", "W1", (1, 3))})) != base                             # another version
    assert ns(world(docs={"d": Doc("d", "W2", (1, 2))})) != base                             # another placement
    assert ns(world(users={"u": ("O1", "unit-b")})) != base                                  # another unit
    assert ns(world(workspaces={"W1": ("O1", {"u": "reader"})})) != base                     # another role


def test_the_namespace_is_a_sha256_prefix_and_fits_a_schema_name():
    name = ns(world())
    from docflow.stores.postgres_repository import NAMESPACE

    assert name.startswith("evp") and len(name) == 20 and all(ch in "0123456789abcdef" for ch in name[3:]) and len(name + "_u_" + "x" * 25) < 63
    assert NAMESPACE.match(name), "a repository refuses any namespace that this does not match"


def test_every_namespace_pgstore_makes_is_one_a_repository_accepts():
    import re
    from docflow.stores.postgres_repository import NAMESPACE
    from evalkit import pgstore as P

    assert NAMESPACE.match(P.PREFIX + "0" * (P.NAMESPACE_LENGTH - len(P.PREFIX))) and len(P.PREFIX) < P.NAMESPACE_LENGTH
    for key in ("w|main", "card7_official_document|planted", "regulation_single", "x" * 500):
        name = ns(world()) if key == "w|main" else P.PREFIX + __import__("hashlib").sha256(key.encode()).hexdigest()[:P.NAMESPACE_LENGTH - len(P.PREFIX)]
        assert NAMESPACE.match(name) and re.fullmatch(r"evp[0-9a-f]{17}", name), name
