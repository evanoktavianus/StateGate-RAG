"""The substitution control in E5 at every size (evalkit.e5_scale.Substitution, `retrieval_utility --substitution`, `e5_by_size`): arm Y keeps every passage
the asker reads, replaces the original documents the asker may not read by their sibling 1 through the shared module, stops on a planted fault of the
module's check, and the by-size output carries both arms."""

import array
import json

import numpy as np
import pytest

from docflow.stores.search_index import DIMS, Corpus

from evalkit import e5_by_size as B
from evalkit import e5_scale as S
from evalkit import retrieval_utility as U
from evalkit.scaling import growth
from evalkit.scaling import substitution as SB
from evalkit.scaling.growth import Sibling

from test_e5_scale import VIEW, base_corpus, fake, vec  # noqa: F401  (the fixture and the small world of the E5 tests)
from test_e5_by_size import size_set  # noqa: F401


class Pool:
    """A pool of three generated documents: g-1 (2 versions), g-2 and g-3 (1 version), one passage per version."""

    def rows_of(self, pool_doc, version):
        return [{"g-1": 10, "g-2": 20, "g-3": 30}[pool_doc] + version]

    def vectors(self, rows):
        return np.asarray([vec(r) for r in rows], dtype=np.float32).reshape(len(rows), DIMS)

    def texts(self, rows):
        return [("", f"generated passage {r} alpha") for r in rows]


TEMPLATES = {"w": {"d1": ("t", "i", 2, "U0", ("k",)), "d2": ("t", "i", 1, "U0", ("k",)), "d3": ("t", "i", 1, "U1", ("k",))}}
FIRST = [Sibling("d1+1", "d1", 1, "g-1", 2), Sibling("d2+1", "d2", 1, "g-2", 1), Sibling("d3+1", "d3", 1, "g-3", 1)]


@pytest.fixture()
def control(fake, monkeypatch):
    """The small E5 world of test_e5_scale at x1 (no generated document), with the pool and the templates the control needs."""
    monkeypatch.setattr(growth, "siblings_all", lambda templates, pool, k: {"w": list(FIRST)})
    fake["growth"] = S.Grown(1, fake["syn"][1], fake["reg"][1], {}, "digest", pool=Pool(), templates=TEMPLATES)
    monkeypatch.setattr(U, "SUBSTITUTION", None)
    yield fake
    monkeypatch.setattr(U, "SUBSTITUTION", None)


def read_passages(corpus, scope, readable):
    """What the asker reads in a scope: (document, version, text, vector) of every passage of the scope that the asker's view allows."""
    return sorted((p.doc, p.version, p.content, corpus.vector_of(p).__repr__()) for _, p in
                  ((0, corpus.passages[i]) for i in corpus.candidates(dict(scope.items()))) if readable.get(p.doc) == p.version)


def test_the_substituted_run_keeps_every_readable_passage_identical(control, monkeypatch):
    sub = S.Substitution(control)
    assert sub.prepare([("w", "u")])["readable_passages_checked"] == 3   # d1 v1 (2 passages) and d2 v1 (1)
    corpus = control["syn"][1]
    for arm in ("NO_FILTER", "LATEST_ONLY"):
        monkeypatch.setattr(U, arm, True)
        x_rows = U.one(0)
        monkeypatch.setattr(U, "SUBSTITUTION", sub)
        y_rows = U.one(0)
        monkeypatch.setattr(U, "SUBSTITUTION", None)
        monkeypatch.setattr(U, arm, False)
        U._NEWEST.clear()
        assert len(x_rows) == len(y_rows) and {r["visible_passages"] for r in x_rows} == {r["visible_passages"] for r in y_rows} == {3}
        # d3 (hidden) was replaced by its sibling: the same number of documents, different passages
        assert {r["scope_passages"] for r in x_rows} != {r["scope_passages"] for r in y_rows} or arm == "LATEST_ONLY"
    # the scope of arm Y holds exactly the passages the asker reads, with the same texts and vectors, as arm X's
    for scope in (U._everything(corpus), U.newest_versions(corpus)):
        assert read_passages(corpus, sub.scope(corpus, "w", "u", scope), VIEW) == read_passages(corpus, scope, VIEW)
    y = sub.scope(corpus, "w", "u", U._everything(corpus))
    ids = {d for d, _ in y.items()}
    assert "d3" not in ids and "d3+1" in ids and {"d1", "d2"} <= ids and not any(i in ids for i in ("d1+1", "d2+1"))
    assert sub.per_asker[("w", "u")]["replaced"] == ["d3"]


def test_the_added_sibling_passages_stay_out_of_the_scope_of_what_is_not_replaced(control):
    sub = S.Substitution(control)
    sub.prepare([("w", "u")])
    corpus = control["syn"][1]
    assert sub.added == {"d1+1", "d2+1", "d3+1"}               # x1: the three siblings were added to the corpus for the control
    y = {d for d, _ in sub.scope(corpus, "w", "u", U._everything(corpus)).items()}
    assert y == {"d1", "d2", "d3+1"}                          # the other two siblings are not in anyone's scope
    assert sub.scope(corpus, "w", "u", control["growth"].readable("w", VIEW)) is not None


def test_the_access_controlled_arm_is_the_same_in_both_arms(control, monkeypatch):
    sub = S.Substitution(control)
    sub.prepare([("w", "u")])
    x_rows = U.one(0)
    monkeypatch.setattr(U, "SUBSTITUTION", sub)
    assert U.one(0) == x_rows


def test_planted_a_replacement_of_the_wrong_version_count_stops(control):
    bad = {"w": {**TEMPLATES["w"], "d3": ("t", "i", 2, "U1", ("k",))}}      # d3 has 2 versions, its sibling has 1
    control["growth"].templates = bad
    with pytest.raises(S.Stop, match="version count") as e:
        S.Substitution(control).prepare([("w", "u")])
    assert e.value.report["person"] == "u"


def test_planted_a_replaced_readable_document_stops(control, monkeypatch):
    real = SB.substituted
    monkeypatch.setattr(SB, "substituted", lambda rows, vectors, readable, first, pool: real(rows, vectors, {}, first, pool))   # planted: d1 and d2, which the asker reads, are replaced too
    with pytest.raises(S.Stop, match="replace a readable document"):
        S.Substitution(control).prepare([("w", "u")])


def test_planted_a_changed_readable_vector_stops(control, monkeypatch):
    real = SB.substituted

    def altered(rows, vectors, readable, first, pool):
        ry, vy, used = real(rows, vectors, readable, first, pool)
        vy = vy.copy()
        vy[0] += 1.0                                         # the first passage of d1 v1 reads differently in Y
        return ry, vy, used

    monkeypatch.setattr(SB, "substituted", altered)
    with pytest.raises(S.Stop, match="does not read the same passages"):
        S.Substitution(control).prepare([("w", "u")])


def test_the_control_needs_the_pool_and_the_grown_repository(fake):
    with pytest.raises(S.Stop, match="Grown.pool"):
        S.Substitution(fake)


def test_substitution_needs_a_grown_size(monkeypatch):
    for name in ("SUBSTITUTION", "GROWTH", "NO_FILTER", "LATEST_ONLY", "ORACLE_CHECK", "SCOPE_FROM_ORACLE"):  # main() sets these module flags: restored afterwards
        monkeypatch.setattr(U, name, getattr(U, name))
    with pytest.raises(SystemExit, match="grown size"):
        U.main(["--substitution", "--json", "x.json"])


# --- the by-size output carries both arms --------------------------------------------------------------------------------------------


def sub_set(k, ac, newest, every, digest):
    s = size_set(k, ac, newest, every, digest)
    for d in s.values():
        d["substitution"] = {"askers": 3, "replaced_documents": 5, "readable_passages_checked": 9}
    return s


def test_the_by_size_output_holds_arm_x_and_arm_y_side_by_side():
    sizes = {1: size_set(1, lambda i: True, lambda i: i % 2 == 0, lambda i: i % 4 == 0, "x")}
    subs = {1: sub_set(1, lambda i: True, lambda i: i % 4 == 0, lambda i: i % 4 == 0, "x")}
    table, _, runs = B.by_size(sizes, reps=200, subs=subs)
    r = {(t["group"], t["mode"]): t for t in table}[("all", "hybrid")]
    assert r["newest version: value"] == 0.5 and r["newest version: substitution value"] == 0.25
    assert r["newest version: substitution minus original"] == -0.25
    lo, hi = r["newest version: substitution minus original: ci95"]
    assert lo <= -0.25 <= hi
    assert r["access control: substitution minus original"] == 0.0 and r["every version: substitution minus original"] == 0.0
    assert runs[0]["substitution"]["newest version"]["replaced_documents"] == 5


def test_without_arm_y_the_table_has_no_substitution_columns():
    table, _, runs = B.by_size({1: size_set(1, lambda i: True, lambda i: True, lambda i: True, "x")}, reps=50)
    assert not any("substitution" in k for t in table for k in t) and "substitution" not in runs[0]


def test_planted_arm_y_of_another_allocation_or_without_its_record_is_refused():
    sizes = {1: size_set(1, lambda i: True, lambda i: True, lambda i: True, "x")}
    with pytest.raises(ValueError, match="another allocation"):
        B.by_size(sizes, reps=10, subs={1: sub_set(1, lambda i: True, lambda i: True, lambda i: True, "y")})
    plain = size_set(1, lambda i: True, lambda i: True, lambda i: True, "x")
    with pytest.raises(ValueError, match="substitution control's record"):
        B.by_size(sizes, reps=10, subs={1: plain})
    wrong = sub_set(2, lambda i: True, lambda i: True, lambda i: True, "x")
    with pytest.raises(ValueError, match="size"):
        B.by_size(sizes, reps=10, subs={1: wrong})


def test_the_cli_writes_both_arms(tmp_path):
    for name, s in (("x1", size_set(1, lambda i: True, lambda i: True, lambda i: True, "x")), ("x1y", sub_set(1, lambda i: True, lambda i: True, lambda i: i % 2 == 0, "x"))):
        pass
    x, y = size_set(1, lambda i: True, lambda i: True, lambda i: True, "x"), sub_set(1, lambda i: True, lambda i: True, lambda i: i % 2 == 0, "x")
    d = tmp_path / "x1"
    d.mkdir()
    for c, f in B.FILES.items():
        (d / f).write_text(json.dumps(x[c]))
    for c, f in B.FILES_SUB.items():
        (d / f).write_text(json.dumps(y[c]))
    assert B.main(["--size", "1", str(d), "--out", str(tmp_path / "out"), "--reps", "50"]) == 0
    t = json.loads((tmp_path / "out" / "by_size.json").read_text())["table"]
    assert any("every version: substitution value" in r for r in t)
    assert "substitution value" in (tmp_path / "out" / "by_size.md").read_text()
    (d / B.FILES_SUB["every version"]).unlink()
    with pytest.raises(SystemExit, match="all three arms"):
        B.main(["--size", "1", str(d), "--out", str(tmp_path / "out2")])
