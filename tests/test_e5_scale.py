"""E5 at every size (evalkit.e5_scale): the oracle check of the access-controlled arm, the check that engine and oracle give each asker the same
visible set, the visible share of generated documents, the growth hook (its stub and its checks of what a loader gives) and row-by-row parity.
Each check is shown to pass on a good case and to stop on a planted fault."""

import array
import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from docflow.stores.search_index import DIMS, Corpus

from evalkit import e5_scale as S
from evalkit import retrieval_utility as U
from evalkit.scaling.growth import Sibling


def vec(i):
    v = [0.0] * DIMS
    v[i] = 1.0
    return v


def base_corpus():
    c = Corpus([], array.array("f"))
    c.add("d1", 1, ["alpha beta evidence", "gamma"], [vec(0), vec(1)])
    c.add("d1", 2, ["alpha beta changed", "gamma"], [vec(2), vec(3)])
    c.add("d2", 1, ["delta alpha"], [vec(4)])
    c.add("d3", 1, ["epsilon", "alpha zeta"], [vec(5), vec(6)])
    return c


VIEW = {"d1": 1, "d2": 1}


def make_world(view=None):
    docs = {d: SimpleNamespace(timeline=SimpleNamespace(version=v)) for d, v in (("d1", 2), ("d2", 1), ("d3", 1))}
    return SimpleNamespace(visible=lambda user, for_search=False: dict(view or VIEW), documents=docs)


@pytest.fixture()
def fake(monkeypatch):
    """One world "w" with one asker "u" who may read d1 v1 and d2 v1; the corpus also holds d1 v2 and d3."""
    c = base_corpus()
    world = make_world()
    q = {"id": "q1", "kind": "content", "workflow": "w", "doc": "d1", "text": "alpha beta", "answer": "evidence", "paraphrases": ["alpha"]}
    G = {"questions": [q], "vec": {("q1", "question"): vec(0), ("q1", "paraphrase.0"): vec(0)}, "syn": ({"w": world}, c, {}),
         "reg": (SimpleNamespace(documents={}, visible=lambda u, for_search=False: {}), Corpus([], array.array("f")), {})}
    monkeypatch.setattr(U, "G", G)
    monkeypatch.setattr(U, "askers", lambda q_: [("same unit", "u", U.G["syn"][0]["w"], U.G["syn"][1])])
    monkeypatch.setenv("DOCFLOW_STORE", "memory")
    U._NEWEST.clear()
    U._ALL.clear()
    yield G
    U._NEWEST.clear()
    U._ALL.clear()


# --- the oracle check of the results ---------------------------------------------------------------------------------------------


def test_every_result_of_the_access_controlled_arm_inside_the_oracle_set_passes_and_is_counted(fake):
    c = S.Checker({("w", "u"): dict(VIEW)})
    rows = U.one(0, c)
    assert rows and c.outside == []
    # 2 forms x (word list + meaning list + fused list); each list holds the passages of d1 v1 and d2 v1 that it found
    assert c.checked > 0
    out = S.verdict(c.checked, c.outside, {"askers": 1})
    assert out["results_checked"] == c.checked and out["results_outside"] == 0


def test_the_check_does_not_change_the_rows(fake):
    assert U.one(0) == U.one(0, S.Checker({("w", "u"): dict(VIEW)}))


def test_planted_a_result_outside_the_oracle_set_stops_with_the_count_checked(fake):
    c = S.Checker({("w", "u"): {"d1": 1}})          # the oracle does not let u find d2
    U.one(0, c)
    assert c.outside and {x["doc"] for x in c.outside} == {"d2"}
    with pytest.raises(S.Stop) as e:
        S.verdict(c.checked, c.outside, {"askers": 1})
    assert e.value.report["results_checked"] == c.checked and e.value.report["results_outside"] == len(c.outside)


def test_planted_a_wrong_version_is_outside(fake):
    c = S.Checker({("w", "u"): {"d1": 2, "d2": 1}})  # the oracle serves d1 v2, the engine scoped d1 v1
    U.one(0, c)
    assert {(x["doc"], x["version"], x["oracle_version"]) for x in c.outside} == {("d1", 1, 2)}


def test_planted_an_engine_that_searches_everything_is_caught(fake, monkeypatch):
    monkeypatch.setattr(U, "NO_FILTER", True)
    c = S.Checker({("w", "u"): dict(VIEW)})
    U.one(0, c)
    assert {(x["doc"], x["version"]) for x in c.outside} >= {("d1", 2), ("d3", 1)}


def test_a_check_that_saw_nothing_stops():
    with pytest.raises(S.Stop):
        S.verdict(0, [], {})


class FakeOracle:
    def __init__(self, sets):
        self.sets = sets

    def visible(self, world, person):
        return dict(self.sets[(world, person)])


def test_engine_and_oracle_sets_equal_pass_and_are_computed_once_per_asker(fake):
    calls = []

    class Counting(FakeOracle):
        def visible(self, world, person):
            calls.append((world, person))
            return super().visible(world, person)

    sets, report = S.oracle_sets(fake, [("w", "u")], Counting({("w", "u"): VIEW}))
    assert sets == {("w", "u"): VIEW} and report == {"askers": 1, "askers_engine_equals_oracle": 1} and calls == [("w", "u")]


def test_planted_engine_and_oracle_sets_differ_stops(fake):
    with pytest.raises(S.Stop) as e:
        S.oracle_sets(fake, [("w", "u")], FakeOracle({("w", "u"): {"d1": 1}}))
    r = e.value.report
    assert r["askers_differing"] == 1 and r["differences"][0]["engine_only"] == [("d2", 1)]


def test_distinct_askers_skips_status_questions_and_repeats(fake):
    fake["questions"] = [fake["questions"][0], {**fake["questions"][0], "id": "q2"}, {"id": "s", "kind": "status", "workflow": "w"}]
    assert S.distinct_askers(fake, [0, 1, 2], U.askers) == [("w", "u")]


# --- growth ------------------------------------------------------------------------------------------------------------------------


def grown_corpus(extra=(("d1+1", 1), ("d1+1", 2), ("d2+1", 1), ("d3+1", 1))):
    c = base_corpus()
    for i, (d, v) in enumerate(extra):
        c.add(d, v, [f"generated text {d} {v} alpha"], [vec(10 + i)])
    return c


SIBS = [Sibling("d1+1", "d1", 1, "g-1", 2), Sibling("d2+1", "d2", 1, "g-2", 1), Sibling("d3+1", "d3", 1, "g-3", 1)]


def grown(c=None, sibs=SIBS, k=2):
    return S.Grown(k, c or grown_corpus(), Corpus([], array.array("f")), {"w": list(sibs)}, "digest")


def test_x0_changes_nothing(fake, monkeypatch):
    monkeypatch.setattr(S, "LOADER", lambda k, G: pytest.fail("x0 must not load anything"))
    before = fake["syn"][1]
    S.grow(fake, 0)
    assert fake["syn"][1] is before and "growth" not in fake


def test_a_grown_world_adds_the_siblings_of_readable_templates_to_the_view_and_the_scope(fake, monkeypatch):
    rows0 = U.one(0)
    monkeypatch.setattr(S, "LOADER", lambda k, G: grown())
    S.grow(fake, 2)
    assert fake["growth"].readable("w", VIEW) == {"d1": 1, "d2": 1, "d1+1": 1, "d2+1": 1}   # d3+1: its template is hidden
    rows = U.one(0)
    assert {r["scope_passages"] for r in rows} == {3 + 2} and {r["scope_passages"] for r in rows0} == {3}
    c = S.Checker({("w", "u"): S.view(fake, "w", dict(VIEW))})
    U.one(0, c)
    assert c.outside == [] and c.checked > 0


def test_planted_a_loader_of_the_wrong_size_or_an_altered_original_or_a_missing_version_is_refused(fake, monkeypatch):
    monkeypatch.setattr(S, "LOADER", lambda k, G: grown(k=3))
    with pytest.raises(ValueError, match="size"):
        S.grow(copy.copy(fake), 2)
    altered = grown_corpus()
    altered.passages[0] = replace(altered.passages[0], content="altered")
    monkeypatch.setattr(S, "LOADER", lambda k, G: grown(altered))
    with pytest.raises(ValueError, match="unchanged"):
        S.grow(copy.copy(fake), 2)
    monkeypatch.setattr(S, "LOADER", lambda k, G: grown(grown_corpus(extra=(("d1+1", 1), ("d2+1", 1), ("d3+1", 1)))))   # d1+1 v2 missing
    with pytest.raises(ValueError, match="versions"):
        S.grow(copy.copy(fake), 2)
    monkeypatch.setattr(S, "LOADER", lambda k, G: grown(sibs=[Sibling("d9+1", "d9", 1, "g", 1)]))
    with pytest.raises(ValueError, match="template"):
        S.grow(copy.copy(fake), 2)


def test_visible_shares_equal_for_siblings_that_follow_their_templates(fake, monkeypatch):
    monkeypatch.setattr(S, "LOADER", lambda k, G: grown())
    S.grow(fake, 2)
    out = S.visible_shares(fake, [("w", "u")])
    a = out["askers"][0]
    assert (a["original"], a["original_visible"], a["generated"], a["generated_visible"]) == (3, 2, 3, 2) and out["max_gap_points"] == 0


def test_visible_share_is_null_at_x0(fake):
    assert S.visible_shares(fake, [("w", "u")])["max_gap_points"] is None


def test_planted_siblings_readable_regardless_of_template_stop_on_the_share_gap(fake, monkeypatch):
    class Leaky(S.Grown):
        def readable(self, world, vis):
            return {**vis, **{s.id: 1 for s in self.siblings[world]}}

    monkeypatch.setattr(S, "LOADER", lambda k, G: Leaky(2, grown_corpus(), Corpus([], array.array("f")), {"w": list(SIBS)}, "digest"))
    S.grow(fake, 2)
    with pytest.raises(S.Stop) as e:
        S.visible_shares(fake, [("w", "u")])
    assert e.value.report["n_askers_over"] == 1 and e.value.report["askers_over"][0]["gap_points"] == pytest.approx(100 / 3)


# --- parity --------------------------------------------------------------------------------------------------------------------------


def res(rows):
    return {"condition": "access_control", "questions": 2, "status_not_scored": 0, "rows": rows}


ROWS = [{"id": q, "asker": "same unit", "form": "original", "role": "question", "mode": m, "doc_recall@10": True, "doc_precision@5": 0.2} for q in ("a", "b") for m in ("keyword", "hybrid")]


def test_parity_of_equal_rows_and_new_fields_not_compared():
    new = res([{**r, "scope_passages": 9} for r in ROWS])
    out = S.parity(res(ROWS), new)
    assert out["equal"] and out["rows_equal"] == 4 and out["new_fields_not_compared"] == ["scope_passages"]


def test_planted_parity_faults_are_each_found():
    changed = copy.deepcopy(ROWS)
    changed[1]["doc_precision@5"] = 0.4
    out = S.parity(res(ROWS), res(changed))
    assert not out["equal"] and out["rows_differing"] == 1 and out["fields_differing"] == {"doc_precision@5": 1}
    out = S.parity(res(ROWS), res(ROWS[:3]))
    assert not out["equal"] and out["rows_only_stored"] == 1 and out["questions_only_stored"] == ["b"]
    out = S.parity(res(ROWS), res(ROWS + [{**ROWS[0], "id": "c"}]))
    assert not out["equal"] and out["rows_only_new"] == 1
    dropped = [{k: v for k, v in r.items() if k != "doc_recall@10"} for r in ROWS]
    assert S.parity(res(ROWS), res(dropped))["fields_differing"] == {"doc_recall@10": 4}
    assert not S.parity(res(ROWS), {**res(ROWS), "questions": 3})["equal"]
    with pytest.raises(ValueError):
        S.parity(res(ROWS + [ROWS[0]]), res(ROWS))


def test_the_cli_refuses_the_oracle_check_on_a_reference(monkeypatch):
    for flag in ("NO_FILTER", "LATEST_ONLY", "ORACLE_CHECK", "GROWTH"):   # main sets these module flags: put back after the test
        monkeypatch.setattr(U, flag, getattr(U, flag))
    with pytest.raises(SystemExit):
        U.main(["--no-filter", "--oracle-check"])


# --- the scope from the oracle -------------------------------------------------------------------------------------------------------


def run_rows(monkeypatch, from_oracle, sets):
    monkeypatch.setattr(U, "SCOPE_FROM_ORACLE", from_oracle)
    U.G["oracle_sets"] = sets
    try:
        return {"condition": "access_control", "questions": 1, "status_not_scored": 0, "rows": U.one(0)}
    finally:
        U.G.pop("oracle_sets")


def test_the_scope_from_an_oracle_equal_to_the_engine_gives_the_same_rows(fake, monkeypatch):
    sets = {("w", "u"): dict(VIEW)}
    out = S.parity(run_rows(monkeypatch, False, sets), run_rows(monkeypatch, True, sets))
    assert out["equal"] and out["rows_equal"] == len(run_rows(monkeypatch, False, sets)["rows"])


def test_planted_an_engine_whose_visible_set_differs_from_the_oracle_shows_in_the_comparison(fake, monkeypatch):
    sets = {("w", "u"): {"d1": 1}}        # the oracle lets u find d1 v1 only; the engine also shows d2 v1
    engine, oracle = run_rows(monkeypatch, False, sets), run_rows(monkeypatch, True, sets)
    out = S.parity(engine, oracle)
    assert not out["equal"] and out["rows_differing"] == len(engine["rows"]) and out["fields_differing"]["visible_passages"] == len(engine["rows"])
    assert {r["scope_passages"] for r in oracle["rows"]} == {2} and {r["scope_passages"] for r in engine["rows"]} == {3}
    sets2, report = S.oracle_sets(fake, [("w", "u")], FakeOracle(sets), stop=False)   # the run goes on and the report names the asker
    assert sets2 == sets and report["askers_differing"] == 1 and report["differences"][0]["engine_only"] == [("d2", 1)]


def test_the_cli_refuses_the_oracle_scope_on_a_reference(monkeypatch):
    for flag in ("NO_FILTER", "LATEST_ONLY", "ORACLE_CHECK", "GROWTH", "SCOPE_FROM_ORACLE"):
        monkeypatch.setattr(U, flag, getattr(U, flag))
    with pytest.raises(SystemExit):
        U.main(["--latest-only", "--scope-from-oracle"])
