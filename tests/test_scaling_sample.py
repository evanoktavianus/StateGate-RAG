"""The question sample of the scaling studies (eval/evalkit/scaling/common.py): questions drawn with every asker, stratified by
kind in proportion to the world, one seed for every world, all questions of a world with no more than the target, the draw
recorded and checked against the committed file, and the same draw required in every part of a split run."""
import json

import pytest

from evalkit.scaling import common as C


def world(n_content=40, n_version=20, askers=(1, 2, 3)):
    qs = [(f"c{i:03d}", "content", askers[i % len(askers)]) for i in range(n_content)]
    qs += [(f"v{i:03d}", "version", askers[i % len(askers)]) for i in range(n_version)]
    return qs


def pairs_of(qs):
    return [({"id": q, "kind": k}, f"u{j}") for q, k, n in qs for j in range(n)]


def test_a_world_with_no_more_than_the_target_keeps_every_question():
    qs = [("a", "content", 30), ("b", "version", 30)]
    assert C.draw_questions("w", qs) == ["a", "b"]


def test_each_kind_gets_its_share_and_every_asker_of_a_drawn_question():
    qs = world()  # 80 content pairs and 40 version pairs: shares 40 and 20 of 60
    ids = C.draw_questions("w", qs)
    n = {q: k for q, k, _ in qs}
    per = {q: c for q, _, c in qs}
    content = sum(per[q] for q in ids if n[q] == "content")
    version = sum(per[q] for q in ids if n[q] == "version")
    assert 40 <= content < 40 + 3 and 20 <= version < 20 + 3  # each share reached, passed by less than one question
    pairs = C.sampled_pairs(pairs_of(qs), ids)
    assert len(pairs) == content + version
    assert {q["id"]: sum(1 for p, _ in pairs if p["id"] == q["id"]) for q, _ in pairs} == {q: per[q] for q in ids}


def test_the_draw_is_seeded_the_same_for_every_world_and_differs_by_world():
    qs = world()
    assert C.draw_questions("w", qs) == C.draw_questions("w", qs)
    assert C.draw_questions("w", qs) != C.draw_questions("other", qs)  # the seed is one; each world and kind its own stream from it
    assert C.draw_questions("w", qs, seed=1) != C.draw_questions("w", qs)


def test_a_kind_that_is_not_a_stratum_is_refused():
    with pytest.raises(ValueError, match="not a stratum"):
        C.draw_questions("w", [("s", "status", 100)])


def test_the_sample_record_and_the_committed_draw(tmp_path):
    pairs = pairs_of(world())
    s = C.sample_of("w", pairs)
    assert s["seed"] == C.SAMPLE_SEED and s["pairs_in_world"] == len(pairs) and s["pairs"] == sum(s["pairs_by_kind"].values())
    f = tmp_path / "question_sample.json"
    f.write_text(json.dumps({"worlds": {"w": s}}))
    C.check_sample("w", s, f)
    with pytest.raises(SystemExit, match="not the committed one"):
        C.check_sample("w", {**s, "questions": s["questions"][:-1]}, f)
    with pytest.raises(SystemExit, match="no committed question sample"):
        C.check_sample("other", s, f)
