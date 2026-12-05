"""The island rule of the filtered-search study: r(10) = (generated share of the exact top 10 / generated share of the readable passages) / (real non-gold share of the
exact top 10 / real non-gold share of the readable passages); stop below 0.1, and when the generated top-10 share at the largest size is not above the smallest's."""
import pytest

from evalkit.scaling import strong_filter as S

# a world: the gold document g, real documents r1 r2, generated documents r1+1 r2+1 (2 passages each)
ROWS = [(d, 1) for d in ("g", "r1", "r2", "r1+1", "r2+1") for _ in range(2)]
READ = {"g": 1, "r1": 1, "r2": 1, "r1+1": 1, "r2+1": 1}


def item(doc):
    return [0.1, 0, doc, 1]


def sums(top, n=10):
    return S.island_sums([[item(d) for d in top]] * n, [READ] * n, ROWS, ["g"] * n)


def test_the_parts_of_r10_are_the_shares_of_the_top_10_and_of_the_readable_passages():
    m = S.island_summary(sums(["g", "r1", "r1+1", "r2+1"]))
    # readable: 10 passages, 4 generated, 4 real non-gold; top 10: 2 of 4 generated, 1 of 4 real non-gold
    assert (m["gen_scope"], m["nongold_scope"], m["gen_top10"], m["nongold_top10"]) == (0.4, 0.4, 0.5, 0.25)
    assert m["r10"] == pytest.approx((0.5 / 0.4) / (0.25 / 0.4))


def test_a_normal_mix_passes_and_an_l8_like_ratio_does_not_stop():
    S.check_island(S.island_summary(sums(["g", "r1", "r2", "r1+1"])), "x")      # generated 1/4 against 0.4, real non-gold 2/4 against 0.4: r = 0.5
    # about 0.4: generated 0.185 against 0.44, real non-gold 0.485 against 0.5-ish
    S.check_island({"r10": 0.4, "gen_top10": 0.185, "gen_scope": 0.44}, "x")


def test_planted_an_island_the_generated_passages_never_in_the_top_10_stops():
    m = S.island_summary(sums(["g", "r1", "r2"]))
    assert m["r10"] == 0.0
    with pytest.raises(SystemExit, match="island"):
        S.check_island(m, "size x4")


def test_the_pilot_case_of_about_0_045_stops():
    with pytest.raises(SystemExit, match="island"):
        S.check_island({"r10": 0.045, "gen_top10": 0.02, "gen_scope": 0.45}, "x")


def test_x1_has_nothing_generated_to_see_and_reports_n_a():
    rows = [(d, 1) for d in ("g", "r1")]
    m = S.island_summary(S.island_sums([[item("r1")]], [{"g": 1, "r1": 1}], rows, ["g"]))
    assert m["r10"] is None and m["gen_scope"] == 0.0
    S.check_island(m, "size x1")


def test_flat_or_shrinking_growth_across_sizes_stops_and_growth_passes():
    size = lambda k, g: {"size": k, "island": {"gen_top10": g}}  # noqa: E731
    S.check_island_growth([size(1, 0.0), size(5, 0.1), size(10, 0.2)])
    S.check_island_growth([size(1, 0.0)])
    for last in (0.0, -1):
        with pytest.raises(SystemExit, match="not above"):
            S.check_island_growth([size(1, 0.2), size(10, 0.2 if last == 0.0 else 0.1)])


def test_the_parts_of_a_split_run_add_up_to_the_whole():
    whole = S.island_summary(sums(["g", "r1+1", "r2"], n=10))
    parts = [S.island_summary(sums(["g", "r1+1", "r2"], n=4)), S.island_summary(sums(["g", "r1+1", "r2"], n=6))]
    joined = S.join_island(parts)
    assert joined["pairs"] == 10 and joined["r10"] == whole["r10"] and joined["gen_top10"] == whole["gen_top10"]
