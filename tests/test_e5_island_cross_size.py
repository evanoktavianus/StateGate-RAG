"""The cross-size island rule of the E5 by-size table compares the largest size with x2, the first size that holds generated documents, not with x1 (which holds none)."""
import pytest

from evalkit.e5_by_size import check_island_growth
from evalkit.e5_scale import Stop


def run(size, share):
    return {"size": size, "island": {"access control": [{"mode": "hybrid", "form": "original", "generated_top10": share}]}}


def test_a_share_that_grows_from_x2_to_x10_passes():
    check_island_growth([run(1, 0.0), run(2, 0.2), run(10, 0.3)])


def test_a_share_at_x10_that_is_not_above_x2_stops_even_though_it_is_above_x1():
    with pytest.raises(Stop, match="x10.*x2"):
        check_island_growth([run(1, 0.0), run(2, 0.3), run(10, 0.2)])
    with pytest.raises(Stop):
        check_island_growth([run(1, 0.0), run(2, 0.3), run(10, 0.3)])           # equal is not above


def test_with_one_size_that_holds_generated_documents_there_is_nothing_to_compare():
    check_island_growth([run(1, 0.0), run(2, 0.2)])
    check_island_growth([run(1, 0.0)])
    check_island_growth([run(0, 0.0), run(1, 0.0), run(10, 0.1)])                 # x1 and x10 only: x1 is not a size to compare with


def test_every_arm_mode_and_form_is_compared():
    a, b = run(2, 0.2), run(10, 0.3)
    b["island"]["access control"].append({"mode": "keyword", "form": "original", "generated_top10": 0.1})
    a["island"]["access control"].append({"mode": "keyword", "form": "original", "generated_top10": 0.4})
    with pytest.raises(Stop, match="keyword"):
        check_island_growth([run(1, 0.0), a, b])
