"""The island check of E5 at every size (evalkit.e5_scale island_*, e5_by_size): do the generated documents enter the top of the real questions? Like for like,
r(k) = (generated share of the top k / generated share of the passages the asker may see) / (real non-gold share of the top k / real non-gold share of the visible
passages); stop when r(10) < 0.1 at any size, or when the generated top-10 share at the largest size is not above the smallest's."""
import pytest

from evalkit import e5_by_size as B
from evalkit import e5_scale as S
from evalkit import retrieval_utility as U

from test_e5_scale import SIBS, fake, grown, vec, VIEW  # noqa: F401
from test_e5_by_size import size_set  # noqa: F401


def rows(gen10, nongold10, gvis=0.5, nvis=0.5, n=20, forms=("original", "paraphrase"), modes=("keyword", "semantic", "hybrid")):
    out = []
    for i in range(n):
        for form in forms:
            for mode in modes:
                r = {"id": f"q{i}", "mode": mode, "form": form, "gen_scope_share": gvis, "nongold_scope_share": nvis, "gen_above_gold": gen10 > 0}
                for k in S.ISLAND_KS:
                    r[f"gen_top{k}"], r[f"nongold_top{k}"] = gen10, nongold10
                out.append(r)
    return out


def test_a_normal_mix_passes_and_reports_r_at_1_5_and_10():
    cells = S.island_check(S.island_cells(rows(0.2, 0.5, gvis=0.5, nvis=0.5)), "x")
    assert len(cells) == 6 and all(abs(c["r10"] - 0.4) < 1e-9 and abs(c["r1"] - 0.4) < 1e-9 and abs(c["r5"] - 0.4) < 1e-9 for c in cells)
    assert all(c["questions"] == 20 and c["questions_with_generated_above_gold"] == 1.0 for c in cells)


def test_the_l8_like_case_ratio_about_0_4_does_not_stop():
    cells = S.island_check(S.island_cells(rows(0.185, 0.45, gvis=0.44, nvis=0.5)), "x")   # 0.185 / 0.44 against the real non-gold share 0.45 / 0.5
    assert 0.3 < cells[0]["r10"] < 0.5


def test_the_earlier_pilot_case_ratio_about_0_045_stops():
    with pytest.raises(S.Stop, match="island") as e:
        S.island_check(S.island_cells(rows(0.0225, 0.5, gvis=0.5, nvis=0.5)), "x")
    assert 0.04 < e.value.report["cells_below"][0]["r10"] < 0.05


def test_planted_an_island_generated_passages_never_in_the_top_stops():
    with pytest.raises(S.Stop, match="island") as e:
        S.island_check(S.island_cells(rows(0.0, 0.5)), "x")
    assert e.value.report["cells_below"][0]["r10"] == 0.0


def test_x0_has_no_generated_documents_and_reports_nothing_without_crashing():
    plain = [{"id": "q", "mode": "hybrid", "form": "original", "doc_recall@10": True}]
    assert S.island_cells(plain) == [] and S.island_check([], "x0") == []
    assert S.island_cells(rows(0.0, 0.5, gvis=0.0))[0]["r10"] is None   # nothing generated to see: n/a, not a stop
    S.island_check(S.island_cells(rows(0.0, 0.5, gvis=0.0)), "x1")


def test_the_row_fields_come_from_the_ranked_lists_of_a_grown_world(fake, monkeypatch):
    monkeypatch.setattr(S, "LOADER", lambda k, G: grown())
    S.grow(fake, 2)
    rs = U.one(0)
    assert rs and all("gen_top10" in r and "nongold_top10" in r and "gen_scope_share" in r for r in rs)
    # the scope holds d1 v1 (2 passages), d2 v1 (1) and their siblings d1+1 v1, d2+1 v1 (1 each): 2 of 5 generated; the gold d1 holds 2 of the 3 real ones
    assert {round(r["gen_scope_share"], 6) for r in rs} == {0.4} and {round(r["nongold_scope_share"], 6) for r in rs} == {0.2}
    assert any(r["gen_top10"] > 0 for r in rs)
    before = U.one.__wrapped__ if hasattr(U.one, "__wrapped__") else None  # noqa: F841
    fake.pop("growth")
    assert all("gen_top10" not in r for r in U.one(0))   # x0: no island fields


def test_a_run_of_a_grown_world_stops_when_the_generated_documents_never_enter_the_top(fake, monkeypatch):
    monkeypatch.setattr(S, "LOADER", lambda k, G: grown())
    S.grow(fake, 2)
    real = S.island_fields
    monkeypatch.setattr(S, "island_fields", lambda hits, gold, mix: {**real(hits, gold, mix), **{f"gen_top{k}": 0.0 for k in S.ISLAND_KS}})
    cells = S.island_cells(U.one(0))
    with pytest.raises(S.Stop, match="island"):
        S.island_check(cells, "access_control x2")


def island_set(k, gen10):
    s = size_set(k, lambda i: True, lambda i: True, lambda i: True, "x")
    for d in s.values():
        d["rows"] = [{**r, **rows(gen10, 0.5, n=1, forms=(r["form"],), modes=(r["mode"],))[0], "id": r["id"]} for r in d["rows"]]
    return s


def test_the_by_size_table_carries_the_island_cells_and_growing_shares_pass():
    sizes = {1: island_set(1, 0.05), 2: island_set(2, 0.1), 5: island_set(5, 0.2)}
    table, _, runs = B.by_size(sizes, reps=50)
    assert runs[0]["island"]["access control"] and {c["mode"] for c in runs[0]["island"]["access control"]} == {"keyword", "semantic", "hybrid"}
    isl = B.island_rows(runs)
    assert {r["size"] for r in isl} == {1, 2, 5} and {r["arm"] for r in isl} == {"access control", "newest version", "every version"}


def test_planted_flat_growth_across_sizes_stops():
    sizes = {2: island_set(2, 0.2), 10: island_set(10, 0.2)}   # the base is x2, the first size that holds generated documents (x1 holds none)
    with pytest.raises(S.Stop, match="not above"):
        B.by_size(sizes, reps=50)
    sizes = {2: island_set(2, 0.2), 10: island_set(10, 0.1)}
    with pytest.raises(S.Stop, match="not above"):
        B.by_size(sizes, reps=50)


def test_an_island_at_one_size_stops_the_by_size_table():
    with pytest.raises(S.Stop, match="island"):
        B.by_size({1: island_set(1, 0.2), 2: island_set(2, 0.0)}, reps=50)


def test_the_cli_stops_and_writes_the_stop_report(tmp_path):
    import json
    d1, d2 = tmp_path / "x2", tmp_path / "x3"
    for d, k in ((d1, 2), (d2, 3)):
        d.mkdir()
        for c, f in B.FILES.items():
            (d / f).write_text(json.dumps(island_set(k, 0.2)[c]))
    with pytest.raises(SystemExit, match="STOP"):
        B.main(["--size", "2", str(d1), "--size", "3", str(d2), "--out", str(tmp_path / "out"), "--reps", "20"])
    assert (tmp_path / "out" / "by_size_STOP.json").exists() and not (tmp_path / "out" / "by_size.json").exists()
