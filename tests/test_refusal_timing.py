"""The timing study's worlds: what is timed is a document the first one does not resemble."""

import statistics

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from evalkit import refusal_timing as rt  # noqa: E402

CASE_FIELDS = {"n_pairs", "repeats", "hidden_ms", "missing_ms", "gap_ms", "gaps_ms", "gap_ci95_ms", "gap_spread_ms", "text_reads", "reply", "pids", "hidden_runs_ms", "missing_runs_ms", "run_ci95_ms"}


def test_the_multistate_world_times_a_document_in_another_state_with_a_longer_history_than_the_first_document():
    spec, h, entries, states = rt.build_multistate_world(people=40)
    assert states["first-draft"] != states["under-approval"] and entries["under-approval"] > entries["first-draft"] + rt.MULTI_HISTORY // 2
    assert next(iter(h.world.documents)) == "first-draft" and len(h.world.users) >= 40
    assert not any(h.world.readable_version(d, rt.MULTI_WHO, for_search=False) for d in h.world.documents)  # the person timed may open neither


def test_the_multistate_run_reports_every_route_at_both_levels():
    result = rt.run(("host", "http"), 3, 1, 0, "multistate")
    keys = [k for k, v in result.items() if isinstance(v, dict) and "gap_ms" in v]
    assert {k.split("/")[0] for k in keys} == {"act_approve", "act_return", "act_submit", "act_unoffered", "open", "upload"} and len(keys) == 6 * 2
    assert all(k.endswith("/under_approval") for k in keys) and result["world"] == "multistate"
    assert all(set(result[k]) == CASE_FIELDS for k in keys)


def test_the_large_world_times_a_document_with_a_long_history_and_a_very_large_newest_version(monkeypatch):
    monkeypatch.setattr(rt, "LARGE_HISTORY", 40)
    monkeypatch.setattr(rt, "LARGE_CHARS", 60_000)
    spec, h, entries = rt.build_large_world()
    assert next(iter(h.world.documents)) == "decoy-short" and entries["large"] >= 40 > entries["decoy-short"] * 5
    assert sum(len(p.content) for p in h.host.corpus.passages_of("large", h.world.documents["large"].timeline.version)) >= 50_000
    assert h.world.readable_version("large", rt.WHO, for_search=False) is None  # the person timed may not open it


def test_the_large_run_reports_open_and_act_at_the_host_http_and_the_engine_alone_once(monkeypatch):
    monkeypatch.setattr(rt, "LARGE_HISTORY", 12)
    monkeypatch.setattr(rt, "LARGE_CHARS", 3_000)
    result = rt.run(("host", "http", "engine"), 3, 2, 0, "large")
    cases = {k: v for k, v in result.items() if isinstance(v, dict) and "gap_ms" in v}
    assert set(cases) == {f"{r}/{lv}/large" for r in ("open", "act") for lv in ("host", "http")} | {f"{r}/engine/large" for r in ("open", "act")}
    assert all(len(v["gaps_ms"]) == 2 and v["gap_ms"] == pytest.approx(statistics.median(v["gaps_ms"])) for v in cases.values())  # one gap per repeat; gap_ms is their median
    assert all(set(v) == CASE_FIELDS and v["n_pairs"] == 3 and v["repeats"] == 2 and len(v["gap_ci95_ms"]) == 2 and v["gap_ci95_ms"][0] <= v["gap_ci95_ms"][1] for v in cases.values())
    assert all(v["text_reads"] == 0 for k, v in cases.items() if "/engine/" not in k) and all(v["text_reads"] is None for k, v in cases.items() if "/engine/" in k)
    assert result["world"] == "large" and result["entries"] == {"decoy-short": 4, "large": 13} and "floor_seconds" not in result and result["people"] > 0


def test_the_text_of_the_large_document_has_exactly_the_stated_length(monkeypatch):
    assert rt.LARGE_CHARS == 200_000 and len(rt.large_text()) == 200_000
    for chars in (1_000, 20_000, 200_000):
        monkeypatch.setattr(rt, "LARGE_CHARS", chars)
        assert len(rt.large_text()) == chars


def test_the_interval_of_a_gap_holds_zero_when_there_is_none_and_excludes_it_when_there_is_one():
    rng = __import__("random").Random(1)
    none = [{"hidden": [1_000_000 + rng.randrange(-50_000, 50_000) for _ in range(100)], "missing": [1_000_000 + rng.randrange(-50_000, 50_000) for _ in range(100)]} for _ in range(5)]
    some = [{"hidden": [1_300_000 + rng.randrange(-50_000, 50_000) for _ in range(100)], "missing": [1_000_000 + rng.randrange(-50_000, 50_000) for _ in range(100)]} for _ in range(5)]
    lo, hi = rt.interval(none)
    assert lo < 0 < hi
    lo, hi = rt.interval(some)
    assert 0.25 < lo <= hi < 0.35


def test_the_interval_is_wider_when_the_repeats_differ_than_when_they_agree():
    steady = [{"hidden": [1_100_000] * 50, "missing": [1_000_000] * 50} for _ in range(5)]
    varying = [{"hidden": [1_000_000 + 100_000 * k] * 50, "missing": [1_000_000] * 50} for k in range(5)]
    a, b = rt.interval(steady), rt.interval(varying)
    assert b[1] - b[0] > a[1] - a[0] == 0


def test_an_engine_level_in_a_world_with_no_engine_cases_warns(capsys):
    result = rt.run(("engine",), 3, 1, 0, "multistate")
    assert [k for k, v in result.items() if isinstance(v, dict) and "gap_ms" in v] == [] and "no engine level" in capsys.readouterr().err
