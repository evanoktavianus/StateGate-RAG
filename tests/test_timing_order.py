"""The order of the pairs of the refusal timing (refusal_timing.pair_order, pair_seed, measure) and the collector switch: exactly half the pairs each way,
drawn from a recorded seed that is its own for each world, case and repeat, recorded through the run, the join and the merge; and the collector restored."""

import gc
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from evalkit import merge_timing as mt  # noqa: E402
from evalkit import refusal_timing as rt  # noqa: E402
from evalkit import timing_jobs as tj  # noqa: E402

CASE_FIELDS = {"n_pairs", "repeats", "hidden_ms", "missing_ms", "gap_ms", "gaps_ms", "gap_ci95_ms", "gap_spread_ms", "text_reads", "reply", "pids", "hidden_runs_ms", "missing_runs_ms", "run_ci95_ms"}


def firsts(n, seed, warm=0):
    """Whether the hidden side ("a") went first in each timed pair of a measure of `n` pairs, from the calls made."""
    seen = []
    run = rt.measure(lambda target: seen.append(target), "a", n, warm=warm, other="b", seed=seed)
    timed = seen[2 * warm:]
    return [timed[i] == "a" for i in range(0, len(timed), 2)], run


@pytest.mark.parametrize("n", [1, 2, 3, 4, 7, 300, 301])
def test_exactly_half_the_pairs_go_each_way_and_an_odd_pair_more_has_the_missing_side_first(n):
    order, run = firsts(n, seed=3)
    assert len(order) == n and sum(order) == n // 2 and n - sum(order) == n - n // 2
    assert run["hidden_first"] == n // 2 and run["missing_first"] == n - n // 2 and run["seed"] == 3
    assert len(run["hidden"]) == len(run["missing"]) == n


def test_the_order_is_the_same_again_from_the_same_seed_and_another_from_another():
    assert firsts(300, 11)[0] == firsts(300, 11)[0] == rt.pair_order(300, 11)
    assert firsts(300, 11)[0] != firsts(300, 12)[0]
    assert rt.pair_order(300, 11) != [i % 2 == 0 for i in range(300)]  # not the alternation


def test_the_seed_is_its_own_for_each_base_seed_world_case_and_repeat_and_fixed():
    base = rt.pair_seed(0, "states:card5_policy_analysis_sensitive", "open/http/ctl_same", 0)
    others = [rt.pair_seed(1, "states:card5_policy_analysis_sensitive", "open/http/ctl_same", 0), rt.pair_seed(0, "states:card1_policy_analysis_simple", "open/http/ctl_same", 0),
              rt.pair_seed(0, "states:card5_policy_analysis_sensitive", "open_version/http/ctl_same", 0), rt.pair_seed(0, "states:card5_policy_analysis_sensitive", "open/http/ctl_same", 1)]
    assert len({base, *others}) == 5 and base == rt.pair_seed(0, "states:card5_policy_analysis_sensitive", "open/http/ctl_same", 0)


def test_a_run_records_the_base_seed_the_rule_and_each_runs_seed_and_counts():
    result = rt.run(("host",), 5, 2, 0, "multistate", keep=True, seed=9)
    order = result["order"]
    assert order["base_seed"] == 9 and order["collector_off"] is False and order["world"] == "multistate"
    assert order["scheme"] == rt.ORDER_SCHEME and order["seed_from"] == rt.ORDER_SEED and order["warm_up"] == rt.WARM_UP
    cases = {k: v for k, v in result.items() if isinstance(v, dict) and "gap_ms" in v}
    seeds = set()
    for k, v in cases.items():
        assert set(v) == CASE_FIELDS | {"_runs"}  # the record of a case keeps its fields; the order goes with the runs
        for j, r in enumerate(v["_runs"]):
            assert r["seed"] == rt.pair_seed(9, "multistate", k, j) and r["hidden_first"] == 2 and r["missing_first"] == 3
            seeds.add(r["seed"])
    assert len(seeds) == 2 * len(cases)  # every case and repeat its own order


def test_without_keep_the_case_records_have_exactly_the_fields_the_merge_reads():
    result = rt.run(("host", "http"), 3, 1, 0, "multistate")
    cases = {k: v for k, v in result.items() if isinstance(v, dict) and "gap_ms" in v}
    assert cases and all(set(v) == CASE_FIELDS for v in cases.values())


def test_the_command_line_records_the_seed_and_the_switch(tmp_path, monkeypatch):
    out = tmp_path / "r.json"
    rt.main(["--world", "multistate", "--level", "host", "--n", "2", "--repeats", "1", "--seed", "4", "--collector-off", "--keep", "--json", str(out)])
    got = json.loads(out.read_text())
    assert got["order"]["base_seed"] == 4 and got["order"]["collector_off"] is True
    assert all(r["seed"] == rt.pair_seed(4, "multistate", k, 0) for k, v in got.items() if isinstance(v, dict) and "gap_ms" in v for r in v["_runs"])


def test_the_collector_is_off_only_while_the_pairs_are_timed_and_restored_after():
    states = []
    call = lambda target: states.append(gc.isenabled())  # noqa: E731
    assert gc.isenabled()
    rt.measure(call, "a", 4, warm=2, other="b", collector_off=True)
    assert states[:4] == [True] * 4 and states[4:] == [False] * 8 and gc.isenabled()
    states.clear()
    rt.measure(call, "a", 4, warm=2, other="b")
    assert all(states) and gc.isenabled()  # by default the collector stays on


def test_the_collector_is_restored_when_a_request_raises():
    calls = []

    def call(target):
        calls.append(target)
        if len(calls) == 7:
            raise RuntimeError("a request fails while the pairs are timed")

    with pytest.raises(RuntimeError, match="fails"):
        rt.measure(call, "a", 4, warm=2, other="b", collector_off=True)
    assert gc.isenabled()


def test_a_collector_that_was_off_before_stays_off():
    gc.disable()
    try:
        rt.measure(lambda target: None, "a", 2, warm=1, other="b", collector_off=True)
        assert not gc.isenabled()
    finally:
        gc.enable()


def child(pid, base_seed, collector_off=False, python="3.11.2", scheme=rt.ORDER_SCHEME, **kw):
    order = {"scheme": scheme, "seed_from": rt.ORDER_SEED, "warm_up": rt.WARM_UP, "world": "multistate", "base_seed": base_seed, "collector_off": collector_off, "python": python}
    seed = rt.pair_seed(base_seed, "multistate", "open/host/under_approval", 0)
    run = {"hidden": [1_100_000] * 3, "missing": [1_000_000] * 3, "seed": seed, "hidden_first": 1, "missing_first": 2, "order_sha": rt.measure(lambda t: None, "a", 3, 0, "b", seed).get("order_sha")}
    case = {"n_pairs": 3, "repeats": 1, "hidden_ms": 0, "missing_ms": 0, "gap_ms": 0, "gaps_ms": [0], "gap_ci95_ms": [0, 0], "gap_spread_ms": 0, "text_reads": 0,
            "reply": {"hidden": "404 not_found", "missing": "404 not_found"}, "pids": [pid], "_runs": [run]}
    return {"world": "multistate", "people": 20, "people_arg": 0, "entries": {}, "commit": "c" * 40, "tree_clean": True, "open/host/under_approval": case, "order": order, **kw}


def test_the_join_keeps_each_repeats_base_seed_and_run_and_refuses_a_change_of_switch():
    got = rt.combine([child("m1:1", 0), child("m2:1", 1)])
    assert got["order"]["base_seeds"] == [0, 1] and "base_seed" not in got["order"] and got["order"]["collector_off"] is False
    assert [r["seed"] for r in got["order"]["runs"]["open/host/under_approval"]] == [rt.pair_seed(s, "multistate", "open/host/under_approval", 0) for s in (0, 1)]
    assert set(got["open/host/under_approval"]) == CASE_FIELDS
    with pytest.raises(RuntimeError, match="differ in `order`"):
        rt.combine([child("m1:1", 0), child("m2:1", 1, collector_off=True)])


def test_the_planned_commands_give_each_repeat_its_own_base_seed_and_run_passes_the_switch(tmp_path, monkeypatch):
    jobs = tj.plan()
    for j in jobs:
        assert all(c["args"][c["args"].index("--seed") + 1] == str(j["repeat"]) for c in j["commands"])
    sent = []
    monkeypatch.setattr(tj.subprocess, "run", lambda cmd: sent.append(cmd) or type("Done", (), {"returncode": 0})())
    assert tj.main(["run", jobs[0]["job"], "--out", str(tmp_path), "--collector-off"]) == 0
    assert sent and all("--collector-off" in cmd and cmd[cmd.index("--seed") + 1] == "0" for cmd in sent)
    sent.clear()
    assert tj.run_job(jobs[1]["job"], str(tmp_path)) == 0
    assert sent and not any("--collector-off" in cmd for cmd in sent)


def test_separate_processes_get_the_base_seed_plus_their_number(monkeypatch):
    sent = []

    def fake(cmd, **kw):
        sent.append(cmd)
        seed = int(cmd[cmd.index("--seed") + 1])
        path = cmd[cmd.index("--json") + 1]
        with open(path, "w") as f:
            json.dump(child(f"m:{seed}", seed), f)
        return type("Done", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(rt.subprocess, "run", fake)
    got = rt.run_in_processes(["--world", "multistate", "--seed", "5", "--repeats", "3", "--procs"], 3)
    assert [cmd.count("--seed") for cmd in sent] == [1, 1, 1] and got["order"]["base_seeds"] == [5, 6, 7]


def merged_result(collector_off=False):
    r = rt.combine([child("m1:1", 0, collector_off), child("m2:1", 1, collector_off)])
    r["people_arg"] = 0
    return r


def test_the_merge_refuses_slices_timed_with_and_without_the_collector(tmp_path):
    study = tmp_path / "study.json"
    study.write_text(json.dumps({"slices": [{"world": "multistate", "people_arg": 0, "level": "host", "n_pairs": 3, "repeats": 2, "separate_processes": True}], "controls": []}))
    on, off = merged_result(), merged_result(True)
    _, problems = mt.merge([on], mt.load_study(study), allow_partial=True, controls=[], rule=False)
    assert not any("order" in p for p in problems)
    _, problems = mt.merge([on, {k: v for k, v in off.items() if k != "open/host/under_approval"}], mt.load_study(study), allow_partial=True, controls=[], rule=False)
    assert any("ordered or in the collector switch" in p for p in problems)
    assert mt.order_of(on) == {"scheme": rt.ORDER_SCHEME, "seed_from": rt.ORDER_SEED, "warm_up": rt.WARM_UP, "collector_off": False}


def test_the_collector_is_collected_once_before_the_timed_pairs_and_not_inside_them(monkeypatch):
    collected, seen = [], []
    real = gc.collect
    monkeypatch.setattr(gc, "collect", lambda *a: collected.append(1) or real(*a))
    rt.measure(lambda target: seen.append(len(collected)), "a", 4, warm=2, other="b", collector_off=True)
    assert seen[:4] == [0] * 4 and seen[4:] == [1] * 8 and len(collected) == 1
    collected.clear()
    rt.measure(lambda target: None, "a", 4, warm=2, other="b")
    assert collected == []  # with the switch off the harness never collects


def test_each_run_records_a_digest_of_its_order_and_the_result_the_python_version():
    import hashlib
    import sys

    run = rt.measure(lambda target: None, "a", 300, warm=0, other="b", seed=21)
    bits = "".join("1" if f else "0" for f in rt.pair_order(300, 21))
    assert run["order_sha"] == hashlib.sha256(bits.encode()).hexdigest()[:16] != rt.measure(lambda target: None, "a", 300, warm=0, other="b", seed=22)["order_sha"]
    assert rt.run(("host",), 2, 1, 0, "multistate")["order"]["python"] == ".".join(map(str, sys.version_info[:3]))


def test_a_result_without_order_or_with_another_scheme_or_python_minor_is_refused_beside_one_with_it(tmp_path):
    bare = child("m2:1", 1)
    del bare["order"]
    for other in (bare, child("m2:1", 1, scheme="another scheme")):
        with pytest.raises(RuntimeError, match="differ in `order`"):
            rt.combine([child("m1:1", 0), other])
    with pytest.raises(RuntimeError, match="major.minor"):
        rt.combine([child("m1:1", 0), child("m2:1", 1, python="3.12.1")])
    assert rt.combine([child("m1:1", 0), child("m2:1", 1, python="3.11.9")])["order"]["pythons"] == ["3.11.2", "3.11.9"]
    study = tmp_path / "study.json"
    study.write_text(json.dumps({"slices": [{"world": "multistate", "people_arg": 0, "level": lv, "n_pairs": 3, "repeats": 2, "separate_processes": True} for lv in ("host", "http")], "controls": []}))
    on = merged_result()
    http = lambda r: {k.replace("/host/", "/http/") if "/host/" in k else k: v for k, v in r.items()}  # noqa: E731  the same slice at the other level
    plain = http(on)
    del plain["order"]
    other = http(rt.combine([child("m1:1", 0, scheme="another scheme"), child("m2:1", 1, scheme="another scheme")]))
    other["people_arg"] = 0
    for second in (plain, other):
        _, problems = mt.merge([on, second], mt.load_study(study), allow_partial=True, controls=[], rule=False)
        assert any("ordered or in the collector switch" in p for p in problems), problems


def test_the_join_refuses_a_part_whose_base_seed_is_not_the_planned_one_or_is_repeated(tmp_path):
    study = tmp_path / "study.json"
    study.write_text(json.dumps({"slices": [{"world": "multistate", "people_arg": 0, "level": "host", "n_pairs": 3, "repeats": 3, "separate_processes": True}], "controls": []}))
    parts = tmp_path / "parts"
    parts.mkdir()
    for r, seed in ((0, 0), (1, 1), (2, 2)):
        (parts / f"multistate_0_host_r{r}.json").write_text(json.dumps(child(f"m{r}:1", seed)))
    assert tj.join(str(parts), str(tmp_path / "ok"), str(study)) == []
    (parts / "multistate_0_host_r2.json").write_text(json.dumps(child("m2:1", 5)))
    problems = tj.join(str(parts), str(tmp_path / "wrong"), str(study))
    assert problems == ["multistate_0_host: multistate_0_host_r2.json has the base seed 5, the plan gives 2"]
    (parts / "multistate_0_host_r2.json").write_text(json.dumps(child("m2:1", 0)))
    problems = tj.join(str(parts), str(tmp_path / "repeated"), str(study))
    assert len(problems) == 1 and "multistate_0_host_r2.json has the base seed 0, the plan gives 2" in problems[0]
    assert "two or more repeats have the base seed 0: ['multistate_0_host_r0.json', 'multistate_0_host_r2.json']" in problems[0]
    assert not (tmp_path / "wrong").joinpath("multistate_0_host.json").exists() and not (tmp_path / "repeated").joinpath("multistate_0_host.json").exists()


def test_the_merged_file_holds_the_base_seeds_and_every_runs_seed_counts_and_digest(tmp_path):
    study = tmp_path / "study.json"
    study.write_text(json.dumps({"slices": [{"world": "multistate", "people_arg": 0, "level": "host", "n_pairs": 3, "repeats": 2, "separate_processes": True}], "controls": []}))
    (tmp_path / "joined.json").write_text(json.dumps(merged_result()))
    assert mt.main(["--study", str(study), "--allow-partial", "--no-rule", "--out", str(tmp_path / "merged"), str(tmp_path / "joined.json")]) == 0
    (merged,) = [json.loads(p.read_text()) for p in (tmp_path / "merged").iterdir()]
    order = merged["order"]
    assert order["base_seeds"] == [0, 1] and order["pythons"] == ["3.11.2", "3.11.2"] and order["collector_off"] is False and order["scheme"] == rt.ORDER_SCHEME
    runs = order["runs"]["open/host/under_approval"]
    assert [r["seed"] for r in runs] == [rt.pair_seed(s, "multistate", "open/host/under_approval", 0) for s in (0, 1)]
    assert all(r["hidden_first"] == 1 and r["missing_first"] == 2 and r["order_sha"] == rt.measure(lambda t: None, "a", 3, 0, "b", r["seed"])["order_sha"] for r in runs)
