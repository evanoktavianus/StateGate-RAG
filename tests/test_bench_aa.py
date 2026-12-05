"""The paired overhead of the bench: (1) a workflow WITH a creation rule can be paired (the creation record, made once per situation, belongs to no side), (2) the A/A control of the pairing: both slots read
through the check; the gap between them must include 0 and be small against the real effect, or the run says the pairing makes the effect."""
import random

import pytest

import evalkit.bench as B
import evalkit.run as run_mod

CARD7 = "card7_official_document"   # has a `create` rule: its grid makes creation checks
CARD1 = "card1_policy_analysis_simple"


def test_a_paired_pass_on_a_workflow_with_a_creation_rule_pairs_the_reads_and_leaves_the_creation_check_out(monkeypatch):
    """The creation record is appended by `Run._create` once per situation, outside the paired reads: it has no `check`, and the old `paired_pass` stopped on a KeyError."""
    monkeypatch.setattr(B, "WORKFLOWS", [CARD7])
    on, off = B.paired_pass(True, "memory")
    assert on and off
    assert all(r["channel"] not in B.UNPAIRED_CHANNELS for r in (*on, *off))
    assert {r["channel"] for r in on} <= set(B.run_mod_READ if hasattr(B, "run_mod_READ") else run_mod.READ)
    key = lambda r: tuple(r.get(k) for k in B.PAIR_KEY)
    assert [key(r) for r in on] == [key(r) for r in off]


def test_a_record_without_a_side_that_is_not_a_creation_check_stops_the_pairing():
    recs = [{"channel": "open", "check": True}, {"channel": "create"}, {"channel": "open"}]
    with pytest.raises(ValueError, match="no side"):
        B.split_sides(recs)
    assert B.split_sides(recs[:2]) == ([{"channel": "open", "check": True}], [])


def test_the_a_a_gap_rule_accepts_a_zero_gap_and_rejects_a_constant_gap():
    rng = random.Random(7)
    paths = [("w", i // 10) for i in range(400)]
    noise = [rng.gauss(0, 20) for _ in paths]
    ok = B.aa_verdict(noise, paths, effect=-300.0)
    assert ok["ci_includes_0"] and ok["adopted"], ok
    plant = B.aa_verdict([x + 60 for x in noise], paths, effect=-300.0)   # a constant gap of 60 us, 20% of the effect
    assert not plant["adopted"] and not plant["ci_includes_0"], plant
    big = B.aa_verdict([rng.gauss(40, 4000) for _ in paths], paths, effect=-300.0)   # wide interval that holds 0, but the gap is not under 5% of the effect
    assert big["ci_includes_0"] is True and not big["adopted"] and "5%" in big["reason"], big
    assert not B.aa_verdict(noise, paths, effect=0.0)["adopted"]
    assert not B.aa_verdict([], [], effect=1.0)["adopted"]


def _fake_times(monkeypatch, gap_us: float):
    """Deterministic request times: with the check on 1.5 ms, with it off 1.0 ms (the real effect, 500 us); in the A/A passes slot True 1.0 ms and slot False 1.0 ms + `gap_us`."""
    real = run_mod.Run._record

    def record(self, ctx, *a, **k):
        rec = real(self, ctx, *a, **k)
        side = getattr(self, "side", None)
        if isinstance(self, B.PairedRunAA):
            rec["ms"] = 1.0 if side else 1.0 + gap_us / 1000
        elif isinstance(self, B.PairedRun):
            rec["ms"] = 1.5 if side else 1.0
        return rec

    monkeypatch.setattr(run_mod.Run, "_record", record)


@pytest.mark.parametrize("gap_us,adopted", [(0.0, True), (50.0, False)])
def test_the_overhead_with_the_a_a_control_adopts_a_zero_gap_and_rejects_a_planted_one(monkeypatch, gap_us, adopted):
    monkeypatch.setattr(B, "WORKFLOWS", [CARD1])
    _fake_times(monkeypatch, gap_us)
    out = B.part_overhead(2, "memory", aa=True)
    cell = out["aa_control"]["cells"]["all"]
    assert cell["adopted"] is adopted, cell
    assert out["aa_control"]["adopted"] is adopted
    assert cell["gap_mean_us"] == pytest.approx(gap_us, abs=1e-6) and cell["effect_mean_us"] != 0
    assert "aa_control" not in B.part_overhead(1, "memory")   # without --aa nothing changes in the run file


def test_the_a_a_passes_read_both_slots_through_the_check(monkeypatch):
    monkeypatch.setattr(B, "WORKFLOWS", [CARD1])
    a, b = B.paired_pass_aa(True, "memory")
    key = lambda r: tuple(r.get(k) for k in B.PAIR_KEY)
    assert [key(r) for r in a] == [key(r) for r in b]
    assert [r["got"] for r in a] == [r["got"] for r in b]   # the same answers: nothing is served unrestricted


def _fixed_decisions(monkeypatch):
    """The decision step is timed by a pass of its own with real clocks: fixed here so that two runs can be compared byte for byte."""
    reads = [r for r in B.paired_pass(True, "memory")[0] if r["channel"] in B.READ]
    monkeypatch.setattr(B, "decision_pass", lambda repo="memory": [{"decision_us": 5.0} for _ in reads])


def test_the_per_request_field_is_a_diagnostic_only_the_summary_is_byte_identical_with_and_without_it(monkeypatch):
    monkeypatch.setattr(B, "WORKFLOWS", [CARD1])
    _fake_times(monkeypatch, 30.0)
    _fixed_decisions(monkeypatch)
    plain = B.part_overhead(2, "memory", aa=True)
    with_field = B.part_overhead(2, "memory", aa=True, per_request=True)
    diag = with_field.pop("per_request")
    import json
    assert json.dumps(plain, sort_keys=True) == json.dumps(with_field, sort_keys=True)   # not a number of the summary moves
    assert "per_request" not in plain
    assert len(diag["requests"]) == plain["read_requests"] and len(diag["with_check_us"]) == 2 == len(diag["aa_slot_false_us"])
    assert all(len(run) == plain["read_requests"] for run in diag["with_check_us"] + diag["check_off_us"] + diag["aa_slot_true_us"] + diag["aa_slot_false_us"])
    assert diag["check_slot_read_first_by_repetition"] == [True, False]
    assert sorted((x["kind"], x["repetition"]) for x in diag["machine"]["passes"]) == [("aa", 0), ("aa", 1), ("decision", 0), ("decision", 1), ("overhead", 0), ("overhead", 1)]
    assert all(x["t1"] >= x["t0"] for x in diag["machine"]["passes"])


def test_the_per_request_times_give_back_the_a_a_gap_of_the_summary(monkeypatch):
    monkeypatch.setattr(B, "WORKFLOWS", [CARD1])
    _fake_times(monkeypatch, 50.0)
    out = B.part_overhead(2, "memory", aa=True, per_request=True)
    d, cell = out["per_request"], out["aa_control"]["cells"]["all"]
    same = [i for i, ok in enumerate(d["answers_same_on_both_sides"]) if ok]
    mean = lambda runs, i: sum(run[i] for run in runs) / len(runs)
    gap = sum(mean(d["aa_slot_false_us"], i) - mean(d["aa_slot_true_us"], i) for i in same) / len(same)
    assert gap == pytest.approx(cell["gap_mean_us"], abs=0.2)
