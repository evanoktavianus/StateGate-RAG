"""The interleaved pairing of the overhead bench: every request is read on both sides at once, in a seeded random order (bench.interleaved_reads); the seed is recorded; the records are those of the grid; a planted order
effect (the later read faster by a set amount) biases the per-pass pairing and not the new one."""
import json
import random

import pytest

import evalkit.bench as B
import evalkit.run as run_mod

CARD1 = "card1_policy_analysis_simple"
CARD7 = "card7_official_document"


def test_the_copy_of_the_reads_gives_the_records_of_the_grid(monkeypatch):
    """`reads_with_timed` is a copy of `Run._reads`: the side-True records of an interleaved run equal those of a plain run (every field but the time and the side)."""
    monkeypatch.setattr(B, "WORKFLOWS", [CARD7])
    plain = run_mod.Run(CARD7, baseline=False, http=False).run().records
    inter = B.PairedRun(CARD7, interleave_seed=5, http=False).run().records
    strip = lambda r: {k: v for k, v in r.items() if k not in ("ms", "check")}
    on = [strip(r) for r in inter if r.get("check") is True]
    reads_plain = [strip(r) for r in plain if r["channel"] in run_mod.READ]
    reads_on = [r for r in on if r["channel"] in run_mod.READ]
    assert reads_plain == reads_on
    off = [r for r in inter if r.get("check") is False and r["channel"] in run_mod.READ]
    assert len(off) == len(reads_plain)   # the other side asks the same requests


def test_each_request_is_read_on_both_sides_one_right_after_the_other_in_the_seeded_order():
    run = B.PairedRun(CARD1, interleave_seed=7, http=False)
    run.call_log = []
    run.run()
    log = run.call_log
    assert len(log) % 2 == 0 and len(log) >= 200
    firsts = []
    for i in range(0, len(log), 2):
        (k1, s1), (k2, s2) = log[i], log[i + 1]
        assert k1 == k2 and {s1, s2} == {True, False}      # the same request, both sides, adjacent
        firsts.append(s1)
    rng = random.Random("7|" + CARD1)
    # the draws are taken in the order of the requests across all situations of the run
    assert firsts == [rng.random() < 0.5 for _ in firsts]
    assert run.primary_first_flags == firsts
    assert 0.4 < sum(firsts) / len(firsts) < 0.6
    again = B.PairedRun(CARD1, interleave_seed=7, http=False); again.call_log = []; again.run()
    other = B.PairedRun(CARD1, interleave_seed=8, http=False); other.call_log = []; other.run()
    assert again.call_log == log and other.call_log != log


def test_the_summary_format_is_unchanged_and_the_seed_is_recorded(monkeypatch):
    monkeypatch.setattr(B, "WORKFLOWS", [CARD1])
    per_pass = B.part_overhead(1, "memory", aa=True)
    new = B.part_overhead(1, "memory", aa=True, seed="s9")
    assert set(new) - set(per_pass) == {"request_order"} and not set(per_pass) - set(new)
    assert new["request_order"]["seed"] == "s9" and 0.4 < new["request_order"]["primary_side_first_share"] < 0.6
    assert set(new["aa_control"]) == set(per_pass["aa_control"]) and set(new["by_channel"]) == set(per_pass["by_channel"])
    assert set(new["aa_control"]["cells"]["all"]) == set(per_pass["aa_control"]["cells"]["all"])


E_TRUE, D_ORDER = 30.0, 50.0


def _plant(monkeypatch):
    """Planted times: 1000 us, plus E_TRUE with the check on, minus D_ORDER for the read that comes second of its request (the later read is faster); in the A/A passes no check effect."""
    real = run_mod.Run._record

    def rec(self, ctx, channel, target, want, got, seconds, **extra):
        side = self.side
        if getattr(self, "interleave_seed", None) is not None:
            c = self.__dict__.setdefault("_plant_k", {True: 0, False: 0}); k = c[side]; c[side] += 1
            first = self.primary_first_flags[k]
            second = (not first) if side else first
        else:
            second = side != self.first_check
        effect = E_TRUE if (side and not isinstance(self, B.PairedRunAA)) else 0.0
        return real(self, ctx, channel, target, want, got, (1000.0 + effect - (D_ORDER if second else 0.0)) * 1e-6, **extra)

    monkeypatch.setattr(run_mod.Run, "_record", rec)
    reads = [r for r in B.paired_pass(True, "memory")[0] if r["channel"] in B.READ]
    monkeypatch.setattr(B, "decision_pass", lambda repo="memory": [{"decision_us": 5.0} for _ in reads])


def _estimate(out):
    d = out["per_request"]
    same = [i for i, ok in enumerate(d["answers_same_on_both_sides"]) if ok]
    mean = lambda runs, i: sum(r[i] for r in runs) / len(runs)
    return sum(mean(d["with_check_us"], i) - mean(d["check_off_us"], i) for i in same) / len(same)


def test_a_planted_order_effect_biases_the_per_pass_pairing_and_not_the_interleaved_one(monkeypatch):
    monkeypatch.setattr(B, "WORKFLOWS", [CARD1, CARD7])
    _plant(monkeypatch)
    pass3 = B.part_overhead(3, "memory", per_request=True)                   # the per-pass pairing, 3 repetitions: the order alternates by repetition, 2 against 1
    pass1 = B.part_overhead(1, "memory", per_request=True)                   # one repetition: the whole order effect
    new3 = B.part_overhead(3, "memory", per_request=True, seed="plant")
    assert _estimate(pass1) == pytest.approx(E_TRUE + D_ORDER, abs=0.2)       # biased by the whole planted amount
    assert _estimate(pass3) == pytest.approx(E_TRUE + D_ORDER / 3, abs=0.2)   # biased by a third of it
    assert abs(_estimate(new3) - E_TRUE) < 3.0                             # unbiased up to sampling error (the bias of the per-pass pairing is 16.7)


def test_the_a_a_gap_is_biased_by_the_order_in_the_per_pass_pairing_and_centred_in_the_interleaved_one(monkeypatch):
    monkeypatch.setattr(B, "WORKFLOWS", [CARD1, CARD7])
    _plant(monkeypatch)
    per_pass = B.part_overhead(3, "memory", aa=True)["aa_control"]["cells"]["all"]
    new = B.part_overhead(3, "memory", aa=True, seed="plant")["aa_control"]["cells"]["all"]
    assert per_pass["gap_mean_us"] == pytest.approx(-D_ORDER / 3, abs=0.2)       # slot False is second in 2 of 3 repetitions
    assert abs(new["gap_mean_us"]) < 3.0 and new["ci_includes_0"]


def test_the_seeded_per_request_order_is_the_default_of_the_command_and_the_per_pass_pairing_is_an_explicit_choice():
    assert B.order_seed({}) == B.DEFAULT_ORDER_SEED
    assert B.order_seed({"--order-seed": "abc"}) == "abc"
    assert B.order_seed({"--order": "per_request"}) == B.DEFAULT_ORDER_SEED
    assert B.order_seed({"--order": "per_pass"}) is None
    with pytest.raises(SystemExit):
        B.order_seed({"--order": "other"})


def test_the_seed_is_recorded_also_when_the_per_request_field_is_asked_for(monkeypatch):
    monkeypatch.setattr(B, "WORKFLOWS", [CARD1])
    out = B.part_overhead(1, "memory", per_request=True, seed="rec")
    assert out["request_order"]["seed"] == "rec" and "per_request" in out
    assert "request_order" not in B.part_overhead(1, "memory", per_request=True)


def test_the_copy_of_the_reads_asks_the_same_channels_in_the_same_order_as_the_grid():
    """Each person and situation: the read channels `Run._reads` records, in order, are those `bench.reads_with_timed` records on the checked side, and they are every
    read channel of the grid (`run.READ`), so a channel added to one and not the other shows here."""
    def per_request(records):
        out = {}
        for r in records:
            if r["channel"] in run_mod.READ:
                out.setdefault((r["path"], r["index"], r["person"]), []).append(r["channel"])
        return out

    plain = per_request(run_mod.Run(CARD1, http=False).run(2).records)
    inter = per_request([r for r in B.PairedRun(CARD1, interleave_seed=3, http=False).run(2).records if r.get("check") is True])
    assert plain and plain == inter
    assert all(set(chs) == set(run_mod.READ) for chs in plain.values())
