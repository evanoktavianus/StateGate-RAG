"""E7 runs under the same configuration rules as E6: a config with a pinned provider, its sha in every record, the ceiling, the provider stop, the refused flags; `--scripted` and `--limit` still work. A scripted model only: no model call."""

import json
from pathlib import Path

import pytest

from evalkit.e6 import runcheck
from evalkit.e6 import spend
from evalkit.e7 import run as E7RUN

EXAMPLE = Path(__file__).resolve().parents[1] / "eval/evalkit/e7/e7_config.example.json"
BASE = ["--workers", "1", "--threads", "8"]


@pytest.fixture(autouse=True)
def no_extra_folders():
    spend.count_spend_in([])
    yield
    spend.count_spend_in([])


def config(tmp_path, provider="scripted", **over):
    c = json.loads(EXAMPLE.read_text())
    c["models"]["z-ai/glm-5.3-flash"]["provider"] = provider
    c["concurrency"] = {"start": 4, "step": 1, "max": 4, "seconds": 30}                                 # four runs at a time, inside 1 worker x 8 threads
    c.update(over)
    if provider is None:
        del c["models"]["z-ai/glm-5.3-flash"]["provider"]
    path = tmp_path / "e7_config.json"
    path.write_text(json.dumps(c))
    return path, runcheck.config_sha(c)


def run(tmp_path, *args, out="e7"):
    with pytest.raises(SystemExit) as stop:
        E7RUN.main(["--out", str(tmp_path / out), *args])
    rows = (tmp_path / out / "results.jsonl")
    return stop.value.code, [json.loads(l) for l in rows.read_text().splitlines() if l.strip()] if rows.exists() else []


def test_the_template_is_valid_pins_the_e6_main_model_and_passes_the_e6_stop_checks():
    c = json.loads(EXAMPLE.read_text())
    e6 = json.loads((EXAMPLE.parent.parent / "e6/e6_config.example.json").read_text())
    assert c["models"] == {"z-ai/glm-5.3-flash": {k: v for k, v in e6["models"]["z-ai/glm-5.3-flash"].items() if k != "repeats"}}      # the same pin, settings and estimate as E6's main model (E7 has no repeats)
    assert runcheck.stop_problems(c) == [] and E7RUN.config_problems(c, ["z-ai/glm-5.3-flash"]) == [] and c["cap_usd"] == 2 and c["keep_answers"] is False


def test_a_run_with_a_config_records_its_sha_in_every_record_the_run_id_and_the_marker(tmp_path):
    cfg, sha = config(tmp_path)
    code, rows = run(tmp_path, "--config", str(cfg), "--scripted", "--limit", "4", *BASE)
    assert code == 0 and len(rows) == 4
    assert {r["config_sha"] for r in rows} == {sha} and all(r["providers"] == ["scripted"] for r in rows)
    assert json.loads((tmp_path / "e7" / "RUN_ID.json").read_text())["config_sha"] == sha
    done = json.loads((tmp_path / "e7" / "DONE.json").read_text())
    assert done["config_sha"] == sha and done["records"] == 4 and done["cap_usd_seen"] == [2.0]


def test_a_restart_skips_the_finished_runs_and_pays_nothing_again(tmp_path):
    cfg, _ = config(tmp_path)
    run(tmp_path, "--config", str(cfg), "--scripted", "--limit", "4", *BASE)
    spent = spend.total_spent(tmp_path / "e7")
    code, rows = run(tmp_path, "--config", str(cfg), "--scripted", "--limit", "4", *BASE)
    assert code == 0 and len(rows) == 4 and spend.total_spent(tmp_path / "e7") == pytest.approx(spent)


def test_limit_works_with_and_without_a_config(tmp_path):
    cfg, _ = config(tmp_path)
    assert len(run(tmp_path, "--config", str(cfg), "--scripted", "--limit", "2", *BASE, out="a")[1]) == 2
    assert len(run(tmp_path, "--scripted", "--limit", "3", *BASE, "--start", "3", "--max", "3", out="b")[1]) == 3


def test_a_model_without_a_pinned_provider_is_refused_at_start(tmp_path, capsys):
    cfg, _ = config(tmp_path, provider=None)
    code, rows = run(tmp_path, "--config", str(cfg), "--scripted", "--limit", "2", *BASE)
    assert code == 2 and rows == [] and "no pinned provider" in capsys.readouterr().out and not (tmp_path / "e7" / "RUN_ID.json").exists()
    cfg, _ = config(tmp_path, provider="  ")
    assert run(tmp_path, "--config", str(cfg), "--scripted", *BASE, out="b")[0] == 2


def test_a_record_served_by_another_provider_stops_the_run(tmp_path):
    cfg, _ = config(tmp_path, provider="Relace")                                                     # the scripted transport is served by "scripted", not by the pin
    code, rows = run(tmp_path, "--config", str(cfg), "--scripted", "--limit", "6", *BASE)
    stop = json.loads((tmp_path / "e7" / "STOP.json").read_text())
    assert code == 1 and stop["stop"]["cause"] == "provider" and "Relace" in stop["stop"]["detail"]


def test_the_cost_target_does_not_stop_the_run_it_marks_it(tmp_path):
    cfg, _ = config(tmp_path, cap_usd=0.0001)                                                        # a scripted run costs about 0.00005
    code, rows = run(tmp_path, "--config", str(cfg), "--scripted", "--limit", "40", *BASE)
    assert code == 0 and not (tmp_path / "e7" / "STOP.json").exists() and len(rows) == 40 and spend.target_marker(tmp_path / "e7")["spent"]["spent"] >= 0.0001


def test_the_flags_the_config_decides_are_refused(tmp_path, capsys):
    cfg, _ = config(tmp_path)
    for flag, value in (("--cap", "5"), ("--provider", "X"), ("--start", "10"), ("--max", "10")):
        code, rows = run(tmp_path, "--config", str(cfg), "--scripted", flag, value, *BASE)
        assert code == 2 and rows == [] and "--config decides" in capsys.readouterr().out and not (tmp_path / "e7").exists()


def test_a_run_that_calls_the_model_needs_a_config(tmp_path, capsys):
    code, rows = run(tmp_path, "--limit", "2", *BASE)
    assert code == 2 and "needs --config" in capsys.readouterr().out and rows == []


def test_a_config_without_a_usable_ceiling_or_with_loose_stop_values_is_refused(tmp_path, capsys):
    for bad in ({"cap_usd": 0}, {"cap_usd": None}, {"error_rate": 0.5}, {"cost_factor": 100}):
        cfg, _ = config(tmp_path, **bad)
        assert run(tmp_path, "--config", str(cfg), "--scripted", "--limit", "1", *BASE, out="x")[0] == 2, bad
    assert "refused" in capsys.readouterr().out


def test_every_e7_record_is_a_valid_finished_record_of_the_e6_check(tmp_path):
    cfg, sha = config(tmp_path)
    code, rows = run(tmp_path, "--config", str(cfg), "--scripted", "--limit", "3", *BASE)
    assert code == 0 and len(rows) == 3
    assert all(runcheck.problems(r, sha, answers_kept=False) == [] and runcheck.is_finished(r, sha, answers_kept=False) for r in rows)


# ── the data sha ──

GOOD, BAD = "a" * 64, "b" * 64


@pytest.fixture(autouse=True)
def data_is_set_up(monkeypatch):
    monkeypatch.setattr(E7RUN.datasha, "required_problems", lambda root=None: [])               # the tree the tests run in need not hold the joined vector files


def test_a_run_whose_data_sha_differs_from_the_expected_one_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(E7RUN.datasha, "data_sha", lambda: GOOD)
    cfg, _ = config(tmp_path)
    code, rows = run(tmp_path, "--config", str(cfg), "--scripted", "--expected-data-sha", BAD, "--limit", "2", *BASE)
    out = capsys.readouterr().out
    assert code == 2 and rows == [] and "refused" in out and GOOD in out and BAD in out and not (tmp_path / "e7" / "RUN_ID.json").exists()


def test_a_run_that_calls_the_model_needs_the_expected_data_sha(tmp_path, capsys):
    cfg, _ = config(tmp_path)
    code, rows = run(tmp_path, "--config", str(cfg), "--limit", "2", *BASE)                        # no --scripted, no --expected-data-sha
    assert code == 2 and "--expected-data-sha SHA is required" in capsys.readouterr().out and rows == [] and not (tmp_path / "e7" / "RUN_ID.json").exists()


def test_the_right_data_sha_is_accepted_and_recorded_in_the_run_id_the_records_and_the_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(E7RUN.datasha, "data_sha", lambda: GOOD)
    cfg, sha = config(tmp_path)
    code, rows = run(tmp_path, "--config", str(cfg), "--scripted", "--expected-data-sha", GOOD, "--limit", "3", *BASE)
    assert code == 0 and len(rows) == 3
    assert json.loads((tmp_path / "e7" / "RUN_ID.json").read_text())["data_sha"] == GOOD
    assert {r["data_sha"] for r in rows} == {GOOD} and json.loads((tmp_path / "e7" / "DONE.json").read_text())["data_sha"] == GOOD
    assert all(runcheck.is_finished(r, sha, answers_kept=False) for r in rows)


def test_a_scripted_run_without_the_expected_sha_records_none(tmp_path):
    code, rows = run(tmp_path, "--scripted", "--limit", "2", "--start", "2", "--max", "2", *BASE)
    assert code == 0 and all("data_sha" not in r for r in rows) and "data_sha" not in json.loads((tmp_path / "e7" / "RUN_ID.json").read_text())
