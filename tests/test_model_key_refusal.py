"""A run that calls the model, with its configuration and every other argument right, is refused at start when OPENROUTER_API_KEY is not set:
the E6 runner and the E7 run give the same refusal before any world is loaded or any worker starts (no worker waits on a key it cannot read)."""

import json
from pathlib import Path

import pytest

from evalkit.e6 import runner
from evalkit.e7 import run as E7RUN

ROOT = Path(__file__).resolve().parents[1]
REFUSAL = "OPENROUTER_API_KEY is not set: a run that calls the model needs it in the environment"


def not_reached(*a, **k):
    raise AssertionError("the run went on to load the worlds")


def test_the_e6_runner_with_the_stored_configuration_refuses_without_a_key(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("evalkit.retrieval_utility.setup", not_reached)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(json.loads((ROOT / "eval/results/runs/e6/plan.json").read_text())[:3]))
    with pytest.raises(SystemExit) as e:
        runner.main(["--plan", str(plan), "--out", str(tmp_path / "out"), "--config", str(ROOT / "eval/results/runs/e6/config.json")])
    assert e.value.code == 2 and REFUSAL in capsys.readouterr().out and not (tmp_path / "out" / "RUN_ID.json").exists()


def test_the_e7_run_with_its_configuration_refuses_without_a_key(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(E7RUN, "Shared", not_reached)
    monkeypatch.setattr(E7RUN.datasha, "required_problems", lambda root=None: [])        # the data checks pass: the key is the one thing missing
    monkeypatch.setattr(E7RUN.datasha, "data_sha", lambda: "a" * 64)
    with pytest.raises(SystemExit) as e:
        E7RUN.main(["--out", str(tmp_path / "e7"), "--config", str(ROOT / "eval/evalkit/e7/e7_config.example.json"), "--expected-data-sha", "a" * 64,
                    "--max-cap", "5", "--count-spend-in", "none"])
    assert e.value.code == 2 and REFUSAL in capsys.readouterr().out and not (tmp_path / "e7" / "RUN_ID.json").exists()
