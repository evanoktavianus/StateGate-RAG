"""The configuration template is read the same way by the runner and the run checks (`runcheck`)."""

from pathlib import Path

from evalkit.e6 import runcheck, runner

EXAMPLE = Path(__file__).resolve().parents[1] / "eval/evalkit/e6/e6_config.example.json"


def test_the_template_has_no_value_left_to_be_set():
    config, _ = runcheck.load_config(EXAMPLE)
    assert not [k for k, v in config["models"].items() if str(v["provider"]).startswith("TO_BE_SET")]


def test_the_template_ramps_from_300_to_1000_by_100_every_30_seconds():
    cfg = runner.apply_config({"scripted": False}, EXAMPLE)
    assert (cfg["start"], cfg["ramp_step"], cfg["max"], cfg["ramp_seconds"], cfg["attempts"], cfg["refusal_attempts"]) == (300, 100, 1000, 30, 3, 6)


def test_the_template_sha_ignores_the_cap_and_the_concurrency_and_notes_it():
    import json
    config, sha = runcheck.load_config(EXAMPLE)
    assert runcheck.config_sha({**config, "cap_usd": 99, "cap_slices": {"runner": 1, "nostate": 1, "judges": {"muse": 1, "glm": 1}}, "concurrency": {"start": 1, "step": 1, "max": 1, "seconds": 1}}) == sha
    assert runcheck.config_sha({**config, "step_limit": 9}) != sha and runcheck.config_sha({**config, "judges": {}}) != sha
    assert "without cap_usd, cap_slices and concurrency" in config["_config_sha"]
