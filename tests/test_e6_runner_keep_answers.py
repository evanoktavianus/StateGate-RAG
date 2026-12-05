"""`keep_answers` is a setting of the configuration; the runner refuses to start without it."""

import json
from pathlib import Path

import pytest

from evalkit.e6 import runner

EXAMPLE = Path(__file__).resolve().parents[1] / "eval/evalkit/e6/e6_config.example.json"


def config_file(tmp_path, **over):
    config = json.loads(EXAMPLE.read_text())
    config.pop("keep_answers", None)
    config.update(over)
    p = tmp_path / "c.json"
    p.write_text(json.dumps(config))
    return p


def run_main(tmp_path, monkeypatch, *extra, **over):
    def not_reached():
        raise AssertionError("the runner went on to load the worlds")

    monkeypatch.setattr("evalkit.retrieval_utility.setup", not_reached)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([{"key": "k", "model": "m"}]))
    runner.main(["--plan", str(plan), "--out", str(tmp_path / "out"), "--config", str(config_file(tmp_path, **over)), *extra])


def test_the_configuration_decides_keep_answers(tmp_path):
    assert runner.apply_config({"scripted": False}, config_file(tmp_path, keep_answers=True))["keep_answers"] is True
    assert runner.apply_config({"scripted": False}, config_file(tmp_path, keep_answers=False))["keep_answers"] is False
    assert runner.apply_config({"scripted": False}, config_file(tmp_path))["keep_answers"] is False         # a missing key is not true


@pytest.mark.parametrize("over", [{}, {"keep_answers": False}])
def test_the_runner_refuses_to_start_without_keep_answers(tmp_path, monkeypatch, capsys, over):
    with pytest.raises(SystemExit) as e:
        run_main(tmp_path, monkeypatch, **over)
    assert e.value.code == 2 and "keep_answers" in capsys.readouterr().out
    assert not (tmp_path / "out" / "results.jsonl").exists()


def test_the_flag_must_agree_with_the_configuration(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit) as e:
        run_main(tmp_path, monkeypatch, "--keep-answers", keep_answers=False)
    assert e.value.code == 2 and "agree" in capsys.readouterr().out


def test_records_carry_the_answer_when_keep_answers_is_true(tmp_path):
    from evalkit import utility
    world, corpus, oracle, spec = utility.build("knowledge_asset", 8)
    person = next(p for p in sorted(spec.people) if 0 < sum(od.access(p) is not None for od in oracle.values()) < len(oracle))
    runs = [{"key": "q|filtering|r|m", "qid": "q", "kind": "content", "workflow": "knowledge_asset", "state": "x", "regulation": False, "condition": "filtering", "role": "r", "model": "m",
             "question": "Berapa kode referensi dokumen itu?", "user": person, "category": "c"}]
    cfg = {"out": str(tmp_path), "scripted": True, "workers": 2, "threads": 2, "cap": 10, "start": 4, "max": 4, "models": ["m"], "ramp_seconds": 1000, "monitor_seconds": 0.05, "keep_answers": True}
    runner.Runner(runs, tmp_path, cfg, lambda: {"knowledge_asset": (world, corpus)}).run()
    row = json.loads((tmp_path / "results.jsonl").read_text().splitlines()[0])
    assert row["answer"] and "Maaf" in row["answer"]
