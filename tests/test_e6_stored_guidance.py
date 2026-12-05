"""The guidance section of eval/results/e6.json holds the values of the stored analysis.json."""

import json
from pathlib import Path

from evalkit.e6 import guidance_analysis as A

RESULTS = Path(__file__).resolve().parents[1] / "eval" / "results"
ANALYSIS = RESULTS / "runs" / "e6" / "guidance" / "analysis" / "analysis.json"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_stored_guidance_section_equals_the_analysis():
    stored, agents = load(RESULTS / "e6.json")["results"], load(ANALYSIS)["agents"]
    for model, block in agents.items():
        assert set(stored[model]) == {"all runs", "guidance"}
        assert stored[model]["guidance"] == block


def test_writing_the_section_again_changes_nothing(tmp_path):
    copy = tmp_path / "e6.json"
    copy.write_bytes((RESULTS / "e6.json").read_bytes())
    assert A.main(["stored", "--analysis", str(ANALYSIS), "--stored", str(copy)]) == 0
    assert load(copy) == load(RESULTS / "e6.json")


def test_the_judges_reply_counts_are_those_of_the_call_logs(tmp_path):
    copy = tmp_path / "e6.json"
    copy.write_bytes((RESULTS / "e6.json").read_bytes())
    judges = [m["model"] for m in load(copy)["models"] if m["role"].startswith("judge ")]
    for n, model in enumerate(judges):
        rows = [{"model": model, "returned_model": model, "provider": "A"}] * (n + 2) + [{"model": model, "returned_model": model, "provider": "B"}, {"model": model, "returned_model": ""}]
        (tmp_path / "calls").mkdir(exist_ok=True)
        (tmp_path / "calls" / f"judge-{n}-1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert A.main(["stored", "--analysis", str(ANALYSIS), "--stored", str(copy), "--judge-calls", str(tmp_path / "calls")]) == 0
    got = [(m["replies"], m["replies_by_provider"]) for m in load(copy)["models"] if m["role"].startswith("judge ")]
    assert got == [(3, "A 2; B 1"), (4, "A 3; B 1")]
