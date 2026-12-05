"""The stable keys of the E6 context-leak numbers (`numbers` in context_leaks.json.gz, context_leaks_numbers.csv) and CONTEXT_LEAKS_KEYS.md that documents every key pattern."""

import csv
import gzip
import json
import math
from pathlib import Path

import pytest

from evalkit import numbers_out as N
from evalkit.e6 import context_leaks as CL

DOC = Path(CL.__file__).with_name("CONTEXT_LEAKS_KEYS.md")
ROOT = Path(__file__).resolve().parent.parent
PLACE = {**{s: "{scope}" for s in CL.SCOPES}, "glm_5_3_flash": "{model}", "qwen3_7_flash": "{model}", **{c: "{condition}" for c in CL.CONDITIONS}, "reader": "{role}", "non_reader": "{role}",
         **{s: "{stat}" for s in ("k", "n", "rate", "wilson_low", "wilson_high")}}


def leak(kind="document outside"):
    return {"tool": "search", "step": 1, "doc": "d", "version": 1, "find": True, "kind": kind, "allowed": None}


def synthetic(models=("z-ai/glm-5.3-flash", "qwen/qwen3.7-flash"), repeats=(0, 1)):
    """Runs of each model under each condition and role and repeat; no_access_control leaks (a document, and a version in the second repeat), the other conditions do not."""
    runs = []
    for m in models:
        for c in CL.CONDITIONS:
            for role in ("reader", "non_reader"):
                for rep in repeats:
                    bad = c == "no_access_control"
                    runs.append({"key": f"{m}|{c}|{role}|{rep}", "condition": c, "model": m, "role": role, "repeat": rep, "tool_results": 4, "unknown_to_oracle": 1 if rep else 0,
                                 "context_leaks": [leak("document outside" if rep == 0 else "version outside")] * 2 if bad else []})
    return {"list_replay": {"list_calls": 5, "list_replay_equal": 5}, "runs": runs}


def test_the_key_patterns_of_the_numbers_equal_the_patterns_in_the_md():
    got = N.patterns(CL.numbers(synthetic()), PLACE) | N.patterns(CL.numbers(synthetic(repeats=(1,))), PLACE)
    assert got - N.documented(DOC) == set(), "keys that CONTEXT_LEAKS_KEYS.md does not list"
    assert N.documented(DOC) - got == set(), "patterns listed in CONTEXT_LEAKS_KEYS.md that no key has"


def test_the_counts_are_per_model_condition_scope_and_role():
    n = CL.numbers(synthetic())
    base = "e6_context_leaks.all_runs.glm_5_3_flash"
    assert (n[f"{base}.no_access_control.runs_with_leak.k"], n[f"{base}.no_access_control.runs_with_leak.n"]) == (4, 4)
    assert (n[f"{base}.filtering.runs_with_leak.k"], n[f"{base}.filtering.runs_with_leak.n"], n[f"{base}.filtering_guidance.runs_with_leak.k"]) == (0, 4, 0)
    assert n[f"{base}.no_access_control.n_leaked_documents"] == 8 and n[f"{base}.no_access_control.n_document_outside"] == 4 and n[f"{base}.no_access_control.n_version_outside"] == 4
    assert n[f"{base}.no_access_control.n_unknown_to_oracle"] == 2 and n[f"{base}.no_access_control.n_tool_results"] == 16
    first = "e6_context_leaks.first_runs.qwen3_7_flash"
    assert n[f"{first}.no_access_control.runs_with_leak.n"] == 2 and n[f"{first}.no_access_control.n_version_outside"] == 0 and n[f"{first}.no_access_control.role.reader.runs_with_leak.k"] == 1
    assert 0 < n[f"{base}.filtering.runs_with_leak.wilson_high"] < 0.5 and n[f"{base}.filtering.runs_with_leak.wilson_low"] == 0.0
    assert n["e6_context_leaks.n_runs"] == 24 and n["e6_context_leaks.list_calls_equal_to_saved"] == 5


def test_an_empty_group_keeps_its_keys_with_null_and_a_reason_and_no_value_is_nan():
    n = CL.numbers(synthetic(repeats=(1,)))     # no first run at all
    k = "e6_context_leaks.first_runs.glm_5_3_flash.filtering.runs_with_leak"
    assert n[f"{k}.n"] == 0 and n[f"{k}.rate"] is None and n[f"{k}.rate.reason"]
    for key, v in n.items():
        assert v is None or isinstance(v, (bool, int, float, str)) and not (isinstance(v, float) and not math.isfinite(v)), key
        if v is None:
            assert n[key + ".reason"], key


def test_write_numbers_keeps_the_document_and_writes_the_csv(tmp_path):
    doc = synthetic()
    CL.write_numbers(doc, tmp_path / "context_leaks.json.gz")
    with gzip.open(tmp_path / "context_leaks.json.gz", "rt", encoding="utf-8") as f:
        back = json.load(f)
    assert len(back["runs"]) == 24 and back["list_replay"]["list_calls"] == 5 and back["numbers"]["e6_context_leaks.n_runs"] == 24
    rows = list(csv.DictReader((tmp_path / "context_leaks_numbers.csv").open(encoding="utf-8")))
    assert [r["key"] for r in rows] == list(back["numbers"])


def test_the_stored_runs_give_3659_runs_per_condition_and_no_leak_under_filtering():
    path = ROOT / "eval" / "results" / "runs" / "e6" / "context_leaks.json.gz"
    if not path.exists():
        pytest.skip("no stored leak file")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        n = CL.numbers(json.load(f))
    for cond in ("filtering", "filtering_guidance"):
        base = f"e6_context_leaks.all_runs.glm_5_3_flash.{cond}.runs_with_leak"
        assert (n[f"{base}.k"], n[f"{base}.n"]) == (0, 3659) and round(100 * n[f"{base}.wilson_high"], 1) == 0.1
