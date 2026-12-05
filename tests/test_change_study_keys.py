"""The reported values of the change study (`eval/results/change_study.json`) and the keys of `eval/results/change_study/KEYS.md`.

- Every value stands under a key of the KEYS.md table: group, subgroup and measure give back the key that `scripts/numbers.py` writes. The one
  value that script does not write is the count of rules no history reaches, the number of zeros among `histories_per_rule`.
- No key of the C1 grid comparison is among them.
- A count of rules no history reaches is within its rules.
"""

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CS = ROOT / "eval" / "results" / "change_study"
REPORTED = ROOT / "eval" / "results" / "change_study.json"
WALKS = {"request-grid walks": "standard", "coverage walks": "coverage"}
DERIVED = "rules_matching_no_history"


def _results() -> dict:
    return json.loads(REPORTED.read_text(encoding="utf-8"))["results"]


def _keys() -> list[tuple[str, object]]:
    """(numbers.py key, value) of every reported value."""
    out = []
    for group, body in _results().items():
        if group == "walk histories":
            out += [(f"walk_histories.{WALKS[w]}.{wf}", v["value"]) for w, per in body.items() for wf, v in per.items()]
            continue
        if group in ("all changes", "all controls"):
            head = "changes" if group == "all changes" else "controls"
        else:
            tag = group.split(" ", 1)[0]
            head = f"change.{tag}" if re.fullmatch(r"C\d+", tag) else f"control.{tag}"
        for k, v in body.items():
            if k in WALKS:
                out += [(f"{head}.{WALKS[k]}.{m}", x["value"]) for m, x in v.items()]
            else:
                out.append((f"{head}.{k}", v["value"]))
    return out


def _patterns() -> list[re.Pattern]:
    text = (CS / "KEYS.md").read_text(encoding="utf-8")
    keys = re.findall(r"^\| `([^`]+)` \|", text, flags=re.M)
    assert len(keys) > 50, "the key table of KEYS.md was not found"
    return [re.compile(re.sub(r"\\\{\w+\\\}", r"[^.]+", re.escape(k)) + r"\Z") for k in keys]


def test_every_reported_value_stands_under_a_key_of_the_table():
    pats = _patterns()
    keys = _keys()
    assert len(keys) > 300
    derived = [k for k, _ in keys if k.endswith("." + DERIVED)]
    assert derived and all(re.fullmatch(r"change\.C\d+\.(standard|coverage)\." + DERIVED, k) for k in derived)
    unknown = [k for k, _ in keys if not k.endswith("." + DERIVED) and not any(p.match(k) for p in pats)]
    assert not unknown, unknown[:10]
    assert len({k for k, _ in keys}) == len(keys), "a key twice"


def test_no_value_of_the_c1_grid_comparison_is_reported():
    assert not [k for k, _ in _keys() if k.startswith("c1_grid") or "grid" in k.split(".")[0]]


def test_a_count_of_rules_no_history_reaches_is_within_its_rules():
    for group, body in _results().items():
        for w, m in body.items():
            if isinstance(m, dict) and DERIVED in m:
                assert m[DERIVED]["of"] == m["rules"]["value"] and 0 <= m[DERIVED]["value"] <= m["rules"]["value"], (group, w)
