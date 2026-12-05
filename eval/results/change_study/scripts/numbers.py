"""The change study's numbers under stable dotted keys (see `KEYS.md`).

Usage:  python3 scripts/numbers.py <change_study dir> out/numbers.json out/numbers.csv

Reads, under the change-study folder, the outputs of `drive.sh` (`results/`: the replay comparisons `<TAG>.m1.json`, the table
checks `<TAG>.table.json`, the edits `<TAG>.diff` and the logs `results/logs/`) and of the C1 grid comparison
(`out/c1_grid_compare.txt`), and writes one flat object (`numbers.json`) and the same keys as key,value rows (`numbers.csv`).
Whether a change is equal and a control detected or showing a difference is decided by `drive.sh`'s own rule. If a file is
missing, a log line is not found, or two replay comparisons of one workflow give different numbers of histories for a walk set,
nothing is written and the script exits with an error.
"""

from __future__ import annotations

import csv
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

CHANGES = [f"C{i}" for i in range(15)]
TABLE_CHANGES = ["C2", "C5", "C12"]  # changes with a table of expected answers; C12 (a new file) has only its table
REPLAY_CHANGES = [t for t in CHANGES if t != "C12"]
CONTROLS_EXPECTED_RULES = ["N4_c3_wrong_note", "N6_c11_all_levels", "N7_c14_pass3", "W1", "W2"]
CONTROLS_EXPECTED_TABLE = ["W3", "W4", "T1_notetaker", "T2_participants"]
CONTROLS_NO_EXPECTED = ["P1_version", "N1_create_by", "N2_create_assign", "N3_choose", "N5_committee_size"]
CONTROLS = CONTROLS_EXPECTED_RULES + CONTROLS_EXPECTED_TABLE + CONTROLS_NO_EXPECTED
WALKS = {"standard": "", "coverage": ".coverage"}
OUTCOMES = ("direct", "after_replay", "not_reachable", "not_observable")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _line(text: str, pattern: str, where: str) -> re.Match:
    m = re.search(pattern, text, re.M)
    if not m:
        raise ValueError(f"{where}: no line matching {pattern!r}")
    return m


def edit_lines(diff: Path) -> tuple[int, int]:
    """Lines added and removed, counted as `drive.sh` counts them (`grep -c '^+[^+]'`, `grep -c '^-[^-]'`)."""
    lines = diff.read_text(encoding="utf-8").splitlines()
    return (sum(1 for x in lines if re.match(r"^\+[^+]", x)), sum(1 for x in lines if re.match(r"^-[^-]", x)))


def answer_key(answer: str) -> str:
    """`to:approved|evd:...` -> `to_approved`: the head of the answer of a part given again."""
    return answer.split("|")[0].replace(":", "_")


def replay_numbers(p: str, d: dict) -> dict:
    """Keys of one replay comparison (`<TAG>[.coverage].m1.json`) under prefix `p`."""
    out = {f"{p}.histories": d["distinct_histories"], f"{p}.differences": d["differences"],
           f"{p}.edited_terms_never_exercised": len(d["edited_terms_never_exercised"]),
           f"{p}.check_rows": sum(1 for r in d["rows"] if r["what"].startswith("check:")),
           f"{p}.walks_raised": d["walks_raised"], f"{p}.max_version": max(h["version"] for h in d["histories"].values() if "version" in h)}
    for k in OUTCOMES:
        out[f"{p}.compared_as.{k}"] = d["histories_compared"][k]
    c = d.get("check")
    if c is not None:
        out.update({f"{p}.status": c["status"], f"{p}.expected_rows": c["expected_rows"], f"{p}.measured_rows": c["measured_rows"],
                    f"{p}.unexpected_rows": c["unexpected_n"], f"{p}.missing_rows": c["missing_n"],
                    f"{p}.rules": len(c["histories_per_rule"]),
                    f"{p}.not_reachable_rows": c["not_reachable_n"], f"{p}.rows_checked_by_replay": c["rows_checked_by_replay"],
                    f"{p}.rows_declared_unreachable": c["rows_declared_unreachable"], f"{p}.not_observable_rows": c["not_observable_n"],
                    f"{p}.replay_mismatches": c["replay_mismatches_n"], f"{p}.roles_not_told_apart": len(c["undistinguished"])})
        for i, n in enumerate(c["histories_per_rule"]):
            out[f"{p}.histories_per_rule.{i}"] = n
    answers = Counter(answer_key(h["replay"]["answer"]) for h in d["histories"].values() if h.get("compared_as") == "not_reachable")
    for a, n in answers.items():
        out[f"{p}.not_reachable_answer.{a}"] = n
    return out


def table_numbers(p: str, t: dict) -> dict:
    return {f"{p}.table.equal": t["equal"], f"{p}.table.mismatches": t["mismatches"], f"{p}.table.histories": t["distinct_histories"],
            f"{p}.table.flags": len(t["flags"]), f"{p}.table.flags_text": "; ".join(t["flags"])}


def numbers(cs: Path) -> dict:
    res = cs / "results"
    out: dict = {}
    histories: dict = {}  # (walks, workflow) -> {count: [tags]}
    for tag in CHANGES:
        a, r = edit_lines(res / f"{tag}.diff")
        out[f"change.{tag}.edit_lines_added"], out[f"change.{tag}.edit_lines_removed"] = a, r
    sizes = [out[f"change.{t}.edit_lines_added"] + out[f"change.{t}.edit_lines_removed"] for t in REPLAY_CHANGES]
    out["changes.edit_lines_min"], out["changes.edit_lines_max"] = min(sizes), max(sizes)
    out["changes.new_file_lines"] = out["change.C12.edit_lines_added"]
    out["changes.total"] = len(CHANGES)
    out["changes.by_replay"] = len(REPLAY_CHANGES)
    out["changes.by_replay_and_table"] = len([t for t in TABLE_CHANGES if t in REPLAY_CHANGES])
    out["changes.by_table_only"] = len([t for t in TABLE_CHANGES if t not in REPLAY_CHANGES])
    edited = set()
    for walks, sfx in WALKS.items():
        equal = 0
        for tag in CHANGES:
            p = f"change.{tag}.{walks}"
            ok = True
            if tag in REPLAY_CHANGES:
                d = _json(res / f"{tag}{sfx}.m1.json")
                if d["walks"] != walks:
                    raise ValueError(f"{tag}{sfx}.m1.json holds the {d['walks']} walks")
                out.update(replay_numbers(p, d))
                ok = d["check"]["status"] == "equal"
                histories.setdefault((walks, d["workflow"]), {}).setdefault(d["distinct_histories"], []).append(tag)
                edited.add(d["workflow"])
            if tag in TABLE_CHANGES:
                t = _json(res / f"{tag}{sfx}.table.json")
                out.update(table_numbers(p, t))
                ok = ok and t["equal"]
                if tag not in REPLAY_CHANGES:  # the new file: its own walks
                    histories.setdefault((walks, t["workflow"]), {}).setdefault(t["distinct_histories"], []).append(tag)
            out[f"{p}.equal"] = ok
            equal += ok
            log = (res / "logs" / f"{tag}{sfx}.log").read_text(encoding="utf-8")
            where = f"logs/{tag}{sfx}.log"
            out[f"{p}.validator"] = _line(log, r"^validator: (\S+)", where).group(1)
            out[f"{p}.src_lines_differing"] = int(_line(log, r"^src lines differing from base: (\d+)$", where).group(1))
            out[f"{p}.log_result"] = _line(log, r"^changes equal: (\d+/\d+)$", where).group(1)
        out[f"changes.{walks}.equal"] = equal
        out[f"changes.{walks}.src_lines_differing_max"] = max(out[f"change.{t}.{walks}.src_lines_differing"] for t in CHANGES)
        detected = shown = 0
        for ctag in CONTROLS:
            p = f"control.{ctag}.{walks}"
            if ctag in CONTROLS_EXPECTED_TABLE:
                t = _json(res / f"{ctag}{sfx}.table.json")
                out.update(table_numbers(p, t))
                hit = not t["equal"]
            else:
                d = _json(res / f"{ctag}{sfx}.m1.json")
                out[f"{p}.differences"] = d["differences"]
                c = d.get("check")
                if ctag in CONTROLS_EXPECTED_RULES:
                    if c is None:
                        raise ValueError(f"{ctag}{sfx}.m1.json: a control with expected rules has no check")
                    out[f"{p}.unexpected_rows"], out[f"{p}.missing_rows"] = c["unexpected_n"], c["missing_n"]
                    hit = c["status"] == "unequal"  # not tested does not count as detected
                else:
                    if c is not None:
                        raise ValueError(f"{ctag}{sfx}.m1.json: a control without an expected change has a check")
                    hit = d["differences"] > 0
            if ctag in CONTROLS_NO_EXPECTED:
                out[f"{p}.shown"] = hit
                shown += hit
            else:
                out[f"{p}.detected"] = hit
                detected += hit
        out[f"controls.{walks}.detected"], out[f"controls.{walks}.with_expected"] = detected, len(CONTROLS) - len(CONTROLS_NO_EXPECTED)
        out[f"controls.{walks}.shown"], out[f"controls.{walks}.without_expected"] = shown, len(CONTROLS_NO_EXPECTED)
        clog = (res / "logs" / f"controls{sfx}.log").read_text(encoding="utf-8")
        out[f"controls.{walks}.log_result"] = _line(clog, r"^controls detected: (\d+/\d+; differences shown: \d+/\d+)$", f"logs/controls{sfx}.log").group(1)
    out["changes.workflows_edited"] = len(edited)
    for (walks, workflow), counts in sorted(histories.items()):
        if len(counts) != 1:
            raise ValueError(f"the changes of {workflow} give different numbers of {walks} histories: {counts}")
        out[f"walk_histories.{walks}.{workflow}"] = next(iter(counts))
    grid = (cs / "out" / "c1_grid_compare.txt").read_text(encoding="utf-8")
    m = _line(grid, r"^requests (\d+) (\d+) keys only in one (\d+)$", "out/c1_grid_compare.txt")
    out["c1_grid.requests_original"], out["c1_grid.requests_c1"], out["c1_grid.keys_only_in_one"] = map(int, m.groups())
    for kind in ("read", "action", "create"):
        m = _line(grid, rf"^{kind} requests (\d+) changed (\d+)$", "out/c1_grid_compare.txt")
        out[f"c1_grid.{kind}_requests"], out[f"c1_grid.{kind}_changed"] = map(int, m.groups())
    return dict(sorted(out.items()))


def as_csv(nums: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["key", "value"])
    for k, v in nums.items():
        w.writerow([k, json.dumps(v) if isinstance(v, bool) else v])
    return buf.getvalue()


def main(argv: list[str]) -> None:
    nums = numbers(Path(argv[0]))
    Path(argv[1]).write_text(json.dumps(nums, indent=1) + "\n", encoding="utf-8")
    Path(argv[2]).write_text(as_csv(nums), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
