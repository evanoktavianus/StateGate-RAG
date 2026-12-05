"""Planted faults in the approval code of the engine bundle: how the people asked and the parts given are counted after a staff change
(`requirements.count_parts`), the floor of `all`, the refusal of a repeated vote once the requirement is met, the completion of an action after a
staff change (`Timeline.complete_after_staff_change`, `World._after_staff_change`), and the number asked kept from the round's first part, and a
requirement met while the action's `by` covers nobody now.

Each fault is put into a copy of a bundle tree (its `src/`, `tests/`, `eval/`, `workflows/`, `scenarios/` and `pyproject.toml`), never into the
tree itself; each patch must match exactly once. On the clean copy and on each fault, pytest runs the given test files; a fault is KILLED when a
test fails on its copy and passes on the clean copy; a test run that does not complete is never a kill.

    python -m evalkit.system_mutants_bundle BUNDLE_TREE OUT_DIR [--faults a,b] [--timeout S] -- TEST_FILE ...

DATABASE_URL, when set, is passed on: the tests then also run on PostgreSQL (their own fixtures choose the stores).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REQ = "src/docflow/access_control/access_policy_engine/requirements.py"
HISTORY = "src/docflow/stores/state_history.py"
WORLD = "src/docflow/stores/world.py"
MACHINE = "src/docflow/access_control/access_policy_engine/machine.py"

BUNDLE_MUTANTS = [
    # the people asked are those `by` covers now, without those who voted and have since moved (the rule before the bundle)
    ("asked_from_covered_now_only", REQ,
     "    return list(earlier), len(set(covered) | set(earlier))\n",
     "    return list(earlier), len(set(covered))\n"),
    # `all` has no floor: with nobody asked any more, no part meets it
    ("all_met_by_no_part", REQ,
     "                return max(1, ctx.asked)  # never met with no part given, even when nobody is asked any more\n",
     "                return ctx.asked  # never met with no part given, even when nobody is asked any more\n"),
    # the same vote again is refused only while it would leave the document where it is: once the requirement is met, a repeated vote moves it
    ("repeated_vote_accepted_once_met", HISTORY,
     "        if counting and who is not None and who in earlier:  # the same part again is refused, also when the requirement is met\n",
     "        if counting and who is not None and who in earlier and to == self.state:  # the same part again is refused, also when the requirement is met\n"),
    # the completion after a staff change is recorded without the people whose parts met it
    ("completion_recorded_without_voters", HISTORY,
     "        return self._append((\"completed\", action, people, STAFF_CHANGE))._moved(self.state, transition.to), action, None\n",
     "        return self._append((\"completed\", action, (), STAFF_CHANGE))._moved(self.state, transition.to), action, None\n"),
    # the completion after a staff change is stamped as an outside event
    ("completion_stamped_as_event", WORLD,
     "            self._stamp(doc, f\"completed:{STAFF_CHANGE}\")\n",
     "            self._stamp(doc, f\"event:{STAFF_CHANGE}\")\n"),
    # a change of what is known of a person is taken as a staff change only when the id changes (never): the completion never fires
    ("staff_change_not_noticed", WORLD,
     "        if before is not None and before != user:  # a staff change: an approval it completes is made in the same change\n",
     "        if before is not None and before.id != user.id:  # a staff change: an approval it completes is made in the same change\n"),
    # the number of people asked is kept on the history from the round's first part until the document changes state: a person who comes under
    # or leaves `by` during the round does not change it (four patches, one change: the number kept, its use, keeping it with each part, dropping it
    # at a change of state)
    ("approval_count_kept_for_the_round", HISTORY,
     ("    machine: Machine\n    entries: tuple[Entry, ...]\n",
      "        parts, asked = self._count(transition, earlier, ctx) if counting else (list(earlier), None)\n",
      "        return self._evidenced(action, who, transition, ctx)._append((\"given\", action, who))\n",
      "        return self if frm == to else self._append((\"state\", to))\n"),
     ("    machine: Machine\n    entries: tuple[Entry, ...]\n    asked: int | None = None\n",
      "        parts, asked = self._count(transition, earlier, ctx) if counting else (list(earlier), None)\n"
      "        asked = self.asked if counting and self.asked is not None else asked\n",
      "        return replace(self._evidenced(action, who, transition, ctx)._append((\"given\", action, who)), asked=ctx.asked)\n",
      "        return self if frm == to else replace(self._append((\"state\", to)), asked=None)\n")),
    # `by` covering nobody now does not stop the count: the parts of those who voted and have all left are counted against themselves
    ("met_with_nobody_covered", REQ,
     "    if not covered and people_known:\n        return [], 0\n",
     ""),
    # an access rule without `serve` loads again, serving the latest version (the default before the rule was made strict)
    ("rule_without_serve_loads", MACHINE,
     "        if \"serve\" not in rule:\n"
     "            problems.append(f\"{where}: an access rule says which version it serves (`serve`: latest, nothing or {{ from: <state> }}), got none\")\n",
     ""),
    # an action takes input keys it does not declare again (they are ignored)
    ("undeclared_input_accepted", MACHINE,
     "        _declared(transition, ctx)\n",
     ""),
    # a release or rollback of the version in force is accepted again (an unchanged release)
    ("release_of_version_in_force_accepted", WORLD,
     ("            if not first and not approving and sha == current:  # a release (or a rollback) of the version in force changes nothing: refused, nothing is swapped or accepted\n",
      "            if current is not None and report[\"sha256\"] == current:\n"),
     ("            if False:  # a release (or a rollback) of the version in force changes nothing: refused, nothing is swapped or accepted\n",
      "            if False:\n")),
    # an access rule whose `who` is null or an empty list loads again (null is then read as covering everyone)
    ("access_rule_without_who_loads", MACHINE,
     "        if not who:  # null, an empty list, or no term that could be read: such a rule would cover everyone (null) or nobody; it is refused\n"
     "            problems.append(f\"{where}: an access rule names whom it covers (`who`), got {rule['who']!r}\")\n",
     ""),
]

EXPECTED = {
    "asked_from_covered_now_only": "tests/test_staff_change_completes_approval.py (a voter who moved is still asked) and the count_parts unit test",
    "all_met_by_no_part": "tests/test_staff_change_completes_approval.py::test_the_floor_all_and_majority_need_at_least_one_part",
    "repeated_vote_accepted_once_met": "tests/test_staff_change_completes_approval.py (the same vote again is refused also when it would meet the requirement)",
    "completion_recorded_without_voters": "tests/test_staff_change_completes_approval.py (the history entry names the voters; engine and oracle histories equal)",
    "completion_stamped_as_event": "tests/test_staff_change_completes_approval.py, if a test reads who took the completing entries",
    "staff_change_not_noticed": "tests/test_staff_change_completes_approval.py (a staff change completes a met round)",
    "approval_count_kept_for_the_round": "tests/test_staff_change_completes_approval.py (the people asked after a move are counted again)",
    "met_with_nobody_covered": "tests/test_staff_change_completes_approval.py (with every approver gone after a vote nothing is met: test_voters_who_leave_their_position_during_a_round; the count_parts unit test)",
    "rule_without_serve_loads": "tests/test_specification_strict_rules.py (a rule without serve is not a valid workflow; its release is refused)",
    "undeclared_input_accepted": "tests/test_specification_strict_rules.py (an undeclared input key is refused, engine and oracle alike)",
    "release_of_version_in_force_accepted": "tests/test_specification_strict_rules.py (a release or rollback of the version in force is refused, no swap, no accepted entry)",
    "access_rule_without_who_loads": "tests/test_access_rule_who_required.py (a rule whose who is null, empty or unreadable is refused at load)",
}

COPY = ("src", "tests", "eval", "workflows", "scenarios")


def fault_names() -> list[str]:
    return [m[0] for m in BUNDLE_MUTANTS]


def apply(name: str, dest: Path) -> None:
    for n, rel, old, new in BUNDLE_MUTANTS:
        if n == name:
            f = dest / rel
            text = f.read_text(encoding="utf-8")
            olds, news = (old, new) if isinstance(old, tuple) else ((old,), (new,))
            for o, w in zip(olds, news, strict=True):
                if text.count(o) != 1:
                    raise SystemExit(f"{name}: a patch matches {text.count(o)} times in {rel}, not once")
                text = text.replace(o, w)
            f.write_text(text, encoding="utf-8")
            return
    raise KeyError(name)


def copy_tree(tree: Path, dest: Path) -> None:
    for p in COPY:
        if (tree / p).exists():
            shutil.copytree(tree / p, dest / p, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    shutil.copy(tree / "pyproject.toml", dest / "pyproject.toml")


def run_tests(tree: Path, name: str | None, tests: list[str], timeout: int) -> dict:
    """pytest on the test files in a copy of the tree with the fault `name` (None: the clean copy): the counts and the failing tests."""
    with tempfile.TemporaryDirectory() as d:
        copy_tree(tree, Path(d))
        if name:
            apply(name, Path(d))
        env = {**os.environ, "PYTHONPATH": f"{d}/src:{d}/eval", "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            out = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rf", "--tb=no", "-o", "addopts=", *tests],
                                 cwd=d, env=env, capture_output=True, text=True, timeout=timeout)
            text, code = out.stdout + out.stderr, out.returncode
        except subprocess.TimeoutExpired:
            return {"complete": False, "why": f"timed out after {timeout} s"}
    failed = sorted(set(re.findall(r"^FAILED (\S+)", text, re.M)))
    summary = (re.findall(r"^=*\s*(.*(?:passed|failed|error).*?)\s*=*$", text, re.M) or [""])[-1]
    counts = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|skipped|errors?)", summary)}
    return {"complete": code in (0, 1) and bool(counts), "exit": code, "summary": summary, "counts": counts, "failed": failed}


def main(argv: list[str]) -> None:
    if "--" not in argv:
        raise SystemExit(__doc__)
    i = argv.index("--")
    args, tests = argv[:i], argv[i + 1:]
    opts = {"--faults": None, "--timeout": "1800"}
    for k in opts:
        if k in args:
            j = args.index(k)
            opts[k] = args[j + 1]
            del args[j:j + 2]
    tree, out_dir = Path(args[0]), Path(args[1])
    faults = opts["--faults"].split(",") if opts["--faults"] else fault_names()
    out_dir.mkdir(parents=True, exist_ok=True)
    head = (tree / "COMMIT").read_text().splitlines()[0] if (tree / "COMMIT").exists() else None
    res = {"tool": "evalkit.system_mutants_bundle", "bundle_commit": head, "postgres": bool(os.environ.get("DATABASE_URL")), "tests": tests, "rows": []}
    clean = run_tests(tree, None, tests, int(opts["--timeout"]))
    res["clean"] = clean
    print(f"clean copy: {clean.get('summary') or clean.get('why')}", flush=True)
    for name in faults:
        r = run_tests(tree, name, tests, int(opts["--timeout"]))
        new = sorted(set(r.get("failed", [])) - set(clean.get("failed", [])))
        verdict = ("killed" if new else "survived") if r["complete"] and clean["complete"] else "crashed"
        res["rows"].append({"fault": name, "verdict": verdict, "killed_by": new, "expected": EXPECTED[name], **r})
        print(f"{name} -> {verdict}" + (f" by {len(new)} tests, first {new[0]}" if new else "") + f"; {r.get('summary') or r.get('why')}", flush=True)
        (out_dir / "bundle_faults.json").write_text(json.dumps(res, indent=1))
    (out_dir / "bundle_faults.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
