"""Planted faults in parts of the engine that no planted fault reached before: the PostgreSQL read pool, the authentication directory, the
enforcement layer, the who-terms of the policy language, and the document service. Each fault is put into a copy of the tree (`src/`, `tests/`,
`eval/`, `workflows/`, `scenarios/`, `pyproject.toml`), never into the tree itself; each patch must match exactly once.

On the clean copy and on each fault: the request grid (`evalkit.run --no-http`, its counts file) on the given workflows when the fault's killer
includes the grid, and pytest on the fault's test files. A fault is KILLED by the grid when it disagrees with the oracle on a workflow where the
clean copy does not, and by the tests when a test fails on its copy and passes on the clean copy. A run that does not complete is never a kill.

    python -m evalkit.system_mutants_rc OUT_DIR [--faults a,b] [--workflows a,b] [--jobs N]

DATABASE_URL, when set, is passed on: tests whose fixtures choose PostgreSQL (and the PostgreSQL pool) then run there too, one test run at a
time (their runs would share one database). The grid is run in memory (DATABASE_URL removed), so its runs share no database and run `--jobs` at once.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PG = "src/docflow/stores/postgres_repository.py"
AUTH = "src/docflow/authentication_directory.py"
ENF = "src/docflow/access_control/enforcement.py"
WHO = "src/docflow/access_control/access_policy_engine/who.py"
HIST = "src/docflow/stores/state_history.py"
READ = "src/docflow/document_service/read.py"
RETRIEVE = "src/docflow/document_service/retrieve.py"

POOL_TESTS = ["tests/test_repository.py", "tests/test_staff_change_completes_approval.py"]
AUTH_TESTS = ["tests/test_authentication_directory.py", "tests/test_interface_api.py", "tests/test_interface_api_http.py", "tests/test_interface_api_documented_behaviour.py"]
SERVICE_TESTS = ["tests/test_get_returns_the_opened_text.py", "tests/test_document_service.py", "tests/test_document_service_synthetic.py", "tests/test_read_paths.py", "tests/test_retrieve.py"]
WHO_TESTS = ["tests/test_who_terms_act.py", "tests/test_access_control.py", "tests/test_language_reference.py", "tests/test_people_who_move.py", "tests/test_guards_and_majority.py"]

# (name, area of the code, file, old, new, grid?, test files); the areas: the read pool, the authentication directory, enforcement, who-terms, the document service
RC_MUTANTS = [
    # the read pool: with a pool, the visible-document condition of a search statement is folded away, as the filter-cost measurement does
    ("pool_reads_drop_the_visible_filter", "read pool", PG,
     "        return f\"(TRUE OR {clause})\" if self.repo.fold_visible_filter else clause\n",
     "        return f\"(TRUE OR {clause})\" if self.repo.fold_visible_filter or self.repo._pool is not None else clause\n", False, POOL_TESTS),
    # the read pool: a thread inside a transaction reads on a pooled connection, so it does not see what it has written and not yet committed
    ("pool_read_inside_transaction_misses_own_writes", "read pool", PG,
     "        if self._pool is None or (self._tx_depth and self._tx_owner == threading.get_ident()):\n",
     "        if self._pool is None:\n", False, POOL_TESTS),
    # the authentication directory: revoking a token leaves the person's session in place
    ("revoked_person_token_still_accepted", "authentication directory", AUTH,
     "            self._sessions.pop(_hash(token), None)\n",
     "", False, AUTH_TESTS),
    # the authentication directory: a host's (agent's) credential is accepted on a person's route, as the person named by the source
    ("host_token_accepted_on_a_person_route", "authentication directory", AUTH,
     "        entry = self._lookup(self._sessions, token)\n",
     "        entry = self._lookup(self._sessions, token) or self._lookup(self._sources, token)\n", False, AUTH_TESTS),
    # enforcement: a named version is not compared with the version the person opens: the opened version is returned for any version asked
    ("open_ignores_the_version_asked", "enforcement", ENF,
     "        if opened is None or (version is not None and version != opened):\n",
     "        if opened is None:\n", True, SERVICE_TESTS),
    # enforcement: the listing ignores the workspace it is asked for
    ("listing_ignores_the_workspace", "enforcement", ENF,
     "            if workspace is None or doc.workspace == workspace:\n",
     "            if True:\n", True, SERVICE_TESTS),
    # who-terms: `unit` covers anyone who has a unit
    ("unit_term_matches_any_unit", "who-terms", WHO,
     "            return person.unit is not None and person.unit == ctx.unit\n",
     "            return person.unit is not None\n", True, WHO_TESTS),
    # who-terms: `public` covers a person with no role also when acting
    ("public_term_covers_people_acting", "who-terms", WHO,
     "            return mode == \"access\" and person.role is None\n",
     "            return person.role is None\n", True, WHO_TESTS),
    # who-terms: `assigned` covers everyone ever chosen under a name, the former holders of the slot included
    ("assigned_term_keeps_former_holders", "who-terms", HIST,
     "        return {e[1]: tuple(e[2]) for e in self.entries if e[0] == \"assigned\"}\n",
     "        return {n: tuple(dict.fromkeys(p for e in self.entries if e[0] == \"assigned\" and e[1] == n for p in e[2])) for n in dict.fromkeys(e[1] for e in self.entries if e[0] == \"assigned\")}\n",
     True, WHO_TESTS),
    # the document service: a keyword search ranks the newest version of every visible document, not the version the person may find
    ("search_finds_the_newest_version", "document service", RETRIEVE,
     "for score, p in corpus.search(query, visible, limit)]\n",
     "for score, p in corpus.search(query, {d: access.world.documents[d].timeline.version for d in visible}, limit)]\n", True, SERVICE_TESTS),
    # the document service: getting a document returns the text of its newest version under the version the person opens
    ("get_returns_the_newest_text", "document service", READ,
     "\"passages\": corpus.passages_of(doc_id, opened)}\n",
     "\"passages\": corpus.passages_of(doc_id, access.world.documents[doc_id].timeline.version)}\n", True, SERVICE_TESTS),
]

COPY = ("src", "tests", "eval", "workflows", "scenarios")
TOP_FILES = ("pyproject.toml", "workflow.schema.json")  # files at the top of the tree that tests read
WORKFLOWS = ["card1_policy_analysis_simple", "card2_policy_analysis_individual", "policy_analysis_team_single", "policy_analysis_other_unit_single",
             "card5_policy_analysis_sensitive", "knowledge_asset", "card7_official_document", "regulation_single"]


def fault_names() -> list[str]:
    return [m[0] for m in RC_MUTANTS]


def apply(name: str, dest: Path) -> None:
    for n, _area, rel, old, new, _grid, _tests in RC_MUTANTS:
        if n == name:
            f = dest / rel
            text = f.read_text(encoding="utf-8")
            if text.count(old) != 1:
                raise SystemExit(f"{name}: the patch matches {text.count(old)} times in {rel}, not once")
            f.write_text(text.replace(old, new), encoding="utf-8")
            return
    raise KeyError(name)


def _copy(dest: Path, name: str | None) -> None:
    for p in COPY:
        if (ROOT / p).exists():
            shutil.copytree(ROOT / p, dest / p, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    for f in TOP_FILES:
        if (ROOT / f).exists():
            shutil.copy(ROOT / f, dest / f)
    if name:
        apply(name, dest)


def run_grid(workflow: str, name: str | None) -> dict:
    """The grid's disagreements on `workflow` (its counts file), in memory, on a copy with the fault."""
    with tempfile.TemporaryDirectory() as d:
        _copy(Path(d), name)
        env = {k: v for k, v in os.environ.items() if k != "DATABASE_URL"}
        env.update(PYTHONPATH=f"{d}/src:{d}/eval", PYTHONDONTWRITEBYTECODE="1", STATEGATE_PATHS_CACHE="off")
        counts = Path(d) / "counts.json"
        try:
            out = subprocess.run([sys.executable, "-m", "evalkit.run", workflow, "--brief", "--no-http", "--counts", str(counts)], cwd=d, env=env,
                                 capture_output=True, text=True, timeout=1800)
        except subprocess.TimeoutExpired:
            return {"complete": False, "why": "timed out after 1800 s"}
        if out.returncode != 0 or not counts.exists():
            return {"complete": False, "why": (out.stderr.strip().splitlines() or [f"exit {out.returncode}"])[-1][:200]}
        c = json.loads(counts.read_text())
        return {"complete": True, "disagreements": c["disagreements"], "requests": c["requests"], "line": (out.stdout.strip().splitlines() or [""])[0][:300]}


def run_tests(tests: list[str], name: str | None, timeout: int = 1800) -> dict:
    """pytest on `tests` in a copy with the fault: the counts and the failing tests."""
    with tempfile.TemporaryDirectory() as d:
        _copy(Path(d), name)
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
    return {"complete": code in (0, 1) and bool(counts) and "error" not in "".join(counts), "exit": code, "summary": summary, "counts": counts, "failed": failed}


def main(argv: list[str]) -> None:
    args = list(argv)
    opts = {"--faults": None, "--workflows": None, "--jobs": "1"}
    for k in opts:
        if k in args:
            i = args.index(k)
            opts[k] = args[i + 1]
            del args[i:i + 2]
    out_dir = Path(args[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    faults = opts["--faults"].split(",") if opts["--faults"] else fault_names()
    workflows = opts["--workflows"].split(",") if opts["--workflows"] else WORKFLOWS
    spec = {m[0]: m for m in RC_MUTANTS}
    grid_faults = [f for f in faults if spec[f][5]]
    test_sets = sorted({tuple(spec[f][6]) for f in faults})
    pool = ThreadPoolExecutor(max_workers=int(opts["--jobs"]))  # the grid: in memory, its runs share nothing
    one = ThreadPoolExecutor(max_workers=1)  # the tests one at a time: with DATABASE_URL their runs would share one database
    clean_grid = {wf: pool.submit(run_grid, wf, None) for wf in (workflows if grid_faults else [])}
    clean_tests = {ts: one.submit(run_tests, list(ts), None) for ts in test_sets}
    grid = {(f, wf): pool.submit(run_grid, wf, f) for f in grid_faults for wf in workflows}
    tests = {f: one.submit(run_tests, list(spec[f][6]), f) for f in faults}
    res = {"tool": "evalkit.system_mutants_rc", "commit": (ROOT / "COMMIT").read_text().splitlines()[0] if (ROOT / "COMMIT").exists() else None,
           "postgres_for_tests": bool(os.environ.get("DATABASE_URL")), "workflows": workflows,
           "clean": {"grid": {wf: f.result() for wf, f in clean_grid.items()}, "tests": {" ".join(ts): f.result() for ts, f in clean_tests.items()}}, "rows": []}
    for wf, r in res["clean"]["grid"].items():
        print(f"clean grid {wf}: {r.get('disagreements', r.get('why'))}", flush=True)
    for ts, r in res["clean"]["tests"].items():
        print(f"clean tests {ts}: {r.get('summary') or r.get('why')}", flush=True)
    for f in faults:
        _n, area, _rel, _o, _w, has_grid, tfiles = spec[f]
        g = {wf: grid[(f, wf)].result() for wf in workflows} if has_grid else {}
        t = tests[f].result()
        ct = res["clean"]["tests"][" ".join(tfiles)]
        grid_kills = [wf for wf, r in g.items() if r.get("complete") and r["disagreements"] > 0 and res["clean"]["grid"][wf].get("disagreements") == 0]
        test_kills = sorted(set(t.get("failed", [])) - set(ct.get("failed", []))) if t.get("complete") and ct.get("complete") else []
        failed_run = any(not r.get("complete") for r in g.values()) or not t.get("complete")
        killed_by = (["grid"] if grid_kills else []) + (["tests"] if test_kills else [])
        verdict = ("killed" if not failed_run else "killed_with_crash") if killed_by else ("crashed" if failed_run else "survived")
        row = {"fault": f, "area": area, "verdict": verdict, "killed_by": killed_by, "grid_killed_on": grid_kills,
               "grid": {wf: r.get("disagreements", r.get("why")) for wf, r in g.items()}, "tests_killing": test_kills, "tests_summary": t.get("summary") or t.get("why")}
        res["rows"].append(row)
        print(f"{area}: {f} -> {verdict}" + (f" by {'+'.join(killed_by)}" if killed_by else "") + (f"; grid on {len(grid_kills)}/{len(workflows)}" if has_grid else "")
              + (f"; {len(test_kills)} tests, first {test_kills[0]}" if test_kills else "") + f"; tests: {row['tests_summary']}", flush=True)
        (out_dir / "rc_faults.json").write_text(json.dumps(res, indent=1, default=str))
    pool.shutdown()
    one.shutdown()
    (out_dir / "rc_faults.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
