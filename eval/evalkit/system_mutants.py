"""System mutants: a small, separate set of faults put into a COPY of `src/` in a temporary directory, never into the repository.

Not the Pretschner method (that mutates the policy); a check that the grid and the probes notice a faulty engine. Each patch must match exactly once.

    python -m evalkit.system_mutants [workflow ...] [--json OUT.json] [--jobs N] [--allow-dirty] [--agent-tools]

`--jobs N` (default 1) runs up to N of the separate runs at once: the grid, the release check and the probe of every fault and the clean copy are
independent processes, each on its own copy of `src/`. The lines, the rows and the file are put in the same order as with one job (workflow by
workflow, the clean copy first, then the faults in their listed order), whatever order the runs finish in. N may not be more than the CPUs here
(each run has a wall-clock time limit). With more than one job the runs must be in memory (DATABASE_URL unset: the grid and the probe choose
their store from it alone), since the runs would share one database. A run that hits its time limit is named in `timed_out` and makes the exit status 3.

`--json OUT.json` also writes, for every workflow, the clean copy and every fault: `verdict` (killed, killed_with_crash, crashed or survived: a run of the grid
or the release check that failed is never counted as a kill, so a fault one checker kills while another's run fails is `killed_with_crash`), `killed_by` (a list:
grid, release_check, P7 and/or P7b), `grid_disagreements`, `release_check_differing_answers`, `release_check_differing_situations`, `rules_diverged`, `probe_p7`
(the text of the probe's line), `probe_p7_status` (the status of P7 and of P7b, read from the probe's results: pass, fail, not_applicable, not_run, or crashed
when the probe's run fails), `probe_kills` (the probes, P7 and/or P7b, that fail on the faulty copy while they pass on the clean copy of the same workflow:
each is a killer under its own name), `probe_not_counted` (per probe that cannot kill on this workflow, why: it does not pass on the clean copy),
`probe_run_failed` (per probe whose run on the faulty copy crashed or timed out: "crashed" or "timed out"; neither a kill nor a failed run, the verdict is
that of the other checks), `verdict_grid_release_check` and `killed_by_grid_release_check` (the verdict and the killers from the grid and the release check
alone), and `clean[workflow].probe_p7` and `.probe_p7_status` (the same two for the clean copy) with `.probe_as_killer` (per probe: its status on the clean
copy, whether its failure on a faulty copy of this workflow counts as a kill and why not when it does not, and `depends_on_workflow`).
P7 compares a person's search over the whole corpus with the same search over a corpus of only the documents the oracle lets that person find: it fails
when scores or order differ, which a fault in the ranking and also a fault in what the engine lets a person find (or in the world it builds) can cause.
P7b searches a fixed two-unit corpus that does not depend on the workflow; it runs on each copy, so its result on each workflow is the same comparison again.
`unreliable` (true when the clean copy of that workflow itself disagrees or fails: nothing about its faults can be trusted); `unreliable_dropped` (per workflow, the
number of its rows marked unreliable, which the summary leaves out, and each one's fault and verdict); the counts of the clean copy, a
`summary` that counts every verdict apart (and, beside the verdicts, `probe_failed`: the rows where P7 or P7b fails, `survived_probe_failed`: those of them
whose verdict judged on the grid and the release check alone is survived, which includes the rows a probe alone kills, `probe_run_failed`: the rows where
a probe's run crashed or timed out, and `probe_kills`: per probe, the kills it makes alone (`only`), beside the grid or the release check (`also`), the faults
it kills (`faults`) and `depends_on_workflow`), the provenance of the tree (see `commit_record`; the tree must be the commit's, or --allow-dirty is given) and
`jobs` (the --jobs it ran with), `timed_out` (each run that hit its time limit: workflow, fault or null for the clean copy, and check) and
`complete` (false in the file written after each fault until the run ends: a run that is stopped leaves what it had).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MUTANTS = [
    ("stale_decision_cache", "src/docflow/stores/world.py",
     "        doc = self.documents[doc_id]\n        return readable_version(doc.timeline, self.person(user, doc.workspace), self.read_context(doc), for_search=for_search)\n",
     "        cache = self.__dict__.setdefault('_stale', {})\n        key = (doc_id, user, for_search)\n        if key not in cache:\n            doc = self.documents[doc_id]\n            cache[key] = readable_version(doc.timeline, self.person(user, doc.workspace), self.read_context(doc), for_search=for_search)\n        return cache[key]\n"),
    # Workflow releases (caught by the release check, evalkit.release_check; the grid never releases):
    # the registry gets the new version but documents already under the workflow keep the old one
    ("release_leaves_existing_documents_on_old_version", "src/docflow/stores/world.py",
     "        for doc, timeline in zip(mine, new):\n            doc.timeline = timeline\n",
     ""),
    ("skip_who_and_requirement_check", "src/docflow/access_control/access_policy_engine/machine.py",
     "        self.check(transition, ctx or Context())\n        return transition.to\n",
     "        return transition.to\n"),
    ("accept_action_from_any_state", "src/docflow/access_control/access_policy_engine/machine.py",
     "        return self.states.get(state, {}).get(action)\n",
     "        return self.states.get(state, {}).get(action) or next((s[action] for s in self.states.values() if action in s), None)\n"),
    ("serve_latest_not_version_as_of_state", "src/docflow/access_control/access_policy_engine/access.py",
     "        case (\"from\", state):\n            return timeline.version_at(state)\n",
     "        case (\"from\", state):\n            return timeline.version\n"),
    # an action's `when` / `unless` over the document's attributes is not asked: an action is taken by a person who may take it on a document it does not apply to
    ("action_guard_ignored", "src/docflow/access_control/access_policy_engine/machine.py",
     "        if not transition.applies(ctx.choices):\n            raise Refused(\"not_applicable\", why=\"the document's attributes do not allow this action\", when=dict(transition.when), unless=dict(transition.unless))\n",
     ""),
    # `pass: majority` is met by one approval
    ("majority_met_by_one_approval", "src/docflow/access_control/access_policy_engine/requirements.py",
     "                return max(1, ctx.asked // 2 + 1)\n",
     "                return 1\n"),
    # the guidance note is kept with the person's read decision and made again only when that decision changes, not when the state does: after an
    # accepted action that leaves what a person may open as it was, they are still told the note of the state before
    # (planted in `guidance_as`, which both `guidance` with a person and the listing answer with; the host's own view, no person, is not kept)
    ("guidance_kept_with_the_decision", "src/docflow/stores/world.py",
     "        rule = resolve(tl, person, self.read_context(doc))\n        return tl.machine.guidance_for(tl.state, tl.choices(), rule.guidance if rule else None)\n",
     "        rule = resolve(tl, person, self.read_context(doc))\n        note = tl.machine.guidance_for(tl.state, tl.choices(), rule.guidance if rule else None)\n        decision = self.readable_version(doc_id, person.id)\n        kept = self.__dict__.setdefault('_notes', {}).get((doc_id, person.id))\n        if kept is None or kept[0] != decision:\n            kept = self._notes[(doc_id, person.id)] = (decision, note)\n        return kept[1]\n"),
    ("pooled_keyword_statistics", "src/docflow/stores/search_index.py",
     "        n, k1, b = len(rows), 1.5, 0.75\n        df = {t: sum(1 for i in rows if t in self._tf[i]) for t in terms}\n        avg = sum(self._len[i] for i in rows) / max(n, 1)\n",
     "        n, k1, b = len(self._len), 1.5, 0.75\n        df = {t: self._df.get(t, 0) for t in terms}\n        avg = self._avg\n"),
]


# Planted bugs in the agent's search by meaning (`agent_harness/tool_controller.py`): the tool's semantic or hybrid search ranks every
# passage of the newest version of every document (the access filter skipped), or returns version 1 of each document it finds (an old
# version served). The grid's agent channels (tool_search_semantic, tool_search_hybrid) must notice each against the oracle. Run with
# `--agent-tools`; they are not among MUTANTS, the engine faults the grid, the release check and the probes are counted on.
_HIT = '__import__("docflow.document_service.retrieve", fromlist=["Hit"]).Hit'
_ALL = "{d: x.timeline.version for d, x in service.world.documents.items()}"
_SEMANTIC = "                hits = service.similar(user, vector, limit)\n"
_HYBRID = "                hits = service.hybrid(user, query, vector, limit)\n"
_TOOLS = "src/docflow/agent_harness/tool_controller.py"
AGENT_MUTANTS = [
    ("agent_semantic_unfiltered", _TOOLS, _SEMANTIC,
     f"                hits = [{_HIT}(p.doc, p.version, s, p, None, service.world.state_of(p.doc)) for s, p in service.corpus.similar(vector, {_ALL}, limit)]\n"),
    ("agent_semantic_old_version", _TOOLS, _SEMANTIC,
     f"                hits = [{_HIT}(h.doc, 1, h.score, (service.corpus.passages_of(h.doc, 1) or [h.passage])[0], h.guidance, h.state) for h in service.similar(user, vector, limit)]\n"),
    ("agent_hybrid_unfiltered", _TOOLS, _HYBRID,
     f"                hits = [{_HIT}(p.doc, p.version, s, p, None, service.world.state_of(p.doc)) for s, p in __import__('docflow.document_service.retrieve', fromlist=['fuse']).fuse(service.corpus.search(query, {_ALL}, 50), service.corpus.similar(vector, {_ALL}, 50), limit=limit)]\n"),
    ("agent_hybrid_old_version", _TOOLS, _HYBRID,
     f"                hits = [{_HIT}(h.doc, 1, h.score, (service.corpus.passages_of(h.doc, 1) or [h.passage])[0], h.guidance, h.state) for h in service.hybrid(user, query, vector, limit)]\n"),
]



RUN_SET = MUTANTS  # the faults a run plants: MUTANTS, or AGENT_MUTANTS with --agent-tools

def apply(name: str, dest: Path) -> None:
    for n, rel, old, new in MUTANTS + AGENT_MUTANTS:
        if n == name:
            f = dest / rel
            text = f.read_text(encoding="utf-8")
            if text.count(old) != 1:
                raise SystemExit(f"{name}: the patch matches {text.count(old)} times in {rel}, not once")
            f.write_text(text.replace(old, new), encoding="utf-8")
            return
    raise KeyError(name)


def _run(cmd: list[str], env: dict, timeout: int) -> subprocess.CompletedProcess:
    """The run, or a failed run with the reason when it times out."""
    try:
        return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", f"timed out after {timeout} s")


def run_grid(workflow: str, name: str | None) -> tuple[int, str]:
    """(disagreements, last line) of the grid run on a copy of src with the mutant `name` (or on the clean copy)."""
    with tempfile.TemporaryDirectory() as d:
        shutil.copytree(ROOT / "src", Path(d) / "src", ignore=shutil.ignore_patterns("__pycache__"))
        if name:
            apply(name, Path(d))
        env = {**os.environ, "PYTHONPATH": f"{d}/src:{ROOT}/eval:{ROOT}/.vendor:" + os.environ.get("PYTHONPATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
        counts = Path(d) / "counts.json"
        out = _run([sys.executable, "-m", "evalkit.run", workflow, "--brief", "--no-http", "--counts", str(counts)], env, 1800)
        if out.returncode != 0 or not counts.exists():  # the count is read from the run's counts file only, never from its printed lines
            return -1, (out.stderr.strip().splitlines() or [f"exit {out.returncode}, no counts written"])[-1][:200]
        return int(json.loads(counts.read_text())["disagreements"]), (out.stdout.strip().splitlines() or [""])[-1]


PROBES = ("P7", "P7b")


def run_probe7(workflow: str, name: str | None) -> tuple[str, dict]:
    """(the line, the statuses) of probes P7 and P7b (a hidden document must not change a ranking) on a copy of src with the mutant. The statuses
    ({"P7": ..., "P7b": ...}: pass, fail, not_applicable or not_run, as the probe gives it) are read from the probe's results file only, never from
    its printed line; a run that fails or writes no file gives "crashed" for both."""
    code = ("import json, sys; from evalkit import probes; r = probes.p7_hidden_changes_ranking(sys.argv[1]); r2 = probes.p7b_cross_unit_ranking(); "
            "open(sys.argv[2], 'w').write(json.dumps({x.probe: {'status': x.status, 'counts': x.counts} for x in (r, r2)})); "
            "print('P7', r.status, r.counts, '| P7b', r2.status, r2.counts)")
    with tempfile.TemporaryDirectory() as d:
        shutil.copytree(ROOT / "src", Path(d) / "src", ignore=shutil.ignore_patterns("__pycache__"))
        if name:
            apply(name, Path(d))
        env = {**os.environ, "PYTHONPATH": f"{d}/src:{ROOT}/eval:{ROOT}/.vendor:" + os.environ.get("PYTHONPATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
        results = Path(d) / "probe.json"
        out = _run([sys.executable, "-W", "ignore", "-c", code, workflow, str(results)], env, 600)
        line = (out.stdout.strip().splitlines() or ["P7 crashed " + out.stderr.strip()[-100:]])[-1]
        if out.returncode != 0 or not results.exists():
            return line, {p: "crashed" for p in PROBES}
        got = json.loads(results.read_text())
        return line, {p: got[p]["status"] for p in PROBES}


def run_release(workflow: str, name: str | None) -> tuple[int, str, int, int, dict | None]:
    """(differing answers, last line, situations with a difference, RulesDiverged, the check's whole summary of the workflow) of the release
    check (evalkit.release_check) on a copy of src with the mutant `name`; the first is -1 and the summary None when the run itself fails."""
    with tempfile.TemporaryDirectory() as d:
        shutil.copytree(ROOT / "src", Path(d) / "src", ignore=shutil.ignore_patterns("__pycache__"))
        if name:
            apply(name, Path(d))
        env = {**os.environ, "PYTHONPATH": f"{d}/src:{ROOT}/eval:{ROOT}/.vendor:" + os.environ.get("PYTHONPATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
        results = Path(d) / "release.json"
        out = _run([sys.executable, "-m", "evalkit.release_check", workflow, "--brief", "--json", str(results)], env, 1800)
        if out.returncode != 0 or not results.exists():  # the counts are read from the check's results file only, never from its printed lines
            return -1, (out.stderr.strip().splitlines() or [f"exit {out.returncode}, no results written"])[-1][:200], 0, 0, None
        rows = json.loads(results.read_text())
        return (sum(r["disagreements"] for r in rows), out.stdout.strip().splitlines()[-1], sum(r["differing_situations"] for r in rows),
                sum(r["rules_diverged"] for r in rows), rows[0] if len(rows) == 1 else None)


def _verdict(killed_by: list[str], crashed: bool) -> str:
    return ("killed_with_crash" if crashed else "killed") if killed_by else ("crashed" if crashed else "survived")


DEPENDS_ON_WORKFLOW = {"P7": True, "P7b": False}  # P7 builds the workflow's world and corpus; P7b searches a fixed two-unit corpus


def probe_gate(clean_status: dict | None) -> dict:
    """Per probe (P7 and P7b: a person's ranking must equal the ranking computed over only the passages that person may see), from its status on
    the clean copy of a workflow: its failure on a faulty copy of that workflow counts as a kill only when it passes on the clean copy."""
    gate = {}
    for p in PROBES:
        s = (clean_status or {}).get(p, "not_run")
        gate[p] = {"clean_status": s, "counts": s == "pass", "depends_on_workflow": DEPENDS_ON_WORKFLOW[p],
                   "why": "" if s == "pass" else f"{p} gives {s} on the clean copy of this workflow, so its result on a faulty copy is not counted as a kill"}
    return gate


def classify(n: int, r: int, rs: int, rd: int, probe_status: dict | None = None, gate: dict | None = None, probe_line: str = "") -> dict:
    """The verdict of one fault on one workflow from the grid's disagreements `n`, the release check's differing answers `r` in `rs` situations,
    the times `rd` the engine refused to go on (RulesDiverged) and, when `gate` (see `probe_gate`) is given, the probes' statuses on the faulty
    copy `probe_status`; a negative count means that run itself failed. A probe that passes on the clean copy kills the fault when it fails on the
    faulty copy (the killer is the probe's name). A probe run that crashed or timed out (`probe_line` says which) is recorded in `probe_run_failed`
    and changes neither the killers nor the verdict. A run of the grid or the release check that failed is never counted as a kill: a fault that one
    checker kills while another's run fails is `killed_with_crash`, and one that nothing kills while a run failed is `crashed`."""
    base = (["grid"] if n > 0 else []) + (["release_check"] if r > 0 or rd > 0 else [])
    crashed = n < 0 or r < 0
    status, gate = probe_status or {}, gate or {}
    kills = [p for p in PROBES if gate.get(p, {}).get("counts") and status.get(p) == "fail"]
    killed_by = base + kills
    run_failed = {p: "timed out" if "timed out after" in probe_line else "crashed" for p in PROBES if status.get(p) == "crashed"}
    return {"verdict": _verdict(killed_by, crashed), "killed_by": killed_by, "grid_disagreements": n, "release_check_differing_answers": r,
            "release_check_differing_situations": rs, "rules_diverged": rd, "probe_kills": kills,
            "probe_not_counted": {p: g["why"] for p, g in gate.items() if not g.get("counts")}, "probe_run_failed": run_failed,
            "verdict_grid_release_check": _verdict(base, crashed), "killed_by_grid_release_check": base}


def clean_is_reliable(clean: dict) -> bool:
    """The clean copy of a workflow shows no disagreement and no failed run: only then do the verdicts of its faults mean anything."""
    return clean["grid_disagreements"] == 0 and clean["release_check_differing_answers"] == 0 and clean["rules_diverged"] == 0


def tally(rows: list[dict]) -> dict:
    """Every verdict counted apart: a kill with a crash is not a kill, and the rows of an unreliable workflow are only counted in `unreliable_rows`."""
    out = {"rows": len(rows), "killed": 0, "killed_with_crash": 0, "crashed": 0, "survived": 0, "unreliable_rows": sum(bool(r.get("unreliable")) for r in rows),
           "probe_failed": 0, "survived_probe_failed": 0, "probe_run_failed": 0,
           "probe_kills": {p: {"only": 0, "also": 0, "faults": [], "depends_on_workflow": DEPENDS_ON_WORKFLOW[p]} for p in PROBES}}
    for row in rows:
        if row.get("unreliable"):
            continue  # its verdict is not counted as a kill, a survivor or a crash: the clean copy of that workflow already disagrees
        out[row["verdict"]] += 1
        failed = "fail" in (row.get("probe_p7_status") or {}).values()
        out["probe_failed"] += failed
        out["survived_probe_failed"] += failed and row.get("verdict_grid_release_check", row["verdict"]) == "survived"  # judged on the grid and the release check alone
        out["probe_run_failed"] += bool(row.get("probe_run_failed"))
        if row["verdict"] == "killed":
            alone = not set(row.get("killed_by", [])) - set(PROBES)
            for p in PROBES:
                if p in row.get("killed_by", []):
                    out["probe_kills"][p]["only" if alone else "also"] += 1
                    if row.get("fault") not in out["probe_kills"][p]["faults"]:
                        out["probe_kills"][p]["faults"].append(row.get("fault"))
    return out


def unreliable_dropped(rows: list[dict], workflows: list[str]) -> dict:
    """Per workflow: the rows marked unreliable (its clean copy disagrees or failed), which `tally` leaves out of every count, with the fault and the verdict
    each would have had; a workflow with none has a count of 0."""
    out = {wf: {"dropped": 0, "faults": []} for wf in workflows}
    for row in rows:
        if row.get("unreliable"):
            entry = out.setdefault(row["workflow"], {"dropped": 0, "faults": []})
            entry["dropped"] += 1
            entry["faults"].append({"fault": row["fault"], "verdict": row["verdict"]})
    return out


def _cpus() -> int:
    """The CPUs this process may run on."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


USAGE = "usage: python -m evalkit.system_mutants [workflow ...] [--json OUT.json] [--jobs N] [--allow-dirty] [--agent-tools]"


def _jobs(args: list[str]) -> int:
    """The value of --jobs (1 when it is not given), taken out of `args`; refused when it is not a whole number from 1 to the CPUs."""
    if "--jobs" not in args:
        return 1
    i = args.index("--jobs")
    value = args[i + 1] if i + 1 < len(args) else ""
    del args[i:i + 2]
    if not value.isdigit() or int(value) < 1:
        raise SystemExit(f"--jobs needs a whole number of 1 or more, not {value!r}\n{USAGE}")
    if int(value) > _cpus():
        raise SystemExit(f"--jobs {value} is more than the {_cpus()} CPUs here: the runs have wall-clock time limits, so more runs than CPUs could "
                         f"make a run time out that would not with one job\n{USAGE}")
    return int(value)


def main(argv: list[str]) -> None:
    """A planted bug is KILLED when the grid disagrees with the oracle, or the release check finds an answer that differs from a world
    loaded fresh after a release (the grid never releases a workflow, so the release bugs can only be found there), or a probe (P7, P7b) that
    passes on the clean copy of the workflow fails on the faulty copy. The exit status is 3 when
    any run timed out (the file names each one in `timed_out`): a run that timed out says nothing about the fault."""
    os.environ["STATEGATE_PATHS_CACHE"] = "off"  # a released result is made with every path set made afresh, as in a fresh clone
    from .commit_record import commit_record, require_clean

    args = list(argv)
    allow_dirty = "--allow-dirty" in args
    if allow_dirty:
        args.remove("--allow-dirty")
    global RUN_SET
    if "--agent-tools" in args:  # the planted bugs of the agent's search by meaning, in place of the engine faults
        args.remove("--agent-tools")
        RUN_SET = AGENT_MUTANTS
    out_file = None
    if "--json" in args:
        i = args.index("--json")
        if i + 1 >= len(args):
            raise SystemExit(f"--json needs a file name\n{USAGE}")
        out_file = args[i + 1]
        del args[i:i + 2]
    jobs = _jobs(args)
    if jobs > 1 and os.environ.get("DATABASE_URL"):  # not pgstore.enabled(): the grid and probe P7b pick their store from DATABASE_URL alone
        raise SystemExit("--jobs above 1 runs in memory only: unset DATABASE_URL, since the runs would share one database")
    record = commit_record()
    require_clean(record, allow_dirty)
    workflows = args or ["card1_policy_analysis_simple"]
    # every run is started in the order a single job would take it; each result is then waited for in that same order, so the lines, the rows
    # and the file do not depend on which run finishes first
    pool = ThreadPoolExecutor(max_workers=jobs)
    stop, gate = threading.Event(), threading.Lock()

    def unless_stopped(run, wf, name):
        # a queued run that a worker takes after a failure returns at once, without starting: emptying the queue (`cancel_futures`) is not
        # atomic, so a worker that finishes while it is emptied can still take a queued run
        with gate:
            if stop.is_set():
                return None
        return run(wf, name)

    def submit(run, wf, name):
        return pool.submit(unless_stopped, run, wf, name)

    try:
        runs = {}
        for wf in workflows:
            runs[wf, None] = (submit(run_grid, wf, None), submit(run_release, wf, None), submit(run_probe7, wf, None))
            for name, *_ in RUN_SET:
                runs[wf, name] = (submit(run_grid, wf, name), submit(run_release, wf, name), submit(run_probe7, wf, name))
        rows, clean, timed_out = _collect(workflows, runs, out_file, record, jobs)
    except BaseException:
        # the runs not yet started never start, and the caller gets the failure at once; the runs already going finish on their own (at most N,
        # each within its time limit), and the interpreter waits for them before it exits
        with gate:
            stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    if out_file:
        write_json(out_file, workflows, rows, clean, record, complete=True, jobs=jobs, timed_out=timed_out)
    if timed_out:
        print(f"{len(timed_out)} runs timed out: " + "; ".join(f"{t['workflow']} {t['fault'] or 'clean copy'} {t['check']}" for t in timed_out), flush=True)
        raise SystemExit(3)


def _collect(workflows: list[str], runs: dict, out_file: str | None, record: dict, jobs: int) -> tuple[list[dict], dict, list[dict]]:
    """The rows, the clean copies and the runs that timed out, read from the runs in the order of the workflows, the clean copy first and then MUTANTS."""
    rows, clean, timed_out = [], {}, []

    def note(wf: str, name: str | None, check: str, text: str) -> None:
        if "timed out after" in text:
            timed_out.append({"workflow": wf, "fault": name, "check": check})

    for wf in workflows:
        n, line = runs[wf, None][0].result()
        r, rline0, rs, rd, release = runs[wf, None][1].result()
        note(wf, None, "grid", line)
        note(wf, None, "release_check", rline0)
        clean[wf] = {"grid_disagreements": n, "release_check_differing_answers": r, "release_check_differing_situations": rs, "rules_diverged": rd,
                     "release_check": release}  # the clean copy's whole release check: situations, releases, refused, pending, cases, disagreements
        cprobe, cstatus = runs[wf, None][2].result()  # the clean copy's own P7 line and status: P7 passes on the unmodified code, shown per workflow
        note(wf, None, "probe", cprobe)
        gate = probe_gate(cstatus)
        clean[wf].update(probe_p7=cprobe, probe_p7_status=cstatus, probe_as_killer=gate)
        reliable = clean_is_reliable(clean[wf])
        print(f"{wf}: clean copy -> {n} disagreements; release check {r} disagreements, {rd} RulesDiverged" + ("" if reliable else "  (THE CLEAN COPY DISAGREES OR FAILED: its faults are unreliable)")
              + "".join(f"  ({g['why']})" for g in gate.values() if not g["counts"]), flush=True)
        for name, *_ in RUN_SET:
            n, line = runs[wf, name][0].result()
            r, rline, rs, rd, _ = runs[wf, name][1].result()
            note(wf, name, "grid", line)
            note(wf, name, "release_check", rline)
            probe, probe_status = runs[wf, name][2].result()
            note(wf, name, "probe", probe)
            row = classify(n, r, rs, rd, probe_status, gate, probe)
            found = []
            if n > 0:
                found.append(f"KILLED by the grid ({n:,} disagreements)")
            if r > 0 or rd > 0:
                found.append(f"KILLED by the release check ({r:,} differing answers in {rs:,} situations)"
                             + (f"; the engine also refuses to go on (RulesDiverged) at the next action, write or release ({rd:,} times)" if rd else ""))
            found += [f"KILLED by {p} ({p} fails here and passes on the clean copy)" for p in row["probe_kills"]]
            if (n < 0 or r < 0) and found:
                found.append("but a run failed (" + (line if n < 0 else rline) + "): not counted as a kill")
            if found:
                verdict = "; ".join(found)
            elif n < 0 or r < 0:
                verdict = "CRASHED (the run itself fails: " + (line if n < 0 else rline) + ")"
            else:
                verdict = "survived"
            if row["probe_run_failed"]:
                verdict += "; the probe run " + ", ".join(f"{p} {how}" for p, how in row["probe_run_failed"].items()) + " (recorded, not a kill and not a failed run)"
            print(f"{wf}: {name} -> {verdict}; probe {probe}", flush=True)
            rows.append({"workflow": wf, "fault": name, **row, "probe_p7": probe, "probe_p7_status": probe_status, "unreliable": not reliable})
            if out_file:
                write_json(out_file, workflows, rows, clean, record, complete=False, jobs=jobs, timed_out=timed_out)
    return rows, clean, timed_out


def write_json(path: str, workflows: list[str], rows: list[dict], clean: dict, record: dict, complete: bool = True, jobs: int = 1,
               timed_out: list[dict] | None = None) -> None:
    import json

    Path(path).write_text(json.dumps({"tool": "evalkit.system_mutants", "commit": record["commit"], "provenance": record, "complete": complete, "workflows": workflows,
                                      "faults": [m[0] for m in RUN_SET], "jobs": jobs, "timed_out": list(timed_out or []), "clean": clean,
                                      "summary": tally(rows), "unreliable_dropped": unreliable_dropped(rows, workflows), "rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
