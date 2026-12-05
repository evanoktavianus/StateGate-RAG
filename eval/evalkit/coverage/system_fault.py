"""The planted engine faults, run on the person-move sets of the coverage package.

    python -m evalkit.coverage.system_fault [--faults a,b|all] [--workflows w1,w2|all] [--workers N] [--out DIR] [--walks DIR] [--shard I/N] [--expect-src DIGEST]
    python -m evalkit.coverage.system_fault merge --out DIR [--faults a,b|all] [--workflows w1,w2|all] [--expect-src DIGEST]
    python -m evalkit.coverage.system_fault digest --commit SHA [--repo DIR]

A job is one (workflow, fault) pair, or one (workflow, clean copy) pair, the control. A job makes a copy of `src` in a temporary directory, puts the fault in it
(`evalkit.system_mutants.apply`: the patch must match exactly once), and runs `evalkit.coverage.final --only moves` for the workflow in a subprocess whose
PYTHONPATH puts the copy first, on the in-memory store, on walk files made once with the unchanged engine. The job writes `DIR/jobs/<workflow>__<fault or clean>.json`: the
disagreements with the oracle, the steps the oracle accepts and the engine refuses, the requests, the sets, the errors, the seconds, and where the engine was imported from.

`merge` joins the jobs: a fault is KILLED on the moves sets when its run has a request that differs from the oracle or a step the engine refuses that the oracle accepts, while
the control of the same workflow has neither; SURVIVED when the run is complete and has none; CRASHED when a set of its run failed, is missing or has another number of requests
than the control (never counted as a kill); CONTROL DISAGREES or CONTROL CRASHED when the control itself is not clean (nothing about the faults of that workflow counts).
`merge` refuses a missing, repeated or unexpected job. With `--shard I/N` a run takes the jobs I, I+N, I+2N ... of the sorted list of jobs, so the jobs can be split over machines.
Output: `system_fault.json` and `system_fault.md` in DIR.

The source digest names the engine the jobs ran on: a hash over the pairs (path, git blob sha1) of every file under `src`, in path order. `digest --commit SHA`, run in a git
checkout, prints the digest of the commit from `git ls-tree`; the digest of a copy on disk is made from the same blob hashes, so the two agree when the files agree. Give the
digest of the commit to every job run and to the merge (`--expect-src`): a job stops when the `src` it copies differs from it, and the merge refuses when the clean copy does.
The digest is never taken from the machine that runs the jobs. The merge also requires one digest for the clean copies, a digest for every fault copy that differs from it (a
patch that left the copy as it was is refused), one code hash and one walk hash for all jobs, and one commit.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .. import system_mutants
from ..commit_record import commit_record
from ..paths import WORKFLOWS
from . import provenance, walkfile
from .suite import build_sets

ROOT = Path(__file__).resolve().parents[3]
CLEAN = "clean"
KIND = "moves"


def fault_names() -> list[str]:
    return [m[0] for m in system_mutants.MUTANTS]


def job_list(workflows: list[str], faults: list[str]) -> list[tuple[str, str]]:
    """Every (workflow, fault) pair and the control (workflow, `clean`) of each workflow, sorted."""
    return sorted((w, f) for w in workflows for f in [CLEAN, *faults])


def shard(jobs: list, i: int, n: int) -> list:
    """The jobs I, I+N, I+2N ... of the list (shard I of N)."""
    if not 0 <= i < n:
        raise ValueError(f"shard {i}/{n}")
    return jobs[i::n]


def _blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _digest(pairs: list[tuple[str, str]]) -> str:
    h = hashlib.sha256()
    for path, blob in sorted(pairs):
        h.update(path.encode() + b"\0" + blob.encode() + b"\n")
    return h.hexdigest()


def src_digest(src_dir: Path) -> str:
    """The source digest of a directory on disk (its files are named `src/...`): the git blob sha1 of each file, `__pycache__` and compiled files left out."""
    src_dir = Path(src_dir)
    return _digest([("src/" + q.relative_to(src_dir).as_posix(), _blob_sha1(q.read_bytes()))
                    for q in src_dir.rglob("*") if q.is_file() and "__pycache__" not in q.parts and q.suffix != ".pyc"])


def src_digest_from_git(commit: str, repo: Path = ROOT) -> str:
    """The source digest of the files under `src` at a commit, from `git ls-tree` of the repository `repo`."""
    out = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", "-z", commit, "--", "src"], capture_output=True, check=True).stdout
    pairs = []
    for entry in out.split(b"\0"):
        if entry:
            meta, path = entry.split(b"\t", 1)
            pairs.append((path.decode(), meta.split()[2].decode()))
    if not pairs:
        raise ValueError(f"no files under src at {commit}")
    return _digest(pairs)


def make_copy(dest: Path, fault: str, src: Path | None = None) -> None:
    """A copy of `src` (the repository's) in `dest`, with the fault in it unless `fault` is `clean`. The patch of a fault must match exactly once."""
    shutil.copytree(src or ROOT / "src", dest / "src", ignore=shutil.ignore_patterns("__pycache__"))
    if fault != CLEAN:
        system_mutants.apply(fault, dest)


def environment(copy: Path) -> dict:
    return {**os.environ, "PYTHONPATH": f"{copy}/src:{ROOT}/eval:{ROOT}/.vendor:" + os.environ.get("PYTHONPATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}


def subprocess_runner(cmd: list[str], env: dict, timeout: int) -> tuple[int, str]:
    """(exit code, last lines of the output) of a command; a command that runs out of time is a failed command."""
    try:
        out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
        return out.returncode, "\n".join((out.stdout + out.stderr).strip().splitlines()[-5:])
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout} s"


def tree_commit(root: Path = ROOT) -> str | None:
    """The commit the tree `root` is, or None when that cannot be known. It is the commit of `evalkit.commit_record`: the HEAD of a git checkout whose top level is the tree itself and
    that has no change, or the first line of the COMMIT file of an archive tree whose files are the ones it lists. A tree that merely sits inside another repository (a tarball laid over a
    clone) does not take that repository's HEAD: it is None, as is a tree that is not the commit's."""
    record = commit_record(root)
    return record["commit"] if record.get("dirty") is False else None


def read_sets(sets_dir: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(sets_dir.glob("*.json"))] if sets_dir.exists() else []


def run_job(workflow: str, fault: str, walks_dir: Path, out: Path, workers: int = 4, runner=subprocess_runner, timeout: int = 3000, src: Path | None = None,
            expect_src: str | None = None) -> dict:
    """One job: the counts of the person-move sets of `workflow` on a copy of the engine with `fault`; the file `out/jobs/<workflow>__<fault>.json`.
    With `expect_src` (the source digest of the commit) the job stops when the `src` it copies has another digest."""
    t0 = time.time()
    rows = [r for r in walkfile.verify(Path(walks_dir)) if r["workflow"] == workflow and r["walks"] > 0 and r["set"].startswith("moves:")]
    res = {"workflow": workflow, "fault": fault, "expected_sets": len(rows), "sets": 0, "requests": 0, "disagreements": 0, "step_findings": 0, "errors": [], "exit_code": None,
           "engine_from": None, "copy_sha256": None, "expect_src": expect_src, "code_sha256": provenance.code_hash()["sha256"],
           "walks_sha256": walkfile.manifest_hash(Path(walks_dir)), "commit": tree_commit()}
    if expect_src is not None and src_digest(src or ROOT / "src") != expect_src:
        res["errors"].append("the source tree differs from the expected source digest")
        return _write(out, res, t0)
    with tempfile.TemporaryDirectory() as d:
        copy = Path(d)
        try:
            make_copy(copy, fault, src)
        except (SystemExit, KeyError, OSError) as e:
            res["errors"].append(f"the fault could not be put in: {e}")
            return _write(out, res, t0)
        res["copy_sha256"] = src_digest(copy / "src")
        env = environment(copy)
        code, tail = runner([sys.executable, "-W", "ignore", "-c", "import docflow; print(docflow.__file__)"], env, 120)
        res["engine_from"] = tail.strip().splitlines()[-1] if tail.strip() else None
        if code != 0 or not res["engine_from"] or not str(res["engine_from"]).startswith(str(copy)):
            res["errors"].append(f"the engine is not imported from the copy: {res['engine_from']!r}")
            return _write(out, res, t0)
        run_dir = out / "runs" / f"{workflow}__{fault}"
        shutil.rmtree(run_dir, ignore_errors=True)
        cmd = [sys.executable, "-W", "ignore", "-m", "evalkit.coverage.final", "--out", str(run_dir), "--repo", "memory", "--workers", str(workers), "--workflows", workflow,
               "--only", KIND, "--agree-every", "0", "--walks", str(walks_dir), "--diagnose"]
        res["exit_code"], res["tail"] = runner(cmd, env, timeout)
    sets = read_sets(run_dir / "sets")
    res["sets"] = len(sets)
    res["requests"] = sum(s["requests"] for s in sets)
    res["disagreements"] = sum(s["disagreements"] for s in sets)
    res["step_findings"] = sum(len(s["step_findings"]) for s in sets)
    res["errors"] += [f"{s['set']}: {s['error']}" for s in sets if s.get("error")]
    # what each set found, kept in the job file (the set files themselves would be the bulk of the folder): the requests, the disagreements, and the first step findings and disagreements with
    # their text (`what` says whether the engine refused a recorded step or accepted a step the oracle refuses), so a verdict can be traced
    res["sets_detail"] = [{"set": s.get("set"), "requests": s["requests"], "disagreements": s["disagreements"], "step_findings": len(s["step_findings"]), "first_step_findings": s["step_findings"][:3],
                           "first_disagreements": (s.get("first_disagreements") or [])[:2], "error": s.get("error")} for s in sets]
    shutil.rmtree(run_dir / "sets", ignore_errors=True)
    return _write(out, res, t0)


def _write(out: Path, res: dict, t0: float) -> dict:
    res["seconds"] = round(time.time() - t0, 1)
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    (out / "jobs" / f"{res['workflow']}__{res['fault']}.json").write_text(json.dumps(res, indent=1))
    return res


def verdict(control: dict, job: dict) -> dict:
    """The verdict of one fault on one workflow from its job and the control's: killed, survived, crashed, control disagrees or control crashed."""
    def incomplete(j: dict) -> str | None:
        if j["errors"]:
            return "; ".join(j["errors"])[:200]
        if j["sets"] != j["expected_sets"]:
            return f"{j['sets']} of {j['expected_sets']} sets have a result"
        return None

    for who, j in (("control", control), ("job", job)):
        if not j["expected_sets"]:  # no person-move set with walks for the workflow: the run asked nothing, which is not a run that found nothing
            return {"verdict": "control crashed" if who == "control" else "crashed", "why": "the workflow has no person-move set with walks in the walk files of this run"}
    why = incomplete(control)
    if why:
        return {"verdict": "control crashed", "why": why}
    if control["disagreements"] or control["step_findings"]:
        return {"verdict": "control disagrees", "why": f"{control['disagreements']} requests, {control['step_findings']} steps"}
    why = incomplete(job)
    if why:
        return {"verdict": "crashed", "why": why}
    acted = bool(job["disagreements"] or job["step_findings"])
    if job["requests"] != control["requests"] and not acted:  # fewer or more requests and nothing found: the run did not do what the control did, and says nothing about the fault
        return {"verdict": "crashed", "why": f"{job['requests']} requests, the control has {control['requests']}"}
    # a complete run without an error that has a request differing from the oracle or a step the engine and the oracle decide differently is a kill, also when it asked fewer requests than the control:
    # a walk stops at the step it finds (`Run`: step finding), so the fault's own finding is what makes the count differ
    return {"verdict": "killed" if acted else "survived", "why": f"{job['requests']} requests, the control has {control['requests']}: the walks stopped at the steps found" if acted and job["requests"] != control["requests"] else ""}


def merge(out: Path, workflows: list[str], faults: list[str], expect_src: str | None = None) -> dict:
    """The verdicts of every fault on every workflow, from the jobs in `out/jobs`; refuses a job that is missing, repeated or not part of the run, jobs run with different
    walk files, code or commits, clean copies with different source digests (or other than `expect_src`, when given), and a fault whose copy is the clean copy."""
    expected = {f"{w}__{f}.json" for w, f in job_list(workflows, faults)}
    files = sorted(p.name for p in (out / "jobs").glob("*.json")) if (out / "jobs").exists() else []
    if len(files) != len(set(files)):
        raise ValueError("a job is repeated")
    if set(files) - expected:
        raise ValueError(f"jobs that are not part of this run: {sorted(set(files) - expected)[:3]}")
    if expected - set(files):
        raise ValueError(f"{len(expected - set(files))} jobs are missing, first {sorted(expected - set(files))[0]}")
    loaded = {n: json.loads((out / "jobs" / n).read_text()) for n in files}
    for n, j in loaded.items():
        if n != f"{j['workflow']}__{j['fault']}.json":
            raise ValueError(f"the job file {n} holds another workflow or fault ({j['workflow']} {j['fault']})")
    jobs = {(j["workflow"], j["fault"]): j for j in loaded.values()}
    walks = {j["walks_sha256"] for j in jobs.values()}
    if len(walks) != 1:
        raise ValueError("the jobs were run on different walk files")
    codes = {j.get("code_sha256") for j in jobs.values()}
    if len(codes) != 1 or None in codes:
        raise ValueError("the jobs were run with different code, or a job has no code hash")
    commits = {j["commit"] for j in jobs.values()}
    if len(commits) != 1:
        raise ValueError(f"the jobs were run on different commits: {sorted(c or 'none' for c in commits)}")
    recorded = {j.get("expect_src") for j in jobs.values()}
    if len(recorded) != 1:
        raise ValueError("the jobs were not all run against the same expected source digest")
    if expect_src is not None and recorded not in ({None}, {expect_src}):
        raise ValueError("the jobs were run against another expected source digest than the one given")
    clean = {jobs[(w, CLEAN)]["copy_sha256"] for w in workflows}
    if len(clean) != 1 or None in clean:
        raise ValueError("the clean copies do not all have one source digest, or one has none")
    clean = clean.pop()
    if expect_src is not None and clean != expect_src:
        raise ValueError("the clean copy is not the expected source")
    unchanged = [f"{w} {f}" for w in workflows for f in faults if jobs[(w, f)]["copy_sha256"] == clean]
    if unchanged:
        raise ValueError(f"{len(unchanged)} fault copies are the clean copy (the patch changed nothing), first {unchanged[0]}")
    rows = []
    for w in workflows:
        control = jobs[(w, CLEAN)]
        for f in faults:
            j = jobs[(w, f)]
            rows.append({"workflow": w, "fault": f, **verdict(control, j), "disagreements": j["disagreements"], "step_findings": j["step_findings"], "requests": j["requests"],
                         "seconds": j["seconds"], "control_requests": control["requests"], "control_disagreements": control["disagreements"],
                         "control_step_findings": control["step_findings"], "copy_sha256": j["copy_sha256"], "engine_from": j["engine_from"]})
    count = lambda v: sum(r["verdict"] == v for r in rows)
    summary = {"killed": count("killed"), "survived": count("survived"), "crashed": count("crashed"), "control_disagrees": count("control disagrees"), "control_crashed": count("control crashed")}
    by_fault = {f: {v: sum(r["verdict"] == v for r in rows if r["fault"] == f) for v in ("killed", "survived", "crashed", "control disagrees", "control crashed")} for f in faults}
    res = {"tool": "evalkit.coverage.system_fault", "sets": f"the {KIND} sets", "workflows": workflows, "faults": faults, "walks_sha256": walks.pop(),
           "code_sha256": codes.pop(), "src_sha256": clean, "commit": sorted(commits_ or "" for commits_ in commits), "summary": summary, "by_fault": by_fault, "rows": rows}
    (out / "system_fault.json").write_text(json.dumps(res, indent=1))
    (out / "system_fault.md").write_text(table(res))
    return res


def table(res: dict) -> str:
    sign = {"killed": "killed", "survived": "survived", "crashed": "CRASHED", "control disagrees": "CONTROL DISAGREES", "control crashed": "CONTROL CRASHED"}
    lines = ["| fault | " + " | ".join(res["workflows"]) + " |", "|---|" + "---|" * len(res["workflows"])]
    for f in res["faults"]:
        cells = []
        for w in res["workflows"]:
            r = next(x for x in res["rows"] if x["workflow"] == w and x["fault"] == f)
            cells.append(sign[r["verdict"]] + (f" ({r['disagreements']} requests, {r['step_findings']} steps)" if r["verdict"] == "killed" else ""))
        lines.append(f"| {f} | " + " | ".join(cells) + " |")
    s = res["summary"]
    lines += ["", f"On the {KIND} sets: {s['killed']} killed, {s['survived']} survived, {s['crashed']} crashed, {s['control_disagrees']} with a control that disagrees, "
                  f"{s['control_crashed']} with a control that crashed (workflow x fault). A crashed run is never a kill.", "", "Per fault:"]
    lines += [f"- {f}: " + ", ".join(f"{v} {n}" for v, n in c.items() if n) for f, c in res["by_fault"].items()]
    lines += ["", f"Commit {', '.join(c or 'unknown (the tree is not known to be a commit)' for c in res['commit'])}; source {res['src_sha256'][:16]}; code {res['code_sha256'][:16]}; walk files {res['walks_sha256'][:16]}."]
    return "\n".join(lines) + "\n"


def make_walks(walks_dir: Path, workflows: list[str]) -> None:
    """The person-move walk files of the workflows, made once with the engine as it is (an engine with a fault would make other walks). One call, one --out: a manifest already in the
    folder that was made for other workflows belongs to another call, and a run that took it would ask nothing for its own workflows (jobs on no walk at all), so it stops."""
    manifest = walks_dir / "manifest.json"
    if manifest.exists():
        have = sorted({r["workflow"] for r in json.loads(manifest.read_text())})
        if have != sorted(set(workflows)):
            sys.exit(f"{manifest} holds the walk files of {have}, another call than this one ({sorted(set(workflows))}): one --out for each call")
    rows = []
    for w in workflows:
        rows += walkfile.write(walks_dir, w, build_sets(w, {KIND}))
    manifest.write_text(json.dumps(rows, indent=1))


def main(argv: list[str]) -> None:
    args = list(argv)
    if args and args[0] == "digest":
        o = {a: args[i + 1] for i, a in enumerate(args) if a in ("--commit", "--repo")}
        if "--commit" not in o or len(args) != 2 * len(o) + 1:
            sys.exit(__doc__)
        print(src_digest_from_git(o["--commit"], Path(o.get("--repo", ROOT))))
        return
    do_merge = bool(args) and args[0] == "merge"
    if do_merge:
        args = args[1:]
    opt = {"--out": None, "--faults": "all", "--workflows": "all", "--workers": "4", "--walks": None, "--shard": None, "--expect-src": None}
    for k in opt:
        if k in args:
            i = args.index(k)
            opt[k] = args[i + 1]
            del args[i : i + 2]
    if args or not opt["--out"]:
        sys.exit(__doc__)
    out = Path(opt["--out"])
    faults = fault_names() if opt["--faults"] == "all" else opt["--faults"].split(",")
    workflows = list(WORKFLOWS) if opt["--workflows"] == "all" else opt["--workflows"].split(",")
    unknown = sorted(set(faults) - set(fault_names()))
    if unknown:
        sys.exit(f"not planted faults: {unknown}")
    if do_merge:
        print(table(merge(out, workflows, faults, opt["--expect-src"])))
        return
    walks_dir = Path(opt["--walks"]) if opt["--walks"] else out / "walks"
    if not opt["--walks"]:
        make_walks(walks_dir, workflows)
    jobs = job_list(workflows, faults)
    if opt["--shard"]:
        i, n = (int(x) for x in opt["--shard"].split("/"))
        jobs = shard(jobs, i, n)
    t_start = time.time()
    for k, (w, f) in enumerate(jobs, 1):
        r = run_job(w, f, walks_dir, out, int(opt["--workers"]), expect_src=opt["--expect-src"])
        print(f"[{k}/{len(jobs)}] {w} {f}: {r['sets']}/{r['expected_sets']} sets, {r['requests']} requests, {r['disagreements']} disagreements, {r['step_findings']} step findings, "
              f"{len(r['errors'])} errors, {r['seconds']} s", flush=True)
        print(f"PROGRESS {k}/{len(jobs)} {time.time() - t_start:.0f}", flush=True)  # the line a job guard reads
    if not opt["--shard"]:
        print(table(merge(out, workflows, faults, opt["--expect-src"])))


if __name__ == "__main__":
    main(sys.argv[1:])
