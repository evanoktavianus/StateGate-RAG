"""Several people act on one document at the same moment (real threads, one process).

    python -m evalkit.coverage.concurrent [--reps N] [--store world,memory,postgres] [--plant NAME] [--json out.json]     (postgres: DATABASE_URL must be set)

The actions are the ones that need several approvals: card 7 `approve` (`pass: all` of the approvers) and the knowledge-asset committee's `approve`
(`pass: majority` of an odd committee, after the level has been chosen). `needed()` reads the number from the workflow's own `pass`, so N approvers
all have to approve in card 7 and more than half of the committee in the knowledge asset. Each repetition builds a fresh world, brings the document to the state, then starts one
thread per approver, released together by a barrier. Python switches threads rarely, so the switch interval is set to 1 microsecond for the run.

Two kinds of repetition, because a duplicate that arrives after the last needed approval is refused for another reason (the state has moved on). `need` is the number of approvals that make the action take effect:

  all_at_once   N approvers, one thread each. Expected: `need` accepted, the N - need after them refused as `not_accepted`; the state moves once (exactly one new
                `state` entry, to the target); the `given` entries are those of the need - 1 approvers who did not complete it, each once; nothing is lost.
  duplicates    need - 1 of the approvers act twice at once (two threads each), the next one does not act yet. Expected: need - 1 accepted, need - 1 refused as
                `already_given`, state unchanged, need - 1 `given` entries one per person. Then the next approver acts: accepted, the state moves once.

After every repetition the history of the world is compared with what the world's store holds (for `memory` and `postgres`: the repository's events of the
document equal the timeline entries; a world loaded back from the repository has the same entries). `world` has no store.

`--plant NAME` runs the same repetitions on an engine with ONE planted fault, to show that this check finds it (exit 0 only if it is found in every row it applies to and
every other row stays clean; a run without `--plant` exits 1 if any repetition has a problem):
  lose_approval                  an approval that is accepted but short of the requirement loses its `given` entry (so it is never counted)
  majority_met_by_one_approval   `pass: majority` is met by one approval (`evalkit.system_mutants`, applied to a copy of src; applies to the knowledge asset only)
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from docflow.stores.repository import InMemoryRepository, PassageIn
from docflow.stores.world_store import WriteThrough, load_world, partition_of
from docflow.support.model import Refused

from ..worlds import build_cast, create_document, load_spec

TARGETS = {"card7_official_document": ("approve", "approved", "under_approval"), "knowledge_asset": ("approve", "disseminated", "quality_assurance")}

# the planted faults: name -> the workflows whose rows must find it (the others must stay clean)
PLANTS = {"lose_approval": tuple(TARGETS), "majority_met_by_one_approval": ("knowledge_asset",)}


@contextmanager
def planted(name: str | None):
    """`lose_approval`: an approval that is accepted but leaves the requirement unmet loses its `given` entry (inside the world's writer lock, as the real one is made).
    Any other name is applied to a copy of src by `run_planted_copy`, not here."""
    if name != "lose_approval":
        yield
        return
    from docflow.stores.state_history import Timeline

    real = Timeline.act

    def act(self, action, ctx=None):
        out = real(self, action, ctx)
        if out.state == self.state:  # accepted, the state did not move: the approval was only recorded
            return replace(out, entries=tuple(e for e in out.entries if e in self.entries or not (e[0] == "given" and e[1] == action)))
        return out

    Timeline.act = act
    try:
        yield
    finally:
        Timeline.act = real


def run_planted_copy(name: str, argv: list[str]) -> int:
    """The same run on a copy of src with the system mutant `name` applied (`evalkit.system_mutants.apply`), in a process of its own; its exit code."""
    from .. import system_mutants as sm

    rest, skip = [], False
    for i, a in enumerate(argv):
        if skip:
            skip = False
        elif a == "--plant":
            skip = True
        else:
            rest.append(a)
    with tempfile.TemporaryDirectory() as d:
        shutil.copytree(sm.ROOT / "src", Path(d) / "src", ignore=shutil.ignore_patterns("__pycache__"))
        sm.apply(name, Path(d))
        env = {**os.environ, "PYTHONPATH": f"{d}/src:{sm.ROOT}/eval:{sm.ROOT}/.vendor:" + os.environ.get("PYTHONPATH", ""), "PYTHONDONTWRITEBYTECODE": "1", "CONCURRENT_PLANT": name}
        return subprocess.run([sys.executable, "-m", "evalkit.coverage.concurrent", *rest], env=env).returncode



def spec_for(workflow: str, n: int):
    """The workflow's fixture with N approvers (card 7) or an N-person committee (knowledge asset), all new people."""
    spec = load_spec(workflow)
    people = dict(spec.people)
    if workflow == "card7_official_document":
        ids = [f"x{i}" for i in range(1, n + 1)]
        for i in ids:
            people[i] = {"org": "O1", "unit": "U1"}
        assign = {**spec.assign, "approvers": ids}
    else:
        ids = [f"x{i}" for i in range(1, n + 1)]
        for i in ids:
            people[i] = {"org": "O1", "unit": "U2", "groups": ["Committee"]}
        assign = dict(spec.assign)
    return replace(spec, people=people, assign=assign), ids


def bring_to_state(world, spec, workflow: str, ids: list[str]) -> None:
    doc = spec.doc_id
    if workflow == "card7_official_document":
        world.act(doc, spec.owner, "submit")
    else:
        world.act(doc, "km", "submit")
        world.act(doc, "km", "form_committee", input={"committee": ids})
        world.act(doc, ids[0], "set_level", input={"level": "unit", "readers": []})


def make_store(kind: str, workflow: str, spec, tmp: Path):
    """(store for the world, repository or None)."""
    if kind == "world":
        return None, None
    content = lambda doc, v: [PassageIn(0, (0, 0), "", f"{doc} v{v}", None)]
    if kind == "memory":
        repo = InMemoryRepository()
    else:
        from docflow.stores.postgres_repository import PostgresRepository

        repo = PostgresRepository(os.environ["DATABASE_URL"], tmp / "files", namespace="co" + secrets.token_hex(4))
    return WriteThrough(repo, content), repo


def run_threads(jobs: list[tuple[str, str]], act) -> list[tuple[str, str, str]]:
    """Each job (who, label) in its own thread, released together. Returns (who, label, 'ok' | refusal reason | 'error: ...')."""
    barrier, out, lock = threading.Barrier(len(jobs)), [], threading.Lock()

    def go(who, label):
        barrier.wait()
        try:
            act(who)
            res = "ok"
        except Refused as r:
            res = r.reason
        except BaseException as e:  # noqa: BLE001 - an unexpected failure is a finding, kept as text
            res = f"error: {type(e).__name__}: {e}"[:200]
        with lock:
            out.append((who, label, res))

    threads = [threading.Thread(target=go, args=j) for j in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def needed(spec, state: str, action: str, n: int) -> int:
    """How many of the n approvers it takes: the action's `pass` (all, majority = more than half, any, or a number)."""
    p = (spec.machine().states[state][action].requires or {}).get("pass", "any")
    return {"all": n, "majority": n // 2 + 1, "any": 1}.get(p, None) or int(p)


def repetition(workflow: str, kind: str, n: int, mode: str, tmp: Path) -> dict:
    action, target, start = TARGETS[workflow]
    spec, ids = spec_for(workflow, n)
    store, repo = make_store(kind, workflow, spec, tmp)
    world = build_cast(spec, None, store)
    create_document(world, spec, {k: v[0] for k, v in spec.attrs.items()})
    bring_to_state(world, spec, workflow, ids)
    doc = spec.doc_id
    problems: list[str] = []
    assert world.state_of(doc) == start, world.state_of(doc)
    base = len(world.documents[doc].timeline.entries)
    act = lambda who: world.act(doc, who, action)
    need = needed(spec, start, action, n)  # the approvals that make the action take effect: all of them, or a majority
    if mode == "all_at_once":
        results = run_threads([(i, "once") for i in ids], act)
        new = world.documents[doc].timeline.entries[base:]
        accepted = sorted(w for w, _, r in results if r == "ok")
        late = [r for _, _, r in results if r != "ok"]
        if len(accepted) != need or len(set(accepted)) != need or late != ["not_accepted"] * (n - need):
            problems.append(f"accepted {accepted}, expected {need} approvers once and the {n - need} after them refused as not_accepted (the action has taken effect); refused: {[(w, r) for w, _, r in results if r != 'ok']}")
        moves = [e for e in new if e[0] == "state"]
        if [e[1] for e in moves] != [target]:
            problems.append(f"state entries added: {moves}, expected exactly one, to {target}")
        given = Counter(e[2] for e in new if e[0] == "given" and e[1] == action)
        if any(c != 1 for c in given.values()) or len(given) != need - 1:
            problems.append(f"given entries {dict(given)}: expected {need - 1} approvers, each once")
        if set(given) - set(ids):
            problems.append(f"given entries of someone who is not an approver: {set(given) - set(ids)}")
    else:
        early, last = ids[: need - 1], ids[need - 1]  # the approvers before the one whose approval makes the action take effect
        results = run_threads([(i, f"try{k}") for i in early for k in (1, 2)], act)
        ok = Counter(w for w, _, r in results if r == "ok")
        bad = Counter(r for _, _, r in results if r not in ("ok", "already_given"))
        if sorted(ok) != sorted(early) or any(c != 1 for c in ok.values()):
            problems.append(f"accepted {dict(ok)}, expected each early approver exactly once")
        if sum(1 for _, _, r in results if r == "already_given") != len(early) or bad:
            problems.append(f"refusals {Counter(r for _, _, r in results)}, expected {len(early)} already_given and nothing else")
        if world.state_of(doc) != start:
            problems.append(f"state moved to {world.state_of(doc)} before the last approver acted")
        given = Counter(e[2] for e in world.documents[doc].timeline.entries[base:] if e[0] == "given")
        if sorted(given) != sorted(early) or any(c != 1 for c in given.values()):
            problems.append(f"given entries {dict(given)}, expected each early approver once")
        try:
            world.act(doc, last, action)
        except Refused as r:  # an engine that took effect too early refuses the approval that should have completed it: a finding, not a crash
            problems.append(f"the last approval by {last} was refused as {r.reason} (state {world.state_of(doc)}), expected it accepted and the state moved once")
        moves = [e for e in world.documents[doc].timeline.entries[base:] if e[0] == "state"]
        if [e[1] for e in moves] != [target]:
            problems.append(f"after the last approval, state entries {moves}, expected exactly one, to {target}")
        results = results + [(last, "last", "ok")]
    entries = world.documents[doc].timeline.entries
    if repo is not None:
        stored = [tuple(e["entry"]) if not isinstance(e["entry"], list) else e["entry"] for e in repo.events(partition_of(world, world.documents[doc]), doc)]
        norm = lambda es: [json.loads(json.dumps(e)) for e in es]
        if norm(entries) != [json.loads(json.dumps(e)) for e in stored]:
            problems.append("the repository's events differ from the world's history")
        back = load_world(repo).documents[doc].timeline.entries
        if norm(back) != norm(entries):
            problems.append("a world loaded back from the repository has another history")
        if hasattr(repo, "drop_all"):
            repo.drop_all()
            repo.close()
    return {"problems": problems, "threads": len(results), "accepted": sum(r == "ok" for _, _, r in results),
            "refused": dict(Counter(r for _, _, r in results if r != "ok"))}


def main(argv: list[str]) -> int:
    args = dict(zip(argv[::2], argv[1::2]))
    plant = args.get("--plant") or os.environ.get("CONCURRENT_PLANT")
    if plant and plant not in PLANTS:
        raise SystemExit(f"--plant {plant!r}: one of {sorted(PLANTS)}")
    if plant and plant != "lose_approval" and "CONCURRENT_PLANT" not in os.environ:
        return run_planted_copy(plant, argv)  # a fault in src: the run is made again on a copy of src that has it
    reps = int(args.get("--reps", 100))
    kinds = args.get("--store", "world,memory" + (",postgres" if os.environ.get("DATABASE_URL") else "")).split(",")
    sizes = {"card7_official_document": (2, 3, 5), "knowledge_asset": (3, 5)}
    sys.setswitchinterval(1e-6)
    out, tmp = [], Path(tempfile.mkdtemp(prefix="coverage-concurrent-"))
    with planted(plant):
        for workflow in TARGETS:
            for kind in kinds:
                for n in sizes[workflow]:
                    for mode in ("all_at_once", "duplicates"):
                        t0, bad, threads, accepted, refused = time.time(), [], 0, 0, Counter()
                        for _ in range(reps):
                            r = repetition(workflow, kind, n, mode, tmp)
                            bad += r["problems"]
                            threads += r["threads"]
                            accepted += r["accepted"]
                            refused.update(r["refused"])
                        row = {"workflow": workflow, "store": kind, "approvers": n, "mode": mode, "repetitions": reps, "threads": threads, "accepted": accepted,
                               "refused": dict(refused), "failed_repetitions": len(bad), "first_problems": bad[:3], "seconds": round(time.time() - t0, 1)}
                        out.append(row)
                        print(f"{workflow:26s} {kind:8s} N={n} {mode:12s} reps {reps} threads {threads} accepted {accepted} refused {dict(refused)} FAILED {len(bad)} {bad[:1]} ({row['seconds']} s)", flush=True)
    failed = sum(r["failed_repetitions"] for r in out)
    print(f"total repetitions {sum(r['repetitions'] for r in out)}, threads {sum(r['threads'] for r in out)}, failed {failed}")
    if "--json" in args:
        Path(args["--json"]).write_text(json.dumps(out, indent=1))
    if not plant:
        return 1 if failed else 0
    hit = [r for r in out if r["workflow"] in PLANTS[plant]]
    other = [r for r in out if r["workflow"] not in PLANTS[plant]]
    caught = sum(1 for r in hit if r["failed_repetitions"] > 0)
    clean = sum(1 for r in other if r["failed_repetitions"] == 0)
    print(f"PLANT {plant}: found in {caught} of {len(hit)} rows it applies to; {clean} of {len(other)} other rows clean")
    return 0 if caught == len(hit) and clean == len(other) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
