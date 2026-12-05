"""Plants one fault at a time in the host of a copy of the tree and counts what notices it.

    python -m evalkit.planted_faults --out DIR [--faults f1,f2] [--workflows a,b] [--paths 30] [--jobs N] [--list]

Each fault is a small change to `src/docflow/interface_host.py` (a refusal that differs from a missing document, a text of the wrong
version, a lock shared with the requests, ...). For each one the tree is copied to `DIR/<fault>`, the change is made there and the file ends
with a marker line; then, from inside that copy,
  1. a probe starts pytest in the copy, with its `pythonpath` set to the copy's own `src` and a plugin in the session that stops it unless the host it
     imported is the planted file of the copy (the marker is in it); the run stops if it is not;
  2. the API tests are run (`tests/test_api_*.py`, `tests/test_interface_api_http.py`) and their failures and errors counted;
  3. the request grid is replayed over HTTP (`evalkit.http_replay --paths N`) on each workflow (all eight by default), and what it notices is
     counted: disagreements with the oracle, steps the API refused or broke (step findings), statuses it should never give, signature disagreements.
`m0` is the control: nothing is changed, so every count must be 0. A fault that no test and no replay notices is reported as such.

Each fault is judged on each workflow (`cell`): "caught" when the replay of that workflow notices it, or "not applicable" with the reason
(`REPLAY_REACH`): the fault is in code the replay of a workflow never runs, or shows only where the workflow has what it needs, read from the
control's replay of that same workflow (a channel it has records in, a reader served an older version). An applicable fault the replay does not
notice, and a fault said not to apply that the replay notices, are problems: the run ends with status 1 and names them.
The counts are written to `DIR/planted_faults.json` and printed as a table.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .paths import WORKFLOWS as ALL_WORKFLOWS

HOST = "src/docflow/interface_host.py"
MARKER = "# PLANTED-FAULT"
TEST_FILES = ["tests/test_api_attacks.py", "tests/test_api_routes.py", "tests/test_api_race.py", "tests/test_api_refusals.py", "tests/test_api_repository.py", "tests/test_interface_api_http.py", "tests/test_http_moves.py"]
UNSTABLE = "takes_about_as_long"  # tests with an upper bound on a time: a loaded machine, not a fault, could fail them, so they are not counted
WORKFLOWS = list(ALL_WORKFLOWS)  # every workflow of the study
COPY = ("src", "tests", "eval", "workflows", "scenarios", "pyproject.toml")  # what a planted tree needs; `eval/data` and `eval/results` are linked, not copied
IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "*.pyc")

OPEN = """            refused = False
            try:
                doc = self.service.get_document(user, doc_id, number)
            except NotFound:
                refused = True
            if refused:
                raise NotFoundHere()  # raised outside the except: the refusal carries no context, so nothing the lookup held is kept alive with it
"""
HIT = 'def _hit(h) -> dict:\n    return {"id": h.doc, "version": h.version, "state": h.state, "guidance": h.guidance, "score": h.score, "passage": _passage(h.passage)}'
REFUSED = """            refused = False
            try:
                self.service.get_document(user, doc_id)
            except NotFound:
                refused = True
            if refused:
                raise NotFoundHere()  # outside the except, as in `open`
        raise Forbidden() from None"""
UPLOAD = "            if not exists or not self._allows(user, doc_id, UPLOAD):\n                self._refuse_action(user, doc_id)"
CREATION = "        if self.world.workflows[workflow].create is None and owner not in (None, user):\n            raise Forbidden()\n"
ORGANIZATION = "if ws.org is None and named or any(p not in known or known[p].org != ws.org for p in named)"
LOCK = "        world._lock = type(self.world._lock)()\n"
READING_A = "        with self.world.reading():  # one state of the world, whatever the host changes meanwhile (a person added, an action taken)\n"
READING_B = "        with self.world.reading():\n            decoy = self._decoy()"

STAGE = "            staged = self._stage(doc_id, number, passages)  # first: no search reaches them until the engine has made the version, and if the index refuses them nothing was made\n"
COMMITTED = "                self.world.act(doc_id, user, UPLOAD, input={})\n            except (Refused, KeyError):\n                self._unstage(doc_id, number, staged)"

# name: (what is planted, [(old text, new text), ...])
FAULTS: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "m0": ("nothing (control)", []),
    "m1": ("a version asked for by number of a document the person may not open is answered with its text", [(OPEN, """            refused = False
            try:
                doc = self.service.get_document(user, doc_id, number)
            except NotFound:
                if number is None or doc_id not in self.world.documents or number > self.world.documents[doc_id].timeline.version or number < 1:
                    refused = True
                else:
                    doc = {"id": doc_id, "version": number, "state": self.world.state_of(doc_id), "guidance": self.world.guidance(doc_id),
                           "passages": self.corpus.passages_of(doc_id, number)}
            if refused:
                raise NotFoundHere()
""")]),
    "m2": ("the passages of the newest version are given for the version the person may read", [(OPEN, OPEN + """            newest = self.world.documents[doc_id].timeline.version
            if newest != doc["version"]:
                doc = {**doc, "passages": self.corpus.passages_of(doc_id, newest)}
""")]),
    "m3": ("a request for a missing document answers 403 where a hidden one does", [(REFUSED, """            refused = False
            try:
                self.service.get_document(user, doc_id)
            except NotFound:
                refused = True
            if refused:
                raise Forbidden()
        raise Forbidden() from None""")]),
    "m4": ("a search hit carries text that is not the passage's", [(HIT, 'def _hit(h) -> dict:\n    return {"id": h.doc, "version": h.version, "state": h.state, "guidance": h.guidance, "score": h.score, "passage": {**_passage(h.passage), "text": h.passage.content + " LEAKED-HIDDEN-TEXT"}}')]),
    "m5": ("a creator may name another person as owner in a workflow with no creation rule", [(CREATION, "")]),
    "m6": ("a named person of another organization is accepted as owner or invited", [(ORGANIZATION, "if any(p not in known for p in named)")]),
    "m7": ("a refused upload answers differently for a person who may not open the document than for a missing one", [(UPLOAD, "            if not exists:\n                self._refuse_action(user, doc_id)\n            if not self._allows(user, doc_id, UPLOAD):\n                raise Forbidden()")]),
    "m8": ("the copy of the world that decides a refusal shares the lock the requests share", [(LOCK, "")]),
    "m9": ("every decision of a refusal is made with no reader lock", [("with self.world.reading():", "if True:", True)]),
    "m10": ("a version's passages are added after the engine has made the version", [(STAGE, "            staged = None\n"), (COMMITTED, "                self.world.act(doc_id, user, UPLOAD, input={})\n                self._stage(doc_id, number, passages)\n            except (Refused, KeyError):\n                self._unstage(doc_id, number, staged)")]),
    "m11": ("the passages staged for a version the engine refused are not taken back", [("            self.corpus.discard_version(doc_id, version, staged[1])", "            pass")]),
    "m12": ("an identifier that is not a document is decided on no other document", [("        with self.world.reading():\n            decoy = self._decoy()", "        return\n        with self.world.reading():\n            decoy = self._decoy()")]),
    "m14": ("the reply to a preview names the documents of the world", [('"widenings": len(done.get("widenings") or []), "impact": self._counts(done.get("impact"))}', '"widenings": len(done.get("widenings") or []), "impact": self._counts(done.get("impact")), "docs": sorted(self.world.documents)}')]),
    "m15": ("a version's passages are staged with no writer lock", [("        with self._uploads, self.world.lock.writing():", "        with self._uploads:")]),
    "m17": ("an identifier that is not a document is decided twice where a hidden document is decided once", [("                self.world.readable_version(decoy, user, for_search=False)\n", "                self.world.readable_version(decoy, user, for_search=False)\n                self.world.readable_version(decoy, user, for_search=False)\n")]),
    "m18": ("the counts of a release hold the lists themselves", [("{k: len(v) for k, v in impact.items() if isinstance(v, list)}", "{k: v for k, v in impact.items() if isinstance(v, list)}")]),
    "m19": ("a creation the engine refuses leaves its staged passages", [("            except (Refused, KeyError, ValueError, TypeError):  # not allowed, or names a person the host does not know: one answer\n                self._unstage(doc_id, 1, staged)\n", "            except (Refused, KeyError, ValueError, TypeError):  # not allowed, or names a person the host does not know: one answer\n")]),
    "m20": ("an upload the engine refuses leaves its staged passages", [("            except (Refused, KeyError):\n                self._unstage(doc_id, number, staged)\n", "            except (Refused, KeyError):\n")]),
    "m23": ("the trial of an action shares the lists of the document it is made on (the engine notes the actor in them)", [("            trial.shas, trial.actors, trial.invited = list(document.shas), list(document.actors), set(document.invited)", "            pass")]),
    "m24": ("the passages that were at the key of a new version stay beside its own", [("            self._settle(doc_id, number, staged)\n", "")]),
    "m27": ("a creation is not checked again under the writer lock", [("            self._check_creation(user, workspace, workflow, owner, invited, assign, attrs)  # again, now that nothing can change: a person moved or a workspace changed since the first look\n", "")]),
    "m29": ("a creation that fails inside the engine keeps its staged passages", [("            except BaseException:\n                self._unstage(doc_id, 1, staged)\n                raise\n", "            except BaseException:\n                raise\n")]),
    "m30": ("an action the engine refuses after the check answers 403 to a person who may not open the document", [("        except (Refused, KeyError):  # the world changed between the question and the action\n            self._refuse_action(user, doc_id)\n", "        except (Refused, KeyError):  # the world changed between the question and the action\n            raise Forbidden() from None\n")]),
    "m31": ("a body that streams in without a length has no limit", [("                if seen > self.limit:\n                    raise BodyTooLarge()\n", "")]),
    "m32": ("the trial of a creation does not know that the first release of a workflow has not been approved", [("        world.first_released = self.world.first_released  # the trial refuses a workflow whose first release has not been approved, as the real world does\n", "")]),
    "m34": ("a stale saved answer to one person's open of a document (kept per person, state and version): the person opens the document again in that state after a staff move that took the right away", [(OPEN, """            memo = self.__dict__.setdefault("_memo", {})
            line = getattr(self.world.documents.get(doc_id), "timeline", None)
            key = (user, doc_id, number, getattr(line, "state", None), getattr(line, "version", None))
            refused = False
            try:
                doc = memo[key] = self.service.get_document(user, doc_id, number)
            except NotFound:
                if key not in memo:
                    refused = True
                else:
                    doc = memo[key]
            if refused:
                raise NotFoundHere()
""")]),
    "m26": ("an upload clears what was at the key of the new version before the engine has accepted it", [("        before = list(self.corpus.by_version.get((doc_id, version), ()))\n", "        self.corpus.discard_version(doc_id, version)\n        before = list(self.corpus.by_version.get((doc_id, version), ()))\n")]),
}


def planted_text(source: str, name: str) -> str:
    """The text of the host with fault `name` made in it, and the marker at the end. Every change must match exactly once."""
    text = source
    for old, new, *every in FAULTS[name][1]:
        if text.count(old) != 1 and not (every and text.count(old) > 1):
            raise ValueError(f"fault {name}: the text to change is not in the host exactly once: {old[:60]!r}")
        text = text.replace(old, new)
    if name != "m0" and text == source:
        raise ValueError(f"fault {name} changes nothing")
    compile(text, HOST, "exec")  # a fault that does not parse is not a fault
    return text + f"\n{MARKER} {name}\n"


def copy_tree(source: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for item in COPY:
        src = source / item
        if item == "eval":
            shutil.copytree(src, dest / "eval", ignore=lambda d, names: set(IGNORE(d, names)) | ({"data", "results"} & set(names) if Path(d) == src else set()))
            for linked in ("data", "results"):
                if (src / linked).exists():
                    os.symlink((src / linked).resolve(), dest / "eval" / linked)
        elif src.is_dir():
            shutil.copytree(src, dest / item, ignore=IGNORE)
        elif src.exists():
            shutil.copy2(src, dest / item)


def plant(source: Path, dest: Path, name: str) -> Path:
    """A copy of the tree `source` at `dest` whose host holds fault `name`."""
    text = planted_text((source / HOST).read_text(encoding="utf-8"), name)
    copy_tree(source, dest)
    (dest / HOST).write_text(text, encoding="utf-8")
    return dest


GUARD = """\"\"\"Stops a pytest session that is not running the planted host of its own tree.\"\"\"
from pathlib import Path

import pytest

TREE = Path(__file__).resolve().parent
MARK = "@MARK@"


def pytest_sessionstart(session):
    import docflow.interface_host as host

    loaded = Path(host.__file__).resolve()
    if TREE / "src" not in loaded.parents or not loaded.read_text(encoding="utf-8").rstrip().endswith(MARK):
        pytest.exit(f"the host imported is {loaded}, not the planted one of {TREE}", returncode=3)
"""


TIMEOUT_SECONDS = 1800  # a run that takes longer is reported as timed out (a fault that deadlocks the host)


def run_in(tree: Path, *argv: str, timeout: float = TIMEOUT_SECONDS, **kw) -> subprocess.CompletedProcess:
    """Runs python from inside the copy with only the copy's own `src` and `eval` on the path."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = os.pathsep.join([str(tree), str(tree / "src"), str(tree / "eval")])
    try:
        return subprocess.run([sys.executable, *argv], cwd=tree, env=env, capture_output=True, text=True, timeout=timeout, **kw)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(argv, 124, "timed out", "")


def pytest_in(tree: Path, name: str, *args: str, src: Path | None = None) -> subprocess.CompletedProcess:
    """pytest run from inside the copy, its `pythonpath` set to the copy's own `src` and `eval` (`src` names another one, to show the guard stops it),
    and a plugin in the session that stops it unless the host it imported is the copy's planted file."""
    (tree / "planted_guard.py").write_text(GUARD.replace("@MARK@", f"{MARKER} {name}"), encoding="utf-8")
    where = f"{src or tree / 'src'} {tree / 'eval'}"
    return run_in(tree, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "planted_guard", "-o", f"pythonpath={where}", *args)


def probe(tree: Path, name: str, src: Path | None = None) -> bool:
    """Whether a pytest session started in the copy imports the copy's planted host."""
    return pytest_in(tree, name, "--collect-only", "-q", TEST_FILES[0], src=src).returncode == 0


def count(output: str, word: str) -> int:
    m = re.search(rf"(\d+) {word}", output.splitlines()[-1] if output.strip() else "")
    return int(m.group(1)) if m else 0


class RunError(RuntimeError):
    """A run that did not run the tests (a usage error, no tests collected, the guard stopping the session): never to be read as "no test fails"."""


def tests_noticing(tree: Path, name: str) -> dict | str:
    """The tests that fail on the planted copy: `{"count": n, "names": [...]}`, or "timed out"."""
    done = pytest_in(tree, name, "-rfE", "-k", f"not ({UNSTABLE})", *TEST_FILES)
    if done.returncode == 124:
        return "timed out"
    if done.returncode not in (0, 1):  # 0: all passed; 1: some failed; anything else is not a result
        raise RunError(f"fault {name}: pytest ended with return code {done.returncode}, not a result:\n{(done.stdout + done.stderr)[-600:]}")
    names = sorted({line.split()[1].split(" - ")[0] for line in done.stdout.splitlines() if line.startswith(("FAILED ", "ERROR "))})
    return {"count": count(done.stdout, "failed") + count(done.stdout, "error"), "names": names}


def replay_noticing(tree: Path, workflows: list[str], paths: int, name: str, jobs: int = 1) -> dict[str, int]:
    """The disagreements of the replay of each workflow on the planted copy; `jobs` replays run at once, each in its own process."""
    check = ("import docflow.interface_host as h, pathlib, sys; f = pathlib.Path(h.__file__).resolve(); "
             f"sys.exit(0 if pathlib.Path(r'{tree.resolve() / 'src'}') in f.parents and f.read_text().rstrip().endswith('{MARKER} {name}') else 1)")
    if run_in(tree, "-c", check).returncode != 0:
        raise RuntimeError(f"fault {name}: the replay would not run the planted host of {tree}")

    def one(wf: str):
        out = tree / f"replay_{wf}.json"
        if out.exists():
            out.unlink()  # a file of an earlier run is never read as this run's
        return wf, out, run_in(tree, "-m", "evalkit.http_replay", wf, "--paths", str(paths), "--json", str(out))

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max(1, jobs)) as pool:
        done_all = list(pool.map(one, workflows))
    found = {}
    for wf, out, done in done_all:
        if done.returncode == 124:
            found[wf] = "timed out"
            continue
        if done.returncode != 0 or not out.exists():
            raise RunError(f"fault {name}: the replay of {wf} ended with return code {done.returncode} and no result:\n{(done.stdout + done.stderr)[-600:]}")
        found[wf] = noticed(json.loads(out.read_text()))
    return found


def noticed(report: list[dict]) -> dict:
    """What one replay's report (the JSON of `http_replay`) notices, by kind, with the facts of the workflow the cells are judged on."""
    kinds = {k: sum(len(e[k]) if isinstance(e[k], list) else e[k] for e in report) for k in ("disagreements", "step_findings", "unexpected_statuses", "digest_check_disagreements")}
    channels: dict[str, int] = {}
    for e in report:
        for c, v in e["by_channel"].items():
            channels[c] = channels.get(c, 0) + v["n"]
    return {"noticed": sum(kinds.values()), **kinds, "records": sum(e["records"] for e in report), "channels": channels,
            "served_older": sum(e.get("served_older", 0) for e in report), "right_changed": sum(e.get("right_changed", 0) for e in report)}


def count_of(replay) -> int | str:
    """The number a cell shows: what the replay noticed, or "timed out"."""
    return replay if isinstance(replay, str) else replay["noticed"]


# ── on which workflows the replay can notice a fault ──
OVERLAP = ("shows only when requests overlap (a write while another request reads, or the world changing between the host's check and the engine's "
           "decision); the replay sends one request at a time")
TIME_ONLY = "changes only the work a refusal costs, not any answer or status; the replay compares answers (the refusal timing measures the time)"
RELEASE = "is in the release routes (a workflow's rules released and approved), which the replay of a workflow's documents does not call"


def _needs_channel(channel: str, why: str):
    return lambda control: None if control["channels"].get(channel) else why


# fault -> None: the replay of every workflow can notice it; a text: the replay of no workflow can (the reason; the tests decide whether it is
# caught); a function of the control's replay of a workflow (`noticed`) that gives the reason it does not apply there, or None where it does
REPLAY_REACH: dict = {
    "m1": None, "m3": None, "m4": None, "m7": None,
    "m8": None,  # with the lock shared, the replay's creations are answered 500 (step findings), on every workflow
    "m2": lambda control: None if control["served_older"] else (
        "no person is served a version older than the newest in this workflow's replay (no reader keeps an earlier released version while a newer one "
        "is made), so the newest version's passages are the right ones"),
    "m5": _needs_channel("create_for_other", "the workflow has a creation rule: the engine's rule decides for whom a person may create, and the host's check "
                                             "that the fault removes applies only to a workflow with none"),
    "m6": _needs_channel("create_invites", "the replay names no person as invited at creation in this workflow"),
    "m9": OVERLAP, "m10": OVERLAP, "m15": OVERLAP, "m27": OVERLAP, "m30": OVERLAP,
    "m19": OVERLAP, "m20": OVERLAP,
    "m11": ("matters only when the engine refuses a version or a creation after the host's check passed (the world changed in between) or fails "
            "with an error; neither happens in a replay of one request at a time"),
    "m29": "matters only when the engine fails with an error (not a refusal) while it makes a document; no creation of the replay fails so",
    "m12": TIME_ONLY, "m17": TIME_ONLY,
    "m14": RELEASE, "m18": RELEASE,
    "m24": ("matters only where the key of a new version already holds passages (left by an upload the engine refused after the host's check); "
            "in a replay of one request at a time the key of a new version is always empty"),
    "m26": ("matters only where the key of a new version already holds passages (left by an upload the engine refused after the host's check); "
            "in a replay of one request at a time the key of a new version is always empty"),
    "m23": ("the lists the trial writes into (who took each history entry, under which release) are read only when the history is written to a "
            "repository; the replay runs in memory and compares answers and history entries, which the fault leaves as they are"),
    "m31": "is in the limit on a body that streams in without a length; the replay's client sends every body with its length",
    "m32": ("matters only for a world with a repository whose workflow's first release is not approved; the replay runs in memory, where every "
            "workflow it was built with runs"),
    "m34": lambda control: None if control["right_changed"] else (
        "the saved answer is kept per person, state and version: it goes stale only where a person's right to open the document changes while its "
        "state and version stay; no step of this workflow's replay changes a right so (a staff move does: the walks with moves over HTTP and "
        "tests/test_http_moves.py)"),
}


def reach(name: str, control) -> str | None:
    """The reason fault `name` does not apply to the replay of the workflow whose control replay is `control`, or None when it applies."""
    rule = REPLAY_REACH[name]
    return rule(control) if callable(rule) else rule


def cell(name: str, replay, control) -> dict:
    """The verdict of fault `name` on one workflow: caught, not applicable (with the reason), or a problem."""
    why = reach(name, control)
    seen = replay == "timed out" or (isinstance(replay, dict) and replay["noticed"] > 0)  # a host that hangs is noticed
    if why is None:
        return {"verdict": "caught" if seen else "NOT CAUGHT", "reason": None if seen else "the fault applies here and the replay noticed nothing"}
    if seen:
        return {"verdict": "WRONG REASON", "reason": f"said not to apply ({why}), but the replay noticed it"}
    return {"verdict": "not applicable", "reason": why}


def caught(first, second, control_names: set) -> bool:
    """A fault is caught when the same named tests fail on both runs of the planted copy and none of them fails on the copy with no fault: a failure that
    comes and goes, or one the clean tree has too, is not the fault's."""
    if not isinstance(first, dict) or not isinstance(second, dict):
        return False
    names = set(first["names"])
    return bool(names) and names == set(second["names"]) and not names & control_names


def run(source: Path, out: Path, faults: list[str], workflows: list[str], paths: int, jobs: int = 1) -> dict:
    missing = [f for f in faults if f != "m0" and f not in REPLAY_REACH]
    if missing:
        raise ValueError(f"faults with no rule for the workflows the replay can notice them on: {missing}")
    result, control_names = {}, set()
    order = ["m0", *[f for f in faults if f != "m0"]]
    t_start = time.time()
    for k, name in enumerate(order, 1):
        tree = plant(source, out / name, name)
        if not probe(tree, name):
            raise RuntimeError(f"fault {name}: the code the tests import is not the planted file of {tree}")
        first = tests_noticing(tree, name)
        second = tests_noticing(tree, name)  # again: what fails twice, by name, is the fault's
        if name == "m0":
            control_names = set(first["names"]) | set(second["names"])
        replay = replay_noticing(tree, workflows, paths, name, jobs)
        result[name] = {"what": FAULTS[name][0], "tests_failing": first, "tests_failing_again": second,
                        "caught": None if name == "m0" else caught(first, second, control_names),
                        "replay_disagreements": {w: count_of(r) for w, r in replay.items()}, "replay": replay}
        if name != "m0":
            result[name]["cells"] = {w: cell(name, replay[w], result["m0"]["replay"][w]) for w in workflows}
        print(name, {x: v for x, v in result[name].items() if x != "replay"}, flush=True)
        print(f"PROGRESS {k}/{len(order)} {time.time() - t_start:.0f}", flush=True)  # the line a job guard reads
    if control_names:
        raise RuntimeError(f"the copy with no fault has failing tests: {sorted(control_names)}")
    if any(v != 0 for v in result["m0"]["replay_disagreements"].values()):
        raise RuntimeError(f"the replay of the copy with no fault notices something: {result['m0']['replay_disagreements']}")
    return result


def problems(result: dict) -> list[str]:
    """Every fault the tests do not catch, and every cell that is not caught or not applicable."""
    out = [f"fault {n}: no test catches it" for n, r in result.items() if n != "m0" and not r["caught"]]
    return out + [f"fault {n} on {w}: {c['verdict']}: {c['reason']}" for n, r in result.items() for w, c in r.get("cells", {}).items()
                  if c["verdict"] not in ("caught", "not applicable")]


def render(result: dict, workflows: list[str]) -> str:
    """The table: per fault the tests that fail and, per workflow, what the replay noticed and the cell's verdict (n/a: not applicable, reason below)."""
    def shown(r, w):
        n = r["replay_disagreements"][w]
        c = r.get("cells", {}).get(w)
        return str(n) if c is None else f"{n} {'caught' if c['verdict'] == 'caught' else 'n/a' if c['verdict'] == 'not applicable' else c['verdict']}"

    lines = ["| fault | planted | tests failing (same on both runs) | caught by the tests | " + " | ".join(f"replay: {w}" for w in workflows) + " |", "|---|---|---|---|" + "---|" * len(workflows)]
    for name, r in result.items():
        lines.append(f"| {name} | {r['what']} | {r['tests_failing']['count'] if isinstance(r['tests_failing'], dict) else r['tests_failing']} | {'control' if r['caught'] is None else 'yes' if r['caught'] else 'NO'} | " + " | ".join(shown(r, w) for w in workflows) + " |")
    reasons = {}
    for name, r in result.items():
        for w, c in r.get("cells", {}).items():
            if c["verdict"] == "not applicable":
                reasons.setdefault((name, c["reason"]), []).append(w)
    if reasons:
        lines += ["", "Not applicable (n/a):"] + [f"- {n} on {'every workflow' if len(ws) == len(workflows) else ', '.join(ws)}: {why}" for (n, why), ws in reasons.items()]
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    args = list(argv)
    if "--list" in args:
        print("\n".join(f"{k}: {v[0]}" for k, v in FAULTS.items()))
        return
    opt = {"--out": None, "--faults": ",".join(FAULTS), "--workflows": ",".join(WORKFLOWS), "--paths": "30", "--tree": ".", "--jobs": str(min(len(WORKFLOWS), os.cpu_count() or 1))}
    for k in opt:
        if k in args:
            i = args.index(k)
            opt[k] = args[i + 1]
            del args[i : i + 2]
    if opt["--out"] is None:
        raise SystemExit("give --out DIR, a directory for the planted copies")
    out, workflows = Path(opt["--out"]).resolve(), opt["--workflows"].split(",")
    result = run(Path(opt["--tree"]).resolve(), out, opt["--faults"].split(","), workflows, int(opt["--paths"]), int(opt["--jobs"]))
    (out / "planted_faults.json").write_text(json.dumps(result, indent=1))
    from .w1.http_run import tree_state

    commit, clean = tree_state()
    (out / "planted_meta.json").write_text(json.dumps({"commit": commit, "tree_clean": clean, "faults": [f for f in result if f != "m0"], "workflows": workflows, "paths": int(opt["--paths"])}, indent=1))
    print(render(result, workflows))
    found = problems(result)
    for line in found:
        print("PROBLEM:", line)
    if found:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
