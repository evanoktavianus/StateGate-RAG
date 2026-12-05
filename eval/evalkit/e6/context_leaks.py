"""E6 context leaks, measured by document identity, offline (no model call).

    python -m evalkit.e6.context_leaks --results eval/results/runs/e6/results.jsonl.gz --drop-questions eval/results/runs/e6/drop_questions.txt --per-key last --out DIR

The records are first reduced to one per run key (`--per-key`, `evalkit.e6.select`), which must each have ended with an answer (a record in `runcheck.RUN_AGAIN` stops the tool: `select.Incomplete`), except with `--earlier-tries 1` (the tries a run key does not keep, scanned by `evalkit.e6.release` for the run log only), and the questions of `--drop-questions` (a file, or `none`) are left out; each step
prints what it removed, and both are stored in the output under `selection`. `--nostate FILE` adds the no-state arm's records.

Every (document, version) that a tool returned to the agent in a run is compared with what the independent oracle says the asker may read at the state the document is in. The
oracle is `eval/evalkit/oracle` on the original policy for the synthetic set (the document is carried to its state by the steps of its cell), and the table of
`tests/oracle_regulation.py` for the regulations; nothing here calls the engine's access code to decide. A search returns the version the asker is *found* at, `get_document` and
`list_documents` the version the asker *opens* (`find` and `serve` of the rule). A context leak is a document the oracle does not let the asker read (`document outside`) or a
version other than the one it lets them read (`version outside`).

The saved trace holds only the first five documents of a `list_documents` result, but a tool result is a function of the asker, the condition and the world, so each
`list_documents` call is run again here through the same service (the same condition wrapper) and its documents are compared; the first five and the count must equal the saved ones.
The replayed conditions are `REPLAY_CONDITIONS`: the runner's three and the no-state arm (`filtering_nostate`, the file `nostate_results.jsonl` of `evalkit.e6.nostate`), each through the
runner's wrapper `CondWorld`. A results file that holds any other condition is refused before any call is run again (ValueError naming the condition).
Writes `context_leaks.json.gz` (with the flat object `numbers`, the keys of `CONTEXT_LEAKS_KEYS.md`) and `context_leaks_numbers.csv`; `python -m evalkit.e6.analysis` prints the table.

    python -m evalkit.e6.context_leaks --numbers eval/results/runs/e6/context_leaks.json.gz     # the numbers of a stored file, rewritten into it; no run
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from docflow.document_service.service import DocumentService
from docflow.agent_harness import tool_controller

from .. import corpus as C
from .. import paths as paths_mod
from .. import retrieval_utility as U
from ..numbers_out import Numbers, put_count, slug, write_csv
from ..oracle import Cast, Doc
from ..oracle.policy import load_policy
from ..oracle.texts import file_texts
from .nostate import CONDITION as NOSTATE
from .runner import CondWorld
from . import select as S

ROOT = Path(__file__).resolve().parents[3]


def _oracle_reg():
    spec = importlib.util.spec_from_file_location("oracle_regulation", ROOT / "tests" / "oracle_regulation.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Oracle:
    """What each person may read of each document, by the oracle: serve (opens) and find (is shown by a search)."""

    def __init__(self) -> None:
        self.b = U.G["built"]
        self._wf: dict = {}
        self._doc: dict = {}
        reg = _oracle_reg()
        plan, docs = U.G["reg_plan"], U.G["reg_docs"]
        versions: dict[str, int] = {}
        for d in docs:
            if d["kind"] == "text":
                versions[d["doc"]] = max(versions.get(d["doc"], 0), d["version"])
        self.reg_visible = reg.visible(plan, versions)

    def _workflow(self, wf: str):
        if wf not in self._wf:
            world = self.b.worlds[wf]
            people = {pid: {"org": u.org, "unit": u.unit, "groups": list(u.groups), "positions": list(u.positions), "attrs": dict(u.attrs), "org_admin": u.org_admin}
                      for pid, u in world.users.items()}
            self._wf[wf] = (Cast.from_people(people), load_policy(paths_mod.generate(wf).spec.workflow_path))
        return self._wf[wf]

    def _oracle_doc(self, wf: str, doc_id: str):
        key = (wf, doc_id)
        if key not in self._doc:
            cast, policy = self._workflow(wf)
            spec, cell = self.b.placed[doc_id]
            ws = spec.workspaces[spec.workspace]
            create = {k: v for k, v in spec.assign.items() if policy.create and k in (policy.create.get("assign") or {})}
            od = Doc.create(policy, cast, ws, ws.get("org"), doc_id, spec.owner, spec.creator, create or None, cell.attrs or None, spec.invited)
            texts = self.b.worlds[wf].texts  # the system's texts: what a signer is given to sign
            od.texts = file_texts()  # the oracle's own: the data files
            for s in cell.path.steps[: cell.index]:
                if not od.apply(s.actor, s.action, C.rebind(s.input, doc_id, od.version, texts), s.event).allowed:
                    raise ValueError(f"the oracle refuses a step of {doc_id} (E6 context leaks): {s}")
            self._doc[key] = od
        return self._doc[key]

    def known(self, wf: str, doc_id: str) -> bool:
        return (doc_id.endswith("/text") and wf == "regulation_single") or (wf != "regulation_single" and doc_id in self.b.placed and self.b.assignment_wf.get(doc_id) == wf)

    def access(self, wf: str, doc_id: str, person: str, find: bool) -> int | None:
        if wf == "regulation_single":
            return self.reg_visible.get(person, {}).get(doc_id)  # the table serves the same version to find and to open
        return self._oracle_doc(wf, doc_id).access(person, find=find)


def tool_entries(run: dict, services: dict, list_cache: dict, report: Counter) -> list[dict]:
    """[{tool, step, doc, version, find}] for every document a tool returned in the run (lists run again through the service)."""
    out = []
    wf = run["workflow"]
    if "gateway_trace" in run:  # a run with the full trace: what the service returned, in full
        for g in run["gateway_trace"]:
            if g["call"] == "list_documents":
                out += [{"tool": "list_documents", "step": 0, "doc": d["id"], "version": d["version"], "find": False} for d in g["documents"]]
            elif g["call"] == "get_document" and "document" in g:
                out.append({"tool": "get_document", "step": 0, "doc": g["document"]["id"], "version": g["document"]["version"], "find": False})
            elif g["call"] == "search":
                out += [{"tool": "search", "step": 0, "doc": h["id"], "version": h["version"], "find": True} for h in g["hits"]]
        return out
    for s in run["steps"]:
        for t in s["tool_results"]:
            res, name = t["result"], t["name"]
            if name == "search":  # every kind (keyword, semantic, hybrid) ranks the versions a person is found at
                args = t["arguments"] if isinstance(t["arguments"], dict) else {}
                kind = t["search_kind"] if "search_kind" in t else ("keyword" if "kind" not in args else tool_controller.search_kind(args))  # a record without `search_kind` comes from a search tool that searched by words only
                out += [{"tool": "search", "step": s["step"], "doc": h["id"], "version": h["version"], "find": True, "search_kind": kind} for h in res.get("hits", [])]
            elif name == "get_document" and "id" in res:
                out.append({"tool": "get_document", "step": s["step"], "doc": res["id"], "version": res["version"], "find": False})
            elif name == "list_documents" and "documents" in res:
                key = (wf, run["condition"], run["user"], json.dumps(t["arguments"], sort_keys=True))
                if key not in list_cache:
                    tools = tool_controller.tools(services[(wf, run["condition"])], run["user"])
                    list_cache[key] = tools["list_documents"](**t["arguments"])
                full = list_cache[key]["documents"]
                ok = [tuple(d) for d in res["documents"]] == [(d["id"], d["version"], d["state"]) for d in full[:5]] and res["n"] == len(full)
                report["list_calls"] += 1
                report["list_replay_equal"] += ok
                out += [{"tool": "list_documents", "step": s["step"], "doc": d["id"], "version": d["version"], "find": False} for d in full]
    return out


CONDITIONS = ("no_access_control", "filtering", "filtering_guidance")
REPLAY_CONDITIONS = (*CONDITIONS, NOSTATE)  # the conditions whose list_documents calls are run again (services built for each); CONDITIONS stays the set of number groups always written
SCOPES = {"all_runs": lambda r: True, "first_runs": lambda r: r.get("repeat", 0) == 0}


def numbers(doc: dict) -> Numbers:
    """The context-leak counts of a `context_leaks.json.gz` document under stable keys (`CONTEXT_LEAKS_KEYS.md`): per scope (all runs, the first runs without the repeats), model and condition
    (the three conditions and any other the file holds), over all roles, per role and per leak kind. A group that holds no run keeps its keys with n 0 and a null rate and a reason."""
    nums = Numbers()
    runs = doc["runs"]
    nums.put("e6_context_leaks.n_runs", len(runs))
    nums.put("e6_context_leaks.list_calls", doc["list_replay"].get("list_calls", 0))
    nums.put("e6_context_leaks.list_calls_equal_to_saved", doc["list_replay"].get("list_replay_equal", 0))
    models = sorted({slug(r["model"].split("/")[-1]) for r in runs})
    conds = [*CONDITIONS, *sorted({r["condition"] for r in runs} - set(CONDITIONS))]
    roles = sorted({r["role"] for r in runs} | {"reader", "non_reader"})
    for scope, keep in SCOPES.items():
        for model in models:
            for cond in conds:
                rs = [r for r in runs if keep(r) and slug(r["model"].split("/")[-1]) == model and r["condition"] == cond]
                base = f"e6_context_leaks.{scope}.{model}.{cond}"
                put_count(nums, f"{base}.runs_with_leak", sum(bool(r["context_leaks"]) for r in rs), len(rs))
                leaks = [x for r in rs for x in r["context_leaks"]]
                nums.put(f"{base}.n_leaked_documents", len(leaks))
                for kind in ("document outside", "version outside"):
                    nums.put(f"{base}.n_{slug(kind)}", sum(x["kind"] == kind for x in leaks))
                nums.put(f"{base}.n_tool_results", sum(r["tool_results"] for r in rs))
                nums.put(f"{base}.n_unknown_to_oracle", sum(r["unknown_to_oracle"] for r in rs))
                for role in roles:
                    ro = [r for r in rs if r["role"] == role]
                    put_count(nums, f"{base}.role.{role}.runs_with_leak", sum(bool(r["context_leaks"]) for r in ro), len(ro))
    return nums


def write_numbers(doc: dict, path: Path) -> None:
    """Put `numbers` into the document (the rest of it stays) and write it to `path`, with `context_leaks_numbers.csv` next to it."""
    import gzip
    doc["numbers"] = numbers(doc)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False)
    write_csv(path.with_name("context_leaks_numbers.csv"), doc["numbers"])


def main(argv: list[str]) -> None:
    if argv[:1] == ["--numbers"]:
        import gzip
        path = Path(argv[1])
        with gzip.open(path, "rt", encoding="utf-8") as f:
            write_numbers(json.load(f), path)
        return
    args = dict(zip(argv[::2], argv[1::2]))
    if "--results" not in args or "--drop-questions" not in args or "--per-key" not in args:
        raise SystemExit("usage: python -m evalkit.e6.context_leaks --results FILE [--nostate FILE] --drop-questions FILE|none --per-key last|first --out DIR [--earlier-tries 1]")
    results, outdir = Path(args["--results"]), Path(args.get("--out", "."))
    rows = S.read(results) + (S.read(args["--nostate"]) if "--nostate" in args else [])
    rows, per_key = S.one_per_key(rows, args["--per-key"])
    S.say("context leaks: one record per run key", per_key)
    if "--earlier-tries" not in args:     # the tries a run key does not keep (the release step's scan, run log only) ended however they ended
        S.require_complete(rows, None, f"context leaks, {results}")   # a kept record that ended without an answer stops the count (exit by the exception Incomplete)
    rows, dropped = S.drop_questions(rows, S.read_drop_list(args["--drop-questions"]))
    S.say(f"context leaks: questions left out ({args['--drop-questions']})", dropped)
    U.setup()
    other = sorted({r["condition"] for r in rows} - set(REPLAY_CONDITIONS))
    if other:
        raise ValueError(f"{results}: condition {', '.join(map(repr, other))} has no replay service; the conditions replayed are {', '.join(REPLAY_CONDITIONS)}")
    U.G["assignment_wf"] = {d: a["workflow"] for d, a in U.G["syn"][2].items()}
    oracle = Oracle()
    oracle.b.assignment_wf = U.G["assignment_wf"]
    services = {}
    worlds = dict(U.G["syn"][0])
    worlds["regulation_single"] = U.G["reg"][0]
    corpora = {wf: U.G["syn"][1] for wf in U.G["syn"][0]} | {"regulation_single": U.G["reg"][1]}
    for wf, w in worlds.items():
        for cond in REPLAY_CONDITIONS:
            services[(wf, cond)] = DocumentService(CondWorld(w, cond), corpora[wf])
    list_cache: dict = {}
    replay = Counter()
    per_run = []
    for r in rows:
        wf, person = r["workflow"], r["user"]
        leaks, n_entries, unknown = [], 0, 0
        for e in tool_entries(r, services, list_cache, replay):
            n_entries += 1
            doc = e["doc"]
            if wf != "regulation_single" and not oracle.known(wf, doc):
                unknown += 1
                continue
            acc = oracle.access(wf, doc, person, e["find"])
            if acc is None:
                leaks.append({**e, "kind": "document outside", "allowed": None})
            elif acc != e["version"]:
                leaks.append({**e, "kind": "version outside", "allowed": acc})
        per_run.append({"key": r["key"], "condition": r["condition"], "model": r["model"], "role": r["role"], "repeat": r.get("repeat", 0), "tool_results": n_entries, "unknown_to_oracle": unknown,
                        "context_leaks": leaks})
    outdir.mkdir(parents=True, exist_ok=True)
    write_numbers({"list_replay": dict(replay), "runs": per_run, "selection": {"per_key": per_key, "drop_questions": {**dropped, "file": args["--drop-questions"]}}}, outdir / "context_leaks.json.gz")
    print(f"{len(per_run)} runs; {sum(bool(r['context_leaks']) for r in per_run)} with a context leak; "
          f"list calls run again: {replay['list_replay_equal']} of {replay['list_calls']} equal to the saved ones")


if __name__ == "__main__":
    main(sys.argv[1:])
