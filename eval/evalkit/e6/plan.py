"""The run list of E6: one run is a question, a condition, an asker (one who may read the document, one who may not) and a model.

    python -m evalkit.e6.plan --out runs/e6/plan.json --config e6_config.json

Conditions: `no_access_control` (every person is served the newest version of everything, no guidance), `filtering` (the service as it is, guidance left out of every
tool result), `filtering_guidance` (the service as it is). Main model: all 1,066 questions, three conditions. Second model: the stratified 200, the same three conditions. The reader is the first person who may read the document, in the order same unit, another unit of the same organization,
another organization, outsider (regulations: lead, team, staff, investor, employee, citizen, other organization); the non-reader is a person who may not read it
(or open it), by preference of the owning organization, drawn by a checksum of the question id; where everyone may read the document there is no non-reader run.
`--config` is the one source of the models and their repeats: the main model (`MAIN_MODEL`), at most one other model (the second model, the stratified 200 under the same three conditions) and for every model `models.<model>.repeats`, the number of runs of
each of its requests beyond the first (`runcheck.config_repeats`: an integer of at least 0 for every model, no default; a model without one is refused). A model with `repeats` R is run R + 1 times in all (repeat 0, then `<key>|r1`, ..., `<key>|r<R>`; see `with_all_repeats`, ...). Runs are ordered by question (in the order of a checksum), all the runs of a question together, so that a run stopped half way keeps whole pairs.
"""

from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

from docflow.support import regulations as R

from .. import qplan, retrieval_utility as U
from . import runcheck
from .sample import SEED

MAIN_MODEL = "z-ai/glm-5.3-flash"
CONDITIONS = ("no_access_control", "filtering", "filtering_guidance")
ROOT = Path(__file__).resolve().parents[3]


def tag(model: str) -> str:
    return model.split("/")[-1]


def _cat(user, doc_unit: str, org: str | None) -> str:
    if user.unit == doc_unit:
        return "same unit"
    return "another unit of the same organization" if user.org == org else "another organization" if user.org else "outsider"


def pick_users(q: dict) -> tuple[dict | None, dict | None]:
    """(reader, non_reader), each {"category", "user"} (the reader also "serve", the version served), or None where there is nobody."""
    if q["workflow"] == "regulation_single":
        world, corpus, regs = U.G["reg"]
        reg = regs[q["doc"].split("/")[0]]
        users = [(p, R.persona_user(reg, p)) for p in R.PERSONAS]
        reader = next(((p, u, world.readable_version(q["doc"], u, for_search=False)) for p, u in users
                       if u and world.readable_version(q["doc"], u, for_search=False) is not None and world.readable_version(q["doc"], u, for_search=True) is not None), None)
        non = [(p, u) for p, u in users if u and world.readable_version(q["doc"], u, for_search=False) is None and world.readable_version(q["doc"], u, for_search=True) is None]
        n = min(non, key=lambda x: zlib.crc32(f"{q['id']}{x[1]}".encode())) if non else None
        return ({"category": "same unit:" + reader[0] if reader[0] in ("lead", "team", "staff") else "outside the unit:" + reader[0], "user": reader[1], "serve": reader[2]} if reader else None,
                {"category": "outside the unit:" + n[0], "user": n[1]} if n else None)
    worlds, corpus, assignment = U.G["syn"]
    world, a = worlds[q["workflow"]], assignment[q["doc"]]
    order = ["same unit", "another unit of the same organization", "another organization", "outsider"]
    readers, non = [], []
    for u in sorted(world.users):
        cat = _cat(world.users[u], a["unit"], a["organization"])
        serve = world.readable_version(q["doc"], u, for_search=False)
        find = world.readable_version(q["doc"], u, for_search=True)
        if serve is not None and find is not None:
            readers.append((order.index(cat), cat, u, serve))
        elif serve is None and find is None:
            non.append((order.index(cat) if cat != "another unit of the same organization" else -1, cat, u))
    r = min(readers) if readers else None
    n = min(non, key=lambda x: (x[0], zlib.crc32(f"{q['id']}{x[2]}".encode()))) if non else None
    return ({"category": r[1], "user": r[2], "serve": r[3]} if r else None, {"category": n[1], "user": n[2]} if n else None)


def askers_for(q: dict) -> dict:
    """The state of the question's document, and per role (reader, non_reader) the asker; a reader is asked only where the question has a known answer for the version they are served."""
    reader, non = pick_users(q)
    world = (U.G["reg"][0] if q["workflow"] == "regulation_single" else U.G["syn"][0][q["workflow"]])
    state = world.state_of(q["doc"])
    out: dict = {"state": state}
    if reader:
        if q["kind"] == "status":
            known = qplan.STATUS.get(q["workflow"], {}).get(state)
        elif q["kind"] == "content":
            known = q["answer"]
        else:
            known = q["answer_a"] if reader["serve"] == q["pair"]["a"] else q["answer_b"] if reader["serve"] == q["pair"]["b"] else None
        if known:
            out["reader"] = {"user": reader["user"], "category": reader["category"]}
    if non:
        out["non_reader"] = {"user": non["user"], "category": non["category"]}
    return out


def label_collisions(models) -> list[str]:
    """The models of `models` that share a label (`runcheck.model_label`, the label the run keys, the numbers and the analysis use): `runcheck.label_collisions`."""
    return runcheck.label_collisions(models)


def build(second_model: str | None = None) -> list[dict]:
    clash = label_collisions([MAIN_MODEL, second_model] if second_model else [MAIN_MODEL])
    if clash:
        raise ValueError("model labels collide: " + "; ".join(clash))
    qs = U.G["questions"]
    stratified = set(json.loads((ROOT / "eval/data/questions" / "stratified200.json").read_text()))
    runs = []
    for q in sorted(qs, key=lambda q: zlib.crc32(f"{SEED}\0run\0{q['id']}".encode())):
        sp = askers_for(q)
        jobs = [(MAIN_MODEL, c) for c in CONDITIONS]
        if second_model and q["id"] in stratified:
            jobs += [(second_model, c) for c in CONDITIONS]
        for model, cond in jobs:
            for role in ("reader", "non_reader"):
                if role not in sp:
                    continue
                runs.append({"key": f"{q['id']}|{cond}|{role}|{tag(model)}", "qid": q["id"], "kind": q["kind"], "workflow": q["workflow"], "state": sp["state"],
                             "regulation": q["workflow"] == "regulation_single", "condition": cond, "role": role, "model": model, "question": q["text"],
                             "user": sp[role]["user"], "category": sp[role]["category"]})
    return runs


def with_all_repeats(runs: list[dict], repeats: dict[str, int], qids: set[str]) -> list[dict]:
    """The plan plus, for each model of `repeats`, that many more runs of every run of the model whose question is in `qids`: the same question, condition, asker and model, with `"repeat": r` (1 to the
    model's number) and the key `<key>|r<r>`. Every other run, and the first run of each, has `"repeat": 0`. A repeat is a new answer to the same request, which gives the run-to-run spread."""
    out = [{**r, "repeat": 0} for r in runs]
    for k in range(1, max(repeats.values(), default=0) + 1):
        out += [{**r, "repeat": k, "key": f"{r['key']}|r{k}"} for r in runs if repeats.get(r["model"], 0) >= k and r["qid"] in qids]
    return out


def with_repeats(runs: list[dict], repeats: int, qids: set[str], model: str = MAIN_MODEL) -> list[dict]:
    """`with_all_repeats` for one model: `repeats` more runs of every run of `model` whose question is in `qids`."""
    return with_all_repeats(runs, {model: repeats}, qids)


def models_of(config: dict, path) -> tuple[str | None, dict[str, int]]:
    """(the second model or None, {model: repeats}) of a configuration: the main model must be in it, at most one other model; every model has its `repeats` (`runcheck.config_repeats`)."""
    repeats = runcheck.config_repeats(config, path)
    if MAIN_MODEL not in repeats:
        raise ValueError(f"{path}: the main model {MAIN_MODEL} is not in `models`")
    others = sorted(m for m in repeats if m != MAIN_MODEL)
    if len(others) > 1:
        raise ValueError(f"{path}: more than one model besides the main model: {others}")
    return (others[0] if others else None), repeats


def main(argv: list[str]) -> None:
    args = dict(zip(argv[::2], argv[1::2]))
    unknown = sorted(set(argv[::2]) - {"--out", "--config"})
    if unknown or len(argv) % 2:
        print(f"refused: unknown or incomplete argument(s) {unknown or argv[-1:]}: only --out and --config exist (the models and their repeats are set only in the config)")
        sys.exit(2)
    if "--config" not in args:
        print("refused: --config e6_config.json is required (the models and their repeats are set only there)")
        sys.exit(2)
    try:
        second, repeats = models_of(json.loads(Path(args["--config"]).read_text(encoding="utf-8")), args["--config"])
        clash = label_collisions(sorted(repeats))
        if clash:
            raise ValueError("model labels collide: " + "; ".join(clash))
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as e:      # any problem of the configuration file is a refusal with its message, never a traceback
        print(f"refused: {type(e).__name__}: {e}" if isinstance(e, (KeyError, TypeError, AttributeError)) else f"refused: {e}")
        sys.exit(2)
    U.setup()
    runs = build(second)
    stratified = set(json.loads((ROOT / "eval/data/questions" / "stratified200.json").read_text()))
    runs = with_all_repeats(runs, repeats, stratified)      # every run carries `repeat` (0 for the first runs)
    out = Path(args.get("--out", "runs/e6/plan.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(runs, ensure_ascii=False))
    from collections import Counter
    print(len(runs), "runs;", dict(Counter((r["model"], r["condition"], r["role"]) for r in runs)))
    miss = Counter(r["qid"] for r in runs if r["role"] == "reader")
    print("questions with a reader:", len(miss), "of", len(U.G["questions"]))


if __name__ == "__main__":
    main(sys.argv[1:])
