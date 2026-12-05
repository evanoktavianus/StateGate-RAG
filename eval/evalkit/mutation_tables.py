"""The tables of the workflow-file mutants: one row per mutant with each equivalence claim and its reason (`mutants.csv`), the scores per set and workflow
(`mutation_scores.csv`).

    python -m evalkit.mutation_tables [--results RESULTS.csv] [--equivalence FILE] [--out DIR]

Inputs:
  RESULTS.csv   the result of every mutant: columns id, set (sample, S1, S2, S2E), workflow, result (killed, survived) and killed_by (empty for a
                survivor; otherwise what killed it, beginning with `request grid`, `crash on the mutant only`, `further walk set`, `person-move walk
                set` or `added check`). Default: `eval/results/runs/mutation/results.csv`, the results of the mutation runs.
  --equivalence the mutants claimed equivalent (default `eval/results/runs/mutation/equivalence.csv`): workflow, id, set and the written reason
                (`equivalence_reason`).
Each mutant's operator, description and the elements it touches are those the mutant generators of the release make for its hash
(`evalkit.mutate.generate_mutants` for the sample, `evalkit.mutate_more.generate_set` for S1, S2 and S2E); a hash they do not make stops the
command. Its line is the line of the element it changes in the workflow file of the release.

Output in DIR (default `eval/results/runs/mutation/`): `mutants.csv`, 12 columns: id, set, file, line, element, operator, original, mutated,
result, killed_by, claimed_equivalent, equivalence_reason; `mutation_scores.csv`: per set and workflow, per set, per workflow and over all, the
mutants killed by the request grid (crash kills included), by walk sets (further and person-move) and by added checks, the claimed equivalent,
and the raw scores (killed by the grid / by the grid and walk sets / by all, over the mutants) and the score without the claimed equivalent
(killed over the mutants not claimed). It stops when a mutant is both killed and claimed, when a survivor is not claimed, when, in any row, killed and
claimed do not add up to the mutants (the tables are not written).
"""

from __future__ import annotations

import csv
import io
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "eval" / "results" / "runs" / "mutation"
WORKFLOWS_DIR = ROOT / "workflows"
NA = "not applicable"
SETS = ("sample", "S1", "S2", "S2E")
FIRST_WORKFLOW = "card1_policy_analysis_simple"
COLUMNS = ["id", "set", "file", "line", "element", "operator", "original", "mutated", "result", "killed_by", "claimed_equivalent", "equivalence_reason"]
SCORE_COLUMNS = ["set", "workflow", "mutants", "killed_by_request_grid", "killed_by_walk_sets", "killed_by_added_checks", "killed_all", "claimed_equivalent",
                 "raw_score_request_grid", "raw_score_request_grid_and_walk_sets", "raw_score", "score_without_claimed_equivalent"]


class TableError(ValueError):
    """The results and the claims do not give consistent tables."""


# ---------------------------------------------------------------- what killed a mutant
def stage(killed_by: str) -> str:
    """grid (the request grid, crash kills included), walk (a further or person-move walk set), check (an added check) or none."""
    if not killed_by:
        return "none"
    if re.match(r"(request grid|crash on the mutant only)", killed_by):
        return "grid"
    if re.match(r"(further walk set|person-move walk set)", killed_by):
        return "walk"
    if killed_by.startswith("added check"):
        return "check"
    raise TableError(f"what killed the mutant is not one of the known kinds: {killed_by!r}")


# ---------------------------------------------------------------- the change of a mutant
def element_of(desc: str) -> str:
    return "default_access" if desc == "default_access" else desc.split(": ", 1)[0]


def split_change(desc: str) -> tuple[str, str]:
    """(original, mutated) from the description `<element>: <before> -> <after>`; a description with no arrow gives no original (filled from the file)."""
    if desc == "default_access":
        return "default_access as in the file", "default_access flipped (deny <-> own)"
    rest = desc.split(": ", 1)[1] if ": " in desc else desc
    if " -> " not in rest:
        return "", rest
    left, right = rest.split(" -> ", 1)
    m = re.match(r"([a-z_.]+)(?: \(absent, = serve\))? ", left)
    return left, f"{m.group(1)} {right}" if m else right


# ---------------------------------------------------------------- line numbers in the workflow file
def _pairs(node):
    return node.value if isinstance(node, yaml.MappingNode) else []


def _child(node, key):
    for k, v in _pairs(node):
        if k.value == key:
            return k, v
    return None


def _key_line(node, key):
    for k, _ in _pairs(node):
        if k.value == key:
            return k.start_mark.line + 1
    return None


def line_of(root, element: str) -> int | None:
    """The line of `element` (as `evalkit.mutate_more.elements` names it) in the composed workflow file `root`."""
    el = element.split(" ")[0] if element else ""
    if el in ("initial", "default_access"):
        return _key_line(root, el)
    m = re.fullmatch(r"create(\.(\w+))?(\.(\w+))?", el)
    if m:
        c = _child(root, "create")
        if c is None:
            return None
        if not m.group(2):
            return _key_line(root, "create")
        sub = _child(c[1], m.group(2))
        if sub is None:
            return None
        return _key_line(c[1], m.group(2)) if not m.group(4) else _key_line(sub[1], m.group(4))
    m = re.fullmatch(r"attributes\.(\w+)", el)
    if m:
        a = _child(root, "attributes")
        return _key_line(a[1], m.group(1)) if a else None
    states = _child(root, "states")
    m = re.match(r"(\w+)(?:\.(access|on|guidance)(?:\[(\d+)\]|\.(\w+))?)?", el)
    if states is None or m is None:
        return None
    st = _child(states[1], m.group(1))
    if st is None:
        return None
    if not m.group(2):
        return _key_line(states[1], m.group(1))
    part = _child(st[1], m.group(2))
    if part is None:
        return _key_line(states[1], m.group(1))
    if not (m.group(3) or m.group(4)):
        return _key_line(st[1], m.group(2))
    if m.group(3):
        items = part[1].value if isinstance(part[1], yaml.SequenceNode) else []
        i = int(m.group(3))
        return items[i].start_mark.line + 1 if i < len(items) else None
    return _key_line(part[1], m.group(4)) or _key_line(st[1], m.group(2))


# ---------------------------------------------------------------- the mutants the generators make
def generated(workflow: str, workflows_dir: Path) -> dict[str, dict[str, dict]]:
    """{set: {hash: {op, desc, elements}}} of the mutants the release's generators make for the workflow file."""
    from . import mutate as M
    from .mutate_more import generate_set

    path = workflows_dir / f"{workflow}.yml"
    out = {"sample": {m["hash"]: {"op": m["op"], "desc": m["desc"], "elements": None} for m in M.generate_mutants(path) if "hash" in m}}
    for s in ("S1", "S2", "S2E"):
        out[s] = {m["hash"]: {"op": m["op"], "desc": m["desc"], "elements": m.get("elements")} for m in generate_set(s, path) if "hash" in m}
    return out


# ---------------------------------------------------------------- the tables
def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def mutant_rows(results: list[dict], claims: list[dict], workflows_dir: Path = WORKFLOWS_DIR, generators=None) -> list[dict]:
    generators = generators or generated
    claimed = {}
    for j in claims:
        k = (j["workflow"], j["id"])
        if k in claimed:
            raise TableError(f"claimed twice: {k}")
        claimed[k] = j
    seen, rows, made, roots, lines = set(), [], {}, {}, {}
    for r in results:
        wf, h, s = r["workflow"], r["id"], r["set"]
        if (wf, h) in seen:
            raise TableError(f"listed twice: {wf} {h}")
        seen.add((wf, h))
        if s not in SETS or r["result"] not in ("killed", "survived"):
            raise TableError(f"{wf} {h}: set {s!r}, result {r['result']!r}")
        if wf not in made:
            made[wf] = generators(wf, workflows_dir)
            text = (workflows_dir / f"{wf}.yml").read_text(encoding="utf-8")
            roots[wf], lines[wf] = yaml.compose(text), text.splitlines()
        g = made[wf].get(s, {}).get(h)
        if g is None:
            raise TableError(f"{wf} {h}: the generators of the release make no mutant of set {s} with this hash")
        killed_by = r.get("killed_by") or ""
        killed = r["result"] == "killed"
        if killed != bool(killed_by):
            raise TableError(f"{wf} {h}: result {r['result']} with killed_by {killed_by!r}")
        j = claimed.get((wf, h))
        if j and killed:
            raise TableError(f"{wf} {h} is claimed equivalent but killed ({killed_by}): the claim is wrong; change the claims")
        if not killed and not j:
            raise TableError(f"{wf} {h} survived and is not claimed equivalent: it needs a judgment")
        element = element_of(g["desc"]) if s == "sample" else (sorted(g["elements"])[0] if g["elements"] else "")
        line = line_of(roots[wf], element)
        orig, mut = split_change(g["desc"])
        if not orig:
            t = re.sub(r"\s+#\s.*\Z", "", lines[wf][line - 1] if line else "").strip()
            orig = f"line as in the file: {t}" if t else "[CHECK]"
        rows.append({"id": h, "set": s, "file": f"workflows/{wf}.yml", "line": "" if line is None else str(line), "element": element, "operator": g["op"],
                     "original": orig, "mutated": mut, "result": r["result"], "killed_by": killed_by or NA, "claimed_equivalent": "yes" if j else "no",
                     "equivalence_reason": (j["equivalence_reason"] if j else "") or NA,
                     "_workflow": wf, "_desc": g["desc"], "_stage": stage(killed_by)})
    missing = sorted(set(claimed) - seen)
    if missing:
        raise TableError(f"{len(missing)} claimed mutants are not in the results, e.g. {missing[:2]}")
    order = {s: i for i, s in enumerate(SETS)}
    rows.sort(key=lambda r: (order[r["set"]], r["_workflow"], int(r["line"] or 0), r["operator"], r["_desc"]))
    return rows


def _fmt(n: int, d: int) -> str:
    return "not defined (0/0)" if d == 0 else f"{n / d:.3f}"


def score_row(s: str, wf: str, rows: list[dict]) -> list:
    g, w, c = (sum(r["_stage"] == k for r in rows) for k in ("grid", "walk", "check"))
    k = g + w + c
    q = sum(r["claimed_equivalent"] == "yes" for r in rows)
    if k != sum(r["result"] == "killed" for r in rows) or k + q != len(rows):
        raise TableError(f"{s} {wf}: killed {k} and claimed {q} do not add up to the {len(rows)} mutants")
    n = len(rows)
    return [s, wf, n, g, w, c, k, q, _fmt(g, n), _fmt(g + w, n), _fmt(k, n), _fmt(k, n - q)]


def score_rows(rows: list[dict]) -> list[list]:
    wfs = sorted({r["_workflow"] for r in rows})
    if FIRST_WORKFLOW in wfs:
        wfs = [FIRST_WORKFLOW] + [w for w in wfs if w != FIRST_WORKFLOW]
    out = []
    for s in SETS:
        for w in wfs:
            rs = [r for r in rows if r["set"] == s and r["_workflow"] == w]
            if rs:
                out.append(score_row(s, w, rs))
        out.append(score_row(s, "all", [r for r in rows if r["set"] == s]))
    out += [score_row("all", w, [r for r in rows if r["_workflow"] == w]) for w in wfs]
    out.append(score_row("all", "all", rows))
    return out


def to_csv(header: list[str], rows: list[list]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()



def tables(results: list[dict], claims: list[dict], workflows_dir: Path = WORKFLOWS_DIR, generators=None) -> dict[str, str]:
    rows = mutant_rows(results, claims, workflows_dir, generators)
    return {"mutants.csv": to_csv(COLUMNS, [[r[c] for c in COLUMNS] for r in rows]), "mutation_scores.csv": to_csv(SCORE_COLUMNS, score_rows(rows))}


def main(argv: list[str]) -> None:
    args = list(argv)
    opts = {"--results": None, "--equivalence": str(FOLDER / "equivalence.csv"), "--out": str(FOLDER)}
    for k in opts:
        if k in args:
            i = args.index(k)
            opts[k] = args[i + 1]
            del args[i:i + 2]
    if args:
        raise SystemExit(__doc__)
    out = Path(opts["--out"])
    results = Path(opts["--results"]) if opts["--results"] else FOLDER / "results.csv"
    try:
        t = tables(read_csv(results), read_csv(Path(opts["--equivalence"])))
    except TableError as e:
        raise SystemExit(f"no tables: {e}")
    out.mkdir(parents=True, exist_ok=True)
    for name, text in t.items():
        out.joinpath(name).write_text(text, encoding="utf-8")
    last = t["mutation_scores.csv"].strip().splitlines()[-1].split(",")
    print(f"{out}/mutants.csv: {len(t['mutants.csv'].splitlines()) - 1} mutants; killed {last[6]}, claimed equivalent {last[7]}, raw score {last[10]}")


if __name__ == "__main__":
    main(sys.argv[1:])
