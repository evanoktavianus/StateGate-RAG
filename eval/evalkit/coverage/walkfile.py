"""Walk sets as files: made once, read by every worker, and hashed.

`write(dir, workflow, sets)` stores each set of `suite.build_sets` as `<workflow>__<label>.json` (the steps of every walk, its attributes and its id) and returns
one manifest row per file with the sha256 of its bytes. `read(path)` gives the set back (the fixtures are rebuilt from the world file and the variant's name, and refused if they are not the ones the walks were made for).
`manifest_hash(dir)` is one sha256 over every row of the manifest, the bytes of every file checked: it names the walks of a run. `verify(dir)` gives the rows after that check.
"""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

from ..paths import Path_
from ..replay import Step
from . import spec as spec_mod
from .suite import CoverageSet


def fname(workflow: str, label: str) -> str:
    return f"{workflow}__{label.replace(':', '_')}.json"


def cast_sha256(spec) -> str:
    """A hash of what the walks of a set were made for: the cast, the workspaces, the document and how it is created (from the world file and the scenario it reuses), and the workflow file."""
    plain = {k: getattr(spec, k) for k in ("workflow", "people", "workspaces", "workspace", "doc_id", "owner", "creator", "invited", "assign", "attrs")}
    plain["workflow_file_sha256"] = hashlib.sha256(spec.workflow_path.read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(plain, sort_keys=True, default=str).encode()).hexdigest()


def to_json(workflow: str, s: CoverageSet) -> dict:
    return {"workflow": workflow, "label": s.label, "variant": s.variant, "notes": s.notes, "cast_sha256": cast_sha256(s.spec),
            "walks": [{"id": w.id, "attrs": w.attrs, "why": w.why, "steps": [x.to_json() for x in w.steps]} for w in s.walks]}


@functools.lru_cache(maxsize=None)
def _coverage(workflow: str):
    return spec_mod.load(workflow)


def from_json(d: dict) -> CoverageSet:
    walks = [Path_(w["id"], w["attrs"], [Step(x["actor"], x["action"], x["input"], x["event"]) for x in w["steps"]], [], w["why"]) for w in d["walks"]]
    spec = _coverage(d["workflow"]).spec_of(d["variant"])
    if d.get("cast_sha256") != cast_sha256(spec):
        raise ValueError(f"{d['workflow']} {d['label']}: the walks were made for another cast or workflow file than the ones in this tree")
    return CoverageSet(d["label"], d["variant"], spec, walks, d.get("notes") or {})


def write(out: Path, workflow: str, sets: list[CoverageSet]) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in sets:
        data = json.dumps(to_json(workflow, s), sort_keys=True, separators=(",", ":")).encode()
        name = fname(workflow, s.label)
        (out / name).write_bytes(data)
        rows.append({"file": name, "workflow": workflow, "set": s.label, "walks": len(s.walks), "notes": s.notes, "sha256": hashlib.sha256(data).hexdigest()})
    return rows


def read_checked(walks_dir: Path, file: str) -> CoverageSet:
    """One set from a directory of walk files, its bytes checked against the manifest."""
    row = next(r for r in json.loads((Path(walks_dir) / "manifest.json").read_text()) if r["file"] == file)
    data = (Path(walks_dir) / file).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"{file} differs from the manifest")
    return from_json(json.loads(data))


def read(path: Path) -> CoverageSet:
    return from_json(json.loads(Path(path).read_bytes()))


def set_hash(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(sorted((r["file"], r["sha256"]) for r in rows)).encode()).hexdigest()


def verify(walks_dir: Path) -> list[dict]:
    """The manifest rows of a directory of walk files, after checking the bytes of every file against them. Raises if a file is missing or differs."""
    rows = json.loads((Path(walks_dir) / "manifest.json").read_text())
    for r in rows:
        data = (Path(walks_dir) / r["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != r["sha256"]:
            raise ValueError(f"{r['file']} differs from the manifest")
    return rows


def manifest_hash(walks_dir: Path) -> str:
    """The one hash of a set of walk files: over every file of the manifest, whatever subset a run uses (the bytes are checked)."""
    return set_hash(verify(walks_dir))
