"""The concurrency source of a restored union snapshot (evalkit.concurrency.snapshot_source): the contract rows on the fake snapshot, the rows of the generated and
the regulation documents, the flags, identity with the E5 source at x0 (real data), and planted faults the source or the rig's start check must catch.

Tests with no data run anywhere; those that read eval/data (the regulation set, the E5 world) are skipped without it. Run with PYTHONPATH=src:eval:tests."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

import union_fixture  # noqa: F401
from evalkit.concurrency import snapshot_source as SS, source as source_mod
from evalkit.scaling import union as U, union_ids
from scaleload_support import cells_of
from union_snapshot_fake import FakeSnapshot

ROOT = Path(__file__).resolve().parents[1]
HAS_REGS = (ROOT / "eval/data/regulations/plan.json").exists()
needs_regs = pytest.mark.skipif(not HAS_REGS, reason="the regulation set is not here")


class SafeFake(FakeSnapshot):
    """The fake with a `world()` that builds a new world instead of copying the built one: `copy.deepcopy` of a World stops on its reader-writer lock
    ("cannot pickle '_thread.lock' object"), which is also why the fake's own interface tests fail."""
    def world(self):
        import union_fixture as F
        from evalkit.scaling import growth
        ws = F.worlds()
        pool = growth.Pool(self._dir / "pool") if self.size > 1 else None
        return U.build(ws, self.size, pool, meta=F.meta(ws)).world


@pytest.fixture(scope="module")
def snap():
    return SafeFake(size=2)


# ── the contract on the fake ────────────────────────────────────────────────────────────────────────────────────────────────


# ── the generated documents' rows ───────────────────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def manifest(snap, tmp_path):
    cells, regs = cells_of(snap.built)
    U.write_manifest(snap.built, tmp_path / "m", cells, regs)
    templates = {r["doc"]: r for r in snap.manifest_rows()}
    return tmp_path / "m", templates


def test_a_generated_document_is_its_templates_row_with_its_own_id_and_text_file(manifest):
    d, templates = manifest
    rows = SS.generated_rows(d, templates)
    man = json.loads((d / U.MANIFEST).read_text())
    assert [r["doc"] for r in rows] == [m["doc"] for m in man["documents"]] and rows
    chunks = str((d / U.CHUNKS).resolve())
    for r, m in zip(rows, man["documents"]):
        t = templates[m["template"]]
        assert r["text_file"] == chunks and Path(r["text_file"]).is_absolute() and (source_mod.DATA / r["text_file"]) == Path(chunks)
        assert {k: v for k, v in r.items() if k not in ("doc", "text_file")} == {k: v for k, v in t.items() if k not in ("doc", "text_file")}
    source_mod.check_rows(rows)


def test_the_rows_of_each_kind_are_taken_apart(manifest):
    d, templates = manifest
    man = json.loads((d / U.MANIFEST).read_text())
    cell, reg = (sum(1 for m in man["documents"] if (("regulation" in m) == want)) for want in (False, True))
    assert len(SS.generated_rows(d, templates, kind="cell")) == cell and len(SS.generated_rows(d, templates, kind="regulation")) == reg
    assert cell + reg == len(man["documents"])


def _edit_manifest(d, fn):
    p = d / U.MANIFEST
    man = json.loads(p.read_text())
    fn(man)
    p.write_text(json.dumps(man))


def test_a_chunks_file_that_is_not_the_manifests_is_refused(manifest):
    d, templates = manifest
    f = d / U.CHUNKS
    lines = gzip.decompress(f.read_bytes()).decode().splitlines()
    f.write_bytes(gzip.compress(("\n".join(lines[1:]) + "\n").encode()))
    with pytest.raises(SS.ManifestError, match="sha256"):
        SS.generated_rows(d, templates)


def test_a_template_without_a_row_is_refused(manifest):
    d, templates = manifest
    man = json.loads((d / U.MANIFEST).read_text())
    gone = man["documents"][0]["template"]
    with pytest.raises(SS.ManifestError, match="has no oracle row"):
        SS.generated_rows(d, {k: v for k, v in templates.items() if k != gone})


def test_a_cell_of_another_workflow_or_with_other_attributes_is_refused(manifest):
    d, templates = manifest
    cell_doc = next(i for i, m in enumerate(json.loads((d / U.MANIFEST).read_text())["documents"]) if "cell" in m)
    _edit_manifest(d, lambda man: man["documents"][cell_doc]["cell"].update(workflow="no_such_workflow"))
    with pytest.raises(SS.ManifestError, match="runs no_such_workflow"):
        SS.generated_rows(d, templates)
    _edit_manifest(d, lambda man: man["documents"][cell_doc]["cell"].update(workflow=templates[man["documents"][cell_doc]["template"]]["workflow"], attrs={"x": "y"}))
    with pytest.raises(SS.ManifestError, match="attributes"):
        SS.generated_rows(d, templates)


def test_a_version_without_text_and_a_document_named_twice_are_refused(manifest):
    d, templates = manifest
    _edit_manifest(d, lambda man: man["documents"][0].update(versions=man["documents"][0]["versions"] + 1))
    with pytest.raises(SS.ManifestError, match="no text of version"):
        SS.generated_rows(d, templates)
    _edit_manifest(d, lambda man: (man["documents"][0].update(versions=man["documents"][0]["versions"] - 1), man["documents"].append(dict(man["documents"][0]))))
    with pytest.raises(SS.ManifestError, match="twice"):
        SS.generated_rows(d, templates)


def test_a_manifest_row_with_neither_cell_nor_regulation_is_refused(manifest):
    d, templates = manifest
    _edit_manifest(d, lambda man: man["documents"][0].pop("cell", None) or man["documents"][0].pop("regulation", None))
    with pytest.raises(SS.ManifestError, match="neither a placement cell nor a regulation"):
        SS.generated_rows(d, templates)


# ── the regulation documents' rows, against the engine and the oracle ──────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def regulations():
    from docflow import Machine
    from docflow.support import regulations as R

    plan, docs = R.load(ROOT / "eval/data/regulations")
    world = R.build_world({"regulation_single": Machine.load(ROOT / "workflows" / "regulation_single.yml")}, plan, docs, release_by="anyone", approve_by="anyone")
    return plan, docs, world


@needs_regs
def test_the_regulation_rows_replayed_by_the_oracle_agree_with_the_regulation_world(regulations):
    """The rows are the creation, uploads, submission and host events of `build_world`; the oracle replays them and must stand where the engine stands."""
    from evalkit.concurrency import rig as rig_mod

    plan, docs, world = regulations
    rows = SS.regulation_originals(plan, docs, union_ids.Ids(set(), set()), {w: (x.org, dict(x.members), dict(x.group_roles)) for w, x in world.workspaces.items()})
    source_mod.check_rows(rows)
    assert [r["doc"] for r in rows] == sorted(world.documents) and source_mod.match_world(rows, world) == []
    orc = rig_mod.OracleWorld.from_manifest(json.loads(json.dumps(rows)), rig_mod.people_of(world))
    assert {d: od.state for d, od in orc.docs.items()} == {d: world.state_of(d) for d in world.documents}
    assert {d: od.version for d, od in orc.docs.items()} == {d: world.documents[d].timeline.version for d in world.documents}
    assert {r["state"] for r in plan["regulations"]} >= {"in_force", "amended", "repealed"}  # the plan exercises the host events, or this test shows nothing
    assert orc.agree_at_start(world) == []


@needs_regs
def test_the_regulation_rows_name_the_unions_ids_where_a_person_or_workspace_is_qualified(regulations):
    plan, docs, world = regulations
    plain = SS.regulation_originals(plan, docs, union_ids.Ids(set(), set()))
    ids = union_ids.Ids({"inv", "lead_" + plan["regulations"][0]["unit"]}, {"ws-O1"})
    qual = SS.regulation_originals(plan, docs, ids)
    assert [r["doc"] for r in qual] == [r["doc"] for r in plain]
    seen = json.dumps(qual)
    assert "inv@regulation_single" in seen and "ws-O1@regulation_single" in seen
    assert "@" not in json.dumps(plain)
    assert all(r["workspace"] == ("ws-O1@regulation_single" if r["workspace_def"]["org"] == "O1" else "ws-O2") for r in qual)


@needs_regs
def test_a_regulation_without_a_text_in_the_set_is_refused(regulations):
    plan, docs, _ = regulations
    with pytest.raises(SS.ManifestError, match="holds no text"):
        SS.regulation_originals(plan, [d for d in docs if d["doc"] != "reg-0001/text"], union_ids.Ids(set(), set()))


# ── the flags ─────────────────────────────────────────────────────────────────────────────────────────────────────────────


# ── identity with the E5 source at x0 (real data) and the faults the rig's start check catches ─────────────────────────────


# ── the one corpus the rig reads ───────────────────────────────────────────────────────────────────────────────────────────


