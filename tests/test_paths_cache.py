"""The path sets kept once made (`evalkit.paths.generate`): every kept set is byte for byte the set made afresh, a changed workflow file is never
given an old set, and nothing is kept inside the repository."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from evalkit import corpus as C
from evalkit import paths as P
from evalkit.worlds import load_spec

ROOT = Path(__file__).parent.parent


def dump(ps) -> str:
    return json.dumps({"paths": [p.to_json() for p in ps.paths], "edges": sorted(map(str, ps.uncoverable_edges.items())),
                       "pairs": sorted(map(str, ps.uncoverable_pairs.items())), "excluded": sorted(map(str, ps.excluded_pairs.items())),
                       "limits": sorted(map(str, ps.limits.items()))}, sort_keys=True)


@pytest.fixture
def kept(tmp_path, monkeypatch):
    monkeypatch.setenv("STATEGATE_PATHS_CACHE", str(tmp_path / "kept"))
    monkeypatch.setattr(P, "_KEPT", {})
    return tmp_path / "kept"


@pytest.mark.parametrize("workflow", P.WORKFLOWS)
def test_a_kept_path_set_is_the_set_made_afresh(workflow, kept):
    """For the world file's fixture and the fixture moved into a unit, with and without the upload rule: the set made afresh, the set made
    and kept, the set read back from memory and the set read back from the directory are the same bytes."""
    for spec in (load_spec(workflow), C.unit_spec(load_spec(workflow), "U2")):
        for upload_rule in (True, False):
            fresh = dump(P._generate(workflow, spec, upload_rule))
            assert dump(P.generate(workflow, spec, upload_rule)) == fresh
            assert dump(P.generate(workflow, spec, upload_rule)) == fresh  # from memory
            P._KEPT.clear()
            assert dump(P.generate(workflow, spec, upload_rule)) == fresh  # from the directory
    assert list(kept.glob("*.pickle"))


def test_every_call_gets_its_own_copy(kept):
    a = P.generate("card1_policy_analysis_simple")
    a.paths.clear()
    assert P.generate("card1_policy_analysis_simple").paths


def test_a_changed_workflow_file_is_never_given_the_set_of_the_old_one(kept, tmp_path):
    """The same fixture over a copy of the workflow file; the copy then changes (the path without a group is taken away): the set given is
    the one the changed file makes, not the one kept for the old file."""
    wf = "card2_policy_analysis_individual"
    copy = tmp_path / f"{wf}.yml"
    shutil.copy(ROOT / "workflows" / f"{wf}.yml", copy)
    spec = load_spec(wf)
    spec.workflow_file = copy
    before = dump(P.generate(wf, spec))
    text = copy.read_text()
    assert "submit_without_group" in text
    copy.write_text("\n".join(l for l in text.splitlines() if "submit_without_group:" not in l) + "\n")
    after = dump(P.generate(wf, spec))
    assert after == dump(P._generate(wf, spec, True)) and after != before


def test_the_kept_sets_are_outside_the_repository_and_leave_the_tree_clean(monkeypatch):
    monkeypatch.delenv("STATEGATE_PATHS_CACHE", raising=False)
    d = P.cache_dir().resolve()
    assert not d.is_relative_to(ROOT.resolve())
    if (ROOT / ".git").exists():
        before = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
        P.generate("regulation_single")
        assert subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout == before


def test_off_keeps_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("STATEGATE_PATHS_CACHE", "off")
    monkeypatch.setattr(P, "_KEPT", {})
    assert dump(P.generate("regulation_single")) == dump(P._generate("regulation_single", load_spec("regulation_single"), True)) and P._KEPT == {}


GUARDED = ["card2_policy_analysis_individual", "policy_analysis_team_single", "policy_analysis_other_unit_single", "card5_policy_analysis_sensitive"]


@pytest.mark.parametrize("workflow", P.WORKFLOWS)
def test_skipping_the_longer_walks_where_the_guards_rule_a_pair_out_changes_nothing(workflow, monkeypatch):
    """`_never_both` only saves time: for every workflow the set made with it is the set made trying the longer walks for every pair, and
    it skips them only for a pair the guards rule out."""
    skipped = dump(P._generate(workflow, load_spec(workflow), True))
    monkeypatch.setattr(P, "_never_both", lambda *a: False)
    tried = P._generate(workflow, load_spec(workflow), True)
    assert dump(tried) == skipped
    assert bool(tried.excluded_pairs) == (workflow in GUARDED)  # the workflows where a pair is ruled out


def test_a_fresh_clone_without_the_kept_sets_gives_the_same_bytes(kept, monkeypatch):
    """With the cache off (a fresh clone, or a release run) the set is the kept one, byte for byte, only made again."""
    wf = "policy_analysis_other_unit_single"
    with_cache = dump(P.generate(wf))
    monkeypatch.setenv("STATEGATE_PATHS_CACHE", "off")
    assert dump(P.generate(wf)) == with_cache


@pytest.mark.parametrize("module", ["evalkit.reproduce", "evalkit.system_mutants", "evalkit.coverage.final", "evalkit.paths"])
def test_the_runs_that_make_released_results_keep_nothing(module):
    """The first thing each of these does (after its docstring) is to switch the kept sets off: what they write is made afresh."""
    import ast
    import importlib
    import inspect
    import textwrap

    fn = ast.parse(textwrap.dedent(inspect.getsource(importlib.import_module(module).main))).body[0]
    body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))]
    body = [s for s in body if not isinstance(s, (ast.Import, ast.ImportFrom))]
    assert ast.unparse(body[0]) == "os.environ['STATEGATE_PATHS_CACHE'] = 'off'"
    if ast.get_docstring(fn) is not None:
        assert isinstance(fn.body[0], ast.Expr)  # the docstring comes first


def test_a_kept_set_never_gives_its_making_time_to_the_stored_table(kept, monkeypatch):
    """`python -m evalkit.paths` writes the seconds each set took: with the cache switched off by its main, they are measured, not read back."""
    import json as _json

    P.generate("card1_policy_analysis_simple")  # kept now
    calls = []
    real = P._generate
    monkeypatch.setattr(P, "_generate", lambda *a: calls.append(a) or real(*a))
    monkeypatch.setattr(P, "WORKFLOWS", ["card1_policy_analysis_simple"])
    out = kept.parent / "paths.json"
    P.main(["--json", str(out)])
    assert calls  # made afresh, not read from the kept sets


def test_a_cast_in_another_order_is_another_set(kept):
    """The order of the cast decides who acts first (the knowledge asset's variants first_c2 and first_c3): each gets its own set."""
    from evalkit.coverage import spec as cspec

    cov = cspec.load("knowledge_asset")
    a, b = cov.variants["first_c2"], cov.variants["first_c3"]
    assert P.cache_key("knowledge_asset", a, True) != P.cache_key("knowledge_asset", b, True)
    for v in (a, b):
        assert dump(P.generate("knowledge_asset", v)) == dump(P._generate("knowledge_asset", v, True))
