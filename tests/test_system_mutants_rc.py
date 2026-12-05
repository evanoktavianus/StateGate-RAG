"""`evalkit.system_mutants_rc`: the planted faults of the read pool, authentication, enforcement, who-terms and the document service."""

import shutil
from pathlib import Path

import pytest

from evalkit import system_mutants_rc as rc

ROOT = Path(__file__).resolve().parents[1]


def test_each_fault_has_an_area_a_killer_and_a_unique_name():
    names = rc.fault_names()
    assert len(names) == len(set(names)) == 11
    for _n, area, _rel, _old, _new, grid, tests in rc.RC_MUTANTS:
        assert area in {"read pool", "authentication directory", "enforcement", "who-terms", "document service"} and (grid or tests)
        assert all((ROOT / t).exists() for t in tests)


@pytest.mark.parametrize("name", rc.fault_names())
def test_every_fault_matches_once_at_this_tree_and_still_compiles(name, tmp_path):
    shutil.copytree(ROOT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    rel = next(m[2] for m in rc.RC_MUTANTS if m[0] == name)
    before = (tmp_path / rel).read_text(encoding="utf-8")
    rc.apply(name, tmp_path)
    after = (tmp_path / rel).read_text(encoding="utf-8")
    assert after != before and (ROOT / rel).read_text(encoding="utf-8") == before
    compile(after, rel, "exec")


def test_a_copy_holds_the_top_files_tests_read(tmp_path):
    rc._copy(tmp_path, None)
    assert all((tmp_path / f).exists() for f in rc.TOP_FILES if (ROOT / f).exists())
