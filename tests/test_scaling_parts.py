"""The checks of runs made as parts on several machines (evalkit.scaling.parts): a joining tool that does not run in a clean tree of the parts'
commit, and a part whose commit record came from the environment, are refused."""
from pathlib import Path

import pytest

from evalkit.scaling import parts

CLEAN = {"commit": "c" * 40, "dirty": False, "dirty_reason": None, "tree_id": "t" * 64}


@pytest.mark.parametrize("tool,match", [
    ({"commit": "c" * 40, "dirty": True, "dirty_reason": "edited"}, "clean tree"),
    ({"commit": None, "dirty": None, "dirty_reason": "no git checkout and no COMMIT file"}, "clean tree"),
    ({"commit": "c" * 40, "dirty": False, "patched_files": ["src/docflow/engine.py"]}, "clean tree"),
    ({"commit": "d" * 40, "dirty": False, "dirty_reason": None, "tree_id": "t" * 64}, "the parts were made at"),
    ({"commit": "c" * 40, "dirty": False, "dirty_reason": None, "tree_id": "u" * 64}, "another tree"),
    ({"commit": "c" * 40, "dirty": False, "dirty_reason": None, "tree_id": "t" * 64,
      "source": "git (record passed in the environment, matched against the tree)"}, "from the environment"),
])
def test_the_join_is_written_only_from_a_clean_tree_of_the_parts_commit(tool, match):
    with pytest.raises(SystemExit, match=match):
        parts.require_own_tree({"joined": {"tool": dict(tool), "commit": "c" * 40, "tree_id": "t" * 64}})
    parts.require_own_tree({"joined": {"tool": dict(CLEAN), "commit": "c" * 40, "tree_id": "t" * 64}})


def test_a_part_whose_commit_record_came_from_the_environment_is_refused():
    machine = {"provenance": dict(CLEAN), "data_sha": "d" * 64}
    runs = [{"machine": dict(machine)}, {"machine": {**machine, "provenance": {**CLEAN, "source": "COMMIT file (record passed in the environment, matched against the tree)"}}}]
    with pytest.raises(SystemExit, match="from the environment"):
        parts.check_machines([Path("a.json"), Path("b.json")], runs)
    assert parts.check_machines([Path("a.json"), Path("b.json")], [runs[0], runs[0]]) == ("c" * 40, "t" * 64)
