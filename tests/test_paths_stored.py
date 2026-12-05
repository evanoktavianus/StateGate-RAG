"""The stored path table (eval/results/paths.json) is the one evalkit.paths makes from this tree: every path and every row, apart from the
time each set took to make."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).parent.parent


def _without_time(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in row.items() if k != "seconds"} for row in rows]


def test_the_stored_path_table_is_the_one_this_tree_makes(monkeypatch):
    monkeypatch.setenv("STATEGATE_PATHS_CACHE", "off")
    from evalkit import paths

    stored = json.loads((ROOT / "eval" / "results" / "paths.json").read_text(encoding="utf-8"))
    sets = [paths.generate(n) for n in paths.WORKFLOWS]
    fresh = {"workflows": [ps.table_row() for ps in sets], "paths": {ps.workflow: [p.to_json() for p in ps.paths] for ps in sets}}
    fresh = json.loads(json.dumps(fresh))  # the same types the stored file holds
    assert sorted(stored) == sorted(fresh)
    assert sorted(stored["paths"]) == sorted(paths.WORKFLOWS)  # no path set of a workflow the tree does not have
    assert _without_time(stored["workflows"]) == _without_time(fresh["workflows"])
    for name in paths.WORKFLOWS:
        assert stored["paths"].get(name) == fresh["paths"][name], name


def test_the_stored_paths_cover_every_state_transition_pair_and_option_of_every_workflow():
    """Every workflow: all its states, all its transitions, all its pairs of consecutive transitions and all its choice options are on a path. A pair
    is left out of the count only when no document can meet the guards (`when`/`unless`) of both its transitions, and then it is named with that reason."""
    stored = json.loads((ROOT / "eval" / "results" / "paths.json").read_text(encoding="utf-8"))
    from evalkit import paths

    assert sorted(r["workflow"] for r in stored["workflows"]) == sorted(paths.WORKFLOWS)
    for row in stored["workflows"]:
        for measure in ("states", "edges", "edge_pairs", "options"):
            covered, total = row[measure]
            assert covered == total, (row["workflow"], measure, row[measure])
        for x in row["excluded_pairs"]:
            assert x["reason"].startswith("no document meets the `when`/`unless` of both"), (row["workflow"], x)
