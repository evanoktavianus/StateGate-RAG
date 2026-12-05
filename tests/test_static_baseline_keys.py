"""The stable keys of the state-blind baseline numbers (`numbers` in static.json, numbers.csv) and STATIC_KEYS.md that documents every key pattern, on a small synthetic grid."""

import csv
import json
import math
from pathlib import Path

import pytest

from evalkit import numbers_out as N
from evalkit import static_baseline as S

DOC = Path(S.__file__).with_name("STATIC_KEYS.md")
WFS = ("card1_policy_analysis_simple", "knowledge_asset")
STATES = {"card1_policy_analysis_simple": ["working_document", "finalized", "working_document", "finalized"], "knowledge_asset": ["working", "disseminated", "working", "quality_assurance"]}
CLASSES = {"a": "author same-org owning-unit no-role", "v": "same-org other-unit role:viewer", "x": "other-org other-unit no-role", "o": "no-org no-unit no-role"}
PUBLISHED = {"finalized", "disseminated"}
PLACE = {**{w: "{scope}" for w in ("all", *WFS)}, **{p: "{policy}" for p in S.POLICY_KEYS.values()},
         **{r: "{relation}" for r in S.RELATIONS.values()}, **{slug: "{grouping}" for slug in (N.slug(g) for g in S.GROUPINGS)}, "all_requests": "{request_set}", "reads": "{request_set}",
         "newest": "{outcome}", "refuse": "{outcome}", "version_2": "{outcome}", "serve_unrestricted": "{rule}", "newest_only_k_le_v": "{rule}"}


def grid(workflow):
    """Two paths of four steps; the author reads everything, the viewer reads in a published state, the others never. The unrestricted run returns the newest version to every request."""
    own, off = [], []
    for path in ("p0", "p1"):
        for index, state in enumerate(STATES[workflow]):
            version = 1 + index // 2
            for person, cls in CLASSES.items():
                for channel, target in (("get", "doc"), ("list", "-"), ("get_version", "doc@1"), ("action", "step")):
                    read = channel != "action"
                    allowed = person == "a" or (person == "v" and state in PUBLISHED)
                    want = [["doc", 1 if channel == "get_version" else version]] if read and allowed else []
                    got = [["doc", 1 if channel == "get_version" else version]] if read else []
                    base = {"workflow": workflow, "path": path, "index": index, "state": state, "class": cls, "person": person, "channel": channel, "target": target, "want": want}
                    own.append({**base, "got": want, "leak": False})
                    off.append({**base, "got": got, "leak": bool({tuple(x) for x in got} - {tuple(x) for x in want})})
    return own, off


@pytest.fixture()
def result(tmp_path, monkeypatch):
    for i, w in enumerate(WFS):
        d = tmp_path / ("e1" if i == 0 else "e2")
        d.mkdir(exist_ok=True)
        own, off = grid(w)
        (d / f"{w}.json").write_text(json.dumps({"records": own}))
        (d / f"{w}.baseline.json").write_text(json.dumps({"records": off}))
    monkeypatch.setattr(S, "RUNS", tmp_path)
    monkeypatch.setattr(S, "WORKFLOWS", WFS)
    assert S.main(["--out", str(tmp_path / "out" / "static.json")]) == 0
    return json.loads((tmp_path / "out" / "static.json").read_text()), tmp_path / "out"


def test_the_key_patterns_of_the_numbers_equal_the_patterns_in_the_md(result):
    empty = {**result[0], "leak_by_asker_unit": {s: {r: [0, 0] for r in S.RELATIONS.values()} for s in ("all_requests", "reads")}}     # a grid with no request of any asker
    got = N.patterns(result[0]["numbers"], PLACE) | N.patterns(S.numbers(empty), PLACE)
    assert S.numbers(empty)["static.leak_by_asker_unit.reads.min_share"] is None and S.numbers(empty)["static.leak_by_asker_unit.reads.min_share.reason"]
    assert got - N.documented(DOC) == set(), "keys that STATIC_KEYS.md does not list"
    assert N.documented(DOC) - got == set(), "patterns listed in STATIC_KEYS.md that no key has"


def test_the_numbers_are_the_counts_of_the_result_and_the_csv_has_the_same_keys(result):
    res, out = result
    n = res["numbers"]
    assert n["static.all.read_requests"] == res["all"]["read_requests"] == 192 and n["static.all.classes"] == 8
    assert n["static.all.policy.stategate.failed_requests"] == 0 and n["static.all.policy.permissive.wrongful_allow"] == res["all"]["permissive"]["wrongful_allow"] > 0
    assert n["static.all.policy.permissive.share_failed"] == pytest.approx(res["all"]["permissive"]["failed_requests"] / 192)
    assert n["static.all.policy.best_state_blind.failed_requests"] <= n["static.all.policy.best_state_blind_allow_or_deny.failed_requests"] <= n["static.all.policy.permissive.failed_requests"]
    assert n["static.all.classes_whose_access_changes"] == 2 and n["static.all.share_classes_whose_access_changes"] == 0.25      # the viewer class of each workflow
    assert n["static.lattice.all.class.groups"] == 8 and n["static.lattice.all.class.either"] == n["static.lattice.all.class.fixed_outcomes"]
    assert n["static.lattice.all.person_x_document_x_channel_x_named_version.either"] <= n["static.lattice.all.class.either"]
    assert n["static.leak_by_asker_unit.all_requests.owning_unit.requests"] == 64 and n["static.leak_by_asker_unit.all_requests.owning_unit.leaking_requests"] == 0
    assert n["static.leak_by_asker_unit.all_requests.no_org.share_leaking"] == 0.75 and n["static.leak_by_asker_unit.reads.no_org.share_leaking"] == 1.0
    assert n["static.leak_by_asker_unit.all_requests.min_share"] == 0.0 and n["static.leak_by_asker_unit.all_requests.max_share"] == 0.75
    assert n["static.sanity_checks.passed"] is True
    rows = list(csv.DictReader((out / "numbers.csv").open()))
    assert [r["key"] for r in rows] == list(n)


def test_every_value_is_a_number_bool_string_or_null_and_a_null_has_a_reason(result):
    n = result[0]["numbers"]
    for k, v in n.items():
        assert v is None or isinstance(v, (bool, int, float, str)) and not (isinstance(v, float) and not math.isfinite(v)), k
        if v is None:
            assert n[k + ".reason"], k


def test_a_person_class_that_names_no_relation_to_the_owning_unit_is_refused():
    assert S.asker_relation("author same-org owning-unit no-role") == "owning_unit" and S.asker_relation("same-org other-unit role:viewer") == "same_org_other_unit"
    with pytest.raises(ValueError):
        S.asker_relation("stranger no-role")
