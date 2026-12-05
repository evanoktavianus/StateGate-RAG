"""`evalkit.system_mutants_bundle`: faults put into a copy of a bundle tree, and the tests run on the clean copy and on each fault."""

import pytest

from evalkit import system_mutants_bundle as smb


def test_every_fault_has_an_expected_killer_and_a_unique_name():
    names = smb.fault_names()
    assert len(names) == len(set(names)) == 12 and set(smb.EXPECTED) == set(names)


def fake_tree(tmp_path):
    t = tmp_path / "tree"
    (t / "src").mkdir(parents=True)
    (t / "src" / "m.py").write_text("X = 1\n")
    (t / "tests").mkdir()
    (t / "tests" / "test_m.py").write_text("from m import X\n\ndef test_x():\n    assert X == 1\n")
    (t / "pyproject.toml").write_text("")
    return t


def test_a_fault_is_killed_by_a_test_that_fails_on_its_copy_and_passes_on_the_clean_one(tmp_path, monkeypatch):
    t = fake_tree(tmp_path)
    monkeypatch.setattr(smb, "BUNDLE_MUTANTS", [("two", "src/m.py", "X = 1\n", "X = 2\n"), ("absent", "src/m.py", "Y\n", "Z\n")])
    clean = smb.run_tests(t, None, ["tests/test_m.py"], 120)
    bad = smb.run_tests(t, "two", ["tests/test_m.py"], 120)
    assert clean["complete"] and clean["counts"] == {"passed": 1} and clean["failed"] == []
    assert bad["complete"] and bad["failed"] == ["tests/test_m.py::test_x"] and (t / "src" / "m.py").read_text() == "X = 1\n"
    with pytest.raises(SystemExit, match="matches 0 times"):
        smb.apply("absent", t)
