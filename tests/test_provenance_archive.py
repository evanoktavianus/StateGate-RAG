"""The provenance line of a result made from an archive (no .git) names the commit and says whether the tree is that commit's."""

from evalkit import commit_record
from evalkit.coverage import provenance


def _tree(tmp_path):
    root = tmp_path / "tree"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("x = 1\n")
    lines = commit_record.listing(root)
    (root / "COMMIT").write_text("0123456789abcdef0123456789abcdef01234567\n" + "\n".join(lines) + "\n")
    return root


def test_a_tree_from_an_archive_names_its_commit_and_is_clean(tmp_path):
    root = _tree(tmp_path)
    g = provenance.git_info(root)
    assert g["head"] == "0123456789abcdef0123456789abcdef01234567" and g["clean"] is True and g["dirty_files"] == []
    line = provenance.describe({"git": g, "code": {"sha256": "0" * 64, "files": 1}, "machine": {"hostname": "h", "cpu": "c", "logical_cpus": 1, "memory_mb": 1, "python": "3"}})
    assert "HEAD 0123456789ab" in line and "clean" in line and "dirtiness unknown" not in line


def test_a_changed_file_in_an_archive_tree_is_not_called_clean(tmp_path):
    root = _tree(tmp_path)
    (root / "src" / "a.py").write_text("x = 2\n")
    g = provenance.git_info(root)
    assert g["head"].startswith("0123456789ab") and g["clean"] is False and g["dirty_files"] is None


def test_a_tree_with_no_git_and_no_commit_file_is_unavailable(tmp_path):
    (tmp_path / "t").mkdir()
    assert provenance.git_info(tmp_path / "t")["source"].startswith("unavailable")
