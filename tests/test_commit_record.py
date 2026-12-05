"""`evalkit.commit_record`: which commit a result was made by, the check that the tree is that commit, and the refusal of any tree that is not."""

import json
import subprocess

import pytest

from evalkit import commit_record as cr


def git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True)


def write_commit_file(tree, commit):
    """The COMMIT file `scripts/make_archive.sh` writes: the commit, then the listing of the tree."""
    (tree / "COMMIT").write_text(commit + "\n" + "\n".join(cr.listing(tree)) + "\n", encoding="utf-8")


@pytest.fixture(autouse=True)
def no_environment_record(monkeypatch):
    monkeypatch.delenv("STATEGATE_COMMIT_RECORD", raising=False)
    monkeypatch.delenv("STATEGATE_PATCH", raising=False)


def repo_with_a_commit(path):
    git(path, "init", "-q")
    (path / "src").mkdir()
    (path / "src" / "world.py").write_text("one\n")
    (path / "f.txt").write_text("1")
    git(path, "add", ".")
    git(path, "commit", "-q", "-m", "one")
    return git_head(path)


def git_head(path):
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, check=True, capture_output=True, text=True).stdout.strip()


def unpacked(tmp_path, name="tree"):
    """A tree as `scripts/make_archive.sh` leaves it: the files of a commit and a COMMIT file listing them."""
    tree = tmp_path / name
    (tree / "src").mkdir(parents=True)
    (tree / "src" / "world.py").write_text("one\n")
    (tree / "f.txt").write_text("1")
    write_commit_file(tree, "a" * 40)
    return tree


def test_the_blob_hash_is_the_one_git_gives(tmp_path):
    (tmp_path / "x").write_text("hello\n")
    assert cr.blob_hash(tmp_path / "x") == subprocess.run(["git", "hash-object", "x"], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()


def test_an_unpacked_tree_with_its_files_as_listed_is_the_commit(tmp_path):
    record = cr.commit_record(unpacked(tmp_path))
    assert record["commit"] == "a" * 40 and record["source"] == "COMMIT file" and record["dirty"] is False


def test_an_edited_added_or_missing_file_makes_an_unpacked_tree_dirty(tmp_path):
    tree = unpacked(tmp_path)
    (tree / "src" / "world.py").write_text("two\n")
    assert cr.commit_record(tree)["dirty"] is True
    tree = unpacked(tmp_path, "tree2")
    (tree / "extra.py").write_text("x")
    assert cr.commit_record(tree)["dirty"] is True
    tree = unpacked(tmp_path, "tree3")
    (tree / "f.txt").unlink()
    assert cr.commit_record(tree)["dirty"] is True


def test_an_empty_commit_file_is_not_a_known_commit(tmp_path):
    (tmp_path / "COMMIT").write_text("")
    record = cr.commit_record(tmp_path)
    assert record["commit"] is None and record["dirty"] is None
    with pytest.raises(SystemExit):
        cr.require_clean(record)


def test_git_gives_the_commit_and_a_changed_or_untracked_file_makes_the_tree_dirty(tmp_path):
    head = repo_with_a_commit(tmp_path)
    clean = cr.commit_record(tmp_path)
    assert clean["source"] == "git" and clean["dirty"] is False and clean["commit"] == head
    (tmp_path / "f.txt").write_text("2")
    assert cr.commit_record(tmp_path)["dirty"] is True
    git(tmp_path, "checkout", "f.txt")
    (tmp_path / "new.txt").write_text("x")
    assert cr.commit_record(tmp_path)["dirty"] is True


def test_git_is_asked_even_when_the_user_hides_untracked_files(tmp_path):
    repo_with_a_commit(tmp_path)
    git(tmp_path, "config", "status.showUntrackedFiles", "no")
    (tmp_path / "new.txt").write_text("x")
    assert cr.commit_record(tmp_path)["dirty"] is True


def test_a_commit_file_in_a_checkout_is_a_change_and_does_not_beat_git(tmp_path):
    repo_with_a_commit(tmp_path)
    (tmp_path / "COMMIT").write_text("b" * 40 + "\n" + "\n".join(cr.listing(tmp_path)) + "\n")
    record = cr.commit_record(tmp_path)
    assert record["source"] == "git" and record["dirty"] is True


def test_a_tree_unpacked_inside_an_ignored_folder_of_another_repository_does_not_take_that_repositorys_commit(tmp_path):
    repo_with_a_commit(tmp_path)
    (tmp_path / ".gitignore").write_text("runs/\n")
    git(tmp_path, "add", ".gitignore")
    git(tmp_path, "commit", "-q", "-m", "ignore")
    (tmp_path / "runs").mkdir()
    tree = unpacked(tmp_path / "runs", "unpacked")
    record = cr.commit_record(tree)
    assert record["commit"] == "a" * 40 and record["source"] == "COMMIT file" and record["dirty"] is False
    (tree / "src" / "world.py").write_text("two\n")
    assert cr.commit_record(tree)["dirty"] is True


def test_a_tree_inside_another_repository_without_a_commit_file_has_no_known_commit(tmp_path):
    repo_with_a_commit(tmp_path)
    (tmp_path / "runs").mkdir()
    (tmp_path / ".gitignore").write_text("runs/\n")
    (tmp_path / "runs" / "f.txt").write_text("1")
    record = cr.commit_record(tmp_path / "runs")
    assert record["commit"] is None and record["dirty"] is None


def test_a_record_from_the_environment_is_accepted_only_for_the_tree_it_describes(tmp_path, monkeypatch):
    tree = unpacked(tmp_path)
    good = {**cr.commit_record(tree), "tree_id": cr.tree_id(tree)}
    monkeypatch.setenv("STATEGATE_COMMIT_RECORD", json.dumps(good))
    assert cr.commit_record(tree)["commit"] == "a" * 40 and cr.commit_record(tree)["dirty"] is False
    (tree / "src" / "world.py").write_text("two\n")
    with pytest.raises(SystemExit, match="not that of this tree"):
        cr.commit_record(tree)
    monkeypatch.setenv("STATEGATE_COMMIT_RECORD", json.dumps({"commit": "b" * 40, "source": "git", "dirty": False}))
    with pytest.raises(SystemExit, match="not that of this tree"):
        cr.commit_record(tree)


def test_a_patched_copy_passes_the_record_of_its_parent_and_the_patch_is_recorded(tmp_path, monkeypatch):
    parent = unpacked(tmp_path, "parent")
    copy = tmp_path / "copy"
    (copy / "src").mkdir(parents=True)
    (copy / "f.txt").write_text("1")
    (copy / "src" / "world.py").write_text("patched\n")
    record = json.dumps(cr.parent_record(["src/world.py"], parent, copy))
    monkeypatch.setenv("STATEGATE_COMMIT_RECORD", record)
    monkeypatch.setenv("STATEGATE_PATCH", "patched copy: a query removed")
    got = cr.commit_record(copy)
    assert got["commit"] == "a" * 40 and got["dirty"] is False and got["patch"] == "patched copy: a query removed"
    (copy / "f.txt").write_text("changed")  # a second difference that the record does not name
    with pytest.raises(SystemExit):
        cr.commit_record(copy)
    (copy / "f.txt").write_text("1")
    (copy / "src" / "world.py").write_text("patched differently\n")  # the patched file is not the one the record expects
    with pytest.raises(SystemExit, match="patched file"):
        cr.commit_record(copy)


def test_a_parent_record_is_not_made_for_a_tree_that_is_not_its_commit(tmp_path):
    tree = unpacked(tmp_path)
    (tree / "src" / "world.py").write_text("two\n")
    with pytest.raises(SystemExit, match="has changes"):
        cr.parent_record(["src/world.py"], tree)


def test_a_dirty_or_unknown_tree_is_refused_unless_it_is_allowed_and_a_clean_one_passes():
    cr.require_clean({"commit": "c", "dirty": False})
    cr.require_clean({"commit": "c", "dirty": True}, allow_dirty=True)
    for record, why in (({"commit": "c", "dirty": True}, "has changes"), ({"commit": None, "dirty": None}, "not known")):
        with pytest.raises(SystemExit, match=why):
            cr.require_clean(record)


def test_a_parent_record_is_not_made_for_a_copy_that_differs_in_other_files(tmp_path):
    parent = unpacked(tmp_path, "parent")
    copy = unpacked(tmp_path, "copy")
    (copy / "src" / "world.py").write_text("patched\n")
    (copy / "f.txt").write_text("other")
    with pytest.raises(SystemExit, match="other than the patched"):
        cr.parent_record(["src/world.py"], parent, copy)


def test_a_record_without_the_hash_of_a_patched_file_is_refused(tmp_path, monkeypatch):
    tree = unpacked(tmp_path)
    record = {**cr.commit_record(tree), "tree_id": cr.tree_id(tree, ["src/world.py"]), "patched_files": ["src/world.py"]}
    monkeypatch.setenv("STATEGATE_COMMIT_RECORD", json.dumps(record))
    with pytest.raises(SystemExit, match="patched file"):
        cr.commit_record(tree)


def test_a_symbolic_link_makes_the_tree_dirty(tmp_path):
    tree = unpacked(tmp_path)
    (tree / "link.py").symlink_to(tree / "f.txt")
    record = cr.commit_record(tree)
    assert record["dirty"] is True and "symbolic link" in record["dirty_reason"]
    other = unpacked(tmp_path, "tree2")
    (other / "src" / "linked").symlink_to(tmp_path)  # a link to a folder
    assert cr.commit_record(other)["dirty"] is True


def test_a_link_in_the_ignored_eval_data_folder_is_the_public_clones_and_does_not_count(tmp_path):
    tree = unpacked(tmp_path)
    (tree / "eval").mkdir()
    (tree / "eval" / "data").symlink_to(tmp_path)
    write_commit_file(tree, "a" * 40)
    assert cr.commit_record(tree)["dirty"] is False


def test_a_vendored_package_named_like_one_of_the_trees_own_is_refused_and_another_is_not(tmp_path):
    tree = unpacked(tmp_path)
    (tree / "src" / "docflow").mkdir()
    (tree / "src" / "docflow" / "a.py").write_text("x")
    write_commit_file(tree, "a" * 40)
    (tree / ".vendor" / "psycopg").mkdir(parents=True)
    assert cr.commit_record(tree)["dirty"] is False
    (tree / ".vendor" / "docflow").mkdir()
    record = cr.commit_record(tree)
    assert record["dirty"] is True and "shadows" in record["dirty_reason"]
