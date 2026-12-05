"""The script that joins the parts of the vector files: it reads eval/data/release_files.json and keeps only a joined file whose sha256 matches."""

import hashlib
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("join_vectors", ROOT / "scripts" / "join_vectors.py")
J = importlib.util.module_from_spec(spec)
spec.loader.exec_module(J)


def test_the_manifest_lists_the_vector_files_with_their_parts():
    m = J.manifest()
    assert sorted(m) == ["eval/data/documents/embeddings.f32", "eval/data/generated/embeddings.f32", "eval/data/regulations/embeddings.f32"]
    for path, entry in m.items():
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        assert sum(p["size"] for p in entry["parts"]) == entry["size"]
        if entry.get("download"):  # parts attached to the release: GitHub takes no release file of 2 GiB or more
            assert path == "eval/data/generated/embeddings.f32" and all(p["size"] < 2 ** 31 for p in entry["parts"])
        else:
            assert all(p["size"] <= 48_000_000 for p in entry["parts"])  # GitHub takes no file over 100 MB, and warns above 50 MB


def test_the_parts_in_the_repository_are_the_ones_the_manifest_lists():
    """Every part of a base file is in the repository with the size and sha256 the manifest lists, whatever the order of the manifest."""
    for path, entry in J.manifest().items():
        if entry.get("download"):
            continue
        for part in entry["parts"]:
            f = (ROOT / path).with_name(part["name"])
            assert f.exists(), f"{f.name} is not in the repository"
            assert f.stat().st_size == part["size"] and J.sha256_of(f) == part["sha256"], part["name"]


def test_downloaded_parts_are_the_ones_the_manifest_lists():
    """The parts of a file to download, when they have been downloaded: the size and sha256 the manifest lists."""
    checked = 0
    for path, entry in J.manifest().items():
        for part in entry["parts"] if entry.get("download") else []:
            f = (ROOT / path).with_name(part["name"])
            if f.exists():
                assert f.stat().st_size == part["size"] and J.sha256_of(f) == part["sha256"], part["name"]
                checked += 1
    if not checked:
        pytest.skip("the parts to download are not here")


def _wanted(tmp_path, data=b"vectors", size=3):
    folder = tmp_path / "x"
    folder.mkdir()
    parts = []
    for i in range(0, len(data), size):
        block = data[i:i + size]
        name = f"a.bin.part-{i // size + 1:02d}"
        (folder / name).write_bytes(block)
        parts.append({"name": name, "size": len(block), "sha256": hashlib.sha256(block).hexdigest()})
    return {"x/a.bin": {"size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "parts": parts}}


def test_the_parts_are_joined_into_the_file(tmp_path):
    wanted = _wanted(tmp_path)
    assert J.join([], tmp_path, wanted) == 0
    assert (tmp_path / "x" / "a.bin").read_bytes() == b"vectors"
    (tmp_path / "x" / "a.bin.part-01").unlink()
    assert J.join([], tmp_path, wanted) == 0  # already there with the right hash: left alone


def test_a_damaged_part_is_reported_and_leaves_no_file(tmp_path, capsys):
    wanted = _wanted(tmp_path)
    (tmp_path / "x" / "a.bin.part-02").write_bytes(b"XXX")
    assert J.join([], tmp_path, wanted) == 1
    assert not (tmp_path / "x" / "a.bin").exists() and not list((tmp_path / "x").glob("*.joining")) and "part differs" in capsys.readouterr().out


def test_a_missing_part_is_reported(tmp_path, capsys):
    wanted = _wanted(tmp_path)
    (tmp_path / "x" / "a.bin.part-03").unlink()
    assert J.join([], tmp_path, wanted) == 1 and "part missing" in capsys.readouterr().out


def test_a_file_the_manifest_does_not_list_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        J.join(["x/other.bin"], tmp_path, _wanted(tmp_path))


def test_a_file_to_download_is_joined_only_when_named(tmp_path, capsys):
    (tmp_path / "y").mkdir()  # the folder is in the repository (eval/data/generated); the parts are not
    wanted = {**_wanted(tmp_path), "y/big.bin": {"size": 3, "sha256": hashlib.sha256(b"abc").hexdigest(), "download": "the release",
                                                  "parts": [{"name": "big.bin.part-01", "size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}]}}
    assert J.join([], tmp_path, wanted) == 0 and (tmp_path / "x" / "a.bin").exists() and not (tmp_path / "y" / "big.bin").exists()
    assert J.join(["y/big.bin"], tmp_path, wanted) == 1
    assert "part missing: y/big.bin.part-01 (download it: the release)" in capsys.readouterr().out


def test_a_downloaded_part_with_another_checksum_is_refused(tmp_path, capsys):
    (tmp_path / "y").mkdir()
    (tmp_path / "y" / "big.bin.part-01").write_bytes(b"abd")
    wanted = {"y/big.bin": {"size": 3, "sha256": hashlib.sha256(b"abc").hexdigest(), "download": "the release",
                            "parts": [{"name": "big.bin.part-01", "size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}]}}
    assert J.join(["y/big.bin"], tmp_path, wanted) == 1 and not (tmp_path / "y" / "big.bin").exists() and "part differs" in capsys.readouterr().out
