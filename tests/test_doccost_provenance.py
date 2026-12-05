"""What a run records as its code (evalkit.doccost.record.commit), and the machine set-up script's arguments."""
import subprocess
from pathlib import Path

from evalkit.doccost import record

SETUP = Path(record.__file__).with_name("machine_setup.sh")


def _commit_of(tmp_path, monkeypatch, text):
    (tmp_path / "COMMIT").write_text(text)
    monkeypatch.setattr(record, "ROOT", tmp_path)  # no .git here: git rev-parse fails and the COMMIT file is read
    return record.commit()


def test_a_commit_file_of_one_line_is_that_commit(tmp_path, monkeypatch):
    assert _commit_of(tmp_path, monkeypatch, "bef518c\n") == {"commit": "bef518c", "source": "COMMIT file", "changed_files": None}


def test_an_archive_manifest_gives_its_first_line_only(tmp_path, monkeypatch):
    manifest = "3bfebe67f5e0ecc19f4dac4cdf8d15cb8fabd66d\n5580ae6d8288ddc942b66758f3730ac424a781ba  .gitignore\nd6456956  LICENSE\n"
    assert _commit_of(tmp_path, monkeypatch, manifest)["commit"] == "3bfebe67f5e0ecc19f4dac4cdf8d15cb8fabd66d"


def test_an_empty_commit_file_names_no_commit(tmp_path, monkeypatch):
    assert _commit_of(tmp_path, monkeypatch, "\n")["commit"] is None


def test_the_machine_setup_stops_with_its_usage_without_a_data_source(tmp_path):
    for args, env in (([], {"CODE": "c", "CODE_DIR": "d", "SNAP_DIR": "s", "PAIRS_FILE": "p"}), (["user@source"], {"CODE": "c"})):
        r = subprocess.run(["bash", str(SETUP), *args], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), **env})
        assert r.returncode == 2 and r.stderr.startswith("usage: ") and "USER@SOURCE" in r.stderr


def test_the_machine_setup_names_no_server():
    text = SETUP.read_text()
    assert "@" not in text.replace("USER@SOURCE", "").replace("USER@HOST", "").replace("${SNAP}", "")
