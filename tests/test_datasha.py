"""evalkit.datasha: the shared data sha (standard library only): its public names, no dependency on the experiments, the derived files that must agree with their sources, and the needed ones that must exist."""

import gzip
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

from evalkit import datasha as D

PATHS = ("workflows", "eval/data")


def tree(root: Path, unpacked: bool, regulations: bool = True) -> Path:
    d = root / "eval" / "data" / "documents"
    d.mkdir(parents=True)
    (d / "embeddings.f32.part-01").write_bytes(b"\x00\x01")
    (d / "embeddings.f32.part-02").write_bytes(b"\x02")
    (d / "chunks.jsonl.gz").write_bytes(gzip.compress(b"c\n"))
    r = root / "eval" / "data" / "regulations"
    r.mkdir()
    (r / "embeddings.f32.part-01").write_bytes(b"\x07\x08")
    (r / "chunks.jsonl").write_bytes(b"r\n")                       # committed as it is
    (root / "workflows").mkdir()
    (root / "workflows" / "w.yml").write_text("name: w\n")
    if unpacked:
        (d / "embeddings.f32").write_bytes(b"\x00\x01\x02")
        (d / "chunks.jsonl").write_bytes(b"c\n")
        if regulations:
            (r / "embeddings.f32").write_bytes(b"\x07\x08")
    return root


def test_the_public_names_and_the_signature_of_data_sha_are_stable():
    assert [(n, p.default) for n, p in inspect.signature(D.data_sha).parameters.items()] == [("root", D.ROOT), ("paths", D.DATA_PATHS), ("required", False)]
    assert D.DATA_PATHS == ("workflows", "scenarios", "workflow.schema.json", "eval/data")
    for name in ("blob_id", "DERIVED", "DerivedFileError", "derived_problems", "required_problems", "data_sha", "ROOT", "DATA_PATHS", "NOT_READ"):
        assert hasattr(D, name), name
    assert D.ROOT == Path(__file__).resolve().parents[1]


def test_the_module_imports_without_any_e6_module():
    code = "import sys; import evalkit.datasha; bad = [m for m in sys.modules if m.startswith('evalkit.e6') or m.startswith('docflow')]; assert not bad, bad"
    paths = [p for p in sys.path if p]
    p = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path[:0] = {paths!r}; " + code], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def test_the_command_prints_the_data_sha_of_the_tree():
    """`python -m evalkit.datasha` prints exactly `data_sha()` (the value `evalkit.e7.run --expected-data-sha` compares with)."""
    paths = [p for p in sys.path if p]
    p = subprocess.run([sys.executable, "-I", "-c", f"import sys, runpy; sys.path[:0] = {paths!r}; runpy.run_module(\"evalkit.datasha\", run_name=\"__main__\")"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert p.stdout == D.data_sha() + "\n"


def test_the_packed_state_and_the_unpacked_state_have_the_same_sha(tmp_path):
    assert D.data_sha(tree(tmp_path / "a", False), PATHS) == D.data_sha(tree(tmp_path / "b", True), PATHS)


def test_a_needed_derived_file_that_is_missing_is_an_error_when_it_is_required(tmp_path):
    t = tree(tmp_path, True, regulations=False)                      # the regulations' vectors were not joined: semantic search would be empty
    assert any("eval/data/regulations/embeddings.f32 is missing" in p and "join_vectors" in p for p in D.required_problems(t))
    with pytest.raises(D.DerivedFileError, match="regulations/embeddings.f32 is missing"):
        D.data_sha(t, PATHS, required=True)
    assert D.data_sha(t, PATHS) == D.data_sha(tree(tmp_path / "ok", True), PATHS)                    # not required: the sha is defined without the derived files


def test_the_packed_state_fails_the_required_check_and_a_finished_setup_passes(tmp_path):
    packed = tree(tmp_path / "p", False)
    problems = D.required_problems(packed)
    assert {p.split(" is missing")[0] for p in problems} == {"eval/data/documents/chunks.jsonl", "eval/data/documents/embeddings.f32", "eval/data/regulations/embeddings.f32"}
    with pytest.raises(D.DerivedFileError):
        D.data_sha(packed, PATHS, required=True)
    done = tree(tmp_path / "d", True)
    assert D.required_problems(done) == [] and D.derived_problems(done) == [] and D.data_sha(done, PATHS, required=True) == D.data_sha(packed, PATHS)


def test_a_derived_file_that_is_not_needed_may_be_missing(tmp_path):
    t = tree(tmp_path, True)
    m = t / "eval" / "data" / "same_topic_memos"
    m.mkdir()
    (m / "chunks.jsonl.gz").write_bytes(gzip.compress(b"m\n"))
    assert D.required_problems(t) == [] and D.DERIVED["eval/data/same_topic_memos/chunks.jsonl"][2] is False


def test_a_derived_file_without_a_source_has_nothing_to_be_required_from(tmp_path):
    t = tree(tmp_path, True)
    for f in (t / "eval" / "data" / "regulations").glob("embeddings.f32*"):
        f.unlink()
    assert D.required_problems(t) == []                               # neither the file nor its parts: not this module's business


def test_the_generated_documents_and_their_downloaded_vectors_are_not_in_the_sha(tmp_path):
    """eval/data/generated (the documents of the larger collections, read by the scaling studies only) is left out, with or without the downloaded parts."""
    base = D.data_sha(tree(tmp_path / "a", False), PATHS)
    g = tree(tmp_path / "b", False) / "eval" / "data" / "generated"
    g.mkdir()
    (g / "docs.jsonl").write_text("{}\n")
    (g / "generated_embeddings.f32.part-01").write_bytes(b"\x09")
    assert D.data_sha(tmp_path / "b", PATHS) == base
    (tmp_path / "b" / "eval" / "data" / "documents" / "extra.json").write_text("{}")
    assert D.data_sha(tmp_path / "b", PATHS) != base  # any other file of eval/data still counts


def test_the_file_of_a_stopped_join_is_not_in_the_sha(tmp_path):
    """`scripts/join_vectors.py` writes NAME.joining before it renames it; a stopped join leaves it, and no run reads it."""
    t = tree(tmp_path / "a", False)
    clean = D.data_sha(t, PATHS)
    for d in ("documents", "regulations"):
        (t / "eval" / "data" / d / "embeddings.f32.joining").write_bytes(b"\x00")
    assert D.data_sha(t, PATHS) == clean and D.derived_problems(t) == []
    (t / "eval" / "data" / "documents" / "other.joining").write_bytes(b"\x00")      # only the files a join writes are left out
    assert D.data_sha(t, PATHS) != clean
