"""`python -m evalkit.reproduce --only static` compares the recomputed state-blind baseline with the stored one, policy by policy: with the
stored file as the recomputed one, every count is the same."""

import shutil

from evalkit import reproduce as R
from evalkit import static_baseline as B


def test_the_static_comparison_runs_and_finds_the_stored_table_equal_to_itself(tmp_path, monkeypatch):
    stored = R.STORED / "static_baseline" / "static.json"
    monkeypatch.setattr(B, "main", lambda argv: shutil.copy(stored, argv[argv.index("--out") + 1]) and 0)
    res = R.compare_static(tmp_path)
    assert res == {"compared": (len(B.WORKFLOWS) + 1) * (1 + len(B.POLICIES)), "differences": 0}


def test_the_preflight_takes_the_packed_chunks_as_the_index_does(tmp_path, monkeypatch, capsys):
    (tmp_path / "eval" / "data" / "documents").mkdir(parents=True)
    monkeypatch.setattr(R, "ROOT", tmp_path)
    assert any(R.CHUNKS in m for m in R.preflight({"grid"}))
    (tmp_path / f"{R.CHUNKS}.gz").write_bytes(b"")
    assert R.preflight({"grid"}) == []


def test_the_preflight_names_the_planted_vectors_for_the_e7_sample_with_a_model_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R, "NEEDS", {"e7": []})
    assert [m for m in R.preflight({"e7"}) if R.PLANTED in m and "python -m evalkit.e7.world embed-planted" in m]
    assert R.preflight({"e7"}, scripted=True) == [] and R.preflight({"grid"}) == []
    (tmp_path / R.PLANTED).parent.mkdir(parents=True)
    (tmp_path / R.PLANTED).write_text("{}")
    assert R.preflight({"e7"}) == []
