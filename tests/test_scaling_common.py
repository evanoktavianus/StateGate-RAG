"""The record of the machine and the data that every scaling run file carries (evalkit.scaling.common)."""
import inspect


def test_every_run_file_records_the_shared_data_sha(monkeypatch):
    from evalkit.scaling import common
    monkeypatch.setattr(common, "data_sha", lambda: "d" * 64)
    assert common.machine()["data_sha"] == "d" * 64
    assert "from evalkit.datasha import data_sha" in inspect.getsource(common)  # the one shared definition, imported
