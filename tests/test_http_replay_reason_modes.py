"""Every mode of the HTTP replay reports the refusal-reason mismatches (`reason_mismatches` in its JSON, a line in its summary), and with
`--fail-on-reason-mismatch` (off by default) a run that has any exits with status 1. Shown on a planted API that answers `not_found` to every
refused action, also to a person who may open the document (the host's mapping says `forbidden`)."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from docflow.interface_host import Host, NotFoundHere  # noqa: E402
from evalkit import http_replay  # noqa: E402
from evalkit.w1 import http_run  # noqa: E402

WF = "card1_policy_analysis_simple"
MODES = {
    "http_replay grid": (http_replay.main, [WF, "--paths", "2"]),
    "http_replay grid --stored": (http_replay.main, [WF, "--paths", "2", "--stored"]),
    "http_replay coverage": (http_replay.main, [WF, "--coverage", "standard", "--paths", "1"]),
    "w1 grid": (http_run.main, [WF, "--paths", "2"]),
    "w1 grid --grid": (http_run.main, [WF, "--paths", "2", "--grid"]),
    "w1 coverage": (http_run.main, [WF, "--coverage", "standard", "--paths", "1"]),
}


@pytest.fixture
def wrong_answer(monkeypatch):
    def refuse(self, user, doc_id):
        raise NotFoundHere()

    monkeypatch.setattr(Host, "_refuse_action", refuse)


@pytest.mark.parametrize("mode", list(MODES))
def test_every_mode_reports_the_mismatches_and_fails_only_when_asked(mode, wrong_answer, tmp_path, capsys):
    main, argv = MODES[mode]
    out = tmp_path / "r.json"
    with pytest.raises(SystemExit, match="refusal-reason mismatches"):
        main([*argv, "--json", str(out), "--fail-on-reason-mismatch"])
    report = json.loads(out.read_text())  # written before the run stops
    assert report[0]["reason_mismatches"] > 0, report[0].keys()
    printed = capsys.readouterr().out
    assert "refusal reason" in printed and "total refusal reasons:" in printed
    main([*argv, "--json", str(out)])  # without the flag: reported, not failed
    assert json.loads(out.read_text())[0]["reason_mismatches"] > 0


def test_a_clean_run_with_the_flag_passes(tmp_path, capsys):
    out = tmp_path / "r.json"
    http_run.main([WF, "--paths", "2", "--json", str(out), "--fail-on-reason-mismatch"])
    report = json.loads(out.read_text())
    assert report[0]["reason_mismatches"] == 0 and report[0]["reason_compared"] > 0
    assert "total refusal reasons: 0 mismatches" in capsys.readouterr().out


def test_the_output_file_may_be_in_a_folder_that_does_not_exist_yet(tmp_path):
    out = tmp_path / "memory" / "cov_part.json"
    http_run.main([WF, "--paths", "1", "--json", str(out)])
    assert json.loads(out.read_text())[0]["reason_compared"] > 0
