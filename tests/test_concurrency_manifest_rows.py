"""The manifest-row contract of the concurrency source (`evalkit.concurrency.source.check_rows`), which the union snapshot loader applies to its rows.

Run with PYTHONPATH=src:eval.
"""

from __future__ import annotations

import pytest

from evalkit.concurrency import source


def test_a_manifest_row_must_have_every_key_and_name_its_document_once():
    row = {k: None for k in source.ROW_KEYS} | {"doc": "d1", "steps": [{"actor": "a", "action": "submit", "input": {}, "event": None}]}
    with pytest.raises(source.ManifestError, match="twice"):
        source.check_rows([row, row])
    with pytest.raises(source.ManifestError, match="missing"):
        source.check_rows([{k: v for k, v in row.items() if k != "text_file"}])
    with pytest.raises(source.ManifestError, match="step"):
        source.check_rows([{**row, "steps": [{"actor": "a", "action": "x"}]}])
