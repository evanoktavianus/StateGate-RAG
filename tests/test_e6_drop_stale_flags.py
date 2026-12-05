"""A verdict made for another answer is found, and every CLI of the guidance tools refuses an unknown flag. No model call, no network."""


import pytest

from evalkit.e6 import guidance as G
from evalkit.e6 import guidance_human as H


def test_the_last_verdict_of_a_key_is_the_one_checked():
    answers = [{"pair": f"q{i}|reader|m|0", "condition": "filtering", "answer": "a", "items": [{"doc": "reg-1", "kind": "repealed"}]} for i in range(3)]
    verdicts = [{"pair": a["pair"], "condition": a["condition"], "answer_sha256": G.answer_sha(a), "items_sha256": G.items_sha(a)} for a in answers]
    old = dict(verdicts[0], answer_sha256="0" * 64)
    assert G.stale_verdicts(answers, [old, *verdicts]) == []                      # a newer line of the key replaced the stale one
    assert len(G.stale_verdicts(answers, [*verdicts, old])) == 1


# ── every command refuses an unknown flag ──

@pytest.mark.parametrize("argv", [["judge", "--answers", "a", "--out", "o", "--config", "c", "--judge", "g",
                                                                                                           "--run-dir", "d", "--retry-error"],
                                  ["report", "--answers", "a", "--verdict", "v"], ["table", "--answers", "a", "--verdicts", "v", "--extra", "x"]])
def test_every_guidance_command_refuses_a_misspelled_flag_with_status_2(argv, capsys):
    assert G.main(argv) == 2
    out = capsys.readouterr().out
    assert "unknown flag" in out and "valid flags" in out
    assert G.main([]) == 2 and G.main(["nothing"]) == 2


# ── statistics and the human sample ──

