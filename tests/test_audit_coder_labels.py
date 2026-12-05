"""The two coders' own labels of the question audit (eval/data/questions/audit_coder_labels.csv) and `audit_sample analyse --coders`: the shipped file gives the agreement
the article reports (Cohen's kappa 0.724, prevalence- and bias-adjusted kappa 0.985), and the shipped audit labels are FAIL exactly where either coder's label is FAIL."""
import csv
from pathlib import Path

import pytest

from evalkit import audit_sample as S

Q = Path(__file__).resolve().parents[1] / "eval" / "data" / "questions"


def test_the_shipped_coder_labels_give_the_reported_agreement(capsys):
    rows = S.load_audit(Q / "audit_labels.csv")
    c = S.read_coders(Q / "audit_coder_labels.csv", rows)
    st = S.agreement_stats([r["label"] == "FAIL" for r in c], [r["label2"] == "FAIL" for r in c])
    print(f"Cohen's kappa {st['cohen_kappa']:.6f}, PABAK {st['pabak']:.6f} on {st['n']} questions")
    assert st["n"] == 400 and (st["both_fail"], st["only_first_fails"], st["only_second_fails"]) == (4, 2, 1)
    assert round(st["cohen_kappa"], 6) == 0.723502 and round(st["pabak"], 6) == 0.985000
    assert S.main(["analyse", "--audit-file", str(Q / "audit_labels.csv"), "--coders", str(Q / "audit_coder_labels.csv"), "--reps", "20"]) == 0
    out = capsys.readouterr().out
    assert "| Cohen's kappa | 0.724 |" in out and "| PABAK | 0.985 |" in out


def test_the_audit_labels_are_the_or_of_the_two_coders_on_every_question():
    with open(Q / "audit_coder_labels.csv", newline="", encoding="utf-8") as f:
        coders = {r["id"]: r for r in csv.DictReader(f)}
    rows = S.load_audit(Q / "audit_labels.csv")
    assert len(rows) == len(coders) == 400
    assert all((r["label"] == "FAIL") == ("FAIL" in (coders[r["id"]]["author"], coders[r["id"]]["second_coder"])) for r in rows)


def test_a_coders_file_that_does_not_match_the_audit_file_is_refused(tmp_path):
    rows = S.load_audit(Q / "audit_labels.csv")
    lines = (Q / "audit_coder_labels.csv").read_text(encoding="utf-8").splitlines()
    i = next(n for n, l in enumerate(lines) if l.endswith(",FAIL,FAIL"))
    bad = tmp_path / "c.csv"
    bad.write_text("\n".join(lines[:i] + [lines[i].replace(",FAIL,FAIL", ",PASS,PASS")] + lines[i + 1:]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="either coder"):
        S.read_coders(bad, rows)
    bad.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ids differ"):
        S.read_coders(bad, rows)
