"""The stable keys of the E5 statistics numbers (numbers.json, numbers.csv of e5_stats) and E5_STATS_KEYS.md that documents every key pattern, from a run of e5_stats on small synthetic result files."""

import csv
import json
import math
import re
from pathlib import Path

import pytest

from evalkit import e5_stats as S
from evalkit import numbers_out as N

DOC = Path(S.__file__).with_name("E5_STATS_KEYS.md")
PLACE = {"every_version": "{reference}", "newest_version": "{reference}", **{g: "{group}" for g in ("working_documents", "regulations")}, "original": "{form}", "paraphrase": "{form}",
         **{m: "{mode}" for m in S.MODES}, **{m: "{metric}" for m in S.METRICS}, "working_documents_content": "{stratum}", "regulations_version": "{stratum}", "working_documents_version": "{stratum}"}
PAIR_STATS = r"\.(difference|ci_low|ci_high|n_rows|n_questions)$"
SENS_FIELDS = r"\.(" + "|".join(S.SENS_FIELDS) + r")$"


def pat(key: str) -> str:
    p = N.pattern(key, PLACE)
    if re.match(r"e5_stats\.(paired|primary\.paired|primary\.like_for_like)\.", key):
        p = re.sub(PAIR_STATS, ".{pair_stat}", p)
    if re.match(r"e5_stats\.sensitivity\.\w+\.cell\.", key):
        p = re.sub(SENS_FIELDS, ".{sensitivity_field}", p)
    return p


def patterns(nums) -> set:
    return {pat(k) for k in nums}


def rows(hit):
    out = []
    for i in range(16):
        for a in range(2):
            for form, role in (("original", "question"), ("paraphrase", "paraphrase.0")):
                for m, mode in enumerate(S.MODES):
                    r = {"id": f"q{i}", "asker": f"a{a}", "form": form, "role": role, "mode": mode, "regulation": i % 2 == 1}
                    v = hit(i, a, m, form == "paraphrase")
                    for metric in S.METRICS:
                        r[metric] = v if "recall" in metric else v / 5
                    out.append(r)
    return out


def write_results(tmp):
    f = rows(lambda i, a, m, p: (i + a + m + p) % 4 != 0)
    ref = rows(lambda i, a, m, p: (i + a + m + p) % 4 != 0 or i % 3 == 0)
    for name, data in (("utility.json", f), ("utility-nofilter.json", ref), ("utility-latest.json", ref[::-1] and [dict(r, **{"doc_recall@10": r["doc_recall@10"] or r["id"] == "q4"}) for r in ref])):
        (tmp / name).write_text(json.dumps({"rows": data}))
    return tmp


def audit_csv(tmp, second=True):
    lines = ["id,stratum,weight,label,note,label2"]
    for i in range(16):
        stratum = "working documents/content" if i < 8 else "regulations/version"
        label = "FAIL" if i in (1, 9, 14) else "PASS"
        label2 = ("PASS" if i == 9 else label) if second else ""
        note = "reconciled: names the version" if i == 9 else ""
        lines.append(f"q{i},{stratum},{4.0 if i < 8 else 3.0},{label},{note},{label2}")
    (tmp / "audit.csv").write_text("\n".join(lines) + "\n")
    return tmp / "audit.csv"


def run(tmp, *extra, out="out"):
    write_results(tmp)
    assert S.main(["--filtered", str(tmp / "utility.json"), "--nofilter", str(tmp / "utility-nofilter.json"), "--out", str(tmp / out), "--reps", "50", *extra]) == 0
    return json.loads((tmp / out / "numbers.json").read_text())["numbers"]


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e5stats")
    return tmp, run(tmp, "--latest", str(tmp / "utility-latest.json"), "--audit-file", str(audit_csv(tmp)))


def test_the_key_patterns_of_the_numbers_equal_the_patterns_in_the_md(full, tmp_path):
    tmp, nums = full
    dropped = run(tmp, "--latest", str(tmp / "utility-latest.json"), "--audit-file", str(tmp / "audit.csv"), "--drop-failed", out="dropped")
    typed = run(tmp_path, "--audit-failures", "3", "--audit-n", "100")
    got = patterns(nums) | patterns(dropped) | patterns(typed)
    assert got - N.documented(DOC) == set(), "keys that E5_STATS_KEYS.md does not list"
    assert N.documented(DOC) - got == set(), "patterns listed in E5_STATS_KEYS.md that no key has"


def test_the_primary_block_the_audit_and_the_sensitivity_hold_the_numbers_of_the_analysis(full):
    tmp, n = full
    primary = json.loads((tmp / "out" / "primary_metric.json").read_text())
    ac = next(c for c in primary["conditions"] if c["condition"] == "access control")
    assert n["e5_stats.primary.condition.access_control.value"] == ac["value"] and n["e5_stats.primary.condition.access_control.metric"] == "doc_recall_readable@10"
    ref = next(p for p in primary["paired"] if p["reference"] == "no access control, every version")
    assert n["e5_stats.primary.paired.every_version.difference"] == ref["difference_access_control_minus_reference"] < 0
    assert n["e5_stats.primary.paired.every_version.ci_low"] <= n["e5_stats.primary.paired.every_version.difference"] <= n["e5_stats.primary.paired.every_version.ci_high"]
    assert n["e5_stats.primary.paired.every_version.n_questions"] == 16 and n["e5_stats.primary.paired.every_version.n_rows"] == 16 * 2
    cells = json.loads((tmp / "out" / "e5_paired.json").read_text())
    c = cells[0]
    assert n[f"e5_stats.paired.{N.slug(c['group'])}.{c['form']}.{c['mode']}.{S.REFERENCE_KEYS[c['reference']]}.{c['metric']}.difference"] == c["difference_access_control_minus_reference"]
    assert n["e5_stats.audit.random_n"] == 16 and n["e5_stats.audit.random_failures"] == 3 and n["e5_stats.audit.rate"] == pytest.approx(3 / 16)
    assert "e5_stats.audit.extras_failing" not in n and "e5_stats.audit.extras_not_in_rate" not in n
    assert n["e5_stats.audit.upper_rate_used"] == max(n["e5_stats.audit.clopper_pearson_high"], n["e5_stats.audit.weighted_high"])
    assert n["e5_stats.audit.agreement.n"] == 16 and n["e5_stats.audit.agreement.both_fail"] == 2 and n["e5_stats.audit.agreement.only_first_fails"] == 1
    assert 0 < n["e5_stats.audit.agreement.cohen_kappa"] < 1 and n["e5_stats.audit.strata.working_documents_content.n"] == 8
    assert n["e5_stats.drop.n_failed_in_audit"] == 3 and n["e5_stats.drop.n_questions_dropped"] is None and n["e5_stats.drop.n_questions_dropped.reason"]
    s = json.loads((tmp / "out" / "label_sensitivity.json").read_text())["every_version"]
    assert n["e5_stats.sensitivity.every_version.n_cells"] == len(s["cells"]) == 24 and n["e5_stats.sensitivity.every_version.primary.gain"] == s["primary"]["gain"]
    assert n["e5_stats.sensitivity.newest_version.upper_rate_used"] == n["e5_stats.audit.upper_rate_used"]


def test_drop_failed_and_typed_numbers_give_null_with_a_reason_where_the_input_is_missing(full, tmp_path):
    tmp, _ = full
    d = run(tmp, "--latest", str(tmp / "utility-latest.json"), "--audit-file", str(tmp / "audit.csv"), "--drop-failed", out="dropped2")
    assert d["e5_stats.drop.n_questions_dropped"] == 3 and d["e5_stats.drop.rows_removed.every_version"] == 3 * 2 * 2 * 3 and d["e5_stats.drop.by_stratum.regulations_version"] == 2
    t = run(tmp_path, "--audit-failures", "3", "--audit-n", "100")
    assert t["e5_stats.audit.source"] == "typed numbers" and t["e5_stats.audit.random_n"] == 100 and t["e5_stats.audit.agreement.cohen_kappa"] is None and t["e5_stats.audit.agreement.cohen_kappa.reason"]
    assert "e5_stats.sensitivity.newest_version.n_cells" not in t and t["e5_stats.primary.condition.every_version.value"] is not None
    one_sided = run(tmp, "--audit-file", str(audit_csv(tmp, second=False)), out="one")
    assert one_sided["e5_stats.audit.agreement.n"] is None and one_sided["e5_stats.audit.agreement.n.reason"] == "no second labels"
    for k, v in {**d, **t, **one_sided}.items():
        assert v is None or isinstance(v, (bool, int, float, str)) and not (isinstance(v, float) and not math.isfinite(v)), k


def test_a_slice_missing_from_a_results_file_gives_null_primary_keys_with_the_reason(tmp_path):
    write_results(tmp_path)
    f = json.loads((tmp_path / "utility.json").read_text())
    f["rows"] = [r for r in f["rows"] if r["mode"] != "hybrid"]
    (tmp_path / "utility.json").write_text(json.dumps(f))
    assert S.main(["--filtered", str(tmp_path / "utility.json"), "--nofilter", str(tmp_path / "utility-nofilter.json"), "--out", str(tmp_path / "o"), "--reps", "20", "--audit-failures", "1", "--audit-n", "50"]) == 0
    n = json.loads((tmp_path / "o" / "numbers.json").read_text())["numbers"]
    assert n["e5_stats.primary.condition.access_control.value"] is None and "access control: no rows" in n["e5_stats.primary.condition.access_control.value.reason"]
    assert n["e5_stats.primary.paired.every_version.difference"] is None and n["e5_stats.sensitivity.every_version.primary.gain"] is None


def test_the_csv_holds_the_same_keys(full):
    tmp, n = full
    assert [r["key"] for r in csv.DictReader((tmp / "out" / "numbers.csv").open())] == list(n)
