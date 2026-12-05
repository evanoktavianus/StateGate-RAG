"""`evalkit.release_check`: the counts of a clean run, split release by release (nothing, reversed, rollback), add up to the pooled counts."""

from docflow.stores.workflow_releases import RulesDiverged
from evalkit import release_check
from evalkit.run import Run

SIMPLE = "card1_policy_analysis_simple"
KEYS = ("releases", "refused", "pending", "rules_diverged", "cases", "disagreements")


def run(check):
    Run(SIMPLE, http=False, install=check.situation).run()
    return check.summary()


def test_the_counts_of_each_release_add_up_to_the_pooled_counts():
    r = run(release_check.Check(SIMPLE))
    assert set(r["by_release"]) == {"nothing", "reversed", "rollback"}
    for k in KEYS:
        assert sum(b[k] for b in r["by_release"].values()) == r[k], k
    for b in r["by_release"].values():
        assert b["releases"] == r["situations"] and b["disagreements"] == 0 and b["differing_situations"] == 0


def test_planted_a_fault_in_one_release_is_counted_under_that_release(monkeypatch):
    c = release_check.Check(SIMPLE)
    reversed_text = c.others["reversed"]
    real = c._release

    def faulty(world, name, **version):
        if version.get("text") == reversed_text:
            raise RulesDiverged("planted")
        return real(world, name, **version)

    monkeypatch.setattr(c, "_release", faulty)
    r = run(c)
    b = r["by_release"]
    assert b["reversed"]["rules_diverged"] == r["rules_diverged"] == r["situations"] > 0
    assert b["reversed"]["differing_situations"] == r["situations"] and b["reversed"]["releases"] == 0
    assert b["nothing"]["rules_diverged"] == b["rollback"]["rules_diverged"] == 0
    for k in KEYS:
        assert sum(x[k] for x in b.values()) == r[k], k
