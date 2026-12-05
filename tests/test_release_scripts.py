"""The small scripts around the results: the default store of the grid and the log reader that takes `.json.gz`. No network."""

import gzip
import json
from pathlib import Path

from evalkit import report
from evalkit import run as run_mod

ROOT = Path(__file__).parent.parent


def _store_of_a_grid_run(monkeypatch, argv, database_url):
    seen = {}

    class Fake:
        def __init__(self, workflow, baseline=False, repo="memory", http=True):
            seen["repo"] = repo

        def run(self, max_paths=None):
            return self

        def summary(self):
            return {}

        def disagreements(self):
            return []

        def digest_check_disagreements(self):  # main also reports the signatures over the version before the newest
            return []

        digest_checks, records = [], []

    monkeypatch.setattr(run_mod, "Run", Fake)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    if database_url:
        monkeypatch.setenv("DATABASE_URL", database_url)
    run_mod.main(argv)
    return seen["repo"]


def test_the_grid_reads_from_postgresql_when_there_is_a_database_and_from_memory_otherwise(monkeypatch, capsys):
    assert _store_of_a_grid_run(monkeypatch, ["wf"], "postgresql://x") == "postgres"
    assert _store_of_a_grid_run(monkeypatch, ["wf"], None) == "memory"
    assert _store_of_a_grid_run(monkeypatch, ["wf", "--repo", "memory"], "postgresql://x") == "memory"  # the option wins


def test_a_grid_log_is_read_from_its_gz_copy_when_the_plain_file_is_not_there(tmp_path):
    (tmp_path / "a.json.gz").write_bytes(gzip.compress(json.dumps({"records": [1]}).encode()))
    assert report.load(tmp_path, "a.json") == {"records": [1]}
    (tmp_path / "a.json").write_text(json.dumps({"records": [2]}))
    assert report.load(tmp_path, "a.json") == {"records": [2]}  # the plain file first
    assert report.load(tmp_path, "b.json") is None


def test_the_default_run_adds_e6_and_e7_only_when_a_model_can_be_reached(monkeypatch, capsys):
    from evalkit import reproduce
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert reproduce.chosen(None, False) == set(reproduce.NO_MODEL.split(","))
    assert "skipped" in capsys.readouterr().out
    assert reproduce.chosen(None, True) >= {"e6", "e7"}  # the fake model
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    assert reproduce.chosen(None, False) >= {"e6", "e7"} and reproduce.chosen("grid", False) == {"grid"}


def test_the_unfiltered_retrieval_reads_every_version_and_the_filtered_one_only_what_may_be_read():
    """`--no-filter` of E5: the search is given every (document, version) of the corpus; a hit the asker may not read is counted as hidden."""
    from docflow.stores.search_index import Corpus
    from evalkit import retrieval_utility as U

    corpus = Corpus([], __import__("array").array("f"))
    corpus.add("a", 1, ["zebra alpha old"], None)
    corpus.add("a", 2, ["zebra alpha new"], None)
    corpus.add("b", 1, ["zebra beta secret"], None)
    visible = {"a": 2}  # what one person may read
    assert [(p.doc, p.version) for _, p in corpus.search("zebra", visible, 10)] == [("a", 2)]
    everything = U._everything(corpus)
    found = {(p.doc, p.version) for _, p in corpus.search("zebra", everything, 10)}
    assert found == {("a", 1), ("a", 2), ("b", 1)}
    assert {hit for hit in found if visible.get(hit[0]) != hit[1]} == {("a", 1), ("b", 1)}  # what `hidden_in_top10` counts


def test_a_static_policy_is_scored_like_a_request_of_the_grid():
    """The static baseline scores an outcome as the grid does: a wrongful allow, a wrongful denial, and a wrong version (which counts in both of the others)."""
    from evalkit import static_baseline as B

    assert B.score([["d", 1]], [["d", 1]]) == (False, False, False)  # served as the oracle says
    assert B.score([], [["d", 2]]) == (True, False, False)  # allowed, the oracle denies
    assert B.score([["d", 1]], []) == (False, True, False)  # denied, the oracle allows
    assert B.score([["d", 1]], [["d", 2]]) == (True, True, True)  # the newest version where the oracle serves an earlier one


def test_a_policy_that_serves_one_version_answers_requests_that_name_a_version_only_for_that_version():
    from evalkit import static_baseline as B

    assert B.serve_version([["d", 3]], 2, "get") == [["d", 2]]                    # the newest is 3: version 2 exists and is served
    assert B.serve_version([["d", 3]], 2, "tool_search") == [["d", 2]]
    assert B.serve_version([["d", 1]], 2, "list") == []                           # a document with fewer than k versions
    assert B.serve_version([["d", 2]], 2, "get_version") == [["d", 2]]            # the request names the served version
    assert B.serve_version([["d", 3]], 2, "get_version") == []                    # it names another version: nothing
    assert B.serve_version([["d", 1]], 2, "tool_get_version") == []
    assert B.serve_version([], 2, "get_version") == []
    assert B.returned(2, [["d", 3]], "get_version") == [] and B.returned(True, [["d", 3]], "get_version") == [["d", 3]] and B.returned(False, [["d", 3]], "get_version") == []


def test_the_best_state_blind_outcome_is_the_best_of_all_and_version_k_can_be_strictly_best():
    from evalkit import static_baseline as B

    # one class, four requests; the document has versions 1 to 3, the unrestricted run returns the newest (3); the oracle serves version 2 in every request
    own = [{"channel": c, "want": [["d", 2]], "class": "c"} for c in ("get", "list", "keyword", "get_version")]
    off = [{"channel": c, "got": [["d", 3]]} for c in ("get", "list", "keyword", "get_version")]
    off[3]["got"] = [["d", 2]]                                  # the request names version 2, the unrestricted run returns it
    idx = [0, 1, 2, 3]
    best, fails = B.best_outcome(own, off, idx, [1, 2, 3])
    assert best == 2 and fails == 0                           # version 2: strictly better than the newest (3 failures) and refusal (4 failures)
    # a request that names version 3 is answered by a policy that serves only version 2 with nothing
    own2 = [{"channel": "get_version", "want": [["d", 3]], "class": "c"}]
    off2 = [{"channel": "get_version", "got": [["d", 3]]}]
    assert B.best_outcome(own2, off2, [0], [1, 2, 3])[0] is True and B.best_outcome(own2, off2, [0], [1, 2, 3])[1] == 0


def test_the_state_blind_baseline_recounted_independently_is_8058_of_85066():
    from evalkit import static_baseline as B

    total = sum(sum(B.recount(w).values()) for w in B.WORKFLOWS)
    assert total == 8058
    assert sum(sum(B.recount(w, "newest_only_k_le_v").values()) for w in B.WORKFLOWS) >= 8058   # a weaker rule for the baseline cannot do better



def test_the_state_blind_lattice_has_8058_at_the_class_and_8036_at_the_finest_grain_over_85066_reads():
    from evalkit import static_baseline as B

    total = {g: 0 for g in B.GROUPINGS}
    reads = 0
    for w in B.WORKFLOWS:
        lat = B.lattice(w)
        reads += lat["reads"]
        for g in B.GROUPINGS:
            total[g] += lat[g]["either"]
    assert reads == 85066
    assert total["class"] == 8058 and total["person x document x channel x named version"] == 8036
    assert list(total.values()) == sorted(total.values(), reverse=True)           # a finer grouping never fails more requests
