"""The raw records of a timed run are on disk before any statistics, and the statistics are made again from them; a measure that only some
requests have (the reference, for some askers) is summarised over its own requests."""
import json

from evalkit.doccost import httpclient, records, run, stages


def rep(a, ref=None):
    out = {k: a for k in run.STAGES["keyword"]}
    out.update(plain_request=a, staged_equals_plain=True)
    if ref is not None:
        out.update(reference_request=ref, reference_equals_normal=True)
    return out


def rows():
    return [{"question": "q1", "asker": "p1", "channels": {"keyword": [rep(0.010), rep(0.011)]}},  # no reference for this asker
            {"question": "q2", "asker": "p2", "channels": {"keyword": [rep(0.020, 0.016), rep(0.021, 0.016)]}},
            {"question": "q3", "asker": "p3", "channels": {"keyword": [rep(0.030), rep(0.031)]}}]


def test_a_reference_for_some_askers_only_is_summarised_over_its_own_requests():
    m = run.summarise(rows(), ["keyword"], 100)["keyword"]
    assert m["e_request"]["pairs"] == 3 and m["e_request"]["requests"] == 6
    assert m["reference_request"]["pair_ids"] == ["q2|p2"] and m["reference_request"]["askers"] == 1  # labelled with its own pair, not the first
    assert m["access_adds"]["pairs"] == 1 and abs(m["access_adds"]["median"] - 4.5) < 1e-9
    assert m["reference_request"]["requests"] == 2 and m["requests_with_reference"] == 2


def test_the_http_measures_with_a_reference_for_some_askers_only():
    def hrep(a, ref=None):
        out = {k: a for k in httpclient.HTTP_STAGES["keyword"]}
        out.update(plain_request=a, staged_equals_plain=True)
        if ref is not None:
            out.update(reference_request=ref, reference_server=ref, reference_equals_normal=True)
        return out
    rs = [{"question": "q1", "asker": "p1", "channels": {"keyword": [hrep(0.01, 0.006)]}}, {"question": "q2", "asker": "p2", "channels": {"keyword": [hrep(0.02)]}}]
    m = run.summarise(rs, ["keyword"], 100, None, httpclient.HTTP_STAGES, instrumented={"keyword"})["keyword"]
    assert m["access_adds_enforcing"]["pairs"] == 1 and m["a_visible"]["pairs"] == 2


def test_records_are_written_as_they_go_and_read_back(tmp_path):
    path = tmp_path / "run.json.records.jsonl"
    w = records.Records(path)
    w.write("header", study="document cost", settings={"channels": ["keyword"]}, collection={"documents": 100})
    for i, row in enumerate(rows()):
        w.write("row", index=i, row={k: v for k, v in row.items() if k != "channels"})
        for r in row["channels"]["keyword"]:
            w.write("rep", index=i, channel="keyword", rec=r)
    w.sync()
    saved = records.load(path)  # read while the run is still going: no tail yet
    assert saved["tail"] is None and [len(r["channels"]["keyword"]) for r in saved["rows"]] == [2, 2, 2]
    part = run.finish(saved)
    assert part["unfinished"] and part["summary"]["keyword"]["e_request"]["pairs"] == 3
    w.write("tail", timed_seconds=1.0, references=[], failures=[])
    w.close()
    with open(path, "a") as f:
        f.write('{"kind": "rep", "index": 0, "chan')  # a last line cut off by a stop is skipped
    done = run.finish(records.load(path))
    assert "unfinished" not in done and done["timed_seconds"] == 1.0
    assert done["summary"] == part["summary"]
    records.Records(path).close()  # a new run on the same path keeps the earlier records beside
    assert len(list(tmp_path.glob("run.json.records.jsonl.*"))) == 1
