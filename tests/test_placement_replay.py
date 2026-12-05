"""The recorded placement (`eval/data/placement.json`) replays document by document where it says."""

import json


def test_every_row_of_the_recorded_placement_replays_where_it_says():
    """The file in `eval/data` is replayed document by document, as the runs of the paper build their world: each document is put in the state it is recorded in, at the path and the step recorded."""
    from pathlib import Path

    from evalkit import corpus as C
    from evalkit import known

    data = Path(__file__).parent.parent / "eval" / "data"
    corpus, manifest = known.load(data / "documents", data / "same_topic_memos", embeddings=False)
    rows = json.loads((data / "placement.json").read_text())
    b = C.build(manifest, corpus)
    replayed = {(a["doc"], a["workflow"]): a for a in b.assignment}
    assert len(rows) == len(b.assignment) == len(replayed) == 1100
    for r in rows:
        a = replayed[(r["doc"], r["workflow"])]
        assert (a["unit"], a["path"], a["steps"], a["state"]) == (r["unit"], r["path"], r["steps"], r["state"]), r["doc"]
