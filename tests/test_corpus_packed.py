"""A clean clone holds eval/data/documents/chunks.jsonl only packed (chunks.jsonl.gz): the index reads the packed file when the plain one is absent,
with the same passages, and the E7 world is built from it."""

import gzip
import json

from docflow.stores.search_index import Corpus

ROWS = [{"doc": "d", "version": 1, "seq": s, "pages": [1, 1], "breadcrumb": "b", "content": f"passage {s}", "row": s} for s in range(3)]


def test_the_index_reads_the_packed_file_when_the_plain_one_is_absent(tmp_path):
    plain, packed = tmp_path / "plain", tmp_path / "packed"
    plain.mkdir(), packed.mkdir()
    text = "".join(json.dumps(r) + "\n" for r in ROWS)
    (plain / "chunks.jsonl").write_text(text, encoding="utf-8")
    with gzip.open(packed / "chunks.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(text)
    assert [p.content for p in Corpus.load(packed).passages] == [p.content for p in Corpus.load(plain).passages] == ["passage 0", "passage 1", "passage 2"]
    assert Corpus.load(packed).passages == Corpus.load(plain).passages
