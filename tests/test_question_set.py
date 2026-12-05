"""The question set (eval/data/questions/questions.json) against its title rule:
a question about the documents does not copy three consecutive words of the document's title, and a regulation question uses
three consecutive words of its title only where the asked article of the reader's version uses them too (the article's own name for a quantity).

    python3 -m pytest tests/test_question_set.py      or      python3 tests/test_question_set.py
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "eval/data/questions/questions.json"
REGULATIONS = ROOT / "eval/data/regulations/chunks.jsonl"
HEADING = re.compile(r"(?<![\w])Pasal (\d+)[ \t]*(?:\n|$|(?=\(1\)))")
ASKED = re.compile(r"\b[Pp]asal\s+(\d+)")


def triples(text: str) -> set:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[k:k + 3]) for k in range(len(words) - 2)}


def strings(q: dict) -> list:
    return [("question", q["text"])] + [(f"paraphrase {k}", p) for k, p in enumerate(q["paraphrases"], 1)]


def is_heading(text: str, start: int) -> bool:
    """'Pasal N' opens an article at a line start, after a sentence end, or after an upper-case title word; a cross-reference follows a lower-case word."""
    if start == 0 or text[start - 1] == "\n":
        return True
    before = text[:start]
    if re.search(r"[.;:)]\s$", before):
        return True
    m = re.search(r"(\S+)\s+$", before)
    return bool(m and m.group(1)[0].isupper())


def article(text: str, n: int) -> str:
    """Article n of one version's text, from its heading to the next heading with a larger number."""
    heads = [(m.start(), int(m.group(1))) for m in HEADING.finditer(text) if is_heading(text, m.start())]
    for i, (pos, k) in enumerate(heads):
        if k == n:
            end = next((p for p, k2 in heads[i + 1:] if k2 > n), len(text))
            return text[pos:end]
    return ""


def load_regulation_text() -> dict:
    parts: dict = {}
    for line in REGULATIONS.open(encoding="utf-8"):
        c = json.loads(line)
        parts.setdefault((c["doc"], int(c["version"])), []).append((c["seq"], c["content"]))
    return {k: "\n".join(t for _, t in sorted(v)) for k, v in parts.items()}


def title_copies(questions: list, regulation_text: dict) -> tuple:
    """(failures, regulation questions checked against their article)."""
    fails, checked = [], []
    for q in questions:
        title = triples(q["title"])
        hits = [(where, sorted(triples(t) & title)) for where, t in strings(q) if triples(t) & title]
        if not hits:
            continue
        if q["workflow"] != "regulation_single":
            fails += [(q["id"], where, hit) for where, hit in hits]
            continue
        asked = [int(n) for n in ASKED.findall(q["text"])]
        text = regulation_text.get((q["doc"], int(q["world_versions"])), "")
        allowed = set().union(*(triples(article(text, n)) for n in asked)) if asked else set()
        checked.append(q["id"])
        fails += [(q["id"], where, [h for h in hit if h not in allowed]) for where, hit in hits if set(hit) - allowed]
    return fails, checked


def check_question_set() -> tuple:
    return title_copies(json.loads(QUESTIONS.read_text(encoding="utf-8")), load_regulation_text())


def test_title_rule_on_the_question_set():
    assert check_question_set()[0] == []


def test_title_rule_detects_copies():
    doc = {"id": "x", "workflow": "card1_policy_analysis_simple", "title": "Reformasi subsidi energi rumah tangga",
           "text": "Menurut kajian subsidi energi rumah tangga, berapa angkanya?", "paraphrases": ["a", "b", "c"]}
    reg = {"id": "y", "workflow": "regulation_single", "title": "pengawasan dana bagi hasil", "doc": "r", "world_versions": 1,
           "text": "Berapa sanksi pengembalian Dana Bagi Hasil dalam Pasal 9 peraturan Nomor 1/PMK.07/2032?", "paraphrases": ["a", "b", "c"]}
    in_article = {("r", 1): "Pasal 8\nTarif ditetapkan.\n\nPasal 9\nSanksi pengembalian Dana Bagi Hasil sebesar 2%.\n\nPasal 10\nSelesai."}
    elsewhere = {("r", 1): "Pasal 1\nDana Bagi Hasil adalah dana.\n\nPasal 9\nSanksi sebesar 2%.\n\nPasal 10\nSelesai."}
    assert title_copies([doc], {})[0]
    assert title_copies([reg], in_article) == ([], ["y"])
    assert title_copies([reg], elsewhere)[0]


if __name__ == "__main__":
    test_title_rule_detects_copies()
    fails, checked = check_question_set()
    print("regulation questions checked against their article:", ", ".join(checked))
    print("failures:", fails)
    assert fails == []
    print("ok")
