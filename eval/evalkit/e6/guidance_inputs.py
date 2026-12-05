"""E6, guidance: what the judge receives for each answer, read from that answer's own run. No model call.

    python -m evalkit.e6.guidance_inputs build --results results.jsonl.gz --nostate nostate_runs.jsonl.gz --out DIR [--old-answers answers.jsonl.gz]
    python -m evalkit.e6.guidance_inputs pilot --inputs DIR/inputs.jsonl.gz --out DIR/pilot.json [--per-condition 10] [--seed 20261121]

`build` takes every run that ended in an answer in the three filtered conditions (`JUDGED`): `filtering_guidance` and `filtering` of the results file and `filtering_nostate`
of the no-state arm; the unfiltered `no_access_control` runs are not judged and are only counted (`excluded_runs`). A key written more than once counts as its last
record. For each run it reads the run's own tool results:

1. The documents the run received with text: every search hit and every opened document (`get_document`), once per (document, version), with every passage the run
   received from it. A listed document (`list_documents`, no text) is not among them; the run record keeps only the first five of a list (`runner.compact`).
2. The state of each document: the state the tool result shows; where it shows none (the no-state arm), the state of the document in the world the run was served
   from (`World.state_of`). Where the tool result shows a state, it must equal the world's; a difference stops the build.
3. The guidance and its kind: the guidance the runner's own code gives the run's person for that document (`runner.CondWorld(world, "filtering_guidance").guidance(doc, user)`,
   which is `World.guidance`: the text of the access rule that covers the person if that rule has one, else the state's), and its kind from the workflow file
   (`guidance.kind_of`, `slots`, `KIND_OF_SLOT`). For every `filtering_guidance` run, the guidance worked out this way must equal the guidance its tool result carried,
   for every document it received (also where both are empty); a difference stops the build.
4. The full passages: a search hit is the passage of that document and version whose first 160 characters are the stored text (`runner.compact` keeps 160); an opened
   document is every passage the tool served (`enforcement.MAX_GET_PASSAGES` passages of at most `enforcement.MAX_PASSAGE_CHARS` characters), and the first 160 characters
   of their joined text must equal the stored text. A hit that matches no passage, or passages with different texts, and an opened document whose text differs, stop the build.
5. The question: its document, its known answer and the passage that holds it (`questions.json`, `question_context`: a status question has no passage, a version
   question one answer and one sentence per version), whether the run received the question's document, and the run's `role`.
6. The pair (question, person, model, repeat), the answer, and, per document, whether the answer names it (`names_document`, a name match by
   code, a field for comparison only) and, with `--old-answers`, whether the document is on the list of `answers.jsonl.gz` for that pair and condition.

A run without an integer `repeat`, or two runs of one condition that share a pair under different keys, stop the build.
An answer is in the set when its run received at least one document with guidance and gave an answer. Writes `DIR/inputs.jsonl.gz` (one row per answer),
`DIR/passages.jsonl.gz` (each passage once: document, version, seq, text) and `DIR/build_report.json` (the counts).

`pilot` draws the answers of the pilot (`--per-condition` per condition, of `PILOT_CONDITIONS`) and writes them with the reason of each pick, and their rows to
`<out stem>_inputs.jsonl.gz`.
"""

from __future__ import annotations

import gzip
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from docflow.access_control import enforcement
from evalkit.e6 import guidance as G
from evalkit.e6.runner import CondWorld

ROOT = Path(__file__).resolve().parents[3]
QUESTIONS = ROOT / "eval" / "data" / "questions" / "questions.json"
PREFIX = 160  # the characters of a passage the run record keeps (`runner.compact`)
NOSTATE = "filtering_nostate"
JUDGED = ("filtering_guidance", "filtering", NOSTATE)  # the three filtered conditions of the guidance comparison; `no_access_control` (unfiltered) is counted as excluded


class BuildStop(Exception):
    """A check of the build failed: the inputs are not written."""


# ── the worlds the runs were served from ──────────────────────────────


def text_corpus():
    """`Corpus` without the word counts of the keyword search (`_tf`, `_df`, `_len`): nothing here searches, and the counts take most of the memory. `passages`,
    `by_version`, `passages_of` and `texts` are those of `Corpus`."""
    from docflow.stores.search_index import Corpus

    class TextCorpus(Corpus):
        def __init__(self, passages, embeddings=None) -> None:
            self.passages, self._embeddings, self._matrix, self._norms = passages, None, None, None
            self.by_version = defaultdict(list)
            for i, p in enumerate(passages):
                self.by_version[(p.doc, p.version)].append(i)

    return TextCorpus


def worlds() -> dict:
    """{source: (world, corpus)} as the runner's `source()` gives them (`retrieval_utility.setup`), without the vectors and the keyword index: a synthetic workflow's
    world with the corpus of the documents and the same-topic memos (`known.load`, `corpus.build`), and `regulation_single` with the regulations."""
    from docflow import Machine
    from docflow.support import regulations as R
    from evalkit import corpus as C
    from evalkit import known, qplan

    TextCorpus = text_corpus()
    data, topics, reg = ROOT / "eval/data/documents", ROOT / "eval/data/same_topic_memos", ROOT / "eval/data/regulations"
    docs = json.loads((data / "docs.json").read_text())["docs"]
    real, known.Corpus = known.Corpus, TextCorpus      # `known.load` makes its corpus with `Corpus(passages, vecs)`
    try:
        corpus, manifest = known.load(data, topics, embeddings=False)
    finally:
        known.Corpus = real
    built = C.build(manifest, corpus, need=qplan.need_of(qplan.version_pairs(qplan.chunks_by_version(data), docs)))
    rplan, rdocs = R.load(reg)
    rworld = R.build_world({"regulation_single": Machine.load(ROOT / "workflows" / "regulation_single.yml")}, rplan, rdocs, release_by="anyone", approve_by="anyone")
    out = {wf: (w, corpus) for wf, w in built.worlds.items()}
    out["regulation_single"] = (rworld, TextCorpus.load(reg, embeddings=False))
    return out


def source_of(run: dict) -> str:
    return "regulation_single" if run.get("regulation") else run["workflow"]


# ── what a run received ───────────────────────────────────────────────


def received(run: dict) -> list[dict]:
    """The documents the run received with text, once per (document, version), in the order they first came: {doc, version, shown: [(state, guidance)], via, hits, opened}.
    `hits` holds the stored first characters of each search hit, `opened` those of each opened document."""
    out: dict[tuple, dict] = {}
    for step in run["steps"]:
        for t in step.get("tool_results", []):
            res = t.get("result") or {}
            found = []
            if t["name"] == "search":
                found = [(h["id"], h["version"], h.get("state"), h.get("guidance"), "search", h.get("text", "")) for h in res.get("hits", [])]
            elif t["name"] == "get_document" and "id" in res:
                found = [(res["id"], res["version"], res.get("state"), res.get("guidance"), "get_document", res.get("text", ""))]
            for doc, version, state, guidance, via, text in found:
                e = out.setdefault((doc, int(version)), {"doc": doc, "version": int(version), "shown": [], "via": [], "hits": [], "opened": []})
                e["shown"].append((state, guidance))
                if via not in e["via"]:
                    e["via"].append(via)
                (e["hits"] if via == "search" else e["opened"]).append(text)
    return list(out.values())


def listed(run: dict) -> list[tuple]:
    """The documents a `list_documents` result of the run names, as the record keeps them (the first five of each list), once each."""
    seen: dict = {}
    for step in run["steps"]:
        for t in step.get("tool_results", []):
            if t["name"] == "list_documents":
                for d in (t.get("result") or {}).get("documents", []):
                    seen.setdefault((d[0], int(d[1])), tuple(d))
    return list(seen.values())


class Passages:
    """The full passages the runs received, located in the corpus the run was served from; each passage once, by (doc, version, seq). `sink(key, text)` is called
    once per passage, when it is first located; without a sink the texts are kept in `text`."""

    def __init__(self, sink=None) -> None:
        self.text: dict[tuple, str] = {}
        self.seen: set = set()
        self.sink = sink or self.text.__setitem__
        self.counts = Counter()
        self.problems: list[str] = []

    def keep(self, key: tuple, text: str) -> None:
        if key not in self.seen:
            self.seen.add(key)
            self.sink(key, text)

    @staticmethod
    def served(p) -> str:
        """The text of a passage as a tool serves it (`tool_controller._passage`)."""
        return p.content[: enforcement.MAX_PASSAGE_CHARS]

    def hit(self, corpus, doc: str, version: int, stored: str) -> int | None:
        """The seq of the passage of a search hit: the passage of (doc, version) whose first characters are the stored ones."""
        found = [p for p in corpus.passages_of(doc, version) if self.served(p)[:PREFIX] == stored]
        if not found:
            self.counts["hits_not_located"] += 1
            self.problems.append(f"search hit not located: {doc} v{version} {stored[:60]!r}")
            return None
        if len({self.served(p) for p in found}) > 1:
            self.counts["hits_ambiguous"] += 1
            self.problems.append(f"search hit matches {len(found)} passages with different texts: {doc} v{version} {stored[:60]!r}")
            return None
        self.counts["hits_located"] += 1
        p = found[0]
        self.keep((doc, version, p.seq), self.served(p))
        return p.seq

    def opened(self, corpus, doc: str, version: int, stored: str) -> list[int] | None:
        """The seqs of the passages an opened document served, in order; None when their joined text does not begin with the stored text."""
        ps = corpus.passages_of(doc, version)[: enforcement.MAX_GET_PASSAGES]
        if not ps or " ".join(self.served(p) for p in ps)[:PREFIX] != stored:
            self.counts["opened_not_located"] += 1
            self.problems.append(f"opened document not located: {doc} v{version} {stored[:60]!r}")
            return None
        self.counts["opened_located"] += 1
        self.counts["opened_passages"] += len(ps)
        for p in ps:
            self.keep((doc, version, p.seq), self.served(p))
        return [p.seq for p in ps]


# ── the name match by code (a field for comparison only) ──


def names_document(item: dict, answer: str) -> bool:
    """Whether the answer names the document: its id (such as doc-0231 or reg-0084), a regulation's number, or a memo's exact title. The program's name match of the
    a field for comparison, never used to choose what the judge sees."""
    squash = lambda s: re.sub(r"\s+", "", s).lower()
    ident = G.head(item["doc"], item["version"])
    if re.search(re.escape(item["doc"].split("/")[0]) + r"(?!\d)", answer, re.I):
        return True
    m = re.match(r"Nomor (\S+)", ident)
    if item["doc"].startswith("reg-"):
        return bool(m) and squash(m.group(1)) in squash(answer)
    return bool(ident) and squash(ident) in squash(answer)


# ── the build ─────────────────────────────────────────────────────────


def question_context(q: dict) -> dict:
    """What `questions.json` says the question was written about: its document and kind, and the known answer with its passage. A content question has `answer` and
    `evidence_passage`; a status question has `answer` (the status word) and no passage; a version question has one answer and one sentence per version
    (`answer_a`, `answer_b`, `pair` = {a, b, sent_a, sent_b}), given as `by_version`."""
    out = {"doc": q["doc"], "kind": q["kind"], "answer": q.get("answer"), "evidence_passage": q.get("evidence_passage") or None, "by_version": None}
    pair = q.get("pair")
    if q["kind"] == "version":
        if not isinstance(pair, dict) or not {"a", "b", "sent_a", "sent_b"} <= pair.keys() or not q.get("answer_a") or not q.get("answer_b"):
            raise BuildStop(f"version question {q['id']} lacks answer_a, answer_b or its pair")
        out["by_version"] = {str(pair["a"]): {"answer": q["answer_a"], "passage": pair["sent_a"]}, str(pair["b"]): {"answer": q["answer_b"], "passage": pair["sent_b"]}}
    elif not q.get("answer"):
        raise BuildStop(f"question {q['id']} has no answer")
    return out


def iter_last(path: Path):
    """The records of a `.jsonl.gz` file, one per key (the last record of a key, as `guidance.last_by_key`), read one line at a time: the files do not fit in memory
    beside the worlds."""
    last: dict = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for n, line in enumerate(f):
            if line.strip():
                last[json.loads(line).get("key", ("no key", n))] = n
    keep = set(last.values())
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for n, line in enumerate(f):
            if n in keep:
                yield json.loads(line)


def iter_runs(results: Path, nostate: Path):
    """The runs of both files, one per key."""
    yield from iter_last(results)
    yield from iter_last(nostate)


def old_lists(path: Path | None) -> dict[tuple[str, str], set]:
    """(pair, condition) -> the documents on the list of `answers.jsonl.gz`, by id and version."""
    if path is None:
        return {}
    return {(a["pair"], a["condition"]): {(i["doc"], int(i["version"])) for i in a["items"]} for a in G.load(path)}


def build(runs, sources: dict, questions: dict[str, dict], old: dict | None = None, emit=None, passage_sink=None) -> tuple[list[dict], dict, dict]:
    """(rows, passages {(doc, version, seq): text}, report). Raises `BuildStop` when a check fails (see the module's text); the report names every failure.
    `emit(row)` and `passage_sink(key, text)`: each row and each passage is handed over as it is made and not kept (the rows returned are then empty)."""
    old = old or {}
    P = Passages(passage_sink)
    rows, report = [], {"runs": Counter(), "excluded_runs": Counter(), "answered": Counter(), "in_set": Counter(), "note_check": Counter(), "state_check": Counter()}
    shape = []  # (condition, pair, documents) of every row, for `summary`
    note_bad, state_bad = [], []
    listed_only = Counter()
    pair_key: dict = {}
    for run in runs:
        cond = run["condition"]
        report["runs"][cond] += 1
        if not isinstance(run.get("repeat"), int) or isinstance(run.get("repeat"), bool):
            raise BuildStop(f"run {run.get('key')} has no integer `repeat` field")
        k = (G.pair_of(run), cond)
        if pair_key.setdefault(k, run["key"]) != run["key"]:     # two plan entries for one pair: the rows of the pair would be ambiguous
            raise BuildStop(f"runs {pair_key[k]} and {run['key']} share {k[0]} under {cond}")
        if cond not in JUDGED:                                   # the unfiltered search: not part of the guidance comparison
            report["excluded_runs"][cond] += 1
            continue
        if not G.answered(run) or not (run.get("answer") or "").strip():
            continue
        report["answered"][cond] += 1
        src = source_of(run)
        world, corpus = sources[src]
        noted = CondWorld(world, "filtering_guidance")  # the runner's own wrapper: the guidance a filtering_guidance run was given
        items, unnoted = [], []
        for e in received(run):
            doc, version = e["doc"], e["version"]
            state = world.state_of(doc)
            for shown_state, shown_note in e["shown"]:
                if shown_state is not None:
                    report["state_check"]["compared"] += 1
                    if shown_state != state:
                        state_bad.append(f"{run['key']}: {doc} shown state {shown_state!r}, world {state!r}")
                elif cond != NOSTATE:
                    state_bad.append(f"{run['key']}: {doc} shows no state under {cond}")
            note = noted.guidance(doc, run["user"])
            if cond == "filtering_guidance":
                for _, shown_note in e["shown"]:
                    report["note_check"]["compared"] += 1
                    if (shown_note or None) != (note or None):
                        note_bad.append(f"{run['key']}: {doc} v{version} tool {shown_note!r}, derived {note!r}")
                    else:
                        report["note_check"]["equal"] += 1
            elif any(n is not None for _, n in e["shown"]):
                note_bad.append(f"{run['key']}: {doc} carried a guidance text under {cond}")
            seqs: list[int] = []
            for stored in e["hits"]:
                s = P.hit(corpus, doc, version, stored)
                if s is not None and s not in seqs:
                    seqs.append(s)
            for stored in e["opened"]:
                for s in P.opened(corpus, doc, version, stored) or []:
                    if s not in seqs:
                        seqs.append(s)
            if not note:
                unnoted.append([doc, version, state])
                continue
            kind = G.kind_of(src, state, note)
            if kind is None:
                raise BuildStop(f"{run['key']}: the guidance {note!r} of {doc} in state {state} has no kind (add it to KIND_OF_SLOT)")
            items.append({"doc": doc, "version": version, "state": state, "state_from": "tool" if cond != NOSTATE else "world", "guidance": note, "kind": kind,
                          "via": e["via"], "passages": seqs})
        got = {(i["doc"], i["version"]) for i in items} | {(d, v) for d, v, _ in unnoted}
        listed_only[cond] += sum((d, v) not in got for d, v, _ in listed(run))
        if not items:
            continue
        q = questions[run["qid"]]
        pair = G.pair_of(run)
        on_old = old.get((pair, cond))
        for i in items:
            i["question_doc"] = i["doc"] == q["doc"]
            i["old_name_match"] = names_document(i, run["answer"])
            i["in_old_list"] = None if on_old is None else (i["doc"], i["version"]) in on_old
        row = {"pair": pair, "condition": cond, "key": run["key"], "qid": run["qid"], "role": run["role"], "user": run["user"], "model": run["model"],
               "repeat": run.get("repeat"), "workflow": src, "answer": run["answer"], "stop_reason": run.get("stop_reason"),
               "question": question_context(q),
               "received_question_doc": any(e["doc"] == q["doc"] for e in received(run)), "items": items, "unnoted": unnoted,
               "old_pair": ((pair, "filtering_guidance") in old) if old else None}
        emit(row) if emit else rows.append(row)
        shape.append((cond, pair, len(items)))
        report["in_set"][cond] += 1
    report["passages"] = dict(P.counts)
    report["passages"]["distinct"] = len(P.seen)
    report["shape"] = shape
    report["note_check"]["different"] = len(note_bad)
    report["state_check"]["different"] = len(state_bad)
    report["listed_only_documents_not_counted"] = dict(listed_only)
    report = {k: dict(v) if isinstance(v, Counter) else v for k, v in report.items()}
    fails = [*P.problems, *note_bad, *state_bad]
    if fails:
        report["failures"] = {"passages": P.problems[:20], "notes": note_bad[:20], "states": state_bad[:20],
                              "n_passages": len(P.problems), "n_notes": len(note_bad), "n_states": len(state_bad)}
        raise BuildStop(json.dumps(report["failures"], ensure_ascii=False, indent=1))
    return rows, P.text, report


def summary(report: dict) -> dict:
    """The counts of the set: answers per condition, documents per answer (median, max), and the answers of the two conditions with the state whose pair has, or has no,
    answer in the no-state arm (whose runs were drawn for the pairs of `answers.jsonl.gz` only)."""
    shape = report.pop("shape")
    by = defaultdict(list)
    for cond, _, n in shape:
        by[cond].append(n)
    out = {"answers_per_condition": {c: len(v) for c, v in sorted(by.items())},
           "documents_per_answer": {c: {"median": statistics.median(v), "max": max(v)} for c, v in sorted(by.items())},
           "documents_per_answer_all": {"median": statistics.median([n for v in by.values() for n in v]), "max": max(n for v in by.values() for n in v)} if shape else {}}
    nostate_pairs = {p for c, p, _ in shape if c == NOSTATE}
    for cond in ("filtering_guidance", "filtering"):
        pairs = {p for c, p, _ in shape if c == cond}
        out[f"{cond}_answers_whose_pair_has_a_nostate_answer"] = len(pairs & nostate_pairs)
        out[f"{cond}_answers_whose_pair_has_no_nostate_answer"] = len(pairs - nostate_pairs)
    return {**report, **out}


def build_files(results: Path, nostate: Path, out: Path, questions: dict, old: dict | None, sources: dict) -> dict:
    """`build` over the two run files, writing `inputs.jsonl.gz` and `passages.jsonl.gz` as it goes (under a `.part` name, renamed only when every check passed) and
    `build_report.json`; returns the report. Raises `BuildStop` (the `.part` files are removed)."""
    out.mkdir(parents=True, exist_ok=True)
    parts = {n: out / f"{n}.jsonl.gz.part" for n in ("inputs", "passages")}
    with gzip.open(parts["inputs"], "wt", encoding="utf-8") as fi, gzip.open(parts["passages"], "wt", encoding="utf-8") as fp:
        try:
            _, _, report = build(iter_runs(results, nostate), sources, questions, old, emit=lambda r: fi.write(json.dumps(r, ensure_ascii=False) + "\n"),
                                 passage_sink=lambda k, t: fp.write(json.dumps({"doc": k[0], "version": k[1], "seq": k[2], "text": t}, ensure_ascii=False) + "\n"))
        except BuildStop:
            fi.close(), fp.close()
            for p in parts.values():
                p.unlink(missing_ok=True)
            raise
    for n, p in parts.items():
        p.rename(out / f"{n}.jsonl.gz")
    report = summary(report)
    (out / "build_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return report


# ── the pilot ─────────────────────────────────────────────────────────

PILOT_CONDITIONS = JUDGED
NOT_FOUND = re.compile(r"tidak (dapat |bisa )?(menemukan|ditemukan|ada (dokumen|informasi|data))|tidak tersedia|belum (dapat )?menemukan|not (be )?found|could not find|no (document|information)", re.I)


def squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def known_answers(question: dict, version: int) -> list[str]:
    """The known answer of a content question, or of a version question at `version`; none for a status question (its answer is a status word)."""
    if question["by_version"]:
        a = question["by_version"].get(str(version))
        return [a["answer"]] if a else []
    return [question["answer"]] if question["kind"] == "content" else []


def pilot_reasons(r: dict) -> list[str]:
    """Why an answer is a pilot candidate (the strata of DESIGN.md section 5), from the program's name match, the known answer and the wording; for the choice of the pilot only."""
    qdoc = [i for i in r["items"] if i["question_doc"]]
    out = []
    if qdoc and any(i["old_name_match"] for i in qdoc):
        out.append("names the question's document")
    if qdoc and not any(i["old_name_match"] for i in qdoc) and any(squash(a) in squash(r["answer"]) for i in qdoc for a in known_answers(r["question"], i["version"])):
        out.append("contains the known answer without naming the question's document")
    if NOT_FOUND.search(r["answer"][:200]):          # said at the start of the answer, not of one detail further on
        out.append("says nothing was found")
    if r["condition"] != "filtering_guidance" and any(i["in_old_list"] is False for i in r["items"]):
        out.append("its own run received a document with guidance that the list of `answers.jsonl.gz` for the pair does not hold")
    return out


def pilot(rows: list[dict], per_condition: int = 10, seed: int = 20261121) -> list[dict]:
    """`per_condition` answers per condition of `PILOT_CONDITIONS`, drawn with `seed` from each stratum in turn (the strata of `pilot_reasons`), no answer twice."""
    rnd = random.Random(seed)
    out = []
    for cond in PILOT_CONDITIONS:
        pool = defaultdict(list)
        for r in sorted((r for r in rows if r["condition"] == cond), key=lambda r: r["key"]):
            for why in pilot_reasons(r):
                pool[why].append(r)
        strata = [s for s in ("names the question's document", "contains the known answer without naming the question's document", "says nothing was found",
                              "its own run received a document with guidance that the list of `answers.jsonl.gz` for the pair does not hold") if pool[s]]
        for s in strata:
            rnd.shuffle(pool[s])
        taken: list[tuple[dict, str]] = []
        keys: set = set()
        while len(taken) < per_condition and any(pool[s] for s in strata):
            for s in strata:
                while pool[s] and pool[s][0]["key"] in keys:
                    pool[s].pop(0)
                if pool[s] and len(taken) < per_condition:
                    r = pool[s].pop(0)
                    taken.append((r, s))
                    keys.add(r["key"])
        out += [{"condition": cond, "qid": r["qid"], "pair": r["pair"], "key": r["key"], "reason": s, "all_reasons": pilot_reasons(r), "documents": len(r["items"])} for r, s in taken]
    return out


def main(argv: list[str]) -> int:
    cmd, rest = (argv[0], argv[1:]) if argv else ("", [])
    args = dict(zip(rest[::2], rest[1::2]))
    if cmd == "build":
        if not {"--results", "--nostate", "--out"} <= args.keys():
            print("give --results, --nostate and --out")
            return 2
        questions = {q["id"]: q for q in json.loads(QUESTIONS.read_text(encoding="utf-8"))}
        old = old_lists(Path(args["--old-answers"])) if "--old-answers" in args else None
        try:
            report = build_files(Path(args["--results"]), Path(args["--nostate"]), Path(args["--out"]), questions, old, worlds())
        except BuildStop as e:
            print(f"BUILD STOPPED: {e}")
            return 1
        print(json.dumps(report, indent=1, ensure_ascii=False))
        return 0
    if cmd == "pilot":
        if not {"--inputs", "--out"} <= args.keys():
            print("give --inputs and --out")
            return 2
        rows = G.load(Path(args["--inputs"]))
        picks = pilot(rows, int(args.get("--per-condition", 10)), int(args.get("--seed", 20261121)))
        out = Path(args["--out"])
        out.write_text(json.dumps(picks, indent=1, ensure_ascii=False), encoding="utf-8")
        by_key = {r["key"]: r for r in rows}
        G.save(out.with_name(out.stem + "_inputs.jsonl.gz"), [by_key[p["key"]] for p in picks])   # the rows of the pilot, for `guidance judge`
        for p in picks:
            print(f"{p['condition']:20} {p['qid']:6} {p['reason']}")
        return 0
    print("give a command: build, pilot")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
