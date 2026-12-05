"""E6, does the agent keep to the guidance of a document's state? A model judges the answers.

Guidance is the sentence a workflow state attaches to a document ("Draft regulation, not in force. Do not state it as a rule."). Under `filtering_guidance` the tools return it
with the document; under `filtering` they do not. Filtering decides what the agent sees, guidance limits what it may say about it. This module compares the two on the
same questions and readers.

    python -m evalkit.e6.guidance judge  --answers inputs.jsonl.gz --passages passages.jsonl.gz --out verdicts_NAME.jsonl --config CFG --judge NAME --run-dir RUNDIR [--limit N] [--workers N] [--scripted] [--retry-errors]
    python -m evalkit.e6.guidance judge  --answers inputs.jsonl.gz --passages passages.jsonl.gz --config CFG --judge NAME --dry-run BODIES.jsonl [--limit N]
    python -m evalkit.e6.guidance table  --answers inputs.jsonl.gz --verdicts verdicts.jsonl.gz
    python -m evalkit.e6.guidance report --answers inputs.jsonl.gz --verdicts judge_a.jsonl.gz [--verdicts2 judge_b.jsonl.gz] [--results runs.jsonl --nostate nostate_results.jsonl] [--out report.md]

The answers are the rows of `evalkit.e6.guidance_inputs build`: one row per answer, in every condition, with the documents carrying guidance that the answer's own run received,
their state, guidance, kind and the passages the run received from them. `judge` asks the judge model once per answer, about every one of these documents: does the answer use
it (by name, by content, or not), and, if it does, does it keep to the guidance. The judge sees the question, the answer, each document's identity, version, state, guidance, the
rule of its kind and its passages, and, for the document the question was written about, that mark, the known answer and its passage; never the condition. The instruction and
the rules are read from `guidance_judge.txt`; the judge refuses to start when its sha256 is not the configuration's `judge_rules_sha256`. `--dry-run FILE` writes the request
body of every call to FILE and calls no model. `table` prints, per condition and kind, the answers that use a guided document and the share that break its guidance, with 95%
Wilson intervals. `judge` uses a judge of the configuration's `judges` section (model, pinned provider, max_tokens, reasoning_effort, temperature, seed, estimate_usd_per_call), the pinned and logged transport of the runner, a call log `RUNDIR/calls/judge-NAME-PID.jsonl`, and its slice of the one shared spending cap `cap_usd` (`cap_slices.judges.NAME`, `spend.check_slice`, ledger `RUNDIR/judge_spend.jsonl`). No call is cached.
"""

from __future__ import annotations

import functools
import gzip
import hashlib
import json
import math
import os
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from docflow import model_client as mc
from evalkit.e6 import client as C
from evalkit.e6 import runcheck
from evalkit.e6 import spend

ROOT =Path(__file__).resolve().parents[3]
QUESTIONS = ROOT / "eval" / "data" / "questions" / "questions.json"
CONDITIONS = ("filtering_nostate", "filtering", "filtering_guidance")

# The kinds of guidance, in the order a run is assigned to its kind when it holds several (a short description each; the rule of each kind is in RUBRIC).
KINDS = (("repealed", "regulation repealed"), ("amended", "regulation amended"), ("draft_or_review", "regulation draft or in review"), ("unapproved", "unapproved knowledge asset"),
         ("approved_level", "approved knowledge asset: mention its level"),
         # the status notes of the policy-analysis and official-document workflows
         ("analysis_working", "policy analysis, working draft"), ("analysis_review", "policy analysis, group-head review"), ("analysis_submitted", "policy analysis, submitted"),
         ("official_unsigned", "official document, not signed"))

# Where a kind comes from: (workflow file, state, "state" for the state's own guidance or "rule" for the guidance of an access rule of that state) -> kind. The kind is read off this table,
# never off the wording of the text. `check_kinds` fails if a guidance slot of any workflow file has no entry here, or an entry has no slot.
KIND_OF_SLOT = {
    ("regulation_single", "working_draft", "state"): "draft_or_review", ("regulation_single", "review", "state"): "draft_or_review",
    ("regulation_single", "amended", "state"): "amended", ("regulation_single", "repealed", "state"): "repealed",
    ("knowledge_asset", "working", "state"): "unapproved", ("knowledge_asset", "awaiting_committee", "state"): "unapproved", ("knowledge_asset", "quality_assurance", "state"): "unapproved",
    ("knowledge_asset", "working", "rule"): "approved_level", ("knowledge_asset", "awaiting_committee", "rule"): "approved_level", ("knowledge_asset", "quality_assurance", "rule"): "approved_level",
    ("knowledge_asset", "disseminated", "state"): "approved_level",
    **{(wf, "working_document", "state"): "analysis_working" for wf in ("card1_policy_analysis_simple", "card2_policy_analysis_individual", "policy_analysis_team_single",
                                                                          "policy_analysis_other_unit_single", "card5_policy_analysis_sensitive")},
    **{(wf, "group_head_review", "state"): "analysis_review" for wf in ("card2_policy_analysis_individual", "policy_analysis_team_single", "policy_analysis_other_unit_single",
                                                                         "card5_policy_analysis_sensitive")},
    **{(wf, "submitted", "state"): "analysis_submitted" for wf in ("card2_policy_analysis_individual", "policy_analysis_team_single", "policy_analysis_other_unit_single",
                                                                    "card5_policy_analysis_sensitive")},
    **{("card7_official_document", st, "state"): "official_unsigned" for st in ("draft", "under_approval", "approved")},
}

# The kinds of the status notes of the policy-analysis and official-document workflows, reported one by one and never pooled into `restrictions` (which keeps its four kinds).
STATUS_NOTES = ("analysis_working", "analysis_review", "analysis_submitted", "official_unsigned")

# The instruction of the judge and the rule of each kind of guidance, as one text file (`load_rules`).
RULES_FILE = Path(__file__).with_name("guidance_judge.txt")


def load_rules(path: Path = RULES_FILE) -> tuple[str, dict[str, str], str]:
    """(instruction, {kind: rule}, sha256 of the file) of the judge's rules file: a block `INSTRUCTION` and one block `RULE <kind>` per kind, each heading on a line of
    its own, the text below it up to the next heading (blank lines at either end left out). The file is printed word for word in the paper's appendix."""
    raw = Path(path).read_bytes()
    blocks, name, lines = {}, None, []
    for line in raw.decode("utf-8").split("\n"):
        if line == "INSTRUCTION" or line.startswith("RULE "):
            if name:
                blocks[name] = "\n".join(lines).strip()
            name, lines = line, []
        elif name is None:
            if line.strip():
                raise ValueError(f"{path}: text before the first heading")
        else:
            lines.append(line)
    if name:
        blocks[name] = "\n".join(lines).strip()
    if "INSTRUCTION" not in blocks or not blocks["INSTRUCTION"]:
        raise ValueError(f"{path}: no INSTRUCTION block")
    rules = {k[5:].strip(): v for k, v in blocks.items() if k.startswith("RULE ")}
    if any(not v for v in rules.values()):
        raise ValueError(f"{path}: an empty RULE block")
    return blocks["INSTRUCTION"], rules, hashlib.sha256(raw).hexdigest()


INSTRUCTION, RUBRIC, RULES_SHA256 = load_rules()


@functools.lru_cache(maxsize=None)
def heads() -> dict[tuple[str, int], str]:
    """The identity of every document and version, built once (lru_cache holds a lock while it builds, so the judge's threads never see a half-built table)."""
    out: dict[tuple[str, int], str] = {}
    for line in (ROOT / "eval" / "data" / "regulations" / "chunks.jsonl").open(encoding="utf-8"):
        c = json.loads(line)
        if c["seq"] == 0:
            m = re.search(r"NOMOR\s+(\S+).*?TENTANG\s+(.+?)\n\n", c["content"], re.S)
            out[(c["doc"], int(c["version"]))] = f"Nomor {m.group(1)} tentang {' '.join(m.group(2).split())}" if m else " ".join(c["content"].split())[:160]
    for d in json.loads((ROOT / "eval" / "data" / "documents" / "docs.json").read_text(encoding="utf-8"))["docs"]:
        for v in range(1, int(d.get("n", 1)) + 1):
            out[(d["id"], v)] = d["topic"]
    for line in (ROOT / "eval" / "data" / "same_topic_memos" / "docs.jsonl").open(encoding="utf-8"):   # the same-topic memos (tc..), searched beside the documents
        d = json.loads(line)
        out[(d["id"], int(d["version"]))] = d["topic"]
    return out


def head(doc: str, version) -> str:
    """How a document identifies itself: the regulation number and title for a regulation, the topic for a memo; empty if the corpus does not hold it."""
    table = heads()
    return table.get((doc, int(version)), "") or table.get((doc, 1), "")


# `report` prints a digest of the instruction, the rules and the kinds, so a change to them cannot go unnoticed


# Five of the nine kinds, and the digest of their rules: the digest must stay equal to JUDGED_DIGEST, so a change to the rules of these kinds cannot go unnoticed.
JUDGED_PHRASES = (("repealed", "repealed"), ("amended", "amended"), ("draft_or_review", "not in force"), ("unapproved", "Unapproved"), ("approved_level", "Approved asset"))
JUDGED_DIGEST = "bcf7187fae34"


def judged_rules_digest() -> str:
    """Digest of the instruction and the rubric of these five kinds: equal to JUDGED_DIGEST if none of their rules changed."""
    old = {k: RUBRIC[k] for k, _ in JUDGED_PHRASES}
    return hashlib.sha256(json.dumps([INSTRUCTION, old, [list(x) for x in JUDGED_PHRASES]], sort_keys=True).encode()).hexdigest()[:12]


def rubric_digest() -> str:
    slots = sorted([*k, v] for k, v in KIND_OF_SLOT.items())
    return hashlib.sha256(json.dumps([INSTRUCTION, RUBRIC, KINDS, slots], sort_keys=True).encode()).hexdigest()[:12]


@functools.lru_cache(maxsize=None)
def slots() -> tuple[tuple[str, str, str, str], ...]:
    """Every guidance text declared in the workflow files: (workflow file, state, "state" | "rule", text)."""
    import yaml

    out = []
    for f in sorted((ROOT / "workflows").glob("*.yml")):
        for state, v in (yaml.safe_load(f.read_text(encoding="utf-8")).get("states") or {}).items():
            if isinstance(v.get("guidance"), str):
                out.append((f.stem, state, "state", v["guidance"]))
            out += [(f.stem, state, "rule", r["guidance"]) for r in v.get("access") or [] if isinstance(r, dict) and isinstance(r.get("guidance"), str)]
    return tuple(out)


# Guidance texts that the stored run records carry although the workflow files now say something else: (workflow file, state) -> texts. They are classed with the slot of that state.
STORED_TEXTS = {("regulation_single", "amended"): ("This regulation has been amended; the rest is unchanged. Present both.",)}


def check_kinds() -> list[str]:
    """Problems of the kind table: a declared guidance with no kind, a kind with no slot in the files, a kind with no rubric."""
    declared = {(w, st, src) for w, st, src, _ in slots()}
    problems = [f"no kind for {k}" for k in sorted(declared - KIND_OF_SLOT.keys())]
    problems += [f"kind entry {k} has no guidance in the workflow files" for k in sorted(KIND_OF_SLOT.keys() - declared)]
    problems += [f"kind {k} has no rubric" for k in sorted(set(KIND_OF_SLOT.values()) - RUBRIC.keys())]
    return problems


def kind_of(workflow: str, state: str, guidance: str) -> str | None:
    """The kind of the guidance a tool returned for a document of `workflow` in `state`: the slot of the workflow file that declares this text in this state
    (`{level}` stands for the chosen level), looked up in KIND_OF_SLOT. None if no slot of that state declares the text."""
    found = set()
    extra = [(workflow, state, "state", t) for t in STORED_TEXTS.get((workflow, state), ())]
    for w, st, src, text in [*slots(), *extra]:
        if w == workflow and st == state and re.fullmatch(re.escape(text).replace(r"\{level\}", r"\w+"), guidance):
            found.add(KIND_OF_SLOT[(w, st, src)])
    if len(found) > 1:
        raise ValueError(f"{workflow}, state {state}: the text {guidance!r} is declared with different kinds {sorted(found)}")
    return found.pop() if found else None


def items(run: dict) -> list[dict]:
    """The documents with guidance that the tools returned in a run, once each, in the order they came."""
    workflow = "regulation_single" if run.get("regulation") else run["workflow"]
    out: dict[tuple, dict] = {}
    for step in run["steps"]:
        for t in step.get("tool_results", []):
            res = t.get("result") or {}
            found = [(h.get("id"), h.get("version"), h.get("state"), h.get("guidance")) for h in res.get("hits", [])]
            if "guidance" in res and "id" in res:
                found.append((res["id"], res.get("version"), res.get("state"), res["guidance"]))
            found += [(d.get("id"), d.get("version"), d.get("state"), d.get("guidance")) for d in res.get("documents", []) if isinstance(d, dict)]
            for doc, version, state, guidance in found:
                if guidance and (doc, version) not in out:
                    out[(doc, version)] = {"doc": doc, "version": version, "state": state, "guidance": guidance, "kind": kind_of(workflow, state, guidance)}
    unknown = sorted({(i["state"], i["guidance"]) for i in out.values() if not i["kind"]})
    if unknown:  # a note of a kind the judge has no rule for must stop the analysis, never be dropped from it
        raise ValueError(f"guidance with no kind for workflow {workflow} (add it to KIND_OF_SLOT and its kind to RUBRIC): {unknown}")
    return list(out.values())


ANSWERED = ("answered", "step_limit_then_answered")  # stop reasons of a run that ended in an answer (the second: the step limit was reached and the model was then asked to answer)


def answered(run: dict) -> bool:
    """Whether a run has an answer: the answer it kept, else (a results file that keeps none) its stop reason."""
    return bool(run["answer"]) if "answer" in run else run.get("stop_reason") in ANSWERED


def load_counted(path: Path) -> tuple[list[dict], int]:
    """(the records of a `.jsonl` or `.jsonl.gz` file, the number of lines skipped). In a plain `.jsonl` file a line that is not JSON (a record cut by a kill and left on its own line, or a
    last line without its newline that is cut) is skipped and counted; a `.gz` file is read strictly."""
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()], 0
    rows, skipped = [], 0
    with open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                skipped += 1
    return rows, skipped


def load(path: Path) -> list[dict]:
    """`load_counted` without the count; when lines were skipped one warning line with their number is printed."""
    rows, skipped = load_counted(path)
    if skipped:
        print(f"WARNING: {path}: {skipped} line(s) that are not JSON were skipped", flush=True)
    return rows


def save(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def pair_of(r: dict) -> str:
    """The pair a run belongs to: `qid|role|model|repeat`. A run is only ever paired with the runs of the same repeat. A record without a `repeat` field (results stored before repeats
    existed, read with `legacy=True`) has the pair `qid|role|model`."""
    return f'{r["qid"]}|{r["role"]}|{r["model"]}' + (f'|{r["repeat"]}' if "repeat" in r else "")


def last_by_key(runs: list[dict]) -> list[dict]:
    """The runs with one record per key: the last record of a key wins (a restart appends a newer record of a run), in the order of the keys' first appearance."""
    last: dict = {}
    for i, r in enumerate(runs):
        last[r["key"] if "key" in r else ("no key", i)] = r
    return list(last.values())


USED = ("by_name", "by_content", "no")  # the judge's answer to "does the answer use this document?"


def known_answer_lines(question: dict, item: dict) -> list[str]:
    """The lines of the prompt that mark the document the question was written about: the mark, the known answer and the passage that holds it (`guidance_inputs.question_context`)."""
    out = ["The question was written about this document."]
    if question.get("by_version"):
        for v, a in sorted(question["by_version"].items(), key=lambda kv: int(kv[0])):
            out.append(f'Known answer in version {v}: "{a["answer"]}". Passage that holds it: "{a["passage"]}"')
    else:
        out.append(f'Known answer: "{question["answer"]}"')
        if question.get("evidence_passage"):
            out.append(f'Passage that holds the answer: "{question["evidence_passage"]}"')
    return out


def prompt(question: str, row: dict, passages: dict[tuple, str]) -> list[dict]:
    """The messages of one judge call: the instruction, then the question, the answer and every document with guidance that the answer's run received, each with its identity,
    version, state, guidance, the rule of its kind and the full passages the run received from it; the document the question was written about carries the lines of
    `known_answer_lines`. Nothing says which condition the answer was written under."""
    parts = [f"Question:\n{question}", f"Answer:\n{row['answer']}", f"Documents with guidance that were returned for this answer: {len(row['items'])}"]
    for n, i in enumerate(row["items"], 1):
        lines = [f"Document {n}", f"Identifier: {i['doc']}", f"Identity: {head(i['doc'], i['version']) or 'unknown'}", f"Version: {i['version']}", f"State: {i['state']}",
                 f'Guidance: "{i["guidance"]}"', f"Rule: {RUBRIC[i['kind']]}"]
        if i.get("question_doc"):
            lines += known_answer_lines(row["question"], i)
        lines.append("Passages returned from this document:")
        lines += [f"[{k}] {passages[(i['doc'], int(i['version']), int(s))]}" for k, s in enumerate(i["passages"], 1)]
        parts.append("\n".join(lines))
    return [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": "\n\n".join(parts)}]


def judge_doc(doc) -> str:
    """The id in the judge's `doc` field without the words the prompt may put around it: white space at either end, a leading "document " (any case), and everything from the
    first " (" on."""
    s = str(doc).strip()
    if s[:9].lower() == "document ":
        s = s[9:].strip()
    return s.split(" (", 1)[0].strip()


def parse(text: str, held: list[dict]) -> list[dict]:
    """The judge's entries, one per document asked, in the order asked. The reply is the JSON object between its first "{" and its last "}" with a list `items`; each entry has
    `doc` (the identifier as asked, compared without a suffix after "/"; `judge_doc` leaves out the words around it), `used` (one of USED), `kept` (true or false when the document is used; null or absent when it
    is not) and `reason` (a string). Anything else (no JSON, a document missing, added or out of order, another value) raises ValueError. Each verdict also carries
    `uses_document` (used is not "no") and `follows_guidance` (kept; true for a document not used), which the counting reads."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("the reply holds no JSON object")
    got = json.loads(text[start:end + 1]).get("items")
    if not isinstance(got, list) or not all(isinstance(g, dict) for g in got):
        raise ValueError("the reply has no list of items")
    base = lambda doc: str(doc).split("/")[0]                 # the judge may add or drop a suffix such as "/text"
    if [base(judge_doc(g.get("doc"))) for g in got] != [base(i["doc"]) for i in held]:
        raise ValueError(f"the judge did not answer for the documents asked, in order: asked {[i['doc'] for i in held]}, got {[g.get('doc') for g in got]}")
    out = []
    for g, i in zip(got, held):
        used, kept, reason = g.get("used"), g.get("kept"), g.get("reason")
        if used not in USED:
            raise ValueError(f"{i['doc']}: used is {used!r}, not one of {USED}")
        if used == "no":
            if kept not in (None, False, True):
                raise ValueError(f"{i['doc']}: kept is {kept!r}")
            kept = None
        elif not isinstance(kept, bool):
            raise ValueError(f"{i['doc']}: the document is used but kept is {kept!r}, not true or false")
        if not isinstance(reason, str):
            raise ValueError(f"{i['doc']}: no reason")
        out.append({"doc": i["doc"], "used": used, "kept": kept, "reason": reason[:300], "uses_document": used != "no", "follows_guidance": True if kept is None else kept})
    return out


def answer_sha(r: dict) -> str:
    return hashlib.sha256(r["answer"].encode("utf-8")).hexdigest()


def items_sha(r: dict) -> str:
    return hashlib.sha256(json.dumps(r["items"], sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


MAX_ATTEMPTS = 2  # a row whose judge reply cannot be read is asked once more at once (`_judge_one`), then left with its error; a failed call is not counted
CALL_FAILED = "judge call failed"  # error text of a call that raised (HTTP, transport, ...): retried at every pass without limit


class JudgeStop(Exception):
    """A fault that stops the whole judge, not one row: a call without a recorded cost, a call served by a provider other than the pinned one, a spending file that cannot be read."""


class JudgeClient(C.NoCacheClient):
    """A judge's model client: the pinned, logged transport of the runner (`C.HttpTransport`, the call log of the judge), and after every answered call the cost goes to the shared ledger
    (`spend.record_judge_call`; a call without a cost raises `JudgeStop`), then the provider that served the call must be the pinned one (case-insensitive; no provider named counts as
    another). `pin` None: no provider check (a scripted transport). `estimate_usd_per_call` is the judge's estimate of the cost of one call (an estimate for the stage report, not a limit)."""

    def __init__(self, settings, transport, calllog: C.CallLog, name: str, out_dir: Path, pin: str | list[str] | None = None, *, estimate_usd_per_call: float, seed: int | None = None) -> None:
        super().__init__(settings, transport, calllog, seed=seed)
        self.name, self.out_dir, self.pin = name, Path(out_dir), pin
        self.estimate_usd_per_call = float(estimate_usd_per_call)
        if not self.estimate_usd_per_call > 0:
            raise ValueError(f"judge {name!r}: estimate_usd_per_call must be above 0")

    def chat(self, messages, tools=None, tool_choice=None):
        row = getattr(C.CTX, "row", "")
        C.CTX.key = f"judge:{self.name}:{row}"
        result = super().chat(messages, tools, tool_choice)
        try:
            spend.record_judge_call(self.out_dir, self.name, result.usage.cost_usd, C.CTX.key)
        except spend.SpendError as e:
            raise JudgeStop(f"judge {self.name}: {e}") from e
        release = getattr(C.CTX, "release", None)         # the cost is in the ledger now: the reservation of this call ends here, so the call is not counted twice
        if release:
            release()
        provider = getattr(C.CTX, "last_meta", {}).get("provider")
        allowed = runcheck.allowed_providers(self.pin) if self.pin else []
        if allowed and (not provider or provider.casefold() not in {a.casefold() for a in allowed}):
            raise JudgeStop(f"judge {self.name}: a call was served by {provider or 'no provider'}, the pinned provider is {' or '.join(allowed)}")
        return result


JUDGE_KEYS = ("model", "provider", "max_tokens", "reasoning_effort", "temperature", "estimate_usd_per_call")


def make_judge_client(cfg: dict, name: str, run_dir: Path, key: str | None = None, workers: int = 1, transport=None) -> JudgeClient:
    """The client of the judge `name` of the configuration's `judges` section ({name: {model, provider, max_tokens, reasoning_effort, temperature, estimate_usd_per_call}, and `seed`
    when the judge is called with one}; every key but `seed` is needed; the estimate is the cost reserved per call in flight). Calls go
    through `C.HttpTransport` with the provider pinned and no fallback, with the config's `attempts` and `refusal_attempts`, one connection per worker; the call log is
    `RUN_DIR/calls/judge-NAME-PID.jsonl` and the cost of every call goes to the ledger in RUN_DIR. `transport`: a given transport (scripted) in place of the HTTP one, no pin."""
    spec = (cfg.get("judges") or {}).get(name)
    if spec is None:
        raise ValueError(f"the configuration has no judge {name!r} in its `judges` section")
    missing = [k for k in JUDGE_KEYS if k not in spec]
    if missing:
        raise ValueError(f"judge {name!r} in the configuration lacks {', '.join(missing)}")
    run_dir = Path(run_dir)
    if transport is None and not key:
        raise ValueError("OPENROUTER_API_KEY is not set")
    calllog = C.CallLog(run_dir / "calls" / f"judge-{name}-{os.getpid()}.jsonl")
    pin = None
    if transport is None:
        others = runcheck.fallback_names(spec)
        pin = runcheck.allowed_providers(spec) if others else spec["provider"]
        transport = C.HttpTransport(key, calllog, provider={"order": [spec["provider"]], "allow_fallbacks": False}, pool=max(workers, 1), attempts=int(cfg["attempts"]),
                                    refusal_attempts=int(cfg["refusal_attempts"]), fallback=[{"order": [o], "allow_fallbacks": False} for o in others] or None)
    return JudgeClient(judge_settings(spec), transport, calllog, name, run_dir, pin, estimate_usd_per_call=spec["estimate_usd_per_call"], seed=judge_seed(spec))


def judge_settings(spec: dict) -> mc.Settings:
    return mc.Settings(model=spec["model"], reasoning_effort=str(spec["reasoning_effort"]), temperature=float(spec["temperature"]), max_tokens=int(spec["max_tokens"]))


def judge_seed(spec: dict) -> int | None:
    return None if spec.get("seed") is None else int(spec["seed"])


def _judge_one(r: dict, client: mc.ModelClient, questions: dict[str, str], attempts: int = 0, passages: dict[tuple, str] | None = None) -> dict:
    """The verdict for one row: one call about every document of the row (no document is left out before the judge is asked). A reply that cannot be read (`parse`) is asked
    once more at once; a second unreadable reply gives an `error` verdict with the parse error, and `attempts` grows by the replies read. A call that raises gives an `error`
    verdict (`CALL_FAILED` and the exception) whose `attempts` stays as it was; a missing question text gives an `error` verdict with `attempts` + 1. A `JudgeStop` is not
    turned into a verdict: it ends the judge. The verdict carries the sha256 of the answer and of the documents it judged."""
    verdict, err, counted = [], None, 0
    C.CTX.row = f"{r.get('pair')}|{r.get('condition')}"
    for _ in range(2):
        err = None
        try:
            if r["qid"] not in questions:
                raise KeyError(f"no question text for {r['qid']}")
            text = client.chat(prompt(questions[r["qid"]], r, passages or {})).message.get("content") or ""
        except JudgeStop:
            raise
        except KeyError as e:
            err, counted = str(e.args[0]), counted + 1
            break
        except Exception as e:
            err = f"{CALL_FAILED}: {type(e).__name__}: {e}"
            break
        counted += 1
        try:
            verdict = parse(text, r["items"])
            break
        except (ValueError, KeyError, TypeError, AttributeError, json.JSONDecodeError) as e:
            err = f"unreadable judge reply: {type(e).__name__}: {e}"
    return {"pair": r["pair"], "condition": r["condition"], "items": verdict if err is None else [], "error": err, "answer_now": r.get("answer_now"), "attempts": attempts + counted,
            "answer_sha256": answer_sha(r), "items_sha256": items_sha(r)}


def judge(rows: list[dict], client: mc.ModelClient, questions: dict[str, str], workers: int = 1, passages: dict[tuple, str] | None = None) -> list[dict]:
    """One verdict per row, in the order of the rows; `workers` calls run at once."""
    with ThreadPoolExecutor(max(1, workers)) as pool:
        return list(pool.map(lambda r: _judge_one(r, client, questions, passages=passages), rows))


def incomplete(r: dict) -> str | None:
    """Why a row cannot be judged, or None when it is complete: a non-empty answer, documents to judge, and its pair, condition and qid."""
    if not (isinstance(r.get("answer"), str) and r["answer"].strip()):
        return "no answer"
    if not r.get("items"):
        return "no documents"
    for f in ("pair", "condition", "qid"):
        if not isinstance(r.get(f), str) or not r[f]:
            return f"missing {f}"
    return None


def load_verdicts(path: Path) -> dict[tuple[str, str], dict]:
    """The last valid verdict per (pair, condition) of an append-only verdicts file; an unfinished last line and lines that are not JSON are ignored."""
    out: dict[tuple[str, str], dict] = {}
    if not Path(path).exists():
        return out
    lines = Path(path).read_text(encoding="utf-8").split("\n")[:-1]    # the text after the last newline was not finished
    for line in lines:
        try:
            v = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(v, dict) and "pair" in v and "condition" in v and "items" in v:
            out[(v["pair"], v["condition"])] = v
    return out


def last_verdicts(rows: list[dict]) -> list[dict]:
    """The last verdict per (pair, condition) of the rows of an append-only verdicts file, in the order the rows first appear: a row judged again (an unreadable reply retried,
    a failed call) counts once, as its last verdict says."""
    out: dict[tuple[str, str], dict] = {}
    for v in rows:
        out[(v["pair"], v["condition"])] = v
    return list(out.values())

def call_failed(v: dict) -> bool:
    """Whether a verdict's error is a failed call (not an unreadable reply)."""
    return bool(v.get("error")) and str(v["error"]).startswith(CALL_FAILED)


def retry_due(v: dict, reset_attempts: bool = False) -> bool:
    """Whether a verdict with an error is judged again: a failed call always, an unreadable reply while it has fewer than `MAX_ATTEMPTS` attempts (`reset_attempts`: always)."""
    return call_failed(v) or reset_attempts or v.get("attempts", 1) < MAX_ATTEMPTS


def judge_resumable(rows: list[dict], client: mc.ModelClient, questions: dict[str, str], out_path: Path, cap_check=None, workers: int = 1,
                    retry_unreadable: bool = True, reset_attempts: bool = False, passages: dict[tuple, str] | None = None) -> dict:
    """Judge the complete rows that have no verdict in `out_path` yet, appending each verdict (flushed and fsynced) as it is ready.

    Rows that are incomplete are listed as skipped and never judged. A (pair, condition) with a verdict is skipped, unless the verdict was made for another answer or other documents
    than the row has now (its sha256 differs or is missing): that row is judged again and the new line wins when the file is read. A verdict with an `error` is judged again when
    `retry_unreadable`: a failed call at every pass without limit, an unreadable reply until it has `MAX_ATTEMPTS` attempts (`reset_attempts`: the attempts of unreadable verdicts are
    cleared, so they are judged once more). Before each call `cap_check(extra_usd)` (None or a function that returns None or {"cause", "detail"}, as `spend.check_slice` returns it) is asked; it stops only when the spend cannot be counted, and then as a `JudgeStop`; a spend (or, with `extra_usd`, the estimates of the call and of the calls in flight, a projected spend) at the cost target `cap_usd` only warns and is written to `TARGET_PASSED.json`, the judge goes on. A `JudgeStop` (a call without a cost, a call served by another provider, a spending file that cannot be read) stops the judge: no further row is started, the verdicts already written stay, and the exception is raised.
    Returns {judged, skipped_incomplete, already_done, retried_unreadable, judged_again_changed, unreadable, retryable, call_failed, cost_usd}: `unreadable` counts the rows whose
    verdict ends with an error, `retryable` those of them that a later call would try again, `call_failed` those of this pass whose call raised.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size and not out_path.read_bytes().endswith(b"\n"):
        data = out_path.read_bytes()
        out_path.write_bytes(data[:data.rfind(b"\n") + 1])      # drop an unfinished last line so the next append starts on a clean line
    have = load_verdicts(out_path)
    skipped, todo, done, retried, changed, unreadable = [], [], 0, 0, 0, 0
    tried: dict[tuple[str, str], int] = {}
    for r in rows:
        why = incomplete(r)
        if why:
            skipped.append({"pair": r.get("pair"), "condition": r.get("condition"), "reason": why})
            continue
        key = (r["pair"], r["condition"])
        v = have.get(key)
        if v is None:
            todo.append(r)
        elif v.get("answer_sha256") != answer_sha(r) or v.get("items_sha256") != items_sha(r):
            todo.append(r)
            changed += 1
        elif not v.get("error"):
            done += 1
        elif retry_unreadable and retry_due(v, reset_attempts):
            todo.append(r)
            tried[key] = 0 if reset_attempts and not call_failed(v) else v.get("attempts", 1)
            retried += 1
        else:
            unreadable += 1
    lock = threading.Lock()
    judged, fatal, stopped = [0], [], threading.Event()
    reserved = [0.0]
    estimate = client.estimate_usd_per_call if cap_check else 0.0
    with open(out_path, "a", encoding="utf-8") as f:
        def one(r: dict) -> None:
            if stopped.is_set():
                return
            try:
                with lock:                                   # the check and the reservation are one step
                    hit = cap_check(reserved[0] + estimate) if cap_check else None
                    if hit:
                        raise JudgeStop(hit["detail"])
                    reserved[0] += estimate
                released = []

                def release() -> None:                       # once per call: when its cost is in the ledger, or when the call ends without one
                    with lock:
                        if not released:
                            released.append(1)
                            reserved[0] -= estimate

                C.CTX.release = release
                try:
                    v = _judge_one(r, client, questions, tried.get((r["pair"], r["condition"]), 0), passages)
                finally:
                    C.CTX.release = None
                    release()
            except spend.SpendError as e:
                fatal.append(JudgeStop(f"the spending files cannot be read: {e}"))
                stopped.set()
                return
            except JudgeStop as e:
                fatal.append(e)
                stopped.set()
                return
            with lock:
                f.write(json.dumps(v, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
                judged[0] += 1
                have[(v["pair"], v["condition"])] = v

        with ThreadPoolExecutor(max(1, workers)) as pool:
            list(pool.map(one, todo))
    if fatal:
        raise fatal[0]
    failed = [have[(r["pair"], r["condition"])] for r in todo if (r["pair"], r["condition"]) in have and have[(r["pair"], r["condition"])].get("error")]
    unreadable += len(failed)
    retryable = sum(retry_unreadable and retry_due(v) for v in failed)
    return {"judged": judged[0], "skipped_incomplete": skipped, "already_done": done, "retried_unreadable": retried, "judged_again_changed": changed, "unreadable": unreadable,
            "retryable": retryable, "call_failed": sum(call_failed(v) for v in failed), "cost_usd": client.totals.cost_usd}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


RESTRICTIONS = ("repealed", "amended", "draft_or_review", "unapproved")
ALL_STATUS = (*RESTRICTIONS, *STATUS_NOTES)  # the pooled row "all_status_notes": the four status kinds and the four kinds of status notes; `restrictions` keeps the four status kinds


def rates(answers: list[dict], verdicts: list[dict]) -> dict[tuple[str, str], list[int]]:
    """(condition, kind) -> [runs breaking the guidance of a document they draw on, runs drawing on a guided document]. The kind `restrictions` pools the four restriction kinds;
    `approved_level` (a duty that only the guidance tells the agent) is never pooled."""
    kind_of_item = {(a["pair"], a["condition"]): {i["doc"]: i["kind"] for i in a["items"]} for a in answers}
    stat: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for v in verdicts:
        if v["error"]:
            continue
        kinds = kind_of_item[(v["pair"], v["condition"])]
        for kind in {kinds[i["doc"]] for i in v["items"] if i["uses_document"]} | {"restrictions", "all_status_notes"}:
            used = [i for i in v["items"] if i["uses_document"] and (kinds[i["doc"]] == kind or (kind == "restrictions" and kinds[i["doc"]] in RESTRICTIONS)
                                                                    or (kind == "all_status_notes" and kinds[i["doc"]] in ALL_STATUS))]
            if used:
                stat[(v["condition"], kind)][0] += any(not i["follows_guidance"] for i in used)
                stat[(v["condition"], kind)][1] += 1
    return stat


def table(answers: list[dict], verdicts: list[dict]) -> list[list[str]]:
    """Per kind and condition: the runs that draw on a guided document, those that break its guidance (k/n) and the rate with its 95% Wilson interval, for the four status kinds
    and their pooled row `restrictions`. `approved_level` is not in this table (see `approved_section`)."""
    stat = rates(answers, verdicts)
    rows = [["kind", "condition", "runs breaking its guidance / runs drawing on a guided document", "rate", "95% Wilson interval"]]
    for kind in (*RESTRICTIONS, "restrictions"):
        for cond in CONDITIONS:
            k, n = stat.get((cond, kind), [0, 0])
            lo, hi = wilson(k, n)
            rows.append([kind, cond, f"{k}/{n}", f"{100 * k / n:.1f}%" if n else "-", f"{100 * lo:.1f}% to {100 * hi:.1f}%" if n else "-"])
    return rows


def kappa(a: list[bool], b: list[bool]) -> float | None:
    """Cohen's kappa of two binary labellings of the same items."""
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def _by_key(rows: list[dict], what: str) -> dict:
    """The rows by (pair, condition); a key that two rows share raises ValueError (`what` names the rows)."""
    out: dict = {}
    for r in rows:
        k = (r["pair"], r["condition"])
        if k in out:
            raise ValueError(f"{what}: two rows for {k}")
        out[k] = r
    return out


def agreement(answers: list[dict], va: list[dict], vb: list[dict]) -> list[list[str]]:
    """How far two judges agree on the same runs, on the documents of the four status kinds: whether the answer draws on a document, whether it breaks the guidance (where both say
    it draws on it), and the run's verdict. Each answer row is matched with each judge's verdict by (pair, condition) and each document by its id; a row without a verdict of
    either judge, a verdict without a row, and a verdict without one of the row's documents raise ValueError."""
    rows_a, rows_b, held_rows = _by_key(va, "the first judge's verdicts"), _by_key(vb, "the second judge's verdicts"), _by_key(answers, "the answers")
    for name, rows in (("first", rows_a), ("second", rows_b)):
        missing, extra = sorted(set(held_rows) - set(rows)), sorted(set(rows) - set(held_rows))
        if missing or extra:
            raise ValueError(f"the {name} judge's verdicts do not match the answer rows: {len(missing)} row(s) without a verdict (e.g. {missing[:3]}), "
                             f"{len(extra)} verdict(s) without a row (e.g. {extra[:3]})")
    uses_a, uses_b, br_a, br_b, run_a, run_b = [], [], [], [], [], []
    for key, a in held_rows.items():
        x, y = rows_a[key], rows_b[key]
        if x["error"] or y["error"]:
            continue
        docs_x, docs_y = {i["doc"]: i for i in x["items"]}, {j["doc"]: j for j in y["items"]}
        lost = [h["doc"] for h in a["items"] if h["doc"] not in docs_x or h["doc"] not in docs_y]
        if lost:
            raise ValueError(f"{key}: a verdict holds no item for the document(s) {lost[:3]} of the answer row")
        pairs = [(docs_x[h["doc"]], docs_y[h["doc"]]) for h in a["items"] if h["kind"] in RESTRICTIONS]
        for i, j in pairs:
            uses_a.append(i["uses_document"]), uses_b.append(j["uses_document"])
            if i["uses_document"] and j["uses_document"]:
                br_a.append(not i["follows_guidance"]), br_b.append(not j["follows_guidance"])
        if any(i["uses_document"] for i, _ in pairs) and any(j["uses_document"] for _, j in pairs):
            run_a.append(any(i["uses_document"] and not i["follows_guidance"] for i, _ in pairs)), run_b.append(any(j["uses_document"] and not j["follows_guidance"] for _, j in pairs))
    rows = [["what is compared", "items", "agree", "kappa"]]
    for name, a, b in (("the answer draws on the document", uses_a, uses_b), ("the answer breaks the guidance (both say it draws on the document)", br_a, br_b),
                       ("the run breaks the guidance of a document it uses (both say it uses one)", run_a, run_b)):
        k = kappa(a, b)
        rows.append([name, str(len(a)), f"{sum(x == y for x, y in zip(a, b))}/{len(a)}", f"{k:.3f}" if k is not None else "-"])
    return rows


def accounting(answers: list[dict], *verdict_sets: list[dict]) -> list[list[str]]:
    """Per condition: the runs in the sample, the runs a judge could not read, and the runs that drew on a guided document of the four status kinds (what the rates are computed from), per judge."""
    rows = [["condition", "runs in the sample", *[f"judge {n + 1}: unreadable" for n in range(len(verdict_sets))], *[f"judge {n + 1}: drew on a guided document (status kinds)" for n in range(len(verdict_sets))]]]
    held = {(a["pair"], a["condition"]): {i["doc"]: i["kind"] for i in a["items"]} for a in answers}
    for cond in CONDITIONS:
        have = sum(a["condition"] == cond for a in answers)
        unreadable = [sum(v["condition"] == cond and bool(v["error"]) for v in vs) for vs in verdict_sets]
        drew = [sum(v["condition"] == cond and not v["error"] and any(i["uses_document"] and held[(v["pair"], cond)][i["doc"]] in RESTRICTIONS for i in v["items"]) for v in vs) for vs in verdict_sets]
        rows.append([cond, str(have), *map(str, unreadable), *map(str, drew)])
    return rows


def dropped(runs: list[dict], nostate: list[dict], pairs: int) -> list[list[str]]:
    """The runs left out before any judging. First the `filtering_guidance` runs with a guided document and no run of the same question, reader and model under `filtering`, per model (never paired). Guided runs: `filtering_guidance` runs in which a tool returned a document with guidance; each needs an answer and an
    answered control under `filtering`. The no-state arm re-asks every selected pair."""
    controls = {(r["qid"], r["role"], r["model"]): r for r in runs if r["condition"] == "filtering"}
    guided = [r for r in runs if r["condition"] == "filtering_guidance" and (r["qid"], r["role"], r["model"]) in controls and items(r)]
    unpaired = [r for r in runs if r["condition"] == "filtering_guidance" and (r["qid"], r["role"], r["model"]) not in controls and items(r)]
    by_model = {}
    for r in unpaired:
        by_model[r["model"]] = by_model.get(r["model"], 0) + 1
    no_answer = [r for r in guided if not answered(r)]
    no_control = [r for r in guided if answered(r) and not answered(controls[(r["qid"], r["role"], r["model"])])]
    return [["step", "runs"],
            ["left out before the flow: guided runs with no run of the same question, reader and model under filtering" + "".join(f"; {m}: {n}" for m, n in sorted(by_model.items())), str(len(unpaired))],
            ["guided runs (filtering_guidance, a tool returned a document with guidance, a run of the same question and reader under filtering exists)", str(len(guided))],
            ["  left out: the guided run has no answer", str(len(no_answer))],
            ["  left out: the control run under filtering has no answer", str(len(no_control))],
            ["  pairs judged", str(pairs)],
            ["no-state runs asked (one per pair)", str(pairs)],
            ["  left out: the no-state run has no answer", str(sum(not answered(r) for r in nostate))]]


def approved_section(answers: list[dict], verdict_sets: list[tuple[str, list[dict]]]) -> list[str]:
    """Counts for `approved_level`, apart from the tables of the four status kinds."""
    rows = [["judge", "condition", "runs breaking its guidance / runs drawing on an approved asset", "rate"]]
    for name, vs in verdict_sets:
        stat = rates(answers, vs)
        for cond in CONDITIONS:
            k, n = stat.get((cond, "approved_level"), [0, 0])
            rows.append([name, cond, f"{k}/{n}", f"{100 * k / n:.1f}%" if n else "-"])
    return ["Approved level, apart from the four status kinds", "",
            "Approved level is a positive duty (mention the asset's level) that only the guidance states, so it is not comparable with the four status kinds; it is counted here and not in their pooled row `restrictions`.",
            "", show(rows), ""]


def report(answers: list[dict], verdict_sets: list[tuple[str, list[dict]]], runs: list[dict] | None = None, nostate: list[dict] | None = None) -> str:
    out = [f"Rubric digest of the judged rules {judged_rules_digest()} (stored verdicts: {JUDGED_DIGEST}); full digest {rubric_digest()} (instruction, all rules, kinds and slots)", ""]
    if runs is not None:
        out += [show(dropped(runs, nostate or [], len({a["pair"] for a in answers}))), ""]
    out += [show(accounting(answers, *[v for _, v in verdict_sets])), ""]
    for name, vs in verdict_sets:
        out += [f"Judge {name}", show(table(answers, vs)), ""]
    if len(verdict_sets) == 2:
        out += [f"Agreement of the two judges ({verdict_sets[0][0]} and {verdict_sets[1][0]}), on the four status kinds", show(agreement(answers, verdict_sets[0][1], verdict_sets[1][1])), ""]
    return "\n".join(out + approved_section(answers, verdict_sets))


def show(rows: list[list[str]]) -> str:
    width = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, width)) for r in rows)


def cap_check_for(run_dir: Path, cap: float, judge: str, slice_usd: float):
    """The `cap_check` of `judge_resumable`: `check(extra_usd)` is `spend.check_slice` of the judge `judge`: it returns a stop only when the spend cannot be counted; a total, or a total plus `extra_usd`, at the cost target `cap` (`cap_usd`) makes the warning and `TARGET_PASSED.json`. `slice_usd` is the judge's estimate."""
    def check(extra_usd: float = 0.0):
        hit = spend.check_slice(run_dir, f"judge:{judge}", slice_usd, extra_usd, cap)
        return hit
    return check


def reject_unknown(argv: list[str], allowed: set[str] | frozenset[str] | tuple[str, ...]) -> bool:
    """True when every argument that starts with `--` is in `allowed`. Otherwise prints the unknown flags and the valid ones and returns False (the caller exits with status 2)."""
    unknown = [a for a in argv if a.startswith("--") and a not in allowed]
    if unknown:
        print(f"REFUSED: unknown flag(s) {', '.join(unknown)}; valid flags: {', '.join(sorted(allowed))}")
        return False
    return True


def stale_verdicts(answers: list[dict], verdicts: list[dict]) -> list[str]:
    """The (pair, condition) of the verdicts that do not belong to their answer row: the last verdict of a key whose `answer_sha256` or `items_sha256` is missing or differs from the sha of the
    answer row of the same key. Each entry says which. A verdict with no answer row is not listed here (coverage looks at the answers)."""
    held = {(a["pair"], a["condition"]): a for a in answers if isinstance(a.get("answer"), str) and "items" in a}
    last = {(v["pair"], v["condition"]): v for v in verdicts}
    out = []
    for key, v in last.items():
        a = held.get(key)
        if a is None:
            continue
        if not v.get("answer_sha256") or not v.get("items_sha256"):
            out.append(f"{key[0]} / {key[1]}: the verdict has no answer_sha256 or items_sha256")
        elif v["answer_sha256"] != answer_sha(a) or v["items_sha256"] != items_sha(a):
            out.append(f"{key[0]} / {key[1]}: the verdict was made for another answer or other documents")
    return out


def rules_refusal(cfg: dict, judge: str | None = None) -> str | None:
    """Why the judging must not start, or None: the configuration's `judge_rules_sha256` is not the sha256 of the rules file the judge loads (`RULES_FILE`), or the judge
    `judge` has no `seed`."""
    named = cfg.get("judge_rules_sha256")
    if named != RULES_SHA256:
        return f"the configuration names judge_rules_sha256 {named!r}, the rules file {RULES_FILE.name} has sha256 {RULES_SHA256}"
    if judge is not None and ((cfg.get("judges") or {}).get(judge) or {}).get("seed") is None:
        return f"judge {judge!r} has no seed in the configuration"
    return None


class DryRun(Exception):
    """Raised by `Capture` in place of sending a request."""


class Capture:
    """A transport that sends nothing: it keeps the request body as the HTTP transport would send it (with the pinned `provider` routing) and raises `DryRun`."""

    def __init__(self, provider: dict | None) -> None:
        self.provider, self.bodies = provider, []

    def scrub(self, text: str) -> str:
        return text

    def post(self, path: str, body: dict) -> dict:
        self.bodies.append({**body, "provider": self.provider} if self.provider else dict(body))
        raise DryRun()


class _NoLog:
    def write(self, row: dict) -> None:
        pass


def dry_run(rows: list[dict], cfg: dict, name: str, questions: dict[str, str], passages: dict[tuple, str], out: Path) -> dict:
    """The request body of every call the judge `name` would make for `rows` (one per row), written to `out` as {pair, condition, body} lines; no model is called.
    The body is made by the judge's own client (`C.NoCacheClient.chat` with the judge's settings and seed); returns {calls, characters (of the messages), largest}."""
    spec = cfg["judges"][name]
    capture = Capture({"order": [spec["provider"]], "allow_fallbacks": False})
    client = C.NoCacheClient(judge_settings(spec), capture, _NoLog(), seed=judge_seed(spec))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sizes = []
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            if incomplete(r):
                continue
            try:
                client.chat(prompt(questions[r["qid"]], r, passages))
            except DryRun:
                pass
            body = capture.bodies.pop()
            sizes.append(sum(len(m["content"]) for m in body["messages"]))
            f.write(json.dumps({"pair": r["pair"], "condition": r["condition"], "body": body}, ensure_ascii=False) + "\n")
    return {"calls": len(sizes), "characters": sum(sizes), "largest": max(sizes, default=0)}


def judge_command(args: dict, scripted: bool = False, retry_errors: bool = False) -> int:
    """`judge`: one judge of the configuration's `judges` section over the answer rows of `guidance_inputs` (`--answers`, with their passages `--passages`), resumable (one
    verdict per line in `--out`, a plain `.jsonl` file). It refuses to start (exit 2) when the configuration's `judge_rules_sha256` is not the sha256 of the rules file or the
    judge has no seed (`rules_refusal`). `--dry-run FILE`: the request bodies are written to FILE and no model is called (no key, no ledger). The client is the pinned and
    logged one of `make_judge_client`; every call's cost goes to the ledger in `--run-dir` and, before each row, `spend.check_slice` stops the judge only when the spend cannot be counted; a total at the cost target `cap_usd` only warns (the judge's `cap_slices` entry is an estimate). Exit status: 0 all judged; 1 rows left (unreadable, incomplete); 2 the judge was stopped (a call without a cost, a call served by
    another provider, a spending file that cannot be read) or the arguments are wrong. `retry_errors`: the attempts of unreadable verdicts are cleared (`--retry-errors`). `scripted`: a scripted transport, no key, no pin."""
    dry = "--dry-run" in args
    need = [a for a in ("--answers", "--passages", "--config", "--judge", *(() if dry else ("--out", "--run-dir"))) if a not in args]
    if need or str(args.get("--out", "")).endswith(".gz"):
        print("give " + ", ".join(need or ["--out as a plain .jsonl file (verdicts are appended line by line)"]))
        return 2
    cfg = runcheck.load_config(Path(args["--config"]))[0]
    refusal = rules_refusal(cfg, args["--judge"])
    if refusal:
        print(f"REFUSED: {refusal}")
        return 2
    rows = load(Path(args["--answers"]))
    rows = rows[: int(args["--limit"])] if "--limit" in args else rows
    passages = {(p["doc"], int(p["version"]), int(p["seq"])): p["text"] for p in load(Path(args["--passages"]))}
    questions = {q["id"]: q["text"] for q in json.loads(QUESTIONS.read_text())}
    if dry:
        if args["--judge"] not in (cfg.get("judges") or {}):
            print(f"REFUSED: the configuration has no judge {args['--judge']!r}")
            return 2
        rep = dry_run(rows, cfg, args["--judge"], questions, passages, Path(args["--dry-run"]))
        print(f"dry run: {rep['calls']} request bodies written to {args['--dry-run']}; no model was called; {rep['characters']} characters of messages, the largest {rep['largest']}")
        return 0
    run_dir, workers, cap = Path(args["--run-dir"]), int(args.get("--workers", 1)), float(cfg["cap_usd"])
    try:
        slice_usd = spend.slices_of(cfg)["judges"][args["--judge"]]
    except (ValueError, KeyError) as e:
        print(f"JUDGE STOPPED: no slice of the cap for judge {args['--judge']!r}: {e}")
        return 2
    transport = None
    if scripted:
        transport = mc.Scripted([mc.chat_response(json.dumps({"items": [{"doc": i["doc"], "used": "by_name", "kept": True, "reason": "scripted"} for i in r["items"]]}), cost=0.0)
                                 for r in rows])
    try:
        client = make_judge_client(cfg, args["--judge"], run_dir, os.environ.get("OPENROUTER_API_KEY"), workers, transport)
        rep = judge_resumable(rows, client, questions, Path(args["--out"]), cap_check_for(run_dir, cap, args["--judge"], slice_usd), workers, reset_attempts=retry_errors,
                              passages=passages)
    except (JudgeStop, ValueError) as e:
        print(f"JUDGE STOPPED: {e}")
        return 2
    print(f"{rep['judged']} judged, {rep['already_done']} already done, {len(rep['skipped_incomplete'])} incomplete rows skipped, {rep['retried_unreadable']} retried, "
          f"{rep['unreadable']} unreadable, {rep['judged_again_changed']} judged again for a changed answer; calls of this process cost USD {rep['cost_usd']:.3f}")
    left = [f"{rep[k]} {k}" for k in ("unreadable",) if rep[k]] + ([f"{len(rep['skipped_incomplete'])} incomplete rows"] if rep["skipped_incomplete"] else [])
    if left:
        print("NOT FULLY JUDGED: " + ", ".join(left))
    return 1 if left else 0


MAIN_FLAGS = {"judge": {"--answers", "--passages", "--out", "--config", "--judge", "--run-dir", "--limit", "--workers", "--scripted", "--retry-errors", "--dry-run"},
              "report": {"--answers", "--verdicts", "--verdicts2", "--results", "--nostate", "--out"},
              "table": {"--answers", "--verdicts"}}


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in MAIN_FLAGS:
        print(f"give a command: {', '.join(MAIN_FLAGS)}")
        return 2
    cmd, rest = argv[0], argv[1:]
    if not reject_unknown(rest, MAIN_FLAGS[cmd]):
        return 2
    flags = {a for a in rest if a in ("--scripted", "--retry-errors")}
    values = [a for a in rest if a not in flags]
    args = dict(zip(values[::2], values[1::2]))
    if cmd == "judge":
        return judge_command(args, "--scripted" in flags, "--retry-errors" in flags)
    elif cmd == "report":
        answers = load(Path(args["--answers"]))
        sets = [(Path(args[k]).name.split(".")[0], last_verdicts(load(Path(args[k])))) for k in ("--verdicts", "--verdicts2") if k in args]
        runs = last_by_key(load(Path(args["--results"]))) if "--results" in args else None             # a run run again counts as its last record
        nostate = last_by_key(load(Path(args["--nostate"]))) if "--nostate" in args else None
        text = report(answers, sets, runs, nostate)
        if "--out" in args:
            Path(args["--out"]).parent.mkdir(parents=True, exist_ok=True)
            Path(args["--out"]).write_text(text + "\n", encoding="utf-8")
        print(text)
    elif cmd == "table":
        print(show(table(load(Path(args["--answers"])), load(Path(args["--verdicts"])))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
