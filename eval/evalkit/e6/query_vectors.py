"""The query vectors of the agent's search by meaning in an E6 or E7 run: made live, counted, kept, and served again to a replay.

A run that calls a model embeds each query of a semantic or hybrid search with the embedding model the corpus was embedded with
(`Settings().embedding_model`, text-embedding-3-small), through OpenRouter (`LiveEmbedder`). For every call:
  - a row is written to the call log `calls/embeddings-<source>-<pid>.jsonl` of the run folder, with its outcome, tokens and cost (the reply's `usage.cost`, else the
    tokens at the model's list price `Settings().embedding_usd_per_million`). `evalkit.e6.spend` counts these rows with the source's call logs, `runner` or `nostate`;
  - the vector is kept in `query_vectors/<source>-<pid>.jsonl` (the text's digest `model_client.embedding_digest`, the text, the float32 vector in base64);
  - the run's tokens and cost go to the thread's run context (`take_run_spend`): the record of the run carries `embedding_tokens` and `embedding_cost`, and its `cost`
    includes the latter.
A text already embedded in the same process is served from memory (no call, no cost). A run with the scripted model uses `StandIn` (no call): the stand-in query vector of
the request grid (`evalkit.run.query_vector`).

`pack` puts the kept vectors of a run folder into `query_vectors.f32` (split into parts of at most PART_BYTES, `query_vectors.f32.part-01`, ..., as the corpus vectors) and
`query_vectors_index.json` (the model, the dimensions, the keys "digest:vsha" in row order, the parts and their sha256). Each search by meaning records the checksum
of the vector it used (`vector_sha`, `query_vector` in the record of its call), and every distinct vector is kept, so a replay picks the vector the run used
even when a query was given two vectors in two processes. `Stored.get(text, vsha)` serves them to a replay of the run's tool calls
(`evalkit.reproduce`, e6-tools): a query it does not hold is an error, never another vector.

    python -m evalkit.e6.query_vectors pack --run RUN_FOLDER [--run RUN_FOLDER ...] --out DIR
"""

from __future__ import annotations

import array
import base64
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

from docflow import model_client as mc
from docflow.stores.search_index import DIMS

from . import client as C

PART_BYTES = 48_000_000  # as scripts/join_vectors.py: GitHub takes no file over 100 MB
INDEX = "query_vectors_index.json"
VECTORS = "query_vectors.f32"
KEEP_DIR = "query_vectors"
SOURCES = ("runner", "nostate")


def _settings() -> mc.Settings:
    return mc.Settings()


def _b64(vector) -> str:
    return base64.b64encode(array.array("f", vector).tobytes()).decode("ascii")


def _unb64(text: str) -> list[float]:
    a = array.array("f")
    a.frombytes(base64.b64decode(text))
    return list(a)


def _run_spend():
    spend = getattr(C.CTX, "embedding", None)
    if spend is None:
        spend = C.CTX.embedding = {"tokens": 0, "cost": 0.0, "calls": 0}
    return spend


def vector_sha(vector) -> str:
    """The checksum of a query vector as a run used it: the sha256 of its float32 bytes, first 16 hex digits."""
    return hashlib.sha256(array.array("f", vector).tobytes()).hexdigest()[:16]


def start_run_spend() -> None:
    """At the start of a run, on its thread: the run's embedding spend starts at nothing, and so does its list of the vectors used."""
    C.CTX.embedding = {"tokens": 0, "cost": 0.0, "calls": 0}
    C.CTX.query_vectors = []


def take_run_vectors() -> list[str]:
    """At the end of a run, on its thread: the checksum of the vector each search by meaning used, in the order of the searches (`vector_sha`)."""
    used = list(getattr(C.CTX, "query_vectors", None) or [])
    C.CTX.query_vectors = []
    return used


def attach(calls: list[dict], used: list[str]) -> bool:
    """Gives each search by meaning among `calls` (in order: dicts with `name` and `arguments`, and `result` when the record keeps it) the checksum of the vector it
    used, `query_vector`, from `used` (`take_run_vectors`, in the order of the searches). A search that was refused (an error result) embedded nothing. Returns
    whether every checksum found its search and every search its checksum."""
    it = iter(used)
    n = 0
    for c in calls:
        args = c.get("arguments") if isinstance(c.get("arguments"), dict) else {}
        if c.get("name") != "search" or args.get("kind") not in ("semantic", "hybrid") or "error" in (c.get("result") or {}):
            continue
        vsha = next(it, None)
        if vsha is None:
            return False
        c["query_vector"], n = vsha, n + 1
    return n == len(used)


def _used(vector) -> None:
    used = getattr(C.CTX, "query_vectors", None)
    if used is None:
        used = C.CTX.query_vectors = []
    used.append(vector_sha(vector))


def take_run_spend() -> dict:
    """At the end of a run, on its thread: the run's embedding calls, tokens and cost (USD), and the context is reset."""
    spend = _run_spend()
    start_run_spend()
    return spend


class LiveEmbedder:
    """text -> vector through the embeddings endpoint, with the call logged, kept and counted (see the module text). Thread-safe."""

    def __init__(self, out_dir, source: str, transport, settings: mc.Settings | None = None) -> None:
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, not {source!r}")
        self.settings = settings or _settings()
        self.model, self.price = self.settings.embedding_model, self.settings.embedding_usd_per_million
        self._transport, self.source = transport, source  # a transport, or a function that makes one at the first call (no key is read before a search by meaning)
        self.out = Path(out_dir)
        self._calllog = self._keep = None  # opened at the first call: a run that never searches by meaning leaves no file
        self._memory: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _logs(self):
        with self._lock:
            if self._calllog is None:
                self._calllog = C.CallLog(self.out / "calls" / f"embeddings-{self.source}-{os.getpid()}.jsonl")
                self._keep = C.CallLog(self.out / KEEP_DIR / f"{self.source}-{os.getpid()}.jsonl")  # one line per vector made: the same appender as a call log
            return self._calllog, self._keep

    def transport(self):
        with self._lock:
            if not hasattr(self._transport, "post"):
                self._transport = self._transport()
            return self._transport

    def __call__(self, text: str) -> list[float]:
        digest = mc.embedding_digest(self.model, text)
        with self._lock:
            known = self._memory.get(digest)
        if known is not None:
            _used(known)
            return list(known)
        calllog, keep = self._logs()
        row = {"t": round(time.time(), 2), "key": getattr(C.CTX, "key", None), "step": getattr(C.CTX, "step", None), "model": self.model, "kind": "embedding",
               "source": self.source}
        try:
            response = self.transport().post("/embeddings", {"model": self.model, "input": [text]})
            data = sorted(response.get("data") or [], key=lambda d: d["index"])
            if len(data) != 1 or len(data[0]["embedding"]) != DIMS:
                raise mc.ModelClientError(f"the embeddings reply holds {len(data)} vector(s), not one of {DIMS} numbers")
        except mc.ModelClientError as e:
            calllog.write({**row, "outcome": "failed", "error": str(e)[:300]})
            raise
        except Exception as e:  # a transport failure of another kind: the run ends as a model error, never with a vector
            calllog.write({**row, "outcome": "failed", "error": f"{type(e).__name__}"})
            raise mc.ModelClientError(f"the query could not be embedded ({type(e).__name__})") from None
        usage = response.get("usage") or {}
        tokens = int(usage.get("total_tokens") or usage.get("prompt_tokens") or 0)
        cost = usage.get("cost")
        cost = float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else tokens * self.price / 1e6
        vector = [float(x) for x in data[0]["embedding"]]
        calllog.write({**row, "outcome": "ok", "prompt_tokens": tokens, "cost": cost})
        keep.write({"digest": digest, "vsha": vector_sha(vector), "model": self.model, "text": text, "vector": _b64(vector)})
        spend = _run_spend()
        spend["tokens"], spend["cost"], spend["calls"] = spend["tokens"] + tokens, spend["cost"] + cost, spend["calls"] + 1
        with self._lock:
            self._memory[digest] = vector
        _used(vector)
        return list(vector)


class StandIn:
    """The scripted run's query embedder: every query has the request grid's stand-in vector. No call, no cost."""

    def __call__(self, text: str) -> list[float]:
        from ..run import query_vector

        v = query_vector(text)
        _used(v)
        return v


def settings_of(config: dict | None) -> mc.Settings:
    """The embedding settings of a run: the configuration's `query_embedder` (`model`, `usd_per_million`), else the defaults of `model_client.Settings`."""
    qe = (config or {}).get("query_embedder") or {}
    base = _settings()
    return mc.Settings(embedding_model=qe.get("model", base.embedding_model), embedding_usd_per_million=qe.get("usd_per_million", base.embedding_usd_per_million))


def config_error(config: dict | None) -> str | None:
    """The one-line refusal when a run configuration states the search tool or the query embedder otherwise than the code has them; None when it agrees.
    A configuration states `search_kinds` (the kinds the tool takes, in order), `search_kind_required` (true: a search names its kind) and `query_embedder`
    (`model`: the model the corpus was embedded with, `usd_per_million`: its list price); a key it leaves out is the code's own (`settings_of`). The example
    configurations state all three."""
    if config is None:
        return None
    from docflow.agent_harness import tool_controller as T

    config = {"search_kinds": list(T.SEARCH_KINDS), "search_kind_required": True, "query_embedder": {"model": _settings().embedding_model,
              "usd_per_million": _settings().embedding_usd_per_million}, **{k: v for k, v in config.items() if k in ("search_kinds", "search_kind_required", "query_embedder")}}
    if config.get("search_kinds") != list(T.SEARCH_KINDS):
        return f"refused: the configuration search_kinds {config.get('search_kinds')!r} is not the tool's {list(T.SEARCH_KINDS)!r}"
    if config.get("search_kind_required") is not True or T._ARGS["search"]["kind"] != (str, True):
        return "refused: the configuration must state search_kind_required true, as the search tool requires the kind"
    qe = config.get("query_embedder")
    corpus_model = _settings().embedding_model
    if not isinstance(qe, dict) or qe.get("model") != corpus_model:
        return f"refused: the configuration query_embedder.model must be {corpus_model}, the model the corpus was embedded with"
    price = qe.get("usd_per_million")
    if not isinstance(price, (int, float)) or isinstance(price, bool) or not price >= 0:
        return "refused: the configuration query_embedder.usd_per_million must be a number of at least 0"
    return None


def for_run(cfg: dict, out_dir, source: str):
    """The query embedder of a run with the runner's settings `cfg`: `StandIn` with the scripted model, else `LiveEmbedder` over OpenRouter (the key from the
    environment) with the configuration's `query_embedder`."""
    if cfg.get("scripted"):
        return StandIn()
    return LiveEmbedder(out_dir, source, lambda: C.HttpTransport(os.environ["OPENROUTER_API_KEY"], None, attempts=int(cfg.get("attempts") or 8)), settings_of(cfg.get("config")))


def kept(run_dirs) -> tuple[dict[str, tuple[str, list[float]]], dict]:
    """"digest:vsha" -> (model, vector) of every distinct vector kept in the run folders (the same query may have been given another vector in another
    process: each is kept, under its own checksum), and counts: lines read, distinct vectors, queries with more than one vector, cut lines."""
    out: dict[str, tuple[str, list[float]]] = {}
    counts = {"lines": 0, "unique": 0, "queries": 0, "queries_with_more_than_one_vector": 0, "cut_lines": 0}
    for d in run_dirs:
        for f in sorted((Path(d) / KEEP_DIR).glob("*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    counts["cut_lines"] += 1
                    continue
                counts["lines"] += 1
                vec = _unb64(row["vector"])
                out.setdefault(f"{row['digest']}:{row.get('vsha') or vector_sha(vec)}", (row["model"], vec))
    per_query: dict[str, int] = {}
    for key in out:
        per_query[key.split(":")[0]] = per_query.get(key.split(":")[0], 0) + 1
    counts["unique"], counts["queries"] = len(out), len(per_query)
    counts["queries_with_more_than_one_vector"] = sum(n > 1 for n in per_query.values())
    return out, counts


def pack(run_dirs, out_dir, part_bytes: int = PART_BYTES) -> dict:
    """Writes `query_vectors.f32` as parts and `query_vectors_index.json` (the keys "digest:vsha" in row order) into `out_dir`; returns the index. One model only."""
    vectors, counts = kept(run_dirs)
    models = sorted({m for m, _ in vectors.values()})
    if len(models) > 1:
        raise ValueError(f"the kept vectors come from more than one model: {models}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted(vectors)
    raw = array.array("f")
    for k in keys:
        raw.extend(vectors[k][1])
    data = raw.tobytes()
    parts = []
    for n, start in enumerate(range(0, len(data), part_bytes) or [0], 1):
        name = f"{VECTORS}.part-{n:02d}"
        chunk = data[start:start + part_bytes]
        (out / name).write_bytes(chunk)
        parts.append({"name": name, "bytes": len(chunk), "sha256": hashlib.sha256(chunk).hexdigest()})
    index = {"model": models[0] if models else _settings().embedding_model, "dims": DIMS, "keys": keys, "parts": parts,
             "sha256": hashlib.sha256(data).hexdigest(), "counts": counts}
    (out / INDEX).write_text(json.dumps(index), encoding="utf-8")
    return index


class Stored:
    """The vectors of a packed folder (`pack`). `get(text, vsha)` serves the vector the run used (its checksum `vsha`, recorded with the search call); without a
    checksum, the only vector of the query. A query or checksum it does not hold, or a query with more than one vector and no checksum, raises KeyError."""

    def __init__(self, folder) -> None:
        folder = Path(folder)
        self.index = json.loads((folder / INDEX).read_text(encoding="utf-8"))
        data = b"".join((folder / p["name"]).read_bytes() for p in self.index["parts"])
        if hashlib.sha256(data).hexdigest() != self.index["sha256"]:
            raise ValueError(f"{folder}: the query vector parts do not have the sha256 of the index")
        self.model, dims = self.index["model"], self.index["dims"]
        flat = array.array("f")
        flat.frombytes(data)
        self.rows = {k: i for i, k in enumerate(self.index["keys"])}
        self.by_query: dict[str, list[str]] = {}
        for k in self.index["keys"]:
            self.by_query.setdefault(k.split(":")[0], []).append(k)
        self._flat, self._dims = flat, dims

    def get(self, text: str, vsha: str | None = None) -> list[float]:
        digest = mc.embedding_digest(self.model, text)
        if vsha is not None:
            key = f"{digest}:{vsha}"
        else:
            keys = self.by_query.get(digest, [])
            if len(keys) != 1:
                raise KeyError(f"the query {text[:80]!r} has {len(keys)} stored vectors: name the one the run used")
            key = keys[0]
        row = self.rows.get(key)
        if row is None:
            raise KeyError(f"no stored query vector {vsha} for the query {text[:80]!r}")
        return list(self._flat[row * self._dims:(row + 1) * self._dims])

    def __call__(self, text: str) -> list[float]:
        return self.get(text)

    def __len__(self) -> int:
        return len(self.rows)


def main(argv: list[str]) -> None:
    if argv[:1] != ["pack"]:
        sys.exit(__doc__)
    args = argv[1:]
    runs = [args[i + 1] for i, a in enumerate(args) if a == "--run"]
    if "--out" not in args or not runs:
        sys.exit("usage: python -m evalkit.e6.query_vectors pack --run RUN_FOLDER [--run RUN_FOLDER ...] --out DIR")
    index = pack(runs, args[args.index("--out") + 1])
    c = index["counts"]
    print(f"query vectors: {c['lines']} kept lines read, {c['unique']} distinct vectors of {c['queries']} queries packed in {len(index['parts'])} part(s); "
          f"{c['queries_with_more_than_one_vector']} queries with more than one vector (each kept), {c['cut_lines']} cut lines skipped")


if __name__ == "__main__":
    main(sys.argv[1:])
