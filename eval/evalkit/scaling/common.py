"""Shared pieces of the scaling studies: the E5 world of one workflow and its (question, asker) sample, the passages' vectors,
copies of the world's documents, repeated timing, the machine and PostgreSQL settings, and reading/writing results."""
from __future__ import annotations

import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from evalkit import retrieval_utility as U
from evalkit.commit_record import commit_record
from evalkit.datasha import data_sha
from docflow.stores.documents import Document
from docflow.stores.search_index import DIMS

WF = os.environ.get("SCALING_WORKFLOW", "policy_analysis_other_unit_single")  # the E5 world copied in the studies (default: 167 documents)
SIZES = (1, 10, 30, 60)                    # copies of the world
REPEATS = 3                                # each timed query: one warm-up, then the median of this many runs
SAMPLE_PAIRS = 60  # about this many (question, asker) pairs per world; a world with no more than this many uses all of them
SAMPLE_SEED = 20261122  # one seed for every world
SAMPLE_KINDS = ("content", "version")  # the strata: the question kinds a search answers (status questions are not searches)
SAMPLE_FILE = Path(__file__).with_name("question_sample.json")  # the committed draw of every world (python -m evalkit.scaling.sample --write)
BOOTSTRAP = 2000  # resamples for the interval of a median (seed 1)


class E5World:
    """The E5 world of WF (or of `name`), its passages' stored vectors and its (question, asker) pairs: those of the questions
    `draw_questions` draws, every asker of each, which must be the committed draw (SAMPLE_FILE) or the run stops. With no name the
    E5 setup (retrieval_utility.setup) is loaded anew; with a name it is loaded only when it is not loaded yet, so several worlds
    are built in one process from one setup."""

    def __init__(self, name: str | None = None):
        self.name = WF if name is None else name
        if name is None or "syn" not in U.G:
            U.setup()
        self.world, self.corpus, pairs = world_pairs(self.name)
        self.base = dict(self.world.documents)
        self.sample = sample_of(self.name, pairs)
        check_sample(self.name, self.sample)
        self.pairs = sampled_pairs(pairs, self.sample["questions"])
        self.pairs_total = len(self.pairs)  # before a part is taken: what the parts of a split run must add up to
        part = os.environ.get("SCALING_PAIR_SLICE")  # "start:stop": one part of the sample, when a study is split over machines
        self.pair_offset = 0  # the place of this run's first pair in the sample: the arm order turns by the place in the sample
        if part:
            lo, hi = (int(x) for x in part.split(":"))
            self.pairs = self.pairs[lo:hi]
            self.pair_offset = lo
        # every passage of each document up to its current version in the world (the corpus holds later versions some documents never reach)
        self.rows = [(p.doc, p.version, p.row) for d, doc in self.base.items() for v in range(1, doc.timeline.version + 1) for p in self.corpus.passages_of(d, v)]
        emb = np.frombuffer(self.corpus._embeddings, dtype=np.float32) if not isinstance(self.corpus._embeddings, np.ndarray) else self.corpus._embeddings
        self.vectors = np.stack([np.asarray(emb[r * DIMS:(r + 1) * DIMS], dtype=np.float32) for _, _, r in self.rows])

    def question_vector(self, q: dict) -> np.ndarray:
        return np.asarray(U.G["vec"][(q["id"], "question")], dtype=np.float32)

    def copies(self, k: int) -> None:
        """The world holds k copies of every document, named <id>~0 .. <id>~k-1, with the same history and sharing."""
        self.world.documents = {f"{d.id}~{i}": Document(f"{d.id}~{i}", d.workspace, d.owner, d.workflow, d.timeline, set(d.invited))
                                for i in range(k) for d in self.base.values()}

    def visible_base(self) -> list[dict]:
        """Each pair's visible versions in the original world (doc id -> version)."""
        self.world.documents = dict(self.base)
        return [self.world.visible(u) for _, u in self.pairs]


def timed(fn, repeats: int = REPEATS):
    """(result, seconds): one warm-up call, then the median of `repeats` timed calls."""
    fn()
    times, result = [], None
    for _ in range(repeats):
        a = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - a)
    return result, statistics.median(times)


def draw_questions(world: str, questions: list[tuple[str, str, int]], target: int = SAMPLE_PAIRS, seed: int = SAMPLE_SEED) -> list[str]:
    """The questions a world's scaling runs time: `questions` is (id, kind, pairs) for every question of the world, the pairs being
    its askers there. A world with at most `target` pairs keeps every question. Otherwise each kind of SAMPLE_KINDS gets its
    share of `target` in proportion to its pairs in the world (rounded), and its questions are taken in a seeded random order
    (random.Random(f"{seed}:{world}:{kind}") over the ids sorted), each with all its askers, until the share is reached or passed.
    Returns the ids in the order of `questions`."""
    kinds = {k for _, k, _ in questions}
    if not kinds <= set(SAMPLE_KINDS):
        raise ValueError(f"{world}: questions of kinds {sorted(kinds - set(SAMPLE_KINDS))} are not a stratum of the sample")
    total = sum(n for _, _, n in questions)
    if total <= target:
        return [q for q, _, n in questions if n]
    chosen = set()
    for kind in SAMPLE_KINDS:
        of = {q: n for q, k, n in questions if k == kind and n}
        share = round(target * sum(of.values()) / total)
        order = sorted(of)
        random.Random(f"{seed}:{world}:{kind}").shuffle(order)
        got = 0
        for q in order:
            if got >= share:
                break
            chosen.add(q)
            got += of[q]
    return [q for q, _, _ in questions if q in chosen]


def world_pairs(name: str) -> tuple:
    """(world, corpus, every (question, asker) pair) of an E5 world: each non-status question of the world with each of its askers
    there, in the order of the question set (after U.setup())."""
    if name == "regulation_single":  # the regulations have their own world and corpus (eval/data/regulations)
        world, corpus = U.G["reg"][0], U.G["reg"][1]
    else:
        world, corpus = U.G["syn"][0][name], U.G["syn"][1]
    qs = [q for q in U.G["questions"] if q["workflow"] == name and q["kind"] != "status"]
    return world, corpus, [(q, u) for q in qs for _c, u, w, _ in U.askers(q) if w is world]


def sampled_pairs(pairs: list, ids: list[str]) -> list:
    """The pairs of the drawn questions: every asker of each, in the order of the question set."""
    keep = set(ids)
    return [(q, u) for q, u in pairs if q["id"] in keep]


def sample_of(world: str, pairs: list) -> dict:
    """The draw of a world from its (question, asker) pairs: the rule, the seed, the drawn question ids and the pairs per kind."""
    counts: dict = {}
    for q, _ in pairs:
        counts.setdefault(q["id"], [q["kind"], 0])[1] += 1
    ids = draw_questions(world, [(q, k, n) for q, (k, n) in counts.items()])
    keep = set(ids)
    by_kind = {k: sum(n for q, (kk, n) in counts.items() if kk == k and q in keep) for k in SAMPLE_KINDS}
    return {"rule": f"questions drawn with every asker, stratified by kind, about {SAMPLE_PAIRS} pairs (all when the world has no more)",
            "seed": SAMPLE_SEED, "target_pairs": SAMPLE_PAIRS, "pairs_in_world": len(pairs), "pairs": sum(by_kind.values()),
            "pairs_by_kind": by_kind, "questions": ids}


def check_sample(world: str, sample: dict, path: Path = SAMPLE_FILE) -> None:
    """Stops the run unless the draw is the committed one for this world (SAMPLE_FILE): the same seed, rule and question ids."""
    committed = json.loads(path.read_text(encoding="utf-8")).get("worlds", {}).get(world) if path.exists() else None
    if committed is None:
        sys.exit(f"{world}: no committed question sample in {path.name}: write it with python -m evalkit.scaling.sample --write")
    if committed != sample:
        sys.exit(f"{world}: the question sample drawn now is not the committed one in {path.name} (the question set or the rule changed)")


def summary(seconds: list[float], groups: list | None = None) -> dict:
    """Median, 95th percentile and maximum in ms, with a 95% bootstrap interval of the median, and every value in ms in the order
    given, unrounded (one per pair, so two modes timed over the same pairs can be compared pair by pair, and the parts of a split
    run give, joined, what one run of every pair gives: `summary_ms`). With `groups` (the question of each pair) the bootstrap
    resamples questions, each with all its askers, since the askers of one question are not independent."""
    return summary_ms([s * 1e3 for s in seconds], groups)


def summary_ms(values_ms: list[float], groups: list | None = None) -> dict:
    """`summary` of values already in ms: every figure is computed from these values, so a run and the joined parts of a run that
    hold the same values give the same figures."""
    xs = sorted(values_ms)
    lo, hi = median_ci(list(values_ms), groups)
    return {"median": round(statistics.median(xs), 1), "p95": round(xs[min(len(xs) - 1, int(0.95 * len(xs)))], 1),
            "max": round(xs[-1], 1), "median_ci95": [round(lo, 1), round(hi, 1)],
            "n": len(xs), "values_ms": list(values_ms),
            **({"questions": len(set(groups)), "groups": list(groups)} if groups is not None else {})}


def median_ci(xs: list[float], groups: list | None = None) -> tuple[float, float]:
    """95% bootstrap interval of the median of xs (BOOTSTRAP resamples, seed 1), resampled as `resample` does."""
    rng = random.Random(1)
    meds = sorted(statistics.median(resample(xs, groups, rng)) for _ in range(BOOTSTRAP))
    return meds[int(0.025 * BOOTSTRAP)], meds[int(0.975 * BOOTSTRAP) - 1]


def resample(xs: list[float], groups: list | None, rng: random.Random) -> list[float]:
    """One bootstrap resample. With `groups` (one label per value) whole groups are drawn with replacement and all their values
    taken; without, the values themselves."""
    if groups is None:
        return rng.choices(xs, k=len(xs))
    if len(groups) != len(xs):
        sys.exit("one group label per value is needed for the bootstrap")
    by: dict = {}
    for g, x in zip(groups, xs):
        by.setdefault(g, []).append(x)
    labels = sorted(by, key=str)
    return [x for g in rng.choices(labels, k=len(labels)) for x in by[g]]


def reference_units(world, visible) -> list:
    """The units a reference with no access control searches for an asker: every unit that holds a document the asker may read,
    which are the units StateGate's own search touches; so the reference holds everything the filter may return, and more."""
    return sorted({world.unit_of(world.documents[d]) for d in visible}, key=str)


def rotated(seq, i: int) -> list:
    """seq turned by i places: the order in which pair i runs the modes it compares, so no mode always goes first."""
    seq = list(seq)
    j = i % len(seq)
    return seq[j:] + seq[:j]


def fit(xs: list[float], ys: list[float]) -> tuple[float, float, list[float]]:
    """Least-squares line y = slope * x + intercept through every point, with the residual of each point."""
    n, mx, my = len(xs), sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    icept = my - slope * mx
    return slope, icept, [y - (slope * x + icept) for x, y in zip(xs, ys)]


def loglog_slope(xs: list[float], nodes: list[dict]) -> dict:
    """How a series grows with the size: the least-squares slope of log(median) against log(size) through every size, with a 95%
    bootstrap interval. `nodes` are the summaries of one series at each size of `xs`, over the same pairs in the same order (the
    same `groups`, or the same number of values when there are none): each resample draws whole questions with replacement once
    and takes those pairs at every size (BOOTSTRAP resamples, seed 1), since the medians at every size come from the same pairs.
    `linear` is True only when the interval covers 1; a series whose interval does not is described by its slope. Raises
    ValueError for fewer than 3 sizes (two sizes give a ratio, not a shape), for summaries over different pairs, or for a median
    that is not above 0."""
    if len(xs) != len(nodes) or len(set(xs)) < 3:
        raise ValueError(f"a slope needs at least 3 different sizes, got {sorted(set(xs))}")
    groups = [n.get("groups") for n in nodes]
    if any(g != groups[0] for g in groups) or any(len(n["values_ms"]) != len(nodes[0]["values_ms"]) for n in nodes):
        raise ValueError("the summaries are not over the same pairs at every size")
    lx = [math.log(x) for x in xs]

    def slope(index: list[int]) -> float:
        meds = [statistics.median([n["values_ms"][i] for i in index]) for n in nodes]
        if min(meds) <= 0:
            raise ValueError(f"a median of {min(meds)} ms has no logarithm")
        return fit(lx, [math.log(m) for m in meds])[0]

    n = len(nodes[0]["values_ms"])
    by: dict = {}
    for i, g in enumerate(groups[0] if groups[0] is not None else range(n)):
        by.setdefault(g, []).append(i)
    labels = sorted(by, key=str)
    rng = random.Random(1)
    draws = sorted(slope([i for g in rng.choices(labels, k=len(labels)) for i in by[g]]) for _ in range(BOOTSTRAP))
    lo, hi = draws[int(0.025 * BOOTSTRAP)], draws[int(0.975 * BOOTSTRAP) - 1]
    return {"slope": round(slope(list(range(n))), 3), "slope_ci95": [round(lo, 3), round(hi, 3)], "linear": lo <= 1 <= hi, "sizes": list(xs)}


def describe_growth(g: dict) -> str:
    """The words a slope allows: "linear" only when its interval covers 1, otherwise the slope itself."""
    ci = f"slope {g['slope']} [{g['slope_ci95'][0]}, {g['slope_ci95'][1]}]"
    return f"linear in the size ({ci})" if g["linear"] else f"grows as size^{g['slope']} ({ci}; the interval does not cover 1, so not linear)"


def _summaries(node, path: str, out: dict) -> None:
    if isinstance(node, dict) and "values_ms" in node and "median" in node:
        out[path] = node
    elif isinstance(node, dict):
        for k, v in node.items():
            if k not in ("joined", "machine", "per_machine"):
                _summaries(v, f"{path}.{k}" if path else k, out)


def growth_series(res: dict) -> dict[str, tuple[list[float], list[dict]]]:
    """Every timing series of a result across its sizes: {name: (sizes, summaries)}. The size is the number of copies (timing,
    knowledge, actions), the size multiple of a grown world, the people (people, per number of copies), or the multiplier reached for each variant (histories)."""
    points: dict[str, list] = {}
    if "runs" in res and res.get("study") == "histories":
        for r in res["runs"]:
            found: dict = {}
            _summaries({k: v for k, v in r.items() if k not in ("variant", "multiplier")}, "", found)
            for k, v in found.items():
                points.setdefault(f"variant {r['variant']}: {k} (x = multiplier reached)", []).append((r.get("multiplier_effective") or r["multiplier"], v))
    elif res.get("study") == "people":
        for size in res["sizes"]:
            for label, row in size.items():
                if isinstance(row, dict) and "people" in row:
                    found = {}
                    _summaries({k: v for k, v in row.items() if k != "people"}, "", found)
                    for k, v in found.items():
                        points.setdefault(f"{size['copies']} copies: {k} (x = people)", []).append((row["people"], v))
    else:
        for size in res.get("sizes", []):
            axis = "size" if "size" in size else "copies"  # the size multiple of a grown world, or the number of copies
            found = {}
            _summaries({k: v for k, v in size.items() if k != axis}, "", found)
            for k, v in found.items():
                points.setdefault(f"{k} (x = {'size multiple' if axis == 'size' else 'copies'})", []).append((size[axis], v))
    return {k: ([x for x, _ in p], [n for _, n in p]) for k, p in points.items()}


def growth_lines(res: dict) -> list[str]:
    """The growth of every series with at least 3 sizes, as `describe_growth` words it; a series with fewer sizes is not given one."""
    lines = []
    for name, (xs, nodes) in growth_series(res).items():
        if len(set(xs)) < 3:
            continue
        try:
            lines.append(f"- {name}: {describe_growth(loglog_slope(xs, nodes))}")
        except ValueError as e:
            lines.append(f"- {name}: no slope ({e})")
    if lines:
        lines = ["", "Growth with the size (log-log slope through every size, 95% interval with questions resampled; \"linear\" only "
                 "where the interval covers 1):", ""] + lines
    return lines


def settle(conn, tables) -> None:
    """After a load and before anything is timed: VACUUM (ANALYZE) every loaded table, so its statistics and visibility map are
    those of a settled database and no autovacuum of the load runs during the timings, then CHECKPOINT, so no checkpoint of the
    load's writes runs during them either. It checks that both happened: every table with pages has its visibility map set, and
    the checkpoint starts after the vacuum's writes; otherwise the run stops."""
    before = conn.execute("SELECT pg_current_wal_insert_lsn()").fetchone()[0]
    for t in tables:
        conn.execute(f"VACUUM (ANALYZE) {t}")
    conn.execute("CHECKPOINT")
    redo = conn.execute("SELECT redo_lsn FROM pg_control_checkpoint()").fetchone()[0]
    if conn.execute("SELECT %s::pg_lsn < %s::pg_lsn", (redo, before)).fetchone()[0]:
        sys.exit(f"settle: the checkpoint (redo {redo}) did not follow the vacuum (which began at {before})")
    for t in tables:
        pages, visible = conn.execute("SELECT relpages, relallvisible FROM pg_class WHERE oid = %s::regclass", (t,)).fetchone()
        if pages > 0 and visible == 0:
            sys.exit(f"settle: {t} was not vacuumed (no page of its {pages} is marked all-visible)")


def connect(prepare: bool = True):
    """A connection to DATABASE_URL. With prepare False no statement is ever prepared, so each one is planned under the settings
    of the moment: the vector studies change the planner settings between modes, and a prepared plan would not follow them."""
    import psycopg
    from pgvector.psycopg import register_vector
    if not os.environ.get("DATABASE_URL"):
        sys.exit("set DATABASE_URL to a PostgreSQL database with pgvector (see docker-compose.yml)")
    conn = psycopg.connect(os.environ["DATABASE_URL"], autocommit=True)
    if not prepare:
        conn.prepare_threshold = None
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


SETTINGS = ("server_version", "shared_buffers", "work_mem", "maintenance_work_mem", "effective_cache_size", "max_parallel_workers",
            "max_parallel_workers_per_gather", "max_parallel_maintenance_workers", "jit")


THREAD_SETTINGS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def conditions(path: str | Path = ".") -> dict:
    """What else may change a timing while the run goes on: the numerical libraries' thread settings, the 1, 5 and 15 minute load
    averages, the CPU and the free disk where the run writes."""
    out = {"threads": {k: os.environ.get(k) for k in THREAD_SETTINGS}}
    try:
        out["load_average"] = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        pass
    try:
        out["cpu"] = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except (OSError, StopIteration):
        out["cpu"] = platform.processor() or None
    try:
        out["disk_free_gb"] = round(shutil.disk_usage(path).free / 1024 ** 3, 1)
    except OSError:
        pass
    return out


def machine(conn=None) -> dict:
    """The commit the run was made by (`provenance`: `commit_record`, with whether the tree is that commit's), the data it read
    (`data_sha`: evalkit.datasha, over the workflows, scenarios and eval/data, the derived files checked against their sources), the machine, the
    Python packages, the run's conditions at the start (`conditions`; `write` adds them as they are at each write, so the last write
    gives them at the end) and, given a connection, the PostgreSQL and pgvector versions and settings."""
    out = {"provenance": commit_record(), "data_sha": data_sha(), "host": platform.node(), "platform": platform.platform(), "kernel": platform.release(), "python": platform.python_version(), "cpus": os.cpu_count(),
           "scaling_settings": {k: v for k, v in sorted(os.environ.items()) if k.startswith("SCALING_")},  # every setting that changes the sample
           "conditions_at_start": conditions()}
    try:
        out["lscpu"] = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=30).stdout.splitlines()
    except Exception:  # noqa: BLE001 - informative only
        pass
    try:
        out["microcode"] = sorted({line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("microcode")})
        out["cpu"] = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
        out["memory_gb"] = round(int(next(line.split()[1] for line in open("/proc/meminfo") if line.startswith("MemTotal"))) / 1024 ** 2, 1)
    except (OSError, StopIteration):
        pass
    try:
        out["packages"] = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=60).stdout.split()
    except Exception:  # noqa: BLE001 - informative only
        pass
    if conn is not None:
        out["pgvector"] = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
        out["postgres_settings"] = {s: conn.execute(f"SHOW {s}").fetchone()[0] for s in SETTINGS}
    return out


def write(path: str | Path, obj) -> None:
    """Write the JSON through a temporary file renamed into place, so a run stopped while writing leaves the last whole file. A run
    file with a machine record gets the run's conditions as they are now (conditions_at_last_write: at the end, after the last write)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, dict) and isinstance(obj.get("machine"), dict):
        obj["machine"]["conditions_at_last_write"] = conditions(path.parent)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def args(argv: list[str]) -> dict:
    return dict(zip(argv[::2], argv[1::2]))


def release_first_versions(world) -> None:
    """The first release of every workflow of a world built in code, as part of what is written: the harness grants the two rights itself (nobody has them by
    default), and the first two people of the cast make and approve the releases."""
    from docflow.stores.world_store import release_all_first_versions

    world.set_release_rights(release_by="anyone", approve_by="anyone")
    by, approved_by = list(world.users)[:2]
    release_all_first_versions(world, by=by, approved_by=approved_by)
