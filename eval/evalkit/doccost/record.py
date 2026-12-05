"""What every output records about the code, the machine and PostgreSQL."""
from __future__ import annotations

import hashlib
import os
import platform
import resource
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # the tree: src/, eval/, tests/


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def commit() -> dict:
    """The commit of the tree: `git rev-parse HEAD` when the tree is a git checkout (with whether it has changes), else the file COMMIT
    at the tree's root (written when the tree is copied from a commit, `git archive`), else None."""
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if head.returncode == 0:
            dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "eval/evalkit/doccost"], capture_output=True, text=True, timeout=30)
            return {"commit": head.stdout.strip(), "source": "git", "changed_files": dirty.stdout.splitlines()}
    except (OSError, subprocess.SubprocessError):
        pass
    f = ROOT / "COMMIT"
    if f.is_file():
        # the first line names the commit; an archive made by scripts/make_archive.sh lists the blob of every file after it
        lines = f.read_text().strip().splitlines()
        return {"commit": lines[0].strip() if lines else None, "source": "COMMIT file", "changed_files": None}
    return {"commit": None, "source": None, "changed_files": None}


def source_hash() -> dict:
    """sha256 over the path and content of every .py and .sql file of the engine (src/docflow) and of this package, in path order."""
    h = hashlib.sha256()
    files = sorted([*(ROOT / "src" / "docflow").rglob("*.py"), *(ROOT / "src" / "docflow").rglob("*.sql"), *Path(__file__).parent.glob("*.py")])
    for p in files:
        h.update(str(p.relative_to(ROOT)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return {"sha256": h.hexdigest(), "files": len(files)}


def peak_memory_kb() -> int:
    """The process's peak resident memory (ru_maxrss: kilobytes on Linux)."""
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def load_average() -> list[float] | None:
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return None


def wait_idle(threshold: float, max_wait: float = 900.0, every: float = 5.0) -> dict:
    """Wait until the 1-minute load average is under `threshold` (or `max_wait` seconds have passed); what was waited and the loads."""
    import time

    t0 = time.monotonic()
    first = load_average()
    while True:
        now_load = load_average()
        if now_load is None or now_load[0] < threshold or time.monotonic() - t0 >= max_wait:
            break
        time.sleep(every)
    return {"threshold": threshold, "load_at_first_look": first, "load_at_start": now_load, "waited_seconds": round(time.monotonic() - t0, 1),
            "reached": now_load is not None and now_load[0] < threshold}


_CPU_REFERENCE = None


def cpu_reference() -> dict:
    """A short fixed CPU reference, measured once per process: a Python loop of 20,000,000 additions, best of 3, in seconds."""
    global _CPU_REFERENCE
    if _CPU_REFERENCE is None:
        import time
        best = None
        for _ in range(3):
            t = time.perf_counter()
            s = 0
            for i in range(20_000_000):
                s += i
            d = time.perf_counter() - t
            best = d if best is None else min(best, d)
        _CPU_REFERENCE = {"loop_additions": 20_000_000, "best_of": 3, "seconds": round(best, 3)}
    return _CPU_REFERENCE


def machine() -> dict:
    """What the machine is, without anything that identifies it (no host name, address or instance id: results are published)."""
    out = {"platform": platform.platform(), "python": platform.python_version(), "cores": os.cpu_count()}
    try:
        out["cpu"] = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
        out["cpu_mhz"] = float(next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("cpu MHz")))
        out["ram_gb"] = round(int(next(line.split()[1] for line in open("/proc/meminfo") if line.startswith("MemTotal"))) / 1024 ** 2, 2)
    except (OSError, StopIteration):
        out["cpu"] = platform.processor() or None
    for k in ("sys_vendor", "product_name", "product_version"):  # what the provider's virtual machine says it is (DMI)
        try:
            out[f"dmi_{k}"] = Path("/sys/class/dmi/id", k).read_text().strip()
        except OSError:
            out[f"dmi_{k}"] = None
    try:  # the Hetzner Cloud metadata service, when there is one (the server type is not always given there)
        import urllib.request
        with urllib.request.urlopen("http://169.254.169.254/hetzner/v1/metadata", timeout=1) as r:
            meta = r.read().decode()[:2000]
        meta_all = {line.split(":", 1)[0].strip(): line.split(":", 1)[1].strip() for line in meta.splitlines() if ":" in line and not line.startswith(" ")}
        out["provider_metadata"] = {k: meta_all.get(k) for k in ("region", "availability-zone")}  # where, not which machine
    except Exception:
        out["provider_metadata"] = None
    out["kernel"] = platform.release()
    out["cpu_reference"] = cpu_reference()
    return out


def postgres(conn) -> dict:
    """Server version, pgvector version, and every setting not at its default (as this connection's role may read them)."""
    out = {"version": conn.execute("SELECT version()").fetchone()[0],
           "pgvector": (conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone() or [None])[0],
           "database": conn.execute("SELECT current_database()").fetchone()[0]}
    rows = conn.execute("SELECT name, setting, unit, source FROM pg_settings WHERE source NOT IN ('default', 'override', 'client', 'session') ORDER BY name").fetchall()
    out["non_default_settings"] = {n: (s if u is None else f"{s} {u}") for n, s, u, _ in rows}
    for name in ("shared_buffers", "work_mem", "effective_cache_size", "max_parallel_workers_per_gather", "jit", "random_page_cost",
                 "autovacuum", "autovacuum_naptime", "autovacuum_vacuum_threshold", "autovacuum_vacuum_scale_factor", "autovacuum_vacuum_insert_threshold",
                 "autovacuum_vacuum_insert_scale_factor", "autovacuum_analyze_threshold", "autovacuum_analyze_scale_factor", "server_version"):
        out.setdefault("settings", {})[name] = conn.execute(f"SHOW {name}").fetchone()[0]
    return out


def engine() -> dict:
    """The engine's own record: the file ENGINE_COMMIT at the tree's root when the engine (src/docflow) comes from another commit than the
    test code (a combined tree), and the sha256 of the engine's files alone."""
    h = hashlib.sha256()
    files = sorted([*(ROOT / "src" / "docflow").rglob("*.py"), *(ROOT / "src" / "docflow").rglob("*.sql")])
    for p in files:
        h.update(str(p.relative_to(ROOT)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    f = ROOT / "ENGINE_COMMIT"
    return {"commit": f.read_text().strip() if f.is_file() else None, "sha256": h.hexdigest(), "files": len(files)}


def provenance() -> dict:
    return {"code": commit(), "engine": engine(), "source_hash": source_hash(), "machine": machine()}
