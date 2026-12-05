"""The flat `numbers` object of an experiment output: stable dotted keys, `numbers.csv` (key,value) and the check of a `<NAME>_KEYS.md` table against the keys of a real output.

A value is a number, bool, string or null, never NaN or infinity; a null value has the key `<key>.reason` with the reason.
"""

from __future__ import annotations

import csv
import math
import re
import statistics
from pathlib import Path


class Numbers(dict):
    """The flat key -> value object. A NaN or infinite float is stored as null with a reason."""

    def put(self, key: str, value, reason: str = "not computable") -> None:
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        if value is not None and not isinstance(value, (bool, int, float, str)):
            raise TypeError(f"{key}: a number, bool, string or null is required, got {type(value).__name__}")
        self.pop(key + ".reason", None)
        self[key] = value
        if value is None:
            self[key + ".reason"] = reason

    def put_ratio(self, key: str, k: int, n: int, reason: str = "no observations") -> None:
        self.put(key, k / n if n else None, reason)

    def put_median(self, key: str, values: list, reason: str = "no observations") -> None:
        self.put(key, float(statistics.median(values)) if values else None, reason)


def slug(text: str) -> str:
    """A dimension value as one key component: lower case, letters and digits only, no dots."""
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_") or "none"


def write_csv(path: Path, nums: dict) -> None:
    fmt = lambda v: "" if v is None else ("true" if v is True else "false" if v is False else repr(v) if isinstance(v, float) else str(v))
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "value"])
        w.writerows([k, fmt(v)] for k, v in nums.items())


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """The 95% Wilson interval of k of n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def put_count(nums: Numbers, prefix: str, k: int, n: int) -> None:
    """`<prefix>.k`, `.n`, `.rate`, `.wilson_low`, `.wilson_high` of k of n."""
    lo, hi = wilson(k, n)
    nums.put(f"{prefix}.k", k)
    nums.put(f"{prefix}.n", n)
    nums.put(f"{prefix}.rate", k / n if n else None, "no observations")
    nums.put(f"{prefix}.wilson_low", lo if n else None, "no observations")
    nums.put(f"{prefix}.wilson_high", hi if n else None, "no observations")


def pattern(key: str, placeholders: dict[str, str]) -> str:
    """The key pattern of a key: every `.reason` suffix becomes `<any key>.reason`, and every component found in `placeholders` is replaced by its placeholder."""
    if key.endswith(".reason"):
        return "<any key>.reason"
    return ".".join(placeholders.get(part, part) for part in key.split("."))


def patterns(keys, placeholders: dict[str, str]) -> set:
    return {pattern(k, placeholders) for k in keys}


def documented(md: Path) -> set:
    """The key patterns of the table rows of a KEYS.md file (the first back-quoted cell of every table row)."""
    return {m.group(1) for line in md.read_text(encoding="utf-8").splitlines() if (m := re.match(r"\| `([^`]+)`", line))}
