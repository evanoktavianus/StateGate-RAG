"""The workflows of a folder of YAML files: the released version of each, and what saving a file has staged.

    files = WorkflowFiles("workflows", stored=repo.workflows())   # `stored`: what the repository holds as released, if any
    world = World(workflows=files)          # `files` is a read-only mapping of name -> the RELEASED Machine
    ...                                     # someone saves workflows/knowledge_asset.yml
    world.release("knowledge_asset", by="admin")      # the saved version goes live for every document, or is refused

The workflows are named by their file (`knowledge_asset.yml` is `knowledge_asset`), as `World` and the evaluation code name them.
Saving a file changes nothing a person sees: the file is read again at the next lookup and, if it makes sense, its text is
*staged* (`staged(name)`); it goes live only through `World.release`, which checks it against every document under the workflow
(see workflow_releases.py). A file that does not make sense (it cannot be read, or `Machine.load` lists problems) is not staged,
with a warning saying why, and listed in `rejected`.

A file whose name the repository holds no version of is only staged at the start: its first release, like every release, is made
with `World.release` and approved by a second person. A name the repository holds keeps the stored text as its released version,
and a file on disk that differs from it is staged, never released at the start: a restart must not change the rules in force. A
file that is gone while its workflow is released keeps the released version in force (documents under it still follow it), with a
warning; it is listed in `missing`.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path

from ..access_control.access_policy_engine.machine import Machine
from ..support.model import InvalidWorkflow
from .workflow_releases import machine_from_text, sha256_text

log = logging.getLogger(__name__)


class WorkflowFiles(Mapping):
    def __init__(self, directory: str | Path, registered: dict[str, Machine] | None = None,
                 stored: dict[str, tuple[str, str]] | None = None) -> None:
        """`stored`: name -> (YAML text, sha256) of the version the repository holds as released (`repo.workflows()`)."""
        self.directory = Path(directory)
        self.stored_given = stored is not None  # a store refuses a mapping made without `stored=` when the repository holds workflows
        self.rejected: dict[str, list[str]] = {}  # path -> problems, for each file that is wrong now
        self.missing: set[str] = set()  # released workflows whose file is gone
        self._registered: dict[str, Machine] = dict(registered or {})
        self._seen: tuple | None = None  # (path, modification time, size) of every file at the last read
        self._on_disk: dict[str, tuple[str, str]] = {}  # name -> (sha256, text) of each file that makes sense now
        self._released: dict[str, tuple[str, str, Machine]] = {}  # name -> (sha256, text, Machine)
        self._versions: dict[str, dict[str, str]] = {}  # name -> {sha256: text}: every version seen or stored
        self._lock = threading.RLock()
        for name, (text, sha) in (stored or {}).items():
            self._released[name] = (sha, text, machine_from_text(text))
            self._versions.setdefault(name, {})[sha] = text
        for name in self._registered:
            if name in self._released:
                raise ValueError(f"{name!r} is a released workflow: a Machine cannot be registered under its name")
        with self._lock:
            self._refresh()  # a file is staged: nothing is released until `World.release` is made and approved

    # ── Reading the folder ─────────────────────────────────────────────

    def _listing(self) -> tuple:
        out = []
        for path in self.directory.glob("*.yml"):
            try:
                stat = path.stat()
            except OSError:  # gone since it was listed
                continue
            out.append((str(path), stat.st_mtime_ns, stat.st_size))
        return tuple(sorted(out))

    def _refresh(self) -> None:
        """Reads the folder again if a file was added, removed or saved: stages what makes sense, lists what does not."""
        files = self._listing()
        if files == self._seen:
            return
        on_disk: dict[str, tuple[str, str]] = {}
        rejected: dict[str, list[str]] = {}
        for path, _, _ in files:
            name = Path(path).stem
            try:
                text = Path(path).read_text(encoding="utf-8")
                machine_from_text(text)  # checked as a file is
            except (OSError, UnicodeDecodeError) as error:
                rejected[path] = [f"{path}: could not be read ({error})"]
            except InvalidWorkflow as error:
                rejected[path] = error.problems
            else:
                sha = sha256_text(text)
                on_disk[name] = (sha, text)
                self._versions.setdefault(name, {})[sha] = text
                continue
            log.warning("workflow file %s was not loaded: %s", path, "; ".join(rejected[path]))
        missing = {n for n in self._released if n not in on_disk and not any(Path(p).stem == n for p in rejected)}
        for name in sorted(missing - self.missing):
            log.warning("workflow file of %s is gone; its released version stays in force", name)
        self._seen, self._on_disk, self.rejected, self.missing = files, on_disk, rejected, missing

    # ── Released and staged versions ───────────────────────────────────

    def machines(self) -> dict[str, Machine]:
        """Every released workflow by name, plus the registered ones."""
        with self._lock:
            self._refresh()
            return {**self._registered, **{n: m for n, (_, _, m) in self._released.items()}}  # a released version always wins

    def staged(self, name: str) -> str | None:
        """The text of the saved file of `name`, if it makes sense and differs from the released version; else None."""
        with self._lock:
            self._refresh()
            found = self._on_disk.get(name)
            released = self._released.get(name)
            if found is None or (released is not None and released[0] == found[0]):
                return None
            return found[1]

    def problems_of(self, name: str) -> list[str]:
        """Why the saved file of `name` is not valid (what `rejected` holds for it), or an empty list."""
        with self._lock:
            self._refresh()
            return [p for path, problems in self.rejected.items() if Path(path).stem == name for p in problems]

    def version_text(self, name: str, sha: str) -> str | None:
        """The text of any version of `name` seen or stored (for a rollback), or None."""
        with self._lock:
            return self._versions.get(name, {}).get(sha)

    def released_info(self, name: str) -> dict:
        with self._lock:
            got = self._released.get(name)
            return {"sha256": got[0], "text": got[1]} if got else {"sha256": None, "text": None}

    def mark_released(self, name: str, machine: Machine, sha: str, text: str) -> None:
        """Called by `World.release` once a version has passed its checks."""
        with self._lock:
            self._released[name] = (sha, text, machine)
            self._versions.setdefault(name, {})[sha] = text
            self._registered.pop(name, None)  # a released version replaces a workflow registered under the same name

    def register(self, name: str, machine: Machine) -> None:
        """Adds a workflow that is not a file (built in code). Refused for a name that is already released: only `release` changes those."""
        with self._lock:
            if name in self._released:
                raise ValueError(f"{name!r} is a released workflow: a Machine cannot be registered under its name")
            self._registered[name] = machine

    def unregister(self, name: str) -> None:
        with self._lock:
            self._registered.pop(name, None)

    def __getitem__(self, name: str) -> Machine:
        return self.machines()[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.machines())

    def __len__(self) -> int:
        return len(self.machines())
