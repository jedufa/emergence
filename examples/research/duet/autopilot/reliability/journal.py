"""Small POSIX journal for one deterministic coordinator and restartable jobs."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Callable

FORMAT = "emergence-journal-1"


class JournalError(ValueError):
    """Invalid history, stale task, or invalid operation."""


class BudgetExceeded(JournalError):
    """A new reservation would exceed the fixed budget."""


class AuditMiss(JournalError):
    """An audit requested a result that is absent or unfinished."""


def _check(condition, detail):
    if not condition:
        raise JournalError(detail)


def _cost(x):
    _check(type(x) is int and x >= 0, "Costs and budget must be nonnegative integers")
    return x


def _string(s):
    _check(isinstance(s, str) and s.strip(), "Expected a nonempty string")
    return s


def _encode(obj):
    # Sorting and rejecting NaN make hashes portable across repeated local runs.
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False,
                       ensure_ascii=False) + "\n").encode("utf-8")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _normalize(obj):
    _check(isinstance(obj, dict), "Expected a JSON object")
    def keys(x):
        if isinstance(x, dict):
            for k, v in x.items():
                _check(isinstance(k, str), "JSON object keys must be strings")
                keys(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                keys(v)
    keys(obj)
    return json.loads(_encode(obj))


def _read(path):
    _check(path.is_file() and not path.is_symlink(), f"Missing or invalid {path.name}")
    raw = path.read_bytes()
    obj = json.loads(raw)
    _check(isinstance(obj, dict) and _encode(obj) == raw, f"Noncanonical {path.name}")
    return obj, _digest(raw)


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Journal:
    """A completed task costs once. Retry an interrupted or failed reservation by key.

    Both the design and each task description must match on resume. Include the
    code and input identity in design, because Python closures are not serialized.
    """

    def __init__(self, directory: Path, design: dict, budget: int, *, readonly=False):
        self.directory = Path(directory)
        self._spec = dict(format=FORMAT, budget=_cost(budget), design=_normalize(design))
        self._root = _digest(_encode(self._spec))
        self._readonly = readonly
        self._fd = None
        self._running = False

    def __enter__(self):
        _check(self._fd is None, "Already open")
        if not self._readonly:
            self.directory.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            kind = fcntl.LOCK_SH if self._readonly else fcntl.LOCK_EX
            fcntl.flock(self._fd, kind | fcntl.LOCK_NB)
            self._load()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def _open(self):
        _check(self._fd is not None and not self._poisoned, "Reopen the journal before continuing")

    def _write(self, name, data):
        # The previous file is still authoritative until the rename.
        tmp = self.directory / ".journal.partial"
        with tmp.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.directory / name)
        os.fsync(self._fd)

    def _save_head(self):
        head = dict(spec=self._spec, count=len(self._chain), tip=self._tip)
        self._write("journal.json", _encode(dict(head=head, sha256=_digest(_encode(head)))))

    def _path(self, number):
        return self.directory / f"{number:012d}.json"

    def _load(self):
        self._saved = {}  # key -> ordinal of its successful event
        self._plans = {}  # key -> (plan, ordinal of most recent start)
        self._issues = []
        self._used = self._reserved = 0
        self._chain = []
        self._tip = self._root
        self._poisoned = False
        partial = self.directory / ".journal.partial"
        if partial.is_symlink():
            raise JournalError("Invalid pending file")
        if partial.exists() and not self._readonly:
            _check(partial.is_file(), "Invalid pending file")
            partial.unlink()
            os.fsync(self._fd)
        files = sorted(p.name for p in self.directory.iterdir()
                       if p.name not in (partial.name, "journal.json"))
        head_path = self.directory / "journal.json"
        if not head_path.exists():
            _check(not head_path.is_symlink() and not files and not self._readonly, "Missing journal head")
            _sync_dir(self.directory.parent)
            self._save_head()
            return
        header, _ = _read(head_path)
        head = header["head"]
        _check(header == dict(head=head, sha256=_digest(_encode(head))), "Corrupt journal head")
        _check(set(head) == {"spec", "count", "tip"} and _encode(head["spec"]) == _encode(self._spec),
               "Stale design, format or budget")
        count = _cost(head["count"])
        # A committed event may survive a kill immediately before the head update.
        _check(len(files) in (count, count + 1), "Truncated history or extra event")
        for number, name in enumerate(files, 1):
            _check(name == self._path(number).name, "Missing event or unexpected file")
            item, digest = _read(self.directory / name)
            event = item["event"]
            _check(item == dict(event=event, sha256=_digest(_encode(event))),
                   f"Corrupt event {number}")
            self._apply(event, digest)
        _check(head["tip"] == (self._chain[count - 1] if count else self._root), "Wrong history digest")
        if len(files) > count and not self._readonly:
            self._save_head()

    def _plan(self, key, cost, parents, why):
        _string(key)
        _string(why)
        _cost(cost)
        _check(isinstance(parents, list) and all(_string(p) for p in parents), "Expected parent keys")
        _check(len(set(parents)) == len(parents) and all(p in self._saved for p in parents),
               "Parents must be distinct completed keys")
        plan = dict(key=key, cost=cost, parents=list(parents), why=why)
        if key in self._plans:
            _check(plan == self._plans[key][0], f"Stale plan for {key}")
        elif cost > self.remaining:
            raise BudgetExceeded(f"{key} needs {cost}, remaining {self.remaining}")
        return plan

    def _apply(self, event, digest):
        n = len(self._chain) + 1
        _check(set(event) == {"number","previous","kind","key","data"} and
               type(event["number"]) is int and event["number"] == n and event["previous"] == self._tip,
               f"Broken chain at event {n}")
        key, kind, data = _string(event["key"]), event["kind"], event["data"]
        _check(key not in self._saved and isinstance(data, dict), f"Invalid event for {key}")
        if kind == "start":
            _check(set(data) == {"key","cost","parents","why"} and data["key"] == key, "Invalid plan")
            self._plan(**data)
            if key not in self._plans:
                self._reserved += data["cost"]
            self._plans[key] = (data, n)
            self._issues.append(dict(event=n, key=key, status="interrupted"))
        else:
            _check(self._issues and self._issues[-1] == dict(event=n-1, key=key, status="interrupted"),
                   f"Missing matching start for {key}")
            if kind == "done":
                self._issues.pop()
                self._saved[key] = n
                cost = self._plans[key][0]["cost"]
                self._reserved -= cost
                self._used += cost
            else:
                _check(kind == "failed" and set(data) == {"error","message"} and
                       isinstance(data["message"], str) and _string(data["error"]), "Invalid failure")
                self._issues[-1].update(status="failed", **data)
        self._chain.append(digest)
        self._tip = digest

    def _append(self, kind, key, data):
        n = len(self._chain) + 1
        event = dict(number=n, previous=self._tip, kind=kind, key=key, data=data)
        raw = _encode(dict(event=event, sha256=_digest(_encode(event))))
        try:
            path = self._path(n)
            _check(not path.exists() and not path.is_symlink(), "Unexpected event")
            self._write(path.name, raw)
            self._apply(event, _digest(raw))
            self._save_head()
        except BaseException:
            # Publication may have reached disk. Never guess which commit won.
            self._poisoned = True
            raise

    @property
    def used(self) -> int:
        self._open()
        return self._used

    @property
    def remaining(self) -> int:
        self._open()
        return self._spec["budget"] - self._used - self._reserved

    def keys(self) -> list[str]:
        self._open()
        return list(self._saved)

    def pending(self) -> list[str]:
        self._open()
        return [k for k in self._plans if k not in self._saved]

    def failures(self) -> list[dict]:
        """Failed and interrupted attempts remain visible even after recovery."""
        self._open()
        return [i.copy() for i in self._issues]

    def get(self, key: str) -> dict:
        self._open()
        end = self._saved[key]
        for n in (self._plans[key][1], end):
            item, digest = _read(self._path(n))
            _check(digest == self._chain[n-1], f"Changed event {n}")
        return item["event"]["data"]

    def run(self, key: str, cost: int, parents: list[str], why: str, fn: Callable[[], dict]) -> dict:
        self._open()
        _check(not self._running, "Do not nest journal tasks")
        plan = self._plan(key, cost, parents, why)
        if key in self._saved:
            return self.get(key)
        if self._readonly:
            raise AuditMiss(f"No completed result for {key}")
        _check(callable(fn), "Expected a task callback")
        self._append("start", key, plan)
        self._running = True
        try:
            result = _normalize(fn())
        except BaseException as exc:
            self._append("failed", key, dict(error=type(exc).__name__, message=str(exc)[:1000]))
            raise
        finally:
            self._running = False
        self._append("done", key, result)
        return self.get(key)
