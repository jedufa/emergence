"""Reconstruct births in the archived D2 slow-change, four-row arm on CPU."""

from contextlib import contextmanager, nullcontext
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import NamedTuple

BASE = Path(__file__).resolve().parent
SOURCE_SHA = "18496b80ee3dbd561db3e6cd239ee28d1c695c4467617a86d801824b3861c629"
INDEX_SHA = "b6eb5c0227183d95075ae71797cbe41ced401ee91b07fb11a20198b55e01cbcf"
OBSERVER_SHA = "bd16472cbb62fcca9e28e9669674f6f00240436c3033dca42836da670188842b"
CASE_SHA = "676320f0266d8a93a56a79d26d9ff69d61bd7caea5aed00976a65372ed46dd72"
CASE = 7000984


class Life(NamedTuple):
    word: int
    parent: int
    born: int
    slot: int
    end: int
    cause: int
    first_read: int
    first_difference: int


class Unavailable(Exception):
    """The evidence cannot support a positive or negative historical answer."""


def _read(path):
    try:
        return path.read_bytes()
    except OSError as exc:
        raise Unavailable("MISSING_EVIDENCE", f"unreadable {path.name}") from exc


def pins():
    """SHA-256 of three consecutive census records, keyed by archived pool."""
    data = _read(BASE / "fixtures" / "census.sha256")
    if sha256(data).hexdigest() != INDEX_SHA:
        raise Unavailable("PARITY_FAILED", "census index digest mismatch")
    return {int(name[:-4]): digest for digest, name in
            (row.split() for row in data.decode("ascii").splitlines())}


def _source(root):
    source = _read(root / "sim.cpp")
    if sha256(source).hexdigest() != SOURCE_SHA:
        raise Unavailable("UNSUPPORTED_MODEL", "sim.cpp digest mismatch")
    return source.decode()


def _inputs(pool, shifts):
    if type(pool) is not int:
        raise ValueError("expected an integer pool ID")
    expected = pins()
    if pool not in expected:
        raise Unavailable("OUT_OF_SCOPE", "pool outside D2 shift panels")
    root = BASE / "fixtures" if shifts is None else Path(shifts)
    source = _source(root)
    if shifts is None and pool != CASE:
        return source, None, expected[pool]
    if shifts is None:
        ledger = root / f"{pool}.txt"
    else:
        folder = root if pool < 7000000 else root / "confirmation"
        ledger = folder / "ledger" / f"{pool - pool % 8}.txt"
    rows = [row for row in _read(ledger).splitlines(keepends=True)
            if row.startswith(f"{pool} 1 1 ".encode())]
    if len(rows) != 3:
        raise Unavailable("MISSING_EVIDENCE", "expected exactly three census rows")
    digest = sha256(b"".join(rows)).hexdigest()
    if digest != expected[pool] or pool == CASE and digest != CASE_SHA:
        raise Unavailable("PARITY_FAILED", "ledger digest mismatch")
    return source, rows, digest


def _instrument(source):
    # All substitutions apply to one digest-pinned source model. Retain the
    # original census and RNG streams. Replace only the outer experiment driver.
    raw = _read(BASE / "observer.hpp")
    if sha256(raw).hexdigest() != OBSERVER_SHA:
        raise Unavailable("UNSUPPORTED_MODEL", "observer digest mismatch")
    observer = raw.decode()
    source = source.split("\n}\nint main(", 1)[0]
    for needle, change in (
        ("void simulate(", observer + "\nvoid simulate("),
        ("Counts tally;", "Observer log(pop); Counts tally;"),
        ("kids.clear();", "kids.clear(); log.pending=log.lives.size();"),
        ("x.energy+=net;", "log.observe(j,tick+1,x,bit,gather,net); x.energy+=net;"),
        ("++tally.died;", "++tally.died; log.remove(j,tick+1,1);"),
        ("kids.push_back(", "log.birth(j,tick+1,g); kids.push_back("),
        ("pop[slot]=kid;", "log.place(slot,tick+1); pop[slot]=kid;"),
    ):
        if source.count(needle) != 1:
            raise Unavailable("UNSUPPORTED_MODEL", "instrumentation point changed")
        source = source.replace(needle, change)
    return source + """
    log.emit();
}
int main(int argc,char** argv) {
    std::ios::sync_with_stdio(false);
    simulate(std::stoi(argv[1]),1,1);
    return std::cout.flush()?0:1;
}
"""


class _Driver(NamedTuple):
    path: Path
    program_sha256: str
    binary_sha256: str


@contextmanager
def compiled():
    """Build once for a sequence of independent replay calls in this context."""
    program = _instrument(_source(BASE / "fixtures")).encode()
    with TemporaryDirectory(prefix="d2-") as directory:
        path = Path(directory) / "record"
        try:
            subprocess.run(["c++", "-std=c++17", "-O3", "-x", "c++", "-", "-o", path],
                           input=program, check=True, timeout=180, capture_output=True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise Unavailable("REPLAY_FAILED", "check C++17 compiler") from exc
        yield _Driver(path, sha256(program).hexdigest(), sha256(_read(path)).hexdigest())


def replay(pool=CASE, shifts=None, *, binary=None):
    """Return one-based lives only after exact replay of all three complete rows."""
    source, expected, digest = _inputs(pool, shifts)
    program_sha = sha256(_instrument(source).encode()).hexdigest()
    try:
        with compiled() if binary is None else nullcontext(binary) as driver:
            if (not isinstance(driver, _Driver) or driver.program_sha256 != program_sha
                    or sha256(_read(driver.path)).hexdigest() != driver.binary_sha256):
                raise Unavailable("UNSUPPORTED_MODEL", "compiled observer mismatch")
            data = subprocess.run([driver.path, str(pool)], capture_output=True,
                                  check=True, timeout=180).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise Unavailable("REPLAY_FAILED", "check C++17 compiler and runtime") from exc
    stream = BytesIO(data)
    rows = [stream.readline() for _ in range(3)]
    if sha256(b"".join(rows)).hexdigest() != digest or (expected is not None and rows != expected):
        raise Unavailable("PARITY_FAILED", "replay differs from archived census")
    lives = [None]
    lives.extend(Life(*map(int, row.split())) for row in stream)
    final = list(map(int, rows[-1].split()[:13]))
    if (len(lives) != 1 + 256 + final[6]
            or sum(not x.end for x in lives[1:]) != final[5]
            or any(not 0 <= x.slot < 256 or not 0 <= x.parent < i
                   or (i <= 256) != (x.parent == 0) for i, x in enumerate(lives[1:], 1))):
        raise Unavailable("PARITY_FAILED", "reconstructed genealogy inconsistent")
    return lives, dict(pool=pool, rate=1, enabled=1, source_sha256=SOURCE_SHA,
                       ledger_sha256=digest, instrumented_sha256=program_sha,
                       census_index_sha256=INDEX_SHA, raw_rows_checked=expected is not None,
                       census_rows_matched=3, cut=65536, last_tick=final[4], edits=final[12],
                       terminal_population=final[5], births=final[6])
