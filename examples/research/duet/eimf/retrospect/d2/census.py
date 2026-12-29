"""Complete, CPU-only census of free-domain action rules in four-row D2.

One verified compressed checkpoint per origin, keyed by the exact historical
simulator, observer, rule compiler and original census. Caches are for local
restart only. Use a new directory to reproduce a result independently.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from pathlib import Path
import os
import struct
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
import zlib

from ...records import digest, encode, integer, require
from .replay import (BASE, INDEX_SHA, OBSERVER_SHA, SOURCE_SHA, Unavailable,
                     _instrument, _read, _source, pins as census_pins)

HEADER_SHA = "f388911b1357aad5904a3ab7c146cedb94eb44f5a6eb1ac8228f7a036e838d05"
PANELS = ((6000000, 6000512), (7000000, 7001024))
COUNTS = struct.Struct("<Q12I")
MAX_BYTES = 48 * 1024 * 1024


def _pools(start, count):
    if start is None and count is None:
        return [i for lo, hi in PANELS for i in range(lo, hi)]
    require(type(start) is int and type(count) is int and count > 0 and
            any(lo <= start < start+count <= stop for lo, stop in PANELS),
            "select a nonempty interval in one panel or omit both start and count")
    return list(range(start, start+count))


def _check(ok, message):
    if not ok:
        raise Unavailable("PARITY_FAILED", message)


def _program():
    source = _instrument(_source(BASE / "fixtures"))
    header = _read(BASE / "census.hpp")
    _check(sha256(header).hexdigest() == HEADER_SHA, "census header digest mismatch")
    for needle, change in (
        ("void simulate(", header.decode("ascii") + "\nvoid simulate("),
        ("    log.emit();", "    census::scan(log,live,tally);"),
        ("int main(int argc,char** argv) {", "int main(int argc,char** argv) { if (argc != 2) return 1;"),
    ):
        _check(source.count(needle) == 1, "census instrumentation point changed")
        source = source.replace(needle, change)
    return source.encode()


@contextmanager
def _compiled(program):
    with TemporaryDirectory(prefix="d2-scan-") as directory:
        path = Path(directory) / "scan"
        try:
            subprocess.run(["c++", "-std=c++17", "-O3", "-x", "c++", "-", "-o", path],
                           input=program, check=True, timeout=180, capture_output=True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise Unavailable("REPLAY_FAILED", "check C++17 compiler") from exc
        yield path, sha256(_read(path)).digest()


def _write(path, data):
    # Publish finished records without replacing existing files on a retry.
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(data)
            handle.close()
            os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _plan(work, program):
    plan = dict(format="d2.census.free.v1", source_sha256=SOURCE_SHA,
                observer_sha256=OBSERVER_SHA, header_sha256=HEADER_SHA,
                census_index_sha256=INDEX_SHA, program_sha256=sha256(program).hexdigest())
    data = encode(plan)
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    file = work / "plan.json"
    if not file.exists():
        require(not any(work.iterdir()), "use a dedicated empty checkpoint directory")
        _write(file, data)
    _check(file.is_file() and not file.is_symlink() and file.stat().st_size == len(data)
           and _read(file) == data, "wrong census checkpoint plan")
    return plan


def _raw(path, pool, seed, binary):
    token = seed + struct.pack("<I", pool)
    if path.exists():
        _check(path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_BYTES,
               "bad census checkpoint file")
        data = _read(path)
        try:
            decoder = zlib.decompressobj()
            raw = decoder.decompress(data[32:], MAX_BYTES)
            _check(decoder.eof and not decoder.unused_data and
                   sha256(token + raw).digest() == data[:32], "bad census checkpoint digest")
        except zlib.error as exc:
            raise Unavailable("PARITY_FAILED", "corrupt census checkpoint") from exc
        return raw, data, False
    _check(binary is not None, "checkpoint disappeared during replay")
    exe, digest = binary
    _check(sha256(_read(exe)).digest() == digest, "compiled census mismatch")
    try:
        raw = subprocess.run([exe, str(pool)], capture_output=True, check=True, timeout=180).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise Unavailable("REPLAY_FAILED", f"check runtime for pool {pool}") from exc
    _check(len(raw) <= MAX_BYTES, "oversize census output")
    return raw, sha256(token + raw).digest() + zlib.compress(raw, 1), True


def _prefix(raw, pool, expected):
    parts = raw.split(b"\n", 3)
    _check(len(parts) == 4 and sha256(b"\n".join(parts[:3]) + b"\n").hexdigest() == expected,
           f"census rows differ for pool {pool}")
    final = list(map(int, parts[2].split()[:16]))
    _check(final[:4] == [pool, 1, 1, 65536] and len(parts[3]) >= 8, "wrong census scope")
    words, graphs = struct.unpack_from("<II", parts[3])
    _check(0 < graphs <= words <= 256 + final[6], "inconsistent census multiplicities")
    return dict(pool=pool, tick=final[4], terminal=final[5], births=final[6], decisions=final[9],
                edits=final[12], words=words, graphs=graphs, raw_sha256=sha256(raw).hexdigest(),
                draw=parts[2].split()[17].decode() if final[5] else None)


def _prepare(work, pools, jobs):
    pins = census_pins()
    program = _program()
    plan = _plan(work, program)
    seed = sha256(encode(plan)).digest()
    paths = [work / f"{pool}.d2z" for pool in pools]

    def collect(pool, path):
        raw, data, new = _raw(path, pool, seed, binary)
        evidence = _prefix(raw, pool, pins[pool])
        if new:
            _write(path, data)
        return evidence, path, sha256(data).digest()

    missing = any(not path.exists() for path in paths)
    with _compiled(program) if missing else nullcontext(None) as binary:
        with ThreadPoolExecutor(max_workers=jobs) as workers:
            return plan, list(workers.map(collect, pools, paths))


def _chunks(data):
    """Expand only a small window of each origin during the k-way merge."""
    decoder = zlib.decompressobj()
    for pos in range(32, len(data), 2048):
        yield decoder.decompress(data[pos:pos+2048])


def _records(data):
    # All bytes were already verified by _raw and _prefix. Skip census rows
    # without keeping a separate file descriptor or full raw table per origin.
    chunks = iter(_chunks(data))
    header = b""
    for chunk in chunks:
        header += chunk
        if header.count(b"\n") >= 3:
            break
    rest = header.split(b"\n", 3)[3]
    del header
    while len(rest) < 8:
        rest += next(chunks)
    rest = rest[8:]
    while True:
        pos = 0
        while pos < len(rest):
            size = rest[pos]
            end = pos + 1 + size
            if end + COUNTS.size > len(rest):
                break
            yield rest[pos+1:end], COUNTS.unpack_from(rest, end)
            pos = end + COUNTS.size
        chunk = next(chunks, None)
        if chunk is None:
            _check(pos == len(rest), "trailing census bytes")
            return
        rest = rest[pos:] + chunk


def _rows(evidence, path, digest):
    data = _read(path)
    _check(sha256(data).digest() == digest, "census checkpoint changed during merge")
    pool = evidence["pool"]
    people = founders = terminal = retained = kin_only = zero = read = changed = gains = graphs = 0
    novel = first_zero = rescued = 0
    previous = b""
    for graph, row in _records(data):
        word, n, g, t, r, k, z, seen, different, f, serial, tick, flags = row
        _check(previous < graph and 10 <= len(graph) <= 40 and len(graph) % 5 == 0 and
               word < 2**60 and 0 < g+f <= n and r+k+z <= g and r <= t <= n and
               different <= seen <= g-z and flags < 32 and
               (256 < serial <= evidence["births"]+256 and 0 < tick <= evidence["tick"]
                if g else serial == tick == flags == 0), "invalid census rule row")
        previous = graph
        people += n
        founders += f
        terminal += t
        retained += r
        kin_only += k
        zero += z
        read += seen
        changed += different
        gains += g
        graphs += 1
        if not f:
            novel += 1
            _check(bool(t) == bool(r), "cutoff rule lacks a continuous family")
            if flags & 4:
                _check(z and flags == 4, "inconsistent zero-turn record")
                first_zero += 1
                rescued += int(bool(t))
        yield graph, pool, row
    _check(graphs == evidence["graphs"] and people == evidence["births"] + 256 and
           founders == 256 and terminal == evidence["terminal"] and gains <= evidence["edits"],
           "inconsistent census totals")
    evidence.update(gains=gains, retained=retained, kin_only=kin_only, gone=gains-retained-kin_only,
                    birth=zero, first_read=read, different_action=changed, lost=gains-retained,
                    novel_rules=novel, novel_first_zero=first_zero, novel_first_zero_at_cutoff=rescued)


def build(start=None, count=None, *, jobs=1, limit=5, work=None):
    """Scan both panels by default. Never report a partial scan as a census."""
    from .reduction import summarize
    pools = _pools(start, count)
    integer(jobs, 1, 8)
    integer(limit, 0, 100)
    try:
        use = TemporaryDirectory(prefix="d2-pools-") if work is None else nullcontext(work)
        with use as directory:
            plan, checkpoints = _prepare(Path(directory), pools, jobs)
            origins = [e for e, _, _ in checkpoints]
            tables = digest(origins)
            result = summarize([_rows(*entry) for entry in checkpoints], origins, limit)
            fields = ("pool", "births", "edits", "gains", "first_read", "different_action",
                      "birth", "retained")
            return dict(status="COMPLETE", domain="free", plan=plan, assigned=len(pools),
                        edge_sha256=digest([[e[k] for k in fields] for e in origins]),
                        census_rows_matched=3*len(pools), raw_tables_sha256=tables, **result)
    except Unavailable as exc:
        return dict(status="UNKNOWN", assigned=len(pools), reason=exc.args[0], detail=exc.args[1])
    except OSError:
        return dict(status="UNKNOWN", assigned=len(pools), reason="IO_FAILED",
                    detail="check the checkpoint directory and available storage")
