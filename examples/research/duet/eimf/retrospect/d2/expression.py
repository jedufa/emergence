"""Independent paired-state check of every accepted edit under two food grammars."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import subprocess

from . import census
from .replay import BASE, _instrument, _source, _read, pins, Unavailable
from ...records import digest, integer, require


HEADER = "b8e7defa823a1075671360a3eaf5413b5658cfdab6c49f8bbc7fbcff7c940c36"
KEYS = ("equivalent", "free_only", "displaced_at_birth", "too_few_turns", "no_change_observed",
        "took_good", "refused_bad", "missed_good", "took_bad")
COLUMNS = ("edits", "consulted", "families_retained", "continuous_carriers",
           "entrants_at_cutoff", "displaced_at_birth")


def _program():
    source = _instrument(_source(BASE / "fixtures"))
    header = _read(BASE / "expression.hpp")
    census._check(sha256(header).hexdigest() == HEADER, "expression header digest mismatch")
    for needle, patch in (
        ("int shadow=0;", "int shadow=0,delta=0;"),
        ("if (different) self.first_difference=tick;", """
        if (different) {
            self.first_difference=tick;
            int other=gather?-1:(cell.sign==bit%3-1?6:-10);
            self.delta=net-other;
        }"""),
        ("void simulate(", header.decode("ascii") + "\nvoid simulate("),
        ("    log.emit();", "    expression::count(log,live,tally);"),
    ):
        census._check(source.count(needle) == 1, "expression instrumentation point changed")
        source = source.replace(needle, patch)
    return source.encode()


def _decode(pool, data, expected):
    lines = data.splitlines(keepends=True)
    census._check(len(lines) == 3+len(KEYS) and
                  sha256(b"".join(lines[:3])).hexdigest() == expected[pool], "census mismatch")
    rows = {}
    for key, line in zip(KEYS, lines[3:]):
        values = list(map(int, line.split()))
        require(len(values) == len(COLUMNS) and min(values) >= 0, "malformed expression counts")
        n, read, keep, copies, end, zero = values
        require(read+zero <= n and keep <= copies and keep+zero <= n and end+zero <= n,
                "invalid count")
        require((not keep and not copies) if key == "equivalent" else end <= keep,
                "invalid family count")
        if key == "displaced_at_birth":
            require(n == zero, "missing displacement")
        if key in KEYS[5:]:
            require(read == n and zero == 0, "choice without access")
        rows[key] = dict(zip(COLUMNS, values))
    last = list(map(int, lines[2].split()[:13]))
    require(sum(v["edits"] for v in rows.values()) == last[12], "missing edit")
    return dict(pool=pool, births=last[6], edits=last[12], groups=rows)


def _summary(origins):
    rows = {k: {col: sum(r["groups"][k][col] for r in origins) for col in COLUMNS} for k in KEYS}
    for key, row in rows.items():
        row["origins"] = sum(bool(r["groups"][key]["edits"]) for r in origins)
        if key == "equivalent":
            # An equivalent edit is not a new family, so no cutoff count applies.
            del row["families_retained"], row["continuous_carriers"]
    return dict(assigned=len(origins), births=sum(r["births"] for r in origins),
                edits=sum(r["edits"] for r in origins),
                gains=sum(rows[k]["edits"] for k in KEYS[1:]),
                changed=sum(rows[k]["edits"] for k in KEYS[5:]),
                retained=sum(rows[k]["families_retained"] for k in KEYS[1:]),
                groups=rows)


def edge_digest(origins):
    """Same ordered origin totals as the independent canonical graph census."""
    def row(r):
        total = _summary([r])
        groups = [r["groups"][key] for key in KEYS[1:]]
        return [r["pool"], r["births"], r["edits"], total["gains"],
                sum(g["consulted"] for g in groups), total["changed"],
                sum(g["displaced_at_birth"] for g in groups), total["retained"]]

    return digest([row(r) for r in origins])


def build(start=None, count=None, *, jobs=1, details=False):
    """Compare every mutated parent edge. Never admit a partial panel."""
    pools = census._pools(start, count)
    integer(jobs, 1, 8)
    try:
        expected = pins()
        program = _program()
        with census._compiled(program) as (binary, stamp), ThreadPoolExecutor(jobs) as workers:
            def read_one(pool):
                census._check(sha256(_read(binary)).digest() == stamp, "compiled expression mismatch")
                data = subprocess.run([binary, str(pool)], capture_output=True,
                                      timeout=180, check=True).stdout
                try:
                    return _decode(pool, data, expected)
                except ValueError as exc:
                    raise Unavailable("PARITY_FAILED", "invalid expression data") from exc

            origins = list(workers.map(read_one, pools))
        results = []
        for lo, hi in census.PANELS:
            group = [r for r in origins if lo <= r["pool"] < hi]
            if group:
                results.append(dict(start=group[0]["pool"], **_summary(group)))
        report = dict(status="COMPLETE", scope="four_row_parent_edge",
                      rows_matched=3*len(origins), program_sha256=sha256(program).hexdigest(),
                      origins_sha256=digest(origins), edge_sha256=edge_digest(origins),
                      totals=_summary(origins), panels=results)
        if details:
            report["origins"] = origins
        return report
    except Unavailable as exc:
        return dict(status="UNKNOWN", reason=exc.args[0])
    except (OSError, subprocess.SubprocessError):
        return dict(status="UNKNOWN", reason="UNAVAILABLE_INPUT_OR_CXX17")
