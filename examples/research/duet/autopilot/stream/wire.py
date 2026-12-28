"""Construct survey wire records, and parse them with the original Python verifier."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import struct

from baseline.engine import HEADER, decode, encode, require, sha
from prospect.build import ROOT, source_id
from prospect.sim import CENSUS, KEYS, read_data, summary
from prospect.survey import checked, counts, tabulate

NATIVE = HEADER[:9] + HEADER[11:]  # SHA-256 values were attached on the Python side.
REPORT = ["seed", *CENSUS, "response_n", "response_d", "forecast", "behavioral",
          "dev_ticks", "dev_decisions", "opening_alive", "ordinary_alive",
          "end", "restricted", "changed", "challenge_ticks", "challenge_decisions"]
VECTOR = struct.Struct("<" + "q" * (len(REPORT) + 2))
META = struct.Struct("<I32s32s")
# Prefix and source SHA-256 are metadata, not copies of the world snapshots.
EMPTY = bytes(32)


@dataclass(frozen=True)
class Packet:
    seed: int
    entered: bool
    ticks: int
    rows: int
    zero_rows: int
    blob: bytes
    digest: bytes
    expected: tuple[int, ...]


def categories(values):
    """Bits for early extinction, two prediction errors, loss and reversal."""
    x = dict(zip(REPORT, values[:len(REPORT)], strict=True))
    if not x["living"]:
        return 1
    won, other = x["end"] > 0, x["restricted"] > 0
    return (2 * (won != x["forecast"]) + 4 * (won != x["behavioral"])
            + 8 * (won and not other) + 16 * (other and not won))


def vector(row, n, zeros):
    return tuple(int(row[k]) if row[k] is not None else -1 for k in REPORT) + (n, zeros)


def packet(d, row):
    start, seed = d["start"], row["seed"]
    c = start["census"]
    live = bool(c["living"])
    # The historical Python archive drops the constant observer prefix in development.
    # It is seed,-1,0,0,0,0,0,0,0 in prospect/native.cpp and opening/long.cpp.
    first = [str(seed), "-1", *(["0"] * 7)]
    lines = [",".join([*first, *(r[k] for k in KEYS[1:])]) for r in start["development"]]
    lines += [",".join(["CENSUS", *(str(c[k]) for k in CENSUS)]), "READY" if live else "EXTINCT"]
    challenge = [r for arm in d["branches"] for r in arm["rows"]]
    lines += [",".join(r[k] for k in NATIVE) for r in challenge]
    windows = start["development"] + challenge
    zeros = sum(int(r["ticks"]) == 0 for r in windows)
    wire = ("\n".join(lines)+"\n").encode("ascii")
    blob = META.pack(seed, bytes.fromhex(row["prefix"]), bytes.fromhex(row["source"])) + wire
    return Packet(seed, live, row["dev_ticks"] + row["challenge_ticks"], len(windows), zeros,
                  blob, sha256(blob).digest(), vector(row, len(windows), zeros))


def reference(blob):
    """Rebuild a complete survey object and call the existing Python checks."""
    seed, prefix, source = META.unpack_from(blob)
    lines = blob[META.size:].decode("ascii").splitlines()
    require(len(lines) in (26, 34), "missing rows")
    tag, *counts_ = lines[24].split(",")
    c = dict(zip(CENSUS, map(int, counts_), strict=True))
    live = bool(c["living"])
    require(tag == "CENSUS" and lines[25] == ("READY" if live else "EXTINCT")
            and len(lines) == 26 + 8 * live and live == (source != EMPTY), "bad census envelope")
    start = dict(seed=seed, prefix=prefix.hex(), source_sha256=source.hex() if live else "", census=c)
    tape = []
    for line in lines[:24]:
        require(line.startswith(f"{seed},-1,0,0,0,0,0,0,0,"), "bad development prefix")
        r = decode(line, start)
        tape.append({k:r[k] for k in KEYS})
    start.update(development=tape, development_sha256=sha(encode(tape)))
    arms = []
    if live:
        for i, m in enumerate((0, 8)):
            rows = [decode(s, start) for s in lines[26+4*i:30+4*i]]
            arms.append(dict(seed=seed, field=seed, mode=m, rows=rows))
    data = dict(start=start, pre_challenge=summary(start), branches=arms)
    report = checked(data, seed)
    windows = tape + [r for arm in arms for r in arm["rows"]]
    return report, vector(report, len(windows), sum(int(r["ticks"]) == 0 for r in windows))


def load(paths, *, roundtrip=True):
    """Audit the original compressed survey and prepare native-format messages outside timing."""
    packets, sources = [], []
    seen = set()
    for path in paths:
        path = Path(path)
        plan = json.loads((path/"plan.json").read_text())
        require(plan["source"] == source_id(), "native source mismatch")
        seeds = [plan["start"] + i*plan["multiplier"] for i in range(plan["first"],plan["first"]+plan["n"])]
        require(not seen.intersection(seeds), "source cohorts overlap")
        seen.update(seeds)
        require({f.name for f in (path/"data").glob("*.z")} == {f"{s}.z" for s in seeds}, "missing records")
        rows = []
        for seed in seeds:
            d = read_data(path/"data"/f"{seed}.z")
            row = checked(d, seed)
            item = packet(d, row)
            if roundtrip:
                require(reference(item.blob) == (row, item.expected), "wire roundtrip disagreement")
            packets.append(item)
            rows.append(row)
        require(tabulate(rows) == (path/"origins.csv").read_bytes(), "origin table drift")
        require(counts(rows) == json.loads((path/"summary.json").read_text()), "summary drift")
        sources.append(dict(first=plan["first"], n=plan["n"], origins_sha256=sha(tabulate(rows)),
                            source=plan["source"], totals=counts(rows)))
    require(packets, "no data")
    return packets, sources


def describe(packets):
    return dict(starts=len(packets), entrants=sum(p.entered for p in packets),
                rows=sum(p.rows for p in packets), zero_tick_rows=sum(p.zero_rows for p in packets),
                world_ticks=sum(p.ticks for p in packets), bytes=sum(len(p.blob) for p in packets),
                max_bytes=max(len(p.blob) for p in packets),
                alerts={k:sum(bool(categories(p.expected)&bit) for p in packets)
                        for bit,k in [(1,"early"),(2,"forecast_error"),(4,"behavioral_error"),
                                      (8,"sensitivity"),(16,"reversal")]},
                wire_digest=sha(b"".join(p.digest for p in packets)),
                output_digest=sha(b"".join(VECTOR.pack(*p.expected) for p in packets)))
