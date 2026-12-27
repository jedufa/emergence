"""Audit original-field IR propagation from a fresh unmarked host recording."""
from collections import Counter
import csv
from dataclasses import dataclass
from functools import reduce
from hashlib import sha256
import json
from operator import xor
from pathlib import Path
from struct import unpack
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.filters import analyze as a
from examples.research.duet.experience.opening import run as build, follow
from examples.research.duet.experience.origin_link import run as setup, trace as t
from examples.research.duet.experience.origin_link.trace import require

SEED = 4082144908
ENTRY = "abd39bf5f4a7ebd30e2951685c7ebb69e1ffbac1539fd6e517c56326fcdd6c94"
PREFIX = "207b3a5dd60407c3d0a180b0d3e35d7abe33cce5bb725d2d82ded000305da924"
INTERVAL = {("input", 2), ("edge", 2, 0)}
REVERSE = {("motor", 1, i) for i in range(7)}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def generate(root):
    root.mkdir(parents=True)
    lines = []
    with (HERE.parent/"data/doses.csv").open(newline="") as src:
        for row in csv.DictReader(src):
            if row["mode"] == "IR":
                for edit in row["changes"].split():
                    lines.append(row["uid"]+" "+edit.replace(".", " "))
    with tempfile.TemporaryDirectory() as work:
        exe = build.build(Path(work), "alt", HERE/"observe.cpp", customize=setup.customize)
        with (root/"windows").open("x") as out, (root/"lengths").open("x") as err:
            subprocess.run([exe], input="\n".join(lines)+"\n", text=True, check=True,
                           cwd=root, stdout=out, stderr=err)


@dataclass
class Strand:
    genome: t.Material
    start: tuple
    steps: int
    original: frozenset
    retained: frozenset

    def wire(self):
        return self.genome.n, tuple(self.genome.values[k] for k in t.layout(self.genome.n))

    def linked(self):
        return bool(self.retained & INTERVAL and self.retained & REVERSE)


def initialize(path):
    require(digest(path) == ENTRY, "source failed")
    live = {}
    for uid, (pair, state, age, history) in a.census(path.read_bytes(), 57600, 512).items():
        strands = []
        for n, v in pair:
            strands.append(t.Material(n, dict(zip(t.layout(n), v, strict=True)), {}))
        g = t.express(strands)
        require(t.reconstruct(g, len(state), history) == state, "unmodified hidden values")
        units = a.unroll(g, len(state), history)
        gap = any(u.gain and u.oriented == a.GAP for u in units)
        companion = any(u.gain and u.oriented == a.reverse(a.RISE) for u in units)
        copies = []
        for side, material in enumerate(strands):
            changes = set()
            for loc, old in material.values.items():
                new = old
                if gap and loc in INTERVAL:
                    new = 0
                elif gap and companion and loc in REVERSE:
                    new = -old
                if old != new:
                    material.values[loc] = new
                    changes.add(loc)
            # trace.update uses tag only for ordinary nonzero gene ancestry.
            # Edited zeros are retained separately in our physical site set.
            material.tag = {k: (uid, side) for k, v in material.values.items() if v}
            marked = frozenset(changes)
            copies.append(Strand(material, (uid, side), 0, marked, marked))
        live[uid] = 57600-age, copies
    return live


def offspring(tape, tick, child, parents, live, counts):
    require(unpack("<Q", tape.read(8))[0] == child, "different birth order")
    require(child not in live and 0 < parents[0] < parents[1] < child, "bad identities")
    bits = reduce(xor, t.draws(t.key(tick), 0x71cf02, child))
    copies = []
    for side, parent in enumerate(parents):
        born, pair = live[parent]
        require(born <= tick, "parent not yet born")
        old = pair[(bits >> side) & 1]
        new, _ = t.update(old.genome, tick, child, side)
        keep = frozenset(k for k in old.retained if new.values.get(k) == old.genome.values[k])
        dropped = old.retained - keep
        counts["passed"] += len(keep)
        counts["lost"] += len(dropped)
        counts["truncated"] += sum(k not in new.values for k in dropped)
        copy = Strand(new, old.start, old.steps+1, old.original, keep)
        n, = unpack("<i", tape.read(4))
        require(n == new.n, "child width mismatch")
        length = len(t.layout(n))
        require(copy.wire() == (n, unpack(f"<{length}b", tape.read(length))), "child alleles differ")
        counts["bases"] += length
        copies.append(copy)
    live[child] = (tick+1, copies)
    counts["newborns"] += 1


def census(path, live, part, counts):
    step = 57600 + part*3600
    census = a.census(path.read_bytes(), step, len(live))
    require(live.keys() == census.keys(), "wrong survival set")
    sources = Counter()
    for uid, (pair, state, age, history) in census.items():
        born, copies = live[uid]
        require(born+age == step and [s.wire() for s in copies] == pair, "boundary genome or age")
        g = t.express([s.genome for s in copies])
        units = a.unroll(g, len(state), history)
        require(tuple(u.actual for u in units) == state, "boundary hidden values")
        pattern = (len(units) >= 3 and units[1].gain != 0 and units[2].gain != 0
                   and units[1].oriented == a.RISE and units[2].oriented == a.OLDER)
        linked = [s for s in copies if s.linked()]
        complete = any(s.retained == s.original for s in linked)
        counts["marked"] += any(s.retained for s in copies)
        counts["sites"] += sum(len(s.retained) for s in copies)
        counts["linked"] += bool(linked)
        counts["complete"] += complete
        counts["pattern"] += pattern
        counts["overlap"] += bool(linked) and pattern
        counts["full_and_pattern"] += complete and pattern
        strong = [s for s in linked if INTERVAL <= s.retained and ("motor", 1, 5) in s.retained]
        counts["strong_and_pattern"] += bool(strong) and pattern
        counts["two_strong_and_pattern"] += len(strong) == 2 and pattern
        for strand in linked:
            require(not part or strand.steps > 0, "old strand at follow-up")
            sources[strand.start] += 1
            counts["longest"] = max(counts["longest"], strand.steps)
    counts["origins"] = len(sources)
    counts["live"] = len(live)
    return {f"{uid}.{side}": n for (uid, side), n in sorted(sources.items())}


def rows(path):
    with path.open(newline="") as src:
        return list(csv.reader(src))


def verify(root):
    data = HERE.parent/"data"
    require(digest(root/"prefix") == PREFIX, "opening digest")
    source = rows(data/"development.csv")
    windows = rows(data/"windows.csv")
    require(source[0] == follow.HEADER and windows[0] == ["field", "mode", *follow.HEADER], "header")
    trial = [str(SEED), "IR"]
    selected = source[1:]+[r[2:] for r in windows[1:] if r[:2] == trial]
    require(len(selected) == 28 and selected == [[PREFIX, *r] for r in rows(root/"windows")],
            "different development or challenge")
    traces = rows(data/"traces.csv")
    labels = "live marked linked complete pattern overlap longest origins sites newborns passed lost restored".split()
    require(traces[0] == ["field", "mode", "part", *labels], "trace labels")
    expected = [r for r in traces[1:] if r[:2] == trial]
    live = initialize(root/"source")
    initial = {s.start: s for _, pair in live.values() for s in pair}
    raw = t.snapshot((root/"source").read_bytes())
    observations, supplemental = [], []
    tape = iter(t.EVENT.iter_unpack((root/"events").read_bytes()))
    event = next(tape, None)
    last = 57599
    with (root/"offspring").open("rb") as children, patch.object(t, "SEED", SEED):
        for part in range(5):
            c = Counter()
            while event and event[0] < 57600 + 3600*part:
                tick, _, uid, x, y, kind, _, _, _ = event
                require(57600 <= tick and last <= tick, "event order")
                if kind == 1:
                    live.pop(uid)
                    c["deaths"] += 1
                else:
                    require(kind == 2, "wrong event kind")
                    offspring(children, tick, uid, (x, y), live, c)
                last = tick
                event = next(tape, None)
            sources = census(root/f"census{part}", live, part, c)
            observations.append([*trial, str(part), *(str(c[k]) for k in labels)])
            supplemental.append(dict(part=part, deaths=c["deaths"], bases=c["bases"],
                                     dropped_by_truncation=c["truncated"],
                                     complete_and_expressed=c["full_and_pattern"],
                                     both_interval_sites_and_gather_and_pattern=c["strong_and_pattern"],
                                     on_both_strands_and_pattern=c["two_strong_and_pattern"],
                                     linked_copies_by_entry_strand=sources if part else None))
        require(event is None and not children.read(1), "trailing events or births")
    require(observations == expected, "different propagation census")
    founders = {s.start for _, pair in live.values() for s in pair if s.linked()}
    prior = {raw[u][0][h] for u, h in founders}
    edited = {initial[k].wire() for k in founders}
    comparison = dict(distinct_original_strands=len(prior), distinct_edited_strands=len(edited),
                      entry_copies_of_original_sequences=sum(pair[h] in prior for pair, *_ in raw.values()
                                                            for h in (0, 1)),
                      entry_copies_of_edited_sequences=sum(s.wire() in edited for s in initial.values()),
                      terminal_exact_copies_of_edited_sequences=sum(s.wire() in edited for _, pair in live.values()
                                                                    for s in pair),
                      originally_changed={f"{uid}.{side}": sorted(map(t.label, initial[uid, side].original))
                                          for uid, side in sorted(founders)})
    return dict(seed=SEED, field=SEED, mode="IR", columns=traces[0], records=observations,
                sequence_comparison=comparison,
                independent_counts=supplemental,
                files={p.name: digest(p) for p in sorted(root.iterdir()) if p.is_file()})


def main():
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, help="retain the fresh recording in a new directory")
    mode.add_argument("--check", type=Path, help="read an existing recording without a new simulation")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as work:
        root = args.check or args.out or Path(work)/"raw"
        if not args.check:
            generate(root)
        result = verify(root)
        require(result == json.loads((HERE/"receipt.json").read_text()), "receipt mismatch")
        print("Original-field IR verified,", sum(r["bases"] for r in result["independent_counts"]),
              "birth alleles checked")


if __name__ == "__main__":
    main()
