"""Decode live cells from little-endian delay snapshots independently of the CPU replay."""
from functools import lru_cache
from hashlib import sha256
import struct

STATE_BYTES = 265472
STRAND = 90  # six rows, L(n) = n * (n + 9)
ADDRESSES = (0, 10, 22, 36, 52, 70, 90)


def check(ok, label):
    if not ok:
        raise ValueError(label)


class Reader:
    def __init__(self, data, offset=0):
        self.data = data
        self.pos = offset

    def take(self, form):
        spec = struct.Struct("<"+form)
        check(self.pos+spec.size<=len(self.data), "truncated record")
        values = spec.unpack_from(self.data, self.pos)
        self.pos += spec.size
        return values

    def done(self):
        check(self.pos==len(self.data), "trailing bytes")


def split(memory_bytes, active_counts):
    """Split an archived entry + branch memory file using its live counts."""
    reader = Reader(memory_bytes)
    result = []
    for count in active_counts:
        check(0<=count<=512, "invalid population")
        start = reader.pos
        for _ in range(count):
            _, age = reader.take("Qi")
            check(age>=0, "negative age")
            reader.pos += 8*min(age,18) + 10*STRAND
        result.append(memory_bytes[start:reader.pos])
    reader.done()
    return result


def reconstruct(genes, clocks, history, intake, enabled):
    """Look backwards from each stored node and pending transmission."""
    width = ADDRESSES.index(max(map(len,genes)))
    sources = {}
    pending = [0]*(2*STRAND)

    def wire(k, target):
        weights = [g[k] if k<len(g) else 0 for g in genes]
        weight = (sum(weights)>0) - (sum(weights)<0)
        if not weight:
            return
        delay = max(c[k] for c,w in zip(clocks,weights) if w*weight>0)
        sources.setdefault(target, []).append((k, weight, delay))

    for i,base in enumerate(ADDRESSES[:width]):
        wire(base,i)
        if intake:
            wire(base+1,i)
        for j in range(i):
            wire(base+9+2*j,i)

    def transmit(i, site, age):
        slot = site-ADDRESSES[i]
        if slot<2:
            return history[age-1][slot] if age<=len(history) else 0
        return cell((slot-9)//2, age+1)

    @lru_cache(None)
    def cell(i, age):
        if age>len(history):
            return 0
        x = sum(w*transmit(i,k,age+(d if enabled else 0)) for k,w,d in sources.get(i,()))
        return max(-1023,min(1023,x))

    states = tuple(cell(i,1) for i in range(width))
    for i, wires in sources.items():
        for k,_,d in wires:
            for j in range(d):
                pending[2*k+j] = transmit(i,k,j+1)
    return states, tuple(pending)


def verify(state_bytes, memory_bytes, *, tick, active, births, intake=True, enabled=True, observe=None):
    """Check one entry or endpoint. Births are cumulative from initialization."""
    state = Reader(state_bytes)
    header = state.take("18Q")
    check((header[1],header[3],header[15])==(tick,active,births), "snapshot header")
    check(header[2]==257+births and active+header[16]==256+births, "population accounting")
    energy = Reader(state_bytes,24768).take("512h")
    ages = Reader(state_bytes,26816).take("512H")
    live = int.from_bytes(state_bytes[31936:32000], "little")
    check(live.bit_count()==active, "live count")
    ids = Reader(state_bytes,32000).take("512Q")
    state.pos = STATE_BYTES
    memory = Reader(memory_bytes)
    total = 0
    seen = set()
    for j in range(512):
        if not (live>>j)&1:
            continue
        agent, age = memory.take("Qi")
        check(agent==ids[j] and 0<agent<header[2] and agent not in seen, "live identity")
        check(0<=age<=tick and ages[j]==min(age,65535), "native age")
        seen.add(agent)
        history = [memory.take("ii") for _ in range(min(age,18))]
        if age:
            check(energy[j]==history[0][0], "native balance")
        elif agent>256:
            check(energy[j]==30, "newborn balance")
        clocks = [memory.take("90B") for _ in range(2)]
        queues = memory.take("180i")
        genes = []
        for clock in clocks:
            size, = state.take("i")
            check(0<=size<=6, "strand size")
            bases = state.take(str(ADDRESSES[size])+"b")
            check(all(-3<=v<=3 for v in bases) and max(clock)<=2, "allele range")
            genes.append(bases)
        state.take("4i")  # two silent pairs
        cells, pending = reconstruct(genes, clocks, history, intake, enabled)
        check(state.take(str(len(cells))+"i")==cells, "hidden state mismatch")
        check(queues==pending, "queued transmission mismatch")
        total += len(cells)
        check(state.take("i")==(age,), "trace age")
        for x,_ in history[:6]:
            check(state.take("i")==(x,), "energy history")
        for _,aux in history[:2]:
            _, amount = state.take("ii")
            check(aux==(amount if intake else 0), "harvest history")
        if observe is not None:
            observe(agent, tuple(genes), tuple(clocks), tuple(history), cells)
    state.done()
    memory.done()
    return total


def case(path, parent, rows):
    """Check all private binary receipts for one history in native branch order."""
    def file(name, digest):
        data = (path/name).read_bytes()
        check(sha256(data).hexdigest()==digest, name+" changed")
        return data

    source = file("frame.entry",parent["entry_sha256"])
    memory = file("frame.memory",parent["memory_sha256"])
    file("frame", parent["prefix_sha256"])
    blocks = split(memory, [parent["active"], *(r["active"] for r in rows[:5])])
    config = dict(intake=parent["sensor"]=="intake", enabled=parent["arm"]=="delay")
    total = verify(source, blocks[0], tick=parent["ticks"], active=parent["active"],
                   births=parent["births"], **config)
    check(total==parent["width"], "original width")
    agents = parent["active"]
    for i, row in enumerate(rows):
        state = file(f"frame.{i}", row["state_sha256"])
        data = file(f"frame.{i}.memory", row["memory_sha256"])
        if i<5:
            check(blocks[i+1]==data, "combined memory discrepancy")
        check(state[136:144]==source[136:144], "challenge mutation count")
        total += verify(state, data, tick=parent["ticks"]+row["ticks"], active=row["active"],
                        births=parent["births"]+row["births"], **config)
        agents += row["active"]
    return dict(snapshots=1+len(rows), agents=agents, cells=total)


def readings(folder):
    """Verify completed readings runs while their private binary files are available."""
    from examples.research.duet.experience.duplication.delay.matched.readings import audit, run

    audit.verify(folder)
    parents = run.cases()
    rows = audit.read(folder/"main.csv", parents)
    report = {}
    for mode in run.study.MODES:
        totals = dict(snapshots=0, agents=0, cells=0)
        for i, parent in enumerate(parents):
            path = folder/("work-"+mode)/str(parent["seed"])
            ordered = [rows[16*i+run.instrument.GRID.index(p)] for p in run.instrument.BRANCHES]
            result = case(path, parent, ordered)
            for k, v in result.items():
                totals[k] += v
        report[mode] = totals
    check(report["main"]==report["alt"], "discrepant counts")
    return report


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    import sys

    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[8]))
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    print(json.dumps(readings(cli.parse_args().folder), sort_keys=True))
