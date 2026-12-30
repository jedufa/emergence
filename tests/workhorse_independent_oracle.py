"""Small independent Workhorse revision 5 simulation, for differential tests.

One world, K=1, no forced device fixture, no capability-disable mask. The
Python model uses objects, ordered lists and whole-tick snapshots. It imports
the project's standard counter generator and wire layout, without loading
the CUDA source, dispatch implementation, control resolver or C++ helpers.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct

from engine.tw_rngv2.philox import philox4x32_10
from engine.perf.cuda_full_evolution_v2.workhorse.layout import workhorse_layout_v2


_EMPTY = (1 << 32) - 1
_MASK = (1 << 64) - 1


def _mix(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK
    for shift, scale in [(30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)]:
        x = ((x ^ (x >> shift)) * scale) & _MASK
    return x ^ (x >> 31)


def _words(x: int) -> tuple[int, int]:
    return x & _EMPTY, x >> 32


def _uniform(stream: int, tick: int, domain: int, subject: int, op: int, draw: int):
    key = _words(_mix(tick ^ stream))
    address = domain ^ _mix(draw ^ _mix(op))
    return philox4x32_10((*_words(subject), *_words(address)), key)[0]


def ordinary_mutation(uid: int, seed: int, tick: int, child: int, threshold: int):
    stream = _mix(uid ^ _mix(seed ^ _mix(5 << 32)))
    gate = _uniform(stream, tick, 0x43, child, 0, 0)
    return gate // 65536 % 32 if gate % 65536 < threshold else None


@dataclass
class Agent:
    slot: int
    uid: int
    position: int
    chromosomes: tuple[bytes, bytes]
    energy: int
    birth_tick: int
    parent_a: int = 0
    parent_b: int = 0
    health: int = 256
    age: int = 0
    alive: bool = True

    @property
    def expression(self) -> bytes:
        return bytes((a + b) // 2 for a, b in zip(*self.chromosomes, strict=True))

    def event(self, tick: int) -> bytes:
        kind = 2 if self.alive else 1
        return struct.pack(
            "<5QIHBB", tick, (kind << 48) | self.slot, self.uid, self.parent_a,
            self.parent_b, self.position, kind, 1, 0,
        )


class World:
    def __init__(self, shape, *, uid: int, seed: int, tick: int = 0):
        self.shape = shape
        self.layout = workhorse_layout_v2(shape)
        self.header = [0] * 32
        population = shape.initial_population
        self.header[:4] = uid, tick, population + 1, population
        self.header[13:15] = seed, 5
        self.stream = _mix(uid ^ _mix(seed ^ _mix(5 << 32)))
        self.agents = {}
        for slot in range(population):
            chromosomes = tuple(
                bytes(self.rng(0x21, slot + 1, locus, homolog) & 255 for locus in range(32))
                for homolog in range(2)
            )
            self.agents[slot] = Agent(
                slot, slot + 1, slot * shape.sites // population,
                chromosomes, 160 + slot % 32, tick,
            )
        self.resource = [96 + i % 31 for i in range(shape.sites)]
        self.patch = [8 + i % 17 for i in range(shape.sites)]
        self.pending = [0] * shape.sites
        self.jungle = [(13 * i + uid) % 128 for i in range(shape.sites)]
        self.eed = [0] * shape.sites
        self.hazard = [0] * shape.sites
        self.delay = [[0] * shape.sites, [0] * shape.sites]

    @property
    def live(self):
        return sorted((a for a in self.agents.values() if a.alive), key=lambda a: a.uid)

    def rng(self, domain: int, subject: int, op: int = 0, draw: int = 0) -> int:
        return _uniform(self.stream, self.header[1], domain, subject, op, draw)

    def set_controls(self, threshold: int, growth: int, mask: int = 0):
        assert self.header[5] == 0
        self.header[24:27] = threshold, growth, 1
        self.header[20] = mask

    def _settle(self):
        self.hazard = self.delay.pop(0)
        self.delay.append([0] * self.shape.sites)
        multiplier = self.header[25] if self.header[26] else 65536
        for site in range(self.shape.sites):
            self.patch[site] = min(4095, self.patch[site] + self.pending[site])
            self.pending[site] = 0
            growth, remainder = divmod((1 + self.patch[site] // 64) * multiplier, 65536)
            if (self.header[20] or 6) & 4 and remainder:
                growth += self.rng(0x45, site) % 65536 < remainder
            self.resource[site] = min(4095, self.resource[site] + growth)
            self.eed[site] -= self.eed[site] // 16

    def _move(self):
        # Resolve all proposals against the same snapshot. Vacated sites
        # only become available after all movement decisions.
        occupied = {a.position for a in self.live}
        choices = {}
        for a in self.live:
            y, x = divmod(a.position, self.shape.width)
            dx, dy = [(1, 0), (-1, 0), (0, 1), (0, -1)][self.rng(0x31, a.uid) % 4]
            target = ((y + dy) % self.shape.height) * self.shape.width + (x + dx) % self.shape.width
            if target not in occupied:
                choices.setdefault(target, a)
        for site, a in choices.items():
            a.position = site

    def _feed(self, agent: Agent):
        i = agent.position
        expression = agent.expression
        extra = expression[31] // 64
        eaten = min(self.resource[i], 1 + extra)
        self.resource[i] -= eaten
        self.pending[i] = 1 + expression[0] // 64
        self.delay[1][i] = 1 + expression[3] // 64
        self.eed[i] = min(4095, self.eed[i] + 1 + extra)
        damage, remainder = divmod(self.hazard[i], 8)
        if (self.header[20] or 6) & 2 and remainder:
            damage += self.rng(0x46, i) % 65536 < 8192 * remainder
        agent.energy += 6 * eaten - 1 - damage - self.jungle[i] // 32
        agent.health -= self.jungle[i] // 64 + damage + max(0, -agent.energy)
        agent.energy = max(0, agent.energy)
        agent.age += 1
        agent.alive = agent.energy > 0 and agent.health > 0 and agent.age < 10000
        self.header[6] += 1
        self.header[7] += bool(self.hazard[i])
        self.header[8] += bool(self.jungle[i])
        self.header[9] += bool(extra)
        self.header[21] += damage
        self.header[22] += eaten == 0

    def _newborn(self, left, right, slot, site):
        uid = self.header[2]
        received = [
            bytearray(
                parent.chromosomes[self.rng(0x41 + side, uid, locus) % 2][locus]
                for locus in range(32)
            )
            for side, parent in enumerate((left, right))
        ]
        gate = self.rng(0x43, uid)
        threshold = self.header[24] if self.header[26] else 8192
        if gate % 65536 < threshold:
            if self.header[20] & 1:
                target = self.rng(0x44, uid)
                locus, copy, bit = target % 32, target // 32 % 2, target // 64 % 8
            else:
                locus, copy, bit = gate // 65536 % 32, 0, 7
            received[copy][locus] ^= 1 << bit
            self.header[11] += 1
            self.header[17] += 1
        child = Agent(
            slot, uid, site, tuple(map(bytes, received)), 128,
            self.header[1] + 1, left.uid, right.uid,
        )
        self.agents[slot] = child
        left.energy -= 64
        right.energy -= 64
        self.header[2] += 1
        self.header[10] += 1
        self.header[12] += 1
        self.header[15] += 1
        self.header[18] += 64
        return child

    def step(self) -> list[bytes]:
        self._settle()
        self._move()
        events = []
        for agent in self.live:
            self._feed(agent)
            if not agent.alive:
                events.append((1, agent.slot, agent.event(self.header[1])))
                self.header[16] += 1
        survivors = self.live
        occupied = {a.position for a in survivors}
        slots = {a.slot for a in survivors}
        free = iter(i for i in range(self.shape.capacity) if i not in slots)
        for left, right in zip(survivors[::2], survivors[1::2]):
            site = (left.position + self.shape.width) % self.shape.sites
            if site in occupied or min(left.energy, right.energy) < 256:
                continue
            slot = next(free, None)
            if slot is None:
                break
            occupied.add(site)
            child = self._newborn(left, right, slot, site)
            events.append((2, slot, child.event(self.header[1])))
        self.header[1] += 1
        self.header[3] = len(self.live)
        self.header[5] += 1
        self.header[19] += len(events)
        return [event for _, _, event in sorted(events)]

    def state(self) -> bytes:
        # Encode into the declared wire layout only after computing the full step.
        buffer = bytearray(self.layout.state_bytes_per_world)
        live = self.live
        occupancy = [_EMPTY] * self.shape.sites
        for agent in live:
            assert occupancy[agent.position] == _EMPTY
            occupancy[agent.position] = agent.slot
        vectors = {
            "header": self.header,
            "occupancy": occupancy,
            "resource": self.resource,
            "patch_field": self.patch,
            "patch_pending": self.pending,
            "wdl_delay_0": self.delay[0],
            "wdl_delay_1": self.delay[1],
            "wdl_active": self.hazard,
            "jungle": self.jungle,
            "eed_field": self.eed,
            "active_slots_by_uid": [a.slot for a in live] + [_EMPTY] * (self.shape.capacity - len(live)),
        }
        names = {
            "alive": "alive", "position": "position", "energy": "energy", "health": "health",
            "age": "age", "birth_tick": "birth_tick", "agent_id": "uid",
            "parent_a_id": "parent_a", "parent_b_id": "parent_b",
        }
        for name, attr in names.items():
            vector = [_EMPTY if name == "position" else 0] * self.shape.capacity
            for slot, agent in self.agents.items():
                vector[slot] = getattr(agent, attr)
            vectors[name] = vector
        for name in ("genome_a", "genome_b", "expressed"):
            vector = bytearray(32 * self.shape.capacity)
            for slot, agent in self.agents.items():
                block = agent.expression if name == "expressed" else agent.chromosomes[int(name == "genome_b")]
                vector[slot * 32:slot * 32 + 32] = block
            vectors[name] = vector
        for field in self.layout.state_fields:
            vector = vectors.pop(field.name)
            assert len(vector) == field.count
            fmt = {"u8": "B", "u16": "H", "u32": "I", "i32": "i", "u64": "Q"}[field.dtype]
            struct.pack_into(f"<{field.count}{fmt}", buffer, field.offset, *vector)
        assert not vectors
        return bytes(buffer)
