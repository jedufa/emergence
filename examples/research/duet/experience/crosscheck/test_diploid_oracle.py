"""Independent semantic reference for variable-width W32 circuit primitives.

Uses synthetic chromosomes, fixed counter keys and one development initializer.
The C++ probe never advances the simulator. No prospective seeds are used.
"""
from dataclasses import dataclass
from functools import lru_cache, reduce
from itertools import product
from operator import xor
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import unittest


MASK = (1 << 32) - 1
OLD = ([("input", i) for i in range(2)]
       + [("rank", i) for i in range(2)]
       + [("edge", i, j) for i, j in product(range(2), repeat=2)]
       + [("motor", i, k) for k, i in product(range(7), range(2))])


def rotate(value, n):
    return ((value << n) | (value >> (32 - n))) & MASK


def draws(key, domain, uid, side=0, block=0):
    """W32's counter construction restricted to 32-bit test inputs."""
    a, b = key
    x = uid ^ rotate(side, 17)
    y = rotate(domain, 7) ^ rotate(block, 29)
    z = domain ^ rotate(side, 23)
    w = rotate(uid, 13) ^ rotate(block, 5)
    for _ in range(10):
        hi, lo = divmod(0xd2511f53 * x, 1 << 32)
        other_hi, other_lo = divmod(0xcd9e8d57 * z, 1 << 32)
        x, y, z, w = other_hi ^ y ^ a, other_lo, hi ^ w ^ b, lo
        a = (a + 0x9e3779b9) & MASK
        b = (b + 0xbb67ae85) & MASK
    return x, y, z, w


@lru_cache(None)
def layout(n):
    """Semantic labels in serialization order. All computation uses the labels."""
    result = []
    for i in range(n):
        result.extend([("input", i), ("rank", i)])
        result.extend(("motor", i, k) for k in range(7))
        for j in range(i):
            result.extend([("edge", i, j), ("edge", j, i)])
        result.append(("edge", i, i))
    return tuple(result)


def clip(value, bound):
    return min(bound, max(-bound, value))


def sign(x):
    return (x > 0) - (x < 0)


@dataclass
class Strand:
    width: int
    silent: tuple
    genes: dict

    def wire(self):
        return [self.width, *self.silent, *(self.genes[k] for k in layout(self.width))]


@dataclass
class Case:
    key: tuple
    parents: list
    ranked: bool
    cap: int
    up: int
    down: int
    rate: int
    duplicate: bool
    mutate: bool
    gain: int
    bound: int
    cutoff: int
    energy: int
    history: list
    keep: int
    change: int
    replacement: int

    def wire(self, i):
        values = [i, *self.key, self.ranked, self.cap, self.up, self.down,
                  self.rate, self.duplicate, self.mutate, self.gain, self.bound,
                  self.cutoff, self.energy, len(self.history), self.keep, self.change,
                  self.replacement]
        for strand in self.parents:
            values.extend(strand.wire())
        return " ".join(str(int(x)) for x in values + self.history)

    def resized(self, n, draw):
        roll = draw % 1024
        step = 1 if roll < self.up else -1 if roll < self.up + self.down else 0
        return min(self.cap, max(1, n + step)), step

    def gamete(self, parent, uid, side):
        if not self.mutate:
            return parent, [0] * 5
        size = parent.width
        genes = parent.genes.copy()
        changed = 0
        # The draw tape keeps all 22 old addresses even for a single unit.
        tape = OLD + list(layout(size)[22:])
        for start in range(0, len(tape), 4):
            block = draws(self.key, 0x71cf03, uid, side, start // 4)
            for name, value in zip(tape[start:start+4], block):
                if name in genes and value % 1024 < self.rate:
                    delta = (1 if value & 1024 else -1)
                    new = clip(genes[name] + delta, 3)
                    changed += new != genes[name]
                    genes[name] = new
        inc, source, _, _ = draws(self.key, 0x71d101, uid, side)
        n, step = self.resized(size, inc)
        donor = source * size // (1 << 32)
        # Rebuild from semantic names. A new endpoint maps to the donor at
        # either end of an edge, including the new unit's own diagonal.
        result = {}
        for label in layout(n):
            if label in genes:
                result[label] = genes[label]
            elif self.duplicate:
                kind, i, *tail = label
                if kind == "edge" and tail[0] == size:
                    tail[0] = donor
                result[label] = genes[(kind, donor if i == size else i, *tail)]
            else:
                result[label] = 0
        silent = tuple(self.resized(v, reduce(xor, draws(self.key, 0x71d102+j, uid, side)))[0]
                       for j, v in enumerate(parent.silent))
        counts = [n > size, n < size, changed, step > 0, step < 0]
        return Strand(n, silent, result), counts

    def expected(self, idx):
        uid = idx + 257
        chosen = reduce(xor, draws(self.key, 0x71cf02, uid))
        copies, counts = [], [0] * 5
        for side in range(2):
            parent = self.parents[side * 2 + ((chosen >> side) & 1)]
            child, tally = self.gamete(parent, uid, side)
            copies.append(child)
            counts = [a + b for a, b in zip(counts, tally)]
        n = max(s.width for s in copies)
        result = [idx, *counts, n, *copies[0].wire(), *copies[1].wire()]

        def gene(*label):
            return sum(s.genes.get(label, 0) for s in copies)

        ranks = [gene("rank", i) if self.ranked else i for i in range(n)]
        inputs = [sign(gene("input", i)) for i in range(n)]
        outputs = [[gene("motor", i, k) for k in range(7)] for i in range(n)]
        incoming = [{j: sign(gene("edge", i, j)) for j in range(n)
                     if ranks[j] < ranks[i] and gene("edge", i, j)}
                    for i in range(n)]
        # Topological dynamic programming, independent of the C++ traversal.
        depth, paths = 0, [0] * n
        for i in sorted(range(n), key=ranks.__getitem__):
            paths[i] = max([int(bool(inputs[i]))] +
                           [paths[j] + 1 for j in incoming[i] if paths[j]])
            if len(set(outputs[i])) > 1:
                depth = max(depth, paths[i])
        assert depth <= (min(n, 13) if self.ranked else n)
        result.extend([n, depth, sum(map(len, incoming))])

        def step(old, x):
            return [clip(inputs[i] * x + sum(w * old[j] for j, w in incoming[i].items()),
                         self.bound) for i in range(n)]

        def record(h):
            scores = [self.gain * sum(sign(z) * weights[k] for z, weights in zip(h, outputs))
                      for k in range(7)]
            # Founding native policy, including clipped energy and first-wins ties.
            gather = 32 * (self.cutoff // 8 - 16 - clip(self.energy // 8 - 16, 127))
            combined = [x + y for x, y in zip(scores, [0, -1024, -1024, -1024, -1024, gather, -1024])]
            return [*h, *scores, combined.index(max(combined))]

        state = [0] * n
        for x in self.history:
            state = step(state, x)
            result.extend(record(state))
        replay = [0] * n
        for age in range(min(self.keep, len(self.history)), 0, -1):
            x = self.replacement if age == self.change else self.history[-age]
            replay = step(replay, x)
        result.extend(record(replay))
        # Padded replay repeats the oldest accessible value for all older
        # ages, and applies the substitution only at the requested age.
        replay = [0] * n
        for age in range(len(self.history), 0, -1):
            oldest = min(age, max(1, self.keep))
            x = self.replacement if age == self.change else self.history[-oldest]
            replay = step(replay, x)
        return result + record(replay)


def fixtures():
    randomizer = random.Random(77391)
    choose = randomizer.choice

    def bundle(widths, **overrides):
        cap = overrides.get("cap", max(widths))
        def strand(n):
            genes = {name: randomizer.randrange(-3, 4) for name in layout(n)}
            return Strand(n, tuple(randomizer.randint(1, cap) for _ in range(2)), genes)
        case = Case(
            key=tuple(randomizer.getrandbits(32) for _ in range(2)),
            parents=[strand(n) for n in widths],
            ranked=choose([True, False]), cap=cap,
            up=256, down=256, rate=choose([0, 1, 8, 511, 1024]),
            duplicate=choose([True, False]), mutate=True, gain=choose([0, 1, 96, 256]),
            bound=choose([1, 1023]), cutoff=randomizer.randint(1, 16)*8,
            energy=choose([1, 30, 60, 64, 128, 32767]),
            history=[-1, 1, 30, 32, 32767, 1, 0, -1, 1, -1, 30, 31],
            keep=choose([0, 1, 3, 8, 12, 128]), change=choose([0, 1, 3, 9]),
            replacement=choose([-1, 1, 31, 32767]),
        )
        for field, value in overrides.items():
            setattr(case, field, value)
        return case

    # Zero mutation, clipped proposals at each limit, shrinking and both
    # forms of extension, with larger and smaller source in either parent.
    for ranked, duplicate in product((False, True), repeat=2):
        for widths, up, down, cap in [([1]*4, 0, 1024, 1), ([2]*4, 1024, 0, 2),
                                      ([7, 7, 1, 1], 0, 1024, 7),
                                      ([1, 1, 3, 3], 1024, 0, 5),
                                      ([3, 4, 2, 1], 1024, 0, 5)]:
            yield bundle(widths, cap=cap, ranked=ranked, duplicate=duplicate,
                         rate=1024, up=up, down=down)
        yield bundle([1, 1, 6, 6], ranked=ranked, mutate=False, duplicate=duplicate,
                     up=1024, down=0, rate=1024)
        yield bundle([1, 1, 2, 2], ranked=ranked, rate=0, up=0, down=0,
                     gain=96, duplicate=duplicate)

    for _ in range(96):
        widths = [randomizer.randint(1, 6) for _ in range(2)]
        widths += [randomizer.randint(7, 12) for _ in range(2)]
        if choose((True, False)):
            widths.reverse()
        yield bundle(widths, cap=12)

    # Reach both sharp depth bounds. The index chain needs all 128 trace
    # entries, while the strict rank chain uses all 13 distinct signed sums.
    for ranked in (False, True):
        depth = 13 if ranked else 128
        case = bundle([128]*4, ranked=ranked, mutate=False, gain=96, bound=1023,
                      history=[1]*141, keep=128, change=depth, replacement=-1)
        for strand in case.parents:
            strand.genes = dict.fromkeys(strand.genes, 0)
            strand.genes["input", 0] = 1
            for i in range(1, depth):
                strand.genes["edge", i, i-1] = 1
            strand.genes["motor", depth-1, 5] = 1
        for i in range(13):
            for j, strand in enumerate(case.parents):
                strand.genes["rank", i] = ((i - 6) // 2 if j < 2 else (i - 5) // 2)
        yield case
    yield bundle([128, 128, 1, 1], ranked=True, rate=1024, bound=1, gain=256,
                 up=0, down=0, history=[1, -1]*72, keep=127, change=120)
    yield bundle([2, 1, 127, 127], ranked=False, rate=8, bound=1023, gain=256,
                 up=1024, down=0, duplicate=True, history=[32767]*132, keep=0)


class Crosscheck(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "requires C++20")
    def test_synthetic_chromosomes(self):
        cases = list(fixtures())
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "probe"
            source = Path(__file__).with_name("probe.cpp")
            subprocess.run(["g++", "-std=c++20", "-O2", "-fno-strict-aliasing", source,
                            "-o", exe], check=True)
            data = "".join(case.wire(i) + "\n" for i, case in enumerate(cases))
            lines = subprocess.check_output([exe], input=data, text=True).splitlines()
        self.assertEqual(len(lines), len(cases)+1)
        self.assertEqual(list(map(int, lines[0].split())), [layout(2).index(k) for k in OLD])
        for i, (case, line) in enumerate(zip(cases, lines[1:])):
            actual = list(map(int, line.split()))
            expected = case.expected(i)
            self.assertEqual(len(actual), len(expected), f"case {i} length mismatch")
            for j, (a, b) in enumerate(zip(actual, expected)):
                if a != b:
                    self.fail(f"case {i} position {j}: native {a}, reference {b}")
        self.assertEqual(len(cases), 128)


if __name__ == "__main__":
    unittest.main()
