"""Independent, detached check of the probe output. No world transitions."""
from functools import lru_cache, reduce
from operator import xor
from pathlib import Path
from random import Random
import runpy

HERE = Path(__file__).resolve().parent
ORACLE = HERE.parents[1] / "crosscheck" / "test_diploid_oracle.py"
model = runpy.run_path(str(ORACLE))
layout, sign, clip, draws = (model[name] for name in ("layout", "sign", "clip", "draws"))


def draw_stream():
    """Initialize Python's MT19937 with the same unsigned seed convention as C++."""
    words = [20261228]
    for i in range(1, 624):
        x = words[-1]
        words.append((1812433253 * (x ^ (x >> 30)) + i) % 2**32)
    engine = Random(0)
    engine.setstate((3, (*words, 624), None))
    while True:
        yield engine.getrandbits(32)


def compare(draw, width, common, slot):
    """Use semantic cell labels and recompute from the suffix alone."""
    labels = layout(width)
    genes = {k: next(draw) % 7 - 3 for k in labels}
    for k in labels:
        genes[k] += next(draw) % 7 - 3
    units = range(width)
    sense = [sign(genes["input", i]) for i in units]
    incoming = [[sign(genes["edge", i, j]) for j in range(i)] for i in units]
    motors = [[genes["motor", i, k] for i in units] for k in range(7)]
    weights = [[next(draw) % 17 - 8 for _ in range(16)] for _ in range(7)]

    def balance():
        v = next(draw)
        return (1, 32, 1023, 32767)[v % 8] if v % 8 < 4 else 1 + v % 255

    age = 13 + slot % 8
    a, b = [], []
    for i in range(age):
        a.append(balance())
        b.append(balance() if i < age - common else a[-1])
    if a[-common-1] == b[-common-1]:
        b[-common-1] = 1 + a[-common-1] % 32767
    features = (32, min(127, a[-1] // 8 - 16), 4, -8, -16, -16, -16, -16,
                -16, -16, age // 8 - 16, 16, 16, 16 if (1001+slot) % 2 else -16, 0, 32)

    def dot(u, v):
        return sum(x*y for x, y in zip(u, v))

    native = [dot(features, row) for row in weights]

    def response(history, replace):
        tail = history[age-width:]
        if replace and width >= 3:
            tail[-3] = tail[-2]
        state = [0] * width
        for x in tail:
            state = [clip(sense[i]*x + dot(incoming[i], state), 1023) for i in units]
        signs = [sign(v) for v in state]
        adjustment = [96 * dot(v, signs) for v in motors]
        winner = max(range(7), key=lambda k: native[k] + adjustment[k])
        return state, adjustment, winner

    for alt in (0, 1):
        left, right = response(a, alt), response(b, alt)
        yield tuple(x != y for x, y in zip(left, right))


def sweep():
    draw = draw_stream()
    for width in range(7):
        for common in range(1, 7):
            counts = [[0, 0, 0], [0, 0, 0]]
            for j in range(512):
                for alt, changed in enumerate(compare(draw, width, common, j)):
                    for i, flag in enumerate(changed):
                        counts[alt][i] += flag
            for alt, row in enumerate(counts):
                yield (width, common, alt, 512, *row)


@lru_cache(maxsize=16384)
def sample(domain, site, position, phase):
    return reduce(xor, draws((2738500000, 1), domain, site, position, phase))


def spoiled(site, tick):
    phase = tick % 2
    offset = sample(0x71d114, site, phase, 0) % 8
    block = (tick // 2 + offset) // 8
    return sample(0x71d115, site, block, phase) % 1024 < 384


def food():
    for lag in (2, 1):
        signs = [(spoiled(site, tick-lag), spoiled(site, tick))
                 for site in range(1024) for tick in range(57616, 57632)]
        both_good = signs.count((False, False))
        both_bad = signs.count((True, True))
        false_good = signs.count((False, True))
        good = both_good + signs.count((True, False))
        yield (lag, len(signs), both_good+both_bad, good, both_good+false_good, both_good,
               5*both_good-7*false_good, 0, 12*good-7*len(signs))


def choice(strength):
    rest, gather = 32 - 96*strength, 96*strength
    return 5 if gather > rest else 0, rest, gather


def examples():
    # Closed forms for the constructed inputs, with inactive native weights.
    for label in ("baseline", "edge_cut", "edge_restored", "six_common", "third"):
        for initial in (27, 39):
            for alt in (0, 1):
                value = 32 - initial
                if label == "edge_cut":
                    value = 32
                if label == "six_common" or (label == "third" and alt):
                    value = 0
                yield ("witness", label, initial, alt, value, *choice(sign(value)))
    for initial in (27, 39):
        for label in ("masked", "silent"):
            for alt in (0, 1):
                third, sixth = 7*(1-alt), initial-32
                strength = 2*sign(third) + (label == "masked") * sign(sixth)
                yield ("response", label, initial, alt, third, sixth, *choice(strength))
    for gain in (5, -7):
        for alt in (0, 1):
            third = -gain * (1-alt)
            yield ("response", "reflex", gain, alt, third, 0, *choice(-sign(third)))
