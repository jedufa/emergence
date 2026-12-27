"""Exhaustive private decisions for an ordered diploid controller, without NumPy.

For each choice hold all native features fixed. Bit zero gives the newest
sign. A width-n ordered controller cannot use the older 12-n signs. Repeat
its 2**n outputs to recover all 4,096 cases. Each lane uses 32 bits and
intermediate arithmetic is signed until a comparison adds the high bit.
"""
from functools import lru_cache


@lru_cache(maxsize=13)
def lanes(width):
    # ONE is the sum of all lane bases, one per history. A block of 2**k
    # low signs alternates with the same number of high signs. Dividing by
    # (1 + radix**block) removes the high-sign half of each double block.
    one = ((1 << (32*(1 << width))) - 1) // 0xffffffff
    inputs = [one-2*(one//(1+(1 << (32*(1 << k))))) for k in range(width)]
    return one, inputs


def winner_table(rows, base):
    """Evaluate every sign pattern and return one native winning action byte per case.

    State entries and native score differences are far below 2**31 in
    magnitude. Adding HALF before lane extraction produces unsigned lanes
    without carry or borrow between histories. All bitwise operations on
    signed values are done on this nonnegative, shifted representation.
    """
    n = len(rows)
    one, inputs = lanes(n)
    half = one << 31

    def nonnegative(x):
        return ((x+half) & half) >> 31

    def select(mask, a, b):
        bits = mask*0xffffffff
        return (((a+half) & bits) | ((b+half) & ~bits)) - half

    old = [0]*n
    bound = 1023*one
    for x in reversed(inputs):
        new = []
        for i, (sensor, edges, _) in enumerate(rows):
            v = x*sensor
            for j, weight in edges:
                v += old[j]*weight
            # At row i, |v| <= 1 + sum(2**j for j < i) = 2**i.
            if i>=10:
                v = select(nonnegative(v-bound), bound, v)
                v = select(nonnegative(v+bound), v, -bound)
            new.append(v)
        old = new
    scores = [b*one for b in base]
    for v, (_, _, outputs) in zip(old, rows, strict=True):
        # sign(v) = 1[v>=0] + 1[v>=1] - 1
        signed = nonnegative(v)+nonnegative(v-one)-one
        for k, scale in enumerate(outputs):
            if scale:
                scores[k] += signed*(96*scale)
    best = scores[0]
    choice = 0
    for k in range(1,7):
        win = nonnegative(scores[k]-best-one)  # strict, earlier action wins ties
        choice = select(win, k*one, choice)
        best = select(win, scores[k], best)
    return choice.to_bytes(4*(1 << n), "little")[::4] * (1 << (12-n))


# One set of low-sign positions per lag, represented by 1 in the low bit
# of each selected byte. Bits for a high sign are exactly STRIDE away.
ONES = int.from_bytes(bytes([1])*4096, "little")
PAIRS = [(8*(1 << k), ONES//(1+(1 << (8*(1 << k))))) for k in range(12)]
LOOKUP = [bytes(int(i==k) for i in range(256)) for k in range(7)]


def responses(table, history):
    """Count sign-paired decisions using the selected indices of each action."""
    actions = [int.from_bytes(table.translate(keep), "little") for keep in LOOKUP]
    gather = actions[5]
    for k, (stride, low) in enumerate(PAIRS):
        same = sum((x & (x >> stride) & low).bit_count() for x in actions)
        minus, plus = gather & low, (gather >> stride) & low
        a = table[history & ~(1 << k)]
        b = table[history | (1 << k)]
        yield (2048-same, (plus & ~minus).bit_count(), (minus & ~plus).bit_count(),
               int(a!=b), int(b==5 and a!=5), int(a==5 and b!=5))
